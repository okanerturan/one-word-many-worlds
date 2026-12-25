//! Exact Polarized Midpoint-Difference (mu, delta) R1CS Formal Determinism Engine
//! + Exact 256-bit F_p Incremental Sparse Echelon Solver
//! + Exact 256-bit F_p Zariski-Jacobian Nullspace Pinpointer
//! + Minimal Polarized Core JSON Export for Final Z3 SMT Certification.

use crate::fp256::{FpCtx, U256};
use crate::r1cs::{LinComb, R1csSystem};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// All wires (including internal witnesses) proved unique via polarized calculus (0 SMT calls!)
    CertifiedFullyDeterministic,
    /// All public outputs proved unique via polarized calculus (e.g. IsZero `out` unique even when `inv` free at x=0)
    CertifiedOutputDeterministic,
    /// Exact F_p Zariski-Jacobian has positive nullity -> guaranteed unconstrained degree of freedom!
    UnderconstrainedJacobianNullspace,
    /// Mod-p balanced-binary aliasing detected (e.g., Num2Bits(n) with 2^n - 1 >= p)!
    UnderconstrainedModPAlias,
    /// Theorem 6: Polarized quadratic sign ambiguity (w^2 = expr(D) => 2*mu_w*delta_w = 0, w -> -w)!
    UnderconstrainedQuadraticSign,
    /// Theorem 7: Partially-boolean bit-decomposition missing booleanity constraint on >=1 bit wire!
    UnderconstrainedMissingBooleanBit,
    /// Zero Jacobian nullspace yet non-empty polarized core -> hand tiny residual core to Z3 SMT!
    NeedsResidualZ3Core,
}

#[derive(Clone, Debug)]
pub struct ProofStats {
    pub total_wires: usize,
    pub total_constraints: usize,
    pub certified_wires: usize,
    pub residual_wires: usize,
    pub residual_constraints: usize,
    pub by_linear_echelon: usize,
    pub by_bilinear_cascade: usize,
    pub by_balanced_binary: usize,
    pub by_iszero_rule: usize,
    pub by_inverse_rule: usize,
    pub jacobian_rank: Option<usize>,
    pub jacobian_nullity: Option<usize>,
    pub elapsed_us: u128,
}

#[derive(Clone, Debug)]
pub struct VerificationReport {
    pub circuit_name: String,
    pub verdict: Verdict,
    pub stats: ProofStats,
    pub uncertified_outputs: Vec<String>,
    pub free_tangent_wires: Vec<String>,
    pub residual_wire_ids: Vec<usize>,
    pub residual_constraint_ids: Vec<usize>,
    pub diagnostic_recommendation: String,
}

/// Incremental sparse F_p row-echelon matrix on delta variables with reverse column-index cascading!
struct SparseEchelonFp {
    fp: FpCtx,
    pivots: HashMap<usize, LinComb>,      // pivot_col -> normalized row (row[0] = (pivot_col, 1))
    col_to_pivots: HashMap<usize, Vec<usize>>,
}

impl SparseEchelonFp {
    fn new(fp: FpCtx) -> Self {
        Self {
            fp,
            pivots: HashMap::new(),
            col_to_pivots: HashMap::new(),
        }
    }

    fn sub_scaled(&self, a: &LinComb, b: &LinComb, scale: U256) -> LinComb {
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                Ordering::Less => { out.push(a[i]); i += 1; }
                Ordering::Greater => {
                    let v = self.fp.neg(self.fp.mul(scale, b[j].1));
                    if !v.is_zero() { out.push((b[j].0, v)); }
                    j += 1;
                }
                Ordering::Equal => {
                    let v = self.fp.sub(a[i].1, self.fp.mul(scale, b[j].1));
                    if !v.is_zero() { out.push((a[i].0, v)); }
                    i += 1; j += 1;
                }
            }
        }
        while i < a.len() { out.push(a[i]); i += 1; }
        while j < b.len() {
            let v = self.fp.neg(self.fp.mul(scale, b[j].1));
            if !v.is_zero() { out.push((b[j].0, v)); }
            j += 1;
        }
        out
    }

    /// Insert linear equation `lc . delta == 0` in FULL SPARSE REDUCED ROW-ECHELON FORM (RREF)!
    /// Complete over F_p: a wire delta_j is implied zero by L_delta iff a singleton row [(j, 1)] appears!
    fn insert(&mut self, raw: &LinComb, det: &[bool], newly_det: &mut Vec<usize>) {
        let mut row: LinComb = raw.iter().copied().filter(|&(w, c)| !det[w] && !c.is_zero()).collect();
        // Step 1: Forward + full reduction against ALL existing pivots appearing anywhere in `row`
        loop {
            let found = row.iter().copied().find(|&(col, _)| self.pivots.contains_key(&col));
            if let Some((piv, coeff)) = found {
                let prow = self.pivots[&piv].clone();
                row = self.sub_scaled(&row, &prow, coeff);
            } else {
                break;
            }
        }
        if row.is_empty() {
            return;
        }
        if row.len() == 1 {
            newly_det.push(row[0].0);
            return;
        }
        // Step 2: Normalize leading pivot column to 1 (skip loop if already 1!)
        if !row[0].1.is_one() {
            let inv0 = self.fp.inv(row[0].1);
            for (_, c) in &mut row {
                *c = self.fp.mul(*c, inv0);
            }
        }
        let piv = row[0].0;

        // Step 3: RREF Back-Substitution — eliminate `piv` from every existing row containing `piv`!
        let existing_refs = self.col_to_pivots.remove(&piv).unwrap_or_default();
        let mut dedup = HashSet::new();
        for opiv in existing_refs {
            if !dedup.insert(opiv) {
                continue;
            }
            if let Some(orow) = self.pivots.remove(&opiv) {
                if let Some(&(_, coeff)) = orow.iter().find(|&&(c, _)| c == piv) {
                    let updated = self.sub_scaled(&orow, &row, coeff);
                    if updated.len() == 1 {
                        newly_det.push(updated[0].0);
                    } else if updated.len() > 1 {
                        // Leading pivot `opiv` is guaranteed preserved because `piv` was not an existing pivot!
                        debug_assert_eq!(updated[0].0, opiv);
                        for &(c, _) in &updated {
                            self.col_to_pivots.entry(c).or_default().push(opiv);
                        }
                        self.pivots.insert(opiv, updated);
                    }
                } else {
                    self.pivots.insert(opiv, orow);
                }
            }
        }

        // Step 4: Store new RREF pivot row and register its columns
        for &(w, _) in &row {
            self.col_to_pivots.entry(w).or_default().push(piv);
        }
        self.pivots.insert(piv, row);
    }

    /// Notify solver that wire `w` is now certified (`delta_w = 0`); strips `w` from all rows & cascades!
    fn mark_zero(&mut self, w: usize, det: &[bool], newly_det: &mut Vec<usize>) {
        let Some(affected) = self.col_to_pivots.remove(&w) else { return; };
        let mut reinsert = Vec::new();
        for piv in affected {
            if let Some(mut row) = self.pivots.remove(&piv) {
                row.retain(|&(col, _)| col != w && !det[col]);
                if row.len() == 1 {
                    newly_det.push(row[0].0);
                } else if row.len() > 1 {
                    reinsert.push(row);
                }
            }
        }
        for r in reinsert {
            self.insert(&r, det, newly_det);
        }
    }
}

/// Detect whether `lc` represents `alpha * w` (single wire, non-constant).
fn as_single_var(lc: &LinComb) -> Option<(usize, U256)> {
    if lc.len() == 1 && lc[0].0 != 0 {
        Some(lc[0])
    } else {
        None
    }
}

/// Detect whether `lc` represents `alpha * w + beta * 1` (with `w != 0`, `alpha, beta != 0`).
fn as_var_plus_const(lc: &LinComb) -> Option<(usize, U256, U256)> {
    if lc.len() == 2 && lc[0].0 == 0 && lc[1].0 != 0 {
        Some((lc[1].0, lc[1].1, lc[0].1))
    } else {
        None
    }
}

/// Check if constraint `a * b = c` enforces booleanity `w * (w - 1) = 0` on some wire `w`.
fn detect_boolean_wire(fp: &FpCtx, a: &LinComb, b: &LinComb, c: &LinComb) -> Option<usize> {
    // Pattern 1: (alpha * w) * (beta * w - beta * 1) = 0
    if c.is_empty() {
        for (l, r) in [(a, b), (b, a)] {
            if let (Some((w1, _)), Some((w2, c_w, c_0))) = (as_single_var(l), as_var_plus_const(r)) {
                if w1 == w2 && fp.add(c_w, c_0).is_zero() {
                    return Some(w1);
                }
            }
        }
    }
    // Pattern 2: (alpha * w) * (beta * w) = (alpha * beta) * w
    if let (Some((w1, ca)), Some((w2, cb)), Some((w3, cc))) = (as_single_var(a), as_single_var(b), as_single_var(c)) {
        if w1 == w2 && w2 == w3 && fp.mul(ca, cb) == cc {
            return Some(w1);
        }
    }
    None
}

/// Check Theorem 2 (Balanced-Binary Unique-Zero Lemma) on a linear equation `lc . delta == 0`:
/// Returns:
///   - `Ok(Some(wires))` if all surviving wires are boolean, coefficients scale to distinct powers of 2, AND sum(2^e_i) < p!
///   - `Err(wires)` if all surviving wires are boolean with distinct powers of 2, BUT sum(2^e_i) >= p (MOD-P ALIAS RISK!).
///   - `Ok(None)` otherwise.
fn check_balanced_binary_equation(
    fp: &FpCtx,
    lc: &LinComb,
    det: &[bool],
    is_bool: &[bool],
) -> Result<Option<Vec<usize>>, Vec<usize>> {
    let active: Vec<(usize, U256)> = lc.iter().copied().filter(|&(w, c)| !det[w] && !c.is_zero()).collect();
    if active.len() < 2 {
        return Ok(None);
    }
    if !active.iter().all(|&(w, _)| is_bool[w]) {
        return Ok(None);
    }
    // Find minimum signed magnitude min(c, p - c) to serve as candidate unit scale `2^0`
    let signed_mag = |c: U256| -> U256 {
        let nc = fp.neg(c);
        if c.cmp_u256(nc) == Ordering::Less { c } else { nc }
    };
    let mut unit_c = active[0].1;
    let mut best_mag = signed_mag(unit_c);
    for &(_, c) in &active[1..] {
        let m = signed_mag(c);
        if m.cmp_u256(best_mag) == Ordering::Less {
            best_mag = m;
            unit_c = c;
        }
    }
    let inv_unit = fp.inv(unit_c);
    let mut exps = HashSet::with_capacity(active.len());
    let mut sum_pows = U256::ZERO;
    let mut overflowed_p = false;

    for &(_, c) in &active {
        let scaled = fp.mul(c, inv_unit);
        // Check BOTH `scaled` and `-scaled` for exact power of 2 (handles 2^253 > p/2 on BN254!)
        let (e, pow_val) = if let Some(exp) = scaled.is_power_of_two() {
            (exp, scaled)
        } else {
            let neg_s = fp.neg(scaled);
            let Some(exp) = neg_s.is_power_of_two() else {
                return Ok(None);
            };
            (exp, neg_s)
        };
        if !exps.insert(e) {
            return Ok(None);
        }
        let (next_sum, carry) = sum_pows.add_with_carry(pow_val);
        if carry || next_sum.cmp_u256(fp.p) != Ordering::Less {
            overflowed_p = true;
        } else {
            sum_pows = next_sum;
        }
    }

    let wires: Vec<usize> = active.into_iter().map(|(w, _)| w).collect();
    if overflowed_p {
        Err(wires)
    } else {
        Ok(Some(wires))
    }
}

/// Exact 256-bit F_p Sparse Zariski-Jacobian Rank & Nullspace Basis on residual wires `u_wires`!
fn compute_exact_jacobian_nullspace(
    sys: &R1csSystem,
    u_wires: &[usize],
    res_con_ids: &[usize],
    witness: &[U256],
) -> (usize, usize, Vec<usize>) {
    let n_u = u_wires.len();
    let mut u_pos: HashMap<usize, usize> = HashMap::with_capacity(n_u);
    for (idx, &w) in u_wires.iter().enumerate() {
        u_pos.insert(w, idx);
    }

    // Build sparse Jacobian rows over columns 0..n_u: J_{k, j} = (b.w)*a_j + (a.w)*b_j - c_j
    let mut pivots: HashMap<usize, Vec<(usize, U256)>> = HashMap::new();
    for &cid in res_con_ids {
        let con = &sys.constraints[cid];
        let av = sys.eval_lc(&con.a, witness);
        let bv = sys.eval_lc(&con.b, witness);

        let mut acc: HashMap<usize, U256> = HashMap::new();
        for &(w, ca) in &con.a {
            if let Some(&col) = u_pos.get(&w) {
                let term = sys.fp.mul(bv, ca);
                let e = acc.entry(col).or_insert(U256::ZERO);
                *e = sys.fp.add(*e, term);
            }
        }
        for &(w, cb) in &con.b {
            if let Some(&col) = u_pos.get(&w) {
                let term = sys.fp.mul(av, cb);
                let e = acc.entry(col).or_insert(U256::ZERO);
                *e = sys.fp.add(*e, term);
            }
        }
        for &(w, cc) in &con.c {
            if let Some(&col) = u_pos.get(&w) {
                let e = acc.entry(col).or_insert(U256::ZERO);
                *e = sys.fp.sub(*e, cc);
            }
        }
        let mut row: Vec<(usize, U256)> = acc.into_iter().filter(|&(_, v)| !v.is_zero()).collect();
        row.sort_by_key(|&(c, _)| c);

        // Exact F_p sparse Gaussian elimination
        while let Some(&(piv, coeff)) = row.first() {
            if let Some(prow) = pivots.get(&piv) {
                // Subtract coeff * prow
                let mut next = Vec::with_capacity(row.len() + prow.len());
                let (mut i, mut j) = (0, 0);
                while i < row.len() && j < prow.len() {
                    match row[i].0.cmp(&prow[j].0) {
                        Ordering::Less => { next.push(row[i]); i += 1; }
                        Ordering::Greater => {
                            let v = sys.fp.neg(sys.fp.mul(coeff, prow[j].1));
                            if !v.is_zero() { next.push((prow[j].0, v)); }
                            j += 1;
                        }
                        Ordering::Equal => {
                            let v = sys.fp.sub(row[i].1, sys.fp.mul(coeff, prow[j].1));
                            if !v.is_zero() { next.push((row[i].0, v)); }
                            i += 1; j += 1;
                        }
                    }
                }
                while i < row.len() { next.push(row[i]); i += 1; }
                while j < prow.len() {
                    let v = sys.fp.neg(sys.fp.mul(coeff, prow[j].1));
                    if !v.is_zero() { next.push((prow[j].0, v)); }
                    j += 1;
                }
                row = next;
            } else {
                break;
            }
        }
        if !row.is_empty() {
            let inv0 = sys.fp.inv(row[0].1);
            for (_, v) in &mut row {
                *v = sys.fp.mul(*v, inv0);
            }
            let piv = row[0].0;
            pivots.insert(piv, row);
        }
    }

    let rank = pivots.len();
    let nullity = n_u - rank;
    // Free columns = exact unconstrained degree-of-freedom tangent wires!
    let mut free_wires = Vec::new();
    for (col, &w) in u_wires.iter().enumerate() {
        if !pivots.contains_key(&col) {
            free_wires.push(w);
        }
    }
    (rank, nullity, free_wires)
}

/// Run the full Polarized Midpoint-Difference (mu, delta) Verification Engine on any R1CS!
pub fn verify_r1cs(sys: &R1csSystem) -> VerificationReport {
    let t0 = Instant::now();
    let n = sys.n_wires;
    let m = sys.constraints.len();

    let mut det = vec![false; n];
    det[0] = true; // wire 0 = constant 1
    // Public inputs are wires (1 + n_pub_out) ..= (n_pub_out + n_pub_in)
    for w in (1 + sys.n_pub_out)..=(sys.n_pub_out + sys.n_pub_in) {
        if w < n {
            det[w] = true;
        }
    }

    // Pre-pass: detect boolean wires, linear constraints, inverse gates, and IsZero pairs
    let mut is_bool = vec![false; n];
    let mut linear_eqs: Vec<LinComb> = Vec::new();
    let mut iszero_pairs: Vec<(usize, usize)> = Vec::new(); // (x, out)
    let mut inv_gates: Vec<usize> = Vec::new();
    let mut ortho_pairs: HashSet<(usize, usize)> = HashSet::new();

    // Collect `x * out = 0` orthogonality pairs first
    for con in &sys.constraints {
        if con.c.is_empty() {
            if let (Some((w1, _)), Some((w2, _))) = (as_single_var(&con.a), as_single_var(&con.b)) {
                ortho_pairs.insert((w1.min(w2), w1.max(w2)));
            }
        }
    }

    // Build wire -> touching constraints index for O(nnz) reactive cascading!
    let mut wire_to_cons: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut a_unknown_cnt = vec![0usize; m];
    let mut b_unknown_cnt = vec![0usize; m];
    let mut con_discharged = vec![false; m];

    for (cid, con) in sys.constraints.iter().enumerate() {
        if let Some(bw) = detect_boolean_wire(&sys.fp, &con.a, &con.b, &con.c) {
            is_bool[bw] = true;
        }

        // Check linear constraint: `a` is constant or `b` is constant
        let a_const = con.a.is_empty() || (con.a.len() == 1 && con.a[0].0 == 0);
        let b_const = con.b.is_empty() || (con.b.len() == 1 && con.b[0].0 == 0);
        if a_const || b_const {
            let mut lin = Vec::new();
            if a_const {
                let k = if con.a.is_empty() { U256::ZERO } else { con.a[0].1 };
                for &(w, cb) in &con.b {
                    lin.push((w, sys.fp.mul(k, cb)));
                }
            } else {
                let k = if con.b.is_empty() { U256::ZERO } else { con.b[0].1 };
                for &(w, ca) in &con.a {
                    lin.push((w, sys.fp.mul(k, ca)));
                }
            }
            for &(w, cc) in &con.c {
                lin.push((w, sys.fp.neg(cc)));
            }
            let lin = sys.normalize_lc(lin);
            if !lin.is_empty() {
                linear_eqs.push(lin);
            }
            con_discharged[cid] = true;
            continue;
        }

        // Check multiplicative-inverse gate `A * B = k * 1` (k != 0)
        if con.c.len() == 1 && con.c[0].0 == 0 && !con.c[0].1.is_zero() {
            inv_gates.push(cid);
        }

        // Check IsZero Gate 1: `(x) * (inv) = gamma*out + kappa*1` paired with `x * out = 0`!
        if let (Some((wa, _)), Some((wb, _)), Some((wout, _, _))) =
            (as_single_var(&con.a), as_single_var(&con.b), as_var_plus_const(&con.c))
        {
            if ortho_pairs.contains(&(wa.min(wout), wa.max(wout))) {
                iszero_pairs.push((wa, wout));
            }
            if ortho_pairs.contains(&(wb.min(wout), wb.max(wout))) {
                iszero_pairs.push((wb, wout));
            }
        }

        let mut seen = HashSet::new();
        for &(w, _) in &con.a {
            if !det[w] { a_unknown_cnt[cid] += 1; }
            if seen.insert(w) { wire_to_cons[w].push(cid); }
        }
        for &(w, _) in &con.b {
            if !det[w] { b_unknown_cnt[cid] += 1; }
            if seen.insert(w) { wire_to_cons[w].push(cid); }
        }
    }

    let mut echelon = SparseEchelonFp::new(sys.fp);
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut by_linear = 0usize;
    let mut by_bilinear = 0usize;
    let mut by_balbin = 0usize;
    let mut by_iszero = 0usize;
    let mut by_inv = 0usize;
    let mut mod_p_alias_wires: Vec<usize> = Vec::new();

    // Seed linear echelon with all initial linear constraints
    let mut newly = Vec::new();
    for lin in &linear_eqs {
        echelon.insert(lin, &det, &mut newly);
    }
    for w in newly.drain(..) {
        if !det[w] {
            det[w] = true;
            by_linear += 1;
            queue.push_back(w);
        }
    }

    // Seed constraints that already have a_unknown == 0 && b_unknown == 0 from public inputs!
    for cid in 0..m {
        if !con_discharged[cid] && a_unknown_cnt[cid] == 0 && b_unknown_cnt[cid] == 0 {
            con_discharged[cid] = true;
            echelon.insert(&sys.constraints[cid].c, &det, &mut newly);
            for w in newly.drain(..) {
                if !det[w] {
                    det[w] = true;
                    by_bilinear += 1;
                    queue.push_back(w);
                }
            }
        }
    }

    // Fixed-point Polarized Closure Loop (Rules 1-5)
    loop {
        let mut progress = false;

        // Drain reactive cascade queue (O(nnz)!)
        while let Some(w) = queue.pop_front() {
            progress = true;
            // Strip `w` from sparse echelon -> cascades new singletons!
            echelon.mark_zero(w, &det, &mut newly);
            for nw in newly.drain(..) {
                if !det[nw] {
                    det[nw] = true;
                    by_linear += 1;
                    queue.push_back(nw);
                }
            }
            // Decrement unknown counts in constraints touching `w`
            for &cid in &wire_to_cons[w] {
                if con_discharged[cid] {
                    continue;
                }
                let con = &sys.constraints[cid];
                if con.a.iter().any(|&(aw, _)| aw == w) {
                    a_unknown_cnt[cid] = a_unknown_cnt[cid].saturating_sub(1);
                }
                if con.b.iter().any(|&(bw, _)| bw == w) {
                    b_unknown_cnt[cid] = b_unknown_cnt[cid].saturating_sub(1);
                }
                // Rule 2 (Theorem 3): both A and B operands certified -> C.delta = 0!
                if a_unknown_cnt[cid] == 0 && b_unknown_cnt[cid] == 0 {
                    con_discharged[cid] = true;
                    echelon.insert(&con.c, &det, &mut newly);
                    for nw in newly.drain(..) {
                        if !det[nw] {
                            det[nw] = true;
                            by_bilinear += 1;
                            queue.push_back(nw);
                        }
                    }
                }
            }
        }

        // Rule 4a (Theorem 4): IsZero output determinism
        for &(x, out) in &iszero_pairs {
            if det[x] && !det[out] {
                det[out] = true;
                by_iszero += 1;
                queue.push_back(out);
                progress = true;
            }
        }

        // Rule 4b (Theorem 5): Multiplicative inverse A*B = k != 0
        for &cid in &inv_gates {
            if con_discharged[cid] {
                continue;
            }
            let con = &sys.constraints[cid];
            if a_unknown_cnt[cid] == 0 {
                con_discharged[cid] = true;
                echelon.insert(&con.b, &det, &mut newly);
                for nw in newly.drain(..) {
                    if !det[nw] { det[nw] = true; by_inv += 1; queue.push_back(nw); progress = true; }
                }
            } else if b_unknown_cnt[cid] == 0 {
                con_discharged[cid] = true;
                echelon.insert(&con.a, &det, &mut newly);
                for nw in newly.drain(..) {
                    if !det[nw] { det[nw] = true; by_inv += 1; queue.push_back(nw); progress = true; }
                }
            }
        }

        // Rule 3 (Theorem 2): Balanced-Binary Unique-Zero Backward Closure!
        // Scan both original linear equations and current echelon rows
        let mut balbin_certified = Vec::new();
        for lin in &linear_eqs {
            match check_balanced_binary_equation(&sys.fp, lin, &det, &is_bool) {
                Ok(Some(ws)) => balbin_certified.extend(ws),
                Err(ws) => {
                    if mod_p_alias_wires.is_empty() {
                        mod_p_alias_wires = ws;
                    }
                }
                Ok(None) => {}
            }
        }
        for row in echelon.pivots.values() {
            match check_balanced_binary_equation(&sys.fp, row, &det, &is_bool) {
                Ok(Some(ws)) => balbin_certified.extend(ws),
                Err(ws) => {
                    if mod_p_alias_wires.is_empty() {
                        mod_p_alias_wires = ws;
                    }
                }
                Ok(None) => {}
            }
        }
        for w in balbin_certified {
            if !det[w] {
                det[w] = true;
                by_balbin += 1;
                queue.push_back(w);
                progress = true;
            }
        }

        if !progress {
            break;
        }
    }

    // Collect residual wires & constraints
    let residual_wire_ids: Vec<usize> = (0..n).filter(|&w| !det[w]).collect();
    let residual_constraint_ids: Vec<usize> = (0..m)
        .filter(|&cid| {
            let con = &sys.constraints[cid];
            con.a.iter().any(|&(w, _)| !det[w])
                || con.b.iter().any(|&(w, _)| !det[w])
                || con.c.iter().any(|&(w, _)| !det[w])
        })
        .collect();
    let uncertified_outputs: Vec<String> = (1..=sys.n_pub_out)
        .filter(|&w| !det[w])
        .map(|w| sys.wire_names[w].clone())
        .collect();

    let certified_wires = n - residual_wire_ids.len();

    // Determine verdict & run exact algebraic ambiguity + Zariski-Jacobian pinpointing if residual exists!
    let mut jac_rank = None;
    let mut jac_nullity = None;
    let mut free_tangent_wires = Vec::new();

    // Theorem 7 check: Partially-boolean linear equation (e.g. Num2Bits missing booleanity on 1+ bit!)
    let mut missing_bool_wires: Vec<String> = Vec::new();
    if !residual_wire_ids.is_empty() {
        for lin in linear_eqs.iter().chain(echelon.pivots.values()) {
            let active: Vec<usize> = lin.iter().filter(|&&(w, c)| !det[w] && !c.is_zero()).map(|&(w, _)| w).collect();
            if active.len() >= 2 {
                let n_bool = active.iter().filter(|&&w| is_bool[w]).count();
                let n_nonbool = active.len() - n_bool;
                if n_bool >= 1 && n_nonbool >= 1 && n_nonbool <= 4 {
                    // Check if the non-boolean wire(s) have NO quadratic constraint of their own!
                    let unconstrained_nb: Vec<usize> = active
                        .iter()
                        .copied()
                        .filter(|&w| {
                            !is_bool[w]
                                && !residual_constraint_ids.iter().any(|&cid| {
                                    let con = &sys.constraints[cid];
                                    !con_discharged[cid]
                                        && (con.a.iter().any(|&(aw, _)| aw == w)
                                            || con.b.iter().any(|&(bw, _)| bw == w))
                                })
                        })
                        .collect();
                    if !unconstrained_nb.is_empty() {
                        missing_bool_wires = unconstrained_nb.iter().map(|&w| sys.wire_names[w].clone()).collect();
                        break;
                    }
                }
            }
        }
    }

    // Theorem 6 check: Polarized pure-square sign ambiguity `w * w = expr(D)` (`2*mu_w*delta_w = 0` -> `w` and `-w`!)
    let mut sign_ambig_wires: Vec<String> = Vec::new();
    if !residual_wire_ids.is_empty() && missing_bool_wires.is_empty() {
        for &cid in &residual_constraint_ids {
            let con = &sys.constraints[cid];
            if let (Some((wa, _)), Some((wb, _))) = (as_single_var(&con.a), as_single_var(&con.b)) {
                if wa == wb && !det[wa] && !is_bool[wa] && con.c.iter().all(|&(cw, _)| det[cw]) {
                    // Ensure `wa` appears in NO other nonlinear residual constraint!
                    let other_nl = residual_constraint_ids.iter().any(|&ocid| {
                        ocid != cid && {
                            let oc = &sys.constraints[ocid];
                            let a_const = oc.a.is_empty() || (oc.a.len() == 1 && oc.a[0].0 == 0);
                            let b_const = oc.b.is_empty() || (oc.b.len() == 1 && oc.b[0].0 == 0);
                            !(a_const || b_const)
                                && (oc.a.iter().any(|&(w, _)| w == wa)
                                    || oc.b.iter().any(|&(w, _)| w == wa)
                                    || oc.c.iter().any(|&(w, _)| w == wa))
                        }
                    });
                    if !other_nl {
                        sign_ambig_wires.push(sys.wire_names[wa].clone());
                    }
                }
            }
        }
    }

    let (verdict, diag) = if residual_wire_ids.is_empty() {
        (
            Verdict::CertifiedFullyDeterministic,
            "PASS: All wires formally certified unique by Polarized (mu, delta) Calculus (0 SMT queries).".to_string(),
        )
    } else if sys.n_pub_out > 0 && uncertified_outputs.is_empty() {
        (
            Verdict::CertifiedOutputDeterministic,
            format!(
                "PASS: All {} public output(s) formally certified unique (only {} auxiliary internal wire(s) unconstrained, e.g. IsZero inverse when x=0).",
                sys.n_pub_out,
                residual_wire_ids.len()
            ),
        )
    } else if !mod_p_alias_wires.is_empty() {
        (
            Verdict::UnderconstrainedModPAlias,
            format!(
                "DEFENSIVE FIX: Bit-decomposition spans {} bits (2^n - 1 >= p -> modular wraparound aliasing!). Add strict range check `< p` (e.g. Circomlib `Num2Bits_strict` / `AliasCheck`).",
                mod_p_alias_wires.len()
            ),
        )
    } else if !missing_bool_wires.is_empty() {
        (
            Verdict::UnderconstrainedMissingBooleanBit,
            format!(
                "DEFENSIVE FIX: Missing boolean constraint `b*(b-1) === 0` on bit wire(s) {:?} inside bit-decomposition! Any boolean flip is linearly absorbed by these unconstrained wire(s).",
                missing_bool_wires
            ),
        )
    } else if !sign_ambig_wires.is_empty() {
        (
            Verdict::UnderconstrainedQuadraticSign,
            format!(
                "DEFENSIVE FIX: Polarized square-root sign ambiguity (2*mu*delta = 0) on wire(s) {:?}: both `+w` and `-w` satisfy the constraint! Add canonical sign/range check (e.g. LSB parity or LessThan(p/2)).",
                sign_ambig_wires
            ),
        )
    } else {
        // Stage 3: Exact 256-bit F_p Zariski-Jacobian Nullspace Localization!
        if let Some(ref w) = sys.sample_witness {
            let (rk, nullity, free_ids) =
                compute_exact_jacobian_nullspace(sys, &residual_wire_ids, &residual_constraint_ids, w);
            jac_rank = Some(rk);
            jac_nullity = Some(nullity);
            free_tangent_wires = free_ids.iter().map(|&id| sys.wire_names[id].clone()).collect();
            if nullity > 0 {
                (
                    Verdict::UnderconstrainedJacobianNullspace,
                    format!(
                        "DEFENSIVE FIX: Exact F_p Zariski-Jacobian nullity = {}! Unconstrained degree-of-freedom wire(s): {:?}. Add missing defining/booleanity/orthogonality constraint(s) on these signal(s).",
                        nullity,
                        &free_tangent_wires[..free_tangent_wires.len().min(6)]
                    ),
                )
            } else {
                (
                    Verdict::NeedsResidualZ3Core,
                    format!(
                        "Residual discrete core shrunk from {} -> {} wires ({} -> {} constraints); pass shrunk core to Z3 SMT for exact discrete ambiguity proof (e.g. sign/quadratic check).",
                        n,
                        residual_wire_ids.len(),
                        m,
                        residual_constraint_ids.len()
                    ),
                )
            }
        } else {
            (
                Verdict::NeedsResidualZ3Core,
                format!(
                    "No witness supplied; residual core shrunk {} -> {} wires ({} -> {} constraints) for Z3 SMT certification.",
                    n,
                    residual_wire_ids.len(),
                    m,
                    residual_constraint_ids.len()
                ),
            )
        }
    };

    let elapsed_us = t0.elapsed().as_micros();
    VerificationReport {
        circuit_name: sys.name.clone(),
        verdict,
        stats: ProofStats {
            total_wires: n,
            total_constraints: m,
            certified_wires,
            residual_wires: residual_wire_ids.len(),
            residual_constraints: residual_constraint_ids.len(),
            by_linear_echelon: by_linear,
            by_bilinear_cascade: by_bilinear,
            by_balanced_binary: by_balbin,
            by_iszero_rule: by_iszero,
            by_inverse_rule: by_inv,
            jacobian_rank: jac_rank,
            jacobian_nullity: jac_nullity,
            elapsed_us,
        },
        uncertified_outputs,
        free_tangent_wires,
        residual_wire_ids,
        residual_constraint_ids,
        diagnostic_recommendation: diag,
    }
}

/// Export a circuit (or ONLY its shrunk polarized residual core!) to clean JSON for Z3 benchmarking.
pub fn export_circuit_json(sys: &R1csSystem, only_constraints: Option<&[usize]>, only_wires: Option<&[usize]>) -> String {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"name\": \"{}\",\n", sys.name));
    s.push_str(&format!("  \"prime\": \"{}\",\n", sys.fp.p.to_dec_string()));
    s.push_str(&format!("  \"n_wires\": {},\n", sys.n_wires));
    s.push_str(&format!("  \"n_pub_out\": {},\n", sys.n_pub_out));
    s.push_str(&format!("  \"n_pub_in\": {},\n", sys.n_pub_in));

    if let Some(ws) = only_wires {
        s.push_str("  \"residual_wires\": [");
        for (i, w) in ws.iter().enumerate() {
            if i > 0 { s.push_str(", "); }
            s.push_str(&w.to_string());
        }
        s.push_str("],\n");
    }

    let cids: Vec<usize> = match only_constraints {
        Some(slice) => slice.to_vec(),
        None => (0..sys.constraints.len()).collect(),
    };
    s.push_str("  \"constraints\": [\n");
    for (idx, &cid) in cids.iter().enumerate() {
        let con = &sys.constraints[cid];
        let fmt_lc = |lc: &LinComb| -> String {
            let mut out = String::from("[");
            for (k, &(w, c)) in lc.iter().enumerate() {
                if k > 0 { out.push_str(", "); }
                out.push_str(&format!("[{}, \"{}\"]", w, c.to_dec_string()));
            }
            out.push(']');
            out
        };
        s.push_str(&format!(
            "    {{\"a\": {}, \"b\": {}, \"c\": {}}}{}\n",
            fmt_lc(&con.a),
            fmt_lc(&con.b),
            fmt_lc(&con.c),
            if idx + 1 < cids.len() { "," } else { "" }
        ));
    }
    s.push_str("  ]\n}\n");
    s
}
