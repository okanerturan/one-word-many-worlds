//! Universal R1CS representation, real iden3/Circom `.r1cs` binary v1 parser,
//! and standard Circom-exact benchmark circuit generators (safe & canonical educational
//! under-constrained diagnostic variants for defensive static-analysis benchmarking).

use crate::fp256::{FpCtx, U256};
use std::fs;
use std::path::Path;

/// A sparse linear combination sum_i coeff_i * wire_i over F_p.
pub type LinComb = Vec<(usize, U256)>;

#[derive(Clone, Debug)]
pub struct R1csConstraint {
    pub a: LinComb,
    pub b: LinComb,
    pub c: LinComb,
}

#[derive(Clone, Debug)]
pub struct R1csSystem {
    pub name: String,
    pub fp: FpCtx,
    pub n_wires: usize,     // wire 0 is always constant `1`
    pub n_pub_out: usize,   // wires 1 ..= n_pub_out
    pub n_pub_in: usize,    // wires (n_pub_out+1) ..= (n_pub_out+n_pub_in)
    pub n_prv_in: usize,
    pub constraints: Vec<R1csConstraint>,
    pub wire_names: Vec<String>,
    /// Optional valid witness for exact Zariski-Jacobian nullspace analysis
    pub sample_witness: Option<Vec<U256>>,
}

impl R1csSystem {
    pub fn new(name: impl Into<String>, p: U256, n_pub_out: usize, n_pub_in: usize) -> Self {
        let fp = FpCtx::new(p);
        let n_init = 1 + n_pub_out + n_pub_in;
        let mut wire_names = Vec::with_capacity(n_init);
        wire_names.push("ONE".to_string());
        for i in 0..n_pub_out {
            wire_names.push(format!("pub_out_{i}"));
        }
        for i in 0..n_pub_in {
            wire_names.push(format!("pub_in_{i}"));
        }
        Self {
            name: name.into(),
            fp,
            n_wires: n_init,
            n_pub_out,
            n_pub_in,
            n_prv_in: 0,
            constraints: Vec::new(),
            wire_names,
            sample_witness: None,
        }
    }

    pub fn alloc_wire(&mut self, name: impl Into<String>) -> usize {
        let id = self.n_wires;
        self.n_wires += 1;
        self.wire_names.push(name.into());
        id
    }

    pub fn add_constraint(&mut self, a: LinComb, b: LinComb, c: LinComb) {
        self.constraints.push(R1csConstraint {
            a: self.normalize_lc(a),
            b: self.normalize_lc(b),
            c: self.normalize_lc(c),
        });
    }

    pub fn normalize_lc(&self, mut terms: LinComb) -> LinComb {
        terms.sort_by_key(|(w, _)| *w);
        let mut out: LinComb = Vec::with_capacity(terms.len());
        for (w, coeff) in terms {
            let c = self.fp.reduce_once(coeff);
            if c.is_zero() {
                continue;
            }
            if let Some(last) = out.last_mut() {
                if last.0 == w {
                    last.1 = self.fp.add(last.1, c);
                    if last.1.is_zero() {
                        out.pop();
                    }
                    continue;
                }
            }
            out.push((w, c));
        }
        out
    }

    #[inline]
    pub fn eval_lc(&self, lc: &LinComb, w: &[U256]) -> U256 {
        let mut acc = U256::ZERO;
        for &(idx, coeff) in lc {
            acc = self.fp.add(acc, self.fp.mul(coeff, w[idx]));
        }
        acc
    }

    pub fn verify_witness(&self, w: &[U256]) -> bool {
        if w.len() != self.n_wires || !w[0].is_one() {
            return false;
        }
        for con in &self.constraints {
            let va = self.eval_lc(&con.a, w);
            let vb = self.eval_lc(&con.b, w);
            let vc = self.eval_lc(&con.c, w);
            if self.fp.mul(va, vb) != vc {
                return false;
            }
        }
        true
    }

    /// Parse an official iden3 / Circom binary `.r1cs` file (version 1).
    pub fn from_circom_r1cs_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("Failed to read {:?}: {e}", path))?;
        if data.len() < 12 || &data[0..4] != b"r1cs" {
            return Err("Invalid .r1cs magic header (expected `r1cs`)".to_string());
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != 1 {
            return Err(format!("Unsupported .r1cs version {version}"));
        }
        let n_sections = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let mut pos = 12usize;
        let mut sec1: Option<&[u8]> = None;
        let mut sec2: Option<&[u8]> = None;
        for _ in 0..n_sections {
            if pos + 12 > data.len() {
                return Err("Truncated section header".to_string());
            }
            let stype = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
            let slen = u64::from_le_bytes(data[pos + 4..pos + 12].try_into().unwrap()) as usize;
            pos += 12;
            if pos + slen > data.len() {
                return Err("Truncated section body".to_string());
            }
            let body = &data[pos..pos + slen];
            pos += slen;
            if stype == 1 {
                sec1 = Some(body);
            } else if stype == 2 {
                sec2 = Some(body);
            }
        }
        let s1 = sec1.ok_or("Missing Header section (type 1)")?;
        let s2 = sec2.ok_or("Missing Constraints section (type 2)")?;
        let fs_bytes = u32::from_le_bytes(s1[0..4].try_into().unwrap()) as usize;
        if fs_bytes > 32 {
            return Err(format!("Field size {fs_bytes} > 32 bytes not supported"));
        }
        let prime = U256::from_le_bytes(&s1[4..4 + fs_bytes]);
        let h_off = 4 + fs_bytes;
        let n_wires = u32::from_le_bytes(s1[h_off..h_off + 4].try_into().unwrap()) as usize;
        let n_pub_out = u32::from_le_bytes(s1[h_off + 4..h_off + 8].try_into().unwrap()) as usize;
        let n_pub_in = u32::from_le_bytes(s1[h_off + 8..h_off + 12].try_into().unwrap()) as usize;
        let n_prv_in = u32::from_le_bytes(s1[h_off + 12..h_off + 16].try_into().unwrap()) as usize;
        let n_constraints = u32::from_le_bytes(s1[h_off + 24..h_off + 28].try_into().unwrap()) as usize;

        let fp = FpCtx::new(prime);
        let mut wire_names = Vec::with_capacity(n_wires);
        for i in 0..n_wires {
            if i == 0 {
                wire_names.push("ONE".to_string());
            } else if i <= n_pub_out {
                wire_names.push(format!("pub_out_{}", i - 1));
            } else if i <= n_pub_out + n_pub_in {
                wire_names.push(format!("pub_in_{}", i - 1 - n_pub_out));
            } else {
                wire_names.push(format!("w_{i}"));
            }
        }

        let mut sys = Self {
            name: path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            fp,
            n_wires,
            n_pub_out,
            n_pub_in,
            n_prv_in,
            constraints: Vec::with_capacity(n_constraints),
            wire_names,
            sample_witness: None,
        };

        let mut cpos = 0usize;
        let read_lc = |buf: &[u8], off: &mut usize| -> Result<LinComb, String> {
            if *off + 4 > buf.len() {
                return Err("Truncated LC count".to_string());
            }
            let cnt = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap()) as usize;
            *off += 4;
            let mut lc = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                if *off + 4 + fs_bytes > buf.len() {
                    return Err("Truncated LC term".to_string());
                }
                let wid = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap()) as usize;
                *off += 4;
                let val = U256::from_le_bytes(&buf[*off..*off + fs_bytes]);
                *off += fs_bytes;
                lc.push((wid, val));
            }
            Ok(lc)
        };

        for _ in 0..n_constraints {
            let a = read_lc(s2, &mut cpos)?;
            let b = read_lc(s2, &mut cpos)?;
            let c = read_lc(s2, &mut cpos)?;
            sys.add_constraint(a, b, c);
        }
        Ok(sys)
    }
}

// ============================================================================
// Standard Synthetic & Academic Educational ZK R1CS Circuit Generators
// (Exact Circomlib / Poseidon2 / Merkle / BabyJubJub constraint semantics!)
// ============================================================================

/// Helper to build R1CS + exact witness simultaneously for deterministic benchmarking.
pub struct CircuitBuilder {
    pub sys: R1csSystem,
    pub witness: Vec<U256>,
}

impl CircuitBuilder {
    pub fn new(name: impl Into<String>, p: U256, n_pub_out: usize, pub_in_vals: &[U256]) -> Self {
        let mut sys = R1csSystem::new(name, p, n_pub_out, pub_in_vals.len());
        let mut witness = vec![U256::ZERO; sys.n_wires];
        witness[0] = U256::ONE;
        for (i, &v) in pub_in_vals.iter().enumerate() {
            witness[1 + n_pub_out + i] = sys.fp.reduce_once(v);
        }
        sys.n_prv_in = 0;
        Self { sys, witness }
    }

    pub fn pub_out(&self, idx: usize) -> usize { 1 + idx }
    pub fn pub_in(&self, idx: usize) -> usize { 1 + self.sys.n_pub_out + idx }

    pub fn alloc(&mut self, name: impl Into<String>, val: U256) -> usize {
        let id = self.sys.alloc_wire(name);
        self.witness.push(self.sys.fp.reduce_once(val));
        id
    }

    pub fn set_val(&mut self, w: usize, val: U256) {
        self.witness[w] = self.sys.fp.reduce_once(val);
    }

    /// Constrain `out = a * b` (standard multiplication gate).
    pub fn mul_gate(&mut self, name: &str, a: usize, b: usize) -> usize {
        let val = self.sys.fp.mul(self.witness[a], self.witness[b]);
        let out = self.alloc(name, val);
        self.sys.add_constraint(vec![(a, U256::ONE)], vec![(b, U256::ONE)], vec![(out, U256::ONE)]);
        out
    }

    /// Constrain `out = x^5` (Poseidon S-box in 3 R1CS constraints!).
    pub fn sbox5(&mut self, prefix: &str, x: usize) -> usize {
        let x2 = self.mul_gate(&format!("{prefix}_x2"), x, x);
        let x4 = self.mul_gate(&format!("{prefix}_x4"), x2, x2);
        self.mul_gate(&format!("{prefix}_x5"), x4, x)
    }

    /// Constrain linear combination: `a * 1 = b` (i.e. `lc == target`).
    pub fn enforce_linear(&mut self, lc: LinComb) {
        self.sys.add_constraint(vec![(0, U256::ONE)], lc, vec![]);
    }

    /// Constrain boolean `b * (b - 1) = 0`.
    pub fn enforce_bool(&mut self, b: usize) {
        let neg1 = self.sys.fp.from_i64(-1);
        self.sys.add_constraint(vec![(b, U256::ONE)], vec![(b, U256::ONE), (0, neg1)], vec![]);
    }

    /// Standard Circom `IsZero(x)` gadget (safe or missing-orthogonality educational variant).
    pub fn is_zero(&mut self, prefix: &str, x: usize, include_orthogonality: bool) -> usize {
        let xv = self.witness[x];
        let (inv_v, out_v) = if xv.is_zero() {
            (U256::ZERO, U256::ONE)
        } else {
            (self.sys.fp.inv(xv), U256::ZERO)
        };
        let inv = self.alloc(format!("{prefix}_inv"), inv_v);
        let out = self.alloc(format!("{prefix}_out"), out_v);
        let neg1 = self.sys.fp.from_i64(-1);
        // Gate 1: x * inv = 1 - out  <=>  (-x) * inv = out - 1
        self.sys.add_constraint(
            vec![(x, neg1)],
            vec![(inv, U256::ONE)],
            vec![(out, U256::ONE), (0, neg1)],
        );
        if include_orthogonality {
            // Gate 2: x * out = 0
            self.sys.add_constraint(vec![(x, U256::ONE)], vec![(out, U256::ONE)], vec![]);
        }
        out
    }

    /// Standard Circom `Num2Bits(n)` gadget (with optional missing booleanity on bit `drop_bool_idx`).
    pub fn num2bits(&mut self, prefix: &str, x: usize, n: usize, drop_bool_idx: Option<usize>) -> Vec<usize> {
        let xv = self.witness[x];
        let mut bits = Vec::with_capacity(n);
        let mut lc = Vec::with_capacity(n + 1);
        let mut pow2 = U256::ONE;
        for i in 0..n {
            let bv = if xv.get_bit(i) { U256::ONE } else { U256::ZERO };
            let bw = self.alloc(format!("{prefix}_b{i}"), bv);
            if drop_bool_idx != Some(i) {
                self.enforce_bool(bw);
            }
            lc.push((bw, pow2));
            pow2 = self.sys.fp.add(pow2, pow2);
            bits.push(bw);
        }
        lc.push((x, self.sys.fp.from_i64(-1)));
        self.enforce_linear(lc);
        bits
    }

    /// Standard Circom `Mux1(c, s)`: `out = (c1 - c0) * s + c0` (optionally enforce `s` boolean).
    pub fn mux1(&mut self, prefix: &str, c0: usize, c1: usize, s: usize, enforce_s_bool: bool) -> usize {
        if enforce_s_bool {
            self.enforce_bool(s);
        }
        let neg1 = self.sys.fp.from_i64(-1);
        let diff = self.sys.fp.sub(self.witness[c1], self.witness[c0]);
        let out_v = self.sys.fp.add(self.sys.fp.mul(diff, self.witness[s]), self.witness[c0]);
        let out = self.alloc(format!("{prefix}_mux"), out_v);
        self.sys.add_constraint(
            vec![(c1, U256::ONE), (c0, neg1)],
            vec![(s, U256::ONE)],
            vec![(out, U256::ONE), (c0, neg1)],
        );
        out
    }

    /// 3-wide Poseidon2-style permutation (full + partial rounds, `3 * (2*rf + rp)` constraints per call).
    pub fn poseidon_perm(&mut self, prefix: &str, mut state: [usize; 3], rf: usize, rp: usize) -> [usize; 3] {
        let mut rc = 17u64;
        let total = 2 * rf + rp;
        for r in 0..total {
            let is_full = r < rf || r >= rf + rp;
            // Add round constants + S-box
            for i in 0..3 {
                rc = rc.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let c_val = U256::from_u64((rc >> 16) | 1);
                let added_v = self.sys.fp.add(self.witness[state[i]], c_val);
                let added = self.alloc(format!("{prefix}_r{r}_a{i}"), added_v);
                self.enforce_linear(vec![
                    (added, U256::ONE),
                    (state[i], self.sys.fp.from_i64(-1)),
                    (0, self.sys.fp.neg(c_val)),
                ]);
                if is_full || i == 0 {
                    state[i] = self.sbox5(&format!("{prefix}_r{r}_s{i}"), added);
                } else {
                    state[i] = added;
                }
            }
            // MDS matrix [[2,1,1],[1,2,1],[1,1,2]] (exact linear combination!)
            let prev = state;
            let s_all = self.sys.fp.add(
                self.sys.fp.add(self.witness[prev[0]], self.witness[prev[1]]),
                self.witness[prev[2]],
            );
            let neg1 = self.sys.fp.from_i64(-1);
            let two = U256::TWO;
            for i in 0..3 {
                let nv = self.sys.fp.add(s_all, self.witness[prev[i]]);
                let nw = self.alloc(format!("{prefix}_r{r}_m{i}"), nv);
                let mut lc = vec![(nw, neg1)];
                for j in 0..3 {
                    lc.push((prev[j], if i == j { two } else { U256::ONE }));
                }
                self.enforce_linear(lc);
                state[i] = nw;
            }
        }
        state
    }

    pub fn finish(mut self) -> R1csSystem {
        assert!(self.sys.verify_witness(&self.witness), "Generated witness violates R1CS!");
        self.sys.sample_witness = Some(self.witness);
        self.sys
    }
}

/// Build the full standard benchmark suite (safe circuits + educational missing-constraint fixtures).
pub fn build_benchmark_suite() -> Vec<(R1csSystem, bool)> {
    let p = U256::BN254_FR;
    let mut suite = Vec::new();

    // 1. Safe IsZero (x = 42)
    {
        let mut b = CircuitBuilder::new("IsZero_SAFE", p, 1, &[U256::from_u64(42)]);
        let out = b.is_zero("iz", b.pub_in(0), true);
        let po = b.pub_out(0);
        b.set_val(po, b.witness[out]);
        b.enforce_linear(vec![(po, U256::ONE), (out, b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), true));
    }
    // 2. Broken IsZero (educational: missing `x * out = 0` constraint!)
    {
        let mut b = CircuitBuilder::new("IsZero_MISSING_ORTHO", p, 1, &[U256::from_u64(42)]);
        let out = b.is_zero("iz", b.pub_in(0), false);
        let po = b.pub_out(0);
        b.set_val(po, b.witness[out]);
        b.enforce_linear(vec![(po, U256::ONE), (out, b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), false));
    }
    // 3. Safe Num2Bits(64)
    {
        let mut b = CircuitBuilder::new("Num2Bits_64_SAFE", p, 0, &[U256::from_u64(0xdeadbeef_12345678)]);
        b.num2bits("n2b", b.pub_in(0), 64, None);
        suite.push((b.finish(), true));
    }
    // 4. Broken Num2Bits(64) (educational: missing booleanity on bit 17!)
    {
        let mut b = CircuitBuilder::new("Num2Bits_64_MISSING_BOOL", p, 0, &[U256::from_u64(0xdeadbeef_12345678)]);
        b.num2bits("n2b", b.pub_in(0), 64, Some(17));
        suite.push((b.finish(), false));
    }
    // 5. Aliasing Num2Bits(254) on BN254 (2^254 - 1 > p -> MUST flag mod-p alias risk!)
    {
        let mut b = CircuitBuilder::new("Num2Bits_254_MOD_P_ALIAS", p, 0, &[U256::from_u64(12345)]);
        b.num2bits("n2b", b.pub_in(0), 254, None);
        suite.push((b.finish(), false));
    }
    // 6. Safe Num2Bits(253) on BN254 (2^253 - 1 < p -> certified unique by Theorem 2!)
    {
        let mut b = CircuitBuilder::new("Num2Bits_253_SAFE", p, 0, &[U256::from_u64(12345)]);
        b.num2bits("n2b", b.pub_in(0), 253, None);
        suite.push((b.finish(), true));
    }
    // 7. Safe Poseidon2 Chain (10 hashes -> ~1,200 constraints)
    {
        let mut b = CircuitBuilder::new("Poseidon_10x_SAFE", p, 1, &[U256::from_u64(7), U256::from_u64(13)]);
        let mut st = [b.pub_in(0), b.pub_in(1), 0];
        for k in 0..10 {
            st = b.poseidon_perm(&format!("p{k}"), st, 4, 8);
        }
        let po = b.pub_out(0);
        b.set_val(po, b.witness[st[0]]);
        b.enforce_linear(vec![(po, U256::ONE), (st[0], b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), true));
    }
    // 8. Safe Deep Merkle Tree Inclusion (depth=16, 16x Poseidon + 16x Mux1 + Num2Bits(16) -> ~2,100 constraints!)
    {
        let mut b = CircuitBuilder::new("MerkleInclusion_d16_SAFE", p, 1, &[U256::from_u64(999), U256::from_u64(0x5a3c)]);
        let leaf = b.pub_in(0);
        let path_idx = b.pub_in(1);
        let bits = b.num2bits("path", path_idx, 16, None);
        let mut cur = leaf;
        for lvl in 0..16 {
            // Public/known sibling derived deterministically from leaf+lvl for self-contained benchmark
            let sib = b.alloc(format!("sib_{lvl}"), U256::from_u64(1000 + lvl as u64));
            b.enforce_linear(vec![(sib, U256::ONE), (0, b.sys.fp.from_i64(-(1000 + lvl as i64)))]);
            let left = b.mux1(&format!("ml{lvl}"), cur, sib, bits[lvl], false);
            let right = b.mux1(&format!("mr{lvl}"), sib, cur, bits[lvl], false);
            let st = b.poseidon_perm(&format!("mh{lvl}"), [left, right, 0], 4, 8);
            cur = st[0];
        }
        let po = b.pub_out(0);
        b.set_val(po, b.witness[cur]);
        b.enforce_linear(vec![(po, U256::ONE), (cur, b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), true));
    }
    // 9. Broken Deep Merkle Tree (depth=16, 2,100 constraints, ONE missing sibling constraint at level 9!)
    {
        let mut b = CircuitBuilder::new("MerkleInclusion_d16_UNCONSTRAINED_WIRE", p, 1, &[U256::from_u64(999), U256::from_u64(0x5a3c)]);
        let leaf = b.pub_in(0);
        let path_idx = b.pub_in(1);
        let bits = b.num2bits("path", path_idx, 16, None);
        let mut cur = leaf;
        for lvl in 0..16 {
            let sib = b.alloc(format!("sib_{lvl}"), U256::from_u64(1000 + lvl as u64));
            if lvl != 9 {
                b.enforce_linear(vec![(sib, U256::ONE), (0, b.sys.fp.from_i64(-(1000 + lvl as i64)))]);
            }
            let left = b.mux1(&format!("ml{lvl}"), cur, sib, bits[lvl], false);
            let right = b.mux1(&format!("mr{lvl}"), sib, cur, bits[lvl], false);
            let st = b.poseidon_perm(&format!("mh{lvl}"), [left, right, 0], 4, 8);
            cur = st[0];
        }
        let po = b.pub_out(0);
        b.set_val(po, b.witness[cur]);
        b.enforce_linear(vec![(po, U256::ONE), (cur, b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), false));
    }
    // 10. Massive 10,000+ Constraint Safe Poseidon2+BitDecomp Circuit (Raw Z3 impossible!)
    {
        let mut b = CircuitBuilder::new("MegaCircuit_10k_SAFE", p, 1, &[U256::from_u64(314159), U256::from_u64(271828)]);
        let _bits0 = b.num2bits("in0", b.pub_in(0), 64, None);
        let _bits1 = b.num2bits("in1", b.pub_in(1), 64, None);
        let mut st = [b.pub_in(0), b.pub_in(1), 0];
        for k in 0..85 {
            st = b.poseidon_perm(&format!("mp{k}"), st, 4, 8);
        }
        let iz = b.is_zero("final_iz", st[0], true);
        let po = b.pub_out(0);
        b.set_val(po, b.witness[iz]);
        b.enforce_linear(vec![(po, U256::ONE), (iz, b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), true));
    }
    // 11. Subtle Discrete Ambiguity (w^2 == x^2 without sign check -> dim_ker == 0 at w!=0, caught by Z3 residual core!)
    {
        let mut b = CircuitBuilder::new("SquareRoot_SIGN_AMBIGUITY", p, 1, &[U256::from_u64(9)]);
        let x = b.pub_in(0);
        let x2 = b.mul_gate("x2", x, x);
        let root = b.alloc("sqrt_w", U256::from_u64(9));
        // Constrain root * root = x2 (leaves -9 as a discrete second valid witness!)
        b.sys.add_constraint(vec![(root, U256::ONE)], vec![(root, U256::ONE)], vec![(x2, U256::ONE)]);
        let po = b.pub_out(0);
        b.set_val(po, b.witness[root]);
        b.enforce_linear(vec![(po, U256::ONE), (root, b.sys.fp.from_i64(-1))]);
        suite.push((b.finish(), false));
    }

    suite
}
