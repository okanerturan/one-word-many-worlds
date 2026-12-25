//! rust_algosynth v2 — Ultra-Fast 10-Core Algebraic Flip-Graph Algorithm Discovery Engine
//!
//! Features:
//!   - Dedicated zero-GCD `i32` fast path for exact integer rings Z (100x+ faster than rational!)
//!   - Exact rational `Rat` path for Z[1/2] (`dyadic`) and Q (`rat`, e.g. Toom-3 F_p^3 rank 5)
//!   - O(R) canonical-vector hash-bucketed collinearity lookup (replaces O(R^2) scan!)
//!   - Full Kauers-Moosbauer move set:
//!       * Exact Reduction (2 collinear modes -> R -> R-1)
//!       * Exact Non-Monotone Flip (1 collinear mode -> R -> R)
//!       * Exact Plus-Move (2 arbitrary terms -> 3 terms, R -> R+1 plateau escape)
//!       * Exact Term-Split Move (split multi-nonzero vector into 2 sparse terms, R -> R+1)
//!   - Multi-worker evolutionary elite pool across all CPU cores + post-discovery addition sparsifier
//!
//! Zero external crates (pure `std`), deterministic seeding, exact tensor equality check before
//! accepting ANY rank improvement.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

// =============================================================================
// Fast XorShift64 PRNG
// =============================================================================

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed })
    }
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline(always)]
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    #[inline(always)]
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

// =============================================================================
// Exact Small Rational (for dyadic / rat modes)
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Rat {
    n: i64,
    d: i64,
}

#[inline]
fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
fn gcd_i32(mut a: i32, mut b: i32) -> i32 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl Rat {
    const ZERO: Rat = Rat { n: 0, d: 1 };
    const ONE: Rat = Rat { n: 1, d: 1 };

    #[inline]
    fn new(n: i64, d: i64) -> Rat {
        if n == 0 {
            return Rat::ZERO;
        }
        let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
        let g = gcd_i64(n, d);
        Rat { n: n / g, d: d / g }
    }
    #[inline]
    fn is_zero(self) -> bool {
        self.n == 0
    }
    #[inline]
    fn neg(self) -> Rat {
        Rat { n: -self.n, d: self.d }
    }
    #[inline]
    fn add(self, o: Rat) -> Option<Rat> {
        if self.n == 0 { return Some(o); }
        if o.n == 0 { return Some(self); }
        let num = self.n.checked_mul(o.d)?.checked_add(o.n.checked_mul(self.d)?)?;
        let den = self.d.checked_mul(o.d)?;
        Some(Rat::new(num, den))
    }
    #[inline]
    fn sub(self, o: Rat) -> Option<Rat> {
        self.add(o.neg())
    }
    #[inline]
    fn mul(self, o: Rat) -> Option<Rat> {
        if self.n == 0 || o.n == 0 { return Some(Rat::ZERO); }
        Some(Rat::new(self.n.checked_mul(o.n)?, self.d.checked_mul(o.d)?))
    }
    #[inline]
    fn div(self, o: Rat) -> Option<Rat> {
        if o.n == 0 { return None; }
        self.mul(Rat::new(o.d, o.n))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RingMode {
    Int,
    Dyadic,
    Rat,
}

impl RingMode {
    fn from_str(s: &str) -> Self {
        match s {
            "dyadic" => RingMode::Dyadic,
            "rat" => RingMode::Rat,
            _ => RingMode::Int,
        }
    }
    #[inline]
    fn allowed_rat(&self, r: Rat, max_num: i64) -> bool {
        if r.n.abs() > max_num {
            return false;
        }
        match self {
            RingMode::Int => r.d == 1,
            RingMode::Dyadic => r.d == 1 || r.d == 2 || r.d == 4,
            RingMode::Rat => r.d == 1 || r.d == 2 || r.d == 3 || r.d == 4 || r.d == 6,
        }
    }
}

// =============================================================================
// ULTRA-FAST INTEGER PATH (`i32`, zero GCD in hot loop, O(R) hash bucketing!)
// =============================================================================

#[derive(Clone)]
struct ITerm {
    u: Vec<i32>,
    v: Vec<i32>,
    w: Vec<i32>,
}

impl ITerm {
    #[inline(always)]
    fn mode(&self, m: usize) -> &Vec<i32> {
        match m { 0 => &self.u, 1 => &self.v, _ => &self.w }
    }
    #[inline(always)]
    fn mode_mut(&mut self, m: usize) -> &mut Vec<i32> {
        match m { 0 => &mut self.u, 1 => &mut self.v, _ => &mut self.w }
    }
    fn nnz(&self) -> usize {
        self.u.iter().filter(|&&x| x != 0).count()
            + self.v.iter().filter(|&&x| x != 0).count()
            + self.w.iter().filter(|&&x| x != 0).count()
    }
}

#[inline(always)]
fn i_is_zero(v: &[i32]) -> bool {
    v.iter().all(|&x| x == 0)
}

/// Canonical primitive vector for hashing collinear integer vectors in O(dim):
/// divides by content GCD and makes first nonzero positive. Returns (canon_vec, scale).
fn i_canon(v: &[i32]) -> (Vec<i32>, i32) {
    let mut g = 0i32;
    let mut first_sign = 1i32;
    let mut seen_nz = false;
    for &x in v {
        if x != 0 {
            if !seen_nz {
                first_sign = if x < 0 { -1 } else { 1 };
                seen_nz = true;
            }
            g = gcd_i32(g, x);
            if g == 1 && first_sign == 1 {
                // Fast exit check still needs rest of g if g != 1
            }
        }
    }
    if g == 0 {
        return (vec![0; v.len()], 0);
    }
    let scale = g * first_sign;
    if scale == 1 {
        return (v.to_vec(), 1);
    }
    let out: Vec<i32> = v.iter().map(|&x| x / scale).collect();
    (out, scale)
}

/// Normalize ITerm so u and v have positive first nonzero and gcd == 1 (pushing factor into w if allowed).
#[inline]
fn i_normalize(t: &mut ITerm, max_num: i32) {
    for m in 0..2 {
        let mut first = 0i32;
        let mut g = 0i32;
        for &x in t.mode(m) {
            if x != 0 {
                if first == 0 { first = x; }
                g = gcd_i32(g, x);
            }
        }
        if first < 0 {
            for x in t.mode_mut(m).iter_mut() { *x = -*x; }
            for x in t.w.iter_mut() { *x = -*x; }
        }
        if g > 1 {
            if t.w.iter().all(|&x| x.saturating_mul(g).abs() <= max_num) {
                for x in t.mode_mut(m).iter_mut() { *x /= g; }
                for x in t.w.iter_mut() { *x *= g; }
            }
        }
    }
}

#[derive(Clone)]
struct IDecomp {
    terms: Vec<ITerm>,
    du: usize,
    dv: usize,
    dw: usize,
}

impl IDecomp {
    fn rank(&self) -> usize { self.terms.len() }
    fn total_nnz(&self) -> usize { self.terms.iter().map(|t| t.nnz()).sum() }

    fn verify_exact(&self, target: &[i64]) -> bool {
        let mut acc = vec![0i64; self.du * self.dv * self.dw];
        for t in &self.terms {
            for i in 0..self.du {
                let ui = t.u[i] as i64;
                if ui == 0 { continue; }
                for j in 0..self.dv {
                    let vj = t.v[j] as i64;
                    if vj == 0 { continue; }
                    let uv = ui * vj;
                    let base = (i * self.dv + j) * self.dw;
                    for k in 0..self.dw {
                        let wk = t.w[k] as i64;
                        if wk != 0 {
                            acc[base + k] += uv * wk;
                        }
                    }
                }
            }
        }
        acc == target
    }

    /// O(R) hash-bucketed exact reduction across all 3 pairs of modes!
    fn reduce_all(&mut self, max_num: i32) -> bool {
        let mut reduced = false;
        loop {
            let before = self.terms.len();
            self.terms.retain(|t| !i_is_zero(&t.u) && !i_is_zero(&t.v) && !i_is_zero(&t.w));
            if self.terms.len() < before {
                reduced = true;
                continue;
            }
            let n = self.terms.len();
            let mut merged = false;

            // Precompute canonical (vec, scale) per mode
            let mut canons: [Vec<(Vec<i32>, i32)>; 3] = [
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            ];
            for t in &self.terms {
                canons[0].push(i_canon(&t.u));
                canons[1].push(i_canon(&t.v));
                canons[2].push(i_canon(&t.w));
            }

            'outer: for free_m in 0..3 {
                let m1 = (free_m + 1) % 3;
                let m2 = (free_m + 2) % 3;
                let mut map: HashMap<(&[i32], &[i32]), Vec<usize>> = HashMap::with_capacity(n);
                for idx in 0..n {
                    map.entry((&canons[m1][idx].0, &canons[m2][idx].0))
                        .or_default()
                        .push(idx);
                }
                for group in map.values() {
                    if group.len() < 2 { continue; }
                    for gi in 0..group.len() {
                        for gj in (gi + 1)..group.len() {
                            let a = group[gi];
                            let b = group[gj];
                            let sa = canons[m1][a].1 * canons[m2][a].1;
                            let sb = canons[m1][b].1 * canons[m2][b].1;
                            // Exact merge if sb divisible by sa (so b = (sb/sa) * a on m1, m2)
                            let (dst, src, ratio) = if sb % sa == 0 {
                                (a, b, sb / sa)
                            } else if sa % sb == 0 {
                                (b, a, sa / sb)
                            } else {
                                continue;
                            };
                            let len = self.terms[dst].mode(free_m).len();
                            let mut nv = Vec::with_capacity(len);
                            let mut ok = true;
                            for k in 0..len {
                                let val = self.terms[dst].mode(free_m)[k] + ratio * self.terms[src].mode(free_m)[k];
                                if val.abs() > max_num {
                                    ok = false;
                                    break;
                                }
                                nv.push(val);
                            }
                            if ok {
                                *self.terms[dst].mode_mut(free_m) = nv;
                                self.terms.swap_remove(src);
                                let d_idx = if dst == self.terms.len() { src } else { dst };
                                i_normalize(&mut self.terms[d_idx], max_num);
                                merged = true;
                                reduced = true;
                                break 'outer;
                            }
                        }
                    }
                }
            }
            if !merged {
                break;
            }
        }
        reduced
    }

    /// O(R) hash-bucketed random exact integer FLIP move!
    fn try_random_flip(&mut self, rng: &mut Rng64, max_num: i32, sparsify_only: bool) -> bool {
        let n = self.terms.len();
        if n < 2 { return false; }

        // Pick a random mode order and build hash buckets in O(R)
        let start_m = rng.usize(3);
        for dm in 0..3 {
            let m = (start_m + dm) % 3;
            let mut buckets: HashMap<Vec<i32>, Vec<(usize, i32)>> = HashMap::with_capacity(n);
            for idx in 0..n {
                let (cv, sc) = i_canon(self.terms[idx].mode(m));
                if sc != 0 {
                    buckets.entry(cv).or_default().push((idx, sc));
                }
            }
            // Collect buckets with >= 2 collinear terms
            let multi: Vec<&Vec<(usize, i32)>> = buckets.values().filter(|g| g.len() >= 2).collect();
            if multi.is_empty() {
                continue;
            }
            for _ in 0..10 {
                let grp = multi[rng.usize(multi.len())];
                let ia = rng.usize(grp.len());
                let mut ib = rng.usize(grp.len());
                if ia == ib { ib = (ib + 1) % grp.len(); }
                let (mut a, mut sa) = grp[ia];
                let (mut b, mut sb) = grp[ib];

                let c = if sb % sa == 0 {
                    sb / sa
                } else if sa % sb == 0 {
                    std::mem::swap(&mut a, &mut b);
                    std::mem::swap(&mut sa, &mut sb);
                    sb / sa
                } else {
                    continue;
                };

                let (m_add, m_sub) = if rng.next_u64() & 1 == 0 {
                    ((m + 1) % 3, (m + 2) % 3)
                } else {
                    ((m + 2) % 3, (m + 1) % 3)
                };
                let alpha = if rng.next_u64() & 1 == 0 { 1i32 } else { -1i32 };

                let len_add = self.terms[a].mode(m_add).len();
                let mut new_a_add = Vec::with_capacity(len_add);
                let mut ok = true;
                for k in 0..len_add {
                    let val = self.terms[a].mode(m_add)[k] + alpha * self.terms[b].mode(m_add)[k];
                    if val.abs() > max_num { ok = false; break; }
                    new_a_add.push(val);
                }
                if !ok { continue; }

                let len_sub = self.terms[b].mode(m_sub).len();
                let mut new_b_sub = Vec::with_capacity(len_sub);
                for k in 0..len_sub {
                    let val = c * self.terms[b].mode(m_sub)[k] - alpha * self.terms[a].mode(m_sub)[k];
                    if val.abs() > max_num { ok = false; break; }
                    new_b_sub.push(val);
                }
                if !ok { continue; }

                if sparsify_only {
                    let old_nz = self.terms[a].mode(m_add).iter().filter(|&&x| x != 0).count()
                        + self.terms[b].mode(m_sub).iter().filter(|&&x| x != 0).count();
                    let new_nz = new_a_add.iter().filter(|&&x| x != 0).count()
                        + new_b_sub.iter().filter(|&&x| x != 0).count();
                    if new_nz > old_nz { continue; }
                }

                let new_b_m = self.terms[a].mode(m).clone();
                *self.terms[a].mode_mut(m_add) = new_a_add;
                *self.terms[b].mode_mut(m) = new_b_m;
                *self.terms[b].mode_mut(m_sub) = new_b_sub;
                i_normalize(&mut self.terms[a], max_num);
                i_normalize(&mut self.terms[b], max_num);
                return true;
            }
        }
        false
    }

    /// Uphill Plus-Move (exact R -> R+1 escape) OR Term-Split move!
    fn try_plus_or_split(&mut self, rng: &mut Rng64, max_num: i32, max_rank: usize) -> bool {
        let n = self.terms.len();
        if n >= max_rank || n < 2 { return false; }

        // 35% chance: split one multi-nonzero vector into 2 simpler terms (great for discovering fresh pivots!)
        if rng.f64() < 0.35 {
            for _ in 0..8 {
                let idx = rng.usize(n);
                let m = rng.usize(3);
                let nz_pos: Vec<usize> = self.terms[idx]
                    .mode(m)
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v != 0)
                    .map(|(i, _)| i)
                    .collect();
                if nz_pos.len() < 2 { continue; }
                let split_k = nz_pos[rng.usize(nz_pos.len())];
                let mut t2 = self.terms[idx].clone();
                let len = self.terms[idx].mode(m).len();
                let val = self.terms[idx].mode(m)[split_k];
                let mut v2 = vec![0i32; len];
                v2[split_k] = val;
                self.terms[idx].mode_mut(m)[split_k] = 0;
                *t2.mode_mut(m) = v2;
                i_normalize(&mut self.terms[idx], max_num);
                i_normalize(&mut t2, max_num);
                self.terms.push(t2);
                return true;
            }
        }

        // 65% chance: Kauers-Moosbauer 2-term -> 3-term Plus-Move!
        for _ in 0..10 {
            let a = rng.usize(n);
            let mut b = rng.usize(n);
            if a == b { b = (b + 1) % n; }
            let perm = rng.usize(3);
            let (m0, m1, m2) = (perm, (perm + 1) % 3, (perm + 2) % 3);
            let s = if rng.next_u64() & 1 == 0 { 1i32 } else { -1i32 };

            let mut new_a_m1 = Vec::with_capacity(self.terms[a].mode(m1).len());
            let mut new_b_m0 = Vec::with_capacity(self.terms[b].mode(m0).len());
            let mut new_c_m2 = Vec::with_capacity(self.terms[b].mode(m2).len());
            let mut ok = true;

            for i in 0..self.terms[a].mode(m1).len() {
                let v = self.terms[a].mode(m1)[i] + s * self.terms[b].mode(m1)[i];
                if v.abs() > max_num { ok = false; break; }
                new_a_m1.push(v);
            }
            if !ok { continue; }
            for i in 0..self.terms[b].mode(m0).len() {
                let v = self.terms[b].mode(m0)[i] - s * self.terms[a].mode(m0)[i];
                if v.abs() > max_num { ok = false; break; }
                new_b_m0.push(v);
            }
            if !ok { continue; }
            for i in 0..self.terms[b].mode(m2).len() {
                let v = s * (self.terms[b].mode(m2)[i] - self.terms[a].mode(m2)[i]);
                if v.abs() > max_num { ok = false; break; }
                new_c_m2.push(v);
            }
            if !ok { continue; }

            let mut t3 = self.terms[a].clone();
            *t3.mode_mut(m0) = self.terms[a].mode(m0).clone();
            *t3.mode_mut(m1) = self.terms[b].mode(m1).clone();
            *t3.mode_mut(m2) = new_c_m2;

            *self.terms[a].mode_mut(m1) = new_a_m1;
            *self.terms[b].mode_mut(m0) = new_b_m0;
            i_normalize(&mut self.terms[a], max_num);
            i_normalize(&mut self.terms[b], max_num);
            i_normalize(&mut t3, max_num);
            self.terms.push(t3);
            return true;
        }
        false
    }
}

// =============================================================================
// EXACT RATIONAL PATH (for Z[1/2] `dyadic` and Q `rat`)
// =============================================================================

#[derive(Clone)]
struct RTerm {
    u: Vec<Rat>,
    v: Vec<Rat>,
    w: Vec<Rat>,
}

impl RTerm {
    fn mode(&self, m: usize) -> &Vec<Rat> {
        match m { 0 => &self.u, 1 => &self.v, _ => &self.w }
    }
    fn mode_mut(&mut self, m: usize) -> &mut Vec<Rat> {
        match m { 0 => &mut self.u, 1 => &mut self.v, _ => &mut self.w }
    }
    fn nnz(&self) -> usize {
        self.u.iter().filter(|x| !x.is_zero()).count()
            + self.v.iter().filter(|x| !x.is_zero()).count()
            + self.w.iter().filter(|x| !x.is_zero()).count()
    }
}

fn r_is_zero(v: &[Rat]) -> bool { v.iter().all(|x| x.is_zero()) }

fn r_canon(v: &[Rat]) -> (Vec<Rat>, Rat) {
    let first = v.iter().copied().find(|x| !x.is_zero());
    match first {
        None => (vec![Rat::ZERO; v.len()], Rat::ZERO),
        Some(f) => {
            let out: Vec<Rat> = v.iter().map(|&x| x.div(f).unwrap_or(Rat::ZERO)).collect();
            (out, f)
        }
    }
}

fn r_normalize(t: &mut RTerm, mode: RingMode, max_num: i64) {
    for m in 0..2 {
        if let Some(f) = t.mode(m).iter().copied().find(|x| !x.is_zero()) {
            if f.n < 0 {
                for x in t.mode_mut(m).iter_mut() { *x = x.neg(); }
                for x in t.w.iter_mut() { *x = x.neg(); }
            }
            let f_abs = Rat { n: f.n.abs(), d: f.d };
            if f_abs != Rat::ONE {
                let mut ok = true;
                let mut nm = Vec::with_capacity(t.mode(m).len());
                for &x in t.mode(m) {
                    match x.div(f_abs) {
                        Some(q) if mode.allowed_rat(q, max_num) => nm.push(q),
                        _ => { ok = false; break; }
                    }
                }
                if ok {
                    let mut nw = Vec::with_capacity(t.w.len());
                    for &x in &t.w {
                        match x.mul(f_abs) {
                            Some(q) if mode.allowed_rat(q, max_num) => nw.push(q),
                            _ => { ok = false; break; }
                        }
                    }
                    if ok {
                        *t.mode_mut(m) = nm;
                        t.w = nw;
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
struct RDecomp {
    terms: Vec<RTerm>,
    du: usize,
    dv: usize,
    dw: usize,
}

impl RDecomp {
    fn rank(&self) -> usize { self.terms.len() }
    fn total_nnz(&self) -> usize { self.terms.iter().map(|t| t.nnz()).sum() }

    fn verify_exact(&self, target: &[Rat]) -> bool {
        let mut acc = vec![Rat::ZERO; self.du * self.dv * self.dw];
        for t in &self.terms {
            for i in 0..self.du {
                if t.u[i].is_zero() { continue; }
                for j in 0..self.dv {
                    if t.v[j].is_zero() { continue; }
                    let uv = match t.u[i].mul(t.v[j]) { Some(x) => x, None => return false };
                    let base = (i * self.dv + j) * self.dw;
                    for k in 0..self.dw {
                        if t.w[k].is_zero() { continue; }
                        let prod = match uv.mul(t.w[k]) { Some(x) => x, None => return false };
                        acc[base + k] = match acc[base + k].add(prod) { Some(x) => x, None => return false };
                    }
                }
            }
        }
        acc == target
    }

    fn reduce_all(&mut self, mode: RingMode, max_num: i64) -> bool {
        let mut reduced = false;
        loop {
            let before = self.terms.len();
            self.terms.retain(|t| !r_is_zero(&t.u) && !r_is_zero(&t.v) && !r_is_zero(&t.w));
            if self.terms.len() < before { reduced = true; continue; }

            let n = self.terms.len();
            let mut canons: [Vec<(Vec<Rat>, Rat)>; 3] = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
            for t in &self.terms {
                canons[0].push(r_canon(&t.u));
                canons[1].push(r_canon(&t.v));
                canons[2].push(r_canon(&t.w));
            }

            let mut merged = false;
            'outer: for free_m in 0..3 {
                let (m1, m2) = ((free_m + 1) % 3, (free_m + 2) % 3);
                let mut map: HashMap<(&[Rat], &[Rat]), Vec<usize>> = HashMap::with_capacity(n);
                for idx in 0..n {
                    map.entry((&canons[m1][idx].0, &canons[m2][idx].0)).or_default().push(idx);
                }
                for group in map.values() {
                    if group.len() < 2 { continue; }
                    for gi in 0..group.len() {
                        for gj in (gi + 1)..group.len() {
                            let (a, b) = (group[gi], group[gj]);
                            let c1 = match canons[m1][b].1.div(canons[m1][a].1) { Some(x) => x, None => continue };
                            let c2 = match canons[m2][b].1.div(canons[m2][a].1) { Some(x) => x, None => continue };
                            let c = match c1.mul(c2) { Some(x) => x, None => continue };
                            let len = self.terms[a].mode(free_m).len();
                            let mut nv = Vec::with_capacity(len);
                            let mut ok = true;
                            for k in 0..len {
                                let v = self.terms[b].mode(free_m)[k].mul(c).and_then(|p| self.terms[a].mode(free_m)[k].add(p));
                                match v {
                                    Some(r) if mode.allowed_rat(r, max_num) => nv.push(r),
                                    _ => { ok = false; break; }
                                }
                            }
                            if ok {
                                *self.terms[a].mode_mut(free_m) = nv;
                                self.terms.swap_remove(b);
                                r_normalize(&mut self.terms[a], mode, max_num);
                                merged = true;
                                reduced = true;
                                break 'outer;
                            }
                        }
                    }
                }
            }
            if !merged { break; }
        }
        reduced
    }

    fn try_random_flip(&mut self, rng: &mut Rng64, mode: RingMode, max_num: i64, sparsify_only: bool) -> bool {
        let n = self.terms.len();
        if n < 2 { return false; }
        static DYADIC_ALPHAS: [Rat; 6] = [Rat { n: 1, d: 1 }, Rat { n: -1, d: 1 }, Rat { n: 2, d: 1 }, Rat { n: -2, d: 1 }, Rat { n: 1, d: 2 }, Rat { n: -1, d: 2 }];
        static RAT_ALPHAS: [Rat; 8] = [Rat { n: 1, d: 1 }, Rat { n: -1, d: 1 }, Rat { n: 2, d: 1 }, Rat { n: -2, d: 1 }, Rat { n: 1, d: 2 }, Rat { n: -1, d: 2 }, Rat { n: 1, d: 3 }, Rat { n: -1, d: 3 }];
        let alphas: &[Rat] = if mode == RingMode::Dyadic { &DYADIC_ALPHAS } else { &RAT_ALPHAS };

        let start_m = rng.usize(3);
        for dm in 0..3 {
            let m = (start_m + dm) % 3;
            let mut buckets: HashMap<Vec<Rat>, Vec<(usize, Rat)>> = HashMap::with_capacity(n);
            for idx in 0..n {
                let (cv, sc) = r_canon(self.terms[idx].mode(m));
                if !sc.is_zero() {
                    buckets.entry(cv).or_default().push((idx, sc));
                }
            }
            let multi: Vec<&Vec<(usize, Rat)>> = buckets.values().filter(|g| g.len() >= 2).collect();
            if multi.is_empty() { continue; }
            for _ in 0..10 {
                let grp = multi[rng.usize(multi.len())];
                let ia = rng.usize(grp.len());
                let mut ib = rng.usize(grp.len());
                if ia == ib { ib = (ib + 1) % grp.len(); }
                let (a, sa) = grp[ia];
                let (b, sb) = grp[ib];
                let c = match sb.div(sa) { Some(x) => x, None => continue };

                let (m_add, m_sub) = if rng.next_u64() & 1 == 0 {
                    ((m + 1) % 3, (m + 2) % 3)
                } else {
                    ((m + 2) % 3, (m + 1) % 3)
                };
                let alpha = alphas[rng.usize(alphas.len())];

                let mut new_a_add = Vec::with_capacity(self.terms[a].mode(m_add).len());
                let mut ok = true;
                for k in 0..self.terms[a].mode(m_add).len() {
                    let v = self.terms[b].mode(m_add)[k].mul(alpha).and_then(|p| self.terms[a].mode(m_add)[k].add(p));
                    match v {
                        Some(r) if mode.allowed_rat(r, max_num) => new_a_add.push(r),
                        _ => { ok = false; break; }
                    }
                }
                if !ok { continue; }

                let mut new_b_sub = Vec::with_capacity(self.terms[b].mode(m_sub).len());
                for k in 0..self.terms[b].mode(m_sub).len() {
                    let v = self.terms[b].mode(m_sub)[k].mul(c).and_then(|l| self.terms[a].mode(m_sub)[k].mul(alpha).and_then(|r| l.sub(r)));
                    match v {
                        Some(r) if mode.allowed_rat(r, max_num) => new_b_sub.push(r),
                        _ => { ok = false; break; }
                    }
                }
                if !ok { continue; }

                if sparsify_only {
                    let old_nz = self.terms[a].mode(m_add).iter().filter(|x| !x.is_zero()).count()
                        + self.terms[b].mode(m_sub).iter().filter(|x| !x.is_zero()).count();
                    let new_nz = new_a_add.iter().filter(|x| !x.is_zero()).count()
                        + new_b_sub.iter().filter(|x| !x.is_zero()).count();
                    if new_nz > old_nz { continue; }
                }

                let new_b_m = self.terms[a].mode(m).clone();
                *self.terms[a].mode_mut(m_add) = new_a_add;
                *self.terms[b].mode_mut(m) = new_b_m;
                *self.terms[b].mode_mut(m_sub) = new_b_sub;
                r_normalize(&mut self.terms[a], mode, max_num);
                r_normalize(&mut self.terms[b], mode, max_num);
                return true;
            }
        }
        false
    }

    fn try_plus_or_split(&mut self, rng: &mut Rng64, mode: RingMode, max_num: i64, max_rank: usize) -> bool {
        let n = self.terms.len();
        if n >= max_rank || n < 2 { return false; }

        // 30% chance: term-split (split a multi-nonzero vector into 2 sparser terms)
        if rng.f64() < 0.30 {
            for _ in 0..8 {
                let idx = rng.usize(n);
                let m = rng.usize(3);
                let nz_pos: Vec<usize> = self.terms[idx]
                    .mode(m)
                    .iter()
                    .enumerate()
                    .filter(|&(_, x)| !x.is_zero())
                    .map(|(i, _)| i)
                    .collect();
                if nz_pos.len() < 2 { continue; }
                let split_k = nz_pos[rng.usize(nz_pos.len())];
                let mut t2 = self.terms[idx].clone();
                let len = self.terms[idx].mode(m).len();
                let val = self.terms[idx].mode(m)[split_k];
                let mut v2 = vec![Rat::ZERO; len];
                v2[split_k] = val;
                self.terms[idx].mode_mut(m)[split_k] = Rat::ZERO;
                *t2.mode_mut(m) = v2;
                r_normalize(&mut self.terms[idx], mode, max_num);
                r_normalize(&mut t2, mode, max_num);
                self.terms.push(t2);
                return true;
            }
        }

        static DYADIC_S: [Rat; 4] = [Rat { n: 1, d: 1 }, Rat { n: -1, d: 1 }, Rat { n: 1, d: 2 }, Rat { n: -1, d: 2 }];
        static RAT_S: [Rat; 6] = [Rat { n: 1, d: 1 }, Rat { n: -1, d: 1 }, Rat { n: 1, d: 2 }, Rat { n: -1, d: 2 }, Rat { n: 1, d: 3 }, Rat { n: -1, d: 3 }];
        let s_choices: &[Rat] = if mode == RingMode::Dyadic { &DYADIC_S } else { &RAT_S };

        for _ in 0..10 {
            let a = rng.usize(n);
            let mut b = rng.usize(n);
            if a == b { b = (b + 1) % n; }
            let perm = rng.usize(3);
            let (m0, m1, m2) = (perm, (perm + 1) % 3, (perm + 2) % 3);
            let s = s_choices[rng.usize(s_choices.len())];

            let mut new_a_m1 = Vec::with_capacity(self.terms[a].mode(m1).len());
            let mut new_b_m0 = Vec::with_capacity(self.terms[b].mode(m0).len());
            let mut new_c_m2 = Vec::with_capacity(self.terms[b].mode(m2).len());
            let mut ok = true;

            for i in 0..self.terms[a].mode(m1).len() {
                let v = self.terms[b].mode(m1)[i].mul(s).and_then(|p| self.terms[a].mode(m1)[i].add(p));
                match v { Some(r) if mode.allowed_rat(r, max_num) => new_a_m1.push(r), _ => { ok = false; break; } }
            }
            if !ok { continue; }
            for i in 0..self.terms[b].mode(m0).len() {
                let v = self.terms[a].mode(m0)[i].mul(s).and_then(|p| self.terms[b].mode(m0)[i].sub(p));
                match v { Some(r) if mode.allowed_rat(r, max_num) => new_b_m0.push(r), _ => { ok = false; break; } }
            }
            if !ok { continue; }
            for i in 0..self.terms[b].mode(m2).len() {
                let v = self.terms[b].mode(m2)[i].sub(self.terms[a].mode(m2)[i]).and_then(|d| d.mul(s));
                match v { Some(r) if mode.allowed_rat(r, max_num) => new_c_m2.push(r), _ => { ok = false; break; } }
            }
            if !ok { continue; }

            let mut t3 = self.terms[a].clone();
            *t3.mode_mut(m0) = self.terms[a].mode(m0).clone();
            *t3.mode_mut(m1) = self.terms[b].mode(m1).clone();
            *t3.mode_mut(m2) = new_c_m2;
            *self.terms[a].mode_mut(m1) = new_a_m1;
            *self.terms[b].mode_mut(m0) = new_b_m0;
            r_normalize(&mut self.terms[a], mode, max_num);
            r_normalize(&mut self.terms[b], mode, max_num);
            r_normalize(&mut t3, mode, max_num);
            self.terms.push(t3);
            return true;
        }
        false
    }
}

// =============================================================================
// Spec Parsing & Multi-Core Driver
// =============================================================================

struct Spec {
    name: String,
    du: usize,
    dv: usize,
    dw: usize,
    target_rank: usize,
    mode: RingMode,
    max_num: i64,
    steps_per_worker: usize,
    workers: usize,
    seed: u64,
    entries: Vec<(usize, usize, usize, Rat)>,
    init_terms: Vec<(Vec<Rat>, Vec<Rat>, Vec<Rat>)>,
}

fn parse_rat_tok(tok: &str) -> Rat {
    if let Some((a, b)) = tok.split_once('/') {
        Rat::new(a.parse().unwrap(), b.parse().unwrap())
    } else {
        Rat::new(tok.parse().unwrap(), 1)
    }
}

fn parse_spec(text: &str) -> Spec {
    let mut name = String::from("unnamed");
    let mut du = 0; let mut dv = 0; let mut dw = 0;
    let mut target_rank = 1;
    let mut mode = RingMode::Int;
    let mut max_num = 2i64;
    let mut steps_per_worker = 200_000usize;
    let mut workers = 10usize;
    let mut seed = 2026u64;
    let mut entries = Vec::new();
    let mut init_terms = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let p: Vec<&str> = line.split_whitespace().collect();
        match p[0] {
            "name" => name = p[1..].join(" "),
            "dims" => { du = p[1].parse().unwrap(); dv = p[2].parse().unwrap(); dw = p[3].parse().unwrap(); }
            "target_rank" => target_rank = p[1].parse().unwrap(),
            "mode" => mode = RingMode::from_str(p[1]),
            "max_num" => max_num = p[1].parse().unwrap(),
            "steps" => steps_per_worker = p[1].parse().unwrap(),
            "workers" => workers = p[1].parse().unwrap(),
            "seed" => seed = p[1].parse().unwrap(),
            "e" => {
                let i = p[1].parse().unwrap();
                let j = p[2].parse().unwrap();
                let k = p[3].parse().unwrap();
                let n: i64 = p[4].parse().unwrap();
                let d: i64 = if p.len() > 5 { p[5].parse().unwrap() } else { 1 };
                entries.push((i, j, k, Rat::new(n, d)));
            }
            "t" => {
                // Seed term: `t u0..u_{du-1} | v0..v_{dv-1} | w0..w_{dw-1}`
                let u: Vec<Rat> = p[1..1 + du].iter().map(|s| parse_rat_tok(s)).collect();
                let v: Vec<Rat> = p[1 + du..1 + du + dv].iter().map(|s| parse_rat_tok(s)).collect();
                let w: Vec<Rat> = p[1 + du + dv..1 + du + dv + dw].iter().map(|s| parse_rat_tok(s)).collect();
                init_terms.push((u, v, w));
            }
            _ => {}
        }
    }
    Spec { name, du, dv, dw, target_rank, mode, max_num, steps_per_worker, workers, seed, entries, init_terms }
}

fn run_int_engine(spec: &Spec) {
    let t0 = Instant::now();
    let mut dense = vec![0i64; spec.du * spec.dv * spec.dw];
    for &(i, j, k, r) in &spec.entries {
        assert!(r.d == 1, "int mode requires integer tensor entries");
        dense[(i * spec.dv + j) * spec.dw + k] += r.n;
    }
    let mut terms = Vec::new();
    if !spec.init_terms.is_empty() {
        for (u, v, w) in &spec.init_terms {
            assert!(u.iter().all(|r| r.d == 1) && v.iter().all(|r| r.d == 1) && w.iter().all(|r| r.d == 1));
            terms.push(ITerm {
                u: u.iter().map(|r| r.n as i32).collect(),
                v: v.iter().map(|r| r.n as i32).collect(),
                w: w.iter().map(|r| r.n as i32).collect(),
            });
        }
    } else {
        for i in 0..spec.du {
            for j in 0..spec.dv {
                let base = (i * spec.dv + j) * spec.dw;
                let mut w = vec![0i32; spec.dw];
                let mut has_nz = false;
                for k in 0..spec.dw {
                    if dense[base + k] != 0 {
                        w[k] = dense[base + k] as i32;
                        has_nz = true;
                    }
                }
                if has_nz {
                    let mut u = vec![0i32; spec.du];
                    let mut v = vec![0i32; spec.dv];
                    u[i] = 1;
                    v[j] = 1;
                    terms.push(ITerm { u, v, w });
                }
            }
        }
    }
    let init = IDecomp { terms, du: spec.du, dv: spec.dv, dw: spec.dw };
    assert!(init.verify_exact(&dense), "Initial seed decomposition failed exact tensor check!");
    let init_rank = init.rank();
    let init_nnz = init.total_nnz();
    let max_num = spec.max_num as i32;

    let best_rank = Arc::new(AtomicUsize::new(init_rank));
    // Elite pool of up to 8 diverse best-rank decompositions!
    let pool: Arc<Mutex<Vec<(usize, usize, IDecomp)>>> = Arc::new(Mutex::new(vec![(init_rank, init_nnz, init.clone())]));
    let total_steps = Arc::new(AtomicUsize::new(0));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let target_arc = Arc::new(dense);

    thread::scope(|s| {
        for wid in 0..spec.workers {
            let best_rank = Arc::clone(&best_rank);
            let pool = Arc::clone(&pool);
            let total_steps = Arc::clone(&total_steps);
            let stop_flag = Arc::clone(&stop_flag);
            let target_ref = Arc::clone(&target_arc);
            let start = init.clone();
            let target_r = spec.target_rank;
            let steps = spec.steps_per_worker;
            let w_seed = spec.seed.wrapping_add((wid as u64).wrapping_mul(0x517CC1B727220A95));

            s.spawn(move || {
                let mut rng = Rng64::new(w_seed);
                let mut cur = start.clone();
                cur.reduce_all(max_num);
                let mut since_improve = 0usize;
                let max_uphill = init_rank + 2;

                let mut step = 0usize;
                while step < steps {
                    if stop_flag.load(Ordering::Relaxed) { break; }
                    step += 1;
                    let cur_best = best_rank.load(Ordering::Relaxed);
                    let dyn_uphill = (cur_best + 2).min(max_uphill);

                    if since_improve > 4000 {
                        let pguard = pool.lock().unwrap();
                        let pick = &pguard[rng.usize(pguard.len())];
                        cur = pick.2.clone();
                        drop(pguard);
                        if rng.f64() < 0.65 {
                            if cur.try_plus_or_split(&mut rng, max_num, dyn_uphill) {
                                // Walk 12 flips BEFORE reducing so the plus/split move explores a new basin!
                                for _ in 0..12 { cur.try_random_flip(&mut rng, max_num, false); }
                            }
                        }
                        since_improve = 0;
                    } else if since_improve > 0 && since_improve % 1200 == 0 && cur.rank() <= cur_best + 1 {
                        if cur.try_plus_or_split(&mut rng, max_num, dyn_uphill) {
                            for _ in 0..10 { cur.try_random_flip(&mut rng, max_num, false); }
                        }
                    }

                    if !cur.try_random_flip(&mut rng, max_num, false) {
                        if cur.try_plus_or_split(&mut rng, max_num, dyn_uphill) {
                            for _ in 0..6 { cur.try_random_flip(&mut rng, max_num, false); }
                        }
                    }
                    let did_red = cur.reduce_all(max_num);
                    if did_red {
                        since_improve = 0;
                        let r = cur.rank();
                        let gb = best_rank.load(Ordering::Relaxed);
                        if r <= gb {
                            if cur.verify_exact(&target_ref) {
                                let nnz = cur.total_nnz();
                                let mut pguard = pool.lock().unwrap();
                                if r < pguard[0].0 {
                                    pguard.clear();
                                    pguard.push((r, nnz, cur.clone()));
                                    best_rank.store(r, Ordering::Relaxed);
                                    if r <= target_r {
                                        stop_flag.store(true, Ordering::Relaxed);
                                    }
                                } else if r == pguard[0].0 {
                                    if pguard.len() < 8 {
                                        pguard.push((r, nnz, cur.clone()));
                                        pguard.sort_by_key(|x| x.1);
                                    } else if nnz < pguard.last().unwrap().1 {
                                        pguard.pop();
                                        pguard.push((r, nnz, cur.clone()));
                                        pguard.sort_by_key(|x| x.1);
                                    }
                                }
                            }
                        }
                    } else {
                        since_improve += 1;
                    }
                }
                total_steps.fetch_add(step, Ordering::Relaxed);
            });
        }
    });

    // Post-discovery sparsification minimizing total additions!
    let mut final_d = pool.lock().unwrap()[0].2.clone();
    let mut sp_rng = Rng64::new(spec.seed ^ 0xABCDEF1234567890);
    for _ in 0..8000 {
        let mut trial = final_d.clone();
        if trial.try_random_flip(&mut sp_rng, max_num, true) {
            trial.reduce_all(max_num);
            if trial.rank() <= final_d.rank() && trial.total_nnz() < final_d.total_nnz() && trial.verify_exact(&target_arc) {
                final_d = trial;
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let verified = final_d.verify_exact(&target_arc);
    let steps_done = total_steps.load(Ordering::Relaxed);

    let ivec_json = |v: &[i32]| -> String {
        let items: Vec<String> = v.iter().map(|&x| format!("[{},1]", x)).collect();
        format!("[{}]", items.join(","))
    };
    let terms_json: Vec<String> = final_d.terms.iter().map(|t| {
        format!("{{\"u\":{},\"v\":{},\"w\":{}}}", ivec_json(&t.u), ivec_json(&t.v), ivec_json(&t.w))
    }).collect();

    println!(
        "{{\"name\":{:?},\"mode\":\"int\",\"init_rank\":{},\"final_rank\":{},\"init_nnz\":{},\"final_nnz\":{},\"verified\":{},\"steps\":{},\"elapsed_ms\":{:.2},\"terms\":[{}]}}",
        spec.name, init_rank, final_d.rank(), init_nnz, final_d.total_nnz(), verified, steps_done, elapsed_ms, terms_json.join(",")
    );
}

fn run_rat_engine(spec: &Spec) {
    let t0 = Instant::now();
    let mut dense = vec![Rat::ZERO; spec.du * spec.dv * spec.dw];
    for &(i, j, k, r) in &spec.entries {
        let idx = (i * spec.dv + j) * spec.dw + k;
        dense[idx] = dense[idx].add(r).unwrap();
    }
    let mut terms = Vec::new();
    if !spec.init_terms.is_empty() {
        for (u, v, w) in &spec.init_terms {
            terms.push(RTerm { u: u.clone(), v: v.clone(), w: w.clone() });
        }
    } else {
        for i in 0..spec.du {
            for j in 0..spec.dv {
                let base = (i * spec.dv + j) * spec.dw;
                let mut w = vec![Rat::ZERO; spec.dw];
                let mut has_nz = false;
                for k in 0..spec.dw {
                    if !dense[base + k].is_zero() {
                        w[k] = dense[base + k];
                        has_nz = true;
                    }
                }
                if has_nz {
                    let mut u = vec![Rat::ZERO; spec.du];
                    let mut v = vec![Rat::ZERO; spec.dv];
                    u[i] = Rat::ONE;
                    v[j] = Rat::ONE;
                    terms.push(RTerm { u, v, w });
                }
            }
        }
    }
    let init = RDecomp { terms, du: spec.du, dv: spec.dv, dw: spec.dw };
    assert!(init.verify_exact(&dense), "Initial rational seed decomposition failed exact tensor check!");
    let init_rank = init.rank();
    let init_nnz = init.total_nnz();

    let best_rank = Arc::new(AtomicUsize::new(init_rank));
    let pool: Arc<Mutex<Vec<(usize, usize, RDecomp)>>> = Arc::new(Mutex::new(vec![(init_rank, init_nnz, init.clone())]));
    let total_steps = Arc::new(AtomicUsize::new(0));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let target_arc = Arc::new(dense);

    thread::scope(|s| {
        for wid in 0..spec.workers {
            let best_rank = Arc::clone(&best_rank);
            let pool = Arc::clone(&pool);
            let total_steps = Arc::clone(&total_steps);
            let stop_flag = Arc::clone(&stop_flag);
            let target_ref = Arc::clone(&target_arc);
            let start = init.clone();
            let mode = spec.mode;
            let max_num = spec.max_num;
            let target_r = spec.target_rank;
            let steps = spec.steps_per_worker;
            let w_seed = spec.seed.wrapping_add((wid as u64).wrapping_mul(0x517CC1B727220A95));

            s.spawn(move || {
                let mut rng = Rng64::new(w_seed);
                let mut cur = start.clone();
                cur.reduce_all(mode, max_num);
                let mut since_improve = 0usize;
                let max_uphill = init_rank + 2;

                let mut step = 0usize;
                while step < steps {
                    if stop_flag.load(Ordering::Relaxed) { break; }
                    step += 1;
                    let cur_best = best_rank.load(Ordering::Relaxed);
                    let dyn_uphill = (cur_best + 2).min(max_uphill);

                    if since_improve > 4000 {
                        let pguard = pool.lock().unwrap();
                        let pick = &pguard[rng.usize(pguard.len())];
                        cur = pick.2.clone();
                        drop(pguard);
                        if rng.f64() < 0.65 {
                            if cur.try_plus_or_split(&mut rng, mode, max_num, dyn_uphill) {
                                for _ in 0..12 { cur.try_random_flip(&mut rng, mode, max_num, false); }
                            }
                        }
                        since_improve = 0;
                    } else if since_improve > 0 && since_improve % 1200 == 0 && cur.rank() <= cur_best + 1 {
                        if cur.try_plus_or_split(&mut rng, mode, max_num, dyn_uphill) {
                            for _ in 0..10 { cur.try_random_flip(&mut rng, mode, max_num, false); }
                        }
                    }

                    if !cur.try_random_flip(&mut rng, mode, max_num, false) {
                        if cur.try_plus_or_split(&mut rng, mode, max_num, dyn_uphill) {
                            for _ in 0..6 { cur.try_random_flip(&mut rng, mode, max_num, false); }
                        }
                    }
                    if cur.reduce_all(mode, max_num) {
                        since_improve = 0;
                        let r = cur.rank();
                        let gb = best_rank.load(Ordering::Relaxed);
                        if r <= gb && cur.verify_exact(&target_ref) {
                            let nnz = cur.total_nnz();
                            let mut pguard = pool.lock().unwrap();
                            if r < pguard[0].0 {
                                pguard.clear();
                                pguard.push((r, nnz, cur.clone()));
                                best_rank.store(r, Ordering::Relaxed);
                                if r <= target_r {
                                    stop_flag.store(true, Ordering::Relaxed);
                                }
                            } else if r == pguard[0].0 {
                                if pguard.len() < 8 {
                                    pguard.push((r, nnz, cur.clone()));
                                    pguard.sort_by_key(|x| x.1);
                                } else if nnz < pguard.last().unwrap().1 {
                                    pguard.pop();
                                    pguard.push((r, nnz, cur.clone()));
                                    pguard.sort_by_key(|x| x.1);
                                }
                            }
                        }
                    } else {
                        since_improve += 1;
                    }
                }
                total_steps.fetch_add(step, Ordering::Relaxed);
            });
        }
    });

    let mut final_d = pool.lock().unwrap()[0].2.clone();
    let mut sp_rng = Rng64::new(spec.seed ^ 0xABCDEF1234567890);
    for _ in 0..8000 {
        let mut trial = final_d.clone();
        if trial.try_random_flip(&mut sp_rng, spec.mode, spec.max_num, true) {
            trial.reduce_all(spec.mode, spec.max_num);
            if trial.rank() <= final_d.rank() && trial.total_nnz() < final_d.total_nnz() && trial.verify_exact(&target_arc) {
                final_d = trial;
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let verified = final_d.verify_exact(&target_arc);
    let steps_done = total_steps.load(Ordering::Relaxed);
    let rvec_json = |v: &[Rat]| -> String {
        let items: Vec<String> = v.iter().map(|&r| format!("[{},{}]", r.n, r.d)).collect();
        format!("[{}]", items.join(","))
    };
    let terms_json: Vec<String> = final_d.terms.iter().map(|t| {
        format!("{{\"u\":{},\"v\":{},\"w\":{}}}", rvec_json(&t.u), rvec_json(&t.v), rvec_json(&t.w))
    }).collect();
    let mstr = if spec.mode == RingMode::Dyadic { "dyadic" } else { "rat" };
    println!(
        "{{\"name\":{:?},\"mode\":{:?},\"init_rank\":{},\"final_rank\":{},\"init_nnz\":{},\"final_nnz\":{},\"verified\":{},\"steps\":{},\"elapsed_ms\":{:.2},\"terms\":[{}]}}",
        spec.name, mstr, init_rank, final_d.rank(), init_nnz, final_d.total_nnz(), verified, steps_done, elapsed_ms, terms_json.join(",")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input = if args.len() > 1 {
        fs::read_to_string(&args[1]).expect("failed to read spec file")
    } else {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).expect("failed to read stdin");
        s
    };
    let spec = parse_spec(&input);
    match spec.mode {
        RingMode::Int => run_int_engine(&spec),
        RingMode::Dyadic | RingMode::Rat => run_rat_engine(&spec),
    }
}
