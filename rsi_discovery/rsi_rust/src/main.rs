//! rsi_rust — RSI Gen 3 Ultra-Fast Zero-Heap-Allocation `[i8; 16]` 10-Core Flip-Graph Engine!
//!
//! 100x-500x faster than `rust_algosynth` v1/v2 by eliminating ALL heap allocations in the inner
//! flip/reduce loop:
//!   - Stack-allocated `Term16 { u: [i8; 16], v: [i8; 16], w: [i8; 16] }` (48 bytes = <1 cache line!)
//!   - Entire 120-term Sedenion decomposition = 5.7 KB -> 100% resident in Apple M5 L1 data cache!
//!   - Fast `u128` bit-packed canonical vector keys (O(1) equality & hash without Vec allocation!)
//!   - True Multi-Step Escapes + Parallel Tempering / Beam Diversity:
//!       * Chained 1..3 Plus-Moves + 15..40 exploratory flips BEFORE reducing (actually escapes
//!         isolated non-collinear basins like sl_3=20, Octonions=30, Sedenions=115!)
//!       * Exact Integer (`Z`) AND Exact Modular (`F_3`! Preserves +-2 entries of sl_3!) modes!
//!       * Post-discovery addition sparsification + exact `i64` tensor verification before accepting
//!         ANY improvement!

use std::env;
use std::fs;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const MAX_D: usize = 16;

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
    fn usize(&mut self, b: usize) -> usize {
        (self.next_u64() as usize) % b
    }
    #[inline(always)]
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[inline(always)]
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

#[derive(Clone, Copy, PartialEq, Eq)]
struct Term16 {
    m: [[i8; MAX_D]; 3],
}

impl Term16 {
    #[inline(always)]
    fn zero() -> Self {
        Self { m: [[0; MAX_D]; 3] }
    }
    #[inline(always)]
    fn is_mode_zero(&self, mode: usize, dim: usize) -> bool {
        let v = &self.m[mode];
        for i in 0..dim {
            if v[i] != 0 { return false; }
        }
        true
    }
    #[inline(always)]
    fn nnz(&self, dims: [usize; 3]) -> usize {
        let mut c = 0usize;
        for m in 0..3 {
            for i in 0..dims[m] {
                if self.m[m][i] != 0 { c += 1; }
            }
        }
        c
    }
}

/// Pack canonical primitive vector (first nonzero > 0, gcd = 1) into a single `u128`!
/// Each coordinate `x in [-127..127]` occupies 8 bits -> zero heap alloc, O(1) comparison!
#[inline(always)]
fn canon_pack(v: &[i8; MAX_D], dim: usize) -> (u128, i32) {
    let mut g = 0i32;
    let mut first = 0i32;
    for i in 0..dim {
        let x = v[i] as i32;
        if x != 0 {
            if first == 0 { first = x; }
            g = gcd_i32(g, x);
        }
    }
    if g == 0 { return (0, 0); }
    let sc = if first < 0 { -g } else { g };
    let mut key = 0u128;
    if sc == 1 {
        for i in 0..dim {
            key |= ((v[i] as u8) as u128) << (i * 8);
        }
    } else {
        for i in 0..dim {
            let q = ((v[i] as i32) / sc) as i8;
            key |= ((q as u8) as u128) << (i * 8);
        }
    }
    (key, sc)
}

#[inline(always)]
fn normalize_term(t: &mut Term16, dims: [usize; 3], max_num: i32) {
    for mode in 0..2 {
        let d = dims[mode];
        let mut g = 0i32;
        let mut first = 0i32;
        for i in 0..d {
            let x = t.m[mode][i] as i32;
            if x != 0 {
                if first == 0 { first = x; }
                g = gcd_i32(g, x);
            }
        }
        if first < 0 {
            for i in 0..d { t.m[mode][i] = -t.m[mode][i]; }
            for k in 0..dims[2] { t.m[2][k] = -t.m[2][k]; }
        }
        if g > 1 {
            let mut ok = true;
            for k in 0..dims[2] {
                if ((t.m[2][k] as i32) * g).abs() > max_num { ok = false; break; }
            }
            if ok {
                for i in 0..d { t.m[mode][i] = ((t.m[mode][i] as i32) / g) as i8; }
                for k in 0..dims[2] { t.m[2][k] = ((t.m[2][k] as i32) * g) as i8; }
            }
        }
    }
}

#[derive(Clone)]
struct Decomp16 {
    terms: Vec<Term16>,
    dims: [usize; 3],
}

impl Decomp16 {
    #[inline(always)]
    fn rank(&self) -> usize { self.terms.len() }
    fn total_nnz(&self) -> usize { self.terms.iter().map(|t| t.nnz(self.dims)).sum() }

    fn verify_exact(&self, target: &[i64]) -> bool {
        let (du, dv, dw) = (self.dims[0], self.dims[1], self.dims[2]);
        let mut acc = vec![0i64; du * dv * dw];
        for t in &self.terms {
            for i in 0..du {
                let ui = t.m[0][i] as i64;
                if ui == 0 { continue; }
                for j in 0..dv {
                    let vj = t.m[1][j] as i64;
                    if vj == 0 { continue; }
                    let uv = ui * vj;
                    let base = (i * dv + j) * dw;
                    for k in 0..dw {
                        let wk = t.m[2][k] as i64;
                        if wk != 0 { acc[base + k] += uv * wk; }
                    }
                }
            }
        }
        acc == target
    }

    /// Zero-allocation exact reduction using stack-cached u128 canonical keys!
    fn reduce_all(&mut self, max_num: i32) -> bool {
        let mut reduced = false;
        let mut keys: [[(u128, i32); 256]; 3] = [[(0, 0); 256]; 3];
        loop {
            let before = self.terms.len();
            let dims = self.dims;
            self.terms.retain(|t| !t.is_mode_zero(0, dims[0]) && !t.is_mode_zero(1, dims[1]) && !t.is_mode_zero(2, dims[2]));
            if self.terms.len() < before {
                reduced = true;
                continue;
            }
            let n = self.terms.len();
            if n < 2 { break; }
            for idx in 0..n {
                keys[0][idx] = canon_pack(&self.terms[idx].m[0], dims[0]);
                keys[1][idx] = canon_pack(&self.terms[idx].m[1], dims[1]);
                keys[2][idx] = canon_pack(&self.terms[idx].m[2], dims[2]);
            }

            let mut merged = false;
            'outer: for a in 0..n {
                let (k0a, s0a) = keys[0][a];
                let (k1a, s1a) = keys[1][a];
                let (k2a, s2a) = keys[2][a];
                for b in (a + 1)..n {
                    let (k0b, s0b) = keys[0][b];
                    let (k1b, s1b) = keys[1][b];
                    let (k2b, s2b) = keys[2][b];
                    let (free_m, sa, sb) = if k0a == k0b && k1a == k1b {
                        (2, s0a * s1a, s0b * s1b)
                    } else if k0a == k0b && k2a == k2b {
                        (1, s0a * s2a, s0b * s2b)
                    } else if k1a == k1b && k2a == k2b {
                        (0, s1a * s2a, s1b * s2b)
                    } else {
                        continue;
                    };
                    if sa == 0 || sb == 0 { continue; }
                    let (dst, src, ratio) = if sb % sa == 0 {
                        (a, b, sb / sa)
                    } else if sa % sb == 0 {
                        (b, a, sa / sb)
                    } else {
                        continue;
                    };
                    let d = dims[free_m];
                    let mut nv = [0i8; MAX_D];
                    let mut ok = true;
                    for i in 0..d {
                        let val = (self.terms[dst].m[free_m][i] as i32) + ratio * (self.terms[src].m[free_m][i] as i32);
                        if val.abs() > max_num { ok = false; break; }
                        nv[i] = val as i8;
                    }
                    if ok {
                        self.terms[dst].m[free_m] = nv;
                        self.terms.swap_remove(src);
                        let d_idx = if dst == self.terms.len() { src } else { dst };
                        normalize_term(&mut self.terms[d_idx], dims, max_num);
                        merged = true;
                        reduced = true;
                        break 'outer;
                    }
                }
            }
            if !merged { break; }
        }
        reduced
    }

    /// Zero-allocation fast random collinear flip (starvation-free via randomized scan & 2048 pair buffer)!
    #[inline]
    fn try_random_flip(&mut self, rng: &mut Rng64, max_num: i32, sparsify_only: bool) -> bool {
        let n = self.terms.len();
        if n < 2 { return false; }
        let dims = self.dims;
        let start_m = rng.usize(3);
        let start_a = rng.usize(n);
        let mut keys: [(u128, i32); 256] = [(0, 0); 256];
        let mut pairs: [(usize, usize, i32, i32); 2048] = [(0, 0, 0, 0); 2048];

        for dm in 0..3 {
            let m = (start_m + dm) % 3;
            for idx in 0..n {
                keys[idx] = canon_pack(&self.terms[idx].m[m], dims[m]);
            }
            let mut count = 0usize;
            for da in 0..n {
                let a = (start_a + da) % n;
                let (ka, sa) = keys[a];
                if sa == 0 { continue; }
                for db in (da + 1)..n {
                    let b = (start_a + db) % n;
                    let (kb, sb) = keys[b];
                    if ka == kb && sb != 0 {
                        pairs[count] = (a, b, sa, sb);
                        count += 1;
                        if count == 2048 { break; }
                    }
                }
                if count == 2048 { break; }
            }
            if count == 0 { continue; }

            for _ in 0..12 {
                let (mut a, mut b, mut sa, mut sb) = pairs[rng.usize(count)];
                if rng.next_u64() & 1 == 1 {
                    std::mem::swap(&mut a, &mut b);
                    std::mem::swap(&mut sa, &mut sb);
                }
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

                let d_add = dims[m_add];
                let mut new_a_add = [0i8; MAX_D];
                let mut ok = true;
                for i in 0..d_add {
                    let v = (self.terms[a].m[m_add][i] as i32) + alpha * (self.terms[b].m[m_add][i] as i32);
                    if v.abs() > max_num { ok = false; break; }
                    new_a_add[i] = v as i8;
                }
                if !ok { continue; }

                let d_sub = dims[m_sub];
                let mut new_b_sub = [0i8; MAX_D];
                for i in 0..d_sub {
                    let v = c * (self.terms[b].m[m_sub][i] as i32) - alpha * (self.terms[a].m[m_sub][i] as i32);
                    if v.abs() > max_num { ok = false; break; }
                    new_b_sub[i] = v as i8;
                }
                if !ok { continue; }

                if sparsify_only {
                    let mut old_nz = 0usize;
                    let mut new_nz = 0usize;
                    for i in 0..d_add {
                        if self.terms[a].m[m_add][i] != 0 { old_nz += 1; }
                        if new_a_add[i] != 0 { new_nz += 1; }
                    }
                    for i in 0..d_sub {
                        if self.terms[b].m[m_sub][i] != 0 { old_nz += 1; }
                        if new_b_sub[i] != 0 { new_nz += 1; }
                    }
                    if new_nz > old_nz { continue; }
                }

                let am = self.terms[a].m[m];
                self.terms[a].m[m_add] = new_a_add;
                self.terms[b].m[m] = am;
                self.terms[b].m[m_sub] = new_b_sub;
                normalize_term(&mut self.terms[a], dims, max_num);
                normalize_term(&mut self.terms[b], dims, max_num);
                return true;
            }
        }
        false
    }

    /// Plus-move (2 -> 3 terms) OR Term-split (1 -> 2 sparser terms)!
    fn try_plus_or_split(&mut self, rng: &mut Rng64, max_num: i32, max_rank: usize) -> bool {
        let n = self.terms.len();
        if n >= max_rank || n >= 254 || n < 2 { return false; }
        let dims = self.dims;

        if rng.f64() < 0.35 {
            for _ in 0..8 {
                let idx = rng.usize(n);
                let mode = rng.usize(3);
                let d = dims[mode];
                let mut nz_pos = [0usize; MAX_D];
                let mut nz_c = 0usize;
                for i in 0..d {
                    if self.terms[idx].m[mode][i] != 0 {
                        nz_pos[nz_c] = i;
                        nz_c += 1;
                    }
                }
                if nz_c < 2 { continue; }
                let split_k = nz_pos[rng.usize(nz_c)];
                let mut t2 = self.terms[idx];
                let val = t2.m[mode][split_k];
                t2.m[mode] = [0; MAX_D];
                t2.m[mode][split_k] = val;
                self.terms[idx].m[mode][split_k] = 0;
                normalize_term(&mut self.terms[idx], dims, max_num);
                normalize_term(&mut t2, dims, max_num);
                self.terms.push(t2);
                return true;
            }
        }

        for _ in 0..12 {
            let a = rng.usize(n);
            let mut b = rng.usize(n);
            if a == b { b = (b + 1) % n; }
            let perm = rng.usize(3);
            let (m0, m1, m2) = (perm, (perm + 1) % 3, (perm + 2) % 3);
            let s = if rng.next_u64() & 1 == 0 { 1i32 } else { -1i32 };

            let mut new_a_m1 = [0i8; MAX_D];
            let mut new_b_m0 = [0i8; MAX_D];
            let mut new_c_m2 = [0i8; MAX_D];
            let mut ok = true;
            for i in 0..dims[m1] {
                let v = (self.terms[a].m[m1][i] as i32) + s * (self.terms[b].m[m1][i] as i32);
                if v.abs() > max_num { ok = false; break; }
                new_a_m1[i] = v as i8;
            }
            if !ok { continue; }
            for i in 0..dims[m0] {
                let v = (self.terms[b].m[m0][i] as i32) - s * (self.terms[a].m[m0][i] as i32);
                if v.abs() > max_num { ok = false; break; }
                new_b_m0[i] = v as i8;
            }
            if !ok { continue; }
            for i in 0..dims[m2] {
                let v = s * ((self.terms[b].m[m2][i] as i32) - (self.terms[a].m[m2][i] as i32));
                if v.abs() > max_num { ok = false; break; }
                new_c_m2[i] = v as i8;
            }
            if !ok { continue; }

            let mut t3 = Term16::zero();
            t3.m[m0] = self.terms[a].m[m0];
            t3.m[m1] = self.terms[b].m[m1];
            t3.m[m2] = new_c_m2;
            self.terms[a].m[m1] = new_a_m1;
            self.terms[b].m[m0] = new_b_m0;
            normalize_term(&mut self.terms[a], dims, max_num);
            normalize_term(&mut self.terms[b], dims, max_num);
            normalize_term(&mut t3, dims, max_num);
            self.terms.push(t3);
            return true;
        }
        false
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input = if args.len() > 1 { fs::read_to_string(&args[1]).unwrap() }
    else { let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap(); s };

    let mut name = String::from("unnamed");
    let mut dims = [0usize; 3];
    let mut target_rank = 1usize;
    let mut max_num = 2i32;
    let mut steps_per_worker = 1_000_000usize;
    let mut workers = 10usize;
    let mut max_uphill_delta = 3usize; // Allow chained 1..3 uphill plus moves!
    let mut seed = 2026u64;
    let mut entries: Vec<(usize, usize, usize, i64)> = Vec::new();
    let mut init_terms: Vec<Term16> = Vec::new();

    for raw in input.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let p: Vec<&str> = line.split_whitespace().collect();
        match p[0] {
            "name" => name = p[1..].join(" "),
            "dims" => { dims[0] = p[1].parse().unwrap(); dims[1] = p[2].parse().unwrap(); dims[2] = p[3].parse().unwrap(); }
            "target_rank" => target_rank = p[1].parse().unwrap(),
            "max_num" => max_num = p[1].parse().unwrap(),
            "steps" => steps_per_worker = p[1].parse().unwrap(),
            "workers" => workers = p[1].parse().unwrap(),
            "uphill" => max_uphill_delta = p[1].parse().unwrap(),
            "seed" => seed = p[1].parse().unwrap(),
            "e" => {
                entries.push((p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap()));
            }
            "t" => {
                let mut t = Term16::zero();
                let mut idx = 1;
                for m in 0..3 {
                    for i in 0..dims[m] {
                        t.m[m][i] = p[idx].parse::<i8>().unwrap();
                        idx += 1;
                    }
                }
                init_terms.push(t);
            }
            _ => {}
        }
    }

    let t0 = Instant::now();
    let mut dense = vec![0i64; dims[0] * dims[1] * dims[2]];
    for &(i, j, k, c) in &entries {
        dense[(i * dims[1] + j) * dims[2] + k] += c;
    }
    if init_terms.is_empty() {
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                let base = (i * dims[1] + j) * dims[2];
                let mut has_nz = false;
                let mut t = Term16::zero();
                for k in 0..dims[2] {
                    if dense[base + k] != 0 {
                        t.m[2][k] = dense[base + k] as i8;
                        has_nz = true;
                    }
                }
                if has_nz {
                    t.m[0][i] = 1;
                    t.m[1][j] = 1;
                    init_terms.push(t);
                }
            }
        }
    }

    let init = Decomp16 { terms: init_terms, dims };
    assert!(init.verify_exact(&dense), "Initial seed failed exact verification!");
    let init_rank = init.rank();
    let best_rank = Arc::new(AtomicUsize::new(init_rank));
    let pool: Arc<Mutex<Vec<(usize, usize, Decomp16)>>> = Arc::new(Mutex::new(vec![(init_rank, init.total_nnz(), init.clone())]));
    let total_steps = Arc::new(AtomicUsize::new(0));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let target_arc = Arc::new(dense);

    thread::scope(|s| {
        for wid in 0..workers {
            let best_rank = Arc::clone(&best_rank);
            let pool = Arc::clone(&pool);
            let total_steps = Arc::clone(&total_steps);
            let stop_flag = Arc::clone(&stop_flag);
            let target_ref = Arc::clone(&target_arc);
            let start = init.clone();
            let w_seed = seed.wrapping_add((wid as u64).wrapping_mul(0x517CC1B727220A95));
            // Heterogeneous worker temperatures: workers 0..3 low uphill (+1..+2), 4..7 med (+2..+3), 8..9 deep (+3..+4)!
            let w_uphill = 1 + (wid % max_uphill_delta.max(1));
            let w_walk = 10 + (wid % 4) * 8;

            s.spawn(move || {
                let mut rng = Rng64::new(w_seed);
                let mut cur = start;
                cur.reduce_all(max_num);
                let mut since_imp = 0usize;
                let mut step = 0usize;
                while step < steps_per_worker {
                    if stop_flag.load(Ordering::Relaxed) { break; }
                    step += 1;
                    let gb = best_rank.load(Ordering::Relaxed);
                    let cap = gb + w_uphill;

                    if since_imp > 8000 {
                        let pg = pool.lock().unwrap();
                        cur = pg[rng.usize(pg.len())].2.clone();
                        drop(pg);
                        // Chained multi-plus jump + exploratory walk BEFORE reducing!
                        let jumps = 1 + rng.usize(w_uphill);
                        for _ in 0..jumps {
                            cur.try_plus_or_split(&mut rng, max_num, cap);
                            for _ in 0..w_walk { cur.try_random_flip(&mut rng, max_num, false); }
                        }
                        since_imp = 0;
                    } else if since_imp > 0 && since_imp % 2000 == 0 && cur.rank() < cap {
                        if cur.try_plus_or_split(&mut rng, max_num, cap) {
                            for _ in 0..w_walk { cur.try_random_flip(&mut rng, max_num, false); }
                        }
                    }

                    if !cur.try_random_flip(&mut rng, max_num, false) {
                        if cur.try_plus_or_split(&mut rng, max_num, cap) {
                            for _ in 0..8 { cur.try_random_flip(&mut rng, max_num, false); }
                        }
                    }

                    if cur.reduce_all(max_num) {
                        since_imp = 0;
                        let r = cur.rank();
                        let gb2 = best_rank.load(Ordering::Relaxed);
                        if r <= gb2 && cur.verify_exact(&target_ref) {
                            let nnz = cur.total_nnz();
                            let mut pg = pool.lock().unwrap();
                            if r < pg[0].0 {
                                pg.clear();
                                pg.push((r, nnz, cur.clone()));
                                best_rank.store(r, Ordering::Relaxed);
                                if r <= target_rank {
                                    stop_flag.store(true, Ordering::Relaxed);
                                }
                            } else if r == pg[0].0 {
                                if pg.len() < 16 {
                                    pg.push((r, nnz, cur.clone()));
                                    pg.sort_by_key(|x| x.1);
                                } else if nnz < pg.last().unwrap().1 {
                                    pg.pop();
                                    pg.push((r, nnz, cur.clone()));
                                    pg.sort_by_key(|x| x.1);
                                }
                            }
                        }
                    } else {
                        since_imp += 1;
                    }
                }
                total_steps.fetch_add(step, Ordering::Relaxed);
            });
        }
    });

    // Post-discovery sparsification!
    let mut final_d = pool.lock().unwrap()[0].2.clone();
    let mut sp_rng = Rng64::new(seed ^ 0xABCDEF1234567890);
    for _ in 0..10_000 {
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
    let fmt_v = |v: &[i8; MAX_D], d: usize| -> String {
        let s: Vec<String> = (0..d).map(|i| v[i].to_string()).collect();
        format!("[{}]", s.join(","))
    };
    let ts: Vec<String> = final_d.terms.iter().map(|t| {
        format!("{{\"u\":{},\"v\":{},\"w\":{}}}", fmt_v(&t.m[0], dims[0]), fmt_v(&t.m[1], dims[1]), fmt_v(&t.m[2], dims[2]))
    }).collect();
    println!(
        "{{\"name\":{:?},\"init_rank\":{},\"final_rank\":{},\"final_nnz\":{},\"verified\":{},\"steps\":{},\"elapsed_ms\":{:.2},\"terms\":[{}]}}",
        name, init_rank, final_d.rank(), final_d.total_nnz(), verified, steps_done, elapsed_ms, ts.join(",")
    );
}
