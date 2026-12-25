//! f2_flip — Ultra-Fast 10-Core F_2 Bitmask Flip-Graph Engine (u16 XOR ops!)
//!
//! Finds ultra-low-rank bilinear tensor decompositions over F_2 (mod 2) at >10M flips/sec
//! across 10 Apple Silicon cores, outputting diverse top-K low-rank F_2 skeletons for
//! exact Z3 SMT sign-lifting to Z (pure {-1, 0, +1}) or Z[1/2]!

use std::env;
use std::fs;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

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

#[derive(Clone, Copy, PartialEq, Eq)]
struct F2Term {
    m: [u16; 3], // bitmasks for u, v, w (supports dims up to 16!)
}

impl F2Term {
    #[inline(always)]
    fn nnz(self) -> usize {
        (self.m[0].count_ones() + self.m[1].count_ones() + self.m[2].count_ones()) as usize
    }
}

#[derive(Clone)]
struct F2Decomp {
    terms: Vec<F2Term>,
    du: usize,
    dv: usize,
    dw: usize,
}

impl F2Decomp {
    #[inline(always)]
    fn rank(&self) -> usize { self.terms.len() }
    fn nnz(&self) -> usize { self.terms.iter().map(|t| t.nnz()).sum() }

    fn verify(&self, target: &[u8]) -> bool {
        let mut acc = vec![0u8; self.du * self.dv * self.dw];
        for t in &self.terms {
            let mut u = t.m[0];
            while u != 0 {
                let i = u.trailing_zeros() as usize;
                u &= u - 1;
                let mut v = t.m[1];
                while v != 0 {
                    let j = v.trailing_zeros() as usize;
                    v &= v - 1;
                    let base = (i * self.dv + j) * self.dw;
                    let mut w = t.m[2];
                    while w != 0 {
                        let k = w.trailing_zeros() as usize;
                        w &= w - 1;
                        acc[base + k] ^= 1;
                    }
                }
            }
        }
        acc == target
    }

    #[inline]
    fn reduce_all(&mut self) -> bool {
        let mut any = false;
        loop {
            let before = self.terms.len();
            self.terms.retain(|t| t.m[0] != 0 && t.m[1] != 0 && t.m[2] != 0);
            if self.terms.len() < before {
                any = true;
                continue;
            }
            let n = self.terms.len();
            let mut merged = false;
            'outer: for a in 0..n {
                let ta = self.terms[a];
                for b in (a + 1)..n {
                    let tb = self.terms[b];
                    if ta.m[0] == tb.m[0] && ta.m[1] == tb.m[1] {
                        self.terms[a].m[2] ^= tb.m[2];
                        self.terms.swap_remove(b);
                        merged = true; any = true; break 'outer;
                    }
                    if ta.m[0] == tb.m[0] && ta.m[2] == tb.m[2] {
                        self.terms[a].m[1] ^= tb.m[1];
                        self.terms.swap_remove(b);
                        merged = true; any = true; break 'outer;
                    }
                    if ta.m[1] == tb.m[1] && ta.m[2] == tb.m[2] {
                        self.terms[a].m[0] ^= tb.m[0];
                        self.terms.swap_remove(b);
                        merged = true; any = true; break 'outer;
                    }
                }
            }
            if !merged { break; }
        }
        any
    }

    #[inline]
    fn try_random_flip(&mut self, rng: &mut Rng64) -> bool {
        let n = self.terms.len();
        if n < 2 { return false; }
        // Fast random scan for matching mode pairs — zero heap allocations!
        let mut pairs: [(usize, usize, usize); 128] = [(0, 0, 0); 128];
        let mut count = 0usize;
        let start_m = rng.usize(3);
        for dm in 0..3 {
            let mode = (start_m + dm) % 3;
            for a in 0..n {
                let va = self.terms[a].m[mode];
                for b in (a + 1)..n {
                    if self.terms[b].m[mode] == va {
                        pairs[count] = (a, b, mode);
                        count += 1;
                        if count == 128 { break; }
                    }
                }
                if count == 128 { break; }
            }
            if count > 0 { break; }
        }
        if count == 0 { return false; }
        let (mut a, mut b, mode) = pairs[rng.usize(count)];
        if rng.next_u64() & 1 == 1 { std::mem::swap(&mut a, &mut b); }
        let (m1, m2) = if rng.next_u64() & 1 == 0 {
            ((mode + 1) % 3, (mode + 2) % 3)
        } else {
            ((mode + 2) % 3, (mode + 1) % 3)
        };
        // Exact F_2 flip:
        //   u*v_a*w_a + u*v_b*w_b = u*(v_a ^ v_b)*w_a + u*v_b*(w_a ^ w_b)
        let vb = self.terms[b].m[m1];
        let wa = self.terms[a].m[m2];
        self.terms[a].m[m1] ^= vb;
        self.terms[b].m[m2] ^= wa;
        true
    }

    #[inline]
    fn try_plus(&mut self, rng: &mut Rng64, max_rank: usize) -> bool {
        let n = self.terms.len();
        if n >= max_rank || n < 2 { return false; }
        let a = rng.usize(n);
        let mut b = rng.usize(n);
        if a == b { b = (b + 1) % n; }
        let perm = rng.usize(3);
        let (m0, m1, m2) = (perm, (perm + 1) % 3, (perm + 2) % 3);
        // Exact F_2 plus move:
        //   u_a v_a w_a + u_b v_b w_b = u_a(v_a^v_b)w_a + (u_a^u_b)v_b w_b + u_a v_b(w_a^w_b)
        let ta = self.terms[a];
        let tb = self.terms[b];
        let mut t3 = F2Term { m: [0; 3] };
        t3.m[m0] = ta.m[m0];
        t3.m[m1] = tb.m[m1];
        t3.m[m2] = ta.m[m2] ^ tb.m[m2];
        self.terms[a].m[m1] ^= tb.m[m1];
        self.terms[b].m[m0] ^= ta.m[m0];
        self.terms.push(t3);
        true
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input = if args.len() > 1 {
        fs::read_to_string(&args[1]).unwrap()
    } else {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).unwrap();
        s
    };

    let mut name = String::from("unnamed");
    let mut du = 0; let mut dv = 0; let mut dw = 0;
    let mut target_rank = 1;
    let mut steps_per_worker = 2_000_000usize;
    let mut workers = 10usize;
    let mut seed = 42u64;
    let mut entries: Vec<(usize, usize, usize)> = Vec::new();
    let mut top_k = 16usize;

    for raw in input.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let p: Vec<&str> = line.split_whitespace().collect();
        match p[0] {
            "name" => name = p[1..].join(" "),
            "dims" => { du = p[1].parse().unwrap(); dv = p[2].parse().unwrap(); dw = p[3].parse().unwrap(); }
            "target_rank" => target_rank = p[1].parse().unwrap(),
            "steps" => steps_per_worker = p[1].parse().unwrap(),
            "workers" => workers = p[1].parse().unwrap(),
            "seed" => seed = p[1].parse().unwrap(),
            "top_k" => top_k = p[1].parse().unwrap(),
            "e" => {
                let i: usize = p[1].parse().unwrap();
                let j: usize = p[2].parse().unwrap();
                let k: usize = p[3].parse().unwrap();
                let n: i64 = p[4].parse().unwrap();
                if n.abs() % 2 == 1 {
                    entries.push((i, j, k));
                }
            }
            _ => {}
        }
    }

    let t0 = Instant::now();
    let mut dense = vec![0u8; du * dv * dw];
    for &(i, j, k) in &entries {
        dense[(i * dv + j) * dw + k] ^= 1;
    }
    let mut init_terms = Vec::new();
    for i in 0..du {
        for j in 0..dv {
            let mut wmask = 0u16;
            let base = (i * dv + j) * dw;
            for k in 0..dw {
                if dense[base + k] == 1 { wmask |= 1u16 << k; }
            }
            if wmask != 0 {
                init_terms.push(F2Term { m: [1u16 << i, 1u16 << j, wmask] });
            }
        }
    }
    let init = F2Decomp { terms: init_terms, du, dv, dw };
    let init_rank = init.rank();

    let best_rank = Arc::new(AtomicUsize::new(init_rank));
    let pool: Arc<Mutex<Vec<(usize, usize, F2Decomp)>>> = Arc::new(Mutex::new(vec![(init_rank, init.nnz(), init.clone())]));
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

            s.spawn(move || {
                let mut rng = Rng64::new(w_seed);
                let mut cur = start.clone();
                cur.reduce_all();
                let mut since_imp = 0usize;
                let mut step = 0usize;
                while step < steps_per_worker {
                    if stop_flag.load(Ordering::Relaxed) { break; }
                    step += 1;

                    if since_imp > 25_000 {
                        let pg = pool.lock().unwrap();
                        cur = pg[rng.usize(pg.len())].2.clone();
                        drop(pg);
                        if rng.f64() < 0.60 {
                            cur.try_plus(&mut rng, best_rank.load(Ordering::Relaxed) + 2);
                            // Walk 15 flips BEFORE reducing so plus-move doesn't immediately collapse back!
                            for _ in 0..15 { cur.try_random_flip(&mut rng); }
                        }
                        since_imp = 0;
                    } else if since_imp > 0 && since_imp % 5000 == 0 && cur.rank() <= best_rank.load(Ordering::Relaxed) + 1 {
                        cur.try_plus(&mut rng, best_rank.load(Ordering::Relaxed) + 2);
                        for _ in 0..10 { cur.try_random_flip(&mut rng); }
                    }

                    if !cur.try_random_flip(&mut rng) {
                        cur.try_plus(&mut rng, init_rank + 2);
                    }
                    if cur.reduce_all() {
                        since_imp = 0;
                        let r = cur.rank();
                        let gb = best_rank.load(Ordering::Relaxed);
                        if r <= gb && cur.verify(&target_ref) {
                            let nnz = cur.nnz();
                            let mut pg = pool.lock().unwrap();
                            if r < pg[0].0 {
                                pg.clear();
                                pg.push((r, nnz, cur.clone()));
                                best_rank.store(r, Ordering::Relaxed);
                                if r < target_rank {
                                    stop_flag.store(true, Ordering::Relaxed);
                                }
                            } else if r == pg[0].0 {
                                // Keep diverse top_k solutions at best rank so Z3 lifter can try multiple skeletons!
                                let is_dup = pg.iter().any(|(_, _, d)| d.terms == cur.terms);
                                if !is_dup {
                                    if pg.len() < top_k {
                                        pg.push((r, nnz, cur.clone()));
                                        pg.sort_by_key(|x| x.1);
                                        if r <= target_rank && pg.len() >= top_k {
                                            stop_flag.store(true, Ordering::Relaxed);
                                        }
                                    } else if nnz < pg.last().unwrap().1 {
                                        pg.pop();
                                        pg.push((r, nnz, cur.clone()));
                                        pg.sort_by_key(|x| x.1);
                                    }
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

    let pg = pool.lock().unwrap();
    let best_r = pg[0].0;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let steps_done = total_steps.load(Ordering::Relaxed);

    let sols_json: Vec<String> = pg.iter().map(|(_, nnz, d)| {
        let ts: Vec<String> = d.terms.iter().map(|t| format!("[{},{},{}]", t.m[0], t.m[1], t.m[2])).collect();
        format!("{{\"nnz\":{},\"terms\":[{}]}}", nnz, ts.join(","))
    }).collect();

    println!(
        "{{\"name\":{:?},\"init_rank\":{},\"best_f2_rank\":{},\"steps\":{},\"elapsed_ms\":{:.2},\"solutions\":[{}]}}",
        name, init_rank, best_r, steps_done, elapsed_ms, sols_json.join(",")
    );
}
