use algosynth_zk::{bls12_381, bn254, goldilocks, koalabear};
use std::hint::black_box;
use std::time::Instant;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn bench_ns<F: FnMut()>(iters: u64, mut f: F) -> f64 {
    for _ in 0..(iters / 10).max(100) { f(); }
    let t0 = Instant::now();
    for _ in 0..iters { f(); }
    t0.elapsed().as_nanos() as f64 / (iters as f64)
}

fn main() {
    println!("==============================================================================================================");
    println!("ALGOSYNTH-ZK — REAL APPLE M5 COMPILED RUST (`-O3 -C target-cpu=native`) CRYPTOGRAPHIC EXTENSION BENCHMARKS");
    println!("==============================================================================================================");

    // 1. BLS12-381 (381-bit prime, 6 limbs)
    {
        use bls12_381::*;
        let mut st = 0x1234_5678_9abc_def0_u64;
        let mut rfp = || {
            let mut l = [0u64; 6];
            for i in 0..6 { l[i] = next_u64(&mut st); }
            l[5] &= 0x0fff_ffff_ffff_ffff;
            Fp::from_raw_limbs(l)
        };
        let mut r12 = || Fp12 {
            c0: Fp6 { c0: Fp2::new(rfp(), rfp()), c1: Fp2::new(rfp(), rfp()), c2: Fp2::new(rfp(), rfp()) },
            c1: Fp6 { c0: Fp2::new(rfp(), rfp()), c1: Fp2::new(rfp(), rfp()), c2: Fp2::new(rfp(), rfp()) },
        };
        let a = r12();
        let b = r12();
        assert_eq!(a.mul_imag_toom3_45(b), a.mul_karatsuba_54(b));
        assert_eq!(a.mul_cyclotomic_toom6_33(b), a.mul_karatsuba_54(b));
        assert_eq!(a.sqr_imag_toom3_30(), a.sqr_karatsuba_36());
        assert_eq!(a.sqr_cyclotomic_toom6_22(), a.sqr_karatsuba_36());

        let n = 400_000u64;
        let ns_fp = bench_ns(2_000_000, || { black_box(black_box(a.c0.c0.c0).mul(black_box(b.c0.c0.c0))); });
        let ns_d5 = bench_ns(2_000_000, || { black_box(black_box(a.c0.c0.c0).div5()); });
        let ns_54 = bench_ns(n, || { black_box(black_box(a).mul_karatsuba_54(black_box(b))); });
        let ns_45 = bench_ns(n, || { black_box(black_box(a).mul_imag_toom3_45(black_box(b))); });
        let ns_33 = bench_ns(n, || { black_box(black_box(a).mul_cyclotomic_toom6_33(black_box(b))); });
        let ns_s36 = bench_ns(n, || { black_box(black_box(a).sqr_karatsuba_36()); });
        let ns_s30 = bench_ns(n, || { black_box(black_box(a).sqr_imag_toom3_30()); });
        let ns_s22 = bench_ns(n, || { black_box(black_box(a).sqr_cyclotomic_toom6_22()); });

        println!("\n[BLS12-381 (381-bit, 6 limbs) — Fp::mul = {ns_fp:.1} ns | Fp::div5 = {ns_d5:.1} ns ({:.1}x cheaper!)]", ns_fp / ns_d5);
        println!("  Fp12::mul  Karatsuba (54 muls, blst/arkworks):  {:7.1} ns  (1.000x baseline)", ns_54);
        println!("  Fp12::mul  Zero-Div3 Imag-Toom3 (45 muls):      {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_45, ns_54 / ns_45, (1.0 - ns_45 / ns_54) * 100.0);
        println!("  Fp12::mul  Cyclotomic Gauss-Toom6 (33 muls):    {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_33, ns_54 / ns_33, (1.0 - ns_33 / ns_54) * 100.0);
        println!("  Fp12::sqr  Karatsuba (36 muls, blst/arkworks):  {:7.1} ns  (1.000x baseline)", ns_s36);
        println!("  Fp12::sqr  Zero-Div3 Imag-Toom3 (30 muls):      {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_s30, ns_s36 / ns_s30, (1.0 - ns_s30 / ns_s36) * 100.0);
        println!("  Fp12::sqr  Cyclotomic Gauss-Toom6 (22 muls):    {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_s22, ns_s36 / ns_s22, (1.0 - ns_s22 / ns_s36) * 100.0);
    }

    // 2. BN254 / alt_bn128 (254-bit prime, 4 limbs)
    {
        use bn254::*;
        let mut st = 0xfeed_face_cafe_babe_u64;
        let mut rfp = || {
            let mut l = [0u64; 4];
            for i in 0..4 { l[i] = next_u64(&mut st); }
            l[3] &= 0x1fff_ffff_ffff_ffff;
            Fp::from_raw_limbs(l)
        };
        let mut r12 = || Fp12 {
            c0: Fp6 { c0: Fp2::new(rfp(), rfp()), c1: Fp2::new(rfp(), rfp()), c2: Fp2::new(rfp(), rfp()) },
            c1: Fp6 { c0: Fp2::new(rfp(), rfp()), c1: Fp2::new(rfp(), rfp()), c2: Fp2::new(rfp(), rfp()) },
        };
        let a = r12();
        let b = r12();
        assert_eq!(a.mul_imag_toom3_45(b), a.mul_karatsuba_54(b));
        assert_eq!(a.mul_cyclotomic_toom6_33(b), a.mul_karatsuba_54(b));
        assert_eq!(a.sqr_imag_toom3_30(), a.sqr_karatsuba_36());
        assert_eq!(a.sqr_cyclotomic_toom6_22(), a.sqr_karatsuba_36());

        let n = 600_000u64;
        let ns_fp = bench_ns(2_000_000, || { black_box(black_box(a.c0.c0.c0).mul(black_box(b.c0.c0.c0))); });
        let ns_d5 = bench_ns(2_000_000, || { black_box(black_box(a.c0.c0.c0).div5()); });
        let ns_54 = bench_ns(n, || { black_box(black_box(a).mul_karatsuba_54(black_box(b))); });
        let ns_45 = bench_ns(n, || { black_box(black_box(a).mul_imag_toom3_45(black_box(b))); });
        let ns_33 = bench_ns(n, || { black_box(black_box(a).mul_cyclotomic_toom6_33(black_box(b))); });
        let ns_s36 = bench_ns(n, || { black_box(black_box(a).sqr_karatsuba_36()); });
        let ns_s30 = bench_ns(n, || { black_box(black_box(a).sqr_imag_toom3_30()); });
        let ns_s22 = bench_ns(n, || { black_box(black_box(a).sqr_cyclotomic_toom6_22()); });

        println!("\n[BN254 / Ethereum alt_bn128 (254-bit, 4 limbs) — Fp::mul = {ns_fp:.1} ns | Fp::div5 = {ns_d5:.1} ns ({:.1}x cheaper!)]", ns_fp / ns_d5);
        println!("  Fp12::mul  Karatsuba (54 muls, standard):       {:7.1} ns  (1.000x baseline)", ns_54);
        println!("  Fp12::mul  Zero-Div3 Imag-Toom3 (45 muls):      {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_45, ns_54 / ns_45, (1.0 - ns_45 / ns_54) * 100.0);
        println!("  Fp12::mul  Cyclotomic Gauss-Toom6 (33 muls):    {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_33, ns_54 / ns_33, (1.0 - ns_33 / ns_54) * 100.0);
        println!("  Fp12::sqr  Karatsuba (36 muls, standard):       {:7.1} ns  (1.000x baseline)", ns_s36);
        println!("  Fp12::sqr  Zero-Div3 Imag-Toom3 (30 muls):      {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_s30, ns_s36 / ns_s30, (1.0 - ns_s30 / ns_s36) * 100.0);
        println!("  Fp12::sqr  Cyclotomic Gauss-Toom6 (22 muls):    {:7.1} ns  ({:.3}x speedup! {:+.1}%)", ns_s22, ns_s36 / ns_s22, (1.0 - ns_s22 / ns_s36) * 100.0);
    }

    // 3. Goldilocks F_{p^3} & KoalaBear F_{p^5}
    {
        let a = [12345678901234567u64, 98765432109876543u64, 55555555555555555u64];
        let b = [11111111111111111u64, 22222222222222222u64, 33333333333333333u64];
        let n = 5_000_000u64;
        let g9 = bench_ns(n, || { black_box(goldilocks::fp3_mul_schoolbook(black_box(a), black_box(b))); });
        let g6 = bench_ns(n, || { black_box(goldilocks::fp3_mul_karatsuba_6(black_box(a), black_box(b))); });
        let g5 = bench_ns(n, || { black_box(goldilocks::fp3_mul_toom3_5(black_box(a), black_box(b))); });
        println!("\n[Goldilocks (64-bit) F_{{p^3}}]: Schoolbook(9)={g9:.2}ns | Karatsuba(6)={g6:.2}ns ({:.2}x) | Toom-3(5)={g5:.2}ns ({:.2}x)", g9/g6, g9/g5);

        let ka = [1234567u32, 2345678, 3456789, 4567890, 5678901];
        let kb = [9876543u32, 8765432, 7654321, 6543210, 5432109];
        let k25 = bench_ns(n, || { black_box(koalabear::fp5_mul_schoolbook_25(black_box(ka), black_box(kb))); });
        let k15 = bench_ns(n, || { black_box(koalabear::fp5_mul_karatsuba_15(black_box(ka), black_box(kb))); });
        println!("[KoalaBear (31-bit, Plonky3/WHIR) F_{{p^5}}]: Schoolbook(25)={k25:.2}ns | Karatsuba(15)={k15:.2}ns ({:.2}x)", k25/k15);
    }
    println!("==============================================================================================================");
}
