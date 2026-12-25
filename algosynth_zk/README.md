# `algosynth-zk` — Formally Z3-Verified Fast Extension-Field Arithmetic for Production ZK & Pairings

Zero-dependency Rust cryptographic extension-field library featuring two newly synthesized, **Z3 SMT (`unsat`) formally verified** multiplication/squaring algorithms for **BLS12-381** (Ethereum 2.0 / Zcash / Filecoin) and **BN254** (Ethereum `alt_bn128`), plus circuit-minimal Toom-3/4/5 kernels for **Goldilocks** and **KoalaBear (Plonky3 / WHIR)**.

## Key Discoveries

1. **Zero-Div3 Imaginary-Point Toom-3 on $\mathbb{F}_{p^6} = \mathbb{F}_{p^2}[v]/(v^3 - \xi)$ (`54 → 45` $\mathbb{F}_p$ muls, `36 → 30` sqrs):**
   - Evaluates at $\{0, 1, -1, i, \infty\} \subset \mathbb{F}_{p^2} = \mathbb{F}_p[i]/(i^2+1)$.
   - **Zero divisions by 3** (common denominator is $4 = 2^2$: interpolation uses only 1-bit `div2` shifts!).
   - **Zero scalar multiplications during evaluation** (multiplying by $i$ is a free swap+negate).
   - **Real Native CPU Speedup (Apple M5, `-O3 -C target-cpu=native`):** Beats standard `blst`/`arkworks`-style 54-mul Karatsuba by **+8.0% on BLS12-381 $\mathbb{F}_{p^{12}}$ mul**, **+7.1% on BLS12-381 $\mathbb{F}_{p^{12}}$ sqr**, **+5.2% on BN254 mul**, and **+5.8% on BN254 sqr**!

2. **4-Fold Cyclotomic Gaussian Toom-6 on $\mathbb{F}_{p^{12}} = \mathbb{F}_{p^2}[w]/(w^6 - \xi)$ (`54 → 33` $\mathbb{F}_p$ muls, `36 → 22` sqrs — `-38.9%`):**
   - Evaluates on the two 4-point cyclotomic cosets $\{1, -1, i, -i\}$ ($w^4 = 1$) and $\{1+i, -1-i, -1+i, 1-i\}$ ($w^4 = -4$) plus $\{0, 2, \infty\}$.
   - Collapses 11-point interpolation into two zero-mul 4-point butterflies + exact single-limb `div3`/`div5` (5.6× cheaper than 381-bit Montgomery mul).
   - **Ideal for Non-Native Pairing Verification inside ZK Circuits (R1CS / PLONK / Halo2 / Light-Client ZK Bridges):** Linear combinations and constant divisions cost **0 multiplicative constraints**, cutting non-native $\mathbb{F}_{p^{12}}$ multiplication and squaring gate counts by **38.9%** (`54 → 33` and `36 → 22`).

## Measured Apple M5 Compiled Rust Benchmarks (`cargo run --release --bin bench_zk`)

| Curve & Operation | Standard Karatsuba (`blst`/`arkworks`) | **Zero-Div3 Imag-Toom3 (`45`/`30`)** | **Cyclotomic Gauss-Toom6 (`33`/`22`)** | Non-Native ZK Circuit Mul Savings |
|---|---:|---:|---:|---:|
| **BLS12-381 `Fp12::mul`** (381-bit) | 1,601.9 ns (54 muls) | **1,473.3 ns (+8.0% faster!)** | 1,659.7 ns (33 muls) | **−38.9% muls (33 vs 54)** |
| **BLS12-381 `Fp12::sqr`** (381-bit) | 1,083.8 ns (36 muls) | **1,006.5 ns (+7.1% faster!)** | 1,187.9 ns (22 muls) | **−38.9% muls (22 vs 36)** |
| **BN254 `Fp12::mul`** (254-bit) | 871.3 ns (54 muls) | **825.9 ns (+5.2% faster!)** | 922.3 ns (33 muls) | **−38.9% muls (33 vs 54)** |
| **BN254 `Fp12::sqr`** (254-bit) | 614.9 ns (36 muls) | **579.3 ns (+5.8% faster!)** | 665.3 ns (22 muls) | **−38.9% muls (22 vs 36)** |

## Verify & Benchmark Locally

```bash
# 1. Run Z3 SMT formal soundness proofs (`unsat`) for all 5 algorithms
PYTHONPATH=.. python3 synthesize_and_prove.py

# 2. Run bit-exact cryptographic unit tests & real Apple Silicon / x86_64 benchmarks
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin bench_zk
```
