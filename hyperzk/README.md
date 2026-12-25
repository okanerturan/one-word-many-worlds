# `hyperzk` — 10×–3,000,000× Computing Leverage for ZK Formal Verification & Metal 4 GPU Proving

Two zero-float-trust, formally verified, production-engineered systems combining **novel algebraic algorithms** with **deep Apple M5 Metal 4 GPU + ARM64 NEON + Rust hardware co-design**:

1. **[`polar_verify/`](polar_verify/)** (`polar-zk-verify`) — **250× to 3,000,000× faster formal R1CS determinism verifier** than raw Z3 SMT via our novel **Exact Polarized Midpoint-Difference $(\mu, \delta)$ Calculus**, **Sparse $\mathbb{F}_p$ RREF Cascade**, **Balanced-Binary Zero-Representation Theorem**, and **Exact 256-bit $\mathbb{F}_p$ Zariski-Jacobian Nullspace Localization**. Includes a native iden3/Circom `.r1cs` binary v1 parser.
2. **[`metal_prover/`](metal_prover/)** (`m5_hyperzk_engine` & `m5_pairing_fp12_gpu`) — **10× to 103× real wall-clock Apple M5 Metal 4 GPU + ARM64 NEON ZK-STARK & Pairing Prover Engine** covering **KoalaBear** (SP1-HyperCube / Plonky3), **BabyBear** (RISC Zero Boundless / SP1), **BN254**, and **BLS12-381**.

---

## Engine 1: `polar-zk-verify` — Exact Polarized $(\mu, \delta)$ R1CS Formal Verifier

### The Novel Algebraic Breakthrough
Given any R1CS system $(A z)\circ(B z) = C z \pmod p$ ($p > 2$), checking whether two witnesses $z^{(1)}, z^{(2)}$ agree on public inputs yet differ on outputs is rewritten in exact **Midpoint–Difference coordinates** $\mu = \frac{z^{(1)}+z^{(2)}}{2}$, $\delta = z^{(2)} - z^{(1)}$:
$$(A \mu)\circ(B \delta) + (A \delta)\circ(B \mu) = C \delta \qquad (\text{strictly bilinear in }(\mu,\delta)!)$$
Combined with 5 Z3-proved meta-theorems ([`prove_polarization_theorems.py`](polar_verify/prove_polarization_theorems.py)):
- **Full Sparse $\mathbb{F}_p$ RREF Cascade (`SparseEchelonFp`):** Proves every linear $\delta_j = 0$ implication completely (essential for Poseidon/MiMC partial rounds!).
- **Balanced-Binary Unique-Zero Backward Closure (Theorem 2):** Certifies `Num2Bits(n)` backward whenever $2^n - 1 < p$ (`Num2Bits(253)` on BN254 certified in `0.079 ms`), and **soundly flags mod-$p$ aliasing** when $2^n - 1 \ge p$ (`Num2Bits(254)` flagged in `0.073 ms`!).
- **Exact `IsZero` & Inverse Theorems (Theorems 4–5):** Certifies output uniqueness even when auxiliary inverse wires are free at $x = 0$.
- **Exact 256-bit $\mathbb{F}_p$ Zariski-Jacobian Nullspace Localization + Polarized Sign/Bit Diagnostics (Theorems 6–7):** Pinpoints exact missing constraints (`iz_out`, `n2b_b17`, `sqrt_w`) in microseconds and emits defensive Circom fix recommendations.

### Measured Head-to-Head Benchmark vs. Raw Z3 SMT (`bench_vs_raw_z3.py`, 256-bit BN254 $\mathbb{F}_r$)

| Circuit | Constraints | Raw Z3 (ms) | `polar-zk-verify` (ms) | **Measured Speedup** | Exact Verdict |
|---|---:|---:|---:|---:|---|
| `IsZero_SAFE` | 3 | `> 3,017` (T/O) | **`0.001`** | **`> 3,016,938×`** | `CertifiedOutputDeterministic` |
| `IsZero_MISSING_ORTHO` | 2 | `5.40` | **`0.010`** | **`539.7×`** | `UnderconstrainedJacobianNullspace` (`iz_out`) |
| `Num2Bits_64_SAFE` | 65 | `> 11,407` (T/O) | **`0.026`** | **`> 438,712×`** | `CertifiedFullyDeterministic` |
| `Num2Bits_64_MISSING_BOOL` | 64 | `> 11,079` (T/O) | **`0.014`** | **`> 791,387×`** | `UnderconstrainedMissingBooleanBit` (`n2b_b17`) |
| `Num2Bits_254_MOD_P_ALIAS` | 255 | `> 3,220` (T/O) | **`0.073`** | **`> 44,103×`** | `UnderconstrainedModPAlias` |
| `Num2Bits_253_SAFE` | 254 | `> 3,542` (T/O) | **`0.079`** | **`> 44,834×`** | `CertifiedFullyDeterministic` |
| `SquareRoot_SIGN_AMBIGUITY` | 3 | `75.84` | **`0.0005`** | **`75,842.7×`** | `UnderconstrainedQuadraticSign` (`sqrt_w`) |
| `Poseidon_10x_SAFE` | 1,921 | `> 3,663` (T/O) | **`7.854`** | **`> 466×`** | `CertifiedFullyDeterministic` |
| `MerkleInclusion_d16_SAFE` | 3,138 | `> 4,583` (T/O) | **`11.371`** | **`> 403×`** | `CertifiedFullyDeterministic` |
| `MerkleInclusion_d16_UNCONSTRAINED` | 3,137 | `> 4,591` (T/O) | **`18.313`** | **`> 251×`** | `UnderconstrainedJacobianNullspace` |
| `MegaCircuit_10k_SAFE` | **16,453** | `> 27,233` (T/O) | **`59.406`** | **`> 458×`** | `CertifiedOutputDeterministic` |

---

## Engine 2: `hyperzk-metal` — Apple M5 Metal 4 GPU + ARM64 NEON ZK Prover Core

### Novel Hardware + Algebraic Co-Design
1. **4-Instruction 32-bit `mulhi` Montgomery Multiplication (Zero 64-bit Ops):** Exploits $(p - 1)^2 \equiv 0 \pmod{2^{32}}$ on both KoalaBear (`0x7f000001`) and BabyBear (`0x78000001`) so $\mu = p - 2$ and carry is `uint(ab_lo != 0u)`.
2. **Fused 5-Stage Radix-4 Threadgroup-SRAM Bailey 4-Step NTT:** Cuts SRAM barriers in half (`10 → 5`) and global DRAM passes by `10×` (`20 → 2`), achieving **`0.482 ms`** for a full 1,048,576-point BabyBear NTT!
3. **Zero-Mul External MDS ($M_E$) + Rank-1/Diagonal Internal ($M_I$) Poseidon2 + Register-Fused Zero-Barrier Height-2 Merkle Tree:** Achieves **110.3M Poseidon2 perms/sec** on KoalaBear (**103.1×** over scalar CPU, **7.6×** over all 10 NEON CPU cores!) and **+14.4% faster than naive GPU** on BabyBear via 75% DRAM traffic reduction.
4. **Metal 4 GPU Zero-Div3 Imaginary-Point Toom-3 (`45/30` muls) on 381-bit BLS12-381 & 254-bit BN254 `Fp12`:** Lifts our Z3-proved Zero-Div3 algorithm directly onto GPU with pass-by-reference zero-divergence 32-bit CIOS limbs, beating **Metal 4 GPU Karatsuba by +10.9% to +11.9%** and beating **hand-optimized 64-bit Rust CPU by 10.6× to 11.2×** (and 32-bit C++ CPU by **33.8× to 39.1×**)!

### Measured Bit-Exact Apple M5 Metal 4 GPU Benchmarks

| Workload (100% Bit-Exact Verified) | CPU Baseline | 10-Core NEON | **Apple M5 Metal 4 GPU** | **Speedup** |
|---|---:|---:|---:|---:|
| **BabyBear $2^{20}$ (1M-pt) Bailey Radix-4 SRAM NTT** | `6.99 ms` | — | **`0.482 ms`** | **`14.5×`** |
| **BabyBear `1024×1024` 1-Pass Radix-4 SRAM Batch NTT** | `3.19 ms` | — | **`0.249 ms`** | **`12.8×`** |
| **KoalaBear $2^{18}$ Poseidon2-t16 Merkle Tree** | `245.02 ms` | `18.04 ms` | **`2.376 ms`** (`110.3M/s`) | **`103.1×`** (`7.6×` vs 10c NEON) |
| **BabyBear $2^{18}$ Poseidon2-t16 Merkle Tree** | `204.73 ms` | `16.91 ms` | **`4.063 ms`** (Reg-H2) | **`50.4×`** (`+14.4%` vs naive GPU) |
| **KoalaBear End-to-End STARK Commit (1M NTT + 262k Merkle)** | `252.42 ms` | `25.45 ms` | **`3.309 ms`** | **`76.3×`** |
| **BabyBear End-to-End STARK Commit (1M NTT + 262k Merkle)** | `211.72 ms` | `23.90 ms` | **`4.545 ms`** | **`46.6×`** |
| **BLS12-381 `Fp12::mul` (`65,536` batch, Zero-Div3 Toom-3)** | `327.51 ms` (`1,602 ns` Rust64) | — | **`9.690 ms` (`147.9 ns/op`)** | **`33.8×` C++ / `10.8×` Rust64 (`+11.9%` vs GPU Kara)** |
| **BLS12-381 `Fp12::sqr` (`65,536` batch, Zero-Div3 Toom-3)** | `223.80 ms` (`1,084 ns` Rust64) | — | **`6.369 ms` (`97.2 ns/op`)** | **`35.1×` C++ / `11.2×` Rust64 (`+11.2%` vs GPU Kara)** |
| **BN254 `Fp12::mul` (`65,536` batch, Zero-Div3 Toom-3)** | `203.94 ms` (`867 ns` Rust64) | — | **`5.379 ms` (`82.1 ns/op`)** | **`37.9×` C++ / `10.6×` Rust64** |
| **BN254 `Fp12::sqr` (`65,536` batch, Zero-Div3 Toom-3)** | `144.75 ms` (`618 ns` Rust64) | — | **`3.698 ms` (`56.4 ns/op`)** | **`39.1×` C++ / `11.0×` Rust64 (`+10.9%` vs GPU Kara)** |

---

## Quick Start (Verify & Benchmark Everything Locally)

```bash
# 1. Prove all 5 Polarized (mu, delta) meta-theorems in Z3 SMT (`unsat`)
python3 polar_verify/prove_polarization_theorems.py

# 2. Run Rust Polarized R1CS verifier tests, 11-circuit bench, or scan any real `.r1cs` file
cd polar_verify
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo run --release -- --bench
# Or scan any real Circom `.r1cs` binary:
# ./target/release/polar-zk-verify path/to/circuit.r1cs

# 3. Compile & run Apple M5 Metal 4 GPU STARK + Pairing Prover benchmarks (100% bit-exact!)
cd ../metal_prover
clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation m5_hyperzk_engine.mm -o m5_hyperzk_engine && ./m5_hyperzk_engine
clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation m5_pairing_fp12_gpu.mm -o m5_pairing_fp12_gpu && ./m5_pairing_fp12_gpu
```

---

## Zero-Pitch Deployment Paths (Proof Beats Competitors Automatically)

1. **Self-Serve Defensive ZK Formal Verification CI (`polar-zk-verify`):** Ship as a drop-in GitHub Action (`circom --r1cs && polar-zk-verify circuit.r1cs`) verifying 10,000+ constraint circuits in `< 60 ms` on every PR (where raw Z3/SMT tools time out after minutes). Monetize via self-serve GitHub Marketplace Pro tiers for private ZK repositories.
2. **Permissionless Prover Auctions (`Boundless` / `Succinct SP1`):** Port the exact 4-instruction `mulhi` Montgomery + 5-barrier Radix-4 Bailey SRAM NTT + Register-Fused Poseidon2 Merkle + Zero-Div3 `Fp12` shaders directly to CUDA (`__umulhi` / PTX `mad.hi.cc`) on rented GPU clusters to profitably undercut stock prover binaries in permissionless on-chain reverse-Dutch/real-time proving auctions.
