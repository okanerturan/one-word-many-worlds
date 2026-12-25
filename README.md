# One Word, Many Worlds (`one-word-many-worlds`)

An open computational mathematics, formal verification, and systems-optimization research workspace built on a single Apple Silicon (M5) laptop.

Every claimed mathematical bound, algebraic decomposition, quantum code distance, and cryptographic kernel in this repository is backed by **zero-floating-point-trust independent verification** (exact integer/rational arithmetic, exact Krawczyk/Kantorovich certification, Z3 SMT `unsat`, standalone C11 `__int128`, or exact syndrome-tree search) and covered by an automated unit test suite (`41/41` passing).

> **Scope & Honesty Note:** This is a collection of exploratory computational research code, formally verified explicit bounds, and high-performance C++/Rust/Metal solvers — *not* claims of resolving Millennium Prize Problems. Each module clearly distinguishes mathematically proven results from heuristic upper bounds and open gaps.

---

## Repository Map & Verified Findings

### 1. [`owmw/`](owmw/) & [`rust_algosynth/`](rust_algosynth/) — Cross-Domain Algebraic Interface Invention & Bilinear Synthesis
Inspired by cross-domain rewrite abstractions (*"One word. Two worlds."*):
- **Unsupervised Interface Discovery:** Probes 10 heterogeneous algebraic worlds (groups, lists, $U(2)$ unitaries, rectangular tensors, bitvectors, tropical semirings, etc.), invents shared algebraic interfaces (`Group`, `InvolutiveMonoid`, `CommutativeSemiring`, `BooleanAlgebra`) verified via Z3 SMT, and exports Lean 4 typeclasses (`results/invented_interfaces.lean`).
- **Shape-Aware E-Graph Tensor Compiler:** Equality-saturation compiler for rectangular MatMul+Transpose graphs (`6.21×` real BLAS speedup across 60 benchmark graphs).
- **Unsupervised Bilinear Discovery:** 10-core Rust flip-graph + Z3 PB-SAT sign-lifter + Peirce idempotent / Segre nullspace synthesis recovering $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$ (`64 → 21`), Zorn's split-octonion vector-matrix algebra (`64 → 22`), and Toom-3/Toom-4.

### 2. [`rsi_discovery/`](rsi_discovery/) & [`zorn_blas/`](zorn_blas/) — Exact Bilinear Tensor Ranks, Infinite Cayley–Dickson Tower & Quantum Contextuality
Full report: [`rsi_discovery/RSI_DISCOVERY_REPORT.md`](rsi_discovery/RSI_DISCOVERY_REPORT.md)
- **8D Octonions $\mathbb{O}$ & $\mathfrak{sl}_3$ Lie Bracket:**
  - $R_{\mathbb{C}}(\mathbb{O}) \le \mathbf{20}$ — exact closed-form proof in $\mathbb{Q}(i, \sqrt{15})$, verified in standalone C11 `__int128` + Z3 SMT (`unsat`).
  - $R_{\mathbb{R}}(\mathbb{O}) \le \mathbf{24}$ — two independent exact `Fraction` Krawczyk proofs ($C_6$ and $V_4$ symmetries, contraction $\alpha < 10^{-6}$).
  - $R_{\mathbb{Q}}(\mathfrak{sl}_3) \le \mathbf{19}$ — exact rational projective 5-arc (`denom = 36`), verified in C11 `__int128` + Z3 SMT + Lean 4.
- **16D Sedenions $\mathbb{S}$ & Universal Generalized Zorn Tower ($2^n$-D Cayley–Dickson Algebras):**
  - $R_{\mathbb{C}}(\mathbb{S}) \le \mathbf{68}$ ($\mathbb{Q}(i,\sqrt{15})$), $R_{\mathbb{Q}(i)}(\mathbb{S}) \le \mathbf{71}$ ($\mathbb{Z}[i]/8$), $R_{\mathbb{R}}(\mathbb{S}) \le \mathbf{90}$ (exact `Fraction` Krawczyk), $R_{\mathbb{Z}}(\mathbb{S}) \le \mathbf{109}$ (pure integers in `{-2..+2}`).
  - Recursive Generalized Zorn tower theorems yielding **$2.50\,N\log_2 N + O(N)$** over $\mathbb{C}$ and **$3.75\,N\log_2 N + O(N)$** over $\mathbb{R}$ for all $N = 2^n \ge 16$, verified executably through 128D and packaged as drop-in BLAS (`DGEMM`/`ZGEMM`) kernels in [`zorn_blas/`](zorn_blas/README.md).
- **Exact Modular Lower Bounds & Kochen–Specker Contextuality:** Exact $\mathbb{F}_{10^9+7}$ Koszul border-rank lower bounds ($\underline{R}_{\mathbb{C}}(J_3(\mathbb{O})) \ge 48$, $\underline{R}_{\mathbb{C}}(N_{E_6}) \ge 48$, $\underline{R}_{\mathbb{C}}(\mathbb{S}) \ge 29$) plus exact algebraic + Z3 `unsat` rediscovery of 3D Conway–Kochen (31 rays / 17 bases) and 8D $E_8$ (34 rays / 9 bases).

### 3. [`prime_intellect/`](prime_intellect/) — Exact-Certified Extremal Combinatorics & Exceptional Algebras
Full report: [`prime_intellect/PRIME_INTELLECT_REPORT.md`](prime_intellect/PRIME_INTELLECT_REPORT.md)
- **Erdős Problem #36 (Minimum Overlap):** Exact integer-grid certificate achieving **`0.380905989466`** (improving on AlphaEvolve's published `0.380924`).
- **Convex Heilbronn Triangle Problem:** Exact rational `Fraction` certificates for **$n = 13$ (`0.0309372079`)** and **$n = 14$ (`0.0278355805`)** (improving on AlphaEvolve's published bounds), plus $n = 15, 16$ and triangle-domain $n = 11$.
- **Autocorrelation Inequalities ($C_1, C_2$):** Exact verified $C_1 \le 1.5125$ and primal-dual certified $C_2 \ge 0.93975237$.
- **14D Exceptional Lie Algebra $\mathfrak{g}_2$ & 27D Albert Algebra $J_3(\mathbb{O})$:** Certified rank sandwich **$25 \le R_{\mathbb{R}}(\mathfrak{g}_2) \le 70$** ($\mathbb{F}_p$ Koszul lower bound + Kantorovich $h < 10^{-6}$ proof) and **$48 \le R_{\mathbb{C}}(J_3(\mathbb{O})) \le 131$** (exact symbolic symmetric Waring decomposition).

### 4. [`quantum_forge/`](quantum_forge/) — Exact-Certified Quantum LDPC Codes, 0.5 ms Distance Prover & Triorthogonal Magic-State Codes
Full report: [`quantum_forge/QUANTUM_FORGE_PAPER.md`](quantum_forge/QUANTUM_FORGE_PAPER.md)
- **Zero-Float Exact Quantum Distance Prover ([`exact_orbit_prover.mm`](quantum_forge/qldpc/exact_orbit_prover.mm)):** Connected-syndrome MRV branch-and-bound using Minimal-Support Irreducibility + verified automorphism-orbit reduction. Proves IBM's *Nature 2024* Gross Code $\llbracket 144, 12, 12 \rrbracket$ exact in **0.0005 seconds** (>30,000× faster than generic HiGHS MILP) and certifies **41 qLDPC codes up to $n = 378, d = 22$**.
- **25 Exact-Proven Weight-6 Girth-$\ge 6$ (`c4 = 0`) qLDPC Blueprints:** Including non-abelian $\mathbb{Z}_{30}\rtimes_{11}\mathbb{Z}_6$ $\llbracket 360, 16, 20 \rrbracket$ ($Q = 17.78$), $S_3\times C_{30}$ $\llbracket 360, 20, 18 \rrbracket$ ($Q = 18.00$), $C_{63}$ `LP3x3` $\llbracket 378, 12, 22 \rrbracket$ ($Q = 15.37$), $C_{127}$ $\llbracket 254, 14, 16 \rrbracket$ ($Q = 14.11$), $Q_8\times C_{18}$ $\llbracket 288, 12, 18 \rrbracket$, $Q_8\times C_{15}$ $\llbracket 240, 8, 20 \rrbracket$, $C_{105}$ $\llbracket 210, 10, 16 \rrbracket$, and $S_3\times C_{18}$ $\llbracket 216, 8, 18 \rrbracket$. Head-to-head 10-core **BP+OSD-2** decoding benchmarks show **15×–59× lower per-logical-qubit error rates** at $p = 0.04$ relative to IBM's Gross Code (note: code-capacity noise only; full circuit-level noise and bilayer routing remain future work).
- **30 Zero-Float-Certified Triorthogonal Magic-State Distillation Codes:** Fourier 3-sum-free Cyclotomic BCH constructions (`BCH-85` $\llbracket 85, 1, 5 \rrbracket$, $\llbracket 79, 7, 3 \rrbracket$, $\llbracket 80, 6, 3 \rrbracket$; `BCH-93` $\llbracket 86, 8, 3 \rrbracket$) plus exact optimal punctured $\mathrm{RM}(2,7)$ factories ($\llbracket 125, 3, 5 \rrbracket$, $\llbracket 116, 12, 4 \rrbracket$, $\llbracket 109, 19, 3 \rrbracket$, $\llbracket 126, 2, 6 \rrbracket$, $\llbracket 127, 1, 7 \rrbracket$).

### 5. [`hyperzk/`](hyperzk/) & [`algosynth_zk/`](algosynth_zk/) — Polarized R1CS Formal Verifier, Metal GPU ZK Kernels & BLS12-381/BN254 Arithmetic
- **[`hyperzk/polar_verify/`](hyperzk/README.md):** Rust + Z3 formal R1CS under-constraint verifier using Polarized Midpoint-Difference $(\mu,\delta)$ calculus + sparse $\mathbb{F}_p$ RREF + native Circom `.r1cs` v1 parsing (certifies 16,453-constraint circuits in `59.4 ms`).
- **[`hyperzk/metal_prover/`](hyperzk/README.md):** Bit-exact Apple Silicon Metal GPU kernels for Radix-4 Bailey SRAM NTT (1M BabyBear points in `0.482 ms`), Poseidon2-t16 Merkle trees, and BLS12-381/BN254 $\mathbb{F}_{p^{12}}$ arithmetic.
- **[`algosynth_zk/`](algosynth_zk/README.md):** Z3-verified Rust extension-field crate featuring Zero-Div3 Imaginary-Point Toom-3 (`45` $\mathbb{F}_p$ muls for $\mathbb{F}_{p^{12}}$) and 4-Fold Cyclotomic Gaussian Toom-6 (`33` muls).

---

## Quick Verification

```bash
# Run the complete independent verification & unit test suite (41 tests, ~12s on Apple Silicon)
PYTHONPATH=.:zorn_blas python3 -m unittest discover -s tests -v

# Individual zero-float verification scripts:
PYTHONPATH=. python3 rsi_discovery/verify_discoveries.py
PYTHONPATH=. python3 prime_intellect/verify_prime_intellect.py
PYTHONPATH=. python3 quantum_forge/verify_quantum_forge.py

# Standalone zero-dependency C11 __int128 verifier (< 10 ms):
clang -O3 -std=c11 rsi_discovery/discoveries/verify_exact_c.c -o /tmp/verify_exact_c && /tmp/verify_exact_c
```

## Requirements
- Python 3.10+ (`numpy`, `scipy`, `z3-solver`)
- `clang` / `clang++` (C11 / C++20 for exact verifiers and qLDPC distance prover)
- Rust / `cargo` (for `hyperzk/polar_verify`, `algosynth_zk`, `rust_algosynth`)
- macOS Apple Silicon (optional; only required for Metal GPU benchmarks in `hyperzk/metal_prover`)
