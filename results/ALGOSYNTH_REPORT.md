# AlgoSynth — Unsupervised Algebraic Discovery, Peirce/Segre Structure Synthesis, Z3 Formal Certification & Real Hardware Compilation

All **18/18** machine-discovered bilinear algorithms are **100% formally proved exact in Z3 SMT (`unsat`)**, **100% verified NonCommutativeRing Matrix-Safe** (3×3 non-commuting matrix test), and exported as standalone Lean 4 `by ring` theorems.

## 1. Multi-Generation Structural Compounding Ablation (Flat → Wake–Sleep → Peirce Basis → $\mathbb{F}_2$)

| Frontier 8D Algebra | Naive | Flat Gen-1 (Pure $\mathbb{Z}$) | Gen-2 Wake–Sleep (Pure $\mathbb{Z}$) | **Gen-3 Unsupervised Peirce ($\mathbb{Z}[1/2]$)** | $\mathbb{F}_2$ Bitmask Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dual Quaternions D ⊗ H** | 48 | 32 | **24** | **— (no idempotent)** | `21` |
| **Biquaternions / Pauli Cl(3,0)** | 64 | 42 | **24** | **21 (M_2(C), char≠2)** | `21` |
| **Split-Octonions O_s** | 64 | 44 | **32** | **22 (Zorn, char≠2)** | `21` |
| **Octonions O (Division Alg)** | 64 | 45 | **30** | **Z3-certified division alg** | `22` |

### Unsupervised Peirce Idempotent & Structural Isomorphism Discovery (Z3 SMT)

- **Biquaternions / Pauli $\mathrm{Cl}(3,0)$:** Z3 discovered idempotent $e = \frac{1}{2}(1 - kI)$, automatically decomposed $\mathrm{Cl}(3,0) = 2 \oplus 2 \oplus 2 \oplus 2 \cong M_2(\mathbb{C})$ (tensor density `64 → 32`), and 10-core `rust_algosynth` reached **exact rank `21` (-67.2%) in 3.13s** (matching Strassen $\otimes$ Gauss optimality!).
- **Split-Octonions $\mathbb{O}_s$:** Z3 discovered idempotent $e = \frac{1}{2}(1 + e_7)$, automatically rediscovered **Max Zorn's 1930 Vector-Matrix Algebra** ($1 \oplus 3 \oplus 3 \oplus 1$, tensor density `64 → 32`), and 10-core `rust_algosynth` reached **rank `22` (-65.6%) in 15.44s** (shattering the classic 28 bound by 6 muls; within 1 mul of the 2025 `decomposition.ai` record of 21!).
- **Octonions $\mathbb{O}$:** Z3 formally proved **no non-trivial dyadic idempotent exists** (automatically certifying division-algebra structure in contrast to $\mathbb{O}_s$ and $\mathrm{Cl}(3,0)$).

## 2. All 18 Machine-Discovered Fast Bilinear Algorithms (Zero Hardcoded Formulas)

| Algebra | Naive → Discovered | Reduction | Mode & Characteristic Guard | Z3 SMT | MatSafe | Literature Benchmark |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **Complex / BN254 F_{p^2} Multiplication** | `4 → 3` | **-25.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | 3 (Gauss 1805) |
| **Dual Numbers D (a+bε, ε^2=0)** | `3 → 3` | **-0.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | 3 (exact minimum) |
| **Degree-1 Polynomial Multiplication (Karatsuba)** | `4 → 3` | **-25.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | 3 (Karatsuba 1960) |
| **Degree-2 Poly / BN254 F_{p^3} (Pure Z)** | `9 → 6` | **-33.3%** | `int` · ALL rings (incl. F_2) | PASS | YES | 6 over Z (Karatsuba-3) |
| **Degree-2 Poly / BN254 F_{p^3} (Toom-3 over Q/F_p)** | `9 → 5` | **-44.4%** | `rat` · GUARD: char ∉ [2, 3] | PASS | YES | 5 over Q/F_p (Toom-Cook 1963) |
| **Degree-3 Polynomial Multiplication (Toom-4 over Q/F_p)** | `16 → 7` | **-56.2%** | `rat` · GUARD: char ∉ [2, 3, 5] | PASS | YES | 7 over Q/F_p (Toom-Cook 1963) |
| **2x2 Matrix Multiplication (Strassen)** | `8 → 7` | **-12.5%** | `int` · ALL rings (incl. F_2) | PASS | YES | 7 (Strassen 1969) |
| **Rectangular 3x2 x 2x3 Matrix Multiplication** | `18 → 15` | **-16.7%** | `int` · ALL rings (incl. F_2) | PASS | YES | 15 (Hopcroft-Kerr 1971) |
| **Quaternions H (4D Division Algebra, Pure Z)** | `16 → 8` | **-50.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | 8 (de Groote 1975 — proven optimal!) |
| **3x3 Matrix Multiplication (Laderman)** | `27 → 23` | **-14.8%** | `int` · ALL rings (incl. F_2) | PASS | YES | 23 over Z (Laderman 1976) |
| **Lie Bracket of sl_3 (SU(3) QCD Algebra, Pure Z)** | `54 → 20` | **-63.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | <= 20 over Z (decomposition.ai 2025) |
| **7D G2-Invariant Cross Product (Im O, Pure Z)** | `42 → 23` | **-45.2%** | `int` · ALL rings (incl. F_2) | PASS | YES | 15..19 over R (decomposition.ai 2025) |
| **Dual Quaternions H ⊗ D (3D Robotics/Graphics, Pure Z)** | `48 → 24` | **-50.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | <= 24 block-Karatsuba (open integer rank!) |
| **Biquaternions / Pauli Cl(3,0) = H ⊗ C (8D, Pure Z)** | `64 → 24` | **-62.5%** | `int` · ALL rings (incl. F_2) | PASS | YES | <= 21 via M_2(C) (24 naive block) |
| **Split-Octonions O_s (8D, Pure Z)** | `64 → 32` | **-50.0%** | `int` · ALL rings (incl. F_2) | PASS | YES | 21 over Z[1/2], 28 classic (decomposition.ai 2025) |
| **Octonions O (8D Cayley Division Algebra, Pure Z)** | `64 → 30` | **-53.1%** | `int` · ALL rings (incl. F_2) | PASS | YES | <= 29 over Z, <= 25 over R (open problem!) |
| **Biquaternions / Pauli Cl(3,0) = H ⊗ C (8D, Peirce Z[1/2])** | `64 → 21` | **-67.2%** | `dyadic` · GUARD: char ∉ [2] | PASS | YES | <= 21 via M_2(C) (24 naive block) |
| **Split-Octonions O_s (8D, Peirce Z[1/2])** | `64 → 22` | **-65.6%** | `dyadic` · GUARD: char ∉ [2] | PASS | YES | 21 over Z[1/2], 28 classic (decomposition.ai 2025) |

## 3. Real Apple Silicon NumPy/BLAS Hardware Speedups (Auto-Compiled Kernels)

| Block Algebra | Block Size | GEMMs | Schoolbook | Discovered Kernel | Real BLAS Speedup | Exact (`allclose`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `complex_fp2` | 1024x1024 | 4 -> 3 (25.0%) | 45.6ms | **36.79ms** | **1.24x** | True |
| `quaternion_int` | 1024x1024 | 16 -> 8 (50.0%) | 190.26ms | **106.44ms** | **1.79x** | True |
| `dual_quaternion_int` | 512x512 | 48 -> 24 (50.0%) | 62.89ms | **37.78ms** | **1.66x** | True |
| `biquaternion_pauli_int` | 512x512 | 64 -> 24 (62.5%) | 83.16ms | **41.1ms** | **2.02x** | True |
| `split_octonion_int` | 384x384 | 64 -> 32 (50.0%) | 40.95ms | **25.66ms** | **1.6x** | True |
| `octonion_int` | 384x384 | 64 -> 30 (53.1%) | 42.01ms | **25.0ms** | **1.68x** | True |
| `strassen_2x2` | 1024x1024 | 8 -> 7 (12.5%) | 76.61ms | **72.02ms** | **1.06x** | True |
| `rect_3x2x3` | 512x512 | 18 -> 15 (16.7%) | 22.29ms | **25.64ms** | **0.87x** | True |
| `laderman_3x3` | 512x512 | 27 -> 23 (14.8%) | 33.69ms | **36.76ms** | **0.92x** | True |
| `biquaternion_pauli_int_peirce` | 512x512 | 64 -> 21 (67.2%) | 85.34ms | **44.19ms** | **1.93x** | True |
| `split_octonion_int_peirce` | 384x384 | 64 -> 22 (65.6%) | 41.01ms | **23.44ms** | **1.75x** | True |

## 4. Real Ethereum BN254 ZK-SNARK Pairing Field Tower (254-Bit EIP-197 Prime)

| Compiled Tower | Guard | $\mathbb{F}_{p^2}$ R1CS | $\mathbb{F}_{p^6}$ R1CS | **$\mathbb{F}_{p^{12}}$ R1CS Mul Gates** | Reduction | 254-Bit Bit-Exact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pure-$\mathbb{Z}$ Tower** (`complex_fp2 [3]` + `poly2_fp3_int [6]`) | ALL rings | `4 -> 3 (-25.0%)` | `36 -> 18 (-50.0%)` | **`144 → 54`** | **-62.5%** | `200/200` |
| **Toom-3 $\mathbb{Q}$ Tower** (`complex_fp2 [3]` + `poly2_fp3_rat [5]`) | `char ∉ [2, 3]` | `4 -> 3 (-25.0%)` | `36 -> 15 (-58.3%)` | **`144 → 45`** | **-68.8%** | `200/200` |

> Note: In R1CS/PlonK ZK-SNARK circuits, constant multiplications and additions are free linear wires, so cutting variable×variable $\mathbb{F}_p$ multiplications from `144 → 45` cuts pairing multiplication R1CS constraints by **68.8%** while remaining 100% bit-exact over Ethereum's 254-bit BN254 prime.

## 5. Recursive Divide-and-Conquer Polynomial Tower (Compiled from Discovered 3-Mul Word)

| Degree | Schoolbook Muls | Discovered Recursive Muls | Mul Speedup | Exact (`int64`) |
| :---: | :---: | :---: | :---: | :---: |
| 64 | 4,096 | **2,304** | **1.78x** | True |
| 256 | 65,536 | **20,736** | **3.16x** | True |
| 1024 | 1,048,576 | **186,624** | **5.62x** | True |
