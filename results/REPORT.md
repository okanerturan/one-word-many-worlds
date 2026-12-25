# One Word, Many Worlds (v3) — Large-Scale Experimental Report

Total end-to-end suite runtime: **68.00s**

## 1. Unsupervised Cross-Signature Interface Invention (10 Concrete Worlds)

| World | Discovered Interfaces | Auto-Discovered Operator Alignment | Verification |
| :--- | :--- | :--- | :--- |
| Free Groups (S4) | `Group, InvolutiveMonoid` | `{'op': 'mul', 'u': 'inv', 'id': 'e'}` | concrete(50x) |
| Lists (concat + reverse) | `InvolutiveMonoid` | `{'op': 'concat', 'u': 'rev', 'id': 'nil'}` | concrete(50x) |
| Quantum Circuits U(2) (seq + dagger †) | `Group, InvolutiveMonoid` | `{'op': 'seq', 'u': 'dagger', 'id': 'I'}` | concrete(50x) |
| Tensor Compiler IR (MatMul + Transpose) | `InvolutiveMonoid` | `{'op': 'matmul', 'u': 'T', 'id': 'eye'}` | concrete(50x) |
| Matrices 2x2 Inverse (UNGUARDED) | `REJECTED (4 partial laws)` | `—` | — |
| Matrices 2x2 Inverse (GUARDED: det ≠ 0) | `Group, InvolutiveMonoid` | `{'op': 'matmul', 'u': 'minv', 'id': 'eye'}` | concrete(50x) [∀ M, det(M) ≠ 0] |
| Integer Ring Arithmetic (Z3 Int) | `Group, InvolutiveMonoid` | `{'op': 'add', 'u': 'neg', 'id': 'zero'}` | Z3-SMT(int) |
| Integer Ring Arithmetic (Z3 Int) | `CommutativeSemiring, DistributiveSemiring` | `{'plus': 'add', 'times': 'mul', 'zero': 'zero', 'one': 'one'}` | Z3-SMT(int) |
| Tropical Shortest-Path Semiring (min, +) | `IdempotentSemiring, CommutativeSemiring, DistributiveSemiring` | `{'plus': 'tmin', 'times': 'tplus', 'zero': 'inf', 'one': 'tzero'}` | concrete(50x) |
| 32-Bit BitVector Compiler IR (Z3 BitVec32) | `BooleanAlgebra, IdempotentSemiring, CommutativeSemiring, DistributiveSemiring` | `{'plus': 'bvor', 'times': 'bvand', 'zero': 'bv0', 'one': 'bv1', 'not': 'bvnot'}` | Z3-SMT(bv32) |
| Adversarial Control (Non-Assoc Sub + Neg) | `REJECTED (3 partial laws)` | `—` | — |

## 2. E-Graph Wake–Sleep Discovery & Pareto Pruning

| Interface | Gen-1 Mined | Gen-2 Mined | Pareto-Pruned Kept | Cross-World Verified |
| :--- | :---: | :---: | :---: | :---: |
| InvolutiveMonoid | 3 | 3 | **3** | 6/6 |
| CommutativeSemiring | 10 | 6 | **8** | 16/16 |
| BooleanAlgebra (BitVec32) | 10 | 6 | **8** | 16/16 |

## 3. Non-Confluent Equational Theorem Proving (`LHS = RHS`, 320 Hard Pairs)

| World / Suite | Node Cap | Primitives Only | +Unpruned Vocab | +Pareto-Pruned Vocab |
| :--- | :---: | :---: | :---: | :---: |
| IntRing (Non-Confluent Factor/Distrib) | it≤2, cap=160 | 96.2% (77/80) | 100.0% (80/80) | **100.0% (80/80)** |
| IntRing (Non-Confluent Factor/Distrib) | it≤3, cap=300 | 100.0% (80/80) | 100.0% (80/80) | **100.0% (80/80)** |
| Tropical Min-Plus (ZERO-SHOT from Int!) | it≤2, cap=160 | 96.2% (77/80) | 97.5% (78/80) | **97.5% (78/80)** |
| Tropical Min-Plus (ZERO-SHOT from Int!) | it≤3, cap=300 | 100.0% (80/80) | 100.0% (80/80) | **100.0% (80/80)** |
| BitVec32 Boolean/DeMorgan (Z3-Proved) | it≤2, cap=160 | 91.2% (73/80) | 91.2% (73/80) | **91.2% (73/80)** |
| BitVec32 Boolean/DeMorgan (Z3-Proved) | it≤3, cap=300 | 100.0% (80/80) | 100.0% (80/80) | **100.0% (80/80)** |
| Lists Non-Canonical (ZERO-SHOT Groups!) | it≤2, cap=160 | 100.0% (80/80) | 100.0% (80/80) | **100.0% (80/80)** |
| Lists Non-Canonical (ZERO-SHOT Groups!) | it≤3, cap=300 | 100.0% (80/80) | 100.0% (80/80) | **100.0% (80/80)** |

## 4. Z3-Verified 32-Bit BitVector Peephole Superoptimizer (`n = 200` Circuits)

| Condition | Orig Ops | Optimized Ops | Reduction | Z3-SMT Formal Proofs (`BitVec32`) | Avg ms/ckt |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PrimsOnly | 3790 | 836 | **77.9%** | 200/200 | 6.65ms |
| +Unpruned | 3790 | 711 | **81.2%** | 200/200 | 13.63ms |
| +ParetoPruned | 3790 | 713 | **81.2%** | 200/200 | 11.23ms |

## 5. Zero-Shot Tropical Shortest-Path DP Optimizer (`n = 150` Graphs)

| Condition | Orig DP Ops | Optimized DP Ops | Reduction | Exact Verified |
| :--- | :---: | :---: | :---: | :---: |
| PrimsOnly | 2482 | 1528 | **38.4%** | 150/150 |
| +IntRing_Pareto (0-shot) | 2482 | 1522 | **38.7%** | 150/150 |

## 6. Real Hardware NumPy/BLAS Rectangular Tensor Compiler (`n = 60` Deep Graphs)

| Optimizer | Total MFLOPs | FLOP Speedup | Transposes | Real BLAS Time | Real Wall-Clock Speedup | Exact (`allclose`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Unoptimized | 248.23M | 1.00x | 564 | 9.56ms | 1.00x | baseline |
| v2 One-Way Normalizer *(confluent)* | 177.62M | 1.4x *(worse on 27/60!)* | 130 | 5.11ms | 1.87x | 60/60 |
| **v3 E-Graph (PrimsOnly)** | **44.82M** | **5.54x** | **141** (-75.0%) | **1.54ms** | **6.21x** | 60/60 |
| **v3 E-Graph (+GroupVocab 0-shot)** | **44.82M** | **5.54x** | **141** (-75.0%) | **1.6ms** | **5.98x** | 60/60 |

## 7. Zero-Shot Quantum $U(2)$ Circuit Optimizer (`n = 60` Circuits)

- Gate AST ops: `401 → 272` (**-32.2%**), Exact unitary equivalence: **60/60**
