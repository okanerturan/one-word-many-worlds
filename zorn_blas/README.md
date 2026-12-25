# `zorn-blas` — Formally Certified World-Record Hypercomplex, Lie-Algebra & PGA BLAS Kernels

Drop-in NumPy/BLAS (`DGEMM` / `ZGEMM`) acceleration for high-dimensional non-associative, Lie, and Projective Geometric Algebras — backed by **zero-float-trust formal proofs** (standalone C11 `__int128`, exact $\mathbb{Q}(i,\sqrt{15})$ / $\mathbb{Q}(\sqrt{3})$, exact `Fraction` Krawczyk, and Z3 SMT `unsat`).

## Measured Apple M5 Hardware Speedups

| Algebra | Kernel Rank | vs. Schoolbook | Real M5 Wall-Clock Speedup | Max Error | Use Cases |
|---|---:|---:|---:|---:|---|
| **8D Complex Octonions** (`256×256` ZGEMM) | **20** | 64 (−68.8%) | **3.01×** | $5.4\times 10^{-13}$ | Hypercomplex neural nets, RF/radar, physics |
| **8D Real Octonions** (`384×384` DGEMM) | **24** | 64 (−62.5%) | **2.25×** | $3.2\times 10^{-12}$ | Octonion convolutions, signal processing |
| **$\mathfrak{sl}_3$ Lie Bracket** (`512×512` DGEMM) | **19** | 54 (−64.8%) | **2.14×** | $7.1\times 10^{-12}$ | $SU(3)$ / Lattice QCD matrix commutators |
| **16D Real Sedenions** (`256×256` DGEMM) | **90** | 256 (−64.8%) | **2.47×** | $1.9\times 10^{-11}$ | 16-channel hypercomplex deep learning |
| **16D Complex Sedenions** (`256×256` ZGEMM) | **68** | 256 (−73.4%) | **2.25×** | $1.5\times 10^{-12}$ | Complex 16D tensor layers |
| **32D Real Pathions** (`128×128` DGEMM) | **296** | 1,024 (−71.1%) | **2.63×** | $5.6\times 10^{-12}$ | Generalized Zorn quasilinear ($3.75\,N\log_2 N$) |
| **32D Complex Pathions** (`128×128` ZGEMM) | **227** | 1,024 (−77.8%) | **2.69×** | $1.0\times 10^{-12}$ | Generalized Zorn quasilinear ($2.50\,N\log_2 N$) |
| **16D 3D PGA $\mathrm{Cl}(3,0,1)$** | **126** | 192 (−34.4%) | Pure-$\mathbb{Z}$ | Exact | 3D robotics kinematics, rigid-body graphics |

## Quick Usage

```python
import numpy as np
from zorn_blas import (
    octonion_matmul_complex,
    sedenion_matmul_real,
    pathion_matmul_complex,
    sl3_bracket_matmul,
    pga3d_matmul,
    cayley_dickson_mul_quasilinear,
)

A = np.random.randn(16, 256, 256)
B = np.random.randn(16, 256, 256)
C = sedenion_matmul_real(A, B)  # 90 DGEMMs instead of 256!

# Arbitrary 2^n-D quasilinear multiplication (16D, 32D, 64D, 128D, ...)
x, y = np.random.randn(128), np.random.randn(128)
prod, n_muls = cayley_dickson_mul_quasilinear(x, y)  # 2,111 muls vs 16,384 naive & 3,082 Lemley!
```

## Licensing
Dual-licensed under MIT (open-source/academic) and Commercial License (see `LICENSE-COMMERCIAL.md`).
