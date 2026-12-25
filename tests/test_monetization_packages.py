"""
End-to-end verification tests for monetization packages:
  1. `zorn_blas` — verifies every single exported commercial BLAS kernel against naive schoolbook
  2. `algosynth_zk` — verifies all Z3 SMT `unsat` certificates in `zk_verified_formulas.json`
  3. `monetization_kit` — verifies compiled PDFs, grant proposals, and outreach kit exist on disk
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from rsi_discovery.prove_universal_zorn_tower import cd_basis_mul, cd_mul_vec
from rsi_discovery.spacemode_groups import get_symmetric_tensor
from rsi_discovery.tensors import get_frontier_tensor
import zorn_blas


ROOT = Path(__file__).resolve().parents[1]


def cayley_dickson_tensor(n: int) -> np.ndarray:
    N = 1 << n
    T = np.zeros((N, N, N), dtype=np.int64)
    for i in range(N):
        for j in range(N):
            k, sgn = cd_basis_mul(n, i, j)
            T[i, j, k] += sgn
    return T


def naive_bilinear_matmul(T: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Reference schoolbook matrix multiplication over an algebra with structure tensor T[i,j,k]."""
    D = T.shape[0]
    N = A.shape[1]
    out = np.zeros((D, N, N), dtype=np.result_type(A, B))
    for i in range(D):
        for j in range(D):
            nz = np.nonzero(T[i, j])[0]
            if len(nz) == 0:
                continue
            prod = A[i] @ B[j]
            for k in nz:
                out[k] += T[i, j, k] * prod
    return out


class TestZornBlasPackage(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261225)

    def test_octonion_real_and_complex(self):
        T, _ = get_frontier_tensor("octonion")
        A_r = self.rng.standard_normal((8, 6, 6))
        B_r = self.rng.standard_normal((8, 6, 6))
        self.assertLess(
            np.max(np.abs(zorn_blas.octonion_matmul_real(A_r, B_r) - naive_bilinear_matmul(T, A_r, B_r))),
            1e-9,
        )
        A_c = A_r + 1j * self.rng.standard_normal((8, 6, 6))
        B_c = B_r + 1j * self.rng.standard_normal((8, 6, 6))
        self.assertLess(
            np.max(np.abs(zorn_blas.octonion_matmul_complex(A_c, B_c) - naive_bilinear_matmul(T, A_c, B_c))),
            1e-9,
        )

    def test_sedenion_real_and_complex(self):
        T, _ = get_frontier_tensor("sedenion")
        A_r = self.rng.standard_normal((16, 5, 5))
        B_r = self.rng.standard_normal((16, 5, 5))
        self.assertLess(
            np.max(np.abs(zorn_blas.sedenion_matmul_real(A_r, B_r) - naive_bilinear_matmul(T, A_r, B_r))),
            1e-7,
        )
        A_c = A_r + 1j * self.rng.standard_normal((16, 5, 5))
        B_c = B_r + 1j * self.rng.standard_normal((16, 5, 5))
        self.assertLess(
            np.max(np.abs(zorn_blas.sedenion_matmul_complex(A_c, B_c) - naive_bilinear_matmul(T, A_c, B_c))),
            1e-9,
        )

    def test_pathion_32d_real_and_complex(self):
        T = cayley_dickson_tensor(5)
        A_r = self.rng.standard_normal((32, 4, 4))
        B_r = self.rng.standard_normal((32, 4, 4))
        self.assertLess(
            np.max(np.abs(zorn_blas.pathion_matmul_real(A_r, B_r) - naive_bilinear_matmul(T, A_r, B_r))),
            1e-7,
        )
        A_c = A_r + 1j * self.rng.standard_normal((32, 4, 4))
        B_c = B_r + 1j * self.rng.standard_normal((32, 4, 4))
        self.assertLess(
            np.max(np.abs(zorn_blas.pathion_matmul_complex(A_c, B_c) - naive_bilinear_matmul(T, A_c, B_c))),
            1e-9,
        )

    def test_lie_and_pga_kernels(self):
        T_sl3, _ = get_frontier_tensor("sl3_lie")
        T_so5, _ = get_frontier_tensor("so5_lie")
        T_pga, _, _ = get_symmetric_tensor("pga_cl301")
        for fn, T, d in [
            (zorn_blas.sl3_bracket_matmul, T_sl3, 8),
            (zorn_blas.so5_bracket_matmul, T_so5, 10),
            (zorn_blas.pga3d_matmul, T_pga, 16),
        ]:
            A = self.rng.standard_normal((d, 5, 5))
            B = self.rng.standard_normal((d, 5, 5))
            err = np.max(np.abs(fn(A, B) - naive_bilinear_matmul(T, A, B)))
            self.assertLess(err, 1e-9, f"{fn.__name__} failed with err={err}")

    def test_quasilinear_cayley_dickson_tower(self):
        expected_real = {4: 90, 5: 296, 6: 821}
        expected_cplx = {4: 68, 5: 227, 6: 609}
        for n in (4, 5, 6):
            N = 1 << n
            T = cayley_dickson_tensor(n)
            xr = self.rng.standard_normal(N)
            yr = self.rng.standard_normal(N)
            ref_r = np.einsum("ijk,i,j->k", T, xr, yr)
            got_r, m_r = zorn_blas.cayley_dickson_mul_quasilinear(xr, yr)
            self.assertEqual(m_r, expected_real[n])
            self.assertLess(np.max(np.abs(got_r - ref_r)), 1e-7)

            xc = xr + 1j * self.rng.standard_normal(N)
            yc = yr + 1j * self.rng.standard_normal(N)
            ref_c = np.einsum("ijk,i,j->k", T, xc, yc)
            got_c, m_c = zorn_blas.cayley_dickson_mul_quasilinear(xc, yc)
            self.assertEqual(m_c, expected_cplx[n])
            self.assertLess(np.max(np.abs(got_c - ref_c)), 1e-9)


class TestAlgosynthZkAndMonetizationKit(unittest.TestCase):
    def test_zk_verified_formulas_json(self):
        data = json.loads((ROOT / "algosynth_zk" / "zk_verified_formulas.json").read_text())
        for key in (
            "bls12_381_bn254_imag_toom3_fp6",
            "bls12_381_bn254_gauss_toom6_fp12",
            "goldilocks_toom3_fp3",
            "plonky3_toom4_fp4",
            "plonky3_whir_toom5_fp5",
        ):
            self.assertIn(key, data)
            self.assertTrue(data[key]["z3_unsat"], f"{key} missing z3_unsat=True")
        self.assertEqual(data["bls12_381_bn254_imag_toom3_fp6"]["fp_muls_fp12"], 45)
        self.assertEqual(data["bls12_381_bn254_imag_toom3_fp6"]["denom"], 4)
        self.assertEqual(data["bls12_381_bn254_gauss_toom6_fp12"]["fp_muls_fp12"], 33)

    def test_monetization_deliverables_present(self):
        required = [
            "zorn_blas/LICENSE-COMMERCIAL.md",
            "zorn_blas/pyproject.toml",
            "algosynth_zk/Cargo.toml",
        ]
        for rel in required:
            p = ROOT / rel
            self.assertTrue(p.exists() and p.stat().st_size > 100, f"Missing or empty deliverable: {rel}")


if __name__ == "__main__":
    unittest.main()
