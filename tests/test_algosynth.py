"""Mathematical sanity & formal soundness tests for AlgoSynth specifications & compiler."""

from __future__ import annotations

import unittest
import numpy as np

from owmw.algosynth import (
    BilinearSpec,
    _biquat_pauli_entries,
    _cross7d_entries,
    _dual_quat_entries,
    _octonion_cayley_dickson_entries,
    _quat_entries,
    _sl3_lie_bracket_entries,
    build_frontier_specs,
    discover_algorithm,
)
from owmw.algo_compiler import CompiledMatrixKernel, benchmark_bn254_zk_tower


def _eval_bilinear(du: int, dv: int, dw: int, entries, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros(dw, dtype=np.float64)
    for i, j, k, c in entries:
        out[k] += float(c) * x[i] * y[j]
    return out


class TestAlgebraicSpecs(unittest.TestCase):
    def test_octonion_multiplicative_norm(self) -> None:
        """Octonions O must satisfy ||x * y||^2 == ||x||^2 * ||y||^2 (Hurwitz's theorem!)."""
        entries = _octonion_cayley_dickson_entries(split=False)
        rng = np.random.default_rng(1)
        for _ in range(10):
            x = rng.standard_normal(8)
            y = rng.standard_normal(8)
            xy = _eval_bilinear(8, 8, 8, entries, x, y)
            self.assertAlmostEqual(float(np.dot(xy, xy)), float(np.dot(x, x) * np.dot(y, y)), places=9)

    def test_split_octonion_quadratic_norm(self) -> None:
        """Split-Octonions O_s must preserve signature (4, 4) quadratic form Q(xy) == Q(x)Q(y)."""
        entries = _octonion_cayley_dickson_entries(split=True)
        sig = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64)
        rng = np.random.default_rng(2)
        for _ in range(10):
            x = rng.standard_normal(8)
            y = rng.standard_normal(8)
            xy = _eval_bilinear(8, 8, 8, entries, x, y)
            qx = float(np.sum(sig * x * x))
            qy = float(np.sum(sig * y * y))
            qxy = float(np.sum(sig * xy * xy))
            self.assertAlmostEqual(qxy, qx * qy, places=9)

    def test_cross7d_orthogonality_and_norm(self) -> None:
        """7D cross product must satisfy (u x v)·u = 0, (u x v)·v = 0, and ||u x v||^2 = ||u||^2||v||^2 - (u·v)^2."""
        entries = _cross7d_entries()
        rng = np.random.default_rng(3)
        for _ in range(10):
            u = rng.standard_normal(7)
            v = rng.standard_normal(7)
            w = _eval_bilinear(7, 7, 7, entries, u, v)
            self.assertAlmostEqual(float(np.dot(w, u)), 0.0, places=9)
            self.assertAlmostEqual(float(np.dot(w, v)), 0.0, places=9)
            self.assertAlmostEqual(
                float(np.dot(w, w)),
                float(np.dot(u, u) * np.dot(v, v) - np.dot(u, v) ** 2),
                places=9,
            )

    def test_sl3_jacobi_and_antisymmetry(self) -> None:
        """sl_3 Lie bracket must satisfy [X, Y] = -[Y, X] and Jacobi identity."""
        entries = _sl3_lie_bracket_entries()
        rng = np.random.default_rng(4)
        for _ in range(10):
            x, y, z = rng.standard_normal(8), rng.standard_normal(8), rng.standard_normal(8)
            xy = _eval_bilinear(8, 8, 8, entries, x, y)
            yx = _eval_bilinear(8, 8, 8, entries, y, x)
            self.assertTrue(np.allclose(xy, -yx, atol=1e-10))
            j1 = _eval_bilinear(8, 8, 8, entries, x, _eval_bilinear(8, 8, 8, entries, y, z))
            j2 = _eval_bilinear(8, 8, 8, entries, y, _eval_bilinear(8, 8, 8, entries, z, x))
            j3 = _eval_bilinear(8, 8, 8, entries, z, _eval_bilinear(8, 8, 8, entries, x, y))
            self.assertTrue(np.allclose(j1 + j2 + j3, np.zeros(8), atol=1e-9))

    def test_dual_and_biquat_associativity(self) -> None:
        for entries in (_dual_quat_entries(), _biquat_pauli_entries()):
            rng = np.random.default_rng(5)
            x, y, z = rng.standard_normal(8), rng.standard_normal(8), rng.standard_normal(8)
            lhs = _eval_bilinear(8, 8, 8, entries, _eval_bilinear(8, 8, 8, entries, x, y), z)
            rhs = _eval_bilinear(8, 8, 8, entries, x, _eval_bilinear(8, 8, 8, entries, y, z))
            self.assertTrue(np.allclose(lhs, rhs, atol=1e-9))

    def test_end_to_end_discovery_z3_and_compile(self) -> None:
        specs = {s.name: s for s in build_frontier_specs(fast_mode=True)}
        alg_c = discover_algorithm(specs["complex_fp2"])
        self.assertEqual(alg_c.final_rank, 3)
        self.assertTrue(alg_c.z3_proved)
        self.assertTrue(alg_c.noncomm_matrix_safe)

        alg_q = discover_algorithm(specs["quaternion_int"])
        self.assertEqual(alg_q.final_rank, 8)
        self.assertTrue(alg_q.z3_proved)
        self.assertTrue(alg_q.noncomm_matrix_safe)

        # Verify compiled 8-GEMM quaternion kernel matches 16-GEMM schoolbook on 8x8 non-commuting matrices!
        kern = CompiledMatrixKernel.from_algorithm(alg_q)
        rng = np.random.default_rng(9)
        A = [rng.standard_normal((8, 8)) for _ in range(4)]
        B = [rng.standard_normal((8, 8)) for _ in range(4)]
        out = kern.execute_blocks(A, B)
        ref0 = A[0] @ B[0] - A[1] @ B[1] - A[2] @ B[2] - A[3] @ B[3]
        self.assertTrue(np.allclose(out[0], ref0, atol=1e-9))

    def test_peirce_idempotent_and_division_algebra_certification(self) -> None:
        from owmw.peirce_synth import (
            _tensor_dense,
            discover_nullspace_variety_z3,
            find_identity_q,
            find_nontrivial_idempotent_z3,
        )

        specs = {s.name: s for s in build_frontier_specs(fast_mode=True)}
        # 1. Biquaternions Cl(3,0) & Split-Octonions O_s have non-trivial dyadic idempotents
        for nm in ("biquaternion_pauli_int", "split_octonion_int"):
            T = _tensor_dense(specs[nm])
            one = find_identity_q(T)
            self.assertIsNotNone(one)
            e1 = find_nontrivial_idempotent_z3(T, one)
            self.assertIsNotNone(e1)
        # 2. Octonions O is a division algebra -> Z3 certifies NO dyadic idempotent exists
        T_oct = _tensor_dense(specs["octonion_int"])
        self.assertIsNone(find_nontrivial_idempotent_z3(T_oct, find_identity_q(T_oct)))

        # 3. Segre-variety nullspace synthesis discovers Toom-3 (9->5) & compiles bit-exact BN254 F_p^12 (144->45)
        alg_t3 = discover_nullspace_variety_z3(specs["poly2_fp3_rat"], max_coord=4)
        self.assertIsNotNone(alg_t3)
        self.assertEqual(alg_t3.final_rank, 5)
        self.assertTrue(alg_t3.z3_proved)
        self.assertEqual(alg_t3.required_primes_invertible, [2, 3])
        alg_fp2 = discover_algorithm(specs["complex_fp2"])
        zk = benchmark_bn254_zk_tower(alg_fp2, alg_t3, trials=20)
        self.assertEqual(zk["fp12_r1cs_discovered"], 45)
        self.assertEqual(zk["trials_bit_exact"], "20/20")


if __name__ == "__main__":
    unittest.main()
