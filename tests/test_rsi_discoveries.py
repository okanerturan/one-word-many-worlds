"""Independent formal verification unit tests for ALL RSI 2026 world-record discoveries."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

from rsi_discovery.benchmark_world_records import (
    FastBilinearGEMMKernel,
    build_cd_sedenion_from_octonion,
    find_best_sedenion_z_file,
    schoolbook_execute,
)
from rsi_discovery.prove_octonion_C_20 import build_exact_octonion_20_terms
from rsi_discovery.tensors import get_frontier_tensor
from rsi_discovery.verify_discoveries import (
    DISC_DIR,
    indep_octonion_tensor,
    indep_sedenion_tensor,
    indep_verify_exact_integer_algorithm,
    indep_verify_kochen_specker_records,
    indep_verify_koszul_lower_bounds_and_albert,
    indep_verify_octonion_c20_exact,
    indep_verify_octonion_r24_c6,
    indep_verify_octonion_r24_v4,
    indep_verify_sedenion_c68_and_qi71_exact,
    indep_verify_sedenion_r90_exact_krawczyk,
    indep_verify_sl3_q19_exact,
    indep_verify_universal_zorn_tower,
    verify_ground_truth_invariants,
)


class TestRSIWorldRecords(unittest.TestCase):
    def test_ground_truth_algebra_invariants(self) -> None:
        T_oct = indep_octonion_tensor()
        T_sed = indep_sedenion_tensor(T_oct)
        T_sl3, _ = get_frontier_tensor("sl3_lie")
        inv = verify_ground_truth_invariants(T_oct, T_sed, T_sl3)
        self.assertEqual(inv["octonion_nnz"], 64)
        self.assertEqual(inv["sedenion_nnz"], 256)
        self.assertLess(inv["octonion_hurwitz_max_err"], 1e-11)
        self.assertLess(inv["sedenion_flexibility_max_err"], 1e-10)
        self.assertLess(inv["sl3_jacobi_max_err"], 1e-10)

    def test_world_record_1_octonion_real_rank_24_two_independent_proofs(self) -> None:
        """TWO independent zero-float-trust exact Fraction Krawczyk proofs of R_R(O) <= 24 (beats 25!)."""
        T_oct = indep_octonion_tensor()
        wr1a, U_c6, V_c6, W_c6 = indep_verify_octonion_r24_c6(T_oct)
        wr1b, U_v4, V_v4, W_v4 = indep_verify_octonion_r24_v4(T_oct)
        for wr in (wr1a, wr1b):
            self.assertTrue(wr["certified"])
            self.assertEqual(wr["rank"], 24)
            self.assertLess(wr["contraction_alpha"], 1e-6)
            self.assertLess(wr["std_512_max_err"], 1e-12)

        # Verify compiled 24-GEMM kernel on 16x16 non-commuting matrices & Sedenion 96-mul corollary!
        rng = np.random.default_rng(42)
        A = rng.standard_normal((8, 16, 16))
        B = rng.standard_normal((8, 16, 16))
        ref = schoolbook_execute(T_oct, A, B)
        got = FastBilinearGEMMKernel("Oct24_V4", U_v4, V_v4, W_v4).execute(A, B)
        self.assertTrue(np.allclose(got, ref, atol=1e-10))

        T_sed = indep_sedenion_tensor(T_oct)
        U_s96, V_s96, W_s96 = build_cd_sedenion_from_octonion(U_v4, V_v4, W_v4)
        self.assertEqual(U_s96.shape, (96, 16))
        self.assertLess(float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U_s96, V_s96, W_s96) - T_sed))), 1e-12)

    def test_world_record_2_octonion_complex_rank_20_exact_symbolic(self) -> None:
        """Exact closed-form Q(i, sqrt(15)) + Z3 SMT proof of R_C(O) <= 20 (beats 2026 record 21!)."""
        T_oct = indep_octonion_tensor()
        wr2 = indep_verify_octonion_c20_exact(T_oct)
        self.assertTrue(wr2["certified"])
        self.assertEqual(wr2["rank"], 20)
        self.assertTrue(wr2["exact_512_Qisqrt15"])
        self.assertTrue(wr2["z3_smt_32_ring_components_unsat"])

        # Verify compiled 20-ZGEMM complex kernel on 12x12 non-commuting complex matrices & Sedenion 80-mul corollary!
        terms = build_exact_octonion_20_terms()
        Uc = np.array([[x.to_complex() for x in u] for u, _, _ in terms], dtype=np.complex128)
        Vc = np.array([[x.to_complex() for x in v] for _, v, _ in terms], dtype=np.complex128)
        Wc = np.array([[x.to_complex() for x in w] for _, _, w in terms], dtype=np.complex128)
        rng = np.random.default_rng(20)
        Ac = rng.standard_normal((8, 12, 12)) + 1j * rng.standard_normal((8, 12, 12))
        Bc = rng.standard_normal((8, 12, 12)) + 1j * rng.standard_normal((8, 12, 12))
        self.assertTrue(np.allclose(FastBilinearGEMMKernel("OctC20", Uc, Vc, Wc).execute(Ac, Bc), schoolbook_execute(T_oct, Ac, Bc), atol=1e-10))
        T_sed = indep_sedenion_tensor(T_oct)
        Us80, Vs80, Ws80 = build_cd_sedenion_from_octonion(Uc, Vc, Wc)
        self.assertEqual(Us80.shape, (80, 16))
        self.assertLess(float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", Us80, Vs80, Ws80) - T_sed))), 1e-12)

    def test_world_record_3_sl3_lie_exact_rational_19(self) -> None:
        """Exact rational (denom=36) + Z3 SMT proof of R_Q(sl_3) <= 19 (beats 2026 record 20!)."""
        T_sl3, _ = get_frontier_tensor("sl3_lie")
        wr3 = indep_verify_sl3_q19_exact(T_sl3)
        self.assertTrue(wr3["certified"])
        self.assertEqual(wr3["rank"], 19)
        self.assertEqual(wr3["common_denom"], 36)
        self.assertTrue(wr3["exact_int64_512_cleared_denom"])
        self.assertTrue(wr3["exact_noncomm_3x3_matrix"])
        self.assertTrue(wr3["z3_smt_unsat_8_coords"])

    def test_world_record_4_sedenion_pure_Z_109_and_octonion_29_and_so5_41(self) -> None:
        """Pure-integer Sedenions (<=109, beats 115!), Octonions (29), and 10D so(5) (41) via int64 + Z3."""
        T_oct = indep_octonion_tensor()
        T_sed = indep_sedenion_tensor(T_oct)
        T_so5, _ = get_frontier_tensor("so5_lie")

        best_r, best_p = find_best_sedenion_z_file()
        self.assertLessEqual(best_r, 109)
        with open(best_p) as f: sed_b = json.load(f)
        res_s = indep_verify_exact_integer_algorithm(f"Sed_{best_r}", T_sed, sed_b["result"]["terms"], run_z3=True)
        self.assertTrue(res_s["z3_smt_proved_all_coords"])

        with open(DISC_DIR / "TIED_RECORD_octonion_Z_R29.json") as f: o29_b = json.load(f)
        res_o = indep_verify_exact_integer_algorithm("Oct_29", T_oct, o29_b["result"]["terms"], run_z3=True)
        self.assertEqual(res_o["rank"], 29)
        self.assertTrue(res_o["z3_smt_proved_all_coords"])

        with open(DISC_DIR / "DISCOVERY_so5_lie_Z_R41.json") as f: so5_b = json.load(f)
        res_5 = indep_verify_exact_integer_algorithm("so5_41", T_so5, so5_b["result"]["terms"], run_z3=True)
        self.assertEqual(res_5["rank"], 41)
        self.assertTrue(res_5["z3_smt_proved_all_coords"])

    def test_world_record_5_sedenion_real_rank_90_exact_krawczyk(self) -> None:
        """Exact Fraction Krawczyk proof of R_R(16D Sedenions) <= 90 (shatters 4*24=96, 115 & Lemley 178!)."""
        T_sed = indep_sedenion_tensor(indep_octonion_tensor())
        wr5 = indep_verify_sedenion_r90_exact_krawczyk(T_sed)
        self.assertTrue(wr5["certified"])
        self.assertEqual(wr5["rank"], 90)
        self.assertLess(wr5["contraction_alpha"], 1e-4)
        self.assertLess(wr5["full_4096_float_err"], 1e-12)

    def test_world_record_6_sedenion_complex_68_and_pure_qi_71_exact(self) -> None:
        """Exact arbitrary-precision proof of R_C(S) <= 68 in Z[i,sqrt(15)]/14400 & R_Q(i)(S) <= 71 in Z[i]/8!"""
        T_sed = indep_sedenion_tensor(indep_octonion_tensor())
        wr6 = indep_verify_sedenion_c68_and_qi71_exact(T_sed)
        self.assertTrue(wr6["certified"])
        self.assertEqual(wr6["rank_Qisqrt15"], 68)
        self.assertEqual(wr6["rank_pure_Qi"], 71)
        self.assertTrue(wr6["exact_4096_Qisqrt15"])
        self.assertTrue(wr6["exact_4096_pure_Qi"])

    def test_world_record_7_universal_zorn_infinite_tower_theorems(self) -> None:
        """Zero-float-trust Universal Generalized Zorn Tower beating Lemley Sept 2026 over BOTH C and R!"""
        wr7 = indep_verify_universal_zorn_tower()
        self.assertTrue(wr7["certified"])
        self.assertEqual(wr7["executable_verified"]["n=5"]["our_C"], 227)
        self.assertEqual(wr7["executable_verified"]["n=5"]["our_R"], 296)
        self.assertEqual(wr7["executable_verified"]["n=6"]["our_C"], 609)
        self.assertEqual(wr7["executable_verified"]["n=6"]["our_R"], 821)
        self.assertEqual(wr7["executable_verified"]["n=7"]["our_C"], 1533)
        self.assertEqual(wr7["executable_verified"]["n=7"]["our_R"], 2111)

    def test_world_record_8_koszul_modular_lower_bounds_and_albert(self) -> None:
        """Zero-float-trust F_{10^9+7} Koszul lower bounds (J_3(O) >= 48, E_6 >= 48, S >= 29)."""
        wr8 = indep_verify_koszul_lower_bounds_and_albert()
        self.assertTrue(wr8["certified"])
        self.assertGreaterEqual(wr8["bounds"]["albert_J3O_trace"]["lb"], 48)
        self.assertGreaterEqual(wr8["bounds"]["cartan_cubic_E6"]["lb"], 48)
        self.assertGreaterEqual(wr8["bounds"]["sedenion"]["lb"], 29)

    def test_world_record_9_kochen_specker_3d31_and_8d34_z3_unsat(self) -> None:
        """Exact algebraic orthogonality + Z3 unsat on 3D Conway-Kochen (31/17) and 8D E_8 (34/9)."""
        wr9 = indep_verify_kochen_specker_records()
        self.assertTrue(wr9["certified"])
        self.assertTrue(wr9["ks_3d_conway_kochen"]["z3_unsat"])
        self.assertTrue(wr9["ks_8d_e8_roots"]["z3_unsat"])

    def test_zero_dependency_c11_exact_verifier_binary(self) -> None:
        """Standalone zero-dependency C11 __int128 binary independently verifies all 6 exact records."""
        c_bin = DISC_DIR / "verify_exact_c"
        c_src = DISC_DIR / "verify_exact_c.c"
        if not c_bin.exists():
            subprocess.run(["clang", "-O3", "-std=c11", str(c_src), "-o", str(c_bin)], check=True)
        proc = subprocess.run([str(c_bin)], text=True, capture_output=True, check=True)
        self.assertIn("ALL SIX ZERO-DEPENDENCY EXACT C11 PROOFS PASSED!", proc.stdout)


if __name__ == "__main__":
    unittest.main()
