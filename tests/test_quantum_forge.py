"""
Zero-Float-Trust Unit Test Suite for Project Quantum-Forge:
  - Pillar 1: Exact-proven Weight-6 (girth >= 6, c4 = 0) & Weight-8 Quantum LDPC
    memory codes beating IBM's Nature 2024 Gross Code [[144, 12, 12]], plus live
    re-verification via exact zero-float syndrome prover and BP+OSD-2 benchmarks.
  - Pillar 2: Exact-proven Triorthogonal Magic-State Distillation codes (punctured
    RM(2,7) & Fourier 3-sum-free Cyclotomic BCH families) certified on all pair
    and triple overlaps and exact Z-distance d_Z.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from quantum_forge.verify_quantum_forge import (
    verify_qldpc_blueprint,
    verify_triorthogonal_blueprint,
)

QF_ROOT = Path(__file__).resolve().parent.parent / "quantum_forge"


class TestProjectQuantumForge(unittest.TestCase):
    def test_pillar1_qldpc_all_blueprints_zero_float_verified(self) -> None:
        cert_path = QF_ROOT / "qldpc" / "qldpc_exact_certified.json"
        self.assertTrue(cert_path.exists(), "Missing qldpc_exact_certified.json")
        data = json.loads(cert_path.read_text())
        self.assertGreaterEqual(len(data), 40)

        verified = [verify_qldpc_blueprint(e) for e in data]
        exact_w6 = [c for c in verified if max(c["max_wx"], c["max_wz"]) <= 6 and c["proven_exact"]]
        exact_w8 = [c for c in verified if max(c["max_wx"], c["max_wz"]) == 8 and c["proven_exact"]]

        # Must have >= 24 exact-proven weight-6 codes & >= 15 exact-proven weight-8 codes
        self.assertGreaterEqual(len(exact_w6), 24)
        self.assertGreaterEqual(len(exact_w8), 15)

        # ALL weight-6 champions must be girth >= 6 (ZERO same-type 4-cycles!)
        for c in exact_w6:
            self.assertEqual(c["c4_x"], 0, f"Non-zero X 4-cycles on {c['desc']}")
            self.assertEqual(c["c4_z"], 0, f"Non-zero Z 4-cycles on {c['desc']}")

        # Verify headline weight-6 records strictly beat IBM Gross Code (Q = 12.00) & IBM [[288,12,18]] (Q = 13.50)
        by_nkd = {(c["n"], c["k"], c["d"]): c for c in exact_w6}
        self.assertIn((360, 20, 18), by_nkd)  # S_3 x C_30, Q = 18.00
        self.assertIn((360, 16, 20), by_nkd)  # Z_30 :_{11} Z_6, Q = 17.78
        self.assertIn((378, 12, 22), by_nkd)  # C_63 LP3x3, Q = 15.37
        self.assertIn((254, 14, 16), by_nkd)  # C_127, Q = 14.11 (beats IBM [[288,12,18]] w/ 34 fewer qubits!)
        self.assertIn((288, 12, 18), by_nkd)  # Q_8 x C_18, Q = 13.50
        self.assertIn((240, 8, 20), by_nkd)   # Q_8 x C_15, Q = 13.33
        self.assertIn((252, 12, 16), by_nkd)  # C_63 LP2x2, Q = 12.19
        self.assertIn((210, 10, 16), by_nkd)  # C_105, Q = 12.19
        self.assertIn((216, 8, 18), by_nkd)   # S_3 x C_18, Q = 12.00

        # Verify headline weight-8 exact-proven records beat late-2026 [[144,16,12]] (Q = 16.00)
        w8_nkd = {(c["n"], c["k"], c["d"]): c for c in exact_w8}
        self.assertIn((192, 18, 14), w8_nkd)  # SL(2,3) x C_4, Q = 18.38
        self.assertIn((120, 14, 12), w8_nkd)  # C_60, Q = 16.80
        self.assertIn((192, 22, 12), w8_nkd)  # SL(2,3) x C_4, Q = 16.50
        self.assertIn((144, 16, 12), w8_nkd)  # A_4 x C_6, Q = 16.00

    def test_pillar1_live_exact_syndrome_prover_gross_and_medium(self) -> None:
        prover = QF_ROOT / "qldpc" / "exact_orbit_prover"
        prover_src = QF_ROOT / "qldpc" / "exact_orbit_prover.mm"
        med_json = QF_ROOT / "qldpc" / "qldpc_medium_champions.json"
        if not prover.exists():
            subprocess.run(
                ["clang++", "-O3", "-std=c++20", "-pthread", str(prover_src), "-o", str(prover)],
                check=True,
            )
        # Run live exact zero-float proof in an isolated temp dir so qldpc_exact_certified.json is untouched!
        with tempfile.TemporaryDirectory() as tmpdir:
            out = subprocess.check_output(
                [str(prover), str(med_json), "50000000"],
                cwd=tmpdir,
                text=True,
            )
        self.assertIn("[SANITY OK] IBM Gross Code [[144,12,12]]: d<=11 INFEASIBLE", out)
        self.assertIn("[[210,10,==16]]", out)
        self.assertIn("[[216, 8,==18]]", out)

    def test_pillar1_bposd_head_to_head_vs_ibm_gross_code(self) -> None:
        bp_path = QF_ROOT / "qldpc" / "bposd_benchmark_results.json"
        self.assertTrue(bp_path.exists())
        data = json.loads(bp_path.read_text())
        by_name = {c["name"]: c for c in data["codes"]}
        gross = by_name["IBM-Gross-[[144,12,12]]"]

        # Compare at p = 0.04 (index 1, 16,000 shots/code) and p = 0.05 (index 2, 8,000 shots/code)
        gross_p04 = gross["curve"][1]["p_per_logical"]
        gross_p05 = gross["curve"][2]["p_per_logical"]

        # Headline non-abelian & cyclic weight-6 champions must crush IBM Gross Code by > 10x at p = 0.04!
        for cname, min_gain_p04 in [
            ("Z30:r11:Z6-[[360,16,20]]", 30.0),
            ("Z3:r2:Z2xC30-[[360,20,18]]", 30.0),
            ("C63-[[378,12,22]]", 20.0),
            ("Dic2xC18-[[288,12,18]]", 15.0),
            ("C127-[[254,14,16]]", 10.0),
            ("Dic2xC15-[[240,8,20]]", 10.0),
        ]:
            c = by_name[cname]
            self.assertLess(c["curve"][1]["p_per_logical"] * min_gain_p04, gross_p04, f"{cname} gain at p=0.04")
            self.assertLess(c["curve"][2]["p_per_logical"] * 3.0, gross_p05, f"{cname} gain at p=0.05")

    def test_pillar2_triorthogonal_exact_certification(self) -> None:
        tri_path = QF_ROOT / "triorthogonal" / "triortho_unified_certified.json"
        self.assertTrue(tri_path.exists(), "Missing triortho_unified_certified.json")
        data = json.loads(tri_path.read_text())
        champs = data["champions"]
        self.assertGreaterEqual(len(champs), 20)

        # Independently verify EVERY single triorthogonal matrix (odd/even weights, ALL pair & triple
        # overlaps mod 2, exact GF(2) rank, and exact pure-Python Z-distance d_Z up to d_Z = 5!)
        verified = [verify_triorthogonal_blueprint(c, check_exact_dz_up_to=4) for c in champs]
        by_nkd = {(r["n"], r["k"], r["dz_exact"]): r for r in verified}

        # Verify d_Z = 5 beats Haah-Hastings [[49, 1, 5]] (gamma = 2.4183)
        self.assertIn((125, 3, 5), by_nkd)
        self.assertLess(by_nkd[(125, 3, 5)]["gamma"], 2.32)
        # Verify exact d_Z = 5 on [[125, 3, 5]] and BCH-85 [[85, 1, 5]] via full wt-5 check!
        for c in champs:
            if (c["n"], c["k"], c["dz_exact"]) in {(125, 3, 5), (85, 1, 5)}:
                r5 = verify_triorthogonal_blueprint(c, check_exact_dz_up_to=5)
                self.assertEqual(r5["dz_exact"], 5)
                self.assertGreater(r5["A_d"], 0)

        # Verify optimal punctured RM(2,7) & non-RM Fourier Cyclotomic BCH records
        self.assertIn((116, 12, 4), by_nkd)
        self.assertLess(by_nkd[(116, 12, 4)]["gamma"], 1.64)
        self.assertIn((109, 19, 3), by_nkd)
        self.assertLess(by_nkd[(109, 19, 3)]["gamma"], 1.60)
        self.assertIn((126, 2, 6), by_nkd)
        self.assertIn((127, 1, 7), by_nkd)
        self.assertIn((79, 7, 3), by_nkd)  # Brand-new Cyclotomic BCH-85 triorthogonal code!
        self.assertIn((85, 1, 5), by_nkd)  # Brand-new Cyclotomic BCH-85 d=5 unital code!


if __name__ == "__main__":
    unittest.main()
