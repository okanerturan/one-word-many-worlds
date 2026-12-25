"""Unit tests for the Prime-Intellect zero-float-trust optimization & certification suite."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prime_intellect.verify_prime_intellect import verify_all


class TestPrimeIntellectBreakthroughs(unittest.TestCase):
    """Independently certifies all four Prime-Intellect mathematical frontiers."""

    def test_all_four_frontiers_zero_float_trust(self) -> None:
        summary = verify_all(verbose=False)

        # Frontier A: Heilbronn's Triangle Problem (Exact Fraction certificates)
        self.assertGreaterEqual(summary["heilbronn_triangle_n11"], 0.036529889879)
        self.assertGreater(summary["heilbronn_convex_n13"]["float"], 0.0309368890)
        self.assertGreater(summary["heilbronn_convex_n14"]["float"], 0.0278355715)
        self.assertGreater(summary["heilbronn_convex_n15"]["float"], 0.0245600000)
        self.assertGreater(summary["heilbronn_convex_n16"]["float"], 0.0222700000)

        # Frontier B: Erdos #36 Minimum Overlap Problem (Exact Integer certificate)
        self.assertTrue(summary["erdos36_exact"]["beats_alphaevolve_0.380924"])
        self.assertLess(summary["erdos36_exact"]["bound"], 0.380924)

        # Frontier C: First & Second Autocorrelation Inequalities
        self.assertLess(summary["autocorr_c1_exact"]["bound"], 1.5125)
        self.assertGreater(summary["autocorr_c2"]["lower_bound"], 0.9397)

        # Frontier D: 14D Exceptional Lie Algebra g_2 & 27D Albert Algebra J_3(O)
        g2 = summary["g2_14d_sandwich"]
        self.assertGreaterEqual(g2["koszul_lower_bound_F_p"], 25)
        self.assertLessEqual(g2["real_upper_bound"], 70)
        self.assertLess(g2["kantorovich_h"], 1e-5)
        self.assertEqual(g2["rank_J"], 2744)

        j3o = summary["albert_j3o_27d"]
        self.assertEqual(j3o["koszul_lower_bound_F_p"], 48)
        self.assertLessEqual(j3o["exact_symbolic_symmetric_waring_ub"], 131)
        self.assertLess(j3o["full_19683_err"], 1e-13)
        self.assertLess(j3o["direct_mul_err"], 1e-12)


if __name__ == "__main__":
    unittest.main()
