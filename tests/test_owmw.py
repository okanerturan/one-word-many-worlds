"""Comprehensive unit & formal soundness tests for One Word, Many Worlds (v3)."""

from __future__ import annotations

import random
import unittest

import numpy as np

from owmw.ast_core import App, C, RewriteRule, V, anti_unify, canonicalize_vars, match_pattern, rename_ops, subst, unify
from owmw.egraph import EGraph
from owmw.interface_discovery import discover_all_interfaces, get_abstract_axioms, translate_rules_to_world
from owmw.tensor_compiler import (
    eval_numpy_graph,
    exact_flops_and_transposes,
    generate_rectangular_tensor_problem,
    optimize_tensor_graph_egraph,
)
from owmw.worlds import build_all_worlds, verify_identity, verify_z3


class TestAstCore(unittest.TestCase):
    def test_unify_and_anti_unify(self) -> None:
        e1 = App("plus", App("times", V("a"), V("b")), App("times", V("a"), V("c")))
        e2 = App("plus", App("times", V("x"), C("one")), App("times", V("x"), V("y")))
        gen, _, _ = anti_unify(e1, e2)
        env1 = match_pattern(gen, e1)
        env2 = match_pattern(gen, e2)
        self.assertIsNotNone(env1)
        self.assertIsNotNone(env2)
        assert env1 is not None and env2 is not None
        self.assertEqual(subst(gen, env1), e1)
        self.assertEqual(subst(gen, env2), e2)

        u = unify(App("f", V("x"), C("a")), App("f", C("b"), V("y")))
        self.assertIsNotNone(u)
        assert u is not None
        self.assertEqual(u["?x"], C("b"))
        self.assertEqual(u["?y"], C("a"))

        # Simultaneous swap canonicalization & rule application must never loop!
        cl, cr = canonicalize_vars(App("op", V("y"), V("x")), App("op", V("x"), V("y")))
        self.assertEqual(cl, App("op", V("x"), V("y")))
        self.assertEqual(cr, App("op", V("y"), V("x")))
        from owmw.ast_core import apply_rule_at_root
        swap_r = RewriteRule("swap", App("op", V("x"), V("y")), App("op", V("y"), V("x")))
        self.assertEqual(apply_rule_at_root(swap_r, App("op", V("y"), V("x"))), App("op", V("x"), V("y")))


class TestZ3AndWorlds(unittest.TestCase):
    def test_z3_bitvec32_proves_true_and_refutes_false(self) -> None:
        worlds = build_all_worlds()
        bv = worlds["bitvec32"]
        # True: ~(~x | ~y) == x & y (De Morgan + double negation)
        lhs = App("bvnot", App("bvor", App("bvnot", V("x")), App("bvnot", V("y"))))
        rhs = App("bvand", V("x"), V("y"))
        self.assertIs(verify_z3(bv, lhs, rhs), True)

        # False: ~(x | y) != ~x | ~y
        bad_rhs = App("bvor", App("bvnot", V("x")), App("bvnot", V("y")))
        self.assertIs(verify_z3(bv, App("bvnot", App("bvor", V("x"), V("y"))), bad_rhs), False)

    def test_z3_int_ring_factoring(self) -> None:
        worlds = build_all_worlds()
        ir = worlds["int_ring"]
        lhs = App("add", App("mul", V("x"), V("y")), App("mul", V("x"), V("z")))
        rhs = App("mul", V("x"), App("add", V("y"), V("z")))
        self.assertIs(verify_z3(ir, lhs, rhs), True)


class TestInterfaceDiscovery(unittest.TestCase):
    def test_cross_signature_invention(self) -> None:
        worlds = build_all_worlds()
        als = discover_all_interfaces(worlds)

        # Groups, Quantum, Guarded Matrix Inverse -> Full Group + InvolutiveMonoid
        for wkey in ("groups", "quantum", "mat_inv_guarded"):
            matched = set().union(*(a.matched_interfaces for a in als[wkey]))
            self.assertIn("Group", matched, wkey)
            self.assertIn("InvolutiveMonoid", matched, wkey)

        # Lists & Tensor MatMul+T -> InvolutiveMonoid ONLY (NOT Group!)
        for wkey in ("lists", "tensor_T"):
            matched = set().union(*(a.matched_interfaces for a in als[wkey]))
            self.assertIn("InvolutiveMonoid", matched, wkey)
            self.assertNotIn("Group", matched, wkey)

        # Unguarded Matrix Inverse & Negative Control -> NOT Group, NOT InvolutiveMonoid
        for wkey in ("mat_inv_unguarded", "neg_control"):
            matched = set().union(*(a.matched_interfaces for a in als[wkey]))
            self.assertNotIn("Group", matched, wkey)
            self.assertNotIn("InvolutiveMonoid", matched, wkey)

        # Tropical Min-Plus automatically discovers plus=tmin, times=tplus, zero=inf, one=tzero!
        trop_semi = [a for a in als["tropical"] if "DistributiveSemiring" in a.matched_interfaces]
        self.assertEqual(len(trop_semi), 1)
        self.assertEqual(trop_semi[0].role_to_op, {"plus": "tmin", "times": "tplus", "zero": "inf", "one": "tzero"})
        self.assertIn("IdempotentSemiring", trop_semi[0].matched_interfaces)

        # IntRing discovers DistributiveSemiring (NOT IdempotentSemiring!)
        int_semi = [a for a in als["int_ring"] if "DistributiveSemiring" in a.matched_interfaces]
        self.assertEqual(len(int_semi), 1)
        self.assertNotIn("IdempotentSemiring", int_semi[0].matched_interfaces)

        # BitVec32 discovers BooleanAlgebra + IdempotentSemiring + DistributiveSemiring!
        bv_semi = [a for a in als["bitvec32"] if "BooleanAlgebra" in a.matched_interfaces]
        self.assertEqual(len(bv_semi), 1)
        self.assertEqual(bv_semi[0].role_to_op["not"], "bvnot")


class TestEGraphAndTensorCompiler(unittest.TestCase):
    def test_egraph_nonconfluent_factoring(self) -> None:
        # 1. General non-commutative DistributiveSemiring: (a*b + a*c) == a*(b + c)
        axioms_nc = get_abstract_axioms("DistributiveSemiring")
        eg1 = EGraph(record_proofs=True)
        lhs1 = App("plus", App("times", V("a"), V("b")), App("times", V("a"), V("c")))
        rhs1 = App("times", V("a"), App("plus", V("b"), V("c")))
        id_l1, id_r1 = eg1.add_expr(lhs1), eg1.add_expr(rhs1)
        rep1 = eg1.saturate(axioms_nc, max_iters=5, node_limit=600, goal_pair=(id_l1, id_r1))
        self.assertTrue(rep1.found_equiv)

        # 2. CommutativeSemiring (IntRing / Tropical / BitVec): (a*b + c*a) == a*(b + c)
        axioms_c = get_abstract_axioms("CommutativeSemiring")
        eg2 = EGraph(record_proofs=True)
        lhs2 = App("plus", App("times", V("a"), V("b")), App("times", V("c"), V("a")))
        rhs2 = App("times", V("a"), App("plus", V("b"), V("c")))
        id_l2, id_r2 = eg2.add_expr(lhs2), eg2.add_expr(rhs2)
        rep2 = eg2.saturate(axioms_c, max_iters=6, node_limit=800, goal_pair=(id_l2, id_r2))
        self.assertTrue(rep2.found_equiv)
        best, cost = eg2.extract(id_l2)
        self.assertLessEqual(cost, 5.0)

    def test_rectangular_tensor_egraph_cuts_flops_and_preserves_numerics(self) -> None:
        worlds = build_all_worlds()
        als = discover_all_interfaces(worlds)
        t_al = [a for a in als["tensor_T"] if "InvolutiveMonoid" in a.matched_interfaces][0]
        t_rules = translate_rules_to_world(get_abstract_axioms("InvolutiveMonoid"), t_al)

        rng = random.Random(123)
        prob = generate_rectangular_tensor_problem(rng, chain_len=5, inject_transposes=True)
        res = optimize_tensor_graph_egraph(prob, t_rules, max_iters=7, node_limit=1000, bench_repeats=3)
        self.assertTrue(res.numerically_exact)
        self.assertLessEqual(res.opt_flops, res.orig_flops)
        self.assertLessEqual(res.opt_transposes, res.orig_transposes)

    def test_nonconfluent_semiring_pairs_nontrivial(self) -> None:
        from benchmarks.run_all import build_nonconfluent_pairs
        worlds = build_all_worlds()
        als = discover_all_interfaces(worlds)
        al_int = [a for a in als["int_ring"] if "CommutativeSemiring" in a.matched_interfaces][0]
        pairs = build_nonconfluent_pairs(
            "CommutativeSemiring", get_abstract_axioms("CommutativeSemiring"),
            worlds["int_ring"], al_int, count=10, rng=random.Random(7), steps_lhs=4, steps_rhs=4,
        )
        self.assertEqual(len(pairs), 10)


if __name__ == "__main__":
    unittest.main()
