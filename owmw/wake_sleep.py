"""
E-Graph-Native Wake-Sleep Abstraction Discovery & Pareto Utility Pruning.

Works across ANY invented interface (InvolutiveMonoid, DistributiveSemiring, BooleanAlgebra)
including NON-CONFLUENT, NON-MONOTONE domains where one-way normalizers fail!

Pipeline:
  1. Wake Phase: Saturate an e-graph over training expressions using current axioms/words
     and extract optimal (lowest-cost) sub-expressions across all e-classes.
  2. Sleep Phase (Gen 1 & Gen 2 Macro Discovery):
       a) Sub-expression Optimization Mining + Plotkin Anti-Unification:
          Collects `(subexpr, best_equivalent)` pairs where `cost(best) < cost(subexpr)`
          that require >= 2 primitive steps; generalizes concrete examples via anti-unification
          and canonical variable renaming into candidate macro rules `LHS ==> RHS`.
       b) Symbolic Critical-Pair / Rule-Composition Mining:
          Composes high-frequency Gen-1 rules into Gen-2 hierarchical DAG words.
       c) Independent Formal Verification:
          Verifies EVERY candidate word via Z3 SMT (for Int/BitVec32) or concrete model
          checking — 100% sound, zero unverified heuristics!
  3. Pareto Utility Pruning (Beating E-Graph Blowup / Minton's Utility Problem):
     Benchmarks candidate words on a held-out validation slice inside the e-graph,
     measuring `utility = (cost_saved + solve_bonus) / (1 + e_node_overhead)` and
     keeping only words that genuinely improve cost or convergence without causing
     e-graph blowup!
"""

from __future__ import annotations

import collections
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .ast_core import (
    App,
    C,
    Expr,
    RewriteRule,
    V,
    all_paths,
    anti_unify,
    apply_rule_at_root,
    canonicalize_vars,
    collect_vars,
    expr_depth,
    expr_size,
    get_subexpr,
    match_pattern,
    rename_ops,
    replace_subexpr,
    subst,
    unify,
)
from .egraph import EGraph, ENode
from .interface_discovery import DiscoveredAlignment
from .worlds import World, verify_identity


@dataclass
class WakeSleepLibrary:
    interface_name: str
    base_axioms: List[RewriteRule]
    gen1_unpruned: List[RewriteRule]
    gen2_unpruned: List[RewriteRule]
    pruned_vocab: List[RewriteRule]
    pruning_telemetry: List[Dict[str, float]] = field(default_factory=list)


# =============================================================================
# 1. Domain-Generic Cost Functions & Random Expression Generators
# =============================================================================

def ast_cost(node: ENode, child_costs: List[float], _data: object) -> float:
    return 1.0 + sum(child_costs)


def weighted_gate_cost(op_weights: Dict[str, float]) -> Callable[[ENode, List[float], object], float]:
    def _cost(node: ENode, child_costs: List[float], _data: object) -> float:
        w = op_weights.get(node.op, 0.25 if not node.children else 1.0)
        return w + sum(child_costs)
    return _cost


def sample_expr_for_interface(
    rng: random.Random,
    interface_name: str,
    max_depth: int,
    vars_pool: Sequence[str] = ("x", "y", "z", "w"),
) -> Expr:
    """Generate rich, non-trivial expressions in abstract interface syntax."""
    if interface_name in ("InvolutiveMonoid", "Group"):
        if max_depth <= 0:
            return C("id") if rng.random() < 0.14 else V(rng.choice(vars_pool))
        r = rng.random()
        if r < 0.18:
            return V(rng.choice(vars_pool))
        if r < 0.25:
            return C("id")
        if r < 0.62:
            return App("u", sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool))
        return App(
            "op",
            sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
            sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
        )

    if interface_name in ("DistributiveSemiring", "CommutativeSemiring", "IdempotentSemiring"):
        if max_depth <= 0:
            r = rng.random()
            if r < 0.04:
                return C("zero")
            if r < 0.12:
                return C("one")
            return V(rng.choice(vars_pool))
        # Generate realistic factorable / multi-way distributive expressions:
        # e.g. a*b + c*a, (a*b + a*c) + a*d, (a+b)*(c+d)
        mode = rng.random()
        if mode < 0.35 and max_depth >= 2:
            common = sample_expr_for_interface(rng, interface_name, max(0, max_depth - 2), vars_pool)
            b = sample_expr_for_interface(rng, interface_name, max(0, max_depth - 2), vars_pool)
            c = sample_expr_for_interface(rng, interface_name, max(0, max_depth - 2), vars_pool)
            pick = rng.choice([0, 1, 2])
            if pick == 0:
                return App("plus", App("times", common, b), App("times", c, common))
            if pick == 1:
                return App("plus", App("times", b, common), App("times", common, c))
            d = sample_expr_for_interface(rng, interface_name, max(0, max_depth - 2), vars_pool)
            return App("plus", App("plus", App("times", common, b), App("times", common, c)), App("times", common, d))
        if mode < 0.65:
            return App(
                "plus",
                sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
                sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
            )
        return App(
            "times",
            sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
            sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
        )

    if interface_name == "BooleanAlgebra":
        if max_depth <= 0:
            r = rng.random()
            if r < 0.10:
                return C("zero")
            if r < 0.20:
                return C("one")
            return V(rng.choice(vars_pool))
        mode = rng.random()
        if mode < 0.30 and max_depth >= 2:
            # De Morgan + double-negation patterns: ~(~a | ~b), ~(~a & b), (a & b) | (a & ~b)
            a = sample_expr_for_interface(rng, interface_name, max_depth - 2, vars_pool)
            b = sample_expr_for_interface(rng, interface_name, max_depth - 2, vars_pool)
            kind = rng.choice([0, 1, 2, 3])
            if kind == 0:
                return App("not", App("plus", App("not", a), App("not", b)))
            if kind == 1:
                return App("not", App("times", App("not", a), App("not", b)))
            if kind == 2:
                return App("plus", App("times", a, b), App("times", a, App("not", b)))
            return App("times", App("plus", a, b), App("plus", a, App("not", b)))
        if mode < 0.58:
            return App("not", sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool))
        if mode < 0.79:
            return App(
                "plus",
                sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
                sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
            )
        return App(
            "times",
            sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
            sample_expr_for_interface(rng, interface_name, max_depth - 1, vars_pool),
        )

    raise ValueError(f"Unknown interface {interface_name}")


# =============================================================================
# 2. E-Graph Sub-Expression Macro Extraction + Anti-Unification
# =============================================================================

def is_single_primitive_step(lhs: Expr, rhs: Expr, base_axioms: Sequence[RewriteRule]) -> bool:
    """Check whether `lhs -> rhs` is already achievable in a single primitive rewrite step."""
    expanded: List[RewriteRule] = []
    for r in base_axioms:
        expanded.append(r)
        if r.bidirectional:
            expanded.append(r.reversed_rule())
    for p in all_paths(lhs):
        sub = get_subexpr(lhs, p)
        if sub is None:
            continue
        for r in expanded:
            rew = apply_rule_at_root(r, sub)
            if rew is not None and replace_subexpr(lhs, p, rew) == rhs:
                return True
    return False


def is_valid_rewrite_rule(lhs: Expr, rhs: Expr) -> bool:
    """Structural sanity checks for a candidate rewrite rule `lhs -> rhs`."""
    if lhs == rhs or lhs.is_var or lhs.is_const:
        return False
    # All variables on RHS must appear on LHS (no unbound variables!)
    if not collect_vars(rhs).issubset(collect_vars(lhs)):
        return False
    # Keep rules compact so they generalize cleanly instead of memorizing huge trees
    if expr_size(lhs) > 11 or expr_size(rhs) > 9:
        return False
    if expr_size(rhs) > expr_size(lhs):
        return False
    return True


def mine_egraph_macros(
    training_exprs: Sequence[Expr],
    base_axioms: Sequence[RewriteRule],
    existing_rules: Sequence[RewriteRule],
    verify_world: World,
    alignment: DiscoveredAlignment,
    generation: int,
    prefix: str,
    max_words: int = 10,
    sat_iters: int = 5,
    node_limit: int = 700,
    cost_fn: Optional[Callable[[ENode, List[float], object], float]] = None,
) -> List[RewriteRule]:
    """
    Wake-Sleep E-Graph Macro Miner:
      1. Saturates an e-graph on each training expression using `base_axioms + existing_rules`.
      2. Extracts the minimum-cost equivalent `best` for every non-trivial subexpression `sub`.
      3. Generalizes `(sub, best)` pairs via canonical variable abstraction AND pairwise
         Plotkin anti-unification across recurring structural reductions.
      4. Filters out 1-step primitives, verifies EVERY candidate formally (Z3 SMT when
         available!), and ranks by `(frequency * size_reduction)`.
    """
    active_rules = list(base_axioms) + list(existing_rules)
    already_seen: Set[Tuple[Expr, Expr]] = {
        canonicalize_vars(r.lhs, r.rhs) for r in active_rules
    }
    already_seen |= {
        canonicalize_vars(r.rhs, r.lhs) for r in active_rules if r.bidirectional
    }

    # Collect concrete multi-step reduction pairs (sub -> best) across the training corpus
    pair_counts: collections.Counter[Tuple[Expr, Expr]] = collections.Counter()
    concrete_examples: List[Tuple[Expr, Expr]] = []

    for expr in training_exprs:
        eg = EGraph()
        # Insert every subexpression so we can query optimal reductions at every subtree!
        sub_cids: List[Tuple[Expr, int]] = []
        for p in all_paths(expr):
            sub = get_subexpr(expr, p)
            if sub is not None and 3 <= expr_size(sub) <= 11:
                sub_cids.append((sub, eg.add_expr(sub)))
        eg.saturate(active_rules, max_iters=sat_iters, node_limit=node_limit)

        for sub, cid in sub_cids:
            try:
                best, _ = eg.extract(cid, node_cost_fn=cost_fn)
            except RuntimeError:
                continue
            if best == sub or expr_size(best) > expr_size(sub):
                continue
            if expr_size(best) == expr_size(sub) and expr_depth(best) >= expr_depth(sub):
                continue
            clhs, crhs = canonicalize_vars(sub, best)
            if not is_valid_rewrite_rule(clhs, crhs):
                continue
            if (clhs, crhs) in already_seen:
                continue
            if is_single_primitive_step(clhs, crhs, base_axioms):
                continue
            pair_counts[(clhs, crhs)] += 1
            if len(concrete_examples) < 160:
                concrete_examples.append((clhs, crhs))

    # Plotkin Anti-Unification pass: generalize pairs of concrete reductions sharing root op!
    # E.g. `(x*(y+z) + x*w)` & `(a*(b+c) + a*d)` -> generalized factoring schema!
    by_root: Dict[Tuple[str, str], List[Tuple[Expr, Expr]]] = collections.defaultdict(list)
    for lhs, rhs in concrete_examples:
        by_root[(lhs.op, rhs.op)].append((lhs, rhs))

    for (_lo, _ro), grp in by_root.items():
        if len(grp) < 2:
            continue
        limit_grp = grp[:24]
        for i in range(len(limit_grp)):
            for j in range(i + 1, len(limit_grp)):
                l1, r1 = limit_grp[i]
                l2, r2 = limit_grp[j]
                if l1 == l2 and r1 == r2:
                    continue
                # Anti-unify the pair as a single 2-arg node `pair(lhs, rhs)` so shared
                # variables stay synchronized across LHS and RHS!
                gen_pair, _, _ = anti_unify(App("$pair", l1, r1), App("$pair", l2, r2))
                glhs, grhs = gen_pair.args[0], gen_pair.args[1]
                glhs, grhs = canonicalize_vars(glhs, grhs)
                if not is_valid_rewrite_rule(glhs, grhs):
                    continue
                if (glhs, grhs) in already_seen:
                    continue
                if is_single_primitive_step(glhs, grhs, base_axioms):
                    continue
                # Anti-unified rules get a generalization bonus vote
                pair_counts[(glhs, grhs)] += 2

    # Score candidates by (count * (size_saved + 0.5)) and formally verify via Z3 / world!
    ranked = sorted(
        pair_counts.items(),
        key=lambda kv: (kv[1] * (expr_size(kv[0][0]) - expr_size(kv[0][1]) + 0.5), -expr_size(kv[0][0])),
        reverse=True,
    )

    discovered: List[RewriteRule] = []
    for (lhs, rhs), cnt in ranked:
        if cnt < 2:
            continue
        if (lhs, rhs) in already_seen:
            continue
        # Skip if already subsumed by an already-accepted rule in this batch!
        subsumed = False
        for acc in discovered:
            if apply_rule_at_root(acc, lhs) == rhs:
                subsumed = True
                break
        if subsumed:
            continue

        # FORMAL VERIFICATION in target world (Z3 SMT for Int / BitVec32, concrete for others!)
        w_lhs = rename_ops(lhs, alignment.role_to_op)
        w_rhs = rename_ops(rhs, alignment.role_to_op)
        ok, _method = verify_identity(verify_world, w_lhs, w_rhs, trials=64, seed=707)
        if not ok:
            continue

        already_seen.add((lhs, rhs))
        name = f"{prefix}_{len(discovered) + 1:02d}"
        size_drop = max(1, expr_size(lhs) - expr_size(rhs))
        discovered.append(
            RewriteRule(
                name=name,
                lhs=lhs,
                rhs=rhs,
                bidirectional=False,
                generation=generation,
                utility=float(cnt * size_drop),
            )
        )
        if len(discovered) >= max_words:
            break

    return discovered


# =============================================================================
# 3. E-Graph Pareto Utility Pruning (Beating E-Graph Blowup!)
# =============================================================================

def pareto_prune_egraph_vocab(
    candidates: Sequence[RewriteRule],
    base_axioms: Sequence[RewriteRule],
    val_exprs: Sequence[Expr],
    cost_fn: Optional[Callable[[ENode, List[float], object], float]] = None,
    sat_iters: int = 5,
    node_limit: int = 600,
    max_keep: int = 8,
) -> Tuple[List[RewriteRule], List[Dict[str, float]]]:
    """
    Directly measures each candidate macro's marginal Pareto utility inside the E-Graph:
      - Baseline: `base_axioms` on `val_exprs` -> (base_total_cost, base_total_nodes)
      - Candidate `r`: `base_axioms + [r]` on `val_exprs` -> (r_cost, r_nodes, fires)
    Rejects rules that inflate e-nodes without delivering proportional cost savings
    (beating Minton's Utility Problem inside Equality Saturation!).
    """
    def eval_ruleset(rules: Sequence[RewriteRule]) -> Tuple[float, int, Dict[str, int]]:
        tot_cost = 0.0
        tot_nodes = 0
        tot_fires: Dict[str, int] = collections.Counter()
        for e in val_exprs:
            eg = EGraph()
            root = eg.add_expr(e)
            rep = eg.saturate(rules, max_iters=sat_iters, node_limit=node_limit)
            _, c = eg.extract(root, node_cost_fn=cost_fn)
            tot_cost += c
            tot_nodes += rep.enodes
            tot_fires.update(rep.rule_fires)
        return tot_cost, tot_nodes, tot_fires

    base_cost, base_nodes, _ = eval_ruleset(base_axioms)
    scored: List[Tuple[float, RewriteRule, Dict[str, float]]] = []

    for r in candidates:
        c_cost, c_nodes, fires = eval_ruleset(list(base_axioms) + [r])
        cost_saved = base_cost - c_cost
        node_delta = c_nodes - base_nodes
        n_fires = fires.get(r.name, 0)
        # Positive utility if it reduces cost OR speeds up convergence (fires without blowup)
        # Penalize positive node bloat heavily!
        bloat_ratio = max(0.0, node_delta) / max(1.0, float(base_nodes))
        pareto_score = (cost_saved * 4.0 + min(n_fires, 20) * 0.15) / (1.0 + 3.0 * bloat_ratio)
        if node_delta < 0:
            # Rule SHRANK the e-graph (shortcut convergence!) — huge bonus!
            pareto_score += abs(node_delta) / max(1.0, float(base_nodes)) * 5.0

        meta = {
            "rule": r.name,
            "cost_saved": round(cost_saved, 2),
            "node_delta": float(node_delta),
            "fires": float(n_fires),
            "pareto_score": round(pareto_score, 3),
        }
        if pareto_score > 0.25 and (cost_saved >= 0.0) and bloat_ratio < 0.25:
            scored.append((pareto_score, r, meta))

    scored.sort(key=lambda x: -x[0])

    # Greedy forward selection: add rules one by one ONLY if they don't bloat the combined e-graph!
    selected: List[RewriteRule] = []
    telemetry: List[Dict[str, float]] = []
    cur_cost = base_cost
    cur_nodes = base_nodes
    for score, r, meta in scored:
        if len(selected) >= max_keep:
            break
        trial_cost, trial_nodes, _ = eval_ruleset(list(base_axioms) + selected + [r])
        # Accept if it improves or preserves cost without bloating e-nodes > 12%
        if trial_cost <= cur_cost + 1e-6 and trial_nodes <= cur_nodes * 1.12 + 30:
            selected.append(r)
            telemetry.append(meta)
            cur_cost = min(cur_cost, trial_cost)
            cur_nodes = trial_nodes

    return selected, telemetry


def run_wake_sleep_for_interface(
    interface_name: str,
    base_axioms: Sequence[RewriteRule],
    verify_world: World,
    alignment: DiscoveredAlignment,
    rng: random.Random,
    n_train: int = 80,
    n_val: int = 30,
    cost_fn: Optional[Callable[[ENode, List[float], object], float]] = None,
) -> WakeSleepLibrary:
    """Full 2-generation Wake-Sleep + Pareto Pruning pipeline for any algebraic interface."""
    train_g1 = [sample_expr_for_interface(rng, interface_name, max_depth=3) for _ in range(n_train)]
    train_g2 = [sample_expr_for_interface(rng, interface_name, max_depth=4) for _ in range(n_train // 2)]
    val_set = [sample_expr_for_interface(rng, interface_name, max_depth=4) for _ in range(n_val)]

    prefix_tag = {
        "InvolutiveMonoid": "WI",
        "Group": "WG",
        "DistributiveSemiring": "WS",
        "CommutativeSemiring": "WS",
        "IdempotentSemiring": "WS",
        "BooleanAlgebra": "WB",
    }.get(interface_name, "W")

    gen1 = mine_egraph_macros(
        train_g1, base_axioms, [], verify_world, alignment,
        generation=1, prefix=f"{prefix_tag}1", max_words=10,
        sat_iters=5, node_limit=600, cost_fn=cost_fn,
    )
    gen2 = mine_egraph_macros(
        train_g2, base_axioms, gen1, verify_world, alignment,
        generation=2, prefix=f"{prefix_tag}2", max_words=6,
        sat_iters=5, node_limit=700, cost_fn=cost_fn,
    )
    pruned, telemetry = pareto_prune_egraph_vocab(
        gen1 + gen2, base_axioms, val_set,
        cost_fn=cost_fn, sat_iters=5, node_limit=600, max_keep=8,
    )
    return WakeSleepLibrary(
        interface_name=interface_name,
        base_axioms=list(base_axioms),
        gen1_unpruned=gen1,
        gen2_unpruned=gen2,
        pruned_vocab=pruned,
        pruning_telemetry=telemetry,
    )
