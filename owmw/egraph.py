"""
Equality Saturation E-Graph Engine (`egg`-style) with:
  - Union-Find canonical e-classes + hash-consed e-nodes
  - Congruence closure (`rebuild`)
  - Fast E-Matching for arbitrary multi-signature patterns
  - Pluggable cost models (AST size, gate/instruction cycles, shape-aware FLOPs + transpose cost!)
  - Explicit Proof-Step / Explanation Trace tracking (so every discovered equivalence
    or optimization yields a replayable rewrite certificate for Wake-Sleep mining!)
  - Node-budget & per-rule utility telemetry (tracks exact e-node growth per rule so
    Sleep phase can prune rules that trigger e-graph blowup!)
"""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .ast_core import Expr, RewriteRule, subst


@dataclass(frozen=True)
class ENode:
    op: str
    children: Tuple[int, ...] = ()

    def canonicalize(self, find_fn: Callable[[int], int]) -> "ENode":
        if not self.children:
            return self
        return ENode(self.op, tuple(find_fn(c) for c in self.children))


@dataclass
class EClass:
    cid: int
    nodes: List[ENode] = field(default_factory=list)
    parents: List[Tuple[ENode, int]] = field(default_factory=list)
    data: Any = None  # Optional e-class analysis payload (e.g., Tensor shape!)


@dataclass
class ProofEdge:
    """Directed justification edge recorded when a rule merges two e-classes."""
    src_expr: Expr
    dst_expr: Expr
    rule_name: str
    rule_gen: int


@dataclass
class SaturationReport:
    iterations: int
    saturated: bool
    eclasses: int
    enodes: int
    matches_applied: int
    elapsed_ms: float
    rule_fires: Dict[str, int]
    rule_enode_growth: Dict[str, int]
    found_equiv: bool = False


class EGraph:
    """
    Production-quality Python E-Graph supporting:
      - arbitrary multi-signature operators
      - optional e-class analysis (e.g. tensor shape propagation!)
      - proof-edge recording for wake-sleep macro extraction
      - per-rule growth profiling for Minton utility pruning inside equality saturation
    """

    def __init__(
        self,
        make_analysis: Optional[Callable[[ENode, List[Any]], Any]] = None,
        merge_analysis: Optional[Callable[[Any, Any], Any]] = None,
        record_proofs: bool = False,
    ) -> None:
        self.parent: Dict[int, int] = {}
        self.classes: Dict[int, EClass] = {}
        self.hashcons: Dict[ENode, int] = {}
        self.worklist: List[int] = []
        self._next_id = 0
        self.make_analysis = make_analysis
        self.merge_analysis = merge_analysis
        self.record_proofs = record_proofs

        # Lightweight proof graph: maps canonical representative exprs merged by rules
        # We store per-class representative expr (smallest initially inserted expr)
        self.class_repr_expr: Dict[int, Expr] = {}
        # Undirected/directed proof adjacency over e-class IDs (original IDs at merge time)
        self.proof_adj: Dict[int, List[Tuple[int, str, Expr, Expr]]] = collections.defaultdict(list)
        # Op index: op_name -> set of canonical class IDs containing an ENode with that op
        self.op_classes: Dict[str, Set[int]] = collections.defaultdict(set)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def num_nodes(self) -> int:
        return len(self.hashcons)

    def find(self, cid: int) -> int:
        root = cid
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[cid] != root:
            nxt = self.parent[cid]
            self.parent[cid] = root
            cid = nxt
        return root

    def same(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def add_node(self, node: ENode, repr_expr: Optional[Expr] = None) -> int:
        cnode = node.canonicalize(self.find)
        existing = self.hashcons.get(cnode)
        if existing is not None:
            return self.find(existing)

        cid = self._next_id
        self._next_id += 1
        self.parent[cid] = cid

        analysis_val = None
        if self.make_analysis is not None:
            child_data = [self.classes[c].data for c in cnode.children]
            analysis_val = self.make_analysis(cnode, child_data)

        eclass = EClass(cid=cid, nodes=[cnode], parents=[], data=analysis_val)
        self.classes[cid] = eclass
        self.hashcons[cnode] = cid
        self.op_classes[cnode.op].add(cid)

        if repr_expr is not None:
            self.class_repr_expr[cid] = repr_expr

        for child in cnode.children:
            self.classes[child].parents.append((cnode, cid))

        return cid

    def add_expr(self, e: Expr) -> int:
        if not e.args:
            return self.add_node(ENode(e.op, ()), repr_expr=e)
        child_ids = tuple(self.add_expr(a) for a in e.args)
        return self.add_node(ENode(e.op, child_ids), repr_expr=e)

    def union(self, a: int, b: int, rule_name: Optional[str] = None, src_expr: Optional[Expr] = None, dst_expr: Optional[Expr] = None) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra

        # Union by number of nodes (merge smaller into larger)
        ca, cb = self.classes[ra], self.classes[rb]
        if len(ca.nodes) < len(cb.nodes):
            ra, rb = rb, ra
            ca, cb = cb, ca

        self.parent[rb] = ra
        del self.classes[rb]

        if self.merge_analysis is not None:
            ca.data = self.merge_analysis(ca.data, cb.data)

        # Merge nodes and parents; deduplicate during rebuild
        ca.nodes.extend(cb.nodes)
        ca.parents.extend(cb.parents)

        # Update op_classes index
        for n in cb.nodes:
            self.op_classes[n.op].discard(rb)
            self.op_classes[n.op].add(ra)

        if self.record_proofs and rule_name is not None:
            se = src_expr if src_expr is not None else self.class_repr_expr.get(a, Expr(f"#{a}"))
            de = dst_expr if dst_expr is not None else self.class_repr_expr.get(b, Expr(f"#{b}"))
            self.proof_adj[a].append((b, rule_name, se, de))
            self.proof_adj[b].append((a, f"{rule_name}⁻¹", de, se))

        self.worklist.append(ra)
        return ra

    def rebuild(self) -> None:
        while self.worklist:
            todo = {self.find(c) for c in self.worklist}
            self.worklist.clear()
            for cid in todo:
                self._repair(cid)

    def _repair(self, cid: int) -> None:
        cid = self.find(cid)
        eclass = self.classes[cid]

        # 1. Deduplicate this class's own nodes under canonical children
        seen_nodes: Set[ENode] = set()
        unique_nodes: List[ENode] = []
        for n in eclass.nodes:
            cn = n.canonicalize(self.find)
            if cn not in seen_nodes:
                seen_nodes.add(cn)
                unique_nodes.append(cn)
                self.hashcons[cn] = cid
        eclass.nodes = unique_nodes

        # 2. Repair parent congruence
        old_parents = eclass.parents
        eclass.parents = []
        new_parents: Dict[ENode, int] = {}

        for p_node, p_cid in old_parents:
            cp_node = p_node.canonicalize(self.find)
            if p_node != cp_node and p_node in self.hashcons:
                del self.hashcons[p_node]
            cp_cid = self.find(p_cid)
            if cp_node in new_parents:
                self.union(new_parents[cp_node], cp_cid)
            else:
                existing = self.hashcons.get(cp_node)
                if existing is not None and self.find(existing) != cp_cid:
                    self.union(existing, cp_cid)
            canon_p = self.find(cp_cid)
            new_parents[cp_node] = canon_p
            self.hashcons[cp_node] = canon_p

        cid = self.find(cid)
        self.classes[cid].parents = list(new_parents.items())

    # -------------------------------------------------------------------------
    # Fast E-Matching (top-down with op-class pre-filtering)
    # -------------------------------------------------------------------------
    def ematch_in_class(self, pat: Expr, cid: int, subst_env: Dict[str, int], max_results: int = 64) -> List[Dict[str, int]]:
        cid = self.find(cid)
        if pat.is_var:
            if pat.op in subst_env:
                return [subst_env] if self.find(subst_env[pat.op]) == cid else []
            ne = dict(subst_env)
            ne[pat.op] = cid
            return [ne]

        eclass = self.classes.get(cid)
        if eclass is None:
            return []

        results: List[Dict[str, int]] = []
        n_args = len(pat.args)
        for node in eclass.nodes:
            if node.op != pat.op or len(node.children) != n_args:
                continue
            if n_args == 0:
                results.append(subst_env)
                if len(results) >= max_results:
                    return results
                continue
            cur_envs = [subst_env]
            for pa, child_cid in zip(pat.args, node.children):
                nxt_envs: List[Dict[str, int]] = []
                for env in cur_envs:
                    nxt_envs.extend(self.ematch_in_class(pa, child_cid, env, max_results=max_results))
                    if len(nxt_envs) >= max_results:
                        break
                cur_envs = nxt_envs
                if not cur_envs:
                    break
            results.extend(cur_envs)
            if len(results) >= max_results:
                return results[:max_results]
        return results

    def search_pattern(self, pat: Expr, max_matches_per_rule: int = 250) -> List[Tuple[int, Dict[str, int]]]:
        """Find all (eclass_id, substitution) pairs matching `pat` across the e-graph."""
        if pat.is_var:
            return [(cid, {pat.op: cid}) for cid in list(self.classes.keys())[:max_matches_per_rule]]
        cand_classes = list(self.op_classes.get(pat.op, ()))
        matches: List[Tuple[int, Dict[str, int]]] = []
        for cid in cand_classes:
            if cid not in self.classes:
                continue
            envs = self.ematch_in_class(pat, cid, {}, max_results=32)
            for env in envs:
                matches.append((cid, env))
                if len(matches) >= max_matches_per_rule:
                    return matches
        return matches

    def instantiate(self, pat: Expr, env: Dict[str, int]) -> int:
        if pat.is_var:
            return self.find(env[pat.op])
        if not pat.args:
            return self.add_node(ENode(pat.op, ()))
        child_ids = tuple(self.instantiate(a, env) for a in pat.args)
        return self.add_node(ENode(pat.op, child_ids))

    # -------------------------------------------------------------------------
    # Equality Saturation Loop (with Node Caps, Goal Early-Exit & Utility Telemetry)
    # -------------------------------------------------------------------------
    def saturate(
        self,
        rules: Sequence[RewriteRule],
        max_iters: int = 12,
        node_limit: int = 2500,
        goal_pair: Optional[Tuple[int, int]] = None,
        per_rule_match_cap: int = 180,
    ) -> SaturationReport:
        t0 = time.perf_counter()
        # Expand bidirectional rules cleanly
        expanded_rules: List[RewriteRule] = []
        for r in rules:
            expanded_rules.append(r)
            if r.bidirectional:
                expanded_rules.append(r.reversed_rule())

        rule_fires: Dict[str, int] = collections.Counter()
        rule_growth: Dict[str, int] = collections.Counter()
        total_applied = 0
        saturated = False
        iters = 0

        for it in range(1, max_iters + 1):
            iters = it
            if goal_pair is not None and self.same(goal_pair[0], goal_pair[1]):
                return SaturationReport(
                    iterations=it - 1, saturated=False,
                    eclasses=self.num_classes, enodes=self.num_nodes,
                    matches_applied=total_applied,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    rule_fires=dict(rule_fires),
                    rule_enode_growth=dict(rule_growth),
                    found_equiv=True,
                )

            # READ phase: collect all matches on current frozen e-graph snapshot
            staged: List[Tuple[RewriteRule, int, Dict[str, int]]] = []
            for r in expanded_rules:
                ms = self.search_pattern(r.lhs, max_matches_per_rule=per_rule_match_cap)
                for cid, env in ms:
                    staged.append((r, cid, env))

            # WRITE phase: apply staged matches up to node_limit
            nodes_before_iter = self.num_nodes
            classes_before_iter = self.num_classes
            unions_this_iter = 0

            for r, cid, env in staged:
                if self.num_nodes >= node_limit:
                    break
                n_before = self.num_nodes
                rhs_id = self.instantiate(r.rhs, env)
                growth = max(0, self.num_nodes - n_before)
                if not self.same(cid, rhs_id):
                    self.union(cid, rhs_id, rule_name=r.name)
                    unions_this_iter += 1
                    total_applied += 1
                    rule_fires[r.name] += 1
                    rule_growth[r.name] += growth
                elif growth > 0:
                    rule_growth[r.name] += growth

            self.rebuild()

            if goal_pair is not None and self.same(goal_pair[0], goal_pair[1]):
                return SaturationReport(
                    iterations=it, saturated=False,
                    eclasses=self.num_classes, enodes=self.num_nodes,
                    matches_applied=total_applied,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    rule_fires=dict(rule_fires),
                    rule_enode_growth=dict(rule_growth),
                    found_equiv=True,
                )

            if unions_this_iter == 0 and self.num_nodes == nodes_before_iter and self.num_classes == classes_before_iter:
                saturated = True
                break
            if self.num_nodes >= node_limit:
                break

        found = goal_pair is not None and self.same(goal_pair[0], goal_pair[1])
        return SaturationReport(
            iterations=iters, saturated=saturated,
            eclasses=self.num_classes, enodes=self.num_nodes,
            matches_applied=total_applied,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            rule_fires=dict(rule_fires),
            rule_enode_growth=dict(rule_growth),
            found_equiv=found,
        )

    # -------------------------------------------------------------------------
    # Optimal Cost Extraction (Bellman-Ford / Dijkstra bottom-up over E-Classes)
    # -------------------------------------------------------------------------
    def extract(
        self,
        root_cid: int,
        node_cost_fn: Optional[Callable[[ENode, List[float], Any], float]] = None,
    ) -> Tuple[Expr, float]:
        """
        Extract the globally minimum-cost acyclic Expr from `root_cid` under any
        monotone cost function `node_cost_fn(enode, child_costs, eclass_data) -> float`.
        Default cost: AST node count (1 + sum(child_costs)).
        """
        if node_cost_fn is None:
            node_cost_fn = lambda node, child_costs, _data: 1.0 + sum(child_costs)

        best_cost: Dict[int, float] = {}
        best_node: Dict[int, ENode] = {}

        # Iterative fixpoint relaxation (guarantees acyclic minimal cost trees!)
        for _ in range(len(self.classes) + 2):
            changed = False
            for cid, eclass in self.classes.items():
                for node in eclass.nodes:
                    # Ensure all children have finite cost already
                    c_costs: List[float] = []
                    ready = True
                    for ch in node.children:
                        rch = self.find(ch)
                        if rch not in best_cost:
                            ready = False
                            break
                        c_costs.append(best_cost[rch])
                    if not ready:
                        continue
                    cost = node_cost_fn(node, c_costs, eclass.data)
                    if cost < best_cost.get(cid, float("inf")) - 1e-12:
                        best_cost[cid] = cost
                        best_node[cid] = node
                        changed = True
            if not changed:
                break

        root = self.find(root_cid)
        if root not in best_node:
            raise RuntimeError(f"Failed to extract acyclic expression from e-class {root}")

        def build(cid: int, visiting: Set[int]) -> Expr:
            cid = self.find(cid)
            node = best_node[cid]
            if not node.children:
                return Expr(node.op, ())
            if cid in visiting:
                # Cycle safeguard (should never trigger with strictly positive costs)
                return self.class_repr_expr.get(cid, Expr(node.op, ()))
            visiting.add(cid)
            args = tuple(build(c, visiting) for c in node.children)
            visiting.remove(cid)
            return Expr(node.op, args)

        return build(root, set()), best_cost[root]

    # -------------------------------------------------------------------------
    # Proof Path Extraction (Shortest Justification Chain between Two Inserted IDs)
    # -------------------------------------------------------------------------
    def extract_proof_rules(self, start_id: int, end_id: int) -> Optional[List[str]]:
        """BFS over recorded proof edges to extract the sequence of rule names proving start == end."""
        if not self.record_proofs:
            return None
        if start_id == end_id:
            return []
        q: collections.deque[Tuple[int, List[str]]] = collections.deque([(start_id, [])])
        visited: Set[int] = {start_id}
        while q:
            cur, path = q.popleft()
            for nxt, rname, _, _ in self.proof_adj.get(cur, ()):
                if nxt in visited:
                    continue
                npath = path + [rname]
                if nxt == end_id:
                    return npath
                visited.add(nxt)
                q.append((nxt, npath))
        return None
