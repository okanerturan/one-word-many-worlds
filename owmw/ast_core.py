"""
General Multi-Signature Expression AST, Pattern Unification, MGU Synthesis,
and O(1) Root-Signature Discrimination Tree.

Unlike v1/v2 (which hard-coded Op/Inv/Id), every expression here is a generic
S-expression tree `Expr(op, args)` where:
  - Variables have `op == "$var"` and `args == (name,)` (or `Var(name)`)
  - Constants (0-ary ops) have `args == ()`
  - Unary/Binary/N-ary ops have arbitrary operator names (e.g. "mul", "inv",
    "add", "min", "bvand", "matmul", "T", etc.)

This allows true cross-signature alignment & unsupervised interface invention!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class Expr:
    op: str
    args: Tuple["Expr", ...] = ()

    @property
    def is_var(self) -> bool:
        return self.op.startswith("?")

    @property
    def is_const(self) -> bool:
        return (not self.is_var) and len(self.args) == 0

    def __repr__(self) -> str:
        if self.is_var or not self.args:
            return self.op
        return f"({self.op} {' '.join(repr(a) for a in self.args)})"


def V(name: str) -> Expr:
    """Create a variable (prefixed with '?' internally)."""
    return Expr(name if name.startswith("?") else f"?{name}")


def C(name: str) -> Expr:
    """Create a 0-ary constant."""
    return Expr(name, ())


def App(op: str, *args: Expr) -> Expr:
    """Create an operator application."""
    return Expr(op, tuple(args))


def expr_size(e: Expr) -> int:
    if e.is_var or not e.args:
        return 1
    return 1 + sum(expr_size(a) for a in e.args)


def expr_depth(e: Expr) -> int:
    if e.is_var or not e.args:
        return 0
    return 1 + max(expr_depth(a) for a in e.args)


def collect_vars(e: Expr) -> Set[str]:
    if e.is_var:
        return {e.op}
    out: Set[str] = set()
    for a in e.args:
        out |= collect_vars(a)
    return out


def collect_ops(e: Expr) -> Set[Tuple[str, int]]:
    """Return set of (op_name, arity) pairs occurring in `e` (excluding vars)."""
    if e.is_var:
        return set()
    out = {(e.op, len(e.args))}
    for a in e.args:
        out |= collect_ops(a)
    return out


def subst(e: Expr, env: Dict[str, Expr]) -> Expr:
    """Simultaneous (non-transitive) substitution — standard for pattern instantiation."""
    if e.is_var:
        return env.get(e.op, e)
    if not e.args:
        return e
    return Expr(e.op, tuple(subst(a, env) for a in e.args))


def subst_transitive(e: Expr, env: Dict[str, Expr]) -> Expr:
    """Transitive substitution used exclusively inside Robinson unification."""
    if e.is_var:
        if e.op in env:
            target = env[e.op]
            return target if target == e else subst_transitive(target, env)
        return e
    if not e.args:
        return e
    return Expr(e.op, tuple(subst_transitive(a, env) for a in e.args))


def rename_ops(e: Expr, op_map: Dict[str, str]) -> Expr:
    """Translate an expression from one domain/interface signature to another!"""
    if e.is_var:
        return e
    new_op = op_map.get(e.op, e.op)
    if not e.args:
        return Expr(new_op, ())
    return Expr(new_op, tuple(rename_ops(a, op_map) for a in e.args))


def match_pattern(pat: Expr, term: Expr, env: Optional[Dict[str, Expr]] = None) -> Optional[Dict[str, Expr]]:
    """One-way structural pattern matching: does `pat` match `term`?"""
    if env is None:
        env = {}
    if pat.is_var:
        if pat.op in env:
            return env if env[pat.op] == term else None
        ne = dict(env)
        ne[pat.op] = term
        return ne
    if pat.op != term.op or len(pat.args) != len(term.args):
        return None
    cur = env
    for pa, ta in zip(pat.args, term.args):
        cur = match_pattern(pa, ta, cur)
        if cur is None:
            return None
    return cur


def occurs(vname: str, t: Expr, env: Dict[str, Expr]) -> bool:
    t = subst_transitive(t, env)
    return vname in collect_vars(t)


def unify(a: Expr, b: Expr, env: Optional[Dict[str, Expr]] = None) -> Optional[Dict[str, Expr]]:
    """Robinson first-order unification with occurs check."""
    if env is None:
        env = {}
    a = subst_transitive(a, env)
    b = subst_transitive(b, env)
    if a == b:
        return env
    if a.is_var:
        if occurs(a.op, b, env):
            return None
        ne = dict(env)
        ne[a.op] = b
        return ne
    if b.is_var:
        if occurs(b.op, a, env):
            return None
        ne = dict(env)
        ne[b.op] = a
        return ne
    if a.op != b.op or len(a.args) != len(b.args):
        return None
    cur = env
    for aa, ba in zip(a.args, b.args):
        cur = unify(aa, ba, cur)
        if cur is None:
            return None
    return cur


def anti_unify(a: Expr, b: Expr) -> Tuple[Expr, Dict[str, Expr], Dict[str, Expr]]:
    """
    Plotkin's anti-unification (least general generalization) of two expressions!
    Core primitive for discovering generalized rewrite schemas from concrete examples.
    """
    memo: Dict[Tuple[Expr, Expr], Expr] = {}
    sub_a: Dict[str, Expr] = {}
    sub_b: Dict[str, Expr] = {}
    counter = [0]

    def lgg(x: Expr, y: Expr) -> Expr:
        if x == y:
            return x
        if (not x.is_var) and (not y.is_var) and x.op == y.op and len(x.args) == len(y.args):
            return Expr(x.op, tuple(lgg(xa, ya) for xa, ya in zip(x.args, y.args)))
        key = (x, y)
        if key not in memo:
            counter[0] += 1
            v = V(f"g{counter[0]}")
            memo[key] = v
            sub_a[v.op] = x
            sub_b[v.op] = y
        return memo[key]

    gen = lgg(a, b)
    return gen, sub_a, sub_b


def canonicalize_vars(lhs: Expr, rhs: Expr) -> Tuple[Expr, Expr]:
    """Deterministically rename variables in traversal order (?x, ?y, ?z, ?w, ...) simultaneously."""
    names = ["?x", "?y", "?z", "?w", "?u", "?v", "?a", "?b", "?c", "?d"]
    mapping: Dict[str, Expr] = {}

    def walk(e: Expr) -> None:
        if e.is_var:
            if e.op not in mapping:
                idx = len(mapping)
                mapping[e.op] = Expr(names[idx] if idx < len(names) else f"?v{idx}")
        else:
            for a in e.args:
                walk(a)

    def apply_once(e: Expr) -> Expr:
        if e.is_var:
            return mapping.get(e.op, e)
        if not e.args:
            return e
        return Expr(e.op, tuple(apply_once(a) for a in e.args))

    walk(lhs)
    walk(rhs)
    return apply_once(lhs), apply_once(rhs)


# =============================================================================
# Rewrite Rule + Path Operations + O(1) Discrimination Tree
# =============================================================================

Path = Tuple[int, ...]


def get_subexpr(e: Expr, path: Path) -> Optional[Expr]:
    cur = e
    for idx in path:
        if cur.is_var or idx >= len(cur.args):
            return None
        cur = cur.args[idx]
    return cur


def replace_subexpr(e: Expr, path: Path, repl: Expr) -> Optional[Expr]:
    if not path:
        return repl
    idx, tail = path[0], path[1:]
    if e.is_var or idx >= len(e.args):
        return None
    sub = replace_subexpr(e.args[idx], tail, repl)
    if sub is None:
        return None
    nargs = list(e.args)
    nargs[idx] = sub
    return Expr(e.op, tuple(nargs))


def all_paths(e: Expr, prefix: Path = ()) -> List[Path]:
    out = [prefix]
    if not e.is_var:
        for i, a in enumerate(e.args):
            out.extend(all_paths(a, prefix + (i,)))
    return out


@dataclass(frozen=True)
class RewriteRule:
    name: str
    lhs: Expr
    rhs: Expr
    bidirectional: bool = False
    generation: int = 0
    required_axioms: Tuple[str, ...] = ()
    utility: float = 1.0
    dag_parents: Tuple[str, ...] = ()
    guard: Optional[str] = None

    def reversed_rule(self) -> "RewriteRule":
        return RewriteRule(
            name=f"{self.name}_rev",
            lhs=self.rhs,
            rhs=self.lhs,
            bidirectional=False,
            generation=self.generation,
            required_axioms=self.required_axioms,
            utility=self.utility,
            dag_parents=self.dag_parents,
            guard=self.guard,
        )

    def translate(self, op_map: Dict[str, str], suffix: str = "") -> "RewriteRule":
        return RewriteRule(
            name=f"{self.name}{suffix}",
            lhs=rename_ops(self.lhs, op_map),
            rhs=rename_ops(self.rhs, op_map),
            bidirectional=self.bidirectional,
            generation=self.generation,
            required_axioms=self.required_axioms,
            utility=self.utility,
            dag_parents=self.dag_parents,
            guard=self.guard,
        )


def apply_rule_at_root(rule: RewriteRule, e: Expr) -> Optional[Expr]:
    env = match_pattern(rule.lhs, e)
    if env is None:
        return None
    return subst(rule.rhs, env)


def apply_rule_at_path(rule: RewriteRule, e: Expr, path: Path) -> Optional[Expr]:
    sub = get_subexpr(e, path)
    if sub is None:
        return None
    rew = apply_rule_at_root(rule, sub)
    if rew is None:
        return None
    return replace_subexpr(e, path, rew)


def root_key(e: Expr) -> str:
    return "*" if e.is_var else f"{e.op}/{len(e.args)}"


class RuleDiscrTree:
    """Fast 2-level root-signature discrimination index for arbitrary-signature rewrite rules."""
    def __init__(self, rules: Sequence[RewriteRule]) -> None:
        self.by_root: Dict[str, List[RewriteRule]] = {}
        self.wildcards: List[RewriteRule] = []
        for r in rules:
            rk = root_key(r.lhs)
            if rk == "*":
                self.wildcards.append(r)
            else:
                self.by_root.setdefault(rk, []).append(r)
        for lst in self.by_root.values():
            lst.sort(key=lambda r: (-r.generation, -r.utility, r.name))
        self.wildcards.sort(key=lambda r: (-r.generation, -r.utility, r.name))

    def candidates(self, e: Expr) -> List[RewriteRule]:
        if e.is_var:
            return self.wildcards
        rk = root_key(e)
        specific = self.by_root.get(rk)
        if not specific:
            return self.wildcards
        if not self.wildcards:
            return specific
        return specific + self.wildcards


def pretty_expr(e: Expr, infix_ops: Optional[Dict[str, str]] = None, unary_ops: Optional[Dict[str, str]] = None, const_map: Optional[Dict[str, str]] = None, top: bool = True) -> str:
    """Human-friendly expression printer for any domain."""
    infix_ops = infix_ops or {}
    unary_ops = unary_ops or {}
    const_map = const_map or {}
    if e.is_var:
        return e.op[1:]  # strip '?'
    if not e.args:
        return const_map.get(e.op, e.op)
    if len(e.args) == 1:
        a = pretty_expr(e.args[0], infix_ops, unary_ops, const_map, False)
        fmt = unary_ops.get(e.op)
        if fmt:
            return fmt.format(a)
        return f"{e.op}({pretty_expr(e.args[0], infix_ops, unary_ops, const_map, True)})"
    if len(e.args) == 2 and e.op in infix_ops:
        l = pretty_expr(e.args[0], infix_ops, unary_ops, const_map, False)
        r = pretty_expr(e.args[1], infix_ops, unary_ops, const_map, False)
        s = f"{l} {infix_ops[e.op]} {r}"
        return s if top else f"({s})"
    args_s = ", ".join(pretty_expr(a, infix_ops, unary_ops, const_map, True) for a in e.args)
    return f"{e.op}({args_s})"
