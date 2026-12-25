"""
Eight Heterogeneous Concrete Worlds Across Three Distinct Algebraic Families
+ Formal Z3 SMT Verification Engine (BitVec(32), Int, Bool).

Notice: Each world defines its OWN native operator names & arities (NO forced shared AST!).
  Family A — Involutive / Reversible Algebras:
    1. Free Groups (S4 permutations):     mul/2, inv/1, e/0
    2. Lists (concat + reverse):          concat/2, rev/1, nil/0
    3. Quantum Circuits U(2):             seq/2, dagger/1, I/0
    4. Matrix+Transpose IR (NumPy):       matmul/2, T/1, eye/0
    5. Guarded Matrix Inverse (det != 0): matmul/2, minv/1, eye/0  (plus unguarded counter-world!)

  Family B — Distributive / Semiring Algebras (TWO binary ops + TWO constants):
    6. Integer Ring Arithmetic (Z3 Int):  add/2, mul/2, neg/1, zero/0, one/0
    7. Tropical Shortest-Path Semiring:   tmin/2, tplus/2, inf/0, tzero/0

  Family C — Boolean / 32-Bit Compiler Bitvector IR (Z3 BitVec(32) — Alive2-style!):
    8. 32-bit Bitvectors (Z3 BitVec(32)): bvor/2, bvand/2, bvxor/2, bvnot/1, bv0/0, bv1/0

  Adversarial Negative Control:
    9. Non-Associative Subtraction:       sub/2, neg/1, zero/0
"""

from __future__ import annotations

import cmath
import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import z3

from .ast_core import Expr, collect_vars


@dataclass
class OpSpec:
    name: str
    arity: int
    fn: Callable[..., Any]


@dataclass
class World:
    name: str
    short: str
    family: str
    ops: Dict[str, OpSpec]
    sampler: Callable[[random.Random], Any]
    eq_fn: Callable[[Any, Any], bool]
    z3_builder: Optional[Callable[[Expr, Dict[str, Any]], Any]] = None
    z3_sort: Optional[str] = None  # "bv32", "int", "bool"
    guard_desc: Optional[str] = None
    infix_print: Dict[str, str] = field(default_factory=dict)
    unary_print: Dict[str, str] = field(default_factory=dict)
    const_print: Dict[str, str] = field(default_factory=dict)

    def ops_by_arity(self, arity: int) -> List[str]:
        return [name for name, spec in self.ops.items() if spec.arity == arity]


def eval_expr(world: World, e: Expr, env: Dict[str, Any]) -> Any:
    if e.is_var:
        return env[e.op]
    spec = world.ops.get(e.op)
    if spec is None:
        raise KeyError(f"Unknown op {e.op!r} in world {world.short}")
    if not e.args:
        return spec.fn()
    vals = [eval_expr(world, a, env) for a in e.args]
    if any(v is None for v in vals):
        return None
    return spec.fn(*vals)


def verify_z3(world: World, lhs: Expr, rhs: Expr, timeout_ms: int = 1500) -> Optional[bool]:
    """
    FORMAL SMT VERIFICATION via Z3:
    Proves `ForAll vars, lhs == rhs` by checking `unsat` on `lhs != rhs`.
    For BitVec(32), this proves equivalence across ALL 2^32 (4.29 billion) inputs per variable!
    Returns True (proved), False (counterexample found), or None (no Z3 encoder / unknown).
    """
    if world.z3_builder is None or world.z3_sort is None:
        return None
    vs = sorted(collect_vars(lhs) | collect_vars(rhs))
    zenv: Dict[str, Any] = {}
    for v in vs:
        clean = v.lstrip("?")
        if world.z3_sort == "bv32":
            zenv[v] = z3.BitVec(clean, 32)
        elif world.z3_sort == "int":
            zenv[v] = z3.Int(clean)
        elif world.z3_sort == "bool":
            zenv[v] = z3.Bool(clean)
        else:
            return None
    try:
        zl = world.z3_builder(lhs, zenv)
        zr = world.z3_builder(rhs, zenv)
    except Exception:
        return None
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(zl != zr)
    res = s.check()
    if res == z3.unsat:
        return True
    if res == z3.sat:
        return False
    return None


def verify_identity(
    world: World,
    lhs: Expr,
    rhs: Expr,
    trials: int = 64,
    seed: int = 42,
    prefer_z3: bool = True,
) -> Tuple[bool, str]:
    """
    Verify `lhs == rhs` in `world`.
    Uses Z3 formal SMT proof whenever available (mathematical certainty!),
    falling back to randomized concrete model checking for matrix/group/list/tropical worlds.
    Returns (is_valid, method_tag).
    """
    if prefer_z3 and world.z3_builder is not None:
        zres = verify_z3(world, lhs, rhs)
        if zres is not None:
            return zres, f"Z3-SMT({world.z3_sort})"

    rng = random.Random(seed)
    vs = sorted(collect_vars(lhs) | collect_vars(rhs))
    for _ in range(trials):
        env = {v: world.sampler(rng) for v in vs}
        vl = eval_expr(world, lhs, env)
        vr = eval_expr(world, rhs, env)
        if vl is None or vr is None or not world.eq_fn(vl, vr):
            return False, "concrete-counterexample"
    return True, f"concrete({trials}x)"


# =============================================================================
# Concrete World Implementations
# =============================================================================

# --- 1. Free Groups (S4) ---
S4_ELEMS = list(itertools.permutations(range(4)))
S4_ID = (0, 1, 2, 3)

def _s4_mul(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(p[q[i]] for i in range(4))

def _s4_inv(p: Tuple[int, ...]) -> Tuple[int, ...]:
    out = [0] * 4
    for i, v in enumerate(p):
        out[v] = i
    return tuple(out)


# --- 3. Quantum U(2) ---
def _sample_u2(rng: random.Random) -> np.ndarray:
    alpha = rng.uniform(0, 2 * math.pi)
    t = rng.uniform(0, 2 * math.pi)
    phi = rng.uniform(0, 2 * math.pi)
    psi = rng.uniform(0, 2 * math.pi)
    g = cmath.exp(1j * alpha)
    c, s = math.cos(t), math.sin(t)
    return np.array([
        [g * c * cmath.exp(1j * phi), g * s * cmath.exp(1j * psi)],
        [-g * s * cmath.exp(-1j * psi), g * c * cmath.exp(-1j * phi)],
    ], dtype=np.complex128)


# --- 4 & 5. Matrix worlds ---
def _sample_mat3(rng: random.Random) -> np.ndarray:
    return np.array([[rng.randint(-3, 3) for _ in range(3)] for _ in range(3)], dtype=np.int64)

def _sample_mat2_unguarded(rng: random.Random) -> np.ndarray:
    if rng.random() < 0.30:
        r = float(rng.randint(-3, 3))
        return np.array([[r, r], [r, r]], dtype=np.float64)
    return np.array([[float(rng.randint(-3, 3)), float(rng.randint(-3, 3))],
                     [float(rng.randint(-3, 3)), float(rng.randint(-3, 3))]], dtype=np.float64)

def _sample_mat2_inv(rng: random.Random) -> np.ndarray:
    while True:
        m = np.array([[float(rng.randint(-3, 3)), float(rng.randint(-3, 3))],
                      [float(rng.randint(-3, 3)), float(rng.randint(-3, 3))]], dtype=np.float64)
        if abs(float(np.linalg.det(m))) >= 1.0:
            return m

def _safe_mat_inv(m: np.ndarray) -> Optional[np.ndarray]:
    if abs(float(np.linalg.det(m))) < 1e-8:
        return None
    return np.linalg.inv(m)


# --- 6. Z3 Integer Ring Builder ---
def _z3_int_build(e: Expr, env: Dict[str, Any]) -> Any:
    if e.is_var:
        return env[e.op]
    if e.op == "zero":
        return z3.IntVal(0)
    if e.op == "one":
        return z3.IntVal(1)
    if e.op == "neg":
        return -_z3_int_build(e.args[0], env)
    if e.op == "add":
        return _z3_int_build(e.args[0], env) + _z3_int_build(e.args[1], env)
    if e.op == "mul":
        return _z3_int_build(e.args[0], env) * _z3_int_build(e.args[1], env)
    raise ValueError(f"Unsupported int op: {e.op}")


# --- 7. Tropical Shortest-Path Semiring (min, +, +inf, 0) ---
INF = float("inf")

def _trop_min(a: float, b: float) -> float:
    return a if a <= b else b

def _trop_plus(a: float, b: float) -> float:
    if math.isinf(a) or math.isinf(b):
        return INF
    return a + b

def _trop_eq(a: float, b: float) -> bool:
    if math.isinf(a) and math.isinf(b):
        return True
    return abs(a - b) < 1e-9

def _sample_trop(rng: random.Random) -> float:
    return INF if rng.random() < 0.12 else float(rng.randint(-10, 25))


# --- 8. Z3 32-bit BitVector Compiler IR Builder ---
BV_MASK = 0xFFFFFFFF

def _z3_bv32_build(e: Expr, env: Dict[str, Any]) -> Any:
    if e.is_var:
        return env[e.op]
    if e.op == "bv0":
        return z3.BitVecVal(0, 32)
    if e.op == "bv1":
        return z3.BitVecVal(0xFFFFFFFF, 32)
    if e.op == "bvnot":
        return ~_z3_bv32_build(e.args[0], env)
    if e.op == "bvor":
        return _z3_bv32_build(e.args[0], env) | _z3_bv32_build(e.args[1], env)
    if e.op == "bvand":
        return _z3_bv32_build(e.args[0], env) & _z3_bv32_build(e.args[1], env)
    if e.op == "bvxor":
        return _z3_bv32_build(e.args[0], env) ^ _z3_bv32_build(e.args[1], env)
    raise ValueError(f"Unsupported bv32 op: {e.op}")


def build_all_worlds() -> Dict[str, World]:
    worlds = [
        # --- Family A: Involutive / Reversible ---
        World(
            name="Free Groups (S4)",
            short="groups",
            family="involutive",
            ops={
                "mul": OpSpec("mul", 2, _s4_mul),
                "inv": OpSpec("inv", 1, _s4_inv),
                "e":   OpSpec("e",   0, lambda: S4_ID),
            },
            sampler=lambda r: r.choice(S4_ELEMS),
            eq_fn=lambda a, b: a == b,
            infix_print={"mul": "·"},
            unary_print={"inv": "{0}⁻¹"},
            const_print={"e": "e"},
        ),
        World(
            name="Lists (concat + reverse)",
            short="lists",
            family="involutive",
            ops={
                "concat": OpSpec("concat", 2, lambda a, b: a + b),
                "rev":    OpSpec("rev",    1, lambda a: a[::-1]),
                "nil":    OpSpec("nil",    0, lambda: ()),
            },
            sampler=lambda r: tuple(r.randint(0, 6) for _ in range(r.randint(1, 4))),
            eq_fn=lambda a, b: a == b,
            infix_print={"concat": "++"},
            unary_print={"rev": "rev({0})"},
            const_print={"nil": "[]"},
        ),
        World(
            name="Quantum Circuits U(2) (seq + dagger †)",
            short="quantum",
            family="involutive",
            ops={
                "seq":    OpSpec("seq",    2, lambda a, b: a @ b),
                "dagger": OpSpec("dagger", 1, lambda a: a.conj().T),
                "I":      OpSpec("I",      0, lambda: np.eye(2, dtype=np.complex128)),
            },
            sampler=_sample_u2,
            eq_fn=lambda a, b: bool(np.allclose(a, b, atol=1e-9)),
            infix_print={"seq": "∘"},
            unary_print={"dagger": "{0}†"},
            const_print={"I": "I"},
        ),
        World(
            name="Tensor Compiler IR (MatMul + Transpose)",
            short="tensor_T",
            family="involutive",
            ops={
                "matmul": OpSpec("matmul", 2, lambda a, b: a @ b),
                "T":      OpSpec("T",      1, lambda a: a.T),
                "eye":    OpSpec("eye",    0, lambda: np.eye(3, dtype=np.int64)),
            },
            sampler=_sample_mat3,
            eq_fn=lambda a, b: bool(np.array_equal(a, b)),
            infix_print={"matmul": "@"},
            unary_print={"T": "{0}ᵀ"},
            const_print={"eye": "I"},
        ),
        World(
            name="Matrices 2x2 Inverse (UNGUARDED)",
            short="mat_inv_unguarded",
            family="involutive",
            ops={
                "matmul": OpSpec("matmul", 2, lambda a, b: a @ b),
                "minv":   OpSpec("minv",   1, _safe_mat_inv),
                "eye":    OpSpec("eye",    0, lambda: np.eye(2, dtype=np.float64)),
            },
            sampler=_sample_mat2_unguarded,
            eq_fn=lambda a, b: bool(np.allclose(a, b, atol=1e-6)),
            infix_print={"matmul": "@"},
            unary_print={"minv": "{0}⁻¹"},
            const_print={"eye": "I"},
        ),
        World(
            name="Matrices 2x2 Inverse (GUARDED: det ≠ 0)",
            short="mat_inv_guarded",
            family="involutive",
            ops={
                "matmul": OpSpec("matmul", 2, lambda a, b: a @ b),
                "minv":   OpSpec("minv",   1, _safe_mat_inv),
                "eye":    OpSpec("eye",    0, lambda: np.eye(2, dtype=np.float64)),
            },
            sampler=_sample_mat2_inv,
            eq_fn=lambda a, b: bool(np.allclose(a, b, atol=1e-6)),
            guard_desc="∀ M, det(M) ≠ 0",
            infix_print={"matmul": "@"},
            unary_print={"minv": "{0}⁻¹"},
            const_print={"eye": "I"},
        ),

        # --- Family B: Distributive / Semiring Algebras ---
        World(
            name="Integer Ring Arithmetic (Z3 Int)",
            short="int_ring",
            family="semiring",
            ops={
                "add":  OpSpec("add",  2, lambda a, b: a + b),
                "mul":  OpSpec("mul",  2, lambda a, b: a * b),
                "neg":  OpSpec("neg",  1, lambda a: -a),
                "zero": OpSpec("zero", 0, lambda: 0),
                "one":  OpSpec("one",  0, lambda: 1),
            },
            sampler=lambda r: r.randint(-7, 7),
            eq_fn=lambda a, b: a == b,
            z3_builder=_z3_int_build,
            z3_sort="int",
            infix_print={"add": "+", "mul": "*"},
            unary_print={"neg": "(-{0})"},
            const_print={"zero": "0", "one": "1"},
        ),
        World(
            name="Tropical Shortest-Path Semiring (min, +)",
            short="tropical",
            family="semiring",
            ops={
                "tmin":  OpSpec("tmin",  2, _trop_min),
                "tplus": OpSpec("tplus", 2, _trop_plus),
                "inf":   OpSpec("inf",   0, lambda: INF),
                "tzero": OpSpec("tzero", 0, lambda: 0.0),
            },
            sampler=_sample_trop,
            eq_fn=_trop_eq,
            infix_print={"tmin": "⊕", "tplus": "⊗"},
            const_print={"inf": "+∞", "tzero": "0"},
        ),

        # --- Family C: 32-bit BitVector Compiler IR (Z3 BitVec(32)) ---
        World(
            name="32-Bit BitVector Compiler IR (Z3 BitVec32)",
            short="bitvec32",
            family="boolean_bv",
            ops={
                "bvor":  OpSpec("bvor",  2, lambda a, b: (a | b) & BV_MASK),
                "bvand": OpSpec("bvand", 2, lambda a, b: (a & b) & BV_MASK),
                "bvxor": OpSpec("bvxor", 2, lambda a, b: (a ^ b) & BV_MASK),
                "bvnot": OpSpec("bvnot", 1, lambda a: (~a) & BV_MASK),
                "bv0":   OpSpec("bv0",   0, lambda: 0),
                "bv1":   OpSpec("bv1",   0, lambda: BV_MASK),
            },
            sampler=lambda r: r.getrandbits(32),
            eq_fn=lambda a, b: a == b,
            z3_builder=_z3_bv32_build,
            z3_sort="bv32",
            infix_print={"bvor": "|", "bvand": "&", "bvxor": "^"},
            unary_print={"bvnot": "~{0}"},
            const_print={"bv0": "0", "bv1": "0xFFFFFFFF"},
        ),

        # --- Adversarial Negative Control ---
        World(
            name="Adversarial Control (Non-Assoc Sub + Neg)",
            short="neg_control",
            family="control",
            ops={
                "sub":  OpSpec("sub",  2, lambda a, b: a - b),
                "neg":  OpSpec("neg",  1, lambda a: -a),
                "zero": OpSpec("zero", 0, lambda: 0),
            },
            sampler=lambda r: r.randint(-9, 9),
            eq_fn=lambda a, b: a == b,
            infix_print={"sub": "-"},
            unary_print={"neg": "(-{0})"},
            const_print={"zero": "0"},
        ),
    ]
    return {w.short: w for w in worlds}
