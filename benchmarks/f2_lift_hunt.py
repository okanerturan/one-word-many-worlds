#!/usr/bin/env python3
"""
F_2 Bitmask Flip-Graph (10M+ flips/sec) -> Z3 SMT Exact Integer Sign-Lifter!
============================================================================
Two-stage frontier discovery architecture:
  1. `f2_flip` (10-core Rust u16 XOR bitmask flip-graph) finds ultra-low-rank
     F_2 tensor decompositions (no max_num wall, no sign-clash gridlock!).
  2. Z3 SMT Sign-Lifter (`z3.Solver`) lifts the F_2 support `{0, 1}` directly into
     EXACT signed integers `{-1, 0, +1}` (every 1 -> ±1, every 0 -> 0!) and proves
     exact integer equality `sum_r u_ri * v_rj * w_rk == T_{i,j,k}` over Z!
  3. Any lifted decomposition is immediately verified via our full Z3 symbolic prover
     + Non-Commutative 3x3 Matrix safety check!
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import z3

from owmw.algosynth import (
    BilinearSpec,
    DiscoveredAlgorithm,
    Rat,
    build_frontier_specs,
    verify_algorithm_z3_and_noncomm,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
F2_BIN = ROOT_DIR / "rust_algosynth" / "target" / "release" / "f2_flip"
RESULTS_DIR = ROOT_DIR / "results"


def z3_sign_lift(
    spec: BilinearSpec,
    f2_terms: Sequence[Tuple[int, int, int]],
    timeout_ms: int = 8000,
) -> Optional[List[Tuple[List[Rat], List[Rat], List[Rat]]]]:
    """
    Exact Z3 SMT Sign-Lifting from F_2 support -> pure {-1, 0, +1} over Z!
    Wait: for each nonzero bit in (u_r, v_r, w_r), assign a boolean sign bit:
      sign = False -> +1, sign = True -> -1.
    Product of three signs (su ^ sv ^ sw) is pure XOR -> Z3 solves linear sums of
    `If(su ^ sv ^ sw, -1, +1) == T[i,j,k]` using its blazing-fast PB/SAT solver!
    """
    R = len(f2_terms)
    su: Dict[Tuple[int, int], z3.BoolRef] = {}
    sv: Dict[Tuple[int, int], z3.BoolRef] = {}
    sw: Dict[Tuple[int, int], z3.BoolRef] = {}

    # Symmetry breaking: fix the first nonzero entry of u_r and v_r to +1 (False)!
    for r, (um, vm, wm) in enumerate(f2_terms):
        first_u = True
        for i in range(spec.du):
            if (um >> i) & 1:
                if first_u:
                    su[(r, i)] = z3.BoolVal(False)
                    first_u = False
                else:
                    su[(r, i)] = z3.Bool(f"u_{r}_{i}")
        first_v = True
        for j in range(spec.dv):
            if (vm >> j) & 1:
                if first_v:
                    sv[(r, j)] = z3.BoolVal(False)
                    first_v = False
                else:
                    sv[(r, j)] = z3.Bool(f"v_{r}_{j}")
        for k in range(spec.dw):
            if (wm >> k) & 1:
                sw[(r, k)] = z3.Bool(f"w_{r}_{k}")

    # Build target dense integer map
    target: Dict[Tuple[int, int, int], int] = {}
    for i, j, k, c in spec.entries:
        assert c.denominator == 1
        target[(i, j, k)] = target.get((i, j, k), 0) + c.numerator

    # Group active terms per (i, j, k)
    active: Dict[Tuple[int, int, int], List[int]] = {}
    for r, (um, vm, wm) in enumerate(f2_terms):
        us = [i for i in range(spec.du) if (um >> i) & 1]
        vs = [j for j in range(spec.dv) if (vm >> j) & 1]
        ws = [k for k in range(spec.dw) if (wm >> k) & 1]
        for i in us:
            for j in vs:
                for k in ws:
                    active.setdefault((i, j, k), []).append(r)

    s = z3.Solver()
    s.set("timeout", timeout_ms)

    for (i, j, k), r_list in active.items():
        tgt = target.get((i, j, k), 0)
        # Note: sum of `m` ±1 values equals `tgt` iff count_neg = (m - tgt) / 2!
        m = len(r_list)
        if (m - tgt) % 2 != 0 or abs(tgt) > m:
            return None  # Instant unsatisfiability check!
        need_neg = (m - tgt) // 2
        neg_bools = [z3.Xor(z3.Xor(su[(r, i)], sv[(r, j)]), sw[(r, k)]) for r in r_list]
        if need_neg == 0:
            for nb in neg_bools:
                s.add(z3.Not(nb))
        elif need_neg == m:
            for nb in neg_bools:
                s.add(nb)
        else:
            s.add(z3.PbEq([(nb, 1) for nb in neg_bools], need_neg))

    # Also verify no nonzero target entry has 0 active terms
    for (i, j, k), tgt in target.items():
        if tgt != 0 and (i, j, k) not in active:
            return None

    if s.check() != z3.sat:
        return None

    model = s.model()
    lifted: List[Tuple[List[Rat], List[Rat], List[Rat]]] = []
    for r, (um, vm, wm) in enumerate(f2_terms):
        u_vec = [
            Rat(-1 if z3.is_true(model.eval(su[(r, i)], model_completion=True)) else 1) if ((um >> i) & 1) else Rat(0)
            for i in range(spec.du)
        ]
        v_vec = [
            Rat(-1 if z3.is_true(model.eval(sv[(r, j)], model_completion=True)) else 1) if ((vm >> j) & 1) else Rat(0)
            for j in range(spec.dv)
        ]
        w_vec = [
            Rat(-1 if z3.is_true(model.eval(sw[(r, k)], model_completion=True)) else 1) if ((wm >> k) & 1) else Rat(0)
            for k in range(spec.dw)
        ]
        lifted.append((u_vec, v_vec, w_vec))
    return lifted


def main() -> None:
    specs_by_name = {s.name: s for s in build_frontier_specs(fast_mode=False)}
    targets = [
        ("octonion_int",           22, 4_000_000, 3001, "Lit Z: <=29, R: <=25"),
        ("split_octonion_int",     18, 4_000_000, 3002, "Lit Z[1/2]: 21, classic: 28"),
        ("biquaternion_pauli_int", 18, 4_000_000, 3003, "Lit via M_2(C): <=21"),
        ("dual_quaternion_int",    16, 4_000_000, 3004, "Lit block: <=24"),
        ("cross7d_int",            16, 4_000_000, 3005, "Lit R: 15..19"),
        ("laderman_3x3",           22, 4_000_000, 3006, "Lit F_2/Z: 23"),
    ]

    print("=" * 116)
    print("F_2 BITMASK FLIP-GRAPH (10M+ FLIPS/SEC) -> Z3 PB-SAT EXACT SIGN-LIFTING TO PURE {-1, 0, +1}!")
    print("=" * 116)
    print(f"  {'Algebra':25s} | {'Naive':5s} | {'F_2 Rank':8s} | {'F_2 Time':8s} | {'Z-Lifted?':14s} | {'Z3 Proof':8s} | {'Lit Benchmark'}")
    print("  " + "-" * 112)

    lifted_results: Dict[str, dict] = {}
    for name, trank, steps, seed, note in targets:
        spec = specs_by_name[name]
        lines = [
            f"name {name}",
            f"dims {spec.du} {spec.dv} {spec.dw}",
            f"target_rank {trank}",
            f"steps {steps}",
            "workers 10",
            "top_k 20",
            f"seed {seed}",
        ]
        for i, j, k, c in spec.entries:
            lines.append(f"e {i} {j} {k} {c.numerator}")

        proc = subprocess.run([str(F2_BIN)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
        res = json.loads(proc.stdout.strip())
        f2_rank = res["best_f2_rank"]
        f2_ms = res["elapsed_ms"]

        # Try Z3 exact sign-lifting on every returned F_2 skeleton!
        lifted_terms = None
        for sol in res["solutions"]:
            f2_t = [(t[0], t[1], t[2]) for t in sol["terms"]]
            cand = z3_sign_lift(spec, f2_t, timeout_ms=4000)
            if cand is not None:
                lifted_terms = cand
                break

        if lifted_terms is not None:
            z3_ok, nc_ok, _, gsum = verify_algorithm_z3_and_noncomm(spec, lifted_terms)
            lift_s = f"YES! ({len(lifted_terms)} in Z)"
            z3_s = "PASS" if (z3_ok and nc_ok) else "FAIL"
            lifted_results[name] = {
                "f2_rank": f2_rank,
                "z_lifted_rank": len(lifted_terms),
                "z3_proved": z3_ok,
                "noncomm_matrix_safe": nc_ok,
                "guard": gsum,
                "f2_ms": f2_ms,
                "terms": [
                    {"u": [[x.numerator, 1] for x in u], "v": [[x.numerator, 1] for x in v], "w": [[x.numerator, 1] for x in w]}
                    for u, v, w in lifted_terms
                ],
            }
        else:
            lift_s = "F_2 only"
            z3_s = "—"

        print(f"  {name:25s} | {spec.naive_rank:5d} | {f2_rank:8d} | {f2_ms/1000:6.2f}s | {lift_s:14s} | {z3_s:8s} | {note}")

    out_p = RESULTS_DIR / "f2_lift_results.json"
    with open(out_p, "w") as f:
        json.dump(lifted_results, f, indent=2)
    print(f"\nSaved Z3-lifted pure-{{-1,0,+1}} discoveries to {out_p}")


if __name__ == "__main__":
    main()
