#!/usr/bin/env python3
"""
Frontier Breakthrough Hunt v3 — Post-Plus Delayed-Reduce Engine + Swept F_2->Z Sign-Lifting!
============================================================================================
Combines TWO newly upgraded weapons:
  1. Upgraded 10-core `rust_algosynth` (dynamic best_rank+2 uphill bound + 10-12 post-plus
     random-walk flips BEFORE reduction + rational term-split + dyadic Z[1/2] & Q modes)
     warm-seeded from our verified Gen-2 discoveries!
  2. Swept-rank `f2_flip -> z3_sign_lift`: sweeps intermediate F_2 ranks (e.g., 28-29 for
     Octonions, 21-23 for Cross7D / Dual-Quat / Biquat) to catch pure {-1,0,+1} lifts!

Targets:
  - BN254 F_{p^3} / Toom-3 (Q / char!=2,3):  9 -> 5  (drops BN254 F_{p^12} R1CS 144 -> 45 = -68.8%!)
  - Octonions O (pure Z):                   30 -> <=29 (2025 decomposition.ai integer world record!)
  - Octonions O (dyadic Z[1/2]):            30 -> <=26
  - Split-Octonions O_s (pure Z & Z[1/2]):  32 -> <=24 (toward 21 over Z[1/2]!)
  - Biquaternions Cl(3,0) (Z & Z[1/2]):     24 -> <=21 (matches M_2(C) Strassen x Gauss!)
  - Dual Quaternions H⊗D (Z & Z[1/2]):      24 -> <24?
  - 7D G2 Cross Product (Z & Z[1/2]):       23 -> <=19 (matches real bound!)
  - Lie Bracket sl_3 (pure Z):              20 -> <=19 (BEATS 2025 decomposition.ai integer record!)
"""

from __future__ import annotations

import copy
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from benchmarks.f2_lift_hunt import F2_BIN, z3_sign_lift
from owmw.algosynth import (
    BilinearSpec,
    DiscoveredAlgorithm,
    Rat,
    build_frontier_specs,
    discover_algorithm,
    verify_algorithm_z3_and_noncomm,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def load_seed_terms(base_results: Dict[str, Any], name: str) -> Optional[List[Tuple[List[Rat], List[Rat], List[Rat]]]]:
    for a in base_results.get("algorithms", []):
        if a["name"] == name:
            return [
                (
                    [Rat(n, d) for n, d in t["u"]],
                    [Rat(n, d) for n, d in t["v"]],
                    [Rat(n, d) for n, d in t["w"]],
                )
                for t in a["terms"]
            ]
    return None


def main() -> None:
    t0 = time.perf_counter()
    with open(RESULTS_DIR / "algosynth_results.json") as f:
        base_res = json.load(f)

    specs_by_name = {s.name: s for s in build_frontier_specs(fast_mode=False)}
    wins: Dict[str, Any] = {}

    print("=" * 124)
    print("PART A: UPGRADED 10-CORE RUST FLIP-GRAPH (POST-PLUS DELAYED REDUCE + PURE Z / Z[1/2] / Q)")
    print("=" * 124)
    print(f"  {'Target':32s} | {'Mode':6s} | {'Seed->Best':11s} | {'Time':8s} | {'Z3':4s} | {'MatSafe':7s} | {'Guards / Note'}")
    print("  " + "-" * 120)

    # (out_key, base_spec_name, seed_algo_name, mode, max_num, target_rank, steps, seed, note)
    jobs = [
        ("poly2_fp3_rat",             "poly2_fp3_rat",          None,                     "rat",    6, 5,  400_000, 4101, "Toom-3 BN254 F_p^3 (9->5 => F_p^12: 144->45!)"),
        ("sl3_lie_bracket",           "sl3_lie_bracket",        "sl3_lie_bracket",        "int",    3, 18, 900_000, 4102, "Beat 2025 Z record (20 -> <=19)!"),
        ("octonion_int",              "octonion_int",           "octonion_int",           "int",    2, 27, 900_000, 4103, "Beat Cariow 30 & 2025 Z record 29!"),
        ("octonion_dyadic",           "octonion_int",           "octonion_int",           "dyadic", 4, 24, 500_000, 4104, "Octonions over Z[1/2] (Lit R: <=25)"),
        ("split_octonion_int",        "split_octonion_int",     "split_octonion_int",     "int",    2, 26, 900_000, 4105, "Split-Octonions over pure Z (classic 28)"),
        ("split_octonion_dyadic",     "split_octonion_int",     "split_octonion_int",     "dyadic", 4, 21, 500_000, 4106, "Split-Octonions over Z[1/2] (Lit: 21)"),
        ("biquaternion_pauli_int",    "biquaternion_pauli_int", "biquaternion_pauli_int", "int",    2, 21, 700_000, 4107, "Biquaternions pure Z (seed 24)"),
        ("biquaternion_pauli_dyadic", "biquaternion_pauli_int", "biquaternion_pauli_int", "dyadic", 4, 21, 500_000, 4108, "Biquaternions Z[1/2] (M_2(C): 21)"),
        ("dual_quaternion_int",       "dual_quaternion_int",    "dual_quaternion_int",    "int",    2, 21, 700_000, 4109, "Dual Quaternions pure Z (seed 24)"),
        ("dual_quaternion_dyadic",    "dual_quaternion_int",    "dual_quaternion_int",    "dyadic", 4, 21, 500_000, 4110, "Dual Quaternions Z[1/2] (seed 24)"),
        ("cross7d_int",               "cross7d_int",            "cross7d_int",            "int",    2, 18, 900_000, 4111, "7D Cross Product pure Z (seed 23)"),
        ("cross7d_dyadic",            "cross7d_int",            "cross7d_int",            "dyadic", 4, 18, 500_000, 4112, "7D Cross Product Z[1/2] (Lit R: <=19)"),
    ]

    for out_key, base_name, seed_name, mode, max_num, trank, steps, seed, note in jobs:
        spec = copy.deepcopy(specs_by_name[base_name])
        spec.name = out_key
        spec.mode = mode
        spec.max_num = max_num
        spec.target_rank = trank
        spec.steps_per_worker = steps
        spec.seed = seed
        if mode == "dyadic":
            spec.title = spec.title.replace("Pure Z", "Dyadic Z[1/2]")
            if "Z[1/2]" not in spec.title:
                spec.title += " (Z[1/2])"
        if seed_name is not None:
            spec.init_terms = load_seed_terms(base_res, seed_name)
        alg = discover_algorithm(spec)
        z3_s = "PASS" if alg.z3_proved else "FAIL"
        ms_s = "YES" if alg.noncomm_matrix_safe else "NO"
        t_s = f"{alg.elapsed_ms/1000:6.2f}s"
        seed_r = len(spec.init_terms) if spec.init_terms else spec.naive_rank
        print(f"  {out_key:32s} | {mode:6s} | {seed_r:2d} -> {alg.final_rank:2d}    | {t_s:8s} | {z3_s:4s} | {ms_s:7s} | {alg.guard_summary} | {note}")
        if alg.z3_proved:
            wins[out_key] = alg.to_dict()

    print("\n" + "=" * 124)
    print("PART B: SWEPT-RANK F_2 -> Z3 PB-SAT PURE {-1,0,+1} SIGN-LIFTING (CATCHING EXACT Z RANKS!)")
    print("=" * 124)
    f2_sweeps = [
        ("octonion_int",           [29, 28, 27]),
        ("split_octonion_int",     [28, 27, 26, 25, 24]),
        ("biquaternion_pauli_int", [23, 22]),
        ("dual_quaternion_int",    [23, 22]),
        ("cross7d_int",            [22, 21, 20, 19]),
    ]
    for name, ranks_to_try in f2_sweeps:
        spec = specs_by_name[name]
        cur_best_z = wins[name]["final_rank"] if name in wins else 999
        for tr in ranks_to_try:
            if tr >= cur_best_z:
                continue
            lines = [
                f"name {name}",
                f"dims {spec.du} {spec.dv} {spec.dw}",
                f"target_rank {tr}",
                "steps 600000",
                "workers 10",
                "top_k 24",
                f"seed {7000 + tr}",
            ]
            for i, j, k, c in spec.entries:
                lines.append(f"e {i} {j} {k} {c.numerator}")
            proc = subprocess.run([str(F2_BIN)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
            res = json.loads(proc.stdout.strip())
            lifted = None
            for sol in res["solutions"]:
                f2_t = [(t[0], t[1], t[2]) for t in sol["terms"]]
                if len(f2_t) != tr:
                    continue
                cand = z3_sign_lift(spec, f2_t, timeout_ms=2500)
                if cand is not None:
                    lifted = cand
                    break
            status = f"LIFTED TO Z (rank {len(lifted)})!!" if lifted else f"no lift ({len(res['solutions'])} skeletons)"
            print(f"  {name:26s} @ target F_2 rank {tr:2d} (got {res['best_f2_rank']:2d}, {res['elapsed_ms']:5.0f}ms): {status}")
            if lifted is not None:
                z3_ok, nc_ok, primes, gsum = verify_algorithm_z3_and_noncomm(spec, lifted)
                if z3_ok:
                    cur_best_z = len(lifted)
                    wins[f"{name}_f2lifted_{tr}"] = {
                        "name": name,
                        "title": spec.title,
                        "mode": "int",
                        "dims": [spec.du, spec.dv, spec.dw],
                        "init_rank": spec.naive_rank,
                        "final_rank": len(lifted),
                        "z3_proved": z3_ok,
                        "noncomm_matrix_safe": nc_ok,
                        "required_primes_invertible": primes,
                        "guard_summary": gsum,
                        "literature_best": spec.literature_best,
                        "elapsed_ms": res["elapsed_ms"],
                        "terms": [
                            {"u": [[x.numerator, 1] for x in u], "v": [[x.numerator, 1] for x in v], "w": [[x.numerator, 1] for x in w]}
                            for u, v, w in lifted
                        ],
                    }

    out_p = RESULTS_DIR / "breakthrough_results.json"
    with open(out_p, "w") as f:
        json.dump(wins, f, indent=2)
    print(f"\nCompleted frontier breakthrough hunt in {time.perf_counter() - t0:.2f}s -> {out_p}")


if __name__ == "__main__":
    main()
