#!/usr/bin/env python3
"""
Frontier Record Hunt — Unblocking `max_num=2 -> 4` on Gen-2 Hierarchical Seeds!
Loads our live-discovered decompositions from results/algosynth_results.json and runs
high-intensity 10-core Rust flip-graph search with `max_num=4` (pure Z, zero fractions)
on the 6 hardest frontier algebras:
  - Octonions O             (currently 30 -> hunting <= 29 [world record] / <= 28 [NEW RECORD!])
  - Split-Octonions O_s     (currently 32 -> hunting <= 24 / <= 21)
  - Biquaternions / Cl(3,0) (currently 24 -> hunting <= 21 / < 21!)
  - Dual Quaternions D⊗H    (currently 24 -> hunting < 24!)
  - 7D Cross Product Im(O)  (currently 23 -> hunting <= 19!)
  - Lie Bracket sl_3        (currently 20 [ties world record] -> hunting <= 19 [NEW RECORD!])
Every improvement is IMMEDIATELY formally verified in Z3 SMT + Non-Commutative 3x3 Matrix Check!
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from owmw.algosynth import (
    BilinearSpec,
    DiscoveredAlgorithm,
    Rat,
    build_frontier_specs,
    discover_algorithm,
)
from owmw.algo_compiler import benchmark_matrix_algebra

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def load_terms(entry: Dict) -> List[Tuple[List[Rat], List[Rat], List[Rat]]]:
    out = []
    for t in entry["terms"]:
        u = [Rat(a, b) for a, b in t["u"]]
        v = [Rat(a, b) for a, b in t["v"]]
        w = [Rat(a, b) for a, b in t["w"]]
        out.append((u, v, w))
    return out


def main() -> None:
    t0 = time.perf_counter()
    prev_path = RESULTS_DIR / "algosynth_results.json"
    with open(prev_path) as f:
        prev = json.load(f)

    prev_by_name = {a["name"]: a for a in prev["algorithms"]}
    specs_by_name = {s.name: s for s in build_frontier_specs(fast_mode=False)}

    hunts = [
        # (name, max_num, steps_per_worker, target_rank, seed, note)
        ("octonion_int",           4, 2_500_000, 26, 7771, "Lit Z record: <= 29 (decomposition.ai 2025)"),
        ("split_octonion_int",     4, 2_000_000, 20, 7772, "Lit classic: 28, Z[1/2]: 21"),
        ("biquaternion_pauli_int", 4, 2_000_000, 18, 7773, "Lit via M_2(C): <= 21 (naive block: 24)"),
        ("dual_quaternion_int",    4, 2_000_000, 16, 7774, "Lit block-Karatsuba: <= 24"),
        ("cross7d_int",            4, 2_000_000, 18, 7775, "Lit over R: 15..19"),
        ("sl3_lie_bracket",        4, 2_500_000, 18, 7776, "Lit Z record: <= 20 (decomposition.ai 2025)"),
    ]

    print("=" * 116)
    print("FRONTIER RECORD HUNT (10-CORE RUST, PURE Z, max_num=4 — UNBLOCKING ±2 SEED FLIPS!)")
    print("=" * 116)
    print(f"  {'Algebra':32s} | {'Before':6s} | {'After':6s} | {'Time':8s} | {'Z3':4s} | {'MatSafe':7s} | {'Note'}")
    print("  " + "-" * 112)

    improvements: Dict[str, DiscoveredAlgorithm] = {}
    for name, max_n, steps, target_r, seed, note in hunts:
        spec = copy.deepcopy(specs_by_name[name])
        seed_terms = load_terms(prev_by_name[name])
        before_r = len(seed_terms)
        spec.init_terms = seed_terms
        spec.max_num = max_n
        spec.steps_per_worker = steps
        spec.target_rank = target_r
        spec.seed = seed

        alg = discover_algorithm(spec)
        t_s = f"{alg.elapsed_ms/1000:6.2f}s"
        z3_s = "PASS" if alg.z3_proved else "FAIL"
        ms_s = "YES" if alg.noncomm_matrix_safe else "NO"
        flag = "  <-- IMPROVED!!" if alg.final_rank < before_r else ""
        print(f"  {name:32s} | {before_r:6d} | {alg.final_rank:6d} | {t_s:8s} | {z3_s:4s} | {ms_s:7s} | {note}{flag}")

        if alg.z3_proved and alg.final_rank < before_r:
            improvements[name] = alg

    # Benchmark any improved matrix algebras on real Apple Silicon BLAS!
    if improvements:
        print("\n=== REAL APPLE SILICON BLAS RE-BENCHMARK ON NEWLY IMPROVED ALGORITHMS ===")
        sizes = {
            "octonion_int": 384,
            "split_octonion_int": 384,
            "biquaternion_pauli_int": 512,
            "dual_quaternion_int": 512,
        }
        for name, alg in improvements.items():
            if name in sizes and alg.noncomm_matrix_safe:
                res = benchmark_matrix_algebra(alg, specs_by_name[name].entries, mat_n=sizes[name], repeats=7)
                print(
                    f"  {name:23s} ({res['matrix_size']:9s}) | GEMMs: {res['gemm_reduction']:17s} | "
                    f"{res['schoolbook_ms']:6.2f}ms -> {res['discovered_ms']:6.2f}ms ({res['real_blas_speedup']}x REAL speedup!) | exact={res['numerically_exact']}"
                )

        # Save frontier_hunt_results.json cleanly!
        out_path = RESULTS_DIR / "frontier_hunt_results.json"
        with open(out_path, "w") as f:
            json.dump({k: v.to_dict() for k, v in improvements.items()}, f, indent=2)
        print(f"\nSaved {len(improvements)} Z3-proved improvements to {out_path}")

    print(f"\nFrontier hunt complete in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
