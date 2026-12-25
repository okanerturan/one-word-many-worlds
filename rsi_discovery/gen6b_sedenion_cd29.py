#!/usr/bin/env python3
"""
RSI Gen 6B — Recursive Self-Feeding: Feed Our Gen-3 Discovery `Octonion_Z_R29`
Back Into Cayley-Dickson Doubling (`4 * 29 = 116`) to Seed a Brand-New Basin
for 16D Sedenions Pure Z (Trying to Shatter Even Our Own 109 World Record!),
PLUS Wider Coefficient Search (`max_num=4`) From 109!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from rsi_discovery.gen3_discrete_strike import (
    cayley_dickson_oct_to_sed_seed,
    run_rsi_rust,
    verify_exact_int_tensor,
)
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "discoveries"


def main() -> None:
    t0 = time.perf_counter()
    T_sed, _ = get_frontier_tensor("sedenion")

    with open(DISC_DIR / "TIED_RECORD_octonion_Z_R29.json") as f:
        oct29 = json.load(f)
    oct29_terms = [(t["u"], t["v"], t["w"]) for t in oct29["result"]["terms"]]
    cd29_seed = cayley_dickson_oct_to_sed_seed(oct29_terms)
    assert verify_exact_int_tensor(T_sed, [{"u": u, "v": v, "w": w} for u, v, w in cd29_seed])

    print("=" * 124)
    print(f"RSI GEN 6B: RECURSIVE CD(Oct29)={len(cd29_seed)} BASIN + WIDER max_num=4 FROM 109 -> 16D SEDENIONS PURE Z!")
    print("=" * 124)

    best_r = 109

    # Basin A: Brand-new recursive CD(Oct29) = 116 seed!
    cur = cd29_seed
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 1_500_000, 3, 6801),
        (2, 1_500_000, 4, 6802),
    ], start=1):
        res = run_rsi_rust("sedenion", T_sed, cur, target_rank=85, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_sed, res["terms"])
        print(f"  [CD(Oct29) Round {rnd}: mn={mn}, up={up}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_r:
                best_r = res["final_rank"]
                save_p = DISC_DIR / f"WORLD_RECORD_sedenion_Z_R{best_r}.json"
                with open(save_p, "w") as f:
                    json.dump({"name": "sedenion", "field": "Z", "rank": best_r, "prev_2026_record": 115,
                               "seed_origin": "Recursive CD(Oct29)=116", "verified_exact_int": ok, "result": res}, f, indent=2)
                print(f"  *** SHATTERED OWN WORLD RECORD!! SEDENIONS PURE Z = {best_r} (beat 2026 record 115 by {115 - best_r}!) -> {save_p} ***")

    # Basin B: Wider max_num=4 search from our current best!
    best_file = DISC_DIR / f"WORLD_RECORD_sedenion_Z_R{best_r}.json"
    with open(best_file) as f:
        b_blob = json.load(f)
    b_terms = [(t["u"], t["v"], t["w"]) for t in b_blob["result"]["terms"]]
    res4 = run_rsi_rust("sedenion", T_sed, b_terms, target_rank=85, max_num=4, steps=1_500_000, uphill=4, seed=6901)
    ok4 = verify_exact_int_tensor(T_sed, res4["terms"])
    print(f"  [Wider mn=4 from {best_r}] {res4['init_rank']} -> {res4['final_rank']} (nnz={res4['final_nnz']}, exact={ok4}, {res4['elapsed_ms']/1000:.1f}s)")
    if ok4 and res4["final_rank"] < best_r:
        best_r = res4["final_rank"]
        save_p = DISC_DIR / f"WORLD_RECORD_sedenion_Z_R{best_r}.json"
        with open(save_p, "w") as f:
            json.dump({"name": "sedenion", "field": "Z", "rank": best_r, "prev_2026_record": 115,
                       "seed_origin": "max_num=4 refinement", "verified_exact_int": ok4, "result": res4}, f, indent=2)
        print(f"  *** SHATTERED OWN WORLD RECORD!! SEDENIONS PURE Z = {best_r} (beat 2026 record 115 by {115 - best_r}!) -> {save_p} ***")

    print(f"\nGEN 6B COMPLETE in {time.perf_counter() - t0:.1f}s | FINAL BEST SEDENIONS PURE Z = {best_r} (2026 record: 115!)")


if __name__ == "__main__":
    main()
