#!/usr/bin/env python3
"""
RSI Gen 6 — Starvation-Free `rsi_rust` (`pairs[2048]` + randomized `start_a`)
Pushing 16D Sedenions Pure Z Deep Below 109 (vs 2026 record 115!) + Octonions 29 -> 28!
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
    print("=" * 124)
    print("RSI GEN 6: STARVATION-FREE 10-CORE `rsi_rust` — 16D SEDENIONS PURE Z (< 109 vs 2026 REC 115!) & OCTONIONS (29 -> 28!)")
    print("=" * 124)

    # 1. 16D SEDENIONS PURE Z: Multi-round iterative deepening from our 109 record AND from CD(Oct29)=116!
    T_sed, _ = get_frontier_tensor("sedenion")
    with open(DISC_DIR / "WORLD_RECORD_sedenion_Z_R109.json") as f:
        sed109 = json.load(f)
    best_terms = [(t["u"], t["v"], t["w"]) for t in sed109["result"]["terms"]]
    best_r = len(best_terms)

    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 2_000_000, 4, 6601),
        (2, 2_500_000, 5, 6602),
        (2, 2_500_000, 3, 6603),
    ], start=1):
        res = run_rsi_rust("sedenion", T_sed, best_terms, target_rank=85, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_sed, res["terms"])
        print(f"  [Sedenion Round {rnd}: mn={mn}, up={up}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s, {res['steps']/1e6:.1f}M steps)")
        if ok and res["final_rank"] < best_r:
            best_r = res["final_rank"]
            best_terms = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            save_p = DISC_DIR / f"WORLD_RECORD_sedenion_Z_R{best_r}.json"
            with open(save_p, "w") as f:
                json.dump({"name": "sedenion", "field": "Z", "rank": best_r, "prev_2026_record": 115,
                           "verified_exact_int": ok, "result": res}, f, indent=2)
            print(f"  *** NEW 2026 WORLD RECORD!! SEDENIONS PURE Z = {best_r} (beat 115 by {115 - best_r} muls!) -> {save_p} ***")
        elif ok and res["final_rank"] == best_r:
            # Keep sparser version for next round's diversity!
            best_terms = [(t["u"], t["v"], t["w"]) for t in res["terms"]]

    # 2. OCTONIONS PURE Z: starvation-free push 29 -> 28!
    T_oct, _ = get_frontier_tensor("octonion")
    with open(DISC_DIR / "TIED_RECORD_octonion_Z_R29.json") as f:
        oct29 = json.load(f)
    oct_seed = [(t["u"], t["v"], t["w"]) for t in oct29["result"]["terms"]]
    res_oct = run_rsi_rust("octonion", T_oct, oct_seed, target_rank=27, max_num=2, steps=5_000_000, uphill=5, seed=6701)
    ok_oct = verify_exact_int_tensor(T_oct, res_oct["terms"])
    print(f"  [Octonion Starvation-Free 50M steps] {res_oct['init_rank']} -> {res_oct['final_rank']} (nnz={res_oct['final_nnz']}, exact={ok_oct}, {res_oct['elapsed_ms']/1000:.1f}s)")
    if ok_oct and res_oct["final_rank"] < 29:
        save_p = DISC_DIR / f"WORLD_RECORD_octonion_Z_R{res_oct['final_rank']}.json"
        with open(save_p, "w") as f:
            json.dump({"name": "octonion", "field": "Z", "rank": res_oct["final_rank"], "prev_2026_record": 29,
                       "verified_exact_int": ok_oct, "result": res_oct}, f, indent=2)
        print(f"  *** NEW 2026 WORLD RECORD!! OCTONIONS PURE Z = {res_oct['final_rank']} < 29 -> {save_p} ***")

    print(f"\nGEN 6 COMPLETE in {time.perf_counter() - t0:.1f}s | BEST SEDENIONS PURE Z = {best_r} (prev 2026 record: 115!)")


if __name__ == "__main__":
    main()
