#!/usr/bin/env python3
"""
GEN 7B: 10-Core Starvation-Free `rsi_rust` Pure-Z Breakthrough Assault on Uncharted
Physics, Geometric-Algebra AI, and Lie Theory Frontiers!
==================================================================================
Targets (ALL PURE INTEGERS, ZERO DIVISIONS -> VALID IN ALL RINGS INCL. F_2, Z, F_p, R!):
  1. 16D Spacetime / Dirac Algebra Cl(1,3) ≅ M_2(H)  (naive 256, Strassen⊗H = 56!)
     -> Can we shatter 56 over PURE Z?!
  2. 16D Projective Geometric Algebra Cl(3,0,1) (GATr AI backbone! naive 256, block-dual 63/72!)
     -> Can we shatter 63 over PURE Z?!
  3. 16D Majorana Clifford Cl(3,1) ≅ M_4(R)          (naive 256, Strassen 49, AlphaEvolve 48_Q!)
     -> How low can PURE Z (zero divisions, incl. F_2!) go in Cl(3,1) basis?!
  4. 10D Simple Lie Algebra so(5) ≅ sp(4)            (naive 60 — uncharted!)
  5. 8D Dual Quaternions H ⊗ D                       (naive 48, Karatsuba 24 — can pure Z break 24?!)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from rsi_discovery.gen3_discrete_strike import run_rsi_rust, verify_exact_int_tensor
from rsi_discovery.spacemode_groups import get_symmetric_tensor
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "discoveries"


def build_pga_seed_from_cl30(T_pga: np.ndarray) -> List[Tuple[List[int], List[int], List[int]]]:
    """
    Exact 72-mul pure-Z seed for 16D PGA Cl(3,0,1) = Cl(3,0) ⊗ D (dual numbers e_3^2 = 0):
      Wait: e_3 anti-commutes with odd blades of Cl(3,0), so for x = a + b e_3, y = c + d e_3:
        x * y = a*c + (a*d + b*c_hat) e_3   (where c_hat flips signs of odd-grade blades of Cl(3,0)!)
      Using our exact 24-mul pure-Z Biquaternion/Cl(3,0) algorithm -> 3 * 24 = 72 exact pure-Z muls!
    Wait: we can also just seed directly from 192 schoolbook nonzeros of Cl(3,0,1) and watch
    `rsi_rust` crush it in 10s, OR feed both! Let's check exact nonzeros of T_pga first!
    """
    terms = []
    for i in range(16):
        for j in range(16):
            for k in range(16):
                c = int(T_pga[i, j, k])
                if c != 0:
                    u = [0]*16; v = [0]*16; w = [0]*16
                    u[i] = 1; v[j] = 1; w[k] = c
                    terms.append((u, v, w))
    return terms


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 124)
    print("GEN 7B: 10-CORE STARVATION-FREE `rsi_rust` PURE-Z ASSAULT — Cl(1,3) DIRAC, Cl(3,0,1) PGA, Cl(3,1), so(5)!")
    print("=" * 124)

    results: Dict[str, object] = {}

    # 1. 10D Lie Algebra so(5) ≅ sp(4) (naive 60 -> push deep!)
    T_so5, _ = get_frontier_tensor("so5_lie")
    cur_so5 = None
    best_so5 = 999
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 3_000_000, 4, 7201),
        (2, 4_000_000, 5, 7202),
    ], start=1):
        res = run_rsi_rust("so5_lie", T_so5, cur_so5, target_rank=20, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_so5, res["terms"])
        print(f"  [so5_lie Round {rnd}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur_so5 = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_so5:
                best_so5 = res["final_rank"]
                with open(DISC_DIR / f"DISCOVERY_so5_lie_Z_R{best_so5}.json", "w") as f:
                    json.dump({"name": "so5_lie", "field": "Z", "rank": best_so5, "naive": 60, "result": res}, f, indent=2)
    results["so5_lie"] = best_so5

    # 2. 16D Projective Geometric Algebra Cl(3,0,1) (GATr! naive 192 nonzeros / 256, block 63/72!)
    T_pga, _, _ = get_symmetric_tensor("pga_cl301")
    cur_pga = None
    best_pga = 999
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 2_000_000, 3, 7301),
        (2, 3_000_000, 4, 7302),
        (2, 3_000_000, 5, 7303),
    ], start=1):
        res = run_rsi_rust("pga_cl301", T_pga, cur_pga, target_rank=40, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_pga, res["terms"])
        print(f"  [pga_cl301 Round {rnd}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur_pga = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_pga:
                best_pga = res["final_rank"]
                with open(DISC_DIR / f"DISCOVERY_pga_cl301_Z_R{best_pga}.json", "w") as f:
                    json.dump({"name": "pga_cl301", "field": "Z", "rank": best_pga, "naive": 192, "block_ref": 63, "result": res}, f, indent=2)
    results["pga_cl301"] = best_pga

    # 3. 16D Dirac / Spacetime Algebra Cl(1,3) ≅ M_2(H) (naive 256, Strassen⊗H = 56!)
    T_d13, _ = get_frontier_tensor("dirac_cl13")
    cur_d13 = None
    best_d13 = 999
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 2_000_000, 3, 7401),
        (2, 3_000_000, 4, 7402),
        (2, 3_000_000, 5, 7403),
    ], start=1):
        res = run_rsi_rust("dirac_cl13", T_d13, cur_d13, target_rank=45, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_d13, res["terms"])
        print(f"  [dirac_cl13 Round {rnd}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur_d13 = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_d13:
                best_d13 = res["final_rank"]
                with open(DISC_DIR / f"DISCOVERY_dirac_cl13_Z_R{best_d13}.json", "w") as f:
                    json.dump({"name": "dirac_cl13", "field": "Z", "rank": best_d13, "naive": 256, "strassen_H": 56, "result": res}, f, indent=2)
    results["dirac_cl13"] = best_d13

    # 4. 16D Majorana Clifford Cl(3,1) ≅ M_4(R) = <4,4,4>! (naive 256, Strassen 49, AlphaEvolve 48!)
    T_c31, _ = get_frontier_tensor("clifford_cl31")
    cur_c31 = None
    best_c31 = 999
    for rnd, (mn, steps, up, seed) in enumerate([
        (2, 2_000_000, 3, 7501),
        (2, 3_000_000, 4, 7502),
        (2, 3_000_000, 5, 7503),
    ], start=1):
        res = run_rsi_rust("clifford_cl31", T_c31, cur_c31, target_rank=45, max_num=mn, steps=steps, uphill=up, seed=seed)
        ok = verify_exact_int_tensor(T_c31, res["terms"])
        print(f"  [clifford_cl31 Round {rnd}] {res['init_rank']} -> {res['final_rank']} (nnz={res['final_nnz']}, exact={ok}, {res['elapsed_ms']/1000:.1f}s)")
        if ok:
            cur_c31 = [(t["u"], t["v"], t["w"]) for t in res["terms"]]
            if res["final_rank"] < best_c31:
                best_c31 = res["final_rank"]
                with open(DISC_DIR / f"DISCOVERY_clifford_cl31_Z_R{best_c31}.json", "w") as f:
                    json.dump({"name": "clifford_cl31", "field": "Z", "rank": best_c31, "naive": 256, "strassen": 49, "result": res}, f, indent=2)
    results["clifford_cl31"] = best_c31

    print(f"\nGEN 7B COMPLETE in {time.perf_counter() - t0:.1f}s | RESULTS: {results}")


if __name__ == "__main__":
    main()
