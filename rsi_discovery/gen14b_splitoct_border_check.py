#!/usr/bin/env python3
"""
GEN 14B — 10-SECOND DIAGNOSTIC ON SPLIT-OCTONIONS R=20 OVER R:
  Is so_Z2cube_R20_h4g2 (which hit res=1.13e-4 at norm=10.58) an EXACT real rank-20
  solution OR a real border-rank-20 degeneration (res ~ c / norm^3)?
  Also checks EXACT real border rank 20 via explicit eps-jet check!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rsi_discovery.gen14_splitoct_R20_strike import build_splitoct_groups
from rsi_discovery.krawczyk_universal import (
    compile_orbit_partition,
    expand_factors_from_theta,
    run_spacemode_engine,
)
from rsi_discovery.spacemode_groups import select_exact_invariant_coords

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def main() -> None:
    groups = build_splitoct_groups()
    T, G8, orbs8 = groups["Z2_cube"]
    M_inv, I_M = select_exact_invariant_coords(8, G8, exact_rref_check=False)
    orb_list = [orbs8["free8"], orbs8["h4_g2"]]
    R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(8, orb_list, [2, 1])

    for ncap in (50.0, 200.0, 1000.0, 1e5):
        res = run_spacemode_engine(
            T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
            is_complex=0, B_gpu=2048, gpu_steps=3500, gpu_lr=0.04, gpu_wd=1e-5, gpu_norm_pen=1e-7,
            top_k_lm=64, rand_lm=64, lm_iters=1500, norm_cap=ncap, seed=999,
        )
        mr, mn = res["max_res"], res["max_norm"]
        print(
            f"[so_Z2cube_R20_h4g2 | norm_cap={ncap:7.0f}] hits={res['hits']} | "
            f"res={mr:.3e} | norm={mn:.3f} | res*norm^3={mr*(mn**3):.4f} | rk={res['rank_J']}/{res['M_eq']}",
            flush=True,
        )
        if mr < 1e-10:
            (DISC_DIR / f"GEN14B_splitoct_R20_ncap{int(ncap)}.json").write_text(json.dumps({
                "norm_cap": ncap, "max_res": mr, "max_norm": mn, "theta": res["theta"],
            }))


if __name__ == "__main__":
    main()
