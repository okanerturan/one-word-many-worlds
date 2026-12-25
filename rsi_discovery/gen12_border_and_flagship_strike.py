#!/usr/bin/env python3
"""
GEN 12 — MULTI-FRONT METAL 4 GPU + 10-CORE AMX FLAGSHIP & BORDER-RANK STRIKE
=============================================================================
Attacks FIVE live December 2026 open frontiers on Apple M5 Metal 4 GPU + AMX:
  1. <3,3,3> Matrix Multiplication (50-year open problem!):
       - Exact rank R_C(<3,3,3>) <= 22 (beats Laderman 1976 = 23!)
       - Border rank R_bar(<3,3,3>) <= 19 (beats Smirnov 2013 = 20!) via norm_cap=1e5!
  2. Split-Octonions O_s over R:
       - Exact rank R_R(O_s) <= 20 (beats 2026 record 21!)
  3. sl_3 Lie Bracket (SU(3) / QCD) over C:
       - Exact rank R_C(sl_3) <= 18 (beats our own R_Q <= 19 and 2026 record 20!)
       - Border rank R_bar(sl_3) <= 16, 17!
  4. Octonions O Border Rank over C (and R):
       - Border rank R_bar_C(O) <= 16, 17, 18, 19 (vs our exact R_C(O) <= 20!)
       - Border rank R_bar_R(O) <= 20, 21, 22, 23 (vs our exact R_R(O) <= 24!)
  5. 7D G_2 Cross Product over C (record 17) & R (certifying R=18!):
       - R_C(Cross7D) <= 16 (beats 2026 record 17!)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from rsi_discovery.krawczyk_universal import (
    certify_spacemode_exact_krawczyk,
    compile_orbit_partition,
    expand_factors_from_theta,
    run_spacemode_engine,
)
from rsi_discovery.spacemode_groups import (
    build_named_group,
    select_exact_invariant_coords,
)

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def run_probe(
    tensor_name: str,
    group_name: str,
    orbit_spec: List[Tuple[str, int]],
    is_complex: int,
    norm_cap: float = 35.0,
    B_gpu: int = 2048,
    gpu_steps: int = 3500,
    top_k_lm: int = 96,
    rand_lm: int = 64,
    lm_iters: int = 350,
    gpu_norm_pen: float = 1e-3,
    tag: str = "",
) -> Dict[str, object]:
    T, G, orbs = build_named_group(tensor_name, group_name)
    d = T.shape[0]
    M_inv, I_M = select_exact_invariant_coords(d, G, exact_rref_check=False)
    orb_map = {o.label: o for o in orbs}
    orb_list = [orb_map[k] for k, _ in orbit_spec]
    cnt_list = [c for _, c in orbit_spec]
    R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(d, orb_list, cnt_list)
    fld = "C" if is_complex else "R"

    t0 = time.time()
    res = run_spacemode_engine(
        T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
        is_complex=is_complex,
        B_gpu=B_gpu, gpu_steps=gpu_steps, gpu_lr=0.04, gpu_wd=1e-4, gpu_norm_pen=gpu_norm_pen,
        top_k_lm=top_k_lm, rand_lm=rand_lm, lm_iters=lm_iters, norm_cap=norm_cap, seed=202600 + R,
    )
    dt = time.time() - t0
    max_res = res["max_res"]
    max_norm = res["max_norm"]
    hits = res["hits"]
    fhits = res["full_hits"]
    rk = res["rank_J"]
    cond = res["cond"]
    used_gpu = res["used_gpu"]
    M_eq = res["M_eq"]

    status = "HIT!!" if max_res < 1e-9 else ("NEAR!" if max_res < 1e-4 else "wall")
    print(
        f"[{status:5s}] {tag:34s} | {fld} R={R:2d} P={P:3d} M_inv={M_inv:3d} | "
        f"gpu={int(used_gpu)} | hits={hits:3d}(full={fhits:3d}) | res={max_res:.3e} | "
        f"norm={max_norm:.2e} | rk={rk}/{M_eq} | {dt:.1f}s",
        flush=True,
    )

    if max_res < 1e-8 and res.get("theta"):
        U, V, W = expand_factors_from_theta(d, R, f_ptr, f_col, f_val, res["theta"], is_complex)
        full_err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W, optimize=True) - T)))
        kind = "EXACT_RANK" if max_norm < 50.0 else "BORDER_RANK_DEGEN"
        print(f"   *** {kind} DISCOVERY!! {tag} ({fld}) R={R} | full_{d**3}_err={full_err:.3e} | norm={max_norm:.3e} ***", flush=True)
        out_p = DISC_DIR / f"GEN12_{kind}_{tag}_{fld}_R{R}.json"
        out_p.write_text(json.dumps({
            "kind": kind, "tag": tag, "tensor": tensor_name, "group": group_name,
            "orbit_spec": orbit_spec, "field": fld, "R": R, "P": P, "M_inv": M_inv,
            "full_err": full_err, "max_res": max_res, "max_norm": max_norm,
            "rank_J": rk, "cond": cond, "theta": res["theta"],
        }))
        if kind == "EXACT_RANK" and fhits > 0 and P >= M_inv:
            cert = certify_spacemode_exact_krawczyk(T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_complex)
            print(f"   >>> Exact Fraction Krawczyk Certified = {cert.get('certified')} | alpha = {cert.get('contraction_alpha')}", flush=True)
            if cert.get("certified"):
                cp = DISC_DIR / f"WORLD_RECORD_CERTIFIED_{tag}_{fld}_R{R}.json"
                cp.write_text(json.dumps(cert, indent=2))
    return res


def main() -> None:
    print("=" * 124)
    print("GEN 12 — APPLE M5 METAL 4 GPU + 10-CORE AMX FLAGSHIP & BORDER-RANK STRIKE")
    print("=" * 124, flush=True)

    # ------------------------------------------------------------------
    # 1. <3,3,3> MATRIX MULTIPLICATION: EXACT RANK 22 (C) & BORDER RANK 19 (R/C)!
    # ------------------------------------------------------------------
    print("\n--- TARGET 1: <3,3,3> MATRIX MULTIPLICATION (50-yr Exact 23 / 13-yr Border 20!) ---", flush=True)
    # C3_mode: M_inv = 245, free3 (L=3, p=27), fix1 (L=1, p=9)
    # Exact rank 22 over C: 7*free3 + 1*fix1 = 22 (P = 7*27 + 9 = 198)
    run_probe("matmul_3x3_tr", "C3_mode", [("free3", 7), ("fix1", 1)], is_complex=1, norm_cap=35.0, tag="mm333_C3_exact22")
    # S3_mode: M_inv = 131! free6 (L=6, p=27), tau3_p (L=3, p=18), tau3_m (L=3, p=18), c3_2 (L=2, p=9), fix1 (L=1, p=6)
    # 3*free6 + 1*tau3_p + 1*fix1 = 22! (P = 81 + 18 + 6 = 105)
    run_probe("matmul_3x3_tr", "S3_mode", [("free6", 3), ("tau3_p", 1), ("fix1", 1)], is_complex=1, norm_cap=35.0, tag="mm333_S3_exact22_a")
    run_probe("matmul_3x3_tr", "S3_mode", [("free6", 3), ("c3_2", 2)], is_complex=1, norm_cap=35.0, tag="mm333_S3_exact22_b")
    # C3_mode_x_Cyc (order 9, M_inv = 83!): free9 (L=9, p=27), cyc3 (L=3, p=9), c3_3 (L=3, p=9), fix1 (L=1, p=3)
    # 2*free9 + 1*cyc3 + 1*fix1 = 22! (P = 66 vs 83)
    run_probe("matmul_3x3_tr", "C3_mode_x_Cyc", [("free9", 2), ("cyc3", 1), ("fix1", 1)], is_complex=1, norm_cap=35.0, tag="mm333_C3Cyc_exact22")
    # BORDER RANK 19 (beats Smirnov's 13-yr record 20!!): allow norm_cap = 1e5, tiny norm_pen = 1e-7!
    run_probe("matmul_3x3_tr", "C3_mode", [("free3", 6), ("fix1", 1)], is_complex=0, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=500, tag="mm333_C3_border19")
    run_probe("matmul_3x3_tr", "C3_mode", [("free3", 6), ("fix1", 1)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=500, tag="mm333_C3_border19")
    run_probe("matmul_3x3_tr", "S3_mode", [("free6", 3), ("fix1", 1)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=500, tag="mm333_S3_border19")
    run_probe("matmul_3x3_tr", "C3_mode_x_Cyc", [("free9", 2), ("fix1", 1)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=500, tag="mm333_C3Cyc_border19")

    # ------------------------------------------------------------------
    # 2. sl_3 LIE BRACKET (SU(3) / QCD): EXACT RANK 18 & BORDER RANK 16-18 OVER C!
    # ------------------------------------------------------------------
    print("\n--- TARGET 2: sl_3 LIE BRACKET (Beats our own R_Q<=19 -> R_C<=18 & Border Rank!) ---", flush=True)
    # C3_mode: M_inv = 176, free3 (L=3, p=24), fix1 (L=1, p=8) -> 6*free3 = 18 (P=144)
    run_probe("sl3_killing", "C3_mode", [("free3", 6)], is_complex=1, norm_cap=35.0, tag="sl3_C3_exact18")
    run_probe("sl3_killing", "C3_mode", [("free3", 6)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="sl3_C3_border18")
    run_probe("sl3_killing", "C3_mode", [("free3", 5), ("fix1", 1)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="sl3_C3_border16")
    run_probe("sl3_killing", "C3_mode_x_Diag", [("free6", 3)], is_complex=1, norm_cap=35.0, tag="sl3_C3Diag_exact18")
    run_probe("sl3_killing", "C3_mode_x_Chev", [("free6", 3)], is_complex=1, norm_cap=35.0, tag="sl3_C3Chev_exact18")

    # ------------------------------------------------------------------
    # 3. OCTONION BORDER RANK OVER C (16, 17, 18, 19) & R (20, 21, 22, 23)!
    # ------------------------------------------------------------------
    print("\n--- TARGET 3: OCTONIONS O BORDER RANK (vs exact R_C<=20, R_R<=24, R_bar>=14!) ---", flush=True)
    # Z2_cube: M_inv = 64! free8 (L=8, p=24), h4_1 (L=4, p=12), h2_12 (L=2, p=6), fix1 (L=1, p=3)
    run_probe("octonion_conj", "Z2_cube", [("free8", 2), ("h2_12", 1)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="oct_Z2cube_border18")
    run_probe("octonion_conj", "Z2_cube", [("free8", 2)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="oct_Z2cube_border16")
    # V4_space: M_inv = 128! free4 (L=4, p=24), h2_0 (L=2, p=12), fix1 (L=1, p=6)
    run_probe("octonion_conj", "V4_space", [("free4", 4), ("h2_0", 1)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="oct_V4_border18")
    run_probe("octonion_conj", "V4_space", [("free4", 4)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="oct_V4_border16")
    run_probe("octonion_conj", "V4_space", [("free4", 5), ("h2_0", 1)], is_complex=0, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="oct_V4_border22")
    run_probe("octonion_conj", "V4_space", [("free4", 5)], is_complex=0, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="oct_V4_border20")

    # ------------------------------------------------------------------
    # 4. SPLIT-OCTONIONS O_s OVER R (Beat 2026 record 21 -> 20!) & C (19/18!)
    # ------------------------------------------------------------------
    print("\n--- TARGET 4: SPLIT-OCTONIONS O_s (Beats 2026 R<=21 & C<=20!) ---", flush=True)
    run_probe("split_oct_Q", "C3_mode", [("free3", 6), ("fix1", 2)], is_complex=0, norm_cap=35.0, tag="splitoct_C3_exact20")
    run_probe("split_oct_Q", "C3_mode", [("free3", 6), ("fix1", 1)], is_complex=1, norm_cap=35.0, tag="splitoct_C3_exact19")
    run_probe("split_oct_Q", "C3_mode", [("free3", 6)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="splitoct_C3_border18")

    # ------------------------------------------------------------------
    # 5. 7D G_2 CROSS PRODUCT OVER C (Beat 2026 record 17 -> 16!)
    # ------------------------------------------------------------------
    print("\n--- TARGET 5: 7D G_2 CROSS PRODUCT (Beats 2026 R_C<=17 -> 16!) ---", flush=True)
    run_probe("cross7d", "C3_mode", [("free3", 5), ("fix1", 1)], is_complex=1, norm_cap=35.0, tag="cross7d_C3_exact16")
    run_probe("cross7d", "C3_mode_x_Z2", [("free6", 2), ("h3", 1), ("fix1", 1)], is_complex=1, norm_cap=35.0, tag="cross7d_C3Z2_exact16")
    run_probe("cross7d", "C3_mode", [("free3", 5)], is_complex=1, norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=450, tag="cross7d_C3_border15")


if __name__ == "__main__":
    main()
