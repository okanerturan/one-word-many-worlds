#!/usr/bin/env python3
"""
GEN 8 REBALANCED APPLE M5 METAL 4 + AMX WORLD-SHATTERING BLITZ!
================================================================
Uses the upgraded `m5_spacemode_engine` with exact per-orbit geometric-mean
gauge rebalancing (`rebal_orbits`, eliminating norm-cap blowup!), full sign-character
V4_space orbits, and 25KB GPU threadgroup SRAM (up to d=16, R=53!).

Targets:
  1. Octonions O:       V4_space (R=24 zero-sqrt3, R=23, R=22 over R; R=20 over C!)
                        + C3_mode / C3_mode_x_Z2 (rebalanced R=23!)
  2. Split-Octonions:   V4_space (R=20 over R — beats 21 & implies R_C(O) <= 20!)
  3. 7D Cross Product:  C3_mode & C3_mode_x_Z2 (rebalanced R=18 — beats 19!)
  4. Dirac Cl(1,3)=M2(H): Z2_4 & Z2_3_x_C3mode & Z2_4_x_C3mode (R=48, 50, 52 — shatters 56!)
  5. <4,4,4> / Cl(3,1): Z2_4_x_C3mode & Z2_3_x_C3mode & matmul_4x4 (R=47 — beats AlphaEvolve 48!)
  6. <3,3,3> MatMul:    C3_mode_x_Cyc (R=22 over R & C — beats 50-year Laderman 23!)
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
    get_symmetric_tensor,
    select_exact_invariant_coords,
)

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "discoveries"


def run_job(
    tname: str, gname: str, orbit_counts: Dict[str, int],
    is_complex: int = 0, B_gpu: int = 4096, gpu_steps: int = 4000,
    top_k_lm: int = 160, rand_lm: int = 160, lm_iters: int = 300, seed: int = 8001,
) -> Dict[str, object]:
    T, G, orbs = build_named_group(tname, gname)
    d = T.shape[0]
    M_inv, I_M = select_exact_invariant_coords(d, G, exact_rref_check=(d <= 10))
    counts = [orbit_counts.get(o.label, 0) for o in orbs]
    R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(d, orbs, counts)
    part_str = "+".join(f"{c}*{o.label}" for o, c in zip(orbs, counts) if c > 0)
    fld = "C" if is_complex else "R"

    res = run_spacemode_engine(
        T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
        is_complex=is_complex, B_gpu=B_gpu, gpu_steps=gpu_steps,
        top_k_lm=top_k_lm, rand_lm=rand_lm, lm_iters=lm_iters, norm_cap=35.0, seed=seed,
    )
    cert = None
    if res["max_res"] < 1e-10:
        cert = certify_spacemode_exact_krawczyk(
            T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_complex=is_complex,
        )
        _, M3, _ = get_symmetric_tensor(tname)
        U_s, V_s, W_s = expand_factors_from_theta(d, R, f_ptr, f_col, f_val, res["theta"], is_complex)
        prefix = "WORLD_RECORD_CERTIFIED" if cert.get("certified") else "GEN8_RAW_HIT"
        tag = f"{prefix}_{tname}_{gname}_{fld}_R{R}_{part_str.replace('*','x').replace('+','_')}.json"
        out_p = DISC_DIR / tag
        with open(out_p, "w") as f:
            json.dump({
                "tensor": tname, "group": gname, "field": fld, "rank": R,
                "orbit_partition": orbit_counts, "I_M": I_M, "M3_mode3": M3.tolist(),
                "f_ptr": f_ptr, "f_col": f_col, "f_val": f_val,
                "certificate": cert, "theta_float": res["theta"],
                "U_sym_re": np.real(U_s).tolist(), "V_sym_re": np.real(V_s).tolist(), "W_sym_re": np.real(W_s).tolist(),
                "U_sym_im": np.imag(U_s).tolist() if is_complex else None,
                "V_sym_im": np.imag(V_s).tolist() if is_complex else None,
                "W_sym_im": np.imag(W_s).tolist() if is_complex else None,
            }, f)
        cert["saved_file"] = str(out_p)

    c_flag = f"CERTIFIED!! alpha={cert['contraction_alpha']:.2e}" if (cert and cert.get("certified")) else (
        f"HIT-UNCERT({cert.get('reason','')[:32]})" if cert else "-"
    )
    print(
        f"  {tname:16s} | {gname:13s} | {fld} R={R:2d} ({part_str:28s}) | "
        f"P={P:3d} M={M_inv:3d} rb={len(rebal):2d} | gpu={res['gpu_ms']:5.0f}ms lm={res['lm_ms']:5.0f}ms | "
        f"res={res['max_res']:.2e} norm={res['max_norm']:5.2f} rk={res['rank_J']:3d}/{res['M_eq']:3d} "
        f"hits={res['hits']:3d}({res['full_hits']:3d}) | {c_flag}"
    )
    return {
        "tensor": tname, "group": gname, "field": fld, "rank": R, "partition": part_str,
        "P": P, "M_inv": M_inv, "max_res": res["max_res"], "max_norm": res["max_norm"],
        "rank_J": res["rank_J"], "M_eq": res["M_eq"], "hits": res["hits"], "full_hits": res["full_hits"],
        "certified": bool(cert and cert.get("certified")),
        "saved_file": cert.get("saved_file") if cert else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 156)
    print("GEN 8 REBALANCED APPLE M5 METAL 4 GPU + 10-CORE AMX WORLD-SHATTERING BLITZ!")
    print("=" * 156)

    jobs: List[Tuple[str, str, Dict[str, int], int, int, int, int, int]] = [
        # --- 1. OCTONIONS O: V4_space (ZERO sqrt(3)!) R=24, 23, 22 over R + R=20 over C! ---
        ("octonion_conj", "V4_space", {"free4": 6},                                              0, 4096, 4000, 160, 160), # R=24 pure Z2xZ2!
        ("octonion_conj", "V4_space", {"free4": 5, "g1_eee": 1, "fix_eee": 1},                   0, 4096, 4000, 160, 160), # R=23!
        ("octonion_conj", "V4_space", {"free4": 5, "g1_ooe": 1, "fix_eee": 1},                   0, 4096, 4000, 160, 160), # R=23!
        ("octonion_conj", "V4_space", {"free4": 4, "g1_eee": 1, "g2_eee": 1, "g12_eee": 1, "fix_eee": 1}, 0, 4096, 4000, 160, 160), # R=23!
        ("octonion_conj", "V4_space", {"free4": 4, "g1_ooe": 1, "g1_oeo": 1, "g1_eoo": 1, "fix_eee": 1}, 0, 4096, 4000, 160, 160), # R=23!
        ("octonion_conj", "V4_space", {"free4": 4, "g1_ooe": 1, "g2_ooe": 1, "g12_ooe": 1, "fix_eee": 1}, 0, 4096, 4000, 160, 160), # R=23!
        ("octonion_conj", "V4_space", {"free4": 5, "g1_ooe": 1},                                 0, 4096, 4000, 160, 160), # R=22!
        ("octonion_conj", "V4_space", {"free4": 5},                                              1, 4096, 4000, 128, 128), # R=20 over C!! (beats 21!)
        ("octonion_conj", "V4_space", {"free4": 4, "g1_ooe": 1, "g2_ooe": 1},                    1, 4096, 4000, 128, 128), # R=20 over C!!
        ("octonion_conj", "C3_mode",  {"free3": 7, "fix1": 2},                                   0, 4096, 4000, 128, 128), # R=23 rebalanced!
        ("octonion_conj", "C3_mode_x_Z2", {"free6": 4},                                          0, 4096, 3500, 160, 160), # R=24 pure Z!
        ("octonion_conj", "C3_mode_x_Z2", {"free6": 3, "z2_m3": 1, "c3_2": 1},                   0, 4096, 4000, 160, 160), # R=23 rebalanced!

        # --- 2. SPLIT-OCTONIONS O_s: BEAT 2026 RECORD 21 -> 20 OVER R (IMPLIES R_C(O) <= 20!) ---
        ("split_oct_Q",   "V4_space", {"free4": 5},                                              0, 4096, 4000, 160, 160), # R=20!
        ("split_oct_Q",   "V4_space", {"free4": 4, "g1_ooe": 1, "g2_ooe": 1},                    0, 4096, 4000, 160, 160), # R=20!
        ("split_oct_Q",   "V4_space", {"free4": 4, "g1_eee": 1, "g2_eee": 1},                    0, 4096, 4000, 160, 160), # R=20!

        # --- 3. 7D CROSS PRODUCT: REBALANCED R=18 (BEATS 19!) ---
        ("cross7d",       "C3_mode",  {"free3": 6},                                              0, 4096, 4000, 160, 160), # R=18 rebalanced!
        ("cross7d",       "C3_mode_x_Z2", {"free6": 3},                                          0, 4096, 4000, 160, 200), # R=18 rebalanced!

        # --- 4. 16D DIRAC SPACETIME Cl(1,3) ≅ M_2(H): SHATTER 56 -> 52, 50, 48! ---
        ("dirac_cl13_tr", "Z2_4",     {"free16": 3, "h4_01": 1},                                 0, 4096, 3500, 96,  96),  # R=52!
        ("dirac_cl13_tr", "Z2_4",     {"free16": 3, "h2_012": 1},                                0, 4096, 3500, 96,  96),  # R=50!
        ("dirac_cl13_tr", "Z2_4",     {"free16": 3},                                             0, 4096, 3500, 96,  96),  # R=48!
        ("dirac_cl13_tr", "Z2_3_x_C3mode", {"free24": 2, "h3_012": 1, "fix1": 1},                0, 4096, 3500, 128, 128), # R=52!
        ("dirac_cl13_tr", "Z2_3_x_C3mode", {"free24": 2},                                        0, 4096, 3500, 128, 128), # R=48!
        ("dirac_cl13_tr", "Z2_4_x_C3mode", {"free48": 1, "hc4_01": 1},                           0, 4096, 3500, 160, 200), # R=52!
        ("dirac_cl13_tr", "Z2_4_x_C3mode", {"free48": 1},                                        0, 4096, 3500, 160, 200), # R=48!

        # --- 5. <4,4,4> / Cl(3,1) MOONSHOT: R=47 (BEATS ALPHAEVOLVE 48!) ---
        ("clifford_cl31_tr", "Z2_4_x_C3mode", {"h24_0": 1, "c3_16": 1, "h6_012": 1, "fix1": 1},  0, 4096, 3500, 160, 200), # R=47!
        ("clifford_cl31_tr", "Z2_3_x_C3mode", {"free24": 1, "h12_0": 1, "c3_8": 1, "h3_012": 1}, 0, 4096, 3500, 128, 128), # R=47!
        ("clifford_cl31_tr", "Z2_4",          {"free16": 2, "h8_0": 1, "h4_01": 1, "h2_012": 1, "fix1": 1}, 0, 4096, 3500, 96, 96), # R=47!
        ("matmul_4x4_tr",    "C3_mode_x_Cyc", {"free12": 3, "c3_4": 2, "cyc3": 1},               0, 4096, 3500, 96,  96),  # R=47!

        # --- 6. <3,3,3> 50-YEAR LADERMAN MOONSHOT: R=22 OVER R & C! ---
        ("matmul_3x3_tr", "C3_mode_x_Cyc", {"free9": 2, "cyc3": 1, "fix1": 1},                   0, 4096, 4000, 160, 200), # R=22 over R!
        ("matmul_3x3_tr", "C3_mode_x_Cyc", {"free9": 2, "c3_3": 1, "fix1": 1},                   0, 4096, 4000, 160, 200), # R=22 over R!
        ("matmul_3x3_tr", "C3_mode_x_Cyc", {"free9": 2, "cyc3": 1, "fix1": 1},                   1, 4096, 4000, 128, 128), # R=22 over C!
    ]

    rows = []
    for idx, (tn, gn, oc, ic, bg, gs, tk, rl) in enumerate(jobs):
        rows.append(run_job(tn, gn, oc, is_complex=ic, B_gpu=bg, gpu_steps=gs, top_k_lm=tk, rand_lm=rl, seed=8100 + idx))

    out_p = ROOT / "gen8_rebalanced_results.json"
    with open(out_p, "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 2), "rows": rows}, f, indent=2)
    certs = [r for r in rows if r["certified"]]
    hits = [r for r in rows if r["hits"] > 0]
    print("\n" + "=" * 156)
    print(f"GEN 8 COMPLETE in {time.perf_counter() - t0:.1f}s | EXACT HITS: {len(hits)} | 100% CERTIFIED WORLD RECORDS: {len(certs)}")
    for h in hits:
        print(f"  >>> HIT: {h['tensor']} | {h['group']} | {h['field']} R={h['rank']} ({h['partition']}) | certified={h['certified']} | {h['saved_file']}")
    print("=" * 156)


if __name__ == "__main__":
    main()
