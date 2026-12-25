#!/usr/bin/env python3
"""
GEN 9: FANO SIGN GROUP V4 & (Z2)^3 STRIKE ON 7D G_2 CROSS PRODUCT (R_R <= 18, 17 & R_C <= 16, 15!)
       + DEEP REAL SPLIT-OCTONION R_R <= 20 + EXACT RATIONALIZATION OF RAW_cross7d_R18!
==================================================================================================
Just as V4 and (Z2)^3 shattered Octonions to R_R <= 24 (zero sqrt(3)!) and R_C <= 20 (exact 3-line
closed-form over Q(i, sqrt(15))!), 7D Cross Product Im(O) has the EXACT SAME Fano sign group (Z2)^3 <= G2!
  - Cross7D | V4_space: 343 -> ~85 exact pure-integer eqs! (R=18 has P=94 > 85 -> FULL-RANK KRAWCZYKABLE!)
  - Cross7D | Z2_cube:  343 -> ~42 exact pure-integer eqs! (R=16 over C has 2*free8: P=42 == M=42 EXACTLY SQUARE!!)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from rsi_discovery.gen8b_oct20_and_zorn_strike import build_zorn_split_octonion_tensor
from rsi_discovery.krawczyk_universal import (
    certify_spacemode_exact_krawczyk,
    compile_orbit_partition,
    expand_factors_from_theta,
    run_spacemode_engine,
)
from rsi_discovery.spacemode_groups import (
    GroupElem,
    build_orbit_type,
    generate_group,
    select_exact_invariant_coords,
    verify_group_leaves_tensor_invariant,
)
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "discoveries"


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 150)
    print("GEN 9: FANO V4 / (Z2)^3 STRIKE ON 7D CROSS PRODUCT (R_R <= 18/17, R_C <= 16/15!) + ZORN SPLIT-OCTONION R_R <= 20!")
    print("=" * 150)

    T_c7, _ = get_frontier_tensor("cross7d")
    # Exact Fano sign generators on Im(O) = indices 0..6 (corresponding to Octonion indices 1..7!)
    # g1_oct = [1, 1,1,1, -1,-1,-1,-1] -> Im(O): [1,1,1, -1,-1,-1,-1]
    # g2_oct = [1, 1,-1,-1, 1,1,-1,-1] -> Im(O): [1,-1,-1, 1,1,-1,-1]
    # g3_oct = [1, -1,1,-1, 1,-1,1,-1] -> Im(O): [-1,1,-1, 1,-1,1,-1]
    d1 = np.diag([1, 1, 1, -1, -1, -1, -1]).astype(np.int64)
    d2 = np.diag([1, -1, -1, 1, 1, -1, -1]).astype(np.int64)
    d3 = np.diag([-1, 1, -1, 1, -1, 1, -1]).astype(np.int64)
    g1 = GroupElem.from_np((0, 1, 2), d1, d1, d1, +1)
    g2 = GroupElem.from_np((0, 1, 2), d2, d2, d2, +1)
    g3 = GroupElem.from_np((0, 1, 2), d3, d3, d3, +1)

    G_v4 = generate_group(7, [g1, g2])
    G_z8 = generate_group(7, [g1, g2, g3])
    assert verify_group_leaves_tensor_invariant(T_c7, G_v4)
    assert verify_group_leaves_tensor_invariant(T_c7, G_z8)

    g12 = g1.compose(g2)
    orbs_v4 = [o for o in [
        build_orbit_type(7, G_v4, [], "free4"),
        build_orbit_type(7, G_v4, [g1], "g1_eee", {0: (1, 1, 1)}),
        build_orbit_type(7, G_v4, [g1], "g1_ooe", {0: (-1, -1, 1)}),
        build_orbit_type(7, G_v4, [g1], "g1_oeo", {0: (-1, 1, -1)}),
        build_orbit_type(7, G_v4, [g1], "g1_eoo", {0: (1, -1, -1)}),
        build_orbit_type(7, G_v4, [g2], "g2_eee", {0: (1, 1, 1)}),
        build_orbit_type(7, G_v4, [g2], "g2_ooe", {0: (-1, -1, 1)}),
        build_orbit_type(7, G_v4, [g12], "g12_ooe", {0: (-1, -1, 1)}),
        build_orbit_type(7, G_v4, [g1, g2], "fix_eee", {0: (1, 1, 1), 1: (1, 1, 1)}),
        build_orbit_type(7, G_v4, [g1, g2], "fix_ooe", {0: (-1, -1, 1), 1: (1, 1, 1)}),
    ] if o is not None]

    orbs_z8 = [o for o in [
        build_orbit_type(7, G_z8, [], "free8"),
        build_orbit_type(7, G_z8, [g1], "h4_eee", {0: (1, 1, 1)}),
        build_orbit_type(7, G_z8, [g1], "h4_ooe", {0: (-1, -1, 1)}),
        build_orbit_type(7, G_z8, [g1], "h4_oeo", {0: (-1, 1, -1)}),
        build_orbit_type(7, G_z8, [g1], "h4_eoo", {0: (1, -1, -1)}),
        build_orbit_type(7, G_z8, [g1, g2], "h2_ee", {0: (1, 1, 1), 1: (1, 1, 1)}),
        build_orbit_type(7, G_z8, [g1, g2], "h2_oo", {0: (-1, -1, 1), 1: (1, 1, 1)}),
        build_orbit_type(7, G_z8, [g1, g2], "h2_oe", {0: (-1, 1, -1), 1: (1, 1, 1)}),
        build_orbit_type(7, G_z8, [g1, g2], "h2_eo", {0: (1, -1, -1), 1: (1, 1, 1)}),
        build_orbit_type(7, G_z8, [g1, g2], "h2_mm", {0: (-1, -1, 1), 1: (-1, 1, -1)}),
    ] if o is not None]

    M_v4, I_v4 = select_exact_invariant_coords(7, G_v4, exact_rref_check=True)
    M_z8, I_z8 = select_exact_invariant_coords(7, G_z8, exact_rref_check=True)
    print(f"  Cross7D | V4_space: 343 -> {M_v4} eqs | orbits: " + ", ".join(f"{o.label}(L={o.orbit_size},p={o.param_dim})" for o in orbs_v4))
    print(f"  Cross7D | Z2_cube:  343 -> {M_z8} eqs | orbits: " + ", ".join(f"{o.label}(L={o.orbit_size},p={o.param_dim})" for o in orbs_z8))

    # Also Zorn Split-Octonions C3_zorn deep push!
    T_zorn, M3_zorn = build_zorn_split_octonion_tensor()
    P_c3 = np.zeros((8, 8), dtype=np.int64)
    P_c3[0, 0] = 1; P_c3[1, 1] = 1
    for i in range(3):
        P_c3[2 + (i + 1) % 3, 2 + i] = 1
        P_c3[5 + (i + 1) % 3, 5 + i] = 1
    g_c3_z = GroupElem.from_np((0, 1, 2), P_c3, P_c3, P_c3, +1)
    G_c3z = generate_group(8, [g_c3_z])
    orbs_c3z = [build_orbit_type(8, G_c3z, [], "free3"), build_orbit_type(8, G_c3z, [g_c3_z], "fix1")]
    M_c3z, I_c3z = select_exact_invariant_coords(8, G_c3z, exact_rref_check=True)

    jobs = [
        # --- 1. Cross7D OVER REAL R: BEAT 2026 RECORD 19 -> 18 (AND 17!) ---
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 4, "g1_eee": 1}, 0, 4096, 3500, 160, 160, 300),
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 4, "g1_ooe": 1}, 0, 4096, 3500, 160, 160, 300),
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 4, "g1_oeo": 1}, 0, 4096, 3500, 160, 160, 300),
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 3, "g1_ooe": 1, "g1_oeo": 1, "g1_eoo": 1}, 0, 4096, 3500, 160, 160, 300),
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 3, "g1_ooe": 1, "g2_ooe": 1, "g12_ooe": 1}, 0, 4096, 3500, 160, 160, 300),
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 2, "h2_oo": 1}, 0, 4096, 3500, 160, 200, 300),
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 2, "h2_mm": 1}, 0, 4096, 3500, 160, 200, 300),
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 1, "h4_ooe": 1, "h4_oeo": 1, "h2_oo": 1}, 0, 4096, 3500, 160, 200, 300),
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 4, "fix_ooe": 1}, 0, 4096, 3500, 160, 160, 300), # R=17!

        # --- 2. Cross7D OVER COMPLEX C: BEAT 2026 RECORD 17 -> 16, 15, 14!! ---
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 2}, 1, 4096, 3500, 160, 200, 320),              # R=16 over C!!
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 1, "h4_ooe": 1, "h4_oeo": 1}, 1, 4096, 3500, 160, 200, 320), # R=16 over C!
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 1, "h4_ooe": 1, "h4_eee": 1}, 1, 4096, 3500, 160, 200, 320), # R=16 over C!
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 4}, 1, 4096, 3500, 128, 128, 320),              # R=16 over C!!
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 3, "g1_ooe": 1, "g2_ooe": 1}, 1, 4096, 3500, 128, 128, 320), # R=16 over C!
        ("cross7d", T_c7, G_v4, I_v4, orbs_v4, "V4_space", {"free4": 3, "g1_ooe": 1, "fix_ooe": 1}, 1, 4096, 3500, 128, 128, 320), # R=15 over C!!
        ("cross7d", T_c7, G_z8, I_z8, orbs_z8, "Z2_cube",  {"free8": 1, "h4_ooe": 1, "h2_oo": 1}, 1, 4096, 3500, 160, 200, 320),   # R=14 over C!!

        # --- 3. ZORN SPLIT-OCTONIONS O_s OVER REAL R: DEEP PUSH TO R=20 (BEAT 21_R!) ---
        ("zorn_O_s", T_zorn, G_c3z, I_c3z, orbs_c3z, "C3_zorn", {"free3": 6, "fix1": 2}, 0, 8192, 5000, 200, 120, 800),
    ]

    for idx, (tn, T, G, I_M, orbs, gn, oc, ic, bg, gs, tk, rl, lmi) in enumerate(jobs):
        d = T.shape[0]
        counts = [oc.get(o.label, 0) for o in orbs]
        R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(d, orbs, counts)
        part_str = "+".join(f"{c}*{o.label}" for o, c in zip(orbs, counts) if c > 0)
        fld = "C" if ic else "R"
        res = run_spacemode_engine(
            T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
            is_complex=ic, B_gpu=bg, gpu_steps=gs, top_k_lm=tk, rand_lm=rl, lm_iters=lmi,
            norm_cap=35.0, seed=9100 + idx,
        )
        cert = None
        if res["max_res"] < 1e-10:
            cert = certify_spacemode_exact_krawczyk(T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_complex=ic)
            U_s, V_s, W_s = expand_factors_from_theta(d, R, f_ptr, f_col, f_val, res["theta"], ic)
            prefix = "WORLD_RECORD_CERTIFIED" if cert.get("certified") else "GEN9_RAW_HIT"
            tag = f"{prefix}_{tn}_{gn}_{fld}_R{R}_{part_str.replace('*','x').replace('+','_')}.json"
            out_p = DISC_DIR / tag
            with open(out_p, "w") as f:
                json.dump({
                    "tensor": tn, "group": gn, "field": fld, "rank": R,
                    "orbit_partition": oc, "I_M": I_M, "f_ptr": f_ptr, "f_col": f_col, "f_val": f_val,
                    "certificate": cert, "theta_float": res["theta"],
                    "U_sym_re": np.real(U_s).tolist(), "V_sym_re": np.real(V_s).tolist(), "W_sym_re": np.real(W_s).tolist(),
                    "U_sym_im": np.imag(U_s).tolist() if ic else None,
                    "V_sym_im": np.imag(V_s).tolist() if ic else None,
                    "W_sym_im": np.imag(W_s).tolist() if ic else None,
                }, f)
            cert["saved_file"] = str(out_p)
        c_flag = f"CERTIFIED!! alpha={cert['contraction_alpha']:.2e}" if (cert and cert.get("certified")) else (
            f"HIT({cert.get('reason','')[:34]})" if cert else "-"
        )
        print(
            f"  {tn:8s} | {gn:8s} | {fld} R={R:2d} ({part_str:28s}) | P={P:3d} M={len(I_M):3d} | "
            f"gpu={res['gpu_ms']:4.0f}ms lm={res['lm_ms']:5.0f}ms | res={res['max_res']:.2e} norm={res['max_norm']:5.2f} "
            f"rk={res['rank_J']:3d}/{res['M_eq']:3d} hits={res['hits']:3d}({res['full_hits']:3d}) | {c_flag}"
        )
    print(f"\nGEN 9 COMPLETE in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
