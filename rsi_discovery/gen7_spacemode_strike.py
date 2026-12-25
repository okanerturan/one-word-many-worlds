#!/usr/bin/env python3
"""
GEN 7 STRIKE 1: Universal (G_space x G_mode) Apple M5 Metal 4 GPU + 10-Core AMX Blitz!
======================================================================================
Targets standing 2026 world records with AUTOMATIC 100% Zero-Float-Trust Exact Krawczyk Proof:
  1. 7D Cross Product (2026 rec: 19_R, 17_C) -> R = 18, 17 over R & R = 16 over C
  2. sl_3 Lie Bracket (2026 rec: 20_R)       -> R = 19, 18 over R
  3. Octonions O      (2026 rec: 25_R, 21_C; our rec: 24_R) -> R = 23, 22, 21 over R & R = 20 over C
  4. Split-Octonions  (2026 rec: 21_R)       -> R = 20, 19 over R (also implies R_C(O) <= R!)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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


def run_target(
    tname: str,
    gname: str,
    orbit_counts: Dict[str, int],
    is_complex: int = 0,
    B_gpu: int = 4096,
    gpu_steps: int = 3500,
    top_k_lm: int = 128,
    rand_lm: int = 128,
    lm_iters: int = 220,
    seed: int = 7001,
) -> Dict[str, object]:
    T, G, orbs = build_named_group(tname, gname)
    d = T.shape[0]
    M_inv, I_M = select_exact_invariant_coords(d, G, exact_rref_check=(d <= 10))
    counts = [orbit_counts.get(o.label, 0) for o in orbs]
    R, P, f_ptr, f_col, f_val = compile_orbit_partition(d, orbs, counts)
    part_str = "+".join(f"{c}*{o.label}" for o, c in zip(orbs, counts) if c > 0)
    fld = "C" if is_complex else "R"

    res = run_spacemode_engine(
        T, I_M, R, P, f_ptr, f_col, f_val,
        is_complex=is_complex, B_gpu=B_gpu, gpu_steps=gpu_steps,
        top_k_lm=top_k_lm, rand_lm=rand_lm, lm_iters=lm_iters, seed=seed,
    )
    cert = None
    if res["max_res"] < 1e-11:
        cert = certify_spacemode_exact_krawczyk(
            T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_complex=is_complex,
        )
        if cert.get("certified"):
            _, M3, _ = get_symmetric_tensor(tname)
            U_s, V_s, W_s = expand_factors_from_theta(d, R, f_ptr, f_col, f_val, res["theta"], is_complex)
            tag = f"WORLD_RECORD_CERTIFIED_{tname}_{gname}_{fld}_R{R}_{part_str.replace('*','x').replace('+','_')}.json"
            out_p = DISC_DIR / tag
            payload = {
                "tensor": tname, "group": gname, "field": fld, "rank": R,
                "orbit_partition": orbit_counts, "I_M": I_M, "M3_mode3": M3.tolist(),
                "f_ptr": f_ptr, "f_col": f_col, "f_val": f_val,
                "certificate": cert,
                "theta_float": res["theta"],
                "U_sym_re": np.real(U_s).tolist(), "V_sym_re": np.real(V_s).tolist(), "W_sym_re": np.real(W_s).tolist(),
                "U_sym_im": np.imag(U_s).tolist() if is_complex else None,
                "V_sym_im": np.imag(V_s).tolist() if is_complex else None,
                "W_sym_im": np.imag(W_s).tolist() if is_complex else None,
            }
            with open(out_p, "w") as f:
                json.dump(payload, f)
            cert["saved_file"] = str(out_p)

    c_flag = f"CERTIFIED!! alpha={cert['contraction_alpha']:.2e}" if (cert and cert.get("certified")) else (
        f"UNCERT({cert.get('reason','')[:34]})" if cert else "-"
    )
    print(
        f"  {tname:14s} | {gname:13s} | {fld} R={R:2d} ({part_str:24s}) | "
        f"P={P:3d} M={M_inv:3d} | gpu={res['gpu_ms']:5.0f}ms lm={res['lm_ms']:5.0f}ms | "
        f"res={res['max_res']:.2e} norm={res['max_norm']:5.2f} rk={res['rank_J']:3d}/{res['M_eq']:3d} "
        f"hits={res['hits']:3d}({res['full_hits']:3d}) | {c_flag}"
    )
    return {
        "tensor": tname, "group": gname, "field": fld, "rank": R, "partition": part_str,
        "P": P, "M_inv": M_inv, "gpu_ms": res["gpu_ms"], "lm_ms": res["lm_ms"],
        "max_res": res["max_res"], "max_norm": res["max_norm"],
        "rank_J": res["rank_J"], "M_eq": res["M_eq"], "hits": res["hits"], "full_hits": res["full_hits"],
        "certified": bool(cert and cert.get("certified")),
        "cert_summary": {k: v for k, v in cert.items() if k not in ("P0_center_numerators", "active_cols")} if cert else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 144)
    print("GEN 7 STRIKE 1: UNIVERSAL (G_space x G_mode) APPLE M5 METAL 4 GPU + 10-CORE AMX — CHASING WORLD-SHATTERING RECORDS!")
    print("=" * 144)

    jobs: List[Tuple[str, str, Dict[str, int], int, int, int, int, int]] = [
        # --- 1. 7D CROSS PRODUCT: BEAT 2026 RECORD 19 (CERTIFY 18, PUSH 17!) & BEAT 17_C -> 16_C! ---
        ("cross7d", "C3_mode",      {"free3": 6},                         0, 4096, 3000, 128, 128),  # R=18, P=126 > M=119!
        ("cross7d", "C3_mode_x_Z2", {"free6": 3},                         0, 4096, 3000, 128, 256),  # R=18, P=63 > M=59!
        ("cross7d", "C3_mode_x_Z2", {"free6": 2, "z2_pm3": 2},            0, 4096, 3000, 128, 256),  # R=18, P=64 > M=59!
        ("cross7d", "C3_mode_x_Z2", {"free6": 2, "z2_p3": 1, "z2_pm3": 1},0, 4096, 3000, 128, 256),  # R=18, P=62 > M=59!
        ("cross7d", "C3_mode",      {"free3": 5, "fix1": 2},              0, 4096, 3500, 128, 128),  # R=17, P=119 == M=119!
        ("cross7d", "C3_mode_x_Z2", {"free6": 2, "z2_pm3": 1, "c3_2": 1}, 0, 4096, 3500, 128, 256),  # R=17, P=60 > M=59!
        ("cross7d", "C3_mode",      {"free3": 5, "fix1": 1},              1, 4096, 3500, 96,  96),   # R=16 over C!

        # --- 2. sl_3 LIE BRACKET: BEAT 2026 RECORD 20 -> 19, 18! ---
        ("sl3_killing", "S3_mode",        {"free6": 3},                               0, 4096, 3000, 128, 256), # R=18, P=72 > M=56!
        ("sl3_killing", "S3_mode",        {"free6": 2, "c3_2": 3},                    0, 4096, 3000, 128, 256), # R=18, P=72 > M=56!
        ("sl3_killing", "C3_mode_x_Diag", {"free6": 2, "dg_m3": 2, "fix1": 1},        0, 4096, 3000, 128, 256), # R=19
        ("sl3_killing", "C3_mode_x_Diag", {"free6": 3, "fix1": 1},                    0, 4096, 3000, 128, 256), # R=19
        ("sl3_killing", "C3_mode_x_Chev", {"free6": 2, "ch_m3": 2, "fix1": 1},        0, 4096, 3000, 128, 256), # R=19
        ("sl3_killing", "C3_mode_x_Chev", {"free6": 3, "fix1": 1},                    0, 4096, 3000, 128, 256), # R=19
        ("sl3_killing", "S3_mode_x_Diag", {"free12": 1, "dg6_m": 1},                  0, 4096, 3000, 128, 256), # R=18, P=37 > M=31!

        # --- 3. OCTONIONS O: SHATTER OUR OWN 24 -> 23, 22, 21 OVER R AND BEAT 21_C -> 20_C! ---
        ("octonion_conj", "S3_mode",      {"free6": 4},                               0, 4096, 3000, 128, 256), # R=24 pure Z!
        ("octonion_conj", "S3_mode",      {"free6": 3, "tau3_p": 1, "c3_2": 1},       0, 4096, 3500, 128, 256), # R=23, P=89 > M=64!
        ("octonion_conj", "S3_mode",      {"free6": 3, "tau3_m": 1, "c3_2": 1},       0, 4096, 3500, 128, 256), # R=23, P=89 > M=64!
        ("octonion_conj", "S3_mode",      {"free6": 3, "tau3_p": 1, "fix1": 1},       0, 4096, 3500, 128, 256), # R=22, P=82 > M=64!
        ("octonion_conj", "S3_mode",      {"free6": 3, "tau3_m": 1, "fix1": 1},       0, 4096, 3500, 128, 256), # R=22, P=82 > M=64!
        ("octonion_conj", "S3_mode",      {"free6": 3, "tau3_p": 1},                  0, 4096, 3500, 128, 256), # R=21, P=81 > M=64!
        ("octonion_conj", "S3_mode",      {"free6": 3, "c3_2": 1},                    0, 4096, 3500, 128, 256), # R=20, P=80 > M=64!
        ("octonion_conj", "S3_mode_x_Z2", {"free12": 1, "z2_6": 1, "tg_3": 1, "cg_2": 1}, 0, 4096, 3500, 128, 256), # R=23, P=45 > M=36!
        ("octonion_conj", "S3_mode_x_Z2", {"free12": 1, "tau_6": 1, "c3_4": 1},       0, 4096, 3500, 128, 256), # R=22, P=41 > M=36!
        ("octonion_conj", "C3_mode",      {"free3": 7, "fix1": 2},                    0, 4096, 3500, 96,  96),  # R=23, P=184 > M=176!
        ("octonion_conj", "C3_mode_x_Z2", {"free6": 3, "z2_p3": 1, "c3_2": 1},        0, 4096, 3500, 128, 256), # R=23, P=92 > M=88!
        ("octonion_conj", "C3_mode_x_Z2", {"free6": 3, "z2_m3": 1, "c3_2": 1},        0, 4096, 3500, 128, 256), # R=23, P=92 > M=88!
        ("octonion_conj", "V4_space",     {"free4": 5, "g1_2": 1, "fix1": 1},         0, 4096, 3500, 128, 128), # R=23, P=138 > M=128!
        ("octonion_conj", "Z2_cube",      {"free8": 2, "h4_1": 1, "h2_12": 1, "fix1": 1}, 0, 4096, 3500, 128, 256), # R=23, P=69 > M=64!
        ("octonion_conj", "S3_mode",      {"free6": 3, "c3_2": 1},                    1, 4096, 3500, 96,  128), # R=20 over C!! (beats 21!)
        ("octonion_conj", "S3_mode",      {"free6": 3, "fix1": 1},                    1, 4096, 3500, 96,  128), # R=19 over C!!

        # --- 4. SPLIT-OCTONIONS O_s: BEAT 2026 RECORD 21 -> 20, 19 OVER R (AND IMPLIES R_C(O) <= R!) ---
        ("split_oct_Q", "S3_mode",        {"free6": 3, "c3_2": 1},                    0, 4096, 3500, 128, 256), # R=20, P=80 > M=64!
        ("split_oct_Q", "S3_mode",        {"free6": 3, "fix1": 1},                    0, 4096, 3500, 128, 256), # R=19, P=73 > M=64!
    ]

    rows = []
    for idx, (tn, gn, oc, ic, bg, gs, tk, rl) in enumerate(jobs):
        rows.append(run_target(tn, gn, oc, is_complex=ic, B_gpu=bg, gpu_steps=gs, top_k_lm=tk, rand_lm=rl, seed=7100 + idx))

    out_p = ROOT / "gen7_strike1_results.json"
    with open(out_p, "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 2), "rows": rows}, f, indent=2)
    certs = [r for r in rows if r["certified"]]
    print("\n" + "=" * 144)
    print(f"GEN 7 STRIKE 1 COMPLETE in {time.perf_counter() - t0:.1f}s | NEW 100% CERTIFIED WORLD RECORDS: {len(certs)}")
    for c in certs:
        print(f"  *** CERTIFIED: {c['tensor']} | {c['group']} | {c['field']} R={c['rank']} ({c['partition']}) -> {c['cert_summary'].get('saved_file')} ***")
    print("=" * 144)


if __name__ == "__main__":
    main()
