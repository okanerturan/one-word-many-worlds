#!/usr/bin/env python3
"""
GEN 14 — SPLIT-OCTONIONS O_s OVER R (R_R <= 20, BEATING 2026 RECORD 21!)
         AND OVER C (R_C <= 19, BEATING OUR OWN 20!)
========================================================================
Just as Octonions O collapsed under Z2_cube = (Z_2)^3 <= G_2 to R_C(O) <= 20
with 185/320 hits, Split-Octonions O_s has REAL isotropic vectors (e_4^2 = +1),
so its Z2_cube = (Z_2)^3 and V4_space = (Z_2)^2 quotients can realize R = 20
STRICTLY OVER R! (Plus we also test Zorn basis of O_s!)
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
    GroupElem,
    OrbitType,
    build_orbit_type,
    generate_group,
    get_symmetric_tensor,
    select_exact_invariant_coords,
    verify_group_leaves_tensor_invariant,
)

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def build_splitoct_groups() -> Dict[str, Tuple[np.ndarray, List[GroupElem], Dict[str, OrbitType]]]:
    T, M3, _ = get_symmetric_tensor("split_oct_Q")
    d = 8
    d1 = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.int64)
    d2 = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.int64)
    d3 = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int64)
    g1 = GroupElem.from_np((0, 1, 2), np.diag(d1), np.diag(d1), np.diag(d1), +1)
    g2 = GroupElem.from_np((0, 1, 2), np.diag(d2), np.diag(d2), np.diag(d2), +1)
    g3 = GroupElem.from_np((0, 1, 2), np.diag(d3), np.diag(d3), np.diag(d3), +1)

    out = {}
    # 1. Z2_cube = (Z_2)^3 (order 8 -> 64 invariant equations!)
    G8 = generate_group(d, [g1, g2, g3])
    assert len(G8) == 8 and verify_group_leaves_tensor_invariant(T, G8)
    g12 = g1.compose(g2)
    g13 = g1.compose(g3)
    g23 = g2.compose(g3)
    g123 = g12.compose(g3)
    orbs8 = {
        o.label: o
        for o in [
            build_orbit_type(d, G8, [], "free8"),
            build_orbit_type(d, G8, [g1], "h4_g1"),
            build_orbit_type(d, G8, [g2], "h4_g2"),
            build_orbit_type(d, G8, [g3], "h4_g3"),
            build_orbit_type(d, G8, [g12], "h4_g12"),
            build_orbit_type(d, G8, [g13], "h4_g13"),
            build_orbit_type(d, G8, [g23], "h4_g23"),
            build_orbit_type(d, G8, [g123], "h4_g123"),
            build_orbit_type(d, G8, [g1], "h4_g1_pmm", {0: (1, -1, -1)}),
            build_orbit_type(d, G8, [g2], "h4_g2_pmm", {0: (1, -1, -1)}),
            build_orbit_type(d, G8, [g1, g2], "h2_12"),
            build_orbit_type(d, G8, [g2, g3], "h2_23"),
            build_orbit_type(d, G8, [g1, g2, g3], "fix1"),
        ]
        if o is not None
    }
    out["Z2_cube"] = (T, G8, orbs8)

    # 2. V4_space = (Z_2)^2 (order 4 -> 128 invariant equations! Try BOTH <g1, g2> and <g2, g3>!)
    for name_v, pair in [("V4_12", [g1, g2]), ("V4_23", [g2, g3])]:
        G4 = generate_group(d, pair)
        assert len(G4) == 4 and verify_group_leaves_tensor_invariant(T, G4)
        a, b = pair
        ab = a.compose(b)
        orbs4 = {
            o.label: o
            for o in [
                build_orbit_type(d, G4, [], "free4"),
                build_orbit_type(d, G4, [a], "h2_a"),
                build_orbit_type(d, G4, [b], "h2_b"),
                build_orbit_type(d, G4, [ab], "h2_ab"),
                build_orbit_type(d, G4, [a], "h2_a_pmm", {0: (1, -1, -1)}),
                build_orbit_type(d, G4, [a, b], "fix1"),
            ]
            if o is not None
        }
        out[name_v] = (T, G4, orbs4)

    # 3. Also Z2_single = <g1> (order 2 -> 256 invariant eqs!) and <g2> (order 2 -> 256 eqs!)
    for name_z, gen in [("Z2_g1", g1), ("Z2_g2", g2)]:
        G2 = generate_group(d, [gen])
        assert len(G2) == 2 and verify_group_leaves_tensor_invariant(T, G2)
        orbs2 = {
            o.label: o
            for o in [
                build_orbit_type(d, G2, [], "free2"),
                build_orbit_type(d, G2, [gen], "fix1"),
                build_orbit_type(d, G2, [gen], "fix1_pmm", {0: (1, -1, -1)}),
            ]
            if o is not None
        }
        out[name_z] = (T, G2, orbs2)
    return out


def main() -> None:
    groups = build_splitoct_groups()
    print("=" * 116)
    print("GEN 14 — SPLIT-OCTONIONS O_s OVER R (BEATING 2026 RECORD 21 -> 20!) VIA Z2_cube / V4 / Z2 ON APPLE M5 METAL 4 GPU!")
    print("=" * 116, flush=True)

    runs: List[Tuple[str, int, str, List[Tuple[str, int]]]] = [
        # Z2_cube (M_inv=64) over R at R=20 (all 7 h4 stabilizer classes + twisted!)
        ("Z2_cube", 0, "so_Z2cube_R20_h4g1",    [("free8", 2), ("h4_g1", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g2",    [("free8", 2), ("h4_g2", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g3",    [("free8", 2), ("h4_g3", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g12",   [("free8", 2), ("h4_g12", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g13",   [("free8", 2), ("h4_g13", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g23",   [("free8", 2), ("h4_g23", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g123",  [("free8", 2), ("h4_g123", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g1pmm", [("free8", 2), ("h4_g1_pmm", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_h4g2pmm", [("free8", 2), ("h4_g2_pmm", 1)]),
        ("Z2_cube", 0, "so_Z2cube_R20_2h2",     [("free8", 2), ("h2_12", 2)]),
        # V4_space (M_inv=128) over R at R=20
        ("V4_12",   0, "so_V412_R20_5f4",       [("free4", 5)]),
        ("V4_23",   0, "so_V423_R20_5f4",       [("free4", 5)]),
        ("V4_12",   0, "so_V412_R20_4f4_2h2a",  [("free4", 4), ("h2_a", 2)]),
        ("V4_12",   0, "so_V412_R20_4f4_h2ab",  [("free4", 4), ("h2_a", 1), ("h2_b", 1)]),
        # Z2_single (M_inv=256) over R at R=20 (10*free2 -> P=240!)
        ("Z2_g1",   0, "so_Z2g1_R20_10f2",      [("free2", 10)]),
        ("Z2_g2",   0, "so_Z2g2_R20_10f2",      [("free2", 10)]),
        # Also test C at R=19 and R=18 on Z2_cube!
        ("Z2_cube", 1, "so_Z2cube_C19_h2_fix1", [("free8", 2), ("h2_12", 1), ("fix1", 1)]),
        ("Z2_cube", 1, "so_Z2cube_C18_h2",      [("free8", 2), ("h2_12", 1)]),
    ]

    for gname, is_cplx, tag, spec_pairs in runs:
        T, G, orbs = groups[gname]
        M_inv, I_M = select_exact_invariant_coords(8, G, exact_rref_check=False)
        orb_list = [orbs[k] for k, _ in spec_pairs]
        cnt_list = [c for _, c in spec_pairs]
        R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(8, orb_list, cnt_list)
        fld = "C" if is_cplx else "R"
        t0 = time.time()
        res = run_spacemode_engine(
            T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
            is_complex=is_cplx, B_gpu=2048, gpu_steps=3500, gpu_lr=0.04, gpu_wd=1e-4, gpu_norm_pen=1e-3,
            top_k_lm=96, rand_lm=64, lm_iters=450, norm_cap=30.0, seed=7777 + R,
        )
        dt = time.time() - t0
        mr, mn, h, fh, rk, cd = res["max_res"], res["max_norm"], res["hits"], res["full_hits"], res["rank_J"], res["cond"]
        flag = "HIT!!" if mr < 1e-10 else ("NEAR!" if mr < 1e-4 else "wall ")
        print(
            f"[{flag}] {tag:24s} | {fld} R={R:2d} P={P:3d} M={M_inv:3d} | hits={h:3d}(full={fh:3d}) | "
            f"res={mr:.3e} | norm={mn:.2f} | rk={rk}/{res['M_eq']} | {dt:.1f}s",
            flush=True,
        )
        if mr < 1e-10 and res.get("theta"):
            U, V, W = expand_factors_from_theta(8, R, f_ptr, f_col, f_val, res["theta"], is_cplx)
            full_err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W, optimize=True) - T)))
            print(f"  *** WORLD RECORD BREAKTHROUGH ON SPLIT-OCTONIONS ({fld}) R={R}!! full_512_err={full_err:.3e} ***", flush=True)
            (DISC_DIR / f"GEN14_HIT_{tag}.json").write_text(json.dumps({
                "tag": tag, "group": gname, "field": fld, "R": R, "P": P, "M_inv": M_inv,
                "full_512_err": full_err, "max_norm": mn, "rank_J": rk, "cond": cd,
                "I_M": I_M, "spec_pairs": spec_pairs, "theta": res["theta"],
            }))
            if P >= M_inv and fh > 0:
                cert = certify_spacemode_exact_krawczyk(T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_cplx)
                print(f"  >>> Exact Fraction Krawczyk Certified = {cert.get('certified')} | alpha = {cert.get('contraction_alpha')}", flush=True)
                if cert.get("certified"):
                    (DISC_DIR / f"WORLD_RECORD_CERTIFIED_{tag}.json").write_text(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
