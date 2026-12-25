#!/usr/bin/env python3
"""
GEN 15B — SEDENION COMPLEX RANK < 80 VIA TWISTED h4_01_{ppp, pmm, mpm, mmp} ANATOMY!
====================================================================================
We just proved that Cayley-Dickson doubling of our exact R_C(O)<=20 decomposition
has the EXACT G_16 orbit anatomy:
    80 = 4*free16 + h4_01_ppp + h4_01_pmm + h4_01_mpm + h4_01_mmp  (4 twisted h4's!)
Now we test replacing those 4 twisted h4_01's with 3 twisted h4_01's (R=76!),
or 2 twisted h4_01's (R=72!), or 1*h8 + 1*h4 (R=76!), AND ALSO test G_8 = (Z_2)^3
(where R=76 has P=456 -> only 56 eqs overdetermined vs 512!)!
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
    select_exact_invariant_coords,
    verify_group_leaves_tensor_invariant,
)
from rsi_discovery.tensors import get_frontier_tensor

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def main() -> None:
    T, _ = get_frontier_tensor("sedenion")
    d = 16
    d0 = np.array([1] * 8 + [-1] * 8, dtype=np.int64)
    o1 = [1, 1, 1, 1, -1, -1, -1, -1]
    o2 = [1, 1, -1, -1, 1, 1, -1, -1]
    o3 = [1, -1, 1, -1, 1, -1, 1, -1]
    diags = [d0, np.array(o1 + o1, dtype=np.int64), np.array(o2 + o2, dtype=np.int64), np.array(o3 + o3, dtype=np.int64)]
    g0, g1, g2, g3 = [GroupElem.from_np((0, 1, 2), np.diag(dg), np.diag(dg), np.diag(dg), +1) for dg in diags]
    G = generate_group(d, [g0, g1, g2, g3], max_order=32)
    assert len(G) == 16 and verify_group_leaves_tensor_invariant(T, G)
    M_inv, I_M = select_exact_invariant_coords(d, G, exact_rref_check=False)

    # All 4 twisted h4_01 orbits (fixing g1=+1 on all 3 modes, with all 4 V_4 signs on g0!)
    # PLUS all 4 twisted h4_02 and h4_03 orbits!
    raw_orbs = [
        build_orbit_type(d, G, [], "free16"),
        build_orbit_type(d, G, [g0, g1], "h4_01_ppp", {0: (1, 1, 1), 1: (1, 1, 1)}),
        build_orbit_type(d, G, [g0, g1], "h4_01_pmm", {0: (1, -1, -1), 1: (1, 1, 1)}),
        build_orbit_type(d, G, [g0, g1], "h4_01_mpm", {0: (-1, 1, -1), 1: (1, 1, 1)}),
        build_orbit_type(d, G, [g0, g1], "h4_01_mmp", {0: (-1, -1, 1), 1: (1, 1, 1)}),
        build_orbit_type(d, G, [g0], "h8_0_ppp", {0: (1, 1, 1)}),
        build_orbit_type(d, G, [g0], "h8_0_pmm", {0: (1, -1, -1)}),
        build_orbit_type(d, G, [g0], "h8_0_mpm", {0: (-1, 1, -1)}),
        build_orbit_type(d, G, [g0], "h8_0_mmp", {0: (-1, -1, 1)}),
        build_orbit_type(d, G, [g1], "h8_1_ppp", {0: (1, 1, 1)}),
        build_orbit_type(d, G, [g1], "h8_1_pmm", {0: (1, -1, -1)}),
    ]
    orbs = {o.label: o for o in raw_orbs if o is not None}

    # Sanity check FIRST: confirm 4*free16 + 4 twisted h4_01 = 80 HITS 1e-15!
    # THEN drop 1 twisted h4 -> 76, drop 2 -> 72, AND test 3*free16 + 4 twisted h8 -> 80 / 3*free16 + 3*h8 + 1*h4 -> 76!
    configs = [
        ("C_R80_4f16_4th4_sanity", [("free16", 4), ("h4_01_ppp", 1), ("h4_01_pmm", 1), ("h4_01_mpm", 1), ("h4_01_mmp", 1)], 40, 800),
        ("C_R76_4f16_3th4_a",      [("free16", 4), ("h4_01_ppp", 1), ("h4_01_pmm", 1), ("h4_01_mpm", 1)], 64, 1200),
        ("C_R76_4f16_3th4_b",      [("free16", 4), ("h4_01_pmm", 1), ("h4_01_mpm", 1), ("h4_01_mmp", 1)], 64, 1200),
        ("C_R72_4f16_2th4_a",      [("free16", 4), ("h4_01_ppp", 1), ("h4_01_mmp", 1)], 64, 1200),
        ("C_R72_4f16_2th4_b",      [("free16", 4), ("h4_01_pmm", 1), ("h4_01_mpm", 1)], 64, 1200),
        ("C_R76_3f16_3h8t_1h4",    [("free16", 3), ("h8_0_ppp", 1), ("h8_0_pmm", 1), ("h8_0_mpm", 1), ("h4_01_mmp", 1)], 64, 1200),
        ("C_R72_3f16_2h8t_2h4t",   [("free16", 3), ("h8_0_ppp", 1), ("h8_0_mmp", 1), ("h4_01_pmm", 1), ("h4_01_mpm", 1)], 64, 1200),
        ("C_R72_2f16_4h8t_2h4t",   [("free16", 2), ("h8_0_ppp", 1), ("h8_0_pmm", 1), ("h8_0_mpm", 1), ("h8_0_mmp", 1), ("h4_01_ppp", 1), ("h4_01_mmp", 1)], 64, 1200),
        ("C_R76_4f16_h8_1p_h4_01", [("free16", 4), ("h8_1_ppp", 1), ("h4_01_mmp", 1)], 64, 1200),
    ]
    print("=" * 116)
    print("GEN 15B — SEDENION COMPLEX RANK < 80 VIA EXACT TWISTED h4_01 / h8_0 CD-ANATOMY!")
    print("=" * 116, flush=True)
    for tag, spec_pairs, r_lm, lm_it in configs:
        orb_list = [orbs[k] for k, _ in spec_pairs]
        cnt_list = [c for _, c in spec_pairs]
        R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(16, orb_list, cnt_list)
        t0 = time.time()
        res = run_spacemode_engine(
            T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
            is_complex=1, B_gpu=0, gpu_steps=0,
            top_k_lm=0, rand_lm=r_lm, lm_iters=lm_it, norm_cap=40.0, seed=54321 + R,
        )
        dt = time.time() - t0
        mr, mn, h, fh, rk, cd = res["max_res"], res["max_norm"], res["hits"], res["full_hits"], res["rank_J"], res["cond"]
        print(
            f"[{tag:24s}] C R={R:2d} P={P:3d} | hits={h:3d}(full={fh:3d}) | "
            f"res={mr:.3e} | norm={mn:.2f} | rk={rk}/{res['M_eq']} | {dt:.1f}s",
            flush=True,
        )
        if mr < 1e-10 and res.get("theta"):
            U, V, W = expand_factors_from_theta(16, R, f_ptr, f_col, f_val, res["theta"], 1)
            full_err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W, optimize=True) - T)))
            print(f"  *** BREAKTHROUGH HIT ON COMPLEX SEDENIONS R_C(S) <= {R}!! full_4096_err={full_err:.3e} ***", flush=True)
            (DISC_DIR / f"GEN15B_HIT_{tag}.json").write_text(json.dumps({
                "tag": tag, "field": "C", "R": R, "P": P, "M_inv": M_inv,
                "full_4096_err": full_err, "max_norm": mn, "rank_J": rk, "cond": cd,
                "I_M": I_M, "spec_pairs": spec_pairs, "theta": res["theta"],
            }))


if __name__ == "__main__":
    main()
