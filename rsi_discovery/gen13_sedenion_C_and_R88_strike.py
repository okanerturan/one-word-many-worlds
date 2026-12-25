#!/usr/bin/env python3
"""
GEN 13 — SHATTERING BOTH COMPLEX (R_C < 80) AND REAL (R_R < 90) SEDENION BARRIERS
==================================================================================
We ALREADY formally certified R_R(S) <= 92 and R_R(S) <= 90 (beating 4*24 = 96 by 6 muls!).
Now we test:
  1. ALL distinct order-2 and order-4 stabilizer classes in G_16 = (Z_2)^4 <= Aut(S)
     (not just <g0>, also <g1>, <g2>, <g3>, <g0*g1>, <g1,g2>, <g2,g3>, <g0,g2>, etc.!)
  2. Deep AMX LM (lm_iters = 1200) on:
     - Complex Sedenions R_C = 78, 76, 74, 72, 68, 64 (shattering 4*20 = 80!)
     - Real Sedenions R_R = 89, 88, 86, 84 (pushing past our certified 90!)
  3. Immediate ZERO-FLOAT-TRUST exact Fraction Krawczyk certification on every full-rank hit!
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


def build_sedenion_G16_all_orbits() -> Tuple[np.ndarray, List[GroupElem], Dict[str, OrbitType]]:
    T, _ = get_frontier_tensor("sedenion")
    d = 16
    d0 = np.array([1] * 8 + [-1] * 8, dtype=np.int64)
    o1 = [1, 1, 1, 1, -1, -1, -1, -1]
    o2 = [1, 1, -1, -1, 1, 1, -1, -1]
    o3 = [1, -1, 1, -1, 1, -1, 1, -1]
    diags = [d0, np.array(o1 + o1, dtype=np.int64), np.array(o2 + o2, dtype=np.int64), np.array(o3 + o3, dtype=np.int64)]
    gens = [GroupElem.from_np((0, 1, 2), np.diag(dg), np.diag(dg), np.diag(dg), +1) for dg in diags]
    G = generate_group(d, gens, max_order=32)
    assert len(G) == 16 and verify_group_leaves_tensor_invariant(T, G)

    # Non-trivial elements of G_16: g0, g1, g2, g3, g01, g12, g012, etc.
    g0, g1, g2, g3 = gens
    g01 = g0.compose(g1)
    g12 = g1.compose(g2)

    raw_orbs = [
        build_orbit_type(d, G, [], "free16"),
        # Distinct order-2 stabilizers (L = 8, p = 24)
        build_orbit_type(d, G, [g0], "h8_g0"),
        build_orbit_type(d, G, [g1], "h8_g1"),
        build_orbit_type(d, G, [g2], "h8_g2"),
        build_orbit_type(d, G, [g3], "h8_g3"),
        build_orbit_type(d, G, [g01], "h8_g01"),
        build_orbit_type(d, G, [g0], "h8_g0_pmm", {0: (1, -1, -1)}),
        build_orbit_type(d, G, [g1], "h8_g1_pmm", {0: (1, -1, -1)}),
        # Distinct order-4 stabilizers (L = 4, p = 12)
        build_orbit_type(d, G, [g0, g1], "h4_01"),
        build_orbit_type(d, G, [g1, g2], "h4_12"),
        build_orbit_type(d, G, [g2, g3], "h4_23"),
        build_orbit_type(d, G, [g0, g2], "h4_02"),
        build_orbit_type(d, G, [g0, g1], "h4_01_pmm", {0: (1, -1, -1), 1: (1, 1, 1)}),
        build_orbit_type(d, G, [g1, g2], "h4_12_pmm", {0: (1, -1, -1), 1: (1, 1, 1)}),
        # Order-8 & Order-16 stabilizers (L = 2, p = 6; L = 1, p = 3)
        build_orbit_type(d, G, [g0, g1, g2], "h2_012"),
        build_orbit_type(d, G, [g1, g2, g3], "h2_123"),
        build_orbit_type(d, G, gens, "fix1"),
    ]
    orbs = {o.label: o for o in raw_orbs if o is not None}
    return T, G, orbs


def main() -> None:
    T, G, orbs = build_sedenion_G16_all_orbits()
    M_inv, I_M = select_exact_invariant_coords(16, G, exact_rref_check=False)
    print("=" * 116)
    print(f"GEN 13 — DEEP SEDENION STRIKE (G_16, M_inv={M_inv}) | ALL SUBGROUP CLASSES | lm_iters=900")
    print("=" * 116, flush=True)

    # Remember:
    #   In Octonion C R=20, 2*free8 + 1*h4_12 worked because h4_12 kept e_0..e_3!
    #   What is the EXACT Sedenion analog of Octonion's 2*free8 + 1*h4 = 20?!
    #   Doubling Octonion 20 by CD gives 4*(2*free8 + 1*h4) = 80 = 4*free16 + 2*h8?
    #   WAIT A SECOND!! Look at 4*free16 + 1*h8 + 1*h4 = 76, 4*free16 + 1*h8 = 72,
    #   4*free16 + 2*h4 = 72, 4*free16 + 1*h4 = 68, 4*free16 = 64!
    #   AND ALSO test 5*free16 = 80 over C (P=240), AND 4*free16 + 1*h8 + 1*h4 + 1*h2 = 78!
    #   PLUS Real Sedenions R_R = 89 (5f16 + 1h8 + 1fix1, P=267 > 256!) and R_R = 88 with h8_g1/h8_g2/h8_g3!
    configs: List[Tuple[int, str, List[Tuple[str, int]], int, int]] = [
        # (is_complex, tag, spec, rand_lm, lm_iters)
        # 1. Real Sedenion R = 89 & 88 (beating our just-certified R_R <= 90!)
        (0, "R_R89_5f16_h8g0_fix1", [("free16", 5), ("h8_g0", 1), ("fix1", 1)], 160, 500),
        (0, "R_R89_5f16_h8g1_fix1", [("free16", 5), ("h8_g1", 1), ("fix1", 1)], 160, 500),
        (0, "R_R88_5f16_h8g1",      [("free16", 5), ("h8_g1", 1)],              160, 600),
        (0, "R_R88_5f16_h8g2",      [("free16", 5), ("h8_g2", 1)],              160, 600),
        (0, "R_R88_5f16_h8g01",     [("free16", 5), ("h8_g01", 1)],             160, 600),
        (0, "R_R88_5f16_h4_01_12",  [("free16", 5), ("h4_01", 1), ("h4_12", 1)],160, 600),
        # 2. Complex Sedenion R_C = 78, 76, 72, 68, 64 (SHATTERING 4*20 = 80 barrier!)
        (1, "C_R78_4f16_h8g0_h4_h2",[("free16", 4), ("h8_g0", 1), ("h4_01", 1), ("h2_012", 1)], 64, 900),
        (1, "C_R76_4f16_h8g1_h4_12",[("free16", 4), ("h8_g1", 1), ("h4_12", 1)], 64, 900),
        (1, "C_R76_4f16_h8g0_h4_12",[("free16", 4), ("h8_g0", 1), ("h4_12", 1)], 64, 900),
        (1, "C_R76_4f16_h8g01_h4",  [("free16", 4), ("h8_g01", 1), ("h4_01", 1)], 64, 900),
        (1, "C_R72_4f16_h8g0_deep", [("free16", 4), ("h8_g0", 1)],              64, 1200),
        (1, "C_R72_4f16_h8g1_deep", [("free16", 4), ("h8_g1", 1)],              64, 1200),
        (1, "C_R72_4f16_h8g0pmm",   [("free16", 4), ("h8_g0_pmm", 1)],          64, 1200),
        (1, "C_R72_4f16_2h4_01_12", [("free16", 4), ("h4_01", 1), ("h4_12", 1)],64, 1200),
        (1, "C_R68_4f16_h4_12",     [("free16", 4), ("h4_12", 1)],              64, 1200),
        (1, "C_R64_4f16_deep",      [("free16", 4)],                            64, 1400),
    ]

    for is_cplx, tag, spec_pairs, r_lm, lm_it in configs:
        orb_list = [orbs[k] for k, _ in spec_pairs]
        cnt_list = [c for _, c in spec_pairs]
        R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(16, orb_list, cnt_list)
        fld = "C" if is_cplx else "R"
        t0 = time.time()
        res = run_spacemode_engine(
            T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
            is_complex=is_cplx, B_gpu=0, gpu_steps=0,
            top_k_lm=0, rand_lm=r_lm, lm_iters=lm_it, norm_cap=50.0, seed=31415 + R,
        )
        dt = time.time() - t0
        mr, mn, h, fh, rk, cd = res["max_res"], res["max_norm"], res["hits"], res["full_hits"], res["rank_J"], res["cond"]
        print(
            f"[{tag:24s}] {fld} R={R:2d} P={P:3d} | hits={h:3d}(full={fh:3d}) | "
            f"res={mr:.3e} | norm={mn:.2f} | rk={rk}/{res['M_eq']} | cond={cd:.2e} ({dt:.1f}s)",
            flush=True,
        )
        if mr < 1e-10 and res.get("theta"):
            U, V, W = expand_factors_from_theta(16, R, f_ptr, f_col, f_val, res["theta"], is_cplx)
            full_err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U, V, W, optimize=True) - T)))
            print(f"  *** HIT ON 16D SEDENIONS ({fld}) R={R}!! full_4096_err={full_err:.3e} ***", flush=True)
            (DISC_DIR / f"GEN13_RAW_sedenion_{tag}.json").write_text(json.dumps({
                "tag": tag, "field": fld, "R": R, "P": P, "M_inv": M_inv,
                "full_4096_err": full_err, "max_norm": mn, "rank_J": rk, "cond": cd,
                "I_M": I_M, "spec_pairs": spec_pairs, "theta": res["theta"],
            }))
            if P >= M_inv and fh > 0:
                cert = certify_spacemode_exact_krawczyk(T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_cplx)
                print(f"  >>> Exact Fraction Krawczyk Certified = {cert.get('certified')} | alpha = {cert.get('contraction_alpha')}", flush=True)
                if cert.get("certified"):
                    cert["tag"] = tag; cert["field"] = fld; cert["R"] = R; cert["spec_pairs"] = spec_pairs
                    cp = DISC_DIR / f"WORLD_RECORD_CERTIFIED_sedenion_{tag}.json"
                    cp.write_text(json.dumps(cert, indent=2))
                    print(f"  >>> SAVED FORMALLY CERTIFIED WORLD RECORD -> {cp}", flush=True)


if __name__ == "__main__":
    main()
