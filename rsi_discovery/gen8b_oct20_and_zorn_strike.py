#!/usr/bin/env python3
"""
GEN 8B: BREAKING THE 2026 COMPLEX-OCTONION & SPLIT-OCTONION BARRIER (21 -> 20, 19, 18!)
========================================================================================
In Gen 8, `octonion_conj | V4_space | C R=20 (5*free4)` hit 132 TIMES at 1.10e-15 with
unit norm 1.03 (and ALL 60 factors are isotropic zero-divisors Q(u)=Q(v)=Q(w)=0)!

NOW WE TEST:
  1. Zorn Split-Octonions O_s (exact real split-signature V4_space!) over R at R = 20, 19, 18!
     (Remember: any real rank-R decomposition of Zorn Split-Octonions O_s beats BOTH
      R_R(O_s) <= 21 AND R_C(O) <= 21 simultaneously!)
  2. Complex Octonions O over C under V4_space & Z2_cube & C3_mode at R = 20, 19, 18!
  3. Can we get a FULL-RANK Krawczyk-certified hit OR exact rational/Gaussian-integer proof?!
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
    build_named_group,
    build_orbit_type,
    generate_group,
    select_exact_invariant_coords,
    verify_group_leaves_tensor_invariant,
)

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "discoveries"


def build_zorn_split_octonion_tensor() -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact 8D Zorn Vector-Matrix Split-Octonion Algebra O_s over Z:
      Basis: 0=alpha, 1=beta, 2=a1, 3=a2, 4=a3, 5=b1, 6=b2, 7=b3
      [ alpha  a ] [ gamma  c ] = [ alpha*gamma + a.d   alpha*c + delta*a - b x d ]
      [ b   beta ] [ d  delta ]   [ gamma*b + beta*d + a x c   b.c + beta*delta   ]
    With trace-form M3 raising mode 3: Tr(X Y Z) where Tr([al a; b be][ga c; d de]) = al*ga + be*de + a.d + b.c!
    Verify exact invariance under:
      - V4_zorn: g1 = diag(1,1, 1,-1,-1, 1,-1,-1), g2 = diag(1,1, -1,1,-1, -1,1,-1) (REAL split-signature V4!)
      - C3_zorn: cyclic shift of (a1,a2,a3) and (b1,b2,b3)!
      - C3_mode: cyclic trace Tr(XYZ) = Tr(YZX)!
    """
    T = np.zeros((8, 8, 8), dtype=np.int64)
    # 0=al, 1=be, 2,3,4=a0,a1,a2, 5,6,7=b0,b1,b2
    # Out 0 (alpha): al*ga + a.d
    T[0, 0, 0] = 1
    for i in range(3):
        T[2 + i, 5 + i, 0] = 1
    # Out 1 (beta): b.c + be*de
    T[1, 1, 1] = 1
    for i in range(3):
        T[5 + i, 2 + i, 1] = 1
    # Out 2+k (a_k): al*c_k + a_k*de - (b x d)_k
    for k in range(3):
        T[0, 2 + k, 2 + k] = 1
        T[2 + k, 1, 2 + k] = 1
        i, j = (k + 1) % 3, (k + 2) % 3
        T[5 + i, 5 + j, 2 + k] = -1
        T[5 + j, 5 + i, 2 + k] = +1
    # Out 5+k (b_k): b_k*ga + be*d_k + (a x c)_k
    for k in range(3):
        T[5 + k, 0, 5 + k] = 1
        T[1, 5 + k, 5 + k] = 1
        i, j = (k + 1) % 3, (k + 2) % 3
        T[2 + i, 2 + j, 5 + k] = +1
        T[2 + j, 2 + i, 5 + k] = -1

    # Verify exact composition quadratic form Q(x) = al*be - a.b: Q(x*y) == Q(x)*Q(y)!
    rng = np.random.default_rng(99)
    for _ in range(10):
        x, y = rng.standard_normal(8), rng.standard_normal(8)
        xy = np.einsum("ijk,i,j->k", T, x, y)
        qx = x[0]*x[1] - np.dot(x[2:5], x[5:8])
        qy = y[0]*y[1] - np.dot(y[2:5], y[5:8])
        qxy = xy[0]*xy[1] - np.dot(xy[2:5], xy[5:8])
        assert abs(qxy - qx * qy) < 1e-10, "Zorn quadratic form failed!"

    # Frobenius trace form M3: B(x, y) = x0*y0 + x1*y1 + x2*y5 + x3*y6 + x4*y7 + x5*y2 + x6*y3 + x7*y4
    M3 = np.zeros((8, 8), dtype=np.int64)
    M3[0, 0] = 1; M3[1, 1] = 1
    for i in range(3):
        M3[2 + i, 5 + i] = 1
        M3[5 + i, 2 + i] = 1
    T_tr = np.einsum("ijk,kl->ijl", T, M3)
    assert np.array_equal(T_tr, T_tr.transpose(1, 2, 0)), "Zorn T_tr not C3_mode cyclic!"
    return T_tr, M3


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 150)
    print("GEN 8B: BREAKING 2026 SPLIT-OCTONION (R_R <= 21) & COMPLEX-OCTONION (R_C <= 21) WORLD RECORDS!")
    print("=" * 150)

    T_zorn, M3_zorn = build_zorn_split_octonion_tensor()
    I8 = np.eye(8, dtype=np.int64)
    g1_z = GroupElem.from_np((0, 1, 2), np.diag([1,1, 1,-1,-1, 1,-1,-1]), np.diag([1,1, 1,-1,-1, 1,-1,-1]), np.diag([1,1, 1,-1,-1, 1,-1,-1]), +1)
    g2_z = GroupElem.from_np((0, 1, 2), np.diag([1,1, -1,1,-1, -1,1,-1]), np.diag([1,1, -1,1,-1, -1,1,-1]), np.diag([1,1, -1,1,-1, -1,1,-1]), +1)
    c3_m = GroupElem.from_np((1, 2, 0), I8, I8, I8, +1)
    # Cyclic permutation of (a0,a1,a2) and (b0,b1,b2)!
    P_c3 = np.zeros((8, 8), dtype=np.int64)
    P_c3[0, 0] = 1; P_c3[1, 1] = 1
    for i in range(3):
        P_c3[2 + (i + 1) % 3, 2 + i] = 1
        P_c3[5 + (i + 1) % 3, 5 + i] = 1
    g_c3_z = GroupElem.from_np((0, 1, 2), P_c3, P_c3, P_c3, +1)

    G_v4z = generate_group(8, [g1_z, g2_z])
    assert verify_group_leaves_tensor_invariant(T_zorn, G_v4z)
    G_c3z = generate_group(8, [g_c3_z])
    assert verify_group_leaves_tensor_invariant(T_zorn, G_c3z)
    G_c3m = generate_group(8, [c3_m])
    assert verify_group_leaves_tensor_invariant(T_zorn, G_c3m)
    G_a4z = generate_group(8, [g1_z, g2_z, g_c3_z])
    assert verify_group_leaves_tensor_invariant(T_zorn, G_a4z)

    orbs_v4z = [o for o in [
        build_orbit_type(8, G_v4z, [], "free4"),
        build_orbit_type(8, G_v4z, [g1_z], "g1_eee", {0: (1, 1, 1)}),
        build_orbit_type(8, G_v4z, [g1_z], "g1_ooe", {0: (-1, -1, 1)}),
        build_orbit_type(8, G_v4z, [g2_z], "g2_ooe", {0: (-1, -1, 1)}),
        build_orbit_type(8, G_v4z, [g1_z, g2_z], "fix_eee", {0: (1, 1, 1), 1: (1, 1, 1)}),
    ] if o is not None]
    orbs_c3z = [o for o in [
        build_orbit_type(8, G_c3z, [], "free3"),
        build_orbit_type(8, G_c3z, [g_c3_z], "fix1"),
    ] if o is not None]
    orbs_c3m = [o for o in [
        build_orbit_type(8, G_c3m, [], "free3"),
        build_orbit_type(8, G_c3m, [c3_m], "fix1"),
    ] if o is not None]

    # Also load Octonion V4_space & Z2_cube for C push (R = 20, 19, 18!)
    T_oct, G_oct_v4, orbs_oct_v4 = build_named_group("octonion_conj", "V4_space")
    _, G_oct_z8, orbs_oct_z8 = build_named_group("octonion_conj", "Z2_cube")

    configs = [
        # 1. ZORN SPLIT-OCTONIONS OVER REAL R (beats BOTH R_R(O_s) <= 21 AND R_C(O) <= 21!!)
        ("zorn_O_s", T_zorn, M3_zorn, G_v4z, orbs_v4z, "V4_zorn", {"free4": 5}, 0),                                   # R=20 over R!!
        ("zorn_O_s", T_zorn, M3_zorn, G_v4z, orbs_v4z, "V4_zorn", {"free4": 4, "g1_eee": 1, "fix_eee": 1}, 0),        # R=19 over R!!
        ("zorn_O_s", T_zorn, M3_zorn, G_v4z, orbs_v4z, "V4_zorn", {"free4": 4, "g1_ooe": 1, "fix_eee": 1}, 0),        # R=19 over R!!
        ("zorn_O_s", T_zorn, M3_zorn, G_v4z, orbs_v4z, "V4_zorn", {"free4": 4, "g1_ooe": 1}, 0),                      # R=18 over R!!
        ("zorn_O_s", T_zorn, M3_zorn, G_c3z, orbs_c3z, "C3_zorn", {"free3": 6, "fix1": 2}, 0),                        # R=20 over R!
        ("zorn_O_s", T_zorn, M3_zorn, G_c3z, orbs_c3z, "C3_zorn", {"free3": 6, "fix1": 1}, 0),                        # R=19 over R!
        ("zorn_O_s", T_zorn, M3_zorn, G_c3z, orbs_c3z, "C3_zorn", {"free3": 6}, 0),                                   # R=18 over R!
        ("zorn_O_s", T_zorn, M3_zorn, G_c3m, orbs_c3m, "C3_mode", {"free3": 6, "fix1": 2}, 0),                        # R=20 over R!
        # 2. COMPLEX OCTONIONS O OVER C AT R = 20, 19, 18!
        ("octonion_conj", T_oct, np.diag([1,-1,-1,-1,-1,-1,-1,-1]), G_oct_z8, orbs_oct_z8, "Z2_cube", {"free8": 2, "h4_1": 1}, 1), # R=20 over C!
        ("octonion_conj", T_oct, np.diag([1,-1,-1,-1,-1,-1,-1,-1]), G_oct_v4, orbs_oct_v4, "V4_space", {"free4": 4, "g1_eee": 1, "fix_eee": 1}, 1), # R=19 over C!
        ("octonion_conj", T_oct, np.diag([1,-1,-1,-1,-1,-1,-1,-1]), G_oct_v4, orbs_oct_v4, "V4_space", {"free4": 4, "g1_ooe": 1, "fix_eee": 1}, 1), # R=19 over C!
        ("octonion_conj", T_oct, np.diag([1,-1,-1,-1,-1,-1,-1,-1]), G_oct_v4, orbs_oct_v4, "V4_space", {"free4": 4, "g1_ooe": 1}, 1), # R=18 over C!
    ]

    for idx, (tname, T, M3, G, orbs, gname, oc, ic) in enumerate(configs):
        M_inv, I_M = select_exact_invariant_coords(8, G, exact_rref_check=True)
        counts = [oc.get(o.label, 0) for o in orbs]
        R, P, f_ptr, f_col, f_val, rebal = compile_orbit_partition(8, orbs, counts)
        part_str = "+".join(f"{c}*{o.label}" for o, c in zip(orbs, counts) if c > 0)
        fld = "C" if ic else "R"
        res = run_spacemode_engine(
            T, I_M, R, P, f_ptr, f_col, f_val, rebal_orbits=rebal,
            is_complex=ic, B_gpu=4096, gpu_steps=3500, top_k_lm=160, rand_lm=160, lm_iters=280,
            norm_cap=35.0, seed=8800 + idx,
        )
        cert = None
        if res["max_res"] < 1e-10:
            cert = certify_spacemode_exact_krawczyk(T, G, I_M, R, P, f_ptr, f_col, f_val, res["theta"], is_complex=ic)
            U_s, V_s, W_s = expand_factors_from_theta(8, R, f_ptr, f_col, f_val, res["theta"], ic)
            prefix = "WORLD_RECORD_CERTIFIED" if cert.get("certified") else "GEN8B_RAW_HIT"
            tag = f"{prefix}_{tname}_{gname}_{fld}_R{R}_{part_str.replace('*','x').replace('+','_')}.json"
            out_p = DISC_DIR / tag
            with open(out_p, "w") as f:
                json.dump({
                    "tensor": tname, "group": gname, "field": fld, "rank": R,
                    "orbit_partition": oc, "I_M": I_M, "M3_mode3": M3.tolist(),
                    "f_ptr": f_ptr, "f_col": f_col, "f_val": f_val,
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
            f"  {tname:13s} | {gname:8s} | {fld} R={R:2d} ({part_str:24s}) | P={P:3d} M={M_inv:3d} | "
            f"gpu={res['gpu_ms']:4.0f}ms lm={res['lm_ms']:4.0f}ms | res={res['max_res']:.2e} norm={res['max_norm']:5.2f} "
            f"rk={res['rank_J']:3d}/{res['M_eq']:3d} hits={res['hits']:3d}({res['full_hits']:3d}) | {c_flag}"
        )

    print(f"\nGEN 8B COMPLETE in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
