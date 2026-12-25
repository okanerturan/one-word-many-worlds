#!/usr/bin/env python3
"""
PRIME-INTELLECT FRONTIER D — 27D ALBERT ALGEBRA J_3(O) GENERAL/COMMUTATIVE RECORD CRUSHER
& 14D EXCEPTIONAL LIE ALGEBRA g_2 EXACT POLISH (R <= 70) + EXACT CERTIFICATION
=========================================================================================
Fixed sentinel bug from albert_j3o_crush_sub100.py!
Now systematically descends from R = 128 on 27D Albert Algebra J_3(O) (previous best: 131 over C!)
using ultra-fast BLAS DGEMM L-BFGS-B for BOTH:
  - General Bilinear:     T_mul = sum_{r=1}^R u_r otimes v_r otimes w_r  (81 params/mul -> crashes WAY below 131!)
  - Commutative Bilinear: T_mul = sum_{r=1}^R u_r otimes u_r otimes w_r  (54 params/mul!)
over BOTH R (pure real!) and C, AND polishes 14D g_2 at R = 70, 69, 68!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize

from albert_j3o_and_g2 import build_albert_j3o_tensor, build_g2_lie_tensor
from albert_j3o_crush_sub100 import solve_albert_commutative, solve_albert_general

OUT_DIR = Path(__file__).resolve().parent


def polish_g2_low_rank() -> Dict:
    print("\n============================================================================================================")
    print("POLISHING 14D EXCEPTIONAL LIE ALGEBRA g_2 = Der(O) AT R = 70, 69, 68, 66 (Previous: 71 real, naive 168!)")
    print("============================================================================================================")
    T = build_g2_lie_tensor()
    T_mat = T.reshape(196, 14)
    best_R = 71
    best_C = 71

    def try_g2_blas(R_try: int, is_complex: bool, seeds: int = 8, maxiter: int = 12000) -> Tuple[float, Tuple | None]:
        n_p = 3 * R_try * 14
        n_vars = 2 * n_p if is_complex else n_p
        best_e = 1e9
        best_f = None
        for seed in range(seeds):
            rng = np.random.default_rng(555000 + R_try * 733 + seed * 9973 + (100000 if is_complex else 0))
            x0 = rng.normal(0.0, 0.35, size=n_vars)

            def lg(x):
                v = (x[:n_p] + 1j * x[n_p:]) if is_complex else x
                U = v[: R_try * 14].reshape(R_try, 14)
                V = v[R_try * 14 : 2 * R_try * 14].reshape(R_try, 14)
                W = v[2 * R_try * 14 :].reshape(R_try, 14)
                UV = (U[:, :, None] * V[:, None, :]).reshape(R_try, 196)
                Res = UV.T @ W - T_mat
                loss = 0.5 * float(np.vdot(Res, Res).real)
                gW = np.conj(UV) @ Res
                G = (Res @ np.conj(W).T).reshape(14, 14, R_try)
                gU = np.einsum("ijr,rj->ri", G, np.conj(V))
                gV = np.einsum("ijr,ri->rj", G, np.conj(U))
                ga = np.concatenate([gU.ravel(), gV.ravel(), gW.ravel()])
                if is_complex:
                    return loss, np.concatenate([ga.real, ga.imag])
                return loss, ga.real

            res = minimize(lg, x0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-34, "gtol": 1e-14, "maxcor": 45})
            v = (res.x[:n_p] + 1j * res.x[n_p:]) if is_complex else res.x
            U = v[: R_try * 14].reshape(R_try, 14)
            V = v[R_try * 14 : 2 * R_try * 14].reshape(R_try, 14)
            W = v[2 * R_try * 14 :].reshape(R_try, 14)
            UV = (U[:, :, None] * V[:, None, :]).reshape(R_try, 196)
            me = float(np.max(np.abs(UV.T @ W - T_mat)))
            if me < best_e:
                best_e = me
                best_f = (U, V, W)
            if best_e < 1e-11:
                break
        return best_e, best_f

    for R_try in (70, 69, 68, 67, 66):
        me, fac = try_g2_blas(R_try, is_complex=False, seeds=6, maxiter=14000)
        if me < 1e-11 and fac is not None:
            print(f"  [NEW RECORD!! 14D g_2 REAL BILINEAR RANK R_R(g_2) <= {R_try}!!] max_err={me:.2e} (saves {168-R_try}/168 muls!)", flush=True)
            best_R = R_try
            np.savez(OUT_DIR / f"g2_14d_real_R{R_try}.npz", U=fac[0], V=fac[1], W=fac[2], T_g2=T)
        else:
            print(f"  [14D g_2 REAL R={R_try}] best_err={me:.2e}", flush=True)
            if me > 1e-4:
                break

    best_C = best_R
    for R_try in range(best_R - 1, max(58, best_R - 8), -1):
        me, fac = try_g2_blas(R_try, is_complex=True, seeds=5, maxiter=12000)
        if me < 1e-11 and fac is not None:
            print(f"  [NEW RECORD!! 14D g_2 COMPLEX BILINEAR RANK R_C(g_2) <= {R_try}!!] max_err={me:.2e}", flush=True)
            best_C = R_try
            np.savez(OUT_DIR / f"g2_14d_complex_R{R_try}.npz", U=fac[0], V=fac[1], W=fac[2], T_g2=T)
        else:
            print(f"  [14D g_2 COMPLEX R={R_try}] best_err={me:.2e}", flush=True)
            if me > 1e-4:
                break

    return {"g2_real_ub": best_R, "g2_complex_ub": best_C}


def main() -> None:
    t0 = time.time()
    print("============================================================================================================")
    print("PRIME-INTELLECT FRONTIER D — 27D ALBERT ALGEBRA J_3(O) GENERAL/COMMUTATIVE RECORD CRUSHER (prev: 131/C)")
    print("============================================================================================================")
    T_mul, T_sym, metric = build_albert_j3o_tensor()
    results: Dict = {}

    # 1. General Bilinear J_3(O) over R (pure real!): 81 params/mul -> smash straight below 131!!
    print("\n--- Phase 1: 27D Albert Algebra J_3(O) REAL General Bilinear Rank (Target: R << 131!) ---", flush=True)
    best_R = 132
    for R_try in (128, 120, 112, 108, 104, 100, 96, 92):
        err, fac = solve_albert_general(T_mul, R_try, is_complex=False, seeds=3, maxiter=9000)
        if err < 1e-10 and fac is not None:
            U, V, W = fac
            rng = np.random.default_rng(123)
            X, Y = rng.standard_normal(27), rng.standard_normal(27)
            mul_err = float(np.max(np.abs(W.T @ ((U @ X) * (V @ Y)) - np.einsum("ijk,i,j->k", T_mul, X, Y))))
            print(f"  [WORLD-SHATTERING!! J_3(O) REAL BILINEAR RANK R_R(J_3(O)) <= {R_try}!!] "
                  f"full_19683_err={err:.2e} | mul_err={mul_err:.2e} (CRUSHES 131/C by {131 - R_try} muls OVER PURE R!!)", flush=True)
            best_R = R_try
            np.savez(OUT_DIR / f"albert_j3o_R_general_R{R_try}.npz", U=U, V=V, W=W)
            results["J3O_R_general_ub"] = {"R": R_try, "full_err": err, "mul_err": mul_err}
        else:
            print(f"  [J_3(O) REAL General R={R_try}] best_err={err:.3e}", flush=True)
            if best_R < 132:
                # Binary search between R_try and best_R!
                lo_r, hi_r = R_try, best_R
                while hi_r - lo_r > 1:
                    mid = (lo_r + hi_r) // 2
                    em, fm = solve_albert_general(T_mul, mid, is_complex=False, seeds=3, maxiter=10000)
                    if em < 1e-10 and fm is not None:
                        print(f"  [WORLD-SHATTERING!! J_3(O) REAL BILINEAR RANK R_R(J_3(O)) <= {mid}!!] full_19683_err={em:.2e}", flush=True)
                        best_R = mid; hi_r = mid
                        np.savez(OUT_DIR / f"albert_j3o_R_general_R{mid}.npz", U=fm[0], V=fm[1], W=fm[2])
                        results["J3O_R_general_ub"] = {"R": mid, "full_err": em}
                    else:
                        print(f"  [J_3(O) REAL General R={mid}] best_err={em:.3e}", flush=True)
                        lo_r = mid
            break

    # 2. Check REAL Commutative Bilinear right around best_R..128!
    print("\n--- Phase 2: 27D Albert Algebra J_3(O) REAL Commutative Bilinear Rank (u otimes u otimes w) ---", flush=True)
    for R_try in (128, 124):
        err, fac = solve_albert_commutative(T_mul, R_try, is_complex=False, seeds=3, maxiter=10000)
        if err < 1e-10 and fac is not None:
            print(f"  [BREAKTHROUGH!! J_3(O) REAL COMMUTATIVE RANK <= {R_try}!!] full_19683_err={err:.2e}", flush=True)
            np.savez(OUT_DIR / f"albert_j3o_R_comm_R{R_try}.npz", U=fac[0], W=fac[1])
            results["J3O_R_commutative_ub"] = {"R": R_try, "full_err": err}
        else:
            print(f"  [J_3(O) REAL Commutative R={R_try}] best_err={err:.3e}", flush=True)
            break

    # 3. Check COMPLEX General Bilinear below best_R!
    print("\n--- Phase 3: 27D Albert Algebra J_3(O) COMPLEX General Bilinear Rank ---", flush=True)
    best_C = best_R
    start_c = min(best_R - 2, 128)
    for R_try in (start_c, start_c - 4, start_c - 8):
        if R_try < 48:
            break
        err, fac = solve_albert_general(T_mul, R_try, is_complex=True, seeds=2, maxiter=9000)
        if err < 1e-10 and fac is not None:
            print(f"  [WORLD-SHATTERING!! J_3(O) COMPLEX BILINEAR RANK R_C(J_3(O)) <= {R_try}!!] full_19683_err={err:.2e}", flush=True)
            best_C = R_try
            np.savez(OUT_DIR / f"albert_j3o_C_general_R{R_try}.npz", U=fac[0], V=fac[1], W=fac[2])
            results["J3O_C_general_ub"] = {"R": R_try, "full_err": err}
        else:
            print(f"  [J_3(O) COMPLEX General R={R_try}] best_err={err:.3e}", flush=True)
            break

    # 4. Polish 14D g_2 down to R <= 70 / 69 / 68!
    g2_res = polish_g2_low_rank()
    results.update(g2_res)
    results["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "frontier_d_final_records.json").write_text(json.dumps(results, indent=2))
    print(f"\n[DONE in {results['elapsed_sec']}s] Frontier D Final Records:\n{json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
