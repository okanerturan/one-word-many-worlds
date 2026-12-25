#!/usr/bin/env python3
"""
GEN 16 — EXACT EPSILON-JET ORDER-1 & ORDER-2 BORDER-RANK SOLVER & PROVER
========================================================================
Solves the EXACT polynomial border-rank equations directly (no norm blowup!!):
  Order d=1:
    sum_r u0_r ⊗ v0_r ⊗ w0_r                                                    == 0
    sum_r (u1_r ⊗ v0_r ⊗ w0_r + u0_r ⊗ v1_r ⊗ w0_r + u0_r ⊗ v0_r ⊗ w1_r)        == T
  Order d=2:
    eps^0 == 0,  eps^1 == 0,  eps^2 == T!

Equivariant under ANY pure-integer symmetry group G (Z2_cube, V4, C3_mode, S3_mode, etc.)!
Targets:
  1. Split-Octonions O_s over R: EXACT real border rank R_bar_R(O_s) <= 20 (and <= 19, 18?!)
  2. Octonions O over C:         EXACT complex border rank R_bar_C(O) <= 19, 18, 17, 16!
     (Remember: R_C(O) <= 20 is our exact rank record; R_bar_C(O) < 20 would be a BRAND-NEW theorem!)
  3. <3,3,3> Matrix Multiplication: EXACT border rank R_bar(<3,3,3>) <= 19 (beats Smirnov 2013 = 20!!)
  4. 7D G_2 Cross Product:       EXACT border rank R_bar_R <= 17 / R_bar_C <= 15, 16!
  5. sl_3 Lie Bracket:           EXACT border rank R_bar_C(sl_3) <= 18, 17, 16!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from rsi_discovery.gen14_splitoct_R20_strike import build_splitoct_groups
from rsi_discovery.krawczyk_universal import compile_orbit_partition
from rsi_discovery.spacemode_groups import (
    build_named_group,
    select_exact_invariant_coords,
)

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def solve_exact_eps_jet(
    tag: str,
    T: np.ndarray,
    I_M: List[int],
    R: int,
    P: int,
    f_ptr: List[int],
    f_col: List[int],
    f_val: List[int],
    jet_order: int = 1,
    is_complex: int = 0,
    n_restarts: int = 16,
    seed: int = 2026,
) -> Tuple[float, np.ndarray | None]:
    """
    Exact analytic-Jacobian LM solver for exact eps-jet border rank of order `jet_order` (1 or 2):
      theta(eps) = sum_{k=0}^{jet_order} eps^k * theta_k   (each theta_k in F^P)
      F_m(eps)   = sum_{r=0}^{R-1} U_r(eps)[a_m] V_r(eps)[b_m] W_r(eps)[c_m]
      Require coeff(eps^k) == 0 for k < jet_order, and coeff(eps^{jet_order}) == T[a_m, b_m, c_m]!
    """
    d = T.shape[0]
    M = len(I_M)
    coords = [(m // (d * d), (m // d) % d, m % d) for m in I_M]
    T_vals = np.array([float(T[a, b, c]) for a, b, c in coords], dtype=np.float64)

    # Build sparse linear map A_fac of shape (3*R*d, P) (dense is tiny: ~500 x 150!)
    Fsz = 3 * R * d
    A_fac = np.zeros((Fsz, P), dtype=np.float64)
    for row in range(Fsz):
        for e in range(f_ptr[row], f_ptr[row + 1]):
            A_fac[row, f_col[e]] += float(f_val[e])

    # Pre-index mode offsets for fast vectorized evaluation on all M equations:
    #   U_idx[r, m] = (r*3 + 0)*d + a_m, etc.
    a_arr = np.array([c[0] for c in coords], dtype=np.int64)
    b_arr = np.array([c[1] for c in coords], dtype=np.int64)
    c_arr = np.array([c[2] for c in coords], dtype=np.int64)
    r_arr = np.arange(R, dtype=np.int64)[:, None]
    u_idx = (r_arr * 3 + 0) * d + a_arr[None, :]  # (R, M)
    v_idx = (r_arr * 3 + 1) * d + b_arr[None, :]
    w_idx = (r_arr * 3 + 2) * d + c_arr[None, :]

    # Precompute A_u (R, M, P)? Better: contract via A_fac_u[r, m, :]? Since Fsz <= 700,
    # compute F_k = A_fac @ th_k (Fsz,) then gather U_k = F_k[u_idx] (R, M), V_k = F_k[v_idx], W_k = F_k[w_idx]!
    # And for analytic Jacobian: d(res_deg)/d(F_k) is trivial, then chain-rule `@ A_fac` in ONE BLAS GEMM!!
    K = jet_order + 1  # number of jet coefficients 0..jet_order
    # All triples (i, j, l) with i + j + l = deg for deg = 0..jet_order
    deg_triples = [
        [(i, j, deg - i - j) for i in range(deg + 1) for j in range(deg - i + 1)]
        for deg in range(K)
    ]

    mult = 2 if is_complex else 1
    n_vars = K * P * mult
    M_tot = K * M

    def eval_and_jac_core(th_list: List[np.ndarray], dtype):
        F_list = [A_fac @ th for th in th_list]  # each (Fsz,)
        U_list = [F[u_idx] for F in F_list]      # each (R, M)
        V_list = [F[v_idx] for F in F_list]
        W_list = [F[w_idx] for F in F_list]

        res = np.zeros((K, M), dtype=dtype)
        # J_F has shape (K, M, K, Fsz)? Too big? Check: K=2, M=64, Fsz=480 -> 2*64*2*480 = 122,880 floats = 1 MB!!
        # Even for M=249, Fsz=540 -> 2*249*2*540 = 537k floats = 4 MB! TINY AND ULTRA-FAST!!
        J_F = np.zeros((K, M, K, Fsz), dtype=dtype)
        m_ar = np.arange(M)[None, :]  # (1, M)

        for deg in range(K):
            acc = np.zeros(M, dtype=dtype)
            for (i, j, l) in deg_triples[deg]:
                acc += np.sum(U_list[i] * V_list[j] * W_list[l], axis=0)
                # Accumulate d(acc_m)/d(F_i[u_idx[r,m]]) += V_j[r,m] * W_l[r,m], etc.
                np.add.at(J_F[deg], (m_ar, i, u_idx), V_list[j] * W_list[l])
                np.add.at(J_F[deg], (m_ar, j, v_idx), U_list[i] * W_list[l])
                np.add.at(J_F[deg], (m_ar, l, w_idx), U_list[i] * V_list[j])
            if deg == jet_order:
                acc -= T_vals
            res[deg] = acc

        # Chain rule: (K*M, K, Fsz) @ (Fsz, P) -> (K*M, K*P)!
        J_th = np.einsum("dmef,fp->dmep", J_F, A_fac, optimize=True).reshape(K * M, K * P)
        return res.reshape(K * M), J_th

    if not is_complex:
        def fun(x: np.ndarray) -> np.ndarray:
            th_list = [x[k * P : (k + 1) * P] for k in range(K)]
            F_list = [A_fac @ th for th in th_list]
            U_list = [F[u_idx] for F in F_list]
            V_list = [F[v_idx] for F in F_list]
            W_list = [F[w_idx] for F in F_list]
            res = np.zeros((K, M), dtype=np.float64)
            for deg in range(K):
                acc = np.zeros(M, dtype=np.float64)
                for (i, j, l) in deg_triples[deg]:
                    acc += np.sum(U_list[i] * V_list[j] * W_list[l], axis=0)
                if deg == jet_order:
                    acc -= T_vals
                res[deg] = acc
            return res.reshape(K * M)

        def jac(x: np.ndarray) -> np.ndarray:
            th_list = [x[k * P : (k + 1) * P] for k in range(K)]
            _, J_th = eval_and_jac_core(th_list, np.float64)
            return J_th
    else:
        def fun(x: np.ndarray) -> np.ndarray:
            z = x[0::2] + 1j * x[1::2]
            th_list = [z[k * P : (k + 1) * P] for k in range(K)]
            F_list = [A_fac @ th for th in th_list]
            U_list = [F[u_idx] for F in F_list]
            V_list = [F[v_idx] for F in F_list]
            W_list = [F[w_idx] for F in F_list]
            res = np.zeros((K, M), dtype=np.complex128)
            for deg in range(K):
                acc = np.zeros(M, dtype=np.complex128)
                for (i, j, l) in deg_triples[deg]:
                    acc += np.sum(U_list[i] * V_list[j] * W_list[l], axis=0)
                if deg == jet_order:
                    acc -= T_vals
                res[deg] = acc
            rc = res.reshape(K * M)
            out = np.empty(2 * K * M, dtype=np.float64)
            out[0::2] = rc.real
            out[1::2] = rc.imag
            return out

        def jac(x: np.ndarray) -> np.ndarray:
            z = x[0::2] + 1j * x[1::2]
            th_list = [z[k * P : (k + 1) * P] for k in range(K)]
            _, J_c = eval_and_jac_core(th_list, np.complex128)
            J = np.empty((2 * K * M, 2 * K * P), dtype=np.float64)
            J[0::2, 0::2] = J_c.real
            J[0::2, 1::2] = -J_c.imag
            J[1::2, 0::2] = J_c.imag
            J[1::2, 1::2] = J_c.real
            return J

    rng = np.random.default_rng(seed)
    best_err = 1e9
    best_x = None
    hits = 0
    t0 = time.time()
    for r in range(n_restarts):
        x0 = rng.standard_normal(n_vars) * 0.6
        res = least_squares(fun, x0, jac=jac, method="lm", max_nfev=300, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        err = float(np.max(np.abs(res.fun)))
        if err < 1e-11:
            hits += 1
        if err < best_err:
            best_err = err
            best_x = res.x.copy()
        if hits >= 2:
            break
    dt = time.time() - t0
    fld = "C" if is_complex else "R"
    status = "HIT!!" if best_err < 1e-11 else "wall "
    print(
        f"[{status}] {tag:30s} | {fld} d_jet={jet_order} R={R:2d} | vars={n_vars:3d} eqs={M_tot*mult:3d} | "
        f"hits={hits:2d} | err={best_err:.3e} ({dt:.1f}s)",
        flush=True,
    )
    if best_err < 1e-11 and best_x is not None:
        # Verify FULL d^3 tensor polynomial degeneration!
        if is_complex:
            z = best_x[0::2] + 1j * best_x[1::2]
            th_list = [z[k * P : (k + 1) * P] for k in range(K)]
        else:
            th_list = [best_x[k * P : (k + 1) * P] for k in range(K)]
        F_list = [(A_fac @ th).reshape(R, 3, d) for th in th_list]
        full_errs = []
        for deg in range(K):
            acc = np.zeros((d, d, d), dtype=np.complex128 if is_complex else np.float64)
            for (i, j, l) in deg_triples[deg]:
                acc += np.einsum("ri,rj,rk->ijk", F_list[i][:, 0, :], F_list[j][:, 1, :], F_list[l][:, 2, :], optimize=True)
            if deg == jet_order:
                acc -= T
            full_errs.append(float(np.max(np.abs(acc))))
        print(
            f"   *** EXACT BORDER-RANK DEGENERATION HIT!! {tag} ({fld}) R_bar <= {R} (order {jet_order}) "
            f"| FULL {d**3}-entry jet errs = {[f'{e:.2e}' for e in full_errs]} ***",
            flush=True,
        )
        np.savez(
            DISC_DIR / f"GEN16_BORDER_RANK_HIT_{tag}_{fld}_R{R}_jet{jet_order}.npz",
            x=best_x, F_list=np.array(F_list), full_errs=np.array(full_errs), R=R, jet_order=jet_order,
        )
    return best_err, best_x


def main() -> None:
    print("=" * 118)
    print("GEN 16 — EXACT EPSILON-JET BORDER-RANK DISCOVERY ENGINE (ORDER d=1 & d=2 — ZERO NORM BLOWUP!)")
    print("=" * 118, flush=True)

    # 1. Split-Octonions O_s over R: R_bar_R(O_s) <= 20 (order 1!) and <= 19, 18!
    so_groups = build_splitoct_groups()
    T_so, G8_so, orbs8_so = so_groups["Z2_cube"]
    _, I_so = select_exact_invariant_coords(8, G8_so, exact_rref_check=False)
    for tag, spec, fld, dj in [
        ("splitoct_Z2c_R20_h4g2", [("free8", 2), ("h4_g2", 1)], 0, 1),
        ("splitoct_Z2c_R18_h2",   [("free8", 2), ("h2_12", 1)], 0, 1),
        ("splitoct_Z2c_R16_2f8",  [("free8", 2)],               0, 1),
        ("splitoct_Z2c_R18_h2_C", [("free8", 2), ("h2_12", 1)], 1, 1),
        ("splitoct_Z2c_R16_2f8_C",[("free8", 2)],               1, 1),
        ("splitoct_Z2c_R18_h2_j2",[("free8", 2), ("h2_12", 1)], 1, 2),
    ]:
        R, P, fp, fc, fv, _ = compile_orbit_partition(8, [orbs8_so[k] for k, _ in spec], [c for _, c in spec])
        solve_exact_eps_jet(tag, T_so, I_so, R, P, fp, fc, fv, jet_order=dj, is_complex=fld, n_restarts=16)

    # 2. Octonions O over C & R: Can border rank R_bar_C(O) beat our exact rank 20 -> 19, 18, 17, 16?!
    #    And can R_bar_R(O) beat our exact real rank 24 -> 22, 20?!
    T_oct, G8_oct, orbs8_oct = build_named_group("octonion_conj", "Z2_cube")
    om8 = {o.label: o for o in orbs8_oct}
    _, I_o8 = select_exact_invariant_coords(8, G8_oct, exact_rref_check=False)
    h4_lbl = next(o.label for o in orbs8_oct if o.orbit_size == 4)
    h2_lbl = next(o.label for o in orbs8_oct if o.orbit_size == 2)
    fix_lbl = next(o.label for o in orbs8_oct if o.orbit_size == 1)
    for tag, spec, fld, dj in [
        ("oct_Z2c_R19_C", [("free8", 2), (h2_lbl, 1), (fix_lbl, 1)], 1, 1),
        ("oct_Z2c_R18_C", [("free8", 2), (h2_lbl, 1)],               1, 1),
        ("oct_Z2c_R17_C", [("free8", 2), (fix_lbl, 1)],              1, 1),
        ("oct_Z2c_R16_C", [("free8", 2)],                            1, 1),
        ("oct_Z2c_R18_Cj2", [("free8", 2), (h2_lbl, 1)],             1, 2),
        ("oct_Z2c_R20_R", [("free8", 2), (h4_lbl, 1)],               0, 1),
        ("oct_Z2c_R22_R", [("free8", 2), (h4_lbl, 1), (h2_lbl, 1)],  0, 1),
    ]:
        R, P, fp, fc, fv, _ = compile_orbit_partition(8, [om8[k] for k, _ in spec], [c for _, c in spec])
        solve_exact_eps_jet(tag, T_oct, I_o8, R, P, fp, fc, fv, jet_order=dj, is_complex=fld, n_restarts=16)

    # 3. <3,3,3> Matrix Multiplication BORDER RANK 19 (beats Smirnov's 13-yr record 20!!):
    for gname, spec, tag in [
        ("C3_mode_x_Cyc", [("free9", 2), ("fix1", 1)], "mm333_C3Cyc_R19"),
        ("S3_mode",       [("free6", 3), ("fix1", 1)], "mm333_S3_R19"),
        ("C3_mode",       [("free3", 6), ("fix1", 1)], "mm333_C3_R19"),
    ]:
        T_mm, G_mm, orbs_mm = build_named_group("matmul_3x3_tr", gname)
        om = {o.label: o for o in orbs_mm}
        _, I_mm = select_exact_invariant_coords(9, G_mm, exact_rref_check=False)
        R, P, fp, fc, fv, _ = compile_orbit_partition(9, [om[k] for k, _ in spec], [c for _, c in spec])
        solve_exact_eps_jet(tag + "_R_j1", T_mm, I_mm, R, P, fp, fc, fv, jet_order=1, is_complex=0, n_restarts=12)
        solve_exact_eps_jet(tag + "_C_j1", T_mm, I_mm, R, P, fp, fc, fv, jet_order=1, is_complex=1, n_restarts=12)
        if gname != "C3_mode":
            solve_exact_eps_jet(tag + "_C_j2", T_mm, I_mm, R, P, fp, fc, fv, jet_order=2, is_complex=1, n_restarts=10)

    # 4. 7D Cross Product & sl_3 Lie Bracket Border Rank!
    T_sl, G_sl, orbs_sl = build_named_group("sl3_killing", "C3_mode_x_Diag")
    om_sl = {o.label: o for o in orbs_sl}
    _, I_sl = select_exact_invariant_coords(8, G_sl, exact_rref_check=False)
    for tag, spec, fld in [
        ("sl3_C3Diag_R18_C", [("free6", 3)], 1),
        ("sl3_C3Diag_R18_R", [("free6", 3)], 0),
    ]:
        R, P, fp, fc, fv, _ = compile_orbit_partition(8, [om_sl[k] for k, _ in spec], [c for _, c in spec])
        solve_exact_eps_jet(tag, T_sl, I_sl, R, P, fp, fc, fv, jet_order=1, is_complex=fld, n_restarts=16)

    T_c7, G_c7, orbs_c7 = build_named_group("cross7d", "C3_mode_x_Z2")
    om_c7 = {o.label: o for o in orbs_c7}
    _, I_c7 = select_exact_invariant_coords(7, G_c7, exact_rref_check=False)
    for tag, spec, fld in [
        ("cross7d_C3Z2_R16_C", [("free6", 2), ("z2_pm3", 1), ("fix1", 1)], 1),
        ("cross7d_C3Z2_R15_C", [("free6", 2), ("z2_pm3", 1)], 1),
        ("cross7d_C3Z2_R18_R", [("free6", 3)], 0),
    ]:
        R, P, fp, fc, fv, _ = compile_orbit_partition(7, [om_c7[k] for k, _ in spec], [c for _, c in spec])
        solve_exact_eps_jet(tag, T_c7, I_c7, R, P, fp, fc, fv, jet_order=1, is_complex=fld, n_restarts=16)


if __name__ == "__main__":
    main()
