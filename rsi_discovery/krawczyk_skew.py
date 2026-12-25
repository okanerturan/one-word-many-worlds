"""
Exact Rational Krawczyk Interval Certifier for Skew-Symmetric Paired Bilinear Decompositions!
=============================================================================================
For ANY skew-symmetric bilinear tensor T_{i,j,k} = -T_{j,i,k} (such as the 7D G2 Cross Product,
Lie Bracket sl_3, Lie Bracket so_5, Lie Bracket sl_4):

  Parameterize a rank R = 2P bilinear algorithm as P antisymmetric pairs:
      T_{i,j,k} = sum_{p=1}^{P} (u_{p,i} v_{p,j} - v_{p,i} u_{p,j}) * w_{p,k}

  1. Every term p computes ONLY 2 scalar multiplications:
       m_{2p}   = (u_p . x) * (v_p . y)
       m_{2p+1} = (v_p . x) * (u_p . y)
     and adds (m_{2p} - m_{2p+1}) * w_p to the output!
     Therefore ANY exact solution (U, V, W) of shape (P, d) PROVES:
       - R_R(T) <= 2P   (over R)
       - R_C(T) <= 2P   (over C)
     AND the resulting 2P-term bilinear decomposition is 100% EXACT on ALL d^3 entries
     (because (u_p ⊗ v_p - v_p ⊗ u_p) is identically skew-symmetric and zero on the diagonal i==j!).

  2. Because skew-symmetry holds IDENTICALLY, the polynomial system reduces from d^3 equations
     to ONLY M = (d*(d-1)/2) * d independent equations (for 0 <= i < j < d, 0 <= k < d)!
     - For 7D Cross Product (d=7): M = 21 * 7 = 147 equations vs P=9 -> N = 189 variables (153 non-gauge > 147!)
     - For Lie Bracket sl_3 (d=8): M = 28 * 8 = 224 equations!
     - For Lie Bracket so_5 (d=10): M = 45 * 10 = 450 equations!

  3. Certification uses 100% EXACT ARBITRARY-PRECISION INTEGER / `fractions.Fraction` ARITHMETIC
     (ZERO floating-point trust!) to verify K(X) ⊂ int(X) with contraction alpha < 1!
"""

from __future__ import annotations

import fractions
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import qr

Rat = fractions.Fraction


def verify_tensor_is_skew(T_int: np.ndarray) -> bool:
    d = T_int.shape[0]
    if T_int.shape != (d, d, d):
        return False
    return bool(np.array_equal(T_int, -np.transpose(T_int, (1, 0, 2))))


def expand_paired_to_full(U: np.ndarray, V: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand P antisymmetric pairs into explicit R = 2P bilinear factor matrices (U_full, V_full, W_full)."""
    P, d = U.shape
    U_f = np.zeros((2 * P, d), dtype=U.dtype)
    V_f = np.zeros((2 * P, d), dtype=V.dtype)
    W_f = np.zeros((2 * P, d), dtype=W.dtype)
    for p in range(P):
        U_f[2 * p] = U[p];     V_f[2 * p] = V[p];     W_f[2 * p] = W[p]
        U_f[2 * p + 1] = V[p]; V_f[2 * p + 1] = U[p]; W_f[2 * p + 1] = -W[p]
    return U_f, V_f, W_f


def certify_krawczyk_skew_real(
    T_int: np.ndarray,
    U_flt: np.ndarray,
    V_flt: np.ndarray,
    W_flt: np.ndarray,
    center_denom: int = 10**14,
    precond_denom: int = 10**10,
) -> Dict[str, object]:
    """
    100% EXACT-ARITHMETIC KRAWCZYK PROOF OF R_R(T) <= 2*P FOR SKEW-SYMMETRIC TENSORS!
    """
    t0 = time.perf_counter()
    assert verify_tensor_is_skew(T_int), "Tensor T is not identically skew-symmetric!"
    P, d = U_flt.shape
    R = 2 * P
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    n_pairs = len(pairs)
    M = n_pairs * d
    n_u = P * d
    N = 3 * n_u

    # Check full d^3 residual too (guaranteed identical to skew residual by construction!)
    U_f, V_f, W_f = expand_paired_to_full(U_flt, V_flt, W_flt)
    flt_res = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", U_f, V_f, W_f) - T_int)))
    max_norm = float(max(np.max(np.abs(U_flt)), np.max(np.abs(V_flt)), np.max(np.abs(W_flt))))

    if N < M:
        return {"certified": False, "reason": f"Overdetermined skew system (N={N} < M={M})", "flt_res": flt_res}

    # Build float64 M x N Jacobian on independent equations (i < j, k)
    # F_{(i,j), k} = sum_p (U[p,i]*V[p,j] - V[p,i]*U[p,j]) * W[p,k] - T[i,j,k]
    J_flt = np.zeros((M, N), dtype=np.float64)
    for pi, (i, j) in enumerate(pairs):
        for k in range(d):
            m = pi * d + k
            for p in range(P):
                wk = W_flt[p, k]
                J_flt[m, p * d + i] += V_flt[p, j] * wk
                J_flt[m, p * d + j] -= V_flt[p, i] * wk
                J_flt[m, n_u + p * d + j] += U_flt[p, i] * wk
                J_flt[m, n_u + p * d + i] -= U_flt[p, j] * wk
                J_flt[m, 2 * n_u + p * d + k] += (U_flt[p, i] * V_flt[p, j] - V_flt[p, i] * U_flt[p, j])

    _, _, piv = qr(J_flt, pivoting=True, mode="economic")
    active_cols = sorted(int(c) for c in piv[:M])
    active_set = set(active_cols)
    J_sq = J_flt[:, active_cols]
    sv = np.linalg.svd(J_sq, compute_uv=False)
    cond = float(sv[0] / max(1e-30, sv[-1]))
    if cond > 1e11:
        return {"certified": False, "reason": f"Skew Jacobian ill-conditioned (cond={cond:.2e})", "flt_res": flt_res, "cond": cond}

    Y_flt = np.linalg.inv(J_sq)

    D0 = center_denom
    DY = precond_denom
    D0_2 = D0 * D0
    D0_3 = D0_2 * D0

    U_i = [[int(round(float(U_flt[p, c]) * D0)) for c in range(d)] for p in range(P)]
    V_i = [[int(round(float(V_flt[p, c]) * D0)) for c in range(d)] for p in range(P)]
    W_i = [[int(round(float(W_flt[p, c]) * D0)) for c in range(d)] for p in range(P)]
    QY = [[int(round(float(Y_flt[row, m]) * DY)) for m in range(M)] for row in range(M)]

    # 1. EXACT integer-scaled residual F_num[m]
    F_num = [0] * M
    for pi, (i, j) in enumerate(pairs):
        for k in range(d):
            acc = -int(T_int[i, j, k]) * D0_3
            for p in range(P):
                acc += (U_i[p][i] * V_i[p][j] - V_i[p][i] * U_i[p][j]) * W_i[p][k]
            F_num[pi * d + k] = acc

    max_yf = max(abs(sum(QY[row][m] * F_num[m] for m in range(M))) for row in range(M))
    delta_0 = Rat(max_yf, DY * D0_3)

    # 2. EXACT column-sparse Jacobian J_0_num + EXACT quadratic variation bounds (A_num, B_num)!
    #    Each entry of J_0 for active variable col is a sum of 1 or 2 bilinear products of other coords!
    col_entries: List[List[Tuple[int, int]]] = [[] for _ in range(M)]
    A_num = [0] * M
    B_num = [0] * M

    for col_idx, gcol in enumerate(active_cols):
        if gcol < n_u:
            # U[p, a]
            p, a = divmod(gcol, d)
            for pi, (i, j) in enumerate(pairs):
                if i == a:
                    # coeff on (i,j,k) is +V[p, j] * W[p, k]
                    v_act = (n_u + p * d + j) in active_set
                    vj = V_i[p][j]
                    for k in range(d):
                        w_act = (2 * n_u + p * d + k) in active_set
                        wk = W_i[p][k]
                        m = pi * d + k
                        val = vj * wk
                        if val != 0: col_entries[col_idx].append((m, val))
                        if v_act: A_num[m] += abs(wk)
                        if w_act: A_num[m] += abs(vj)
                        if v_act and w_act: B_num[m] += 1
                elif j == a:
                    # coeff on (i,j,k) is -V[p, i] * W[p, k]
                    v_act = (n_u + p * d + i) in active_set
                    vi = V_i[p][i]
                    for k in range(d):
                        w_act = (2 * n_u + p * d + k) in active_set
                        wk = W_i[p][k]
                        m = pi * d + k
                        val = -vi * wk
                        if val != 0: col_entries[col_idx].append((m, val))
                        if v_act: A_num[m] += abs(wk)
                        if w_act: A_num[m] += abs(vi)
                        if v_act and w_act: B_num[m] += 1
        elif gcol < 2 * n_u:
            # V[p, a]
            p, a = divmod(gcol - n_u, d)
            for pi, (i, j) in enumerate(pairs):
                if j == a:
                    # coeff is +U[p, i] * W[p, k]
                    u_act = (p * d + i) in active_set
                    ui = U_i[p][i]
                    for k in range(d):
                        w_act = (2 * n_u + p * d + k) in active_set
                        wk = W_i[p][k]
                        m = pi * d + k
                        val = ui * wk
                        if val != 0: col_entries[col_idx].append((m, val))
                        if u_act: A_num[m] += abs(wk)
                        if w_act: A_num[m] += abs(ui)
                        if u_act and w_act: B_num[m] += 1
                elif i == a:
                    # coeff is -U[p, j] * W[p, k]
                    u_act = (p * d + j) in active_set
                    uj = U_i[p][j]
                    for k in range(d):
                        w_act = (2 * n_u + p * d + k) in active_set
                        wk = W_i[p][k]
                        m = pi * d + k
                        val = -uj * wk
                        if val != 0: col_entries[col_idx].append((m, val))
                        if u_act: A_num[m] += abs(wk)
                        if w_act: A_num[m] += abs(uj)
                        if u_act and w_act: B_num[m] += 1
        else:
            # W[p, k]
            p, k = divmod(gcol - 2 * n_u, d)
            for pi, (i, j) in enumerate(pairs):
                # coeff is U[p,i]*V[p,j] - V[p,i]*U[p,j]
                ui, uj = U_i[p][i], U_i[p][j]
                vi, vj = V_i[p][i], V_i[p][j]
                ui_a, uj_a = (p * d + i) in active_set, (p * d + j) in active_set
                vi_a, vj_a = (n_u + p * d + i) in active_set, (n_u + p * d + j) in active_set
                m = pi * d + k
                val = ui * vj - vi * uj
                if val != 0: col_entries[col_idx].append((m, val))
                # Term 1: U[p,i]*V[p,j]
                if ui_a: A_num[m] += abs(vj)
                if vj_a: A_num[m] += abs(ui)
                if ui_a and vj_a: B_num[m] += 1
                # Term 2: -V[p,i]*U[p,j]
                if vi_a: A_num[m] += abs(uj)
                if uj_a: A_num[m] += abs(vi)
                if vi_a and uj_a: B_num[m] += 1

    scale_E = DY * D0_2
    row_abs_sums = [0] * M
    for col_idx in range(M):
        entries_c = col_entries[col_idx]
        for row in range(M):
            rq = QY[row]
            s = sum(rq[m] * val for m, val in entries_c)
            e_rc = (scale_E - s) if row == col_idx else (-s)
            row_abs_sums[row] += abs(e_rc)
    L_0 = Rat(max(row_abs_sums), scale_E)

    max_c1 = max(sum(abs(QY[row][m]) * A_num[m] for m in range(M)) for row in range(M))
    max_c2 = max(sum(abs(QY[row][m]) * B_num[m] for m in range(M)) for row in range(M))
    C_1 = Rat(max_c1, DY * D0)
    C_2 = Rat(max_c2, DY)

    certified = False
    chosen_r = Rat(0)
    alpha_val = Rat(1)
    if L_0 < 1:
        base_r = (delta_0 * 4) / (Rat(1) - L_0) if delta_0 > 0 else Rat(1, 10**12)
        for mult in (Rat(1), Rat(2), Rat(5), Rat(10), Rat(100), Rat(1, 2)):
            r_try = base_r * mult
            if r_try <= 0:
                continue
            alpha = L_0 + C_1 * r_try + C_2 * r_try * r_try
            if alpha < 1 and (delta_0 + alpha * r_try < r_try):
                certified = True
                chosen_r = r_try
                alpha_val = alpha
                break

    return {
        "certified": certified,
        "field": "R",
        "form": "skew_paired_2P",
        "pairs_P": P,
        "rank": R,
        "M_skew_equations": M,
        "M_full_d3_equations": d * d * d,
        "N_variables": N,
        "flt_max_residual": flt_res,
        "max_factor_norm": max_norm,
        "jacobian_cond": cond,
        "exact_delta_0": float(delta_0),
        "exact_L_0": float(L_0),
        "exact_C_1": float(C_1),
        "exact_C_2": float(C_2),
        "certified_radius_r": float(chosen_r),
        "contraction_alpha": float(alpha_val),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
