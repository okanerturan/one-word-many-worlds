"""
100% Exact-Arithmetic Krawczyk Interval Certifier for Z2-Equivariant Bilinear Decompositions!
=============================================================================================
THEOREM (Exact Z2-Equivariant Reduction + Krawczyk Fixed-Point Proof):
  Let T in Z^{d x d x d} admit a coordinate sign-involution sigma in {+1, -1}^d such that
  T[i,j,k] = 0 whenever sigma_i * sigma_j * sigma_k = -1 (verified EXACTLY below!).

  Consider a rank R = 2*P + Q decomposition consisting of:
    - P sigma-pairs: (u_p ⊗ v_p ⊗ w_p) + ((sigma u_p) ⊗ (sigma v_p) ⊗ (sigma w_p))
    - Q pure-even terms: (u_q ⊗ v_q ⊗ w_q) supported solely on {c : sigma_c == +1}

  1. For EVERY odd triple (sigma_i * sigma_j * sigma_k = -1):
       u_{p,i} v_{p,j} w_{p,k} * (1 + sigma_i sigma_j sigma_k) = 0 IDENTICALLY!
       and every pure-even term has at least one odd index == 0 IDENTICALLY!
     Therefore ALL odd tensor equations hold IDENTICALLY over R (ZERO error, exact algebra!).

  2. For the M_even even triples (sigma_i * sigma_j * sigma_k = +1), the system is:
       F_m(x) = 2 * sum_{p=0}^{P-1} u_{p,i} v_{p,j} w_{p,k}
              + 1_{all_even} * sum_{q=0}^{Q-1} u_{q,i} v_{q,j} w_{q,k} - T[i,j,k] = 0

  3. We certify the existence of an EXACT real solution x* in [x_0 - r, x_0 + r]^{M_even}
     using 100% EXACT ARBITRARY-PRECISION INTEGER / `fractions.Fraction` Krawczyk arithmetic!
     => AIRTIGHT MATHEMATICAL PROOF OF R_R(T) <= 2*P + Q!
"""

from __future__ import annotations

import fractions
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import qr

Rat = fractions.Fraction


def expand_z2_to_full(
    U: np.ndarray, V: np.ndarray, W: np.ndarray, P: int, sigma: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand P sigma-pairs + Q pure-even terms into explicit rank R = 2*P + Q (U_f, V_f, W_f)."""
    PQ, d = U.shape
    Q = PQ - P
    sig = np.array(sigma, dtype=np.float64)
    U_f, V_f, W_f = [], [], []
    for p in range(P):
        U_f.append(U[p]);       V_f.append(V[p]);       W_f.append(W[p])
        U_f.append(U[p] * sig); V_f.append(V[p] * sig); W_f.append(W[p] * sig)
    for r in range(P, PQ):
        U_f.append(U[r]); V_f.append(V[r]); W_f.append(W[r])
    return np.array(U_f), np.array(V_f), np.array(W_f)


def certify_krawczyk_z2_real(
    T_int: np.ndarray,
    sigma: Sequence[int],
    U_flt: np.ndarray,
    V_flt: np.ndarray,
    W_flt: np.ndarray,
    P: int,
    center_denom: int = 10**14,
    precond_denom: int = 10**10,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    PQ, d = U_flt.shape
    Q = PQ - P
    R = 2 * P + Q
    assert T_int.shape == (d, d, d)
    assert len(sigma) == d and all(s in (-1, 1) for s in sigma)

    # Step 0: EXACT verification that sigma is a true Z2 automorphism of T!
    even_triples: List[Tuple[int, int, int, bool]] = []
    for i in range(d):
        for j in range(d):
            for k in range(d):
                par = sigma[i] * sigma[j] * sigma[k]
                if par == -1:
                    assert int(T_int[i, j, k]) == 0, f"sigma invalid at ({i},{j},{k})!"
                else:
                    even_triples.append((i, j, k, sigma[i] == 1 and sigma[j] == 1 and sigma[k] == 1))

    # Zero out odd coordinates on pure-even terms (r >= P)
    U_flt = U_flt.copy(); V_flt = V_flt.copy(); W_flt = W_flt.copy()
    for r in range(P, PQ):
        for c in range(d):
            if sigma[c] == -1:
                U_flt[r, c] = 0.0; V_flt[r, c] = 0.0; W_flt[r, c] = 0.0

    # Full d^3 float residual sanity check!
    Uf, Vf, Wf = expand_z2_to_full(U_flt, V_flt, W_flt, P, sigma)
    flt_res = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", Uf, Vf, Wf) - T_int)))
    max_norm = float(max(np.max(np.abs(U_flt)), np.max(np.abs(V_flt)), np.max(np.abs(W_flt))))

    M = len(even_triples)
    nu = PQ * d
    # Enumerate valid active-eligible coordinates
    valid_cols: List[int] = []
    for mode in range(3):
        for r in range(PQ):
            for c in range(d):
                if r < P or sigma[c] == 1:
                    valid_cols.append(mode * nu + r * d + c)
    NV = len(valid_cols)
    col_map = {g: ci for ci, g in enumerate(valid_cols)}

    if NV < M:
        return {"certified": False, "reason": f"Overdetermined Z2 system (NV={NV} < M_even={M})", "flt_res": flt_res}

    # Build float Jacobian M x NV on even triples
    J_flt = np.zeros((M, NV), dtype=np.float64)
    for m, (i, j, k, all_ev) in enumerate(even_triples):
        for p in range(P):
            J_flt[m, col_map[p * d + i]] = 2.0 * V_flt[p, j] * W_flt[p, k]
            J_flt[m, col_map[nu + p * d + j]] = 2.0 * U_flt[p, i] * W_flt[p, k]
            J_flt[m, col_map[2 * nu + p * d + k]] = 2.0 * U_flt[p, i] * V_flt[p, j]
        if all_ev:
            for r in range(P, PQ):
                J_flt[m, col_map[r * d + i]] = V_flt[r, j] * W_flt[r, k]
                J_flt[m, col_map[nu + r * d + j]] = U_flt[r, i] * W_flt[r, k]
                J_flt[m, col_map[2 * nu + r * d + k]] = U_flt[r, i] * V_flt[r, j]

    _, _, piv = qr(J_flt, pivoting=True, mode="economic")
    active_local = sorted(int(c) for c in piv[:M])
    active_global = [valid_cols[c] for c in active_local]
    active_gset = set(active_global)

    J_sq = J_flt[:, active_local]
    sv = np.linalg.svd(J_sq, compute_uv=False)
    cond = float(sv[0] / max(1e-30, sv[-1]))
    if cond > 1e11:
        return {"certified": False, "reason": f"Z2 Jacobian ill-conditioned (cond={cond:.2e})", "flt_res": flt_res, "cond": cond, "max_norm": max_norm}

    Y_flt = np.linalg.inv(J_sq)

    D0 = center_denom
    DY = precond_denom
    D0_2 = D0 * D0
    D0_3 = D0_2 * D0

    U_i = [[int(round(float(U_flt[r, c]) * D0)) for c in range(d)] for r in range(PQ)]
    V_i = [[int(round(float(V_flt[r, c]) * D0)) for c in range(d)] for r in range(PQ)]
    W_i = [[int(round(float(W_flt[r, c]) * D0)) for c in range(d)] for r in range(PQ)]
    QY = [[int(round(float(Y_flt[row, m]) * DY)) for m in range(M)] for row in range(M)]

    # 1. EXACT integer-scaled residual F_num[m]
    F_num = [0] * M
    for m, (i, j, k, all_ev) in enumerate(even_triples):
        acc = -int(T_int[i, j, k]) * D0_3
        for p in range(P):
            acc += 2 * U_i[p][i] * V_i[p][j] * W_i[p][k]
        if all_ev:
            for r in range(P, PQ):
                acc += U_i[r][i] * V_i[r][j] * W_i[r][k]
        F_num[m] = acc

    max_yf = max(abs(sum(QY[row][m] * F_num[m] for m in range(M))) for row in range(M))
    delta_0 = Rat(max_yf, DY * D0_3)

    # 2. EXACT column-sparse Jacobian J_0_num + EXACT variation bounds A_num, B_num
    col_entries: List[List[Tuple[int, int]]] = [[] for _ in range(M)]
    A_num = [0] * M
    B_num = [0] * M

    # Index even triples by i, j, k for fast exact construction
    by_i: List[List[Tuple[int, int, int, bool]]] = [[] for _ in range(d)]
    by_j: List[List[Tuple[int, int, int, bool]]] = [[] for _ in range(d)]
    by_k: List[List[Tuple[int, int, int, bool]]] = [[] for _ in range(d)]
    for m, (i, j, k, ae) in enumerate(even_triples):
        by_i[i].append((m, j, k, ae))
        by_j[j].append((m, i, k, ae))
        by_k[k].append((m, i, j, ae))

    for col_idx, gcol in enumerate(active_global):
        mode = gcol // nu
        rem = gcol % nu
        r, coord = divmod(rem, d)
        mult = 2 if r < P else 1
        if mode == 0:
            for m, j, k, ae in by_i[coord]:
                if r >= P and not ae: continue
                vj, wk = V_i[r][j], W_i[r][k]
                v_act = (nu + r * d + j) in active_gset
                w_act = (2 * nu + r * d + k) in active_gset
                val = mult * vj * wk
                if val != 0: col_entries[col_idx].append((m, val))
                if v_act: A_num[m] += mult * abs(wk)
                if w_act: A_num[m] += mult * abs(vj)
                if v_act and w_act: B_num[m] += mult
        elif mode == 1:
            for m, i, k, ae in by_j[coord]:
                if r >= P and not ae: continue
                ui, wk = U_i[r][i], W_i[r][k]
                u_act = (r * d + i) in active_gset
                w_act = (2 * nu + r * d + k) in active_gset
                val = mult * ui * wk
                if val != 0: col_entries[col_idx].append((m, val))
                if u_act: A_num[m] += mult * abs(wk)
                if w_act: A_num[m] += mult * abs(ui)
                if u_act and w_act: B_num[m] += mult
        else:
            for m, i, j, ae in by_k[coord]:
                if r >= P and not ae: continue
                ui, vj = U_i[r][i], V_i[r][j]
                u_act = (r * d + i) in active_gset
                v_act = (nu + r * d + j) in active_gset
                val = mult * ui * vj
                if val != 0: col_entries[col_idx].append((m, val))
                if u_act: A_num[m] += mult * abs(vj)
                if v_act: A_num[m] += mult * abs(ui)
                if u_act and v_act: B_num[m] += mult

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
        "form": "z2_equivariant",
        "sigma": list(sigma),
        "P_pairs": P,
        "Q_pure_even": Q,
        "rank": R,
        "M_even_equations": M,
        "M_full_d3_equations": d * d * d,
        "N_valid_variables": NV,
        "flt_full_d3_max_residual": flt_res,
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
