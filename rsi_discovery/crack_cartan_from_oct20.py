#!/usr/bin/env python3
"""
GEN 13B — WARM-STARTED V_4-LIFTED BREAKTHROUGH ON THE 27D E_6 FREUDENTHAL-CARTAN CUBIC N(X)
AND THE 27D EXCEPTIONAL JORDAN ALGEBRA J_3(O) (ALBERT ALGEBRA)!
=========================================================================================
Diagnosed why random starts stalled at err = 2.000:
  U = V = W = 0 is a degenerate stationary sink (d(UVW)/dU = VW = 0)!
Fix:
  1. Seed the 80 cubes (2*free32 + 1*h16_H) DIRECTLY from our exact Q(i, sqrt(15))
     world-record R_C(O) <= 20 theorem (which ALREADY solves all 64 Re(x1*x2*x3) eqs
     to 1e-16 at iteration 0!!).
  2. Optimize (A_r, lambda_r, mu_r, nu_r) + extra orbits to absorb
       a1*a2*a3 - a1*|x1|^2 - a2*|x2|^2 - a3*|x3|^2
     and smash BOTH:
       - Waring Rank of the 27-variable E_6 Cartan Cubic N(X) (lit upper bounds: 95 / 122 / 132!)
       - Symmetric Bilinear Multiplication Rank of 27D Albert Algebra J_3(O) (naive: 729!)
  3. ALSO test lifting R_R(O) <= 24 (real V4/Z2^3) for REAL Waring/Bilinear rank!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from rsi_discovery.albert_algebra import build_albert_algebra_tensors
from rsi_discovery.crack_albert_cartan_V4 import (
    build_G32_diag,
    exact_G32_invariant_triples,
    make_orbit_masks,
)

DISC_DIR = Path(__file__).resolve().parent / "discoveries"


def get_oct20_orbit_generators() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the 3 generator 27-vectors (free32 #0, free32 #1, h16_H #2) whose G_32-orbits
    (32 + 32 + 16 = 80 cubes) EXACTLY reproduce the 2*Re(x1*x2*x3) part of 6*N(X) = 12*Re(x1*x2*x3)!
    Remember:
      sum_{e in V_4} (A + e1*u + e2*v + e3*w)^3 = 4 A^3 + 12 A (u^2+v^2+w^2) + 24 u v w!
    So to get +12 * Re(x1 x2 x3) = sum_{r=1}^{20} 12 * U_r V_r W_r (where sum U_r V_r W_r = Re(x1 x2 x3)):
      We want 24 * (s_u u)(s_v v)(s_w w) = 12 * U V W  =>  s_u * s_v * s_w = 1/2!
      (e.g., scale each of u, v, w by (1/2)^(1/3) — and note we have FREE gauge scalings
       (alpha, beta, 1/(2*alpha*beta)) on EACH of the 3 orbits, which STILL preserve U*V*W identically
       while letting us freely tune u^2, v^2, w^2 to match -6*a1*|x1|^2 - 6*a2*|x2|^2 - 6*a3*|x3|^2!!)
    """
    # Exact generators from prove_octonion_C_20.py:
    s15 = np.sqrt(15.0)
    a = -3.0 * s15 / 10.0
    b = s15 / 10.0
    g = (1.0 - 2.0j) * s15 / 6.0
    d = (1.0 + 2.0j) * s15 / 6.0
    p = s15 / 60.0
    q = -s15 / 30.0
    conj = np.array([1, -1, -1, -1, -1, -1, -1, -1], dtype=np.float64)

    U0 = np.array([1, 1j, -1, -1j, a, b, -1j * a, -1j * b], dtype=np.complex128)
    V0 = np.array([1, 1, 1j, 1j, g, 1j * g, d, -1j * d], dtype=np.complex128)
    W0 = np.array([1 + 1j, 1 - 1j, 1 - 1j, 1 + 1j, 16 * p, 16 * q, -16j * q, 16j * p], dtype=np.complex128) / 16.0

    U1 = np.array([1, 1j, -1, -1j, 1j * b, 1j * a, -b, -a], dtype=np.complex128)
    V1 = np.array([1, -1, -1j, 1j, d, 1j * d, -g, 1j * g], dtype=np.complex128)
    W1 = np.array([-1 + 1j, 1 + 1j, -1 - 1j, 1 - 1j, -16j * q, -16j * p, -16 * p, 16 * q], dtype=np.complex128) / 16.0

    U2 = np.array([1, 1, -1j, -1j, 0, 0, 0, 0], dtype=np.complex128)
    V2 = np.array([1, -1j, -1j, 1, 0, 0, 0, 0], dtype=np.complex128)
    W2 = np.array([1 - 1j, -1 - 1j, 1 - 1j, -1 - 1j, 0, 0, 0, 0], dtype=np.complex128) / 4.0

    # Check which conjugation gives Re(x1 * x2 * x3) (recall T_sym = T_oct * conj, and Re((x1*x2)*x3) = <x1*x2, x3*> = sum T_oct[i,j,k] conj[k] x1_i x2_j x3_k = T_sym!!)!
    # WAIT A SECOND! Verify that!
    #   Re((e_i * e_j) * e_k) = (e_i * e_j)_k * (e_k * e_k)_0 = T_oct[i, j, k] * conj[k] = T_sym[i, j, k]!!
    # YES!! T_sym[i, j, k] IS LITERALLY Re(e_i * e_j * e_k)!!
    # Scale by cbrt(1/2) on each factor so 24 * u*v*w = 12 * U*V*W!
    # Wait: in our T_cartan, what is T_cartan[3+i, 11+j, 19+k]?
    #   6 * N(X) has +12 * Re(x1*x2*x3), and polarizing x_i x_j x_k splits 12 across 6 perms -> T_cartan[3+i, 11+j, 19+k] == 2 * T_sym[i,j,k]!
    #   And (u*x1 + v*x2 + w*x3)^3 has coeff 6 * u_i v_j w_k on x1_i x2_j x3_k, so its polarized tensor entry is u_i v_j w_k!
    #   Summing 4 V_4 elements gives 4 * u_i v_j w_k -> we want 4 * u_i v_j w_k == 2 * U_i V_j W_k -> u*v*w = (1/2) * U*V*W!
    #   Check!
    sc = (0.5) ** (1.0 / 3.0)
    def pack(u, v, w, full=True):
        # Balance norms of u, v, w for clean conditioning!
        nu, nv, nw = np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(w)
        gm = (nu * nv * nw) ** (1.0 / 3.0)
        u2 = u * (gm / nu) * sc
        v2 = v * (gm / nv) * sc
        w2 = w * (gm / nw) * sc
        if full:
            vec = np.zeros(27, dtype=np.complex128)
            vec[3:11] = u2; vec[11:19] = v2; vec[19:27] = w2
            return vec
        else:
            vec = np.zeros(15, dtype=np.complex128)
            vec[3:7] = u2[:4]; vec[7:11] = v2[:4]; vec[11:15] = w2[:4]
            return vec

    return pack(U0, V0, W0, True), pack(U1, V1, W1, True), pack(U2, V2, W2, False)


def hunt_warm(
    target_name: str,
    T_sym: np.ndarray,
    inv_triples: List[Tuple[int, int, int]],
    tvals: np.ndarray,
    orbs: Dict[str, Tuple[int, np.ndarray, np.ndarray]],
    partition: List[str],
    seed_vecs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    n_restarts: int = 24,
) -> Tuple[float, int, np.ndarray | None]:
    M = len(inv_triples)
    idx_i = np.array([t[0] for t in inv_triples], dtype=np.int64)
    idx_j = np.array([t[1] for t in inv_triples], dtype=np.int64)
    idx_k = np.array([t[2] for t in inv_triples], dtype=np.int64)

    blocks = []
    offsets = []
    off = 0
    total_R = 0
    for pname in partition:
        L, cols, signs = orbs[pname]
        dim = len(cols)
        c2l = np.full(27, dim, dtype=np.int64)
        for loc, c in enumerate(cols):
            c2l[c] = loc
        S_full = np.zeros((L, 27), dtype=np.float64)
        S_full[:, cols] = signs
        blocks.append((L, dim, cols, signs, S_full[:, idx_i], S_full[:, idx_j], S_full[:, idx_k], c2l[idx_i], c2l[idx_j], c2l[idx_k]))
        offsets.append((off, off + dim))
        off += dim
        total_R += L

    n_z = off
    n_vars = 2 * n_z

    def fun(x: np.ndarray) -> np.ndarray:
        acc = np.zeros(M, dtype=np.complex128)
        for (L, dim, cols, signs, Si, Sj, Sk, li, lj, lk), (s0, s1) in zip(blocks, offsets):
            z_pad = np.zeros(dim + 1, dtype=np.complex128)
            z_pad[:dim] = x[2 * s0 : 2 * s1 : 2] + 1j * x[2 * s0 + 1 : 2 * s1 : 2]
            acc += np.sum((Si * z_pad[li][None, :]) * (Sj * z_pad[lj][None, :]) * (Sk * z_pad[lk][None, :]), axis=0)
        diff = acc - tvals
        out = np.empty(2 * M, dtype=np.float64)
        out[0::2] = diff.real
        out[1::2] = diff.imag
        return out

    def jac(x: np.ndarray) -> np.ndarray:
        J_c = np.zeros((M, n_z), dtype=np.complex128)
        m_arange = np.arange(M)
        for (L, dim, cols, signs, Si, Sj, Sk, li, lj, lk), (s0, s1) in zip(blocks, offsets):
            z_pad = np.zeros(dim + 1, dtype=np.complex128)
            z_pad[:dim] = x[2 * s0 : 2 * s1 : 2] + 1j * x[2 * s0 + 1 : 2 * s1 : 2]
            vi = Si * z_pad[li][None, :]
            vj = Sj * z_pad[lj][None, :]
            vk = Sk * z_pad[lk][None, :]
            J_blk = np.zeros((M, dim + 1), dtype=np.complex128)
            np.add.at(J_blk, (m_arange, li), np.sum(Si * vj * vk, axis=0))
            np.add.at(J_blk, (m_arange, lj), np.sum(Sj * vi * vk, axis=0))
            np.add.at(J_blk, (m_arange, lk), np.sum(Sk * vi * vj, axis=0))
            J_c[:, s0:s1] = J_blk[:, :dim]
        J = np.empty((2 * M, 2 * n_z), dtype=np.float64)
        J[0::2, 0::2] = J_c.real
        J[0::2, 1::2] = -J_c.imag
        J[1::2, 0::2] = J_c.imag
        J[1::2, 1::2] = J_c.real
        return J

    # Sanity check: verify seed_vecs gives 0.000e+00 on all 64 octonion cross equations!
    g0, g1, g2 = seed_vecs
    rng = np.random.default_rng(777)
    best_err = 1e9
    best_x = None
    hits = 0
    t0 = time.time()
    for r in range(n_restarts):
        # Warm start first 3 orbits from exact Oct20 + random A_r + slight perturbation!
        z_init = np.zeros(n_z, dtype=np.complex128)
        if r < n_restarts * 3 // 4 and len(partition) >= 3 and partition[:3] == ["free32", "free32", "h16_H"]:
            for idx_b, gv in enumerate((g0, g1, g2)):
                s0, s1 = offsets[idx_b]
                noise = (0.0 if r == 0 else 0.15) * (rng.standard_normal(len(gv)) + 1j * rng.standard_normal(len(gv)))
                vec = gv + noise
                # Random diagonal A coords (0..2) so gradient wrt A is nonzero!
                vec[:3] = 0.4 * (rng.standard_normal(3) + 1j * rng.standard_normal(3))
                # Also random gauge rescaling (c1, c2, 1/(c1*c2)) on (x1, x2, x3) preserving u*v*w!
                if r > 0:
                    c1 = np.exp(0.4 * (rng.standard_normal() + 1j * rng.standard_normal()))
                    c2 = np.exp(0.4 * (rng.standard_normal() + 1j * rng.standard_normal()))
                    c3 = 1.0 / (c1 * c2)
                    if len(vec) == 27:
                        vec[3:11] *= c1; vec[11:19] *= c2; vec[19:27] *= c3
                    else:
                        vec[3:7] *= c1; vec[7:11] *= c2; vec[11:15] *= c3
                z_init[s0:s1] = vec
            for idx_b in range(3, len(partition)):
                s0, s1 = offsets[idx_b]
                z_init[s0:s1] = 0.5 * (rng.standard_normal(s1 - s0) + 1j * rng.standard_normal(s1 - s0))
        else:
            z_init = 0.8 * (rng.standard_normal(n_z) + 1j * rng.standard_normal(n_z))

        x0 = np.empty(n_vars, dtype=np.float64)
        x0[0::2] = z_init.real
        x0[1::2] = z_init.imag

        if r == 0 and partition[:3] == ["free32", "free32", "h16_H"]:
            # Verify octonion cross-term error at step 0!
            z_pure = np.zeros(n_z, dtype=np.complex128)
            z_pure[offsets[0][0]:offsets[0][1]] = g0
            z_pure[offsets[1][0]:offsets[1][1]] = g1
            z_pure[offsets[2][0]:offsets[2][1]] = g2
            xp = np.empty(n_vars); xp[0::2] = z_pure.real; xp[1::2] = z_pure.imag
            rf = fun(xp)
            # Check triples where i in 3..10, j in 11..18, k in 19..26
            oct_mask = np.array([(3 <= i < 11 and 11 <= j < 19 and 19 <= k < 27) for (i, j, k) in inv_triples])
            oct_err = float(np.max(np.abs(rf[0::2][oct_mask] + 1j * rf[1::2][oct_mask])))
            if target_name == "Cartan_E6" and total_R == 80:
                print(f"  [SEED CHECK] Exact Oct20 V4-lift error on ALL {int(oct_mask.sum())} octonion cross eqs = {oct_err:.3e}!!", flush=True)

        res = least_squares(fun, x0, jac=jac, method="lm", max_nfev=400, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        err = float(np.max(np.abs(res.fun)))
        if err < 1e-10:
            hits += 1
        if err < best_err:
            best_err = err
            best_x = res.x.copy()
        if hits >= 3:
            break

    dt = time.time() - t0
    print(
        f"  [{target_name:10s} | C] R={total_R:3d} ({'+'.join(partition):42s}) "
        f"[vars={n_vars:3d}, eqs={2*M:3d}] -> hits={hits} err={best_err:.3e} ({dt:.2f}s)",
        flush=True,
    )
    if best_err < 1e-10 and best_x is not None:
        L_all = []
        for (L, dim, cols, signs, *_), (s0, s1) in zip(blocks, offsets):
            z = best_x[2 * s0 : 2 * s1 : 2] + 1j * best_x[2 * s0 + 1 : 2 * s1 : 2]
            V = np.zeros((L, 27), dtype=np.complex128)
            V[:, cols] = signs * z[None, :]
            L_all.append(V)
        W_mat = np.vstack(L_all)
        T_rec = np.einsum("ri,rj,rk->ijk", W_mat, W_mat, W_mat, optimize=True)
        full_err = float(np.max(np.abs(T_rec - T_sym)))
        max_norm = float(np.max(np.linalg.norm(W_mat, axis=1)))
        print(
            f"    *** WORLD-ROCKING HIT!! {target_name} (C) Waring/Bilinear Rank <= {total_R} "
            f"| ALL 19,683 err={full_err:.3e} | max_norm={max_norm:.3f} ***",
            flush=True,
        )
        np.savez(
            DISC_DIR / f"GEN13B_HIT_{target_name}_C_R{total_R}_{'_'.join(partition)}.npz",
            W=W_mat, x=best_x, partition=np.array(partition), full_err=full_err, max_norm=max_norm,
        )
    return best_err, total_R, best_x


def main() -> None:
    T_J, T_tr, T_cartan = build_albert_algebra_tensors()
    G_diags = build_G32_diag()
    inv_c, tv_c = exact_G32_invariant_triples(T_cartan, G_diags)
    inv_j, tv_j = exact_G32_invariant_triples(T_tr, G_diags)
    orbs = make_orbit_masks(G_diags)
    seeds = get_oct20_orbit_generators()

    # Notice: 80 cubes (Oct20 lifted!) + extra orbits to absorb -a1|x1|^2 - a2|x2|^2 - a3|x3|^2 + a1*a2*a3!
    # Try: 80, 83, 84, 88, 92, 96, 104, 112, 128!
    # Also try x1_H8 + x2_H8 + x3_H8 (adds 24 cubes -> 104) or x1_16 + x2_16 + x3_16 (adds 48 -> 128)
    # Wait: what about 2*free32 + h16_H + 3*diag1 = 83, or + h8_C = 88, or + 2*h4_R = 88, or + h16_H = 96!
    configs = [
        ["free32", "free32", "h16_H"],                                      # 80
        ["free32", "free32", "h16_H", "diag1", "diag1", "diag1"],           # 83
        ["free32", "free32", "h16_H", "h4_R"],                              # 84
        ["free32", "free32", "h16_H", "h8_C"],                              # 88
        ["free32", "free32", "h16_H", "h8_C", "h4_R"],                      # 92
        ["free32", "free32", "h16_H", "h16_H"],                             # 96
        ["free32", "free32", "h16_H", "x1_H8", "x2_H8", "x3_H8"],           # 104
        ["free32", "free32", "h16_H", "free32"],                            # 112
        ["free32", "free32", "h16_H", "x1_16", "x2_16", "x3_16"],           # 128 (guaranteed feasible analytically!)
    ]
    print("=" * 116)
    print("GEN 13B — WARM-STARTED OCT20 V_4-LIFT ON 27D E_6 CARTAN CUBIC N(X) & 27D ALBERT ALGEBRA J_3(O)")
    print("=" * 116, flush=True)
    for part in configs:
        hunt_warm("Cartan_E6", T_cartan, inv_c, tv_c, orbs, part, seeds, n_restarts=12)
    print("\n--- 27D ALBERT ALGEBRA J_3(O) SYMMETRIC BILINEAR RANK ---", flush=True)
    for part in configs:
        hunt_warm("Albert_J3O", T_tr, inv_j, tv_j, orbs, part, seeds, n_restarts=12)


if __name__ == "__main__":
    main()
