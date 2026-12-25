#!/usr/bin/env python3
"""
PRIME-INTELLECT FIRST AUTOCORRELATION INEQUALITY (C_1) — FAST DUAL-SIMPLEX L1-SLP
=================================================================================
Uses `highs-ds` (dual simplex) with <= 220 active rows (10x faster!) on strongly
asymmetric & zero-gap step profiles + warm-start from 1.511968, refining N=512 -> 1024 -> 2048
with ZERO-FLOAT-TRUST exact int64 certification saved at every resolution!
Targets: AlphaEvolve 1.50529 | TTT-Discover 1.50287 | Late-2026 Record 1.50266484
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path(__file__).resolve().parent


def eval_c1_vec(f: np.ndarray) -> np.ndarray:
    N = len(f)
    sf = float(np.sum(f))
    L = 1 << (2 * N - 1).bit_length()
    Ff = np.fft.rfft(f, L)
    return (2.0 * N / (sf * sf)) * np.fft.irfft(Ff * Ff, L)[: 2 * N - 1]


def exact_int64_certify_c1(f: np.ndarray, tag: str) -> float:
    N = len(f)
    Q = 1000000
    mx_f = float(np.max(f))
    F_int = np.maximum(0, np.rint((f / mx_f) * Q).astype(np.int64))
    sum_F = int(np.sum(F_int))
    exact_conv = np.convolve(F_int, F_int)
    max_conv = int(np.max(exact_conv))
    num = 2 * N * max_conv
    den = sum_F * sum_F
    cert = num / den
    print(f"  >>> [EXACT ZERO-FLOAT-TRUST INT64 C_1 CERT @ N={N} ({tag})]: {num} / {den} = {cert:.12f}", flush=True)
    out = {"N": N, "Q": Q, "exact_num": str(num), "exact_den": str(den), "certified_upper_bound": cert, "F_int": [int(x) for x in F_int]}
    (OUT_DIR / f"c1_l1_slp_N{N}_certified.json").write_text(json.dumps(out))
    canon = OUT_DIR / "c1_l1_slp_certified.json"
    if not canon.exists() or cert < json.loads(canon.read_text())["certified_upper_bound"]:
        canon.write_text(json.dumps(out))
    return cert


def c1_l1_slp_fast(f_init: np.ndarray, max_iters: int = 75, max_rows: int = 220, R_init: float = 25.0, tag: str = "") -> tuple[np.ndarray, float]:
    N = len(f_init)
    M = 2 * N - 1
    f = np.maximum(0.0, f_init.astype(np.float64))
    f *= N / float(np.sum(f))
    g = eval_c1_vec(f)
    cur_max = float(np.max(g))
    best_f, best_max = f.copy(), cur_max
    R = R_init

    c_obj = np.zeros(2 * N + 1, dtype=np.float64); c_obj[2 * N] = 1.0
    A_eq = np.zeros((1, 2 * N + 1), dtype=np.float64); A_eq[0, :N] = 1.0; A_eq[0, N : 2 * N] = -1.0
    b_eq = np.array([0.0], dtype=np.float64)
    l1_row = np.zeros((1, 2 * N + 1), dtype=np.float64); l1_row[0, : 2 * N] = 1.0
    sc = 4.0 / N
    L_fft = 1 << (2 * N - 1).bit_length()
    t_lv = time.time()

    for it in range(max_iters):
        order = np.argsort(g)[::-1]
        k_act = min(max_rows, max(140, int(np.sum(g >= cur_max - 4e-3))))
        act_idx = order[:k_act]

        J = np.zeros((k_act, N), dtype=np.float64)
        for r_i, k in enumerate(act_idx):
            k = int(k)
            i0, i1 = max(0, k - (N - 1)), min(N, k + 1)
            if i0 < i1:
                J[r_i, i0:i1] = sc * f[k - i0 : (k - i1 if k - i1 >= 0 else None) : -1]

        A_ub = np.vstack([np.hstack([J, -J, -np.ones((k_act, 1), dtype=np.float64)]), l1_row])
        b_ub = np.concatenate([-g[act_idx], [R]])
        bounds = [(0.0, None) for _ in range(N)] + [(0.0, float(max(0.0, f[i]))) for i in range(N)] + [(None, None)]

        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
        if not res.success:
            R *= 0.5
            if R < 1e-6: break
            continue

        df = res.x[:N] - res.x[N : 2 * N]
        lp_pred = float(res.x[2 * N])
        if np.sum(np.abs(df)) < 1e-12: break

        Ff = np.fft.rfft(f, L_fft); Fdf = np.fft.rfft(df, L_fft)
        d1 = (4.0 / N) * np.fft.irfft(Ff * Fdf, L_fft)[:M]
        d2 = (2.0 / N) * np.fft.irfft(Fdf * Fdf, L_fft)[:M]

        best_a = 0.0; best_trial = cur_max
        for a in (1.0, 0.85, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02, 0.008, 0.002):
            v = float(np.max(g + a * d1 + (a * a) * d2))
            if v < best_trial:
                best_trial = v; best_a = a

        if best_a > 0.0 and best_trial < cur_max - 1e-12:
            f = np.maximum(0.0, f + best_a * df)
            f *= N / float(np.sum(f))
            g = eval_c1_vec(f)
            cur_max = float(np.max(g))
            if cur_max < best_max: best_max = cur_max; best_f = f.copy()
            if best_a >= 0.7: R = min(R * 1.4, 0.35 * N)
            elif best_a < 0.2: R *= 0.6
        else:
            R *= 0.45
            if R < 1e-6: break

        if it % 10 == 0 or it == max_iters - 1:
            print(f"    [{tag} N={N:4d} it={it:2d} ({time.time()-t_lv:5.1f}s)] val={cur_max:.10f} (lp={lp_pred:.10f}, R={R:.2e}, a={best_a:.2f}, nnz={int(np.sum(f>1e-5))})", flush=True)
        if cur_max - lp_pred < 1e-7 and it > 15:
            break
    return best_f, best_max


def main() -> None:
    t0 = time.time()
    print("============================================================================================================")
    print("PRIME-INTELLECT FIRST AUTOCORRELATION (C_1) — FAST DUAL-SIMPLEX L1-SLP (ASYMMETRIC STEP EXPLORER)")
    print("Targets: AlphaEvolve 1.50529 | TTT-Discover 1.50287 | Late-2026 Record 1.50266484")
    print("============================================================================================================")
    # Known C1 < 1.505 structure: strongly asymmetric with high spike at x=0, zero gap near [0.15, 0.35],
    # rising step in middle, small tail near x=1! Test 4 strongly asymmetric profiles @ N=256 (blazingly fast!)!
    N0 = 256
    x = np.linspace(0.0, 1.0, N0)
    rng = np.random.default_rng(2026)
    seeds = [
        # Cloninger-Steinerberger / AlphaEvolve strongly asymmetric 1-sided horn + interior steps!
        ("left_horn_gap", np.where((x > 0.14) & (x < 0.30), 0.0, 2.5 * np.exp(-x / 0.04) + 0.6 * (x > 0.30) * (1.2 - 0.8 * x))),
        ("right_heavy",   np.where((x > 0.55) & (x < 0.72), 0.0, 0.4 + 2.0 * np.exp(-(1.0 - x) / 0.05) + 0.8 * (x < 0.2))),
        ("sawtooth_3",    np.where(x < 0.12, 3.0, np.where(x < 0.32, 0.0, np.where(x < 0.65, 1.2, np.where(x < 0.80, 0.0, 1.8))))),
        ("warm_1.5119",   np.array(json.loads(Path("/Users/okan/code/one-word-many-worlds/prime_intellect/accelerate_lbfgs/c1_lbfgs_cert.json").read_text())["F_int"], dtype=np.float64).reshape(N0, -1).mean(axis=1)),
    ]
    cands = []
    for nm, f0 in seeds:
        print(f"\n  --- C1 Fast L1-SLP '{nm}' @ N={N0} ---", flush=True)
        fo, vo = c1_l1_slp_fast(f0, max_iters=80, max_rows=200, R_init=20.0, tag=nm[:10])
        cands.append((vo, fo, nm))
    cands.sort(key=lambda t: t[0])
    print("\n  [C1 Summary @ N=256]:")
    for vo, fo, nm in cands:
        print(f"    {nm:14s}: {vo:.10f} (nnz={int(np.sum(fo>1e-5))}/{N0})")

    f_cur = cands[0][1]
    exact_int64_certify_c1(f_cur, "N256")
    for N_next, iters, r0 in [(512, 65, 15.0), (1024, 55, 12.0), (2048, 35, 10.0)]:
        f_cur, _ = c1_l1_slp_fast(np.repeat(f_cur, 2), max_iters=iters, max_rows=210, R_init=r0, tag="C1-DS")
        exact_int64_certify_c1(f_cur, f"N{N_next}")
    print(f"\n[C1 ALL STAGES DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
