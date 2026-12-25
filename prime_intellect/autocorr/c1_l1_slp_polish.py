#!/usr/bin/env python3
"""
PRIME-INTELLECT FIRST AUTOCORRELATION INEQUALITY (C_1) — L1-TRUST-REGION ACTIVE-SET HiGHS SLP
=============================================================================================
Warm-starts from our verified 1.511968144549 solution (N=16,384) + diverse zero-gap asymmetric
seeds, and applies Exact L1-Trust-Region Sequential Linear Programming (sum |df_i| <= R) with
EXACT 2-FFT quadratic line search!
  Targets: AlphaEvolve 1.50529 | TTT-Discover 1.50287 | Late-2026 Record 1.50266484
Ends with ZERO-FLOAT-TRUST exact int64 certification!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path(__file__).resolve().parent


def eval_c1_vec(f: np.ndarray) -> np.ndarray:
    """Exact normalized autoconvolution g[0..2N-2] = 2N * (f * f) / (sum f)^2."""
    N = len(f)
    sf = float(np.sum(f))
    L = 1 << (2 * N - 1).bit_length()
    Ff = np.fft.rfft(f, L)
    c = np.fft.irfft(Ff * Ff, L)[: 2 * N - 1]
    return (2.0 * N / (sf * sf)) * c


def eval_c1_max(f: np.ndarray) -> float:
    return float(np.max(eval_c1_vec(f)))


def c1_l1_slp(
    f_init: np.ndarray, max_iters: int = 80, active_k: int = 320, R_init: float = 8.0, verbose: bool = True
) -> tuple[np.ndarray, float]:
    """
    Exact L1-trust-region Active-Set HiGHS SLP on simplex { f >= 0, sum(f) = N }:
      With sum(f) = N constant (sum(p - m) == 0), g[k] = (2/N) * (f * f)[k]!
      Linearization: dg[k]/df[i] = (4/N) * f[k - i]  (0 <= k-i < N)!
      Exact quadratic step: g(f + a*df) = g(f) + a * (4/N)(f * df) + a^2 * (2/N)(df * df)!
    """
    N = len(f_init)
    M = 2 * N - 1
    f = np.maximum(0.0, f_init.astype(np.float64))
    f *= N / float(np.sum(f))
    g = eval_c1_vec(f)
    cur_max = float(np.max(g))
    best_f = f.copy()
    best_max = cur_max
    R = R_init

    c_obj = np.zeros(2 * N + 1, dtype=np.float64)
    c_obj[2 * N] = 1.0
    A_eq = np.zeros((1, 2 * N + 1), dtype=np.float64)
    A_eq[0, :N] = 1.0
    A_eq[0, N : 2 * N] = -1.0
    b_eq = np.array([0.0], dtype=np.float64)
    l1_row = np.zeros((1, 2 * N + 1), dtype=np.float64)
    l1_row[0, : 2 * N] = 1.0

    for it in range(max_iters):
        order = np.argsort(g)[::-1]
        k_act = min(M, max(active_k, int(np.sum(g >= cur_max - 8e-3))))
        k_act = min(k_act, 650)
        act_idx = order[:k_act]

        J = np.zeros((k_act, N), dtype=np.float64)
        sc = 4.0 / N
        for r_i, k in enumerate(act_idx):
            k = int(k)
            i0 = max(0, k - (N - 1))
            i1 = min(N, k + 1)
            if i0 < i1:
                # f[k - i] for i in [i0, i1)
                J[r_i, i0:i1] = sc * f[k - i0 : (k - i1 if k - i1 >= 0 else None) : -1]

        A_ub = np.vstack([
            np.hstack([J, -J, -np.ones((k_act, 1), dtype=np.float64)]),
            l1_row,
        ])
        b_ub = np.concatenate([-g[act_idx], [R]])
        bounds = [(0.0, None) for _ in range(N)] + [(0.0, float(max(0.0, f[i]))) for i in range(N)] + [(None, None)]

        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            R *= 0.5
            if R < 1e-6:
                break
            continue

        df = res.x[:N] - res.x[N : 2 * N]
        lp_pred = float(res.x[2 * N])
        if np.sum(np.abs(df)) < 1e-12:
            break

        # EXACT 2-FFT quadratic line search!
        L = 1 << (2 * N - 1).bit_length()
        Ff = np.fft.rfft(f, L)
        Fdf = np.fft.rfft(df, L)
        d1 = (4.0 / N) * np.fft.irfft(Ff * Fdf, L)[:M]
        d2 = (2.0 / N) * np.fft.irfft(Fdf * Fdf, L)[:M]

        best_a = 0.0
        best_trial = cur_max
        for a in (1.0, 0.85, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02, 0.008, 0.002):
            v = float(np.max(g + a * d1 + (a * a) * d2))
            if v < best_trial:
                best_trial = v
                best_a = a

        if best_a > 0.0 and best_trial < cur_max - 1e-12:
            f = np.maximum(0.0, f + best_a * df)
            f *= N / float(np.sum(f))
            g = eval_c1_vec(f)
            cur_max = float(np.max(g))
            if cur_max < best_max:
                best_max = cur_max
                best_f = f.copy()
            if best_a >= 0.7:
                R = min(R * 1.4, 0.35 * N)
            elif best_a < 0.2:
                R *= 0.6
        else:
            R *= 0.4
            if R < 1e-6:
                break

        if verbose and (it % 10 == 0 or it == max_iters - 1):
            print(f"    [C1 L1-SLP N={N} it={it:2d}] val={cur_max:.10f} (lp_pred={lp_pred:.10f}, R={R:.2e}, a={best_a:.2f}, nnz={int(np.sum(f>1e-5))})", flush=True)

    return best_f, best_max


def main() -> None:
    t0 = time.time()
    print("============================================================================================================")
    print("PRIME-INTELLECT FIRST AUTOCORRELATION INEQUALITY (C_1) — L1-TRUST-REGION ACTIVE-SET HiGHS SLP")
    print("Warm-starting from 1.511968 + diverse asymmetric zero-gap seeds -> Targeting AlphaEvolve 1.50529 -> 1.50287!")
    print("============================================================================================================")

    # Load our verified N=16384 C1 solution!
    src = Path("/Users/okan/code/one-word-many-worlds/prime_intellect/accelerate_lbfgs/c1_lbfgs_cert.json")
    d = json.loads(src.read_text())
    f16k = np.array(d["F_int"], dtype=np.float64)
    f512 = f16k.reshape(512, 32).mean(axis=1)

    x = np.linspace(0.0, 1.0, 512)
    rng = np.random.default_rng(2026)
    seeds = [
        ("warm_1.5119", f512),
        ("arcsine_gap", np.where((x > 0.28) & (x < 0.46), 0.0, 1.0 / np.sqrt(x * (1.0 - x) + 0.01))),
        ("asym_horns", 0.4 / np.sqrt(x + 0.015) + 0.15 / np.sqrt(1.015 - x) + 0.4 * np.cos(4 * np.pi * x) + 0.5),
        ("multi_gap_6", np.where(((x > 0.18) & (x < 0.30)) | ((x > 0.62) & (x < 0.72)), 0.0, 1.0 + 0.8 * rng.random(512))),
        ("uniform_jit", 1.0 + 0.3 * rng.random(512)),
    ]

    results = []
    for name, f0 in seeds:
        print(f"\n  --- C1 L1-SLP seed '{name}' @ N=512 (init={eval_c1_max(np.maximum(0.0, f0)):.8f}) ---", flush=True)
        fo, vo = c1_l1_slp(np.maximum(0.0, f0), max_iters=80, active_k=300, R_init=25.0, verbose=True)
        results.append((vo, fo, name))

    results.sort(key=lambda t: t[0])
    print("\n  [Summary @ N=512]:")
    for vo, fo, nm in results:
        print(f"    {nm:14s}: {vo:.10f} (nnz={int(np.sum(fo > 1e-5))}/512)")

    # Refine winner through N = 1024 -> 2048 -> 4096!
    f_best = results[0][1]
    for N_next, iters, r0 in [(1024, 65, 25.0), (2048, 50, 30.0), (4096, 35, 35.0)]:
        f_up = np.repeat(f_best, 2)
        print(f"\n  >>> Refining C1 winner @ N={N_next} (init={eval_c1_max(f_up):.10f})...", flush=True)
        f_best, v_best = c1_l1_slp(f_up, max_iters=iters, active_k=450, R_init=r0, verbose=True)

    # ZERO-FLOAT-TRUST EXACT INT64 CERTIFICATION!
    N = len(f_best)
    Q = 1000000
    mx_f = float(np.max(f_best))
    F_int = np.maximum(0, np.rint((f_best / mx_f) * Q).astype(np.int64))
    sum_F = int(np.sum(F_int))
    # Exact int64 convolution (max entry: 4096 * 10^12 = 4.1e15 << 9.2e18!)
    exact_conv = np.convolve(F_int, F_int)
    max_conv = int(np.max(exact_conv))
    num = 2 * N * max_conv
    den = sum_F * sum_F
    cert_c1 = num / den

    print(f"\n[ZERO-FLOAT-TRUST EXACT INT64 C_1 L1-SLP CERTIFICATE (N={N}, Q={Q})]:")
    print(f"  Exact Rational Upper Bound: {num} / {den} = {cert_c1:.12f}")
    print(f"  vs AlphaEvolve (1.50529) | TTT-Discover (1.50287) | Late-2026 (1.50266484) | elapsed={time.time()-t0:.1f}s")

    out = {
        "N": N,
        "Q": Q,
        "exact_num": str(num),
        "exact_den": str(den),
        "certified_upper_bound": cert_c1,
        "F_int": [int(x) for x in F_int],
    }
    (OUT_DIR / "c1_l1_slp_certified.json").write_text(json.dumps(out))
    print(f"  Saved -> {OUT_DIR / 'c1_l1_slp_certified.json'}")


if __name__ == "__main__":
    main()
