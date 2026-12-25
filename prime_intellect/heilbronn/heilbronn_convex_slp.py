#!/usr/bin/env python3
"""
Exact Active-Set HiGHS SLP + Basin-Hopping + ZERO-FLOAT-TRUST Exact Fraction Certifier
for Heilbronn's Convex Region Problem (n = 13, 14) & Unit Square Problem (n = 14)!
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog


def convex_hull_indices_exact(pts: List[Tuple[Fraction, Fraction]]) -> List[int]:
    """Andrew's monotone chain using 100% exact Fraction cross products (zero float trust!)."""
    order = sorted(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
    def cross(o: int, a: int, b: int) -> Fraction:
        return (pts[a][0] - pts[o][0]) * (pts[b][1] - pts[o][1]) - (pts[a][1] - pts[o][1]) * (pts[b][0] - pts[o][0])
    lower: List[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    upper: List[int] = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


def convex_hull_2area_float(pts: np.ndarray) -> Tuple[float, List[int]]:
    n = len(pts)
    order = sorted(range(n), key=lambda i: (pts[i, 0], pts[i, 1]))
    def cross(o: int, a: int, b: int) -> float:
        return float((pts[a, 0] - pts[o, 0]) * (pts[b, 1] - pts[o, 1]) - (pts[a, 1] - pts[o, 1]) * (pts[b, 0] - pts[o, 0]))
    lower: List[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0.0:
            lower.pop()
        lower.append(i)
    upper: List[int] = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0.0:
            upper.pop()
        upper.append(i)
    hull = lower[:-1] + upper[:-1]
    a2 = 0.0
    m = len(hull)
    for k in range(m):
        u, v = hull[k], hull[(k + 1) % m]
        a2 += pts[u, 0] * pts[v, 1] - pts[v, 0] * pts[u, 1]
    return abs(float(a2)), hull


def eval_score(pts: np.ndarray, domain: int) -> Tuple[float, float, List[int]]:
    n = len(pts)
    min_a2 = 1e9
    for i, j, k in combinations(range(n), 3):
        a2 = abs((pts[j, 0] - pts[i, 0]) * (pts[k, 1] - pts[i, 1]) - (pts[k, 0] - pts[i, 0]) * (pts[j, 1] - pts[i, 1]))
        if a2 < min_a2:
            min_a2 = a2
    if domain == 0:
        d2, hull = convex_hull_2area_float(pts)
        return min_a2 / max(d2, 1e-12), d2, hull
    return min_a2 * 0.5, 2.0, []


def slp_polish(pts_init: np.ndarray, domain: int, max_iters: int = 160) -> Tuple[float, np.ndarray]:
    pts = np.array(pts_init, dtype=np.float64).copy()
    n = len(pts)
    triples = list(combinations(range(n), 3))
    cur_score, d2, hull = eval_score(pts, domain)
    if domain == 0 and d2 > 1e-9:
        # Normalize hull area to 1.0 (so 2*Area_hull = 2.0)
        pts = (pts - pts.mean(axis=0)) * np.sqrt(2.0 / d2)
        cur_score, d2, hull = eval_score(pts, domain)
    rho = 0.025
    c = np.zeros(2 * n + 1, dtype=np.float64)
    c[-1] = -1.0

    for _ in range(max_iters):
        if rho < 1e-13:
            break
        cur_score, d2, hull = eval_score(pts, domain)
        inv_d = 1.0 / d2
        # Hull 2*Area gradient (for quotient rule on convex region!)
        g_hull = np.zeros(2 * n, dtype=np.float64)
        if domain == 0:
            m = len(hull)
            for idx_h in range(m):
                prev_h = hull[(idx_h - 1) % m]
                cur_h  = hull[idx_h]
                nxt_h  = hull[(idx_h + 1) % m]
                g_hull[2 * cur_h]     = pts[nxt_h, 1] - pts[prev_h, 1]
                g_hull[2 * cur_h + 1] = pts[prev_h, 0] - pts[nxt_h, 0]

        rows = []
        rhs = []
        thr = cur_score + max(0.006, 3.0 * rho)
        for i, j, k in triples:
            xi, yi = pts[i]
            xj, yj = pts[j]
            xk, yk = pts[k]
            det = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi)
            a2 = abs(det)
            sc = a2 * inv_d
            if sc <= thr:
                sgn = (1.0 if det >= 0.0 else -1.0) * inv_d
                row = np.zeros(2 * n + 1, dtype=np.float64)
                row[2 * i]     = -sgn * (yj - yk)
                row[2 * i + 1] = -sgn * (xk - xj)
                row[2 * j]     = -sgn * (yk - yi)
                row[2 * j + 1] = -sgn * (xi - xk)
                row[2 * k]     = -sgn * (yi - yj)
                row[2 * k + 1] = -sgn * (xj - xi)
                if domain == 0:
                    # Quotient rule: -(d(a2)/d2 - (sc/d2)*d(d2)) . dP + t <= sc
                    row[: 2 * n] += (sc * inv_d) * g_hull
                row[-1] = 1.0
                rows.append(row)
                rhs.append(sc)

        bounds = []
        for i in range(n):
            if domain == 1:
                bounds.append((max(-rho, -pts[i, 0]), min(rho, 1.0 - pts[i, 0])))
                bounds.append((max(-rho, -pts[i, 1]), min(rho, 1.0 - pts[i, 1])))
            else:
                bounds.append((-rho, rho))
                bounds.append((-rho, rho))
        bounds.append((cur_score - 1e-6, 0.2))

        res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
        if not res.success or (res.x[-1] - cur_score) < 1e-15:
            rho *= 0.45
            continue

        dp = res.x[: 2 * n].reshape(n, 2)
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            cand = pts + alpha * dp
            if domain == 1:
                cand = np.clip(cand, 0.0, 1.0)
            nv, nd2, _ = eval_score(cand, domain)
            if nv > cur_score + 1e-15:
                pts = cand
                if domain == 0 and nd2 > 1e-9:
                    pts = (pts - pts.mean(axis=0)) * np.sqrt(2.0 / nd2)
                cur_score = nv
                rho = min(0.035, rho * 1.25) if alpha == 1.0 else rho * 0.7
                accepted = True
                break
        if not accepted:
            rho *= 0.45

    return cur_score, pts


def worker(args: Tuple[int, np.ndarray, int, int]) -> Tuple[float, np.ndarray]:
    idx, pts0, domain, n_hops = args
    rng = np.random.default_rng(314159 + idx * 10007)
    best_v, best_p = slp_polish(pts0, domain, max_iters=140)
    for h in range(n_hops):
        scale = 0.04 if h < n_hops // 2 else 0.015
        cand = best_p.copy()
        k_move = int(rng.integers(1, 4))
        chosen = rng.choice(len(cand), size=k_move, replace=False)
        cand[chosen] += rng.normal(0.0, scale, size=(k_move, 2))
        if domain == 1:
            cand = np.clip(cand, 0.0, 1.0)
        v, p = slp_polish(cand, domain, max_iters=110)
        if v > best_v:
            best_v, best_p = v, p
    return slp_polish(best_p, domain, max_iters=220)


def exact_certify(pts: np.ndarray, domain: int, Q: int = 10**11) -> Fraction:
    frac_pts: List[Tuple[Fraction, Fraction]] = []
    for x, y in pts:
        a = int(round(float(x) * Q))
        b = int(round(float(y) * Q))
        if domain == 1:
            a = max(0, min(Q, a))
            b = max(0, min(Q, b))
        frac_pts.append((Fraction(a, Q), Fraction(b, Q)))
    n = len(frac_pts)
    min_a2: Fraction | None = None
    for i, j, k in combinations(range(n), 3):
        xi, yi = frac_pts[i]
        xj, yj = frac_pts[j]
        xk, yk = frac_pts[k]
        a2 = abs((xj - xi) * (yk - yi) - (xk - xi) * (yj - yi))
        if min_a2 is None or a2 < min_a2:
            min_a2 = a2
    assert min_a2 is not None
    if domain == 0:
        hull = convex_hull_indices_exact(frac_pts)
        m = len(hull)
        h2 = sum(
            frac_pts[hull[k]][0] * frac_pts[hull[(k + 1) % m]][1]
            - frac_pts[hull[(k + 1) % m]][0] * frac_pts[hull[k]][1]
            for k in range(m)
        )
        return min_a2 / abs(h2)
    return min_a2 / 2


def main() -> None:
    in_path = Path(sys.argv[1])
    n_hops = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    blob = json.loads(in_path.read_text())
    domain = int(blob["domain"])
    n = int(blob["n"])
    basins = [np.array(b["pts"], dtype=np.float64) for b in blob["basins"]]

    t0 = time.perf_counter()
    tasks = [(i, basins[i], domain, n_hops) for i in range(min(100, len(basins)))]
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(worker, tasks))
    res.sort(key=lambda x: x[0], reverse=True)
    dt = time.perf_counter() - t0

    dname = "CONVEX-REGION" if domain == 0 else "UNIT-SQUARE"
    print(f"===============================================================================================")
    print(f"HEILBRONN {dname} n={n} — 10-CORE EXACT HiGHS SLP + BASIN-HOPPING ({len(tasks)} basins in {dt:.1f}s)")
    print(f"===============================================================================================")
    for rk, (v, _) in enumerate(res[:8], 1):
        print(f"  Rank #{rk:2d}: {v:.15f}")

    best_v, best_p = res[0]
    exact_q = exact_certify(best_p, domain, Q=10**11)
    print(f"\n[ZERO-FLOAT-TRUST EXACT FRACTION CERTIFICATE]: {float(exact_q):.16f} ({exact_q.numerator}/{exact_q.denominator})")

    out_p = in_path.parent / f"heilbronn_{'convex' if domain==0 else 'square'}_n{n}_certified.json"
    out_p.write_text(json.dumps({
        "domain": dname,
        "n": n,
        "exact_value_float": float(exact_q),
        "exact_num": str(exact_q.numerator),
        "exact_den": str(exact_q.denominator),
        "pts": best_p.tolist(),
    }, indent=2))
    print(f"  Saved exact certificate -> {out_p}")


if __name__ == "__main__":
    main()
