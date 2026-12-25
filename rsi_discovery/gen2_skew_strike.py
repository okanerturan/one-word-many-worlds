#!/usr/bin/env python3
"""
RSI Gen 2 — Skew-Symmetric Paired Apple M5 Metal 4 GPU + AMX Float64 LM + Exact Rational Krawczyk!
==================================================================================================
Exploits exact antisymmetry T_{i,j,k} = -T_{j,i,k} via paired rank R = 2P parameterization:
    T_{i,j,k} = sum_{p=1}^P (u_{p,i} v_{p,j} - v_{p,i} u_{p,j}) * w_{p,k}
Collapses equations from d^3 -> d*(d-1)/2 * d so Exact Rational Krawczyk is FULL-RANK!

Targets:
  - 7D G2 Cross Product (d=7): P=9 -> R=18 (BEATS 2026 record 19!), P=8 -> R=16!
  - Lie Bracket sl_3    (d=8): P=10 -> R=20, P=9 -> R=18 (BEATS 2026 record 20 by 2!)
  - Lie Bracket so_5   (d=10): P=16, 15, 14, 13, 12 -> R=32..24 (uncharted 10D simple Lie algebra!)
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from rsi_discovery.krawczyk_skew import certify_krawczyk_skew_real, expand_paired_to_full
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
SKEW_BIN = ROOT / "metal_opt" / "m5_skew_engine"
DISC_DIR = ROOT / "discoveries"
DISC_DIR.mkdir(parents=True, exist_ok=True)


def run_skew(T: np.ndarray, P: int, restarts: int, gpu_steps: int, polish: int, lm_iters: int, wd: float, seed: int) -> Dict[str, Any]:
    d = T.shape[0]
    lines = [
        f"dim {d}", f"pairs {P}", f"restarts {restarts}", f"gpu_steps {gpu_steps}",
        f"polish {polish}", f"lm_iters {lm_iters}", "lr 0.03", f"wd {wd}", "norm_cap 25.0", f"seed {seed}",
    ]
    for i in range(d):
        for j in range(d):
            for k in range(d):
                if T[i, j, k] != 0:
                    lines.append(f"e {i} {j} {k} {int(T[i, j, k])}")
    proc = subprocess.run([str(SKEW_BIN)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    return json.loads(proc.stdout.strip())


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 130)
    print("RSI GEN 2: SKEW-SYMMETRIC PAIRED METAL 4 GPU + AMX LM -> 100% EXACT RATIONAL KRAWCZYK CERTIFICATION!")
    print("=" * 130)
    print(f"  {'Target':14s} | {'P->R':7s} | {'2026 Rec':8s} | {'GPU L2':9s} | {'LM maxRes':9s} | {'Norm':6s} | {'Hits':4s} | {'Time':6s} | {'EXACT RATIONAL KRAWCZYK PROOF'}")
    print("  " + "-" * 126)

    jobs = [
        ("cross7d", [9, 8],             4096, 8000, 128, 400, 0.0002),
        ("sl3_lie", [10, 9],            4096, 8000, 128, 450, 0.0002),
        ("so5_lie", [16, 15, 14, 13, 12], 3072, 7000, 128, 400, 0.0002),
    ]

    certified: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    for name, p_list, restarts, gsteps, polish, lmit, wd in jobs:
        T, meta = get_frontier_tensor(name)
        d = T.shape[0]
        rec = meta.get("record_R", "uncharted")
        for P in p_list:
            res = run_skew(T, P=P, restarts=restarts, gpu_steps=gsteps, polish=polish, lm_iters=lmit, wd=wd, seed=50000 + P * 131)
            cert_s = "—"
            cert_obj = None
            if res["lm_best_max_res"] < 1e-10:
                arr = np.array(res["params"], dtype=np.float64)
                nu = P * d
                U = arr[:nu].reshape(P, d)
                V = arr[nu:2 * nu].reshape(P, d)
                W = arr[2 * nu:].reshape(P, d)
                # Double-check FULL d^3 exact tensor reconstruction!
                Uf, Vf, Wf = expand_paired_to_full(U, V, W)
                full_err = float(np.max(np.abs(np.einsum("ri,rj,rk->ijk", Uf, Vf, Wf) - T)))
                cert_obj = certify_krawczyk_skew_real(T, U, V, W)
                cert_obj["full_d3_flt_residual"] = full_err
                if cert_obj.get("certified"):
                    cert_s = f"CERTIFIED!! R_R<={2*P} | r={cert_obj['certified_radius_r']:.1e} a={cert_obj['contraction_alpha']:.1e} cond={cert_obj['jacobian_cond']:.1e}"
                    save_p = DISC_DIR / f"CERTIFIED_{name}_R_skew_R{2*P}.json"
                    with open(save_p, "w") as f:
                        json.dump({
                            "name": name, "title": meta["title"], "field": "R",
                            "form": "skew_paired_2P", "pairs_P": P, "rank": 2 * P,
                            "standing_2026_record": rec, "source": meta["source"],
                            "krawczyk_certificate": cert_obj,
                            "engine_stats": {k: v for k, v in res.items() if k != "params"},
                            "U_pairs": U.tolist(), "V_pairs": V.tolist(), "W_pairs": W.tolist(),
                        }, f, indent=2)
                    certified.append({"name": name, "rank": 2 * P, "prev": rec, "file": str(save_p), "cert": cert_obj})
                else:
                    cert_s = f"UNVERIFIED: {cert_obj.get('reason', 'L0=' + str(cert_obj.get('exact_L_0')))[:50]}"

            print(
                f"  {name:14s} | {P:2d}->{2*P:2d}  | {str(rec):8s} | {res['gpu_best_l2']:9.2e} | "
                f"{res['lm_best_max_res']:9.2e} | {res['best_max_norm']:6.2f} | {res['exact_hits']:4d} | "
                f"{res['total_ms']/1000:5.1f}s | {cert_s}"
            )
            all_rows.append({"name": name, "P": P, "R": 2 * P, "res": {k: v for k, v in res.items() if k != "params"}, "krawczyk": cert_obj})
            if res["lm_best_max_res"] > 1e-2:
                break

    with open(ROOT / "gen2_skew_results.json", "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 2), "rows": all_rows, "certified": certified}, f, indent=2)
    print("\n" + "=" * 130)
    print(f"GEN 2 SKEW STRIKE COMPLETE in {time.perf_counter() - t0:.1f}s | RIGOROUSLY CERTIFIED RESULTS: {len(certified)}")
    for c in certified:
        print(f"  >>> CERTIFIED THEOREM: {c['name']} R_R <= {c['rank']} (prev 2026 record: {c['prev']}) -> {c['file']}")
    print("=" * 130)


if __name__ == "__main__":
    main()
