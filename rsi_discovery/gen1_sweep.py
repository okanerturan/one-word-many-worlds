#!/usr/bin/env python3
"""
RSI Gen 1 — Apple M5 Metal 4 GPU + 10-Core AMX Float64 LM World-Record Sweep!
==============================================================================
Hunts strictly below standing 2026 published world records across 8 frontier bilinear
algebras (Real R and Complex C), immediately attempting 100% Exact Rational Krawczyk
Interval Certification on every finite-norm exact hit and persisting every certified
world record to `rsi_discovery/discoveries/`!
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from rsi_discovery.krawczyk_cert import certify_krawczyk_complex, certify_krawczyk_real
from rsi_discovery.tensors import get_frontier_tensor

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "metal_opt" / "m5_tensor_engine"
DISC_DIR = ROOT / "discoveries"
DISC_DIR.mkdir(parents=True, exist_ok=True)


def run_gpu_lm(
    T: np.ndarray,
    rank: int,
    is_complex: bool = False,
    restarts: int = 2048,
    gpu_steps: int = 6000,
    polish: int = 96,
    lm_iters: int = 220,
    lr: float = 0.03,
    wd: float = 0.0002,
    norm_cap: float = 25.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    du, dv, dw = T.shape
    lines = [
        f"dims {du} {dv} {dw}",
        f"rank {rank}",
        f"restarts {restarts}",
        f"gpu_steps {gpu_steps}",
        f"polish {polish}",
        f"lm_iters {lm_iters}",
        f"complex {1 if is_complex else 0}",
        f"lr {lr}",
        f"wd {wd}",
        f"norm_cap {norm_cap}",
        f"seed {seed}",
    ]
    for i in range(du):
        for j in range(dv):
            for k in range(dw):
                if T[i, j, k] != 0:
                    lines.append(f"e {i} {j} {k} {int(T[i, j, k])}")
    proc = subprocess.run([str(BIN)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    return json.loads(proc.stdout.strip())


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 130)
    print("RSI GEN 1: APPLE M5 METAL 4 GPU + 10-CORE AMX FLOAT64 LM — HUNTING BELOW 2026 WORLD RECORDS!")
    print("=" * 130)
    print(f"  {'Target':18s} | {'Field':2s} | {'Try R':5s} | {'2026 Rec':8s} | {'GPU L2':9s} | {'LM maxRes':9s} | {'Norm':6s} | {'Hits':4s} | {'Time':6s} | {'KRAWCZYK EXACT PROOF'}")
    print("  " + "-" * 126)

    # Carefully ordered from highest-probability world-record shots!
    # (name, is_complex, ranks_descending, restarts, gpu_steps, polish, lm_iters, wd)
    campaigns = [
        ("octonion",        False, [24, 23, 22],     2048, 7000, 128, 240, 0.0002),
        ("cross7d",         False, [18, 17, 16],     2048, 7000, 128, 240, 0.0002),
        ("cross7d",         True,  [16, 15],         1536, 6000,  96, 220, 0.0002),
        ("sl3_lie",         False, [19, 18, 17, 16], 2048, 6000, 128, 240, 0.0002),
        ("dual_quaternion", False, [23, 22, 21],     2048, 6000,  96, 240, 0.0003),
        ("split_octonion",  False, [20],             2048, 7000, 128, 240, 0.0002),
        ("octonion",        True,  [20],             1536, 6000,  96, 220, 0.0002),
        ("so5_lie",         False, [30, 26, 24],     1024, 5000,  64, 200, 0.0002),
        ("matmul_3x3",      False, [22],             1536, 6000,  96, 240, 0.0002),
    ]

    log_rows: List[Dict[str, Any]] = []
    certified_records: List[Dict[str, Any]] = []

    for name, is_c, ranks, restarts, gsteps, polish, lmit, wd in campaigns:
        T, meta = get_frontier_tensor(name)
        du, dv, dw = T.shape
        rec_key = "record_C" if is_c else "record_R"
        rec_val = meta.get(rec_key, "?")
        field_s = "C" if is_c else "R"

        for r in ranks:
            res = run_gpu_lm(
                T, rank=r, is_complex=is_c, restarts=restarts, gpu_steps=gsteps,
                polish=polish, lm_iters=lmit, lr=0.03, wd=wd, norm_cap=25.0,
                seed=30000 + r * 97 + (1 if is_c else 0),
            )
            cert_str = "—"
            cert_obj = None
            if res["lm_best_max_res"] < 1e-10:
                p = np.array(res["params"], dtype=np.float64)
                nu, nv, nw = r * du, r * dv, r * dw
                Nc = nu + nv + nw
                if not is_c:
                    U = p[:nu].reshape(r, du)
                    V = p[nu:nu + nv].reshape(r, dv)
                    W = p[nu + nv:].reshape(r, dw)
                    cert_obj = certify_krawczyk_real(T, U, V, W)
                else:
                    re_p, im_p = p[:Nc], p[Nc:]
                    U = (re_p[:nu] + 1j * im_p[:nu]).reshape(r, du)
                    V = (re_p[nu:nu + nv] + 1j * im_p[nu:nu + nv]).reshape(r, dv)
                    W = (re_p[nu + nv:] + 1j * im_p[nu + nv:]).reshape(r, dw)
                    cert_obj = certify_krawczyk_complex(T, U, V, W)

                if cert_obj.get("certified"):
                    cert_str = f"CERTIFIED!! r={cert_obj['certified_radius_r']:.1e} a={cert_obj['contraction_alpha']:.1e} cond={cert_obj['jacobian_cond']:.1e}"
                    # IMMEDIATELY SAVE CERTIFIED DISCOVERY TO DISK!
                    save_p = DISC_DIR / f"CERTIFIED_{name}_{field_s}_R{r}.json"
                    with open(save_p, "w") as f:
                        json.dump({
                            "name": name, "title": meta["title"], "field": field_s, "rank": r,
                            "standing_2026_record": rec_val, "source": meta["source"],
                            "krawczyk_certificate": cert_obj,
                            "engine_stats": {k: v for k, v in res.items() if k != "params"},
                            "params": res["params"],
                        }, f, indent=2)
                    certified_records.append({"name": name, "field": field_s, "rank": r, "prev_record": rec_val, "file": str(save_p)})
                else:
                    cert_str = f"UNVERIFIED: {cert_obj.get('reason', 'L0=' + str(cert_obj.get('exact_L_0')))[:48]}"

            row = {
                "name": name, "field": field_s, "rank": r, "record_2026": rec_val,
                "gpu_ms": res["gpu_ms"], "lm_ms": res["lm_ms"], "total_ms": res["total_ms"],
                "gpu_best_l2": res["gpu_best_l2"], "lm_best_max_res": res["lm_best_max_res"],
                "best_max_norm": res["best_max_norm"], "exact_hits": res["exact_hits"],
                "krawczyk": cert_obj,
            }
            log_rows.append(row)
            print(
                f"  {name:18s} | {field_s:2s} | {r:5d} | {str(rec_val):8s} | {res['gpu_best_l2']:9.2e} | "
                f"{res['lm_best_max_res']:9.2e} | {res['best_max_norm']:6.2f} | {res['exact_hits']:4d} | "
                f"{res['total_ms']/1000:5.1f}s | {cert_str}"
            )
            # If we couldn't even reach < 1e-4 at rank r, don't waste time on strictly smaller ranks in Gen 1!
            if res["lm_best_max_res"] > 1e-3:
                break

    out_p = ROOT / "gen1_sweep_results.json"
    with open(out_p, "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 2), "rows": log_rows, "certified_records": certified_records}, f, indent=2)
    print("\n" + "=" * 130)
    print(f"GEN 1 SWEEP COMPLETE in {time.perf_counter() - t0:.1f}s | CERTIFIED NEW RECORDS: {len(certified_records)}")
    for cr in certified_records:
        print(f"  >>> BREAKTHROUGH: {cr['name']} over {cr['field']}: NEW RANK {cr['rank']} (2026 record was {cr['prev_record']}) -> {cr['file']}")
    print("=" * 130)


if __name__ == "__main__":
    main()
