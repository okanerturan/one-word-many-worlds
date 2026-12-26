"""
Phase 3A: Controlled Zero-Strawman 2026 Optimizer Showdown on Apple M5 MLX GPU.
Automatically resumes from `results/optimizer_ablation_phase3a.json` if present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import MicroGPTConfig
from trainer import load_dataset, train_micro_llm

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds = load_dataset("wt103_bpe2048")
    cfg = MicroGPTConfig(
        vocab_size=2048,
        d_model=256,
        d_emb=256,
        n_heads=4,
        n_kv_heads=2,
        mlp_ratio=3.0,
        n_unique_layers=6,
        n_loops=1,
    )

    total_steps = 160  # 2.62M tokens (~65s/run)
    batch_size = 64
    seq_len = 256
    seed = 42

    experiments = [
        # --- Calibrated 2026 SOTA Baselines ---
        ("adamw_1.5e3",        "adamw",            1.5e-3, 0.0,   {}),
        ("adamw_3.0e3",        "adamw",            3.0e-3, 0.0,   {}),
        ("muon_030",           "muon",             4e-3,   0.030, {}),
        ("normuon_030",        "normuon",          4e-3,   0.030, {}),
        ("pe_normuon_030",     "pe_normuon",       4e-3,   0.030, {}),
        # --- Novel Zero-SVD Spectral / Preconditioned / Temporal Optimizers ---
        ("wiener_t20",         "wiener",           4e-3,   0.030, {"tau_rel": 0.20}),
        ("norwiener_t15",      "norwiener",        4e-3,   0.030, {"tau_rel": 0.15}),
        ("norwiener_t35",      "norwiener",        4e-3,   0.030, {"tau_rel": 0.35}),
        ("binor_pe",           "binor_pe",         4e-3,   0.030, {}),
        ("prewhite_pe",        "prewhite_pe",      4e-3,   0.030, {}),
        ("whiten_polar",       "whiten_polar",     4e-3,   0.030, {}),
        ("diag_white_pe",      "diag_white_pe",    4e-3,   0.030, {}),
        ("sharp_pe_normuon",   "sharp_pe_normuon", 4e-3,   0.030, {}),
        ("specblend_85",       "specblend",        4e-3,   0.030, {"blend_alpha": 0.85}),
        ("mars_pe",            "mars_pe_normuon",  4e-3,   0.030, {"mars_gamma": 0.025}),
        ("dual_pe",            "dual_pe_normuon",  4e-3,   0.030, {"slow_beta": 0.985, "slow_alpha": 0.40}),
        ("cautious_pe",        "pe_normuon",       4e-3,   0.030, {"cautious_wd": True}),
    ]

    out_path = RESULTS_DIR / "optimizer_ablation_phase3a.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done_names = {r["name"] for r in results}

    print(f"=== PHASE 3A OPTIMIZER SHOWDOWN ({total_steps} steps = {total_steps*batch_size*seq_len/1e6:.2f}M tokens, seed={seed}) ===", flush=True)
    for name, kind, lr, mlr, kw in experiments:
        if name in done_names:
            print(f">>> [{name}] already completed (skipping)", flush=True)
            continue
        print(f"\n>>> [{name}] kind={kind} lr={lr} mlr={mlr} kw={kw}", flush=True)
        _, summary = train_micro_llm(
            cfg=cfg,
            dataset=ds,
            optimizer_kind=kind,
            total_steps=total_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            lr=lr,
            matrix_lr=mlr,
            weight_decay=0.01,
            seed=seed,
            opt_kwargs=kw,
            eval_every=80,
            verbose=True,
        )
        rec = {
            "name": name,
            "kind": kind,
            "lr": lr,
            "matrix_lr": mlr,
            "opt_kwargs": kw,
            "params": summary["params"],
            "val_bpb": summary["final_val_bpb_fp32"],
            "val_loss": summary["final_val_loss_fp32"],
            "elapsed_s": summary["elapsed_s"],
            "tok_per_s": summary["tok_per_s"],
            "history": summary["history"],
        }
        results.append(rec)
        done_names.add(name)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n================ PHASE 3A LEADERBOARD (sorted by Exact Val BPB) ================", flush=True)
    base_names = {"adamw_1.5e3", "adamw_3.0e3", "muon_030", "normuon_030", "pe_normuon_030"}
    best_baseline = min(r["val_bpb"] for r in results if r["name"] in base_names)
    for rank, r in enumerate(sorted(results, key=lambda x: x["val_bpb"]), 1):
        delta = r["val_bpb"] - best_baseline
        tag = "BASE" if r["name"] in base_names else "NEW "
        print(
            f"  #{rank:2d} [{tag}] {r['name']:20s} | val_bpb={r['val_bpb']:.5f} ({delta:+.5f}) | "
            f"{r['tok_per_s']/1e3:5.1f}k tok/s | {r['elapsed_s']:5.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
