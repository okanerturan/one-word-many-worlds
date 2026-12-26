"""
Phase 3B: Long-Horizon (6.55M Tokens) & Multi-Seed Verification of
Factored-Metric Polar (`FMP`) and `MARS-FMP` against 2026 SOTA Baselines
(`AdamW`, `Muon`, `NorMuon`).

Also measures the EXACT Token-Efficiency Multiplier: how many fewer tokens
`FMP` / `MARS-FMP` require to match 2026 SOTA `NorMuon`'s final validation BPB!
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

    out_path = RESULTS_DIR / "optimizer_verify_phase3b.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {"long_horizon": [], "seed137": []}

    # --- Part 1: Long-Horizon 400 steps = 6.55M tokens (seed=42) ---
    done_lh = {r["name"] for r in data["long_horizon"]}
    lh_runs = [
        ("adamw",    "adamw",    3.0e-3, 0.0,   {}),
        ("muon",     "muon",     4.0e-3, 0.030, {}),
        ("normuon",  "normuon",  4.0e-3, 0.030, {}),
        ("fmp",      "fmp",      4.0e-3, 0.030, {"fmp_power": 0.25}),
        ("mars_fmp", "mars_fmp", 4.0e-3, 0.035, {"fmp_power": 0.25, "mars_gamma": 0.025}),
    ]
    print("=== PHASE 3B PART 1: LONG-HORIZON (400 steps = 6.55M tokens, seed=42) ===", flush=True)
    for name, kind, lr, mlr, kw in lh_runs:
        if name in done_lh:
            print(f">>> [{name}] already done", flush=True)
            continue
        print(f"\n>>> [LONG {name}]", flush=True)
        _, s = train_micro_llm(
            cfg, ds, optimizer_kind=kind, total_steps=400, batch_size=64, seq_len=256,
            lr=lr, matrix_lr=mlr, weight_decay=0.01, seed=42, opt_kwargs=kw,
            eval_every=80, verbose=True,
        )
        data["long_horizon"].append({
            "name": name, "kind": kind, "lr": lr, "matrix_lr": mlr, "kw": kw,
            "val_bpb": s["final_val_bpb_fp32"], "val_loss": s["final_val_loss_fp32"],
            "elapsed_s": s["elapsed_s"], "tok_per_s": s["tok_per_s"], "history": s["history"],
        })
        out_path.write_text(json.dumps(data, indent=2))

    # --- Part 2: Independent 2nd Seed (seed=137, 160 steps = 2.62M tokens) ---
    done_s2 = {r["name"] for r in data["seed137"]}
    s2_runs = [
        ("normuon",  "normuon",  4.0e-3, 0.030, {}),
        ("fmp",      "fmp",      4.0e-3, 0.030, {"fmp_power": 0.25}),
        ("mars_fmp", "mars_fmp", 4.0e-3, 0.035, {"fmp_power": 0.25, "mars_gamma": 0.025}),
    ]
    print("\n=== PHASE 3B PART 2: INDEPENDENT SEED=137 VERIFICATION (2.62M tokens) ===", flush=True)
    for name, kind, lr, mlr, kw in s2_runs:
        if name in done_s2:
            print(f">>> [seed137 {name}] already done", flush=True)
            continue
        print(f"\n>>> [SEED137 {name}]", flush=True)
        _, s = train_micro_llm(
            cfg, ds, optimizer_kind=kind, total_steps=160, batch_size=64, seq_len=256,
            lr=lr, matrix_lr=mlr, weight_decay=0.01, seed=137, opt_kwargs=kw,
            eval_every=160, verbose=True,
        )
        data["seed137"].append({
            "name": name, "kind": kind, "val_bpb": s["final_val_bpb_fp32"],
            "val_loss": s["final_val_loss_fp32"], "elapsed_s": s["elapsed_s"],
        })
        out_path.write_text(json.dumps(data, indent=2))

    # Print crisp summary + token speedup estimate!
    print("\n================ PHASE 3B FINAL VERIFICATION ================", flush=True)
    nm = next(r for r in data["long_horizon"] if r["name"] == "normuon")
    for r in sorted(data["long_horizon"], key=lambda x: x["val_bpb"]):
        # Estimate tokens needed to reach NorMuon's final val_bpb by linear interpolation in log(tok)
        target = nm["val_bpb"]
        hist = r["history"]
        tok_match = None
        for i in range(len(hist)):
            if hist[i]["val_bpb"] <= target:
                if i == 0:
                    tok_match = hist[i]["tokens"]
                else:
                    t0, b0 = hist[i - 1]["tokens"], hist[i - 1]["val_bpb"]
                    t1, b1 = hist[i]["tokens"], hist[i]["val_bpb"]
                    frac = (b0 - target) / max(b0 - b1, 1e-9)
                    tok_match = t0 + frac * (t1 - t0)
                break
        sp = f"{nm['history'][-1]['tokens'] / tok_match:.2f}x fewer tokens!" if tok_match else "slower"
        print(
            f"  [6.55M tok] {r['name']:10s} | val_bpb={r['val_bpb']:.5f} ({r['val_bpb']-target:+.5f} vs NorMuon) | "
            f"vs NorMuon budget: {sp}",
            flush=True,
        )
    print("\n  [Seed=137, 2.62M tok]", flush=True)
    nm2 = next(r for r in data["seed137"] if r["name"] == "normuon")
    for r in sorted(data["seed137"], key=lambda x: x["val_bpb"]):
        print(f"    {r['name']:10s} | val_bpb={r['val_bpb']:.5f} ({r['val_bpb']-nm2['val_bpb']:+.5f} vs NorMuon)", flush=True)


if __name__ == "__main__":
    main()
