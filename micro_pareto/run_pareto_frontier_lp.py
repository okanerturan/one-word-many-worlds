"""
Step 5B: Upgraded `LoopEngram-ECSQ (Late-Polish 90%)` Curve on WikiText-103 BPE-2048 (8.19M tokens).

Key Scientific Discovery from Step 5A + Ablation:
  Activating coarse ECSQ at 65% blunted the cosine LR cooldown (+0.03-0.06 BPB lost),
  while pure PT-ECSQ suffered +0.061 BPB quantization shock.
  Late-Stage ECSQ Polish (`qat_start_frac = 0.90`, final 50 steps) preserves the full
  continuous cosine cooldown AND achieves bit-exact (`drop = +-0.00002`) 3.0-3.2 bpp
  `zstd -19` FSE compression!

Runs ONLY the 4 `LoopEngram-ECSQ-LatePolish` points (0.5 MB, 1.0 MB, 2.0 MB, 3.2 MB)
and merges them with the saved 8 baselines in `results/pareto_frontier_wt103.json`!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import MicroGPTConfig
from trainer import export_and_verify_artifact, load_dataset, train_micro_llm

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds = load_dataset("wt103_bpe2048")
    total_steps = 500  # 8,192,000 tokens (EXACT match with Step 5 baselines!)
    batch_size = 64
    seq_len = 256
    seed = 42

    specs = [
        ("LoopEngram_LP_0.5MB",
         MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=2, n_loops=4, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=8192, ngram_dim=16),
         0.65, 0.48, 0.90, True),
        ("LoopEngram_LP_1.0MB",
         MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=16384, ngram_dim=16),
         0.65, 0.48, 0.90, True),
        ("LoopEngram_LP_2.0MB",
         MicroGPTConfig(vocab_size=2048, d_model=384, d_emb=384, n_heads=6, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=24576, ngram_dim=16),
         0.62, 0.46, 0.88, True),
        ("LoopEngram_LP_3.3MB",
         MicroGPTConfig(vocab_size=2048, d_model=384, d_emb=384, n_heads=6, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=5, n_loops=2, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=32768, ngram_dim=16),
         0.56, 0.44, 0.85, False),
    ]

    out_path = RESULTS_DIR / "pareto_frontier_wt103_lp.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    print(f"=== STEP 5B: LoopEngram-ECSQ LATE-POLISH (90%) PARETO CURVE (8.19M tokens, seed={seed}) ===", flush=True)
    for (name, cfg, ew, ee, eng, save_zst) in specs:
        if name in done:
            print(f">>> [{name}] already done", flush=True)
            continue
        print(f"\n>>> [{name}] unique={cfg.n_unique_layers} eff={cfg.n_eff_layers} d={cfg.d_model} ng={cfg.ngram_buckets} ecsq=({ew},{ee},{eng})", flush=True)
        model, summary = train_micro_llm(
            cfg=cfg,
            dataset=ds,
            optimizer_kind="normuon",
            total_steps=total_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            lr=4e-3,
            matrix_lr=0.030,
            weight_decay=0.01,
            seed=seed,
            qat_ecsq_step=ew,
            qat_ecsq_emb_step=ee,
            qat_ecsq_ngram_step=eng,
            qat_start_frac=0.90,
            eval_every=250,
            verbose=True,
        )
        save_p = (ARTIFACTS_DIR / f"{name}.zst") if save_zst else None
        art = export_and_verify_artifact(
            model, ds,
            ecsq_step=ew, ecsq_emb_step=ee, ecsq_ngram_step=eng,
            seq_len=seq_len, eval_test=True, save_path=save_p,
        )
        block_params = sum(int(p.size) for _, p in __import__("mlx.utils").utils.tree_flatten(model.blocks[0].parameters()))
        eff_params = summary["params"] + block_params * (cfg.n_eff_layers - cfg.n_unique_layers)
        rec = {
            "curve": "LoopEngram-ECSQ-LP",
            "name": name,
            "unique_params": summary["params"],
            "effective_params": eff_params,
            "n_unique_layers": cfg.n_unique_layers,
            "n_eff_layers": cfg.n_eff_layers,
            "d_model": cfg.d_model,
            "ngram_buckets": cfg.ngram_buckets,
            "optimizer": "normuon",
            "total_artifact_bytes": art["total_artifact_bytes"],
            "total_artifact_mb": art["total_artifact_mb"],
            "bits_per_param_disk": art["bits_per_param_disk"],
            "reloaded_val_bpb": art["reloaded_val_bpb"],
            "reloaded_test_bpb": art["reloaded_test_bpb"],
            "quant_drop_bpb": art["reloaded_val_bpb"] - summary["final_val_bpb_fp32"],
            "elapsed_s": summary["elapsed_s"],
            "tok_per_s": summary["tok_per_s"],
            "cfg": cfg.to_dict(),
        }
        print(
            f"  [VERIFIED DISK] {name:20s} | {rec['total_artifact_mb']:5.3f} MB ({rec['bits_per_param_disk']:.2f} bpp) | "
            f"VAL={rec['reloaded_val_bpb']:.5f} | TEST={rec['reloaded_test_bpb']:.5f} | drop={rec['quant_drop_bpb']:+.5f}",
            flush=True,
        )
        results.append(rec)
        done.add(name)
        out_path.write_text(json.dumps(results, indent=2))

    # Print unified Pareto table comparing against ALL baselines!
    base = json.loads((RESULTS_DIR / "pareto_frontier_wt103.json").read_text())
    all_pts = []
    for r in base:
        if r["curve"] != "LoopEngram-ECSQ":
            all_pts.append((r["curve"], r["name"], r["total_artifact_mb"], r["reloaded_val_bpb"], r["reloaded_test_bpb"], r["bits_per_param_disk"]))
            if r.get("ptq4_baseline"):
                p4 = r["ptq4_baseline"]
                all_pts.append(("SOTA_Dense+PTQ4", r["name"] + "_PTQ4", p4["total_artifact_mb"], p4["reloaded_val_bpb"], p4["reloaded_test_bpb"], p4["bits_per_param_disk"]))
    for r in results:
        all_pts.append((r["curve"], r["name"], r["total_artifact_mb"], r["reloaded_val_bpb"], r["reloaded_test_bpb"], r["bits_per_param_disk"]))

    print("\n================ UNIFIED PARETO FRONTIER (WikiText-103 BPE-2048, 8.19M tok) ================", flush=True)
    for curve, name, mb, vb, tb, bpp in sorted(all_pts, key=lambda x: x[2]):
        print(f"  [{curve:19s}] {name:22s} | {mb:5.3f} MB | VAL={vb:.5f} | TEST={tb:.5f} | {bpp:.2f} bpp", flush=True)


if __name__ == "__main__":
    main()
