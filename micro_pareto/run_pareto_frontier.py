"""
Step 5: Complete Controlled 3-Curve Parameter-Golf Pareto Frontier on WikiText-103 BPE-2048!

Budget: Identical 500 steps x (B=64, T=256) = 8,192,000 tokens per model, seed=42.
Verification: EVERY model is serialized to compressed `.zst` (level 19), exact bytes
              on disk are measured INCLUDING the 30,102-byte SentencePiece tokenizer,
              and BOTH exact Validation BPB (394,485 tok) AND held-out Test BPB
              (447,755 tok) are evaluated strictly AFTER reloading from disk!

Three Pareto Curves Compared:
  1. ModernGPT-2026 + AdamW (Int8 zstd-19)      — Standard modern baseline
  2. ModernGPT-2026 + NorMuon (Int8 zstd-19)    — 2026 SOTA dense micro-LLM (0.65 MB -> 6.4 MB!)
  3. LoopEngram-ECSQ + NorMuon (ECSQ zstd-19)   — Our Parameter-Golf Breakthrough:
     Looped Weight Sharing + Per-Pass Modulators & Dense-Pass-Mix + Mini-Engram Bigram/Trigram
     Hash Table + Bit-Exact Unclipped Rate-Distortion ECSQ-QAT (0.55 MB -> 3.4 MB!)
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
    total_steps = 500  # 500 * 64 * 256 = 8,192,000 tokens!
    batch_size = 64
    seq_len = 256
    seed = 42

    # (curve, name, cfg, opt, lr, mlr, ecsq_w, ecsq_e, ecsq_ng, wbits, ebits, save_zst)
    specs = [
        # === CURVE 1: ModernGPT-2026 + AdamW (Int8 zstd-19) ===
        ("ModernGPT+AdamW", "AdamW_S_3L_d192",
         MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=3, n_loops=1),
         "adamw", 3e-3, 0.0, 0.0, 0.0, 0.0, 8, 8, False),
        ("ModernGPT+AdamW", "AdamW_M_6L_d192",
         MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
         "adamw", 3e-3, 0.0, 0.0, 0.0, 0.0, 8, 8, False),
        ("ModernGPT+AdamW", "AdamW_L_6L_d256",
         MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
         "adamw", 3e-3, 0.0, 0.0, 0.0, 0.0, 8, 8, False),

        # === CURVE 2: 2026 SOTA Dense ModernGPT + NorMuon (Int8 zstd-19) ===
        ("SOTA_Dense+NorMuon", "SOTA_XS_3L_d128",
         MicroGPTConfig(vocab_size=2048, d_model=128, d_emb=128, n_heads=2, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),
        ("SOTA_Dense+NorMuon", "SOTA_S_3L_d192",
         MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=3, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),
        ("SOTA_Dense+NorMuon", "SOTA_M_6L_d192",
         MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),
        ("SOTA_Dense+NorMuon", "SOTA_L_6L_d256",
         MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),
        ("SOTA_Dense+NorMuon", "SOTA_XL_5L_d384",
         MicroGPTConfig(vocab_size=2048, d_model=384, d_emb=384, n_heads=6, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=5, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),

        # === CURVE 3: OUR BREAKTHROUGH — LoopEngram-ECSQ + NorMuon (Bit-Exact ECSQ zstd-19) ===
        ("LoopEngram-ECSQ", "LoopEngram_0.5MB",
         MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=2, n_loops=4, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=8192, ngram_dim=16),
         "normuon", 4e-3, 0.030, 0.72, 0.52, 0.95, 0, 0, True),
        ("LoopEngram-ECSQ", "LoopEngram_1.0MB",
         MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=16384, ngram_dim=16),
         "normuon", 4e-3, 0.030, 0.70, 0.50, 0.95, 0, 0, True),
        ("LoopEngram-ECSQ", "LoopEngram_2.0MB",
         MicroGPTConfig(vocab_size=2048, d_model=384, d_emb=384, n_heads=6, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=24576, ngram_dim=16),
         "normuon", 4e-3, 0.030, 0.70, 0.50, 0.95, 0, 0, True),
        ("LoopEngram-ECSQ", "LoopEngram_3.3MB",
         MicroGPTConfig(vocab_size=2048, d_model=384, d_emb=384, n_heads=6, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=5, n_loops=2, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=32768, ngram_dim=16),
         "normuon", 4e-3, 0.030, 0.62, 0.45, 0.90, 0, 0, False),
    ]

    out_path = RESULTS_DIR / "pareto_frontier_wt103.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    print(f"=== STEP 5: 3-CURVE PARAMETER-GOLF PARETO FRONTIER ({total_steps*batch_size*seq_len/1e6:.2f}M tokens, seed={seed}) ===", flush=True)
    for (curve, name, cfg, opt, lr, mlr, ew, ee, eng, wb, eb, save_zst) in specs:
        if name in done:
            print(f">>> [{name}] already done", flush=True)
            continue
        print(f"\n>>> [{curve}] {name} | unique={cfg.n_unique_layers} eff={cfg.n_eff_layers} d={cfg.d_model} ng={cfg.ngram_buckets}", flush=True)
        model, summary = train_micro_llm(
            cfg=cfg,
            dataset=ds,
            optimizer_kind=opt,
            total_steps=total_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            lr=lr,
            matrix_lr=mlr,
            weight_decay=0.01,
            seed=seed,
            qat_ecsq_step=ew,
            qat_ecsq_emb_step=ee,
            qat_ecsq_ngram_step=eng,
            qat_start_frac=0.65,
            eval_every=250,
            verbose=True,
        )
        save_p = (ARTIFACTS_DIR / f"{name}.zst") if save_zst else None
        art = export_and_verify_artifact(
            model,
            ds,
            weight_bits=wb,
            emb_bits=eb,
            ecsq_step=ew,
            ecsq_emb_step=ee,
            ecsq_ngram_step=eng,
            seq_len=seq_len,
            eval_test=True,
            save_path=save_p,
        )
        # Also evaluate Int4 PTQ size for SOTA_Dense models as a fair strong-compression baseline check!
        extra_ptq4 = None
        if curve == "SOTA_Dense+NorMuon":
            art4 = export_and_verify_artifact(model, ds, weight_bits=4, emb_bits=6, optimize_clip=True, seq_len=seq_len, eval_test=True)
            extra_ptq4 = {
                "total_artifact_mb": art4["total_artifact_mb"],
                "reloaded_val_bpb": art4["reloaded_val_bpb"],
                "reloaded_test_bpb": art4["reloaded_test_bpb"],
                "bits_per_param_disk": art4["bits_per_param_disk"],
            }

        # Effective parameters (accounting for depth recurrence)
        block_params = sum(int(p.size) for _, p in __import__("mlx.utils").utils.tree_flatten(model.blocks[0].parameters()))
        eff_params = summary["params"] + block_params * (cfg.n_eff_layers - cfg.n_unique_layers)

        rec = {
            "curve": curve,
            "name": name,
            "unique_params": summary["params"],
            "effective_params": eff_params,
            "n_unique_layers": cfg.n_unique_layers,
            "n_eff_layers": cfg.n_eff_layers,
            "d_model": cfg.d_model,
            "ngram_buckets": cfg.ngram_buckets,
            "optimizer": opt,
            "total_artifact_bytes": art["total_artifact_bytes"],
            "total_artifact_mb": art["total_artifact_mb"],
            "bits_per_param_disk": art["bits_per_param_disk"],
            "reloaded_val_bpb": art["reloaded_val_bpb"],
            "reloaded_test_bpb": art["reloaded_test_bpb"],
            "quant_drop_bpb": art["reloaded_val_bpb"] - summary["final_val_bpb_fp32"],
            "elapsed_s": summary["elapsed_s"],
            "tok_per_s": summary["tok_per_s"],
            "ptq4_baseline": extra_ptq4,
            "cfg": cfg.to_dict(),
        }
        print(
            f"  [VERIFIED DISK] {name:20s} | {rec['total_artifact_mb']:5.3f} MB ({rec['bits_per_param_disk']:.2f} bpp) | "
            f"VAL_BPB={rec['reloaded_val_bpb']:.5f} | TEST_BPB={rec['reloaded_test_bpb']:.5f} | drop={rec['quant_drop_bpb']:+.5f}",
            flush=True,
        )
        if extra_ptq4:
            print(
                f"     [+PTQ4 ref]  {name:20s} | {extra_ptq4['total_artifact_mb']:5.3f} MB ({extra_ptq4['bits_per_param_disk']:.2f} bpp) | "
                f"VAL_BPB={extra_ptq4['reloaded_val_bpb']:.5f} | TEST_BPB={extra_ptq4['reloaded_test_bpb']:.5f}",
                flush=True,
            )
        results.append(rec)
        done.add(name)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n================ STEP 5 COMPLETE PARETO FRONTIER (WikiText-103 BPE-2048, 8.19M tok) ================", flush=True)
    for r in sorted(results, key=lambda x: x["total_artifact_mb"]):
        print(
            f"  [{r['curve']:18s}] {r['name']:18s} | {r['total_artifact_mb']:5.3f} MB | "
            f"{r['unique_params']/1e6:4.2f}M/{r['effective_params']/1e6:5.2f}M eff | "
            f"VAL={r['reloaded_val_bpb']:.5f} | TEST={r['reloaded_test_bpb']:.5f} | {r['bits_per_param_disk']:.2f} bpp",
            flush=True,
        )


if __name__ == "__main__":
    main()
