"""
Step 6: Cross-Dataset Generalization Verification on Canonical Byte-Level `enwik8`!
(Vocab = 256 raw UTF-8 bytes, bytes_per_token = 1.0000, 90M / 5M / 5M canonical split!)

Verifies that our `LoopEngram-ECSQ` Parameter-Golf breakthrough generalizes cleanly
outside BPE tokenization and outside WikiText-103:
  - Evaluates EXACT reloaded-from-disk `.zst` artifact BPB on the FULL 5,000,000-byte
    canonical `enwik8` validation split AND FULL 5,000,000-byte test split!
  - Compares against 2026 SOTA `ModernGPT + AdamW` and `ModernGPT + NorMuon` (both
    Int8 `zstd-19` and Int4 PTQ `zstd-19`) at identical token budget (`400 steps = 6.55M bytes`).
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
    ds = load_dataset("enwik8")
    total_steps = 400  # 400 * 64 * 256 = 6,553,600 bytes
    batch_size = 64
    seq_len = 256
    seed = 42

    specs = [
        ("ModernGPT+AdamW", "enwik8_AdamW_6L_d256",
         MicroGPTConfig(vocab_size=256, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
         "adamw", 3e-3, 0.0, 0.0, 0.0, 0.0, 8, 8, False),
        ("SOTA_Dense+NorMuon", "enwik8_SOTA_S_3L_d192",
         MicroGPTConfig(vocab_size=256, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=3, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),
        ("SOTA_Dense+NorMuon", "enwik8_SOTA_L_6L_d256",
         MicroGPTConfig(vocab_size=256, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
         "normuon", 4e-3, 0.030, 0.0, 0.0, 0.0, 8, 8, False),
        ("LoopEngram-ECSQ-LP", "enwik8_LoopEngram_1MB",
         MicroGPTConfig(vocab_size=256, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=16384, ngram_dim=16),
         "normuon", 4e-3, 0.030, 0.65, 0.48, 0.90, 0, 0, True),
        ("Dense-ECSQ-LP", "enwik8_DenseECSQ_1.8MB",
         MicroGPTConfig(vocab_size=256, d_model=256, d_emb=256, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=8, n_loops=1),
         "normuon", 4e-3, 0.030, 0.65, 0.48, 0.0, 0, 0, True),
    ]

    out_path = RESULTS_DIR / "pareto_enwik8_verify.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    print(f"=== STEP 6: CROSS-DATASET BYTE-LEVEL enwik8 VERIFICATION ({total_steps*batch_size*seq_len/1e6:.2f}M bytes) ===", flush=True)
    for (curve, name, cfg, opt, lr, mlr, ew, ee, eng, wb, eb, save_zst) in specs:
        if name in done:
            print(f">>> [{name}] already done", flush=True)
            continue
        print(f"\n>>> [{curve}] {name}", flush=True)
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
            qat_start_frac=0.90,
            eval_every=200,
            val_max_tokens=500000,
            verbose=True,
        )
        save_p = (ARTIFACTS_DIR / f"{name}.zst") if save_zst else None
        # Evaluate on FULL 5,000,000-byte val & FULL 5,000,000-byte test splits!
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
        extra_ptq4 = None
        if curve == "SOTA_Dense+NorMuon":
            art4 = export_and_verify_artifact(model, ds, weight_bits=4, emb_bits=6, optimize_clip=True, seq_len=seq_len, eval_test=True)
            extra_ptq4 = {
                "total_artifact_mb": art4["total_artifact_mb"],
                "reloaded_val_bpb": art4["reloaded_val_bpb"],
                "reloaded_test_bpb": art4["reloaded_test_bpb"],
                "bits_per_param_disk": art4["bits_per_param_disk"],
            }
        rec = {
            "curve": curve,
            "name": name,
            "unique_params": summary["params"],
            "n_unique_layers": cfg.n_unique_layers,
            "n_eff_layers": cfg.n_eff_layers,
            "d_model": cfg.d_model,
            "optimizer": opt,
            "total_artifact_bytes": art["total_artifact_bytes"],
            "total_artifact_mb": art["total_artifact_mb"],
            "bits_per_param_disk": art["bits_per_param_disk"],
            "reloaded_val_bpb": art["reloaded_val_bpb"],
            "reloaded_test_bpb": art["reloaded_test_bpb"],
            "quant_drop_bpb": art["reloaded_val_bpb"] - summary["final_val_bpb_fp32"],
            "elapsed_s": summary["elapsed_s"],
            "ptq4_baseline": extra_ptq4,
        }
        print(
            f"  [VERIFIED enwik8 5M/5M] {name:24s} | {rec['total_artifact_mb']:5.3f} MB ({rec['bits_per_param_disk']:.2f} bpp) | "
            f"VAL={rec['reloaded_val_bpb']:.5f} | TEST={rec['reloaded_test_bpb']:.5f}",
            flush=True,
        )
        results.append(rec)
        done.add(name)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n================ STEP 6 BYTE-LEVEL enwik8 SUMMARY (FULL 5M VAL / 5M TEST) ================", flush=True)
    for r in sorted(results, key=lambda x: x["total_artifact_mb"]):
        print(
            f"  [{r['curve']:18s}] {r['name']:24s} | {r['total_artifact_mb']:5.3f} MB | "
            f"VAL={r['reloaded_val_bpb']:.5f} | TEST={r['reloaded_test_bpb']:.5f} | {r['bits_per_param_disk']:.2f} bpp",
            flush=True,
        )


if __name__ == "__main__":
    main()
