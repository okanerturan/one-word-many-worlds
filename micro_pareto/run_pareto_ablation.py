"""
Step 4: Controlled Component-by-Component Parameter-Golf Ablation Ladder at Fixed ~1.0 MB Disk Budget!

Every single architectural, algebraic, quantization, and optimizer component is isolated
one-by-one against a strong 2026 SOTA `ModernGPT + NorMuon` baseline at identical token
budget (`300 steps x 64 x 256 = 4.92M tokens`, `seed=42`) on `WikiText-103 BPE-2048`.

ZERO theoretical size estimates: EVERY model is serialized to `.zst` (level 19),
exact disk bytes are counted INCLUDING the 30,102-byte SentencePiece tokenizer,
and Validation BPB is measured strictly AFTER reloading the model from disk!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import MicroGPTConfig
from trainer import export_and_verify_artifact, load_dataset, train_micro_llm

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ds = load_dataset("wt103_bpe2048")
    total_steps = 250  # 250 * 64 * 256 = 4,096,000 tokens (~70s/run)
    batch_size = 64
    seq_len = 256
    seed = 42

    # Controlled ~1.0 MB Disk Budget Ablation Ladder:
    # (name, cfg, opt_kind, lr, mlr, opt_kw, qat_bits, qat_emb_bits, ent_reg, pack_wbits, pack_ebits, deadzone)
    experiments = [
        # A0: 2026 SOTA Dense ModernGPT sized to ~1.0 MB at Int8+zstd19 (4L, d=192 -> 1.60M params ~1.4MB; 3L, d=192 -> 1.25M ~1.08MB)
        (
            "A0_Dense_Int8_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=3, n_loops=1),
            "normuon", 4e-3, 0.030, {}, 0, 0, 0.0, 8, 8, 0.0,
        ),
        # A1: Larger 2026 SOTA Dense ModernGPT (6L, d=192, 2.26M params) crushed to ~1.0 MB via naive Int4 PTQ
        (
            "A1_Dense_Int4PTQ_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
            "normuon", 4e-3, 0.030, {}, 0, 0, 0.0, 4, 6, 0.0,
        ),
        # A2: Same 6L d=192 Dense ModernGPT with RMS-Clipped Int4 QAT-STE Cooldown + Entropy Reg (~0.98 MB!)
        (
            "A2_Dense_Int4QAT_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=192, d_emb=192, n_heads=3, n_kv_heads=1, mlp_ratio=3.0, n_unique_layers=6, n_loops=1),
            "normuon", 4e-3, 0.030, {}, 4, 6, 0.015, 4, 6, 0.12,
        ),
        # A3: + Factorized Emb (128->256) + Looped Weight Sharing (3 unique x 3 loops = 9 eff layers, d=256!) (~0.95 MB)
        (
            "A3_Loop3x3_Int4QAT_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=128, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, sandwich=False, use_step_emb=True, use_dense_pass_mix=True),
            "normuon", 4e-3, 0.030, {}, 4, 6, 0.015, 4, 6, 0.12,
        ),
        # A4: + Mini-Engram Bigram+Trigram Hash Memory (4096 x 16) on top of Loop3x3 (~1.00 MB!)
        (
            "A4_Loop3x3_Engram_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=128, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, sandwich=False, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=4096, ngram_dim=16),
            "normuon", 4e-3, 0.030, {}, 4, 6, 0.015, 4, 6, 0.12,
        ),
        # A5: + Trust-Region MARS-NorMuon on top of Loop3x3 + Mini-Engram + QAT4!
        (
            "A5_Loop3x3_Engram_TRMARS",
            MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=128, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=3, sandwich=False, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=4096, ngram_dim=16),
            "mars_normuon", 4e-3, 0.030, {"mars_gamma": 0.025}, 4, 6, 0.015, 4, 6, 0.12,
        ),
        # A6: Sandwich Recurrence (1 dedicated entry + 1 middle block x 7 loops + 1 dedicated exit = 9 eff layers) + Mini-Engram + NorMuon!
        (
            "A6_Sandwich1_1x7_1_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=256, d_emb=128, n_heads=4, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=3, n_loops=7, sandwich=True, use_step_emb=True, use_dense_pass_mix=True, ngram_buckets=4096, ngram_dim=16),
            "normuon", 4e-3, 0.030, {}, 4, 6, 0.015, 4, 6, 0.12,
        ),
        # A7: Honest Algebraic Ablation: Hamilton 4D Quaternion Linear Layers (6 unique layers, d=384 -> 4x fewer weights/block -> ~1.0 MB!)
        (
            "A7_Quaternion_6L_d384_NorMuon",
            MicroGPTConfig(vocab_size=2048, d_model=384, d_emb=128, n_heads=6, n_kv_heads=2, mlp_ratio=3.0, n_unique_layers=6, n_loops=1, use_quaternion=True, ngram_buckets=4096, ngram_dim=16),
            "normuon", 4e-3, 0.030, {}, 4, 6, 0.015, 4, 6, 0.12,
        ),
    ]

    out_path = RESULTS_DIR / "pareto_component_ablation.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["name"] for r in results}

    print(f"=== STEP 4: CONTROLLED ~1.0 MB PARAMETER-GOLF ABLATION LADDER ({total_steps*batch_size*seq_len/1e6:.2f}M tokens) ===", flush=True)
    for (name, cfg, okind, lr, mlr, okw, qbits, qebits, ereg, pw, pe, dz) in experiments:
        if name in done:
            print(f">>> [{name}] already done", flush=True)
            continue
        print(f"\n>>> [{name}] eff_layers={cfg.n_eff_layers} unique={cfg.n_unique_layers} d={cfg.d_model} opt={okind}", flush=True)
        model, summary = train_micro_llm(
            cfg=cfg,
            dataset=ds,
            optimizer_kind=okind,
            total_steps=total_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            lr=lr,
            matrix_lr=mlr,
            weight_decay=0.01,
            seed=seed,
            opt_kwargs=okw,
            qat_bits=qbits,
            qat_emb_bits=qebits,
            qat_clip_sigma=3.0,
            qat_start_frac=0.65,
            entropy_reg=ereg,
            eval_every=125,
            verbose=True,
        )
        art = export_and_verify_artifact(
            model, ds, weight_bits=pw, emb_bits=pe, deadzone=dz, optimize_clip=True, seq_len=seq_len,
        )
        rec = {
            "name": name,
            "params": summary["params"],
            "n_unique_layers": cfg.n_unique_layers,
            "n_eff_layers": cfg.n_eff_layers,
            "d_model": cfg.d_model,
            "optimizer": okind,
            "fp32_val_bpb": summary["final_val_bpb_fp32"],
            "reloaded_val_bpb": art["reloaded_val_bpb"],
            "quant_drop_bpb": art["reloaded_val_bpb"] - summary["final_val_bpb_fp32"],
            "total_artifact_bytes": art["total_artifact_bytes"],
            "total_artifact_mb": art["total_artifact_mb"],
            "bits_per_param_disk": art["bits_per_param_disk"],
            "empirical_code_entropy_bits": art["empirical_code_entropy_bits"],
            "elapsed_s": summary["elapsed_s"],
            "tok_per_s": summary["tok_per_s"],
            "cfg": cfg.to_dict(),
        }
        print(
            f"  [VERIFIED DISK ARTIFACT] {name} | size={rec['total_artifact_mb']:.3f} MB ({rec['bits_per_param_disk']:.2f} bpp) | "
            f"fp32_bpb={rec['fp32_val_bpb']:.5f} -> reloaded_bpb={rec['reloaded_val_bpb']:.5f} (drop={rec['quant_drop_bpb']:+.5f})",
            flush=True,
        )
        results.append(rec)
        done.add(name)
        out_path.write_text(json.dumps(results, indent=2))

    print("\n================ STEP 4 ~1.0 MB ABLATION LADDER SUMMARY ================", flush=True)
    for r in sorted(results, key=lambda x: x["reloaded_val_bpb"]):
        print(
            f"  {r['name']:30s} | {r['total_artifact_mb']:5.3f} MB | {r['params']/1e6:4.2f}M p | "
            f"{r['n_eff_layers']:2d}L eff | fp32={r['fp32_val_bpb']:.4f} | DISK_BPB={r['reloaded_val_bpb']:.5f} | "
            f"bpp={r['bits_per_param_disk']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
