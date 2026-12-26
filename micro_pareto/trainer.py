"""
Deterministic, Zero-Leakage Apple M5 MLX Trainer & Exact BPB Evaluator.
Guarantees:
  - Identical random seed & identical token batch order across controlled comparisons.
  - Exact full-validation / full-test Bits-Per-Byte (BPB) evaluation.
  - Exact serialize -> zstd-19 -> reload-from-disk -> BPB verification!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from models import MicroGPT, MicroGPTConfig
from optimizers import UnifiedOptimizer
from quant_pack import pack_model_zstd, unpack_model_zstd


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_dataset(name: str = "wt103_bpe2048") -> Dict[str, Any]:
    """Load pre-tokenized memory-mapped numpy arrays and exact metadata."""
    meta_path = DATA_DIR / f"{name}_meta.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)
    train = np.load(DATA_DIR / f"{name}_train.npy")
    val = np.load(DATA_DIR / f"{name}_val.npy")
    test = np.load(DATA_DIR / f"{name}_test.npy")
    return {
        "meta": meta,
        "train": train,
        "val": val,
        "test": test,
    }


def evaluate_bpb(
    model: MicroGPT,
    tokens: np.ndarray,
    bytes_per_token: float,
    seq_len: int = 256,
    batch_size: int = 64,
    max_tokens: Optional[int] = None,
) -> Dict[str, float]:
    """
    Exact non-overlapping chunk Bits-Per-Byte evaluation over `tokens`.
    If `max_tokens` is None, evaluates ALL full chunks of the split!
    """
    n_avail = len(tokens) - 1
    if max_tokens is not None:
        n_avail = min(n_avail, max_tokens)
    n_chunks = n_avail // seq_len
    assert n_chunks > 0, "Not enough tokens for even 1 evaluation chunk"

    total_nll = 0.0
    total_toks = 0

    for start_c in range(0, n_chunks, batch_size):
        end_c = min(n_chunks, start_c + batch_size)
        bs = end_c - start_c
        # Slice contiguous non-overlapping chunks
        base = start_c * seq_len
        seg = np.asarray(tokens[base : base + bs * seq_len + 1], dtype=np.int32)
        x_np = np.lib.stride_tricks.as_strided(
            seg, shape=(bs, seq_len), strides=(seq_len * 4, 4)
        ).copy()
        y_np = np.lib.stride_tricks.as_strided(
            seg[1:], shape=(bs, seq_len), strides=(seq_len * 4, 4)
        ).copy()

        x = mx.array(x_np)
        y = mx.array(y_np)
        logits = model(x).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, y, reduction="sum")
        mx.eval(loss)
        total_nll += float(loss.item())
        total_toks += bs * seq_len

    avg_nats = total_nll / float(total_toks)
    bpb = avg_nats / (math.log(2.0) * bytes_per_token)
    return {
        "loss_nats": avg_nats,
        "bpb": bpb,
        "eval_tokens": total_toks,
        "eval_bytes": total_toks * bytes_per_token,
    }


def wsd_lr_multiplier(step: int, total_steps: int, warmup_frac: float = 0.05, decay_frac: float = 0.30, min_mult: float = 0.05) -> float:
    """2026 SOTA Warmup-Stable-Cosine-Decay LR schedule."""
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    decay_start = total_steps - decay_steps
    if step <= warmup_steps:
        return step / float(warmup_steps)
    if step <= decay_start:
        return 1.0
    prog = (step - decay_start) / float(decay_steps)
    prog = min(1.0, max(0.0, prog))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_mult + (1.0 - min_mult) * cos_val


def train_micro_llm(
    cfg: MicroGPTConfig,
    dataset: Dict[str, Any],
    optimizer_kind: str = "pe_normuon",
    total_steps: int = 1200,
    batch_size: int = 32,
    seq_len: int = 256,
    lr: float = 3e-3,
    matrix_lr: float = 0.02,
    weight_decay: float = 0.01,
    seed: int = 42,
    opt_kwargs: Optional[Dict[str, Any]] = None,
    # QAT Cooldown schedule (activate QAT in the final qat_start_frac..1.0 of training!)
    qat_bits: int = 0,
    qat_emb_bits: int = 0,
    qat_clip_sigma: float = 3.0,
    qat_ecsq_step: float = 0.0,
    qat_ecsq_emb_step: float = 0.0,
    qat_ecsq_ngram_step: float = 0.0,
    qat_start_frac: float = 0.65,
    entropy_reg: float = 0.0,
    eval_every: int = 300,
    val_max_tokens: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[MicroGPT, Dict[str, Any]]:
    """Train `MicroGPT` deterministically on Apple M5 GPU and return `(model, metrics)`."""
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)

    model = MicroGPT(cfg)
    model.set_qat(0, 0, qat_clip_sigma, 0.0, 0.0)
    mx.eval(model.parameters())

    opt_kw = dict(opt_kwargs or {})
    opt = UnifiedOptimizer(
        kind=optimizer_kind,
        lr=lr,
        matrix_lr=matrix_lr,
        weight_decay=weight_decay,
        **opt_kw,
    )
    opt.init_state(model)

    train_arr = dataset["train"]
    val_arr = dataset["val"]
    meta = dataset["meta"]
    bpt_val = float(meta["bytes_per_val_token"])
    max_start = len(train_arr) - seq_len - 2

    def make_compiled_step(use_ent: bool):
        def loss_fn(m: MicroGPT, x: mx.array, y: mx.array) -> mx.array:
            logits = m(x).astype(mx.float32)
            ce = nn.losses.cross_entropy(logits, y, reduction="mean")
            if use_ent and entropy_reg > 0.0:
                ce = ce + entropy_reg * m.entropy_penalty()
            return ce

        val_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, opt.state]

        def _step(x: mx.array, y: mx.array, lr_m: mx.array, step_a: mx.array) -> mx.array:
            loss, grads = val_and_grad(model, x, y)
            opt.step(model, grads, lr_mult=lr_m, step_arr=step_a)
            return loss

        return mx.compile(_step, inputs=state, outputs=state)

    step_fn_fp = make_compiled_step(use_ent=False)
    step_fn_qat = None

    qat_enabled = (qat_bits > 0) or (qat_ecsq_step > 0.0)
    qat_start_step = int(total_steps * qat_start_frac) if qat_enabled else (total_steps + 1)
    history = []
    t0 = time.perf_counter()
    running_loss = 0.0
    running_n = 0

    for step in range(1, total_steps + 1):
        # Smoothly switch on QAT-STE at cooldown start (recompile once for QAT graph!)
        if step == qat_start_step:
            model.set_qat(qat_bits, qat_emb_bits, qat_clip_sigma, qat_ecsq_step, qat_ecsq_emb_step, qat_ecsq_ngram_step)
            step_fn_qat = make_compiled_step(use_ent=(entropy_reg > 0.0))

        # Deterministic random contiguous windows from train_arr
        starts = np_rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
        toks = np.asarray(train_arr[starts[:, None] + offsets], dtype=np.int32)
        x = mx.array(toks[:, :-1])
        y = mx.array(toks[:, 1:])

        lr_m = mx.array(wsd_lr_multiplier(step, total_steps), dtype=mx.float32)
        step_a = mx.array(float(step), dtype=mx.float32)
        fn = step_fn_qat if step_fn_qat is not None else step_fn_fp
        loss = fn(x, y, lr_m, step_a)
        mx.eval(loss, model.state, opt.state)

        lv = float(loss.item())
        running_loss += lv
        running_n += 1

        if (eval_every > 0 and step % eval_every == 0) or step == total_steps:
            elapsed = time.perf_counter() - t0
            tok_seen = step * batch_size * seq_len
            tok_per_s = tok_seen / max(elapsed, 1e-6)
            # Full exact validation on final step; fast subset during mid-training if requested
            v_lim = None if step == total_steps else val_max_tokens
            val_res = evaluate_bpb(model, val_arr, bpt_val, seq_len=seq_len, max_tokens=v_lim)
            rec = {
                "step": step,
                "tokens": tok_seen,
                "train_loss": running_loss / max(1, running_n),
                "val_loss": val_res["loss_nats"],
                "val_bpb": val_res["bpb"],
                "elapsed_s": elapsed,
                "tok_per_s": tok_per_s,
                "qat_active": step >= qat_start_step,
            }
            history.append(rec)
            running_loss = 0.0
            running_n = 0
            if verbose:
                qtag = f" [QAT-{qat_bits}b]" if rec["qat_active"] else ""
                print(
                    f"  step {step:4d}/{total_steps} | tok={tok_seen/1e6:5.2f}M | "
                    f"train={rec['train_loss']:.4f} | val_bpb={rec['val_bpb']:.4f} | "
                    f"{tok_per_s/1e3:5.1f}k tok/s | {elapsed:5.1f}s{qtag}",
                    flush=True,
                )

    total_time = time.perf_counter() - t0
    final_val = history[-1]
    summary = {
        "params": model.count_params(),
        "optimizer": optimizer_kind,
        "total_steps": total_steps,
        "total_tokens": total_steps * batch_size * seq_len,
        "elapsed_s": total_time,
        "tok_per_s": (total_steps * batch_size * seq_len) / max(total_time, 1e-6),
        "final_val_bpb_fp32": final_val["val_bpb"],
        "final_val_loss_fp32": final_val["val_loss"],
        "history": history,
        "cfg": cfg.to_dict(),
    }
    return model, summary


def export_and_verify_artifact(
    model: MicroGPT,
    dataset: Dict[str, Any],
    weight_bits: int = 8,
    emb_bits: int = 8,
    deadzone: float = 0.0,
    optimize_clip: bool = True,
    ecsq_step: float = 0.0,
    ecsq_emb_step: float = 0.0,
    ecsq_ngram_step: float = 0.0,
    seq_len: int = 256,
    eval_test: bool = False,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Pack `model` to compressed zstd-19 bytes, RELOAD from the compressed bytes,
    and evaluate EXACT Validation (and optionally Test) BPB directly on the reloaded artifact!
    """
    meta = dataset["meta"]
    tok_bytes = int(meta.get("tokenizer_bytes", 0))
    comp_bytes, pack_stats = pack_model_zstd(
        model,
        weight_bits=weight_bits,
        emb_bits=emb_bits,
        deadzone=deadzone,
        optimize_clip=optimize_clip,
        ecsq_step=ecsq_step,
        ecsq_emb_step=ecsq_emb_step,
        ecsq_ngram_step=ecsq_ngram_step,
        tokenizer_bytes=tok_bytes,
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(comp_bytes)

    # Strict zero-leakage reload from compressed bytes!
    reloaded = unpack_model_zstd(comp_bytes)
    val_eval = evaluate_bpb(reloaded, dataset["val"], float(meta["bytes_per_val_token"]), seq_len=seq_len)
    out = dict(pack_stats)
    out["reloaded_val_bpb"] = val_eval["bpb"]
    out["reloaded_val_loss"] = val_eval["loss_nats"]
    if eval_test:
        test_eval = evaluate_bpb(reloaded, dataset["test"], float(meta["bytes_per_test_token"]), seq_len=seq_len)
        out["reloaded_test_bpb"] = test_eval["bpb"]
        out["reloaded_test_loss"] = test_eval["loss_nats"]
    return out
