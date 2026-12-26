"""
Exact Bit-Level Parameter-Golf Serializer, Compressor (`zstd -19`), & Reload Verifier.

ZERO hand-waving or theoretical byte estimates:
  1. Takes any trained `MicroGPT` model.
  2. Quantizes 2D weight matrices with per-row symmetric RMS-clipped quantization
     (supports Int3 / Int4 / Int5 / Int6 / Int8, plus optional deadzone thresholding
     or FP16 lossless baseline!).
  3. Keeps all tiny 1D norms/scalars/step_embs in FP16 (exact).
  4. Packs headers, JSON config, scales (FP16), and quantized integer arrays into
     a self-contained binary blob and compresses with `zstd` level 19.
  5. Optionally bundles the EXACT SentencePiece tokenizer `.model` bytes inside
     the total reported artifact size (honest Parameter-Golf accounting!).
  6. RELOADS a brand-new `MicroGPT` directly from the compressed `.zst` bytes on disk
     so evaluation runs strictly on the reconstructed artifact!
"""

from __future__ import annotations

import json
import struct
from typing import Any, Dict, Tuple

import mlx.core as mx
import numpy as np
import zstandard as zstd
from mlx.utils import tree_flatten, tree_unflatten

from models import MicroGPT, MicroGPTConfig


def _quantize_matrix_np(
    arr: np.ndarray,
    bits: int,
    clip_sigma: float = 3.0,
    deadzone: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-row symmetric quantization returning (int8_codes, fp16_scales).
    Stores codes as int8 (which zstd-19 FSE/Huffman compresses to ~entropy bits/weight!).
    """
    arr_f = arr.astype(np.float32)
    q_max = float((1 << (bits - 1)) - 1)
    row_rms = np.sqrt(np.mean(arr_f * arr_f, axis=-1, keepdims=True) + 1e-8)
    row_max = np.max(np.abs(arr_f), axis=-1, keepdims=True)
    clip_val = np.minimum(row_max, row_rms * clip_sigma)
    scale = np.maximum(clip_val / q_max, 1e-7).astype(np.float16)
    scale_f = scale.astype(np.float32)
    normed = arr_f / scale_f
    if deadzone > 0.0:
        # Soft deadzone around 0 increases zero-frequency for zstd FSE compression!
        normed = np.where(np.abs(normed) < deadzone, 0.0, normed)
    q = np.clip(np.round(normed), -q_max, q_max).astype(np.int8)
    return q, scale.reshape(-1)


def _optimal_clip_quantize_np(
    arr: np.ndarray,
    bits: int,
    candidates=(2.2, 2.6, 3.0, 3.5, 4.2, 6.0, 20.0),
    deadzone: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For Post-Training Quantization (PTQ) or QAT final export:
    Searches per-matrix optimal clip_sigma minimizing L2 reconstruction MSE!
    (Zero extra bytes in the file — same 1 fp16 scale per row!)
    """
    arr_f = arr.astype(np.float32)
    best_mse = float("inf")
    best_pair = None
    for cs in candidates:
        q, sc = _quantize_matrix_np(arr_f, bits=bits, clip_sigma=cs, deadzone=deadzone)
        rec = q.astype(np.float32) * sc.astype(np.float32)[:, None]
        mse = float(np.mean((arr_f - rec) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_pair = (q, sc)
    assert best_pair is not None
    return best_pair


def _quantize_ecsq_np(
    arr: np.ndarray,
    step_sigma: float,
    q_max: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact Unclipped Entropy-Constrained Scalar Quantization (ECSQ):
      scale_i = fp16(max(step_sigma * RMS(row_i), 1e-7))
      q_ij    = clip(round(w_ij / scale_i), -q_max, +q_max)
    Matches `ste_quantize_rowwise(..., ecsq_step=step_sigma)` to the EXACT bit!
    """
    arr_f = arr.astype(np.float32)
    row_rms = np.sqrt(np.mean(arr_f * arr_f, axis=-1, keepdims=True) + 1e-8)
    scale = np.maximum(row_rms * step_sigma, 1e-7).astype(np.float16)
    scale_f = scale.astype(np.float32)
    q = np.clip(np.round(arr_f / scale_f), -q_max, q_max).astype(np.int8)
    return q, scale.reshape(-1)


def pack_model_zstd(
    model: MicroGPT,
    weight_bits: int = 4,
    emb_bits: int = 6,
    clip_sigma: float = 3.0,
    optimize_clip: bool = True,
    deadzone: float = 0.0,
    ecsq_step: float = 0.0,
    ecsq_emb_step: float = 0.0,
    ecsq_ngram_step: float = 0.0,
    zstd_level: int = 19,
    tokenizer_bytes: int = 0,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Quantize and pack `model` into a self-contained zstd-compressed artifact.
    Supports:
      - Unclipped ECSQ mode (`ecsq_step > 0.0`): optimal Shannon Rate-Distortion for zstd-19 FSE!
      - Standard Clipped Int-k mode (`weight_bits < 16`, `ecsq_step == 0.0`)
      - Lossless FP16 baseline (`weight_bits == 16`, `ecsq_step == 0.0`)
    """
    flat = tree_flatten(model.parameters())
    manifest = []
    payload_chunks = []

    n_quant_params = 0
    n_fp16_params = 0
    entropies = []

    for key, p in flat:
        arr = np.array(p.astype(mx.float32))
        kl = key.lower()
        is_wte = "wte" in kl
        is_ngram = "ngram" in kl
        is_emb = is_wte or is_ngram
        is_2d_quant = (arr.ndim == 2) and (min(arr.shape) >= 16) and (ecsq_step > 0.0 or weight_bits < 16)

        if is_2d_quant:
            if ecsq_step > 0.0:
                if is_ngram:
                    st = ecsq_ngram_step if ecsq_ngram_step > 0.0 else (ecsq_emb_step if ecsq_emb_step > 0.0 else ecsq_step)
                elif is_wte:
                    st = ecsq_emb_step if ecsq_emb_step > 0.0 else ecsq_step
                else:
                    st = ecsq_step
                q, sc = _quantize_ecsq_np(arr, step_sigma=st, q_max=15)
                bits_tag = 0
            else:
                bits = emb_bits if is_emb else weight_bits
                if bits >= 16:
                    raw = arr.astype(np.float16).tobytes()
                    manifest.append({"k": key, "s": list(arr.shape), "t": "f16", "n": len(raw)})
                    payload_chunks.append(raw)
                    n_fp16_params += arr.size
                    continue
                if optimize_clip:
                    q, sc = _optimal_clip_quantize_np(arr, bits=bits, deadzone=deadzone)
                else:
                    q, sc = _quantize_matrix_np(arr, bits=bits, clip_sigma=clip_sigma, deadzone=deadzone)
                bits_tag = bits

            _, counts = np.unique(q, return_counts=True)
            probs = counts / float(q.size)
            ent = float(-np.sum(probs * np.log2(probs + 1e-12)))
            entropies.append((q.size, ent))

            q_bytes = q.tobytes()
            sc_bytes = sc.tobytes()
            manifest.append({
                "k": key,
                "s": list(arr.shape),
                "t": "q8",
                "b": bits_tag,
                "nq": len(q_bytes),
                "ns": len(sc_bytes),
            })
            payload_chunks.append(q_bytes)
            payload_chunks.append(sc_bytes)
            n_quant_params += arr.size
        else:
            raw = arr.astype(np.float16).tobytes()
            manifest.append({"k": key, "s": list(arr.shape), "t": "f16", "n": len(raw)})
            payload_chunks.append(raw)
            n_fp16_params += arr.size

    header_obj = {
        "cfg": model.cfg.to_dict(),
        "manifest": manifest,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    raw_blob = struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(payload_chunks)

    compressor = zstd.ZstdCompressor(level=zstd_level)
    comp_bytes = compressor.compress(raw_blob)

    total_params = n_quant_params + n_fp16_params
    avg_ent = (
        sum(sz * e for sz, e in entropies) / max(1, sum(sz for sz, _ in entropies))
        if entropies
        else 16.0
    )
    total_artifact_bytes = len(comp_bytes) + tokenizer_bytes

    stats = {
        "total_params": int(total_params),
        "quant_params": int(n_quant_params),
        "fp16_params": int(n_fp16_params),
        "raw_bytes": len(raw_blob),
        "model_zstd_bytes": len(comp_bytes),
        "tokenizer_bytes": int(tokenizer_bytes),
        "total_artifact_bytes": int(total_artifact_bytes),
        "total_artifact_mb": total_artifact_bytes / (1024.0 * 1024.0),
        "bits_per_param_disk": (len(comp_bytes) * 8.0) / max(1, total_params),
        "empirical_code_entropy_bits": avg_ent,
        "weight_bits": weight_bits,
        "emb_bits": emb_bits,
        "deadzone": deadzone,
    }
    return comp_bytes, stats


def unpack_model_zstd(comp_bytes: bytes) -> MicroGPT:
    """
    Reconstruct an exact `MicroGPT` instance directly from compressed `.zst` bytes!
    Ensures zero-leakage, exact-artifact verification of reported BPB!
    """
    decompressor = zstd.ZstdDecompressor()
    raw_blob = decompressor.decompress(comp_bytes)
    header_len = struct.unpack("<I", raw_blob[:4])[0]
    header_obj = json.loads(raw_blob[4 : 4 + header_len].decode("utf-8"))
    offset = 4 + header_len

    cfg_dict = header_obj["cfg"]
    # Disable runtime QAT during eval since weights are ALREADY exact dequantized values!
    cfg_dict["qat_bits"] = 0
    cfg_dict["qat_emb_bits"] = 0
    cfg_dict["qat_ecsq_step"] = 0.0
    cfg_dict["qat_ecsq_emb_step"] = 0.0
    cfg_dict["qat_ecsq_ngram_step"] = 0.0
    cfg = MicroGPTConfig(**cfg_dict)
    model = MicroGPT(cfg)

    restored = []
    for entry in header_obj["manifest"]:
        key = entry["k"]
        shape = tuple(entry["s"])
        if entry["t"] == "f16":
            n = entry["n"]
            arr = np.frombuffer(raw_blob[offset : offset + n], dtype=np.float16).reshape(shape)
            offset += n
            restored.append((key, mx.array(arr.astype(np.float32))))
        elif entry["t"] == "q8":
            nq = entry["nq"]
            ns = entry["ns"]
            q = np.frombuffer(raw_blob[offset : offset + nq], dtype=np.int8).reshape(shape)
            offset += nq
            sc = np.frombuffer(raw_blob[offset : offset + ns], dtype=np.float16)
            offset += ns
            arr = q.astype(np.float32) * sc.astype(np.float32)[:, None]
            restored.append((key, mx.array(arr)))
        else:
            raise ValueError(f"Unknown manifest type: {entry['t']}")

    assert offset == len(raw_blob), f"Unconsumed bytes: {offset} != {len(raw_blob)}"
    model.update(tree_unflatten(restored))
    mx.eval(model.parameters())
    return model
