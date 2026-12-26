#!/usr/bin/env python3
"""
Prepare deterministic, zero-leakage train/val/test binaries for Micro-Pareto LLM research:
  1. WikiText-103 (SentencePiece Byte-Fallback BPE-2048 trained strictly on train split;
     exact UTF-8 byte counts stored for ungameable Bits-Per-Byte evaluation!)
  2. enwik8 (canonical byte-level 90M / 5M / 5M split; vocab = 256, exact BPB = loss / ln(2)!)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_enwik8() -> None:
    raw = (DATA_DIR / "enwik8").read_bytes()
    assert len(raw) == 100_000_000, f"Unexpected enwik8 size: {len(raw)}"
    arr = np.frombuffer(raw, dtype=np.uint8)
    np.save(DATA_DIR / "enwik8_train.npy", arr[:90_000_000])
    np.save(DATA_DIR / "enwik8_val.npy", arr[90_000_000:95_000_000])
    np.save(DATA_DIR / "enwik8_test.npy", arr[95_000_000:])
    meta = {
        "name": "enwik8",
        "vocab_size": 256,
        "train_tokens": 90_000_000,
        "val_tokens": 5_000_000,
        "val_bytes": 5_000_000,
        "test_tokens": 5_000_000,
        "test_bytes": 5_000_000,
        "bytes_per_val_token": 1.0,
        "bytes_per_test_token": 1.0,
    }
    (DATA_DIR / "enwik8_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[enwik8] Saved 90M train / 5M val / 5M test (vocab=256, bytes/tok=1.0000)")


def prepare_wikitext103_bpe2048() -> None:
    def load_lines(p: Path, max_bytes: int | None = None) -> list[str]:
        tbl = pq.read_table(p, columns=["text"])
        lines = []
        tot = 0
        for s in tbl["text"].to_pylist():
            if not s:
                continue
            b = len(s.encode("utf-8"))
            lines.append(s)
            tot += b
            if max_bytes is not None and tot >= max_bytes:
                break
        return lines

    # Use first 60M UTF-8 bytes of WikiText-103 train (zero overlap with val/test!)
    train_lines = load_lines(DATA_DIR / "wt103_train0.parquet", max_bytes=60_000_000)
    val_lines = load_lines(DATA_DIR / "wt103_val.parquet")
    test_lines = load_lines(DATA_DIR / "wt103_test.parquet")

    train_txt = "".join(train_lines)
    val_txt = "".join(val_lines)
    test_txt = "".join(test_lines)

    train_bytes = len(train_txt.encode("utf-8"))
    val_bytes = len(val_txt.encode("utf-8"))
    test_bytes = len(test_txt.encode("utf-8"))

    # Train deterministic SentencePiece Byte-Fallback BPE-2048 strictly on first 8M bytes of train
    sp_train_file = DATA_DIR / "_sp_train_slice.txt"
    sp_train_file.write_text(train_txt[:8_000_000], encoding="utf-8")
    model_prefix = str(DATA_DIR / "wt103_bpe2048")
    spm.SentencePieceTrainer.train(
        input=str(sp_train_file),
        model_prefix=model_prefix,
        vocab_size=2048,
        model_type="bpe",
        byte_fallback=True,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        allow_whitespace_only_pieces=True,
        split_digits=True,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        unk_id=0,
        max_sentence_length=16384,
        num_threads=8,
    )
    sp_train_file.unlink()

    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    # Verify exact lossless round-trip on validation text!
    sample = val_txt[:5000]
    assert sp.decode(sp.encode(sample)) == sample, "SentencePiece lossless roundtrip failed!"

    def encode_lines(lines: list[str]) -> np.ndarray:
        ids = []
        for ln in lines:
            ids.extend(sp.encode(ln))
        return np.array(ids, dtype=np.uint16)

    tr_ids = encode_lines(train_lines)
    va_ids = encode_lines(val_lines)
    te_ids = encode_lines(test_lines)

    np.save(DATA_DIR / "wt103_bpe2048_train.npy", tr_ids)
    np.save(DATA_DIR / "wt103_bpe2048_val.npy", va_ids)
    np.save(DATA_DIR / "wt103_bpe2048_test.npy", te_ids)

    tok_bytes = (DATA_DIR / "wt103_bpe2048.model").stat().st_size
    meta = {
        "name": "wikitext103_bpe2048",
        "vocab_size": sp.get_piece_size(),
        "tokenizer_bytes": tok_bytes,
        "train_tokens": int(len(tr_ids)),
        "train_bytes": train_bytes,
        "val_tokens": int(len(va_ids)),
        "val_bytes": val_bytes,
        "test_tokens": int(len(te_ids)),
        "test_bytes": test_bytes,
        "bytes_per_val_token": val_bytes / len(va_ids),
        "bytes_per_test_token": test_bytes / len(te_ids),
    }
    (DATA_DIR / "wt103_bpe2048_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[WikiText-103 BPE-2048] vocab={meta['vocab_size']} (tok={tok_bytes/1024:.1f}KB) | "
        f"train={len(tr_ids):,} toks ({train_bytes/1e6:.1f} MB) | "
        f"val={len(va_ids):,} toks ({val_bytes/1e6:.2f} MB, {meta['bytes_per_val_token']:.4f} B/tok) | "
        f"test={len(te_ids):,} toks ({meta['bytes_per_test_token']:.4f} B/tok)"
    )


if __name__ == "__main__":
    prepare_enwik8()
    prepare_wikitext103_bpe2048()
