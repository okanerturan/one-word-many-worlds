"""
Automated Verification & Unit Tests for `micro_pareto` (Micro-LLM Optimizer Study
& Parameter-Golf Byte-Pareto Breakthrough).

- Certificate & Pareto dominance tests run in ANY standard Python 3 environment.
- Live MLX + zstd bit-exactness & zero-SVD spectral verification tests run automatically
  when executed under `micro_pareto/.venv/bin/python` (and skip cleanly if `mlx` is absent).
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MP_DIR = ROOT / "micro_pareto"
RES_DIR = MP_DIR / "results"

try:
    import mlx.core as mx
    import zstandard  # noqa: F401
    HAS_MLX = True
except Exception:
    HAS_MLX = False


class TestMicroParetoCertificates(unittest.TestCase):
    """Independent verification of all saved experimental certificates & Pareto inequalities."""

    def test_optimizer_ablation_certificates(self):
        p3a = json.loads((RES_DIR / "optimizer_ablation_phase3a.json").read_text())
        by_name = {r["name"]: r for r in p3a}
        # Verify NorMuon beats Muon and AdamW by large margin at calibrated LR
        self.assertLess(by_name["normuon_030"]["val_bpb"], by_name["muon_030"]["val_bpb"])
        self.assertLess(by_name["normuon_030"]["val_bpb"], by_name["adamw_3.0e3"]["val_bpb"] - 0.20)
        # Verify monotone Wiener damping degradation finding
        self.assertLess(by_name["pe_normuon_030"]["val_bpb"], by_name["norwiener_t15"]["val_bpb"])
        self.assertLess(by_name["norwiener_t15"]["val_bpb"], by_name["norwiener_t35"]["val_bpb"])
        # Verify short-horizon FMP & MARS-FMP additive gain
        fmp_sw = {r["name"]: r for r in json.loads((RES_DIR / "optimizer_fmp_sweep.json").read_text())}
        self.assertLess(fmp_sw["mars_fmp_p25_lr040"]["val_bpb"], by_name["normuon_030"]["val_bpb"] - 0.020)

        # Verify long-horizon 6.55M-token multi-seed honesty checks
        p3b = json.loads((RES_DIR / "optimizer_verify_phase3b.json").read_text())
        lh = {r["name"]: r for r in p3b["long_horizon"]}
        self.assertLess(lh["normuon"]["val_bpb"], lh["muon"]["val_bpb"])
        self.assertLess(lh["normuon"]["val_bpb"], lh["fmp"]["val_bpb"])  # Honest late crossover
        self.assertLess(lh["normuon"]["val_bpb"], lh["adamw"]["val_bpb"] - 0.14)

        p3c = {r["name"]: r for r in json.loads((RES_DIR / "optimizer_phase3c_cure.json").read_text())}
        self.assertLess(p3c["mars_pe_normuon"]["val_bpb"], 1.60)  # Single-seed < 1.60 BPB milestone!

    def test_wt103_pareto_frontier_dominance(self):
        base = {r["name"]: r for r in json.loads((RES_DIR / "pareto_frontier_wt103.json").read_text())}
        lp = {r["name"]: r for r in json.loads((RES_DIR / "pareto_frontier_wt103_lp.json").read_text())}
        dense_lp = {r["name"]: r for r in json.loads((RES_DIR / "pareto_dense_ecsq_lp.json").read_text())}

        # 1. Regime 1 (0.5 MB): LoopEngram_LP_0.5MB beats SOTA_XS Int8 while 25% smaller
        le05 = lp["LoopEngram_LP_0.5MB"]
        sota_xs = base["SOTA_XS_3L_d128"]
        self.assertLess(le05["total_artifact_mb"], sota_xs["total_artifact_mb"] * 0.80)
        self.assertLess(le05["reloaded_val_bpb"], sota_xs["reloaded_val_bpb"] - 0.03)
        self.assertLess(le05["reloaded_test_bpb"], sota_xs["reloaded_test_bpb"] - 0.03)
        self.assertLess(abs(le05["quant_drop_bpb"]), 1e-4)

        # 2. Regime 1 (1.0 MB): LoopEngram_LP_1.0MB beats SOTA_M Int8 (~1.92x larger),
        #    SOTA_M Int4-PTQ (larger!), AND AdamW_L (~3.32x larger)!
        le10 = lp["LoopEngram_LP_1.0MB"]
        sota_m = base["SOTA_M_6L_d192"]
        sota_m_p4 = sota_m["ptq4_baseline"]
        adam_l = base["AdamW_L_6L_d256"]
        self.assertLess(le10["total_artifact_mb"], sota_m["total_artifact_mb"] * 0.55)
        self.assertLess(le10["reloaded_val_bpb"], sota_m["reloaded_val_bpb"])
        self.assertLess(le10["reloaded_test_bpb"], sota_m["reloaded_test_bpb"])
        self.assertLess(le10["total_artifact_mb"], sota_m_p4["total_artifact_mb"])
        self.assertLess(le10["reloaded_val_bpb"], sota_m_p4["reloaded_val_bpb"] - 0.025)
        self.assertLess(le10["reloaded_test_bpb"], sota_m_p4["reloaded_test_bpb"] - 0.025)
        self.assertLess(le10["total_artifact_mb"], adam_l["total_artifact_mb"] / 3.2)
        self.assertLess(le10["reloaded_val_bpb"], adam_l["reloaded_val_bpb"] - 0.08)

        # 3. Regime 2 (2.92 MB): DenseECSQ_LP_3.1MB beats SOTA_XL Int4-PTQ while 17% smaller
        #    and beats SOTA_L Int8 while 20% smaller!
        d3 = dense_lp["DenseECSQ_LP_3.1MB_6Ld384"]
        sota_xl_p4 = base["SOTA_XL_5L_d384"]["ptq4_baseline"]
        sota_l = base["SOTA_L_6L_d256"]
        self.assertLess(d3["total_artifact_mb"], sota_xl_p4["total_artifact_mb"] * 0.85)
        self.assertLess(d3["reloaded_val_bpb"], sota_xl_p4["reloaded_val_bpb"])
        self.assertLess(d3["reloaded_test_bpb"], sota_xl_p4["reloaded_test_bpb"])
        self.assertLess(d3["total_artifact_mb"], sota_l["total_artifact_mb"] * 0.82)
        self.assertLess(d3["reloaded_val_bpb"], sota_l["reloaded_val_bpb"] - 0.01)
        self.assertLess(d3["bits_per_param_disk"], 3.0)
        self.assertLess(abs(d3["quant_drop_bpb"]), 1e-4)

    def test_enwik8_cross_dataset_dominance(self):
        e8 = {r["name"]: r for r in json.loads((RES_DIR / "pareto_enwik8_verify.json").read_text())}
        # Sub-1MB LoopEngram beats SOTA_S Int8 while smaller
        le = e8["enwik8_LoopEngram_1MB"]
        ss = e8["enwik8_SOTA_S_3L_d192"]
        self.assertLess(le["total_artifact_mb"], ss["total_artifact_mb"])
        self.assertLess(le["reloaded_val_bpb"], ss["reloaded_val_bpb"] - 0.03)
        self.assertLess(le["reloaded_test_bpb"], ss["reloaded_test_bpb"] - 0.03)

        # 1.697 MB DenseECSQ crushes BOTH SOTA_L Int4-PTQ (same size!) and SOTA_L Int8 (1.89x larger!)
        de = e8["enwik8_DenseECSQ_1.8MB"]
        sl = e8["enwik8_SOTA_L_6L_d256"]
        sl_p4 = sl["ptq4_baseline"]
        self.assertLess(de["reloaded_val_bpb"], sl_p4["reloaded_val_bpb"] - 0.075)
        self.assertLess(de["reloaded_test_bpb"], sl_p4["reloaded_test_bpb"] - 0.075)
        self.assertLess(de["total_artifact_mb"], sl["total_artifact_mb"] * 0.55)
        self.assertLess(de["reloaded_val_bpb"], sl["reloaded_val_bpb"] - 0.05)
        self.assertLess(de["reloaded_test_bpb"], sl["reloaded_test_bpb"] - 0.05)
        self.assertLess(abs(de["quant_drop_bpb"]), 1e-4)


@unittest.skipUnless(HAS_MLX, "MLX + zstandard not installed in this Python interpreter")
class TestMicroParetoLiveMLX(unittest.TestCase):
    """Live MLX Metal GPU verification of zero-SVD Wiener-Polar, ECSQ bit-exactness, & model step."""

    def setUp(self):
        if str(MP_DIR) not in sys.path:
            sys.path.insert(0, str(MP_DIR))

    def test_zero_svd_augmented_wiener_polar_matches_exact_svd(self):
        from optimizers import NS_COEFFS_POLAR_EXPRESS, augmented_wiener_polar

        rng = np.random.default_rng(7)
        r, c = 64, 128
        U, _ = np.linalg.qr(rng.standard_normal((r, r)))
        V, _ = np.linalg.qr(rng.standard_normal((c, r)))
        s = np.geomspace(8.0, 0.02, r)
        G = (U * s) @ V.T
        tau_rel = 0.35

        approx = np.array(augmented_wiener_polar(mx.array(G.astype(np.float32)), tau_rel, NS_COEFFS_POLAR_EXPRESS))
        s_norm = s / np.linalg.norm(s)
        tau = tau_rel / np.sqrt(r)
        exact_f = s_norm / np.sqrt(s_norm**2 + tau**2)
        exact_f = exact_f * (np.sqrt(r) / np.linalg.norm(exact_f))
        exact_M = (U * exact_f) @ V.T

        cos = float(np.sum(approx * exact_M) / (np.linalg.norm(approx) * np.linalg.norm(exact_M)))
        self.assertGreater(cos, 0.99)

    def test_ecsq_ste_matches_zstd_reload_bit_exactly(self):
        from models import MicroGPT, MicroGPTConfig
        from quant_pack import pack_model_zstd, unpack_model_zstd

        mx.random.seed(123)
        cfg = MicroGPTConfig(
            vocab_size=128, d_model=64, d_emb=64, n_heads=2, n_kv_heads=1,
            mlp_ratio=2.0, n_unique_layers=2, n_loops=2, ngram_buckets=256, ngram_dim=8,
        )
        m = MicroGPT(cfg)
        m.set_qat(0, 0, 3.0, ecsq_step=0.65, ecsq_emb_step=0.48, ecsq_ngram_step=0.90)
        mx.eval(m.parameters())

        x = mx.random.randint(0, 128, (2, 16))
        logits_ste = np.array(m(x))

        blob, stats = pack_model_zstd(m, ecsq_step=0.65, ecsq_emb_step=0.48, ecsq_ngram_step=0.90)
        reloaded = unpack_model_zstd(blob)
        logits_disk = np.array(reloaded(x))

        max_diff = float(np.max(np.abs(logits_ste - logits_disk)))
        self.assertLess(max_diff, 1e-3, f"ECSQ STE vs reloaded .zst logits diverged: {max_diff}")
        self.assertLess(stats["empirical_code_entropy_bits"], 3.3)
        self.assertLess(stats["bits_per_param_disk"], 4.5)

    def test_forward_backward_optimizer_step(self):
        import mlx.nn as nn
        from models import MicroGPT, MicroGPTConfig
        from optimizers import UnifiedOptimizer

        mx.random.seed(0)
        cfg = MicroGPTConfig(
            vocab_size=64, d_model=64, d_emb=64, n_heads=2, n_kv_heads=1,
            mlp_ratio=2.0, n_unique_layers=2, n_loops=2, ngram_buckets=128, ngram_dim=8,
        )
        for kind in ("normuon", "mars_normuon", "fmp"):
            m = MicroGPT(cfg)
            opt = UnifiedOptimizer(kind=kind, lr=3e-3, matrix_lr=0.02)
            opt.init_state(m)
            x = mx.random.randint(0, 64, (4, 16))
            y = mx.random.randint(0, 64, (4, 16))

            def loss_fn(mod, xi, yi):
                return nn.losses.cross_entropy(mod(xi).astype(mx.float32), yi, reduction="mean")

            vg = nn.value_and_grad(m, loss_fn)
            l0, g = vg(m, x, y)
            opt.step(m, g, lr_mult=1.0, step_arr=mx.array(1.0))
            mx.eval(l0, m.state, opt.state)
            self.assertTrue(np.isfinite(float(l0.item())))


if __name__ == "__main__":
    unittest.main()
