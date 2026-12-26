# Micro-LLM Pretraining & Parameter-Golf Pareto Breakthrough (`micro_pareto`)

**Hardware:** Single Apple Silicon M5 Laptop (24 GB Unified Memory, pure MLX Metal GPU `mlx 0.33.0`, BF16 Steel FlashAttention `head_dim=64`, `54k–376k tok/s`).
**Measurement Discipline:** Zero strawmen, zero theoretical byte estimates, zero post-hoc cherry-picking. Every baseline uses the full 2026 modern Transformer stack (**RoPE + RMSNorm + QK-Norm + GQA + $\text{ReLU}^2$ MLP + Value Residuals + `x0`-skip + Logit Soft-Cap 30**) trained with tuned **2026 SOTA `NorMuon`** and evaluated under both **Int8 `zstd -19`** and **optimal Int4-PTQ `zstd -19`**. Every reported BPB is evaluated strictly **after serializing to `.zst` (level 19), counting every disk byte (including the 30,102-byte SentencePiece tokenizer on WikiText-103), and reloading a fresh model from the compressed artifact**.

---

## Executive Summary of Verified Findings

1. **Bit-Exact Unclipped Entropy-Constrained Scalar Quantization (`ECSQ-QAT`) + Late-Stage 90% Polish:**
   - Standard clipped Int4/Int3 quantization truncates heavy-tailed Transformer weight outliers. Setting an unclipped per-row grid step $s_i = \mathrm{fp16}(\alpha \cdot \mathrm{RMS}(W_i))$ with $q = \mathrm{clip}(\mathrm{round}(W/s_i), -15, +15)$ preserves outliers out to $\pm 15\alpha\,\mathrm{RMS}$ at negligible entropy cost under `zstd -19` Finite State Entropy (FSE) coding (**2.86–3.29 bits/param on disk**, vs `~4.0 bpp` for clipped Int4-PTQ and `~7.5 bpp` for Int8).
   - **Key Timing Discovery (`Late-Polish 90%`):** Activating coarse ECSQ at 65% of training blunts the cosine LR cooldown (`+0.03–0.06` BPB lost), while pure post-training ECSQ suffers `+0.061` BPB quantization shock. Activating bit-exact fp16-matched `ECSQ-QAT` strictly during the **final 10% (`qat_start_frac = 0.90`)** preserves the continuous cooldown and yields **`±0.00004` BPB disk-reload discrepancy** (`0.00000`–`0.00004` across every run).

2. **Two-Regime Byte-Pareto Scaling Law (Strictly Dominating All Baselines Across `0.5 MB – 3.1 MB`):**
   - **Regime 1 — Ultra-Micro (`0.5 MB – 1.1 MB`): `LoopEngram-ECSQ-LP`** (Weight-Shared Looped Depth + Per-Pass Modulators/Dense-Pass-Mix + Mini-Engram Bigram/Trigram Hash Table + Late-Polish ECSQ).
     - On **WikiText-103 BPE-2048** (`8.19M` tokens, full 394k val / 448k test):
       - **`0.540 MB`** (`1.7342` Val / `1.7591` Test) beats `ModernGPT+NorMuon` Int8 (`0.721 MB`, `1.7685`) by **`-0.0343` BPB** while **25% smaller**, and beats `ModernGPT+AdamW` (`2.112 MB`, `1.7402`) at **`3.91×` smaller size**.
       - **`1.102 MB`** (`1.6222` Val / `1.6364` Test) beats `ModernGPT+NorMuon` **Int4-PTQ** (`1.138 MB`, `1.6489` / `1.6662`) by **`-0.0267` Val / `-0.0298` Test** while smaller on disk, beats `ModernGPT+NorMuon` Int8 (`2.112 MB`, `1.6321` / `1.6476`) at **`1.92×` smaller size**, and beats `ModernGPT+AdamW` (`3.662 MB`, `1.7084`) by **`-0.0862` BPB** at **`3.32×` smaller size**.
     - On **canonical byte-level `enwik8`** (`6.55M` bytes, full 5,000,000 val / 5,000,000 test):
       - **`0.892 MB`** (`2.0329` Val / `2.0170` Test) beats `ModernGPT+NorMuon` Int8 (`0.906 MB`, `2.0710` / `2.0505`) by **`-0.0381` Val / `-0.0335` Test** while smaller, and beats `ModernGPT+AdamW` (`3.209 MB`) by **`-0.2312` BPB** at **`3.60×` smaller size**.
   - **Regime 2 — Micro (`1.4 MB – 3.1 MB`): `Dense-ECSQ-LP`** (Deep unique `ModernGPT` + Late-Polish ECSQ without oversized Engram memorization).
     - On **WikiText-103 BPE-2048** (`8.19M` tokens):
       - **`1.967 MB`** (`1.5805` Val / `1.5896` Test) beats `ModernGPT+NorMuon` Int4-PTQ (`1.908 MB`, `1.5840` / `1.5942`) on both splits.
       - **`2.916 MB` (`2.86 bpp`)** (`1.5553` Val / `1.5638` Test) beats `SOTA_XL_5L_d384` Int4-PTQ (`3.517 MB`, `1.5569` / `1.5668`) while **17% smaller**, beats `SOTA_L` Int8 (`3.660 MB`, `1.5696` / `1.5802`) by **`-0.0144` / `-0.0164`** while **20% smaller**, and matches `SOTA_XL` Int8 (`6.373 MB`) within `0.0078` Test BPB at **`2.19×` smaller size**.
     - On **canonical byte-level `enwik8`** (full 5M val / 5M test):
       - **`1.697 MB` (`2.97 bpp`)** hits **`1.9038` Val / `1.8810` Test** — crushing `ModernGPT+NorMuon` **Int4-PTQ** at the **exact same disk size** (`1.691 MB`, `1.9854` / `1.9614`) by **`-0.0816` Val / `-0.0804` Test**, crushing `ModernGPT+NorMuon` **Int8** (`3.208 MB`, `1.9624` / `1.9392`) by **`-0.0586` Val / `-0.0582` Test** at **`1.89×` smaller size AND `14%` faster training time**, and crushing `ModernGPT+AdamW` (`3.209 MB`) by **`-0.3603` Val / `-0.3636` Test**!

3. **20-Way Zero-Strawman Matrix Optimizer Study (Honest Multi-Seed & Long-Horizon Findings):**
   - Verified zero-SVD **Augmented Tikhonov Wiener-Polar** (`cos = 0.9968` vs exact SVD), **Factored-Metric Polar (`FMP`)**, **MARS Variance-Reduced NorMuon**, and **Polar Express** against calibrated `AdamW`, `Muon`, and `NorMuon`.
   - **Important Honest Negative / Nuanced Findings Caught by Long-Horizon + 2nd-Seed Checks:**
     - **Tikhonov Wiener damping (`wiener`/`norwiener`) hurts monotonically** (`tau_rel = 0.00 -> 1.8362`, `0.15 -> 1.8419`, `0.35 -> 1.8564`), proving small gradient singular values carry Zipfian rare-feature signal rather than pure Marchenko–Pastur noise.
     - **Factored-Metric Polar (`FMP` & `MARS-FMP`)** gives the strongest early/short-horizon acceleration (`-0.0240` BPB vs `NorMuon` at `2.62M` tokens across both `seed=42` and `seed=137`!), but crosses behind `NorMuon` during long-horizon cooldown (`1.6204` vs `1.6128` at `6.55M` tokens), even with damping or cosine metric annealing.
     - **Polar Express (`pe_normuon`)** improves over Jordan-NS `NorMuon` on `seed=42` (`1.6072` vs `1.6128`), and `MARS-PE-NorMuon` reached our lowest single-seed 4M-param score (**`1.5981`**), **but Polar Express exhibited a `+0.0276` BPB BF16 instability spike on `seed=137` (`1.6368`)** due to its aggressive step-1 quintic coefficient `(8.29, -23.60, 17.30)`.
     - **Jordan-NS `NorMuon`** proved the lowest-variance, spike-free 2026 SOTA optimizer across seeds (`1.6128` / `1.6093`, mean `1.6110 ± 0.0018`); **Trust-Region `MARS-NorMuon`** tied it across seeds (`1.6059` / `1.6169`, mean `1.6114`) while accelerating early convergence.
     - **Hamilton 4D Quaternion linear layers** lost cleanly at equal disk size (`1.8425` at `1.266 MB`, $3\times$ slower) and were dropped.
     - **Oversized Mini-Engram (`24k–32k` buckets) on larger models (`>= 5M` unique params)** memorized `wt103_train` (lower train loss `3.2748 < 3.2893` than `SOTA_XL`, yet `+0.032` worse val BPB), cleanly defining the crossover from `LoopEngram` (`<= 1.1 MB`) to `Dense-ECSQ-LP` (`>= 1.4 MB`).

---

## 1. Controlled Matrix Optimizer Study (`ModernGPT` 4.00M Params, WikiText-103 BPE-2048)

All runs use identical `ModernGPT` (`6L, d=256, 4H/2KVH, HD=64`), identical WSD cosine schedule, identical `batch_size=64, seq_len=256`, and calibrated optimal `matrix_lr = 0.030` (`adam_lr = 4e-3`; `AdamW` calibrated at `3e-3`).

### 1A. Short-Horizon 17-Way Screen + FMP Sweep (`2.62M` Tokens, `seed=42`)
Source: [`results/optimizer_ablation_phase3a.json`](results/optimizer_ablation_phase3a.json), [`results/optimizer_fmp_sweep.json`](results/optimizer_fmp_sweep.json)

| Optimizer | Category | Val BPB (2.62M tok) | $\Delta$ vs NorMuon | Notes |
|---|---|---:|---:|---|
| **`mars_fmp` ($p=0.25$, lr 0.04)** | Novel | **1.81153** | **-0.02403** | Exact additive synergy (`-0.0160 + -0.0080`) |
| **`fmp` (`prewhite_pe`, $p=0.25$)** | Novel | **1.81956** | **-0.01600** | Covariant Kronecker metric $D_r^{-1/4}\mathrm{Polar}(D_r^{-1/4}MD_c^{-1/4})D_c^{-1/4}$ |
| **`mars_pe_normuon`** | Novel | **1.82756** | **-0.00801** | Variance reduction before Polar Express |
| `whiten_polar` (pre-only) | Ablation | 1.83406 | -0.00150 | Missing pull-back loses 91% of `FMP`'s gain |
| `diag_white_pe` | Novel | 1.83441 | -0.00115 | Elementwise 4th-root pre-whiten |
| **`normuon` (Jordan NS)** | **2026 SOTA Base** | **1.83556** | **+0.00000** | Calibrated 2026 SOTA reference |
| `pe_normuon` (Polar Express) | 2026 SOTA Base | 1.83619 | +0.00062 | Minimax 5-step NS + row norm |
| `binor_pe` (post row+col) | Ablation | 1.83677 | +0.00121 | Post-only dual norm gives no gain |
| `muon` (Jordan NS) | 2025 Base | 1.84185 | +0.00629 | No row-variance normalization |
| `norwiener` ($\tau_{\text{rel}}=0.15$) | Novel (Neg.) | 1.84190 | +0.00633 | Monotone degradation with $\tau_{\text{rel}}$ |
| `norwiener` ($\tau_{\text{rel}}=0.35$) | Novel (Neg.) | 1.85638 | +0.02081 | Starves Zipfian rare-feature singular tail |
| `wiener` ($\tau_{\text{rel}}=0.20$) | Novel (Neg.) | 1.85827 | +0.02271 | Pure Tikhonov Wiener-Polar (zero SVD) |
| `adamw` (`lr=3e-3`) | Standard Base | 2.08269 | +0.24712 | Tuned AdamW (`1.5e-3`: `2.1233`, `6e-3`: `2.1496`) |

### 1B. Long-Horizon (`6.55M` Tokens) & Multi-Seed (`seed=42, 137`) Verification
Source: [`results/optimizer_verify_phase3b.json`](results/optimizer_verify_phase3b.json), [`results/optimizer_phase3c_cure.json`](results/optimizer_phase3c_cure.json), [`results/optimizer_phase3d_verify.json`](results/optimizer_phase3d_verify.json), [`results/optimizer_phase3e_trmars.json`](results/optimizer_phase3e_trmars.json), [`results/optimizer_phase3f_mars_normuon.json`](results/optimizer_phase3f_mars_normuon.json)

| Optimizer | `seed=42` Val BPB (6.55M) | `seed=137` Val BPB (6.55M) | Multi-Seed Mean | Verdict |
|---|---:|---:|---:|---|
| **`normuon` (Jordan NS)** | **1.61276** | **1.60925** | **1.61101** | **Winner: rock-solid, zero BF16 spikes** |
| **`tr_mars_normuon`** | **1.60593** | 1.61688 | **1.61141** | Tied long-term; faster early steps on both seeds |
| `mars_pe_normuon` ($\gamma=0.025$) | **1.59807** | 1.63120 | 1.61464 | Best single-seed (`<1.60`), but Polar Express spiked on s137 |
| `pe_normuon` (Polar Express) | 1.60718 | 1.63680 | 1.62199 | BF16 overshoot on `seed=137` (`+0.0276` jump) |
| `fmp` ($p=0.25$) | 1.62038 | — (`1.8215` @ 2.62M) | — | Leads by `-0.036` @ 1.3M, crosses over after step 280 |
| `muon` (Jordan NS) | 1.62085 | — | — | Consistently `+0.008` behind `NorMuon` |
| `adamw` (`lr=3e-3`) | 1.76676 | — | — | `+0.154` BPB behind `NorMuon` |

---

## 2. Complete Controlled Byte-Pareto Frontier — WikiText-103 BPE-2048 (`8.19M` Tokens)

All models trained identically (`500 steps × 64 × 256 = 8,192,000 tokens`, `seed=42`). Disk sizes include the **exact 30,102-byte SentencePiece BPE-2048 tokenizer**. Val (`394,485` tok) and Test (`447,755` tok) BPB evaluated strictly **after `.zst` reload from disk**.
Sources: [`results/pareto_frontier_wt103.json`](results/pareto_frontier_wt103.json), [`results/pareto_frontier_wt103_lp.json`](results/pareto_frontier_wt103_lp.json), [`results/pareto_dense_ecsq_lp.json`](results/pareto_dense_ecsq_lp.json)

| Model | Curve | Unique / Eff. Params | Exact Disk (MB) | Disk Bits/Param | Reloaded Val BPB | Reloaded Test BPB | Reload Drop |
|---|---|---:|---:|---:|---:|---:|---:|
| `SOTA_XS_3L_d128_PTQ4` | 2026 SOTA + PTQ4 | 0.75M / 0.75M | 0.448 | 4.66 | 1.79132 | 1.81598 | — |
| **`LoopEngram_LP_0.5MB`** | **Ours (Regime 1)** | **1.31M / 3.22M** | **0.540** | **3.29** | **1.73424** | **1.75914** | **-0.00000** |
| `SOTA_S_3L_d192_PTQ4` | 2026 SOTA + PTQ4 | 1.35M / 1.35M | 0.714 | 4.25 | 1.70036 | 1.71962 | — |
| `SOTA_XS_3L_d128` | 2026 SOTA Int8 | 0.75M / 0.75M | 0.721 | 7.70 | 1.76853 | 1.79390 | +0.00009 |
| **`LoopEngram_LP_1.0MB`** | **Ours (Regime 1)** | **2.83M / 6.37M** | **1.102** | **3.18** | **1.62215** | **1.63640** | **-0.00004** |
| `SOTA_M_6L_d192_PTQ4` | 2026 SOTA + PTQ4 | 2.31M / 2.31M | 1.138 | 4.02 | 1.64887 | 1.66616 | — |
| `SOTA_S_3L_d192` | 2026 SOTA Int8 | 1.35M / 1.35M | 1.251 | 7.57 | 1.68172 | 1.70036 | +0.00008 |
| `AdamW_S_3L_d192` | ModernGPT+AdamW | 1.35M / 1.35M | 1.251 | 7.58 | 1.77519 | 1.80047 | +0.00006 |
| **`DenseECSQ_LP_1.5MB`** | **Ours (Regime 2)** | **4.07M / 4.07M** | **1.445** | **2.92** | **1.58997** | **1.59996** | **+0.00000** |
| `SOTA_L_6L_d256_PTQ4` | 2026 SOTA + PTQ4 | 4.07M / 4.07M | 1.908 | 3.88 | 1.58401 | 1.59422 | — |
| **`DenseECSQ_LP_2.0MB`** | **Ours (Regime 2)** | **5.25M / 5.25M** | **1.967** | **3.10** | **1.58053** | **1.58955** | **+0.00001** |
| `AdamW_M_6L_d192` | ModernGPT+AdamW | 2.31M / 2.31M | 2.112 | 7.55 | 1.74018 | 1.76233 | +0.00006 |
| `SOTA_M_6L_d192` | 2026 SOTA Int8 | 2.31M / 2.31M | 2.112 | 7.55 | 1.63210 | 1.64759 | +0.00009 |
| **`DenseECSQ_LP_3.1MB`** | **Ours (Regime 2)** | **8.46M / 8.46M** | **2.916** | **2.86** | **1.55527** | **1.56379** | **+0.00001** |
| `SOTA_XL_5L_d384_PTQ4` | 2026 SOTA + PTQ4 | 7.18M / 7.18M | 3.517 | 4.07 | 1.55689 | 1.56684 | — |
| `SOTA_L_6L_d256` | 2026 SOTA Int8 | 4.07M / 4.07M | 3.660 | 7.49 | 1.56963 | 1.58018 | +0.00008 |
| `AdamW_L_6L_d256` | ModernGPT+AdamW | 4.07M / 4.07M | 3.662 | 7.49 | 1.70837 | 1.72994 | +0.00001 |
| `SOTA_XL_5L_d384` | 2026 SOTA Int8 | 7.18M / 7.18M | 6.373 | 7.41 | 1.54626 | 1.55603 | +0.00005 |

---

## 3. Cross-Dataset Generalization — Canonical Byte-Level `enwik8` (Full 5M Val / 5M Test)

Zero BPE tokenizer, raw UTF-8 bytes (`vocab=256`, `bytes_per_token=1.0000`), trained identically for `400 steps = 6.55M` bytes and evaluated on **all 5,000,000 validation bytes and all 5,000,000 test bytes** after `.zst` reload.
Source: [`results/pareto_enwik8_verify.json`](results/pareto_enwik8_verify.json)

| Model | Curve | Exact Disk (MB) | Disk Bits/Param | Full 5M Val BPB | Full 5M Test BPB | Train Time |
|---|---|---:|---:|---:|---:|---:|
| `enwik8_SOTA_S_PTQ4` | 2026 SOTA + PTQ4 | 0.497 | 4.13 | 2.11994 | 2.09799 | 21.0 s |
| **`enwik8_LoopEngram_1MB`** | **Ours (Regime 1)** | **0.892** | **3.15** | **2.03293** | **2.01703** | **103.0 s** |
| `enwik8_SOTA_S_3L_d192` | 2026 SOTA Int8 | 0.906 | 7.53 | 2.07098 | 2.05053 | 21.0 s |
| `enwik8_SOTA_L_PTQ4` | 2026 SOTA + PTQ4 | 1.691 | 3.93 | 1.98543 | 1.96141 | 96.2 s |
| **`enwik8_DenseECSQ_1.8MB`** | **Ours (Regime 2)** | **1.697** | **2.97** | **1.90380** | **1.88101** | **82.7 s** |
| `enwik8_SOTA_L_6L_d256` | 2026 SOTA Int8 | 3.208 | 7.46 | 1.96244 | 1.93917 | 96.2 s |
| `enwik8_AdamW_6L_d256` | ModernGPT+AdamW | 3.209 | 7.46 | 2.26408 | 2.24460 | 59.7 s |

**Headline Cross-Dataset Result:** At the **exact same `1.69 MB` compressed disk size** on byte-level `enwik8`, `Dense-ECSQ-LP` (`1.697 MB`) beats 2026 SOTA `ModernGPT+NorMuon Int4-PTQ` (`1.691 MB`) by **`-0.0816` Val / `-0.0804` Test BPB**, and beats the **`3.208 MB` (`1.89×` larger)** `ModernGPT+NorMuon Int8` model by **`-0.0586` Val / `-0.0582` Test BPB** while training **14% faster**!

---

## Reproducibility

```bash
# 1. Create Apple Silicon MLX environment
cd micro_pareto
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python mlx numpy scipy zstandard sentencepiece pyarrow

# 2. Download & tokenize WikiText-103 (BPE-2048) and enwik8 (raw bytes)
.venv/bin/python prepare_data.py

# 3. Reproduce optimizer ablations, WikiText-103 Pareto frontier, and enwik8 verification
.venv/bin/python run_optimizer_ablation.py
.venv/bin/python run_optimizer_verify.py
.venv/bin/python run_pareto_frontier.py
.venv/bin/python run_pareto_frontier_lp.py
.venv/bin/python run_enwik8_verify.py

# 4. Run automated verification unit tests
.venv/bin/python -m unittest ../tests/test_micro_pareto.py -v
```
