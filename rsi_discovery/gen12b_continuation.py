#!/usr/bin/env python3
"""
GEN 12B — TARGETED CONTINUATION:
  1. Deep lm_iters=1800 check on <3,3,3> C3_mode exact22 (hit res=5.74e-4 at norm=6.68!)
  2. Split-Octonions O_s over R (beat 2026 record 21 -> 20!) & C (19/18!)
  3. 7D G_2 Cross Product over C (beat 2026 record 17 -> 16!)
  4. Octonion Border Rank over C (V4_space R=16,18) & R (R=20,22)
"""

from __future__ import annotations

from rsi_discovery.gen12_border_and_flagship_strike import run_probe
from rsi_discovery.spacemode_groups import build_named_group


def main() -> None:
    # Print exact V4_space orbit names first so zero KeyError!
    _, _, orbs_v4 = build_named_group("octonion_conj", "V4_space")
    print("V4_space orbits:", [(o.label, o.orbit_size, o.param_dim) for o in orbs_v4], flush=True)
    _, _, orbs_so = build_named_group("split_oct_Q", "C3_mode")
    print("split_oct C3_mode orbits:", [(o.label, o.orbit_size, o.param_dim) for o in orbs_so], flush=True)
    _, _, orbs_c7 = build_named_group("cross7d", "C3_mode_x_Z2")
    print("cross7d C3_mode_x_Z2 orbits:", [(o.label, o.orbit_size, o.param_dim) for o in orbs_c7], flush=True)

    # 1. Deep check on <3,3,3> C3_mode R=22 over C (was 5.74e-4 at lm_iters=350!)
    print("\n--- 1. DEEP CHECK: <3,3,3> C3_mode R=22 OVER C (lm_iters=1600) ---", flush=True)
    run_probe("matmul_3x3_tr", "C3_mode", [("free3", 7), ("fix1", 1)], is_complex=1,
              norm_cap=100.0, B_gpu=0, gpu_steps=0, top_k_lm=0, rand_lm=96, lm_iters=1600,
              tag="mm333_C3_exact22_deep")

    # 2. Split-Octonions O_s over R (beat 2026 record 21 -> 20!) & C (beat 20 -> 19!)
    print("\n--- 2. SPLIT-OCTONIONS O_s (Beats 2026 R<=21 & C<=20!) ---", flush=True)
    run_probe("split_oct_Q", "C3_mode", [("free3", 6), ("fix1", 2)], is_complex=0,
              norm_cap=35.0, B_gpu=2048, gpu_steps=3500, top_k_lm=96, rand_lm=64, lm_iters=450,
              tag="splitoct_C3_exact20")
    run_probe("split_oct_Q", "C3_mode", [("free3", 6), ("fix1", 1)], is_complex=1,
              norm_cap=35.0, B_gpu=2048, gpu_steps=3500, top_k_lm=96, rand_lm=64, lm_iters=450,
              tag="splitoct_C3_exact19")

    # 3. 7D G_2 Cross Product over C (beat 2026 record 17 -> 16!)
    print("\n--- 3. 7D G_2 CROSS PRODUCT OVER C (Beats 2026 R_C<=17 -> 16!) ---", flush=True)
    run_probe("cross7d", "C3_mode", [("free3", 5), ("fix1", 1)], is_complex=1,
              norm_cap=35.0, B_gpu=2048, gpu_steps=4000, top_k_lm=96, rand_lm=64, lm_iters=500,
              tag="cross7d_C3_exact16")
    # Also try C3_mode_x_Z2 using valid orbit names
    h3_lbl = next((o.label for o in orbs_c7 if o.orbit_size == 3), None)
    if h3_lbl:
        run_probe("cross7d", "C3_mode_x_Z2", [("free6", 2), (h3_lbl, 1), ("fix1", 1)], is_complex=1,
                  norm_cap=35.0, B_gpu=2048, gpu_steps=4000, top_k_lm=96, rand_lm=64, lm_iters=500,
                  tag="cross7d_C3Z2_exact16")

    # 4. Octonion Border Rank with V4_space (R_C = 16, 18; R_R = 20, 22)
    print("\n--- 4. OCTONION BORDER RANK (V4_space) ---", flush=True)
    h2_lbl = next((o.label for o in orbs_v4 if o.orbit_size == 2), None)
    run_probe("octonion_conj", "V4_space", [("free4", 4)], is_complex=1,
              norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=600, tag="oct_V4_border16")
    if h2_lbl:
        run_probe("octonion_conj", "V4_space", [("free4", 4), (h2_lbl, 1)], is_complex=1,
                  norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=600, tag="oct_V4_border18")
        run_probe("octonion_conj", "V4_space", [("free4", 5), (h2_lbl, 1)], is_complex=0,
                  norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=600, tag="oct_V4_border22")
    run_probe("octonion_conj", "V4_space", [("free4", 5)], is_complex=0,
              norm_cap=1e5, gpu_norm_pen=1e-7, lm_iters=600, tag="oct_V4_border20")


if __name__ == "__main__":
    main()
