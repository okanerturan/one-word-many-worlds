"""
2026 SOTA & Novel Matrix Optimizers in Pure Apple Silicon MLX (Metal GPU):
  Baselines (Zero Strawmen!):
    1. adamw          — Decoupled AdamW
    2. muon           — Keller Jordan's 5-step Newton-Schulz orthogonalized momentum + AdamW (1D/emb)
    3. normuon        — 2026 SOTA Row-Variance-Normalized Muon (exact Frobenius norm preservation)
    4. pe_normuon     — Polar-Express minimax 5-step NorMuon (2026 SOTA!)

  Novel Zero-SVD Spectral & Temporal Candidates (pure Metal GPU matmuls!):
    5. wiener         — Exact Augmented Tikhonov-Damped Polar Factor:
                        left block of Polar([X, tau * I_r]) = U (Sigma / sqrt(Sigma^2 + tau^2)) V^T
                        Suppresses Marchenko-Pastur mini-batch noise singular values while keeping
                        full orthogonalization on signal directions (zero SVD!).
    6. norwiener      — Augmented Wiener-Polar + exact NorMuon row-variance normalization.
    7. binor_pe       — Dual-Axis (Row + Col) Sinkhorn-normalized Polar Express (only m+n state!).
    8. dual_pe_normuon— Multi-Scale (Fast+Slow AdEMAMix-style) Momentum + Polar Express + NorMuon:
                        slow momentum boosts tail-singular-value SNR before Polar equalization!
    9. dual_norwiener — Multi-Scale Momentum + Augmented Wiener-Polar + NorMuon!
   10. mars_pe_normuon— MARS Variance-Reduced Gradient + Polar Express + NorMuon!
   11. specblend      — Polar-Express NorMuon + Residual Top-Signal Spectral Blending!
"""

from __future__ import annotations

import math
from typing import Any, Dict

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


# Standard 5-step quintic Newton-Schulz (Keller Jordan Muon)
NS_COEFFS_MUON = [
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
]

# Polar Express minimax optimal 5-step polynomial schedule (Amsel et al. 2025/2026)
NS_COEFFS_POLAR_EXPRESS = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]


def newton_schulz_polar(
    G: mx.array,
    coeffs=NS_COEFFS_MUON,
    cushion: float = 1.0,
) -> mx.array:
    """Compute approximate polar factor U V^T of 2D matrix G using 5 quintic NS steps in bf16."""
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    Xf = X.astype(mx.float32)
    norm = mx.sqrt(mx.sum(Xf * Xf)) * cushion + 1e-7
    X = (Xf / norm).astype(mx.bfloat16)
    for a, b, c in coeffs:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if transposed else X).astype(G.dtype)


def augmented_wiener_polar(
    G: mx.array,
    tau_rel: float = 0.25,
    coeffs=NS_COEFFS_POLAR_EXPRESS,
) -> mx.array:
    """
    EXACT ZERO-SVD TIKHONOV-DAMPED POLAR FACTOR (SPECTRAL WIENER FILTER)!

    Let X0 = G / ||G||_F (oriented wide: r x c with r <= c).
    Form Z = [X0, tau * I_r] / sqrt(1 + tau_rel^2), where tau = tau_rel / sqrt(r).
    Then ||Z||_F = 1 exactly, Z Z^T = (X0 X0^T + tau^2 I_r) / (1 + tau_rel^2),
    and the left r x c block of Polar(Z) = (Z Z^T)^{-1/2} Z is EXACTLY:
        U * diag(sigma / sqrt(sigma^2 + tau^2)) * V^T !!

    Rescaled to Frobenius norm sqrt(r) to match Muon's polar factor energy 1:1.
    """
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    r, c = X.shape
    Xf = X.astype(mx.float32)
    norm_x = mx.sqrt(mx.sum(Xf * Xf)) + 1e-7
    X0 = Xf / norm_x

    tau = tau_rel / math.sqrt(float(r))
    z_scale = math.sqrt(1.0 + tau_rel * tau_rel) * 1.01
    eye_r = mx.eye(r, dtype=mx.float32) * (tau / z_scale)
    Z = mx.concatenate([X0 / z_scale, eye_r], axis=1).astype(mx.bfloat16)

    for a, b, c_coef in coeffs:
        A = Z @ Z.T
        B = b * A + c_coef * (A @ A)
        Z = a * Z + B @ Z

    W = Z[:, :c].astype(mx.float32)
    w_norm = mx.sqrt(mx.sum(W * W)) + 1e-7
    W = W * (math.sqrt(float(r)) / w_norm)
    return (W.T if transposed else W).astype(G.dtype)


def _match_frob(upd: mx.array, target_norm: float) -> mx.array:
    cur = mx.sqrt(mx.sum(upd * upd)) + 1e-7
    return upd * (target_norm / cur)


class UnifiedOptimizer:
    """
    Controlled, apples-to-apples optimizer suite for Micro-LLM pretraining.
    Every Muon-family method uses identical aspect-ratio scaling:
        upd has ||upd||_F = sqrt(min(m, n))  =>  RMS(upd) = 1 / sqrt(max(m, n))
        aspect = sqrt(max(1, m / n))         =>  RMS(aspect * upd) = 1 / sqrt(n) = 1 / sqrt(d_in)
    """

    def __init__(
        self,
        kind: str,
        lr: float = 3e-3,
        matrix_lr: float = 0.02,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.95,
        muon_beta: float = 0.95,
        tau_rel: float = 0.25,
        blend_alpha: float = 0.85,
        slow_beta: float = 0.99,
        slow_alpha: float = 0.6,
        mars_gamma: float = 0.025,
        fmp_power: float = 0.25,
        fmp_eps: float = 1e-4,
        fmp_anneal_steps: int = 0,
        cautious_wd: bool = False,
        grad_clip: float = 1.0,
    ):
        self.kind = kind
        self.base_lr = lr
        self.base_matrix_lr = matrix_lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.muon_beta = muon_beta
        self.tau_rel = tau_rel
        self.blend_alpha = blend_alpha
        self.slow_beta = slow_beta
        self.slow_alpha = slow_alpha
        self.mars_gamma = mars_gamma
        self.fmp_power = fmp_power
        self.fmp_eps = fmp_eps
        self.fmp_anneal_steps = fmp_anneal_steps
        self.cautious_wd = cautious_wd
        self.grad_clip = grad_clip
        self.step_num = 0
        self.state: Dict[str, Dict[str, mx.array]] = {}

    def _is_matrix_param(self, key: str, p: mx.array) -> bool:
        if self.kind == "adamw":
            return False
        if p.ndim != 2:
            return False
        kl = key.lower()
        if "embed" in kl or "wte" in kl or "lm_head" in kl or "ngram" in kl or "lora" in kl:
            return False
        if min(p.shape) < 32:
            return False
        return True

    def init_state(self, model) -> None:
        """Pre-allocate all optimizer state tensors so `step` is 100% `mx.compile`-compatible!"""
        self.state = {}
        for key, p in tree_flatten(model.parameters()):
            pf = p.astype(mx.float32)
            if self._is_matrix_param(key, p):
                st: Dict[str, mx.array] = {"m": mx.zeros_like(pf)}
                if self.kind in (
                    "normuon",
                    "mars_normuon",
                    "pe_normuon",
                    "sharp_pe_normuon",
                    "norwiener",
                    "specblend",
                    "dual_pe_normuon",
                    "dual_norwiener",
                    "mars_pe_normuon",
                ):
                    st["v_row"] = mx.zeros((pf.shape[0], 1), dtype=mx.float32)
                if self.kind in ("binor_pe", "prewhite_pe", "whiten_polar", "fmp", "mars_fmp"):
                    st["v_row"] = mx.zeros((pf.shape[0], 1), dtype=mx.float32)
                    st["v_col"] = mx.zeros((1, pf.shape[1]), dtype=mx.float32)
                if self.kind == "diag_white_pe":
                    st["v_diag"] = mx.zeros_like(pf)
                    st["v_row"] = mx.zeros((pf.shape[0], 1), dtype=mx.float32)
                if self.kind in ("dual_pe_normuon", "dual_norwiener"):
                    st["m_slow"] = mx.zeros_like(pf)
                if self.kind in ("mars_normuon", "mars_pe_normuon", "mars_fmp"):
                    st["g_prev"] = mx.zeros_like(pf)
                self.state[key] = st
            else:
                self.state[key] = {"m": mx.zeros_like(pf), "v": mx.zeros_like(pf)}
        mx.eval(self.state)

    def step(self, model, grads, lr_mult: Any = 1.0, step_arr: Any = None) -> None:
        if not self.state:
            self.init_state(model)
        if step_arr is None:
            self.step_num += 1
            t = mx.array(float(self.step_num), dtype=mx.float32)
        else:
            t = step_arr
        lr_m = lr_mult if isinstance(lr_mult, mx.array) else mx.array(float(lr_mult), dtype=mx.float32)
        lr_adam = mx.array(self.base_lr, dtype=mx.float32) * lr_m
        lr_mat = mx.array(self.base_matrix_lr, dtype=mx.float32) * lr_m

        flat_params = tree_flatten(model.parameters())
        flat_grads_list = tree_flatten(grads)

        # Global gradient norm clipping (identical across ALL optimizers!)
        if self.grad_clip > 0.0:
            sq_sum = mx.array(0.0, dtype=mx.float32)
            for _, gv in flat_grads_list:
                gf = gv.astype(mx.float32)
                sq_sum = sq_sum + mx.sum(gf * gf)
            gnorm = mx.sqrt(sq_sum) + 1e-6
            clip_coef = mx.minimum(mx.array(1.0, dtype=mx.float32), self.grad_clip / gnorm)
        else:
            clip_coef = mx.array(1.0, dtype=mx.float32)

        flat_grads = {k: v.astype(mx.float32) * clip_coef for k, v in flat_grads_list}
        new_params = []

        bc1 = 1.0 - mx.power(self.beta1, t)
        bc2 = 1.0 - mx.power(self.beta2, t)
        bc_row = 1.0 - mx.power(0.95, t)
        bc_slow = 1.0 - mx.power(self.slow_beta, t)

        for key, p in flat_params:
            if key not in flat_grads:
                new_params.append((key, p))
                continue
            g = flat_grads[key]
            pf = p.astype(mx.float32)

            is_mat = self._is_matrix_param(key, p)
            st = self.state[key]

            if not is_mat:
                m = self.beta1 * st["m"] + (1.0 - self.beta1) * g
                v = self.beta2 * st["v"] + (1.0 - self.beta2) * (g * g)
                st["m"] = m
                st["v"] = v
                m_hat = m / bc1
                v_hat = v / bc2
                upd = m_hat / (mx.sqrt(v_hat) + 1e-8)
                wd = self.weight_decay if p.ndim >= 2 else 0.0
                if wd > 0.0:
                    if self.cautious_wd:
                        mask = (upd * pf >= 0).astype(mx.float32)
                        pf = pf - lr_adam * wd * pf * mask
                    else:
                        pf = pf * (1.0 - lr_adam * wd)
                pf = pf - lr_adam * upd
                new_params.append((key, pf.astype(p.dtype)))
            else:
                r_min = min(pf.shape[0], pf.shape[1])
                target_frob = math.sqrt(float(r_min))
                aspect = math.sqrt(max(1.0, pf.shape[0] / float(pf.shape[1])))

                # Momentum / variance reduction preprocessing
                if self.kind in ("mars_normuon", "mars_pe_normuon", "mars_fmp"):
                    # Safe Trust-Region MARS stochastic variance-reduced gradient (compile-safe branchless!):
                    # Clip the difference correction ||delta|| <= 0.35 * ||g|| so outlier batches can NEVER spike!
                    has_prev = (t > 1.5).astype(mx.float32)
                    delta = has_prev * self.mars_gamma * (self.muon_beta / (1.0 - self.muon_beta)) * (g - st["g_prev"])
                    d_norm = mx.sqrt(mx.sum(delta * delta)) + 1e-7
                    g_norm = mx.sqrt(mx.sum(g * g)) + 1e-7
                    delta = delta * mx.minimum(mx.array(1.0, dtype=mx.float32), (0.35 * g_norm) / d_norm)
                    c_g = g + delta
                    st["g_prev"] = g
                    m = self.muon_beta * st["m"] + (1.0 - self.muon_beta) * c_g
                    st["m"] = m
                    u_in = self.muon_beta * m + (1.0 - self.muon_beta) * c_g
                elif self.kind in ("dual_pe_normuon", "dual_norwiener"):
                    # Multi-scale fast + slow momentum (AdEMAMix-style for Polar!)
                    m = self.muon_beta * st["m"] + (1.0 - self.muon_beta) * g
                    m_slow = self.slow_beta * st["m_slow"] + (1.0 - self.slow_beta) * g
                    st["m"] = m
                    st["m_slow"] = m_slow
                    alpha_t = self.slow_alpha * mx.minimum(mx.array(1.0, dtype=mx.float32), t / 100.0)
                    u_fast = self.muon_beta * m + (1.0 - self.muon_beta) * g
                    u_in = u_fast + alpha_t * (m_slow / bc_slow)
                else:
                    m = self.muon_beta * st["m"] + (1.0 - self.muon_beta) * g
                    st["m"] = m
                    u_in = self.muon_beta * m + (1.0 - self.muon_beta) * g

                # Matrix orthogonalization / spectral shaping
                if self.kind == "muon":
                    upd = newton_schulz_polar(u_in, NS_COEFFS_MUON, cushion=1.0)

                elif self.kind in ("normuon", "mars_normuon"):
                    upd = newton_schulz_polar(u_in, NS_COEFFS_MUON, cushion=1.0)
                    orig_norm = mx.sqrt(mx.sum(upd * upd)) + 1e-7
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    st["v_row"] = v_row
                    upd = upd / (mx.sqrt(v_row / bc_row) + 1e-7)
                    upd = _match_frob(upd, orig_norm)

                elif self.kind in ("pe_normuon", "dual_pe_normuon", "mars_pe_normuon"):
                    upd = newton_schulz_polar(u_in, NS_COEFFS_POLAR_EXPRESS, cushion=1.01)
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    st["v_row"] = v_row
                    upd = upd / (mx.sqrt(v_row / bc_row) + 1e-7)
                    upd = _match_frob(upd, target_frob)

                elif self.kind == "sharp_pe_normuon":
                    # 7-step Polar Express (2 extra steps to fully equalize Zipfian tail singular values!)
                    coeffs7 = NS_COEFFS_POLAR_EXPRESS + [NS_COEFFS_POLAR_EXPRESS[-1], NS_COEFFS_POLAR_EXPRESS[-1]]
                    upd = newton_schulz_polar(u_in, coeffs7, cushion=1.01)
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    st["v_row"] = v_row
                    upd = upd / (mx.sqrt(v_row / bc_row) + 1e-7)
                    upd = _match_frob(upd, target_frob)

                elif self.kind == "binor_pe":
                    upd = newton_schulz_polar(u_in, NS_COEFFS_POLAR_EXPRESS, cushion=1.01)
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    col_ms = mx.mean(upd * upd, axis=0, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    v_col = 0.95 * st["v_col"] + 0.05 * col_ms
                    st["v_row"] = v_row
                    st["v_col"] = v_col
                    denom = mx.power((v_row / bc_row) * (v_col / bc_row) + 1e-12, 0.25)
                    upd = upd / denom
                    upd = _match_frob(upd, target_frob)

                elif self.kind in ("prewhite_pe", "fmp", "mars_fmp"):
                    # Factored-Metric Polar (FMP): Exact covariant Kronecker-metric Polar descent!
                    # Metric: ||X||^2 = ||D_r^p X D_c^p||_F^2, O(m+n) state, ZERO SVD!
                    # Exact steepest descent in induced spectral norm:
                    #   dW* = D_r^{-p} PolarExpress(D_r^{-p} M D_c^{-p}) D_c^{-p}
                    g_sq = g * g
                    v_row = self.beta2 * st["v_row"] + (1.0 - self.beta2) * mx.mean(g_sq, axis=1, keepdims=True)
                    v_col = self.beta2 * st["v_col"] + (1.0 - self.beta2) * mx.mean(g_sq, axis=0, keepdims=True)
                    st["v_row"] = v_row
                    st["v_col"] = v_col
                    vr = v_row / bc2
                    vc = v_col / bc2
                    vr = vr / (mx.mean(vr) + 1e-12)
                    vc = vc / (mx.mean(vc) + 1e-12)
                    if self.fmp_anneal_steps > 0:
                        # Smoothly anneal metric exponent p(t): fmp_power -> 0 over training!
                        frac = mx.minimum(mx.array(1.0, dtype=mx.float32), t / float(self.fmp_anneal_steps))
                        p_eff = self.fmp_power * 0.5 * (1.0 + mx.cos(math.pi * frac))
                    else:
                        p_eff = mx.array(self.fmp_power, dtype=mx.float32)
                    inv_r = mx.power(vr + self.fmp_eps, -p_eff)
                    inv_c = mx.power(vc + self.fmp_eps, -p_eff)
                    u_white = (u_in * inv_r) * inv_c
                    pol = newton_schulz_polar(u_white, NS_COEFFS_POLAR_EXPRESS, cushion=1.01)
                    upd = (pol * inv_r) * inv_c
                    upd = _match_frob(upd, target_frob)

                elif self.kind == "whiten_polar":
                    g_sq = g * g
                    v_row = self.beta2 * st["v_row"] + (1.0 - self.beta2) * mx.mean(g_sq, axis=1, keepdims=True)
                    v_col = self.beta2 * st["v_col"] + (1.0 - self.beta2) * mx.mean(g_sq, axis=0, keepdims=True)
                    st["v_row"] = v_row
                    st["v_col"] = v_col
                    vr = v_row / bc2
                    vc = v_col / bc2
                    vr = vr / (mx.mean(vr) + 1e-12)
                    vc = vc / (mx.mean(vc) + 1e-12)
                    u_white = (u_in * mx.power(vr + 1e-4, -0.25)) * mx.power(vc + 1e-4, -0.25)
                    upd = newton_schulz_polar(u_white, NS_COEFFS_POLAR_EXPRESS, cushion=1.01)
                    upd = _match_frob(upd, target_frob)

                elif self.kind == "diag_white_pe":
                    v_d = self.beta2 * st["v_diag"] + (1.0 - self.beta2) * (g * g)
                    st["v_diag"] = v_d
                    vd_hat = v_d / bc2
                    vd_norm = vd_hat / (mx.mean(vd_hat) + 1e-12)
                    u_pre = u_in * mx.power(vd_norm + 1e-4, -0.25)
                    upd = newton_schulz_polar(u_pre, NS_COEFFS_POLAR_EXPRESS, cushion=1.01)
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    st["v_row"] = v_row
                    upd = upd / (mx.sqrt(v_row / bc_row) + 1e-7)
                    upd = _match_frob(upd, target_frob)

                elif self.kind == "wiener":
                    upd = augmented_wiener_polar(u_in, tau_rel=self.tau_rel, coeffs=NS_COEFFS_POLAR_EXPRESS)

                elif self.kind in ("norwiener", "dual_norwiener"):
                    upd = augmented_wiener_polar(u_in, tau_rel=self.tau_rel, coeffs=NS_COEFFS_POLAR_EXPRESS)
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    st["v_row"] = v_row
                    upd = upd / (mx.sqrt(v_row / bc_row) + 1e-7)
                    upd = _match_frob(upd, target_frob)

                elif self.kind == "specblend":
                    pol = newton_schulz_polar(u_in, NS_COEFFS_POLAR_EXPRESS, cushion=1.01)
                    sig_part = _match_frob(u_in, target_frob)
                    upd = self.blend_alpha * pol + (1.0 - self.blend_alpha) * sig_part
                    row_ms = mx.mean(upd * upd, axis=1, keepdims=True)
                    v_row = 0.95 * st["v_row"] + 0.05 * row_ms
                    st["v_row"] = v_row
                    upd = upd / (mx.sqrt(v_row / bc_row) + 1e-7)
                    upd = _match_frob(upd, target_frob)

                else:
                    raise ValueError(f"Unknown optimizer kind: {self.kind}")

                if self.weight_decay > 0.0:
                    if self.cautious_wd:
                        mask = (upd * pf >= 0).astype(mx.float32)
                        pf = pf - lr_mat * self.weight_decay * pf * mask
                    else:
                        pf = pf * (1.0 - lr_mat * self.weight_decay)
                pf = pf - (lr_mat * aspect) * upd
                new_params.append((key, pf.astype(p.dtype)))

        model.update(tree_unflatten(new_params))
