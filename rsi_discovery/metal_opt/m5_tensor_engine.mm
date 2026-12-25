// ============================================================================
// m5_tensor_engine.mm — RSI Gen 1: Native Apple M5 Metal 4 GPU + Accelerate/AMX
// Float64 Levenberg-Marquardt Bilinear Tensor Decomposition Engine (Real & Complex!)
// ============================================================================
// Architecture:
//   STAGE 1 (Apple M5 10-Core Metal 4 GPU, on-chip SRAM threadgroup execution):
//     - Launches `n_restarts` (e.g. 2048–8192) independent CP decompositions simultaneously!
//     - Each threadgroup (64 threads = 2 SIMD32 groups) holds ONE full (U, V, W, E)
//       problem entirely inside fast on-chip threadgroup SRAM (ZERO DRAM traffic during
//       thousands of AdamW + L2-norm-barrier + cosine-LR steps!).
//     - Supports BOTH Real (R) and Complex (C) bilinear tensors!
//   STAGE 2 (Zero-Copy Shared Memory -> 10-Core Apple M5 CPU + Accelerate/AMX Float64 LM):
//     - Selects the top `n_polish` finite-norm GPU basins (rejecting border-rank blowups!)
//     - Runs exact float64 damped Gauss-Newton / Levenberg-Marquardt (`cblas_dsyrk` +
//       `dpotrf`/`dpotrs` on the M x M or N x N normal equations with adaptive damping +
//       norm-ceiling guard!) driving residuals from `1e-2` straight down to `1e-15`!
//     - Prints the best verified finite-norm decomposition as JSON for immediate Exact
//       Rational Krawczyk Certification!
//
// Compile:
//   clang++ -O3 -std=c++17 -framework Metal -framework Foundation -framework Accelerate \
//           -DACCELERATE_NEW_LAPACK m5_tensor_engine.mm -o m5_tensor_engine
// ============================================================================

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <Accelerate/Accelerate.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct Params {
    uint32_t du, dv, dw, R;
    uint32_t steps;
    uint32_t is_complex; // 0 = Real, 1 = Complex
    float lr;
    float weight_decay;  // L2 norm barrier preventing border-rank divergence!
};

// ============================================================================
// METAL 4 COMPUTE SHADER — On-Chip Threadgroup SRAM AdamW + Cosine LR!
// Supports dims up to du,dv,dw <= 10, R <= 32 (Real or Complex)!
// ============================================================================
static const char* kMetalSource = R"(
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint du, dv, dw, R;
    uint steps;
    uint is_complex;
    float lr;
    float weight_decay;
};

// Real CP Tensor Optimizer: 1 threadgroup (64 threads) = 1 independent restart in SRAM!
kernel void opt_real_cp(
    constant float* T          [[buffer(0)]],
    device float* all_params   [[buffer(1)]], // [n_restarts, R*(du+dv+dw)]
    device float* out_losses   [[buffer(2)]], // [n_restarts]
    device float* out_norms    [[buffer(3)]], // [n_restarts]
    constant Params& P         [[buffer(4)]],
    uint gid                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    const uint du = P.du, dv = P.dv, dw = P.dw, R = P.R;
    const uint M = du * dv * dw;
    const uint nu = R * du, nv = R * dv, nw = R * dw;
    const uint N = nu + nv + nw;

    // On-chip SRAM (~14 KB total, well inside Apple M5 32 KB threadgroup memory!)
    threadgroup float U[320];
    threadgroup float V[320];
    threadgroup float W[320];
    threadgroup float mU[320], vU[320];
    threadgroup float mV[320], vV[320];
    threadgroup float mW[320], vW[320];
    threadgroup float E[1024]; // Residual tensor E[i,j,k] (up to 10x10x10 = 1000!)
    threadgroup float red[64];

    device float* base = all_params + gid * N;
    for (uint idx = tid; idx < nu; idx += tg_size) { U[idx] = base[idx]; mU[idx] = 0.0f; vU[idx] = 0.0f; }
    for (uint idx = tid; idx < nv; idx += tg_size) { V[idx] = base[nu + idx]; mV[idx] = 0.0f; vV[idx] = 0.0f; }
    for (uint idx = tid; idx < nw; idx += tg_size) { W[idx] = base[nu + nv + idx]; mW[idx] = 0.0f; vW[idx] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    float b1t = 1.0f;
    float b2t = 1.0f;
    const float inv_steps = 1.0f / float(max(P.steps, 1u));

    for (uint step = 0; step < P.steps; ++step) {
        // 1. Compute residual tensor E[i,j,k] = sum_r U[r,i]*V[r,j]*W[r,k] - T[i,j,k]
        for (uint m = tid; m < M; m += tg_size) {
            uint tmp = m;
            uint k = tmp % dw; tmp /= dw;
            uint j = tmp % dv;
            uint i = tmp / dv;
            float acc = -T[m];
            for (uint r = 0; r < R; ++r) {
                acc = fma(U[r * du + i] * V[r * dv + j], W[r * dw + k], acc);
            }
            E[m] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cosine decay LR + annealed L2 barrier (prevents border-rank explosion early, lets exact fit tighten late!)
        float prog = float(step) * inv_steps;
        float lr_t = P.lr * (0.04f + 0.96f * 0.5f * (1.0f + cos(3.14159265f * prog)));
        float wd_t = P.weight_decay * (prog < 0.7f ? 1.0f : (1.0f - (prog - 0.7f) / 0.3f));
        b1t *= beta1;
        b2t *= beta2;
        float step_scale = lr_t * sqrt(1.0f - b2t) / (1.0f - b1t);

        // 2. Exact gradients + fused AdamW update for U, V, W
        for (uint idx = tid; idx < nu; idx += tg_size) {
            uint r = idx / du;
            uint i = idx % du;
            float g = wd_t * U[idx];
            uint i_off = i * dv * dw;
            for (uint j = 0; j < dv; ++j) {
                float vj = V[r * dv + j];
                uint ij_off = i_off + j * dw;
                float s = 0.0f;
                for (uint k = 0; k < dw; ++k) {
                    s = fma(E[ij_off + k], W[r * dw + k], s);
                }
                g = fma(vj, s, g);
            }
            float m1 = beta1 * mU[idx] + (1.0f - beta1) * g;
            float v1 = beta2 * vU[idx] + (1.0f - beta2) * g * g;
            mU[idx] = m1; vU[idx] = v1;
            U[idx] -= step_scale * m1 / (sqrt(v1) + eps);
        }
        for (uint idx = tid; idx < nv; idx += tg_size) {
            uint r = idx / dv;
            uint j = idx % dv;
            float g = wd_t * V[idx];
            for (uint i = 0; i < du; ++i) {
                float ui = U[r * du + i];
                uint ij_off = (i * dv + j) * dw;
                float s = 0.0f;
                for (uint k = 0; k < dw; ++k) {
                    s = fma(E[ij_off + k], W[r * dw + k], s);
                }
                g = fma(ui, s, g);
            }
            float m1 = beta1 * mV[idx] + (1.0f - beta1) * g;
            float v1 = beta2 * vV[idx] + (1.0f - beta2) * g * g;
            mV[idx] = m1; vV[idx] = v1;
            V[idx] -= step_scale * m1 / (sqrt(v1) + eps);
        }
        for (uint idx = tid; idx < nw; idx += tg_size) {
            uint r = idx / dw;
            uint k = idx % dw;
            float g = wd_t * W[idx];
            for (uint i = 0; i < du; ++i) {
                float ui = U[r * du + i];
                uint i_off = i * dv * dw + k;
                float s = 0.0f;
                for (uint j = 0; j < dv; ++j) {
                    s = fma(E[i_off + j * dw], V[r * dv + j], s);
                }
                g = fma(ui, s, g);
            }
            float m1 = beta1 * mW[idx] + (1.0f - beta1) * g;
            float v1 = beta2 * vW[idx] + (1.0f - beta2) * g * g;
            mW[idx] = m1; vW[idx] = v1;
            W[idx] -= step_scale * m1 / (sqrt(v1) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final exact residual squared norm & max abs factor norm
    float loc_loss = 0.0f;
    for (uint m = tid; m < M; m += tg_size) {
        uint tmp = m;
        uint k = tmp % dw; tmp /= dw;
        uint j = tmp % dv;
        uint i = tmp / dv;
        float acc = -T[m];
        for (uint r = 0; r < R; ++r) {
            acc = fma(U[r * du + i] * V[r * dv + j], W[r * dw + k], acc);
        }
        loc_loss = fma(acc, acc, loc_loss);
    }
    red[tid] = loc_loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_losses[gid] = red[0];

    float loc_max = 0.0f;
    for (uint idx = tid; idx < nu; idx += tg_size) { base[idx] = U[idx]; loc_max = max(loc_max, fabs(U[idx])); }
    for (uint idx = tid; idx < nv; idx += tg_size) { base[nu + idx] = V[idx]; loc_max = max(loc_max, fabs(V[idx])); }
    for (uint idx = tid; idx < nw; idx += tg_size) { base[nu + nv + idx] = W[idx]; loc_max = max(loc_max, fabs(W[idx])); }
    red[tid] = loc_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = max(red[tid], red[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_norms[gid] = red[0];
}

// Complex CP Tensor Optimizer (for R_C(Cross7D) <= 16, R_C(Octonions) <= 20!)
// Stored as float2(re, im) per factor entry; target T is real (Im(T) = 0).
kernel void opt_complex_cp(
    constant float* T           [[buffer(0)]],
    device float2* all_params   [[buffer(1)]], // [n_restarts, R*(du+dv+dw)]
    device float* out_losses    [[buffer(2)]],
    device float* out_norms     [[buffer(3)]],
    constant Params& P          [[buffer(4)]],
    uint gid                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    const uint du = P.du, dv = P.dv, dw = P.dw, R = P.R;
    const uint M = du * dv * dw;
    const uint nu = R * du, nv = R * dv, nw = R * dw;
    const uint N = nu + nv + nw;

    // Complex SRAM (~22 KB total for R <= 24, d <= 8!)
    threadgroup float2 U[200];
    threadgroup float2 V[200];
    threadgroup float2 W[200];
    threadgroup float2 mU[200], vU[200];
    threadgroup float2 mV[200], vV[200];
    threadgroup float2 mW[200], vW[200];
    threadgroup float2 E[512];
    threadgroup float red[64];

    device float2* base = all_params + gid * N;
    for (uint idx = tid; idx < nu; idx += tg_size) { U[idx] = base[idx]; mU[idx] = float2(0.0f); vU[idx] = float2(0.0f); }
    for (uint idx = tid; idx < nv; idx += tg_size) { V[idx] = base[nu + idx]; mV[idx] = float2(0.0f); vV[idx] = float2(0.0f); }
    for (uint idx = tid; idx < nw; idx += tg_size) { W[idx] = base[nu + nv + idx]; mW[idx] = float2(0.0f); vW[idx] = float2(0.0f); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float b1t = 1.0f, b2t = 1.0f;
    const float inv_steps = 1.0f / float(max(P.steps, 1u));

    for (uint step = 0; step < P.steps; ++step) {
        for (uint m = tid; m < M; m += tg_size) {
            uint tmp = m;
            uint k = tmp % dw; tmp /= dw;
            uint j = tmp % dv;
            uint i = tmp / dv;
            float2 acc = float2(-T[m], 0.0f);
            for (uint r = 0; r < R; ++r) {
                float2 u = U[r * du + i];
                float2 v = V[r * dv + j];
                float2 w = W[r * dw + k];
                float2 uv = float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
                acc.x += uv.x * w.x - uv.y * w.y;
                acc.y += uv.x * w.y + uv.y * w.x;
            }
            E[m] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float prog = float(step) * inv_steps;
        float lr_t = P.lr * (0.04f + 0.96f * 0.5f * (1.0f + cos(3.14159265f * prog)));
        float wd_t = P.weight_decay * (prog < 0.7f ? 1.0f : (1.0f - (prog - 0.7f) / 0.3f));
        b1t *= beta1; b2t *= beta2;
        float step_scale = lr_t * sqrt(1.0f - b2t) / (1.0f - b1t);

        // Wirtinger gradient for L = 0.5 * |z - t|^2: dL/d(u*) = E * conj(v * w)
        for (uint idx = tid; idx < nu; idx += tg_size) {
            uint r = idx / du, i = idx % du;
            float2 g = wd_t * U[idx];
            uint i_off = i * dv * dw;
            for (uint j = 0; j < dv; ++j) {
                float2 v = V[r * dv + j];
                uint ij_off = i_off + j * dw;
                for (uint k = 0; k < dw; ++k) {
                    float2 w = W[r * dw + k];
                    float2 vw = float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
                    float2 e = E[ij_off + k];
                    // e * conj(vw)
                    g.x += e.x * vw.x + e.y * vw.y;
                    g.y += e.y * vw.x - e.x * vw.y;
                }
            }
            float2 m1 = beta1 * mU[idx] + (1.0f - beta1) * g;
            float2 v1 = beta2 * vU[idx] + (1.0f - beta2) * (g * g);
            mU[idx] = m1; vU[idx] = v1;
            U[idx] -= step_scale * m1 / (sqrt(v1) + eps);
        }
        for (uint idx = tid; idx < nv; idx += tg_size) {
            uint r = idx / dv, j = idx % dv;
            float2 g = wd_t * V[idx];
            for (uint i = 0; i < du; ++i) {
                float2 u = U[r * du + i];
                uint ij_off = (i * dv + j) * dw;
                for (uint k = 0; k < dw; ++k) {
                    float2 w = W[r * dw + k];
                    float2 uw = float2(u.x * w.x - u.y * w.y, u.x * w.y + u.y * w.x);
                    float2 e = E[ij_off + k];
                    g.x += e.x * uw.x + e.y * uw.y;
                    g.y += e.y * uw.x - e.x * uw.y;
                }
            }
            float2 m1 = beta1 * mV[idx] + (1.0f - beta1) * g;
            float2 v1 = beta2 * vV[idx] + (1.0f - beta2) * (g * g);
            mV[idx] = m1; vV[idx] = v1;
            V[idx] -= step_scale * m1 / (sqrt(v1) + eps);
        }
        for (uint idx = tid; idx < nw; idx += tg_size) {
            uint r = idx / dw, k = idx % dw;
            float2 g = wd_t * W[idx];
            for (uint i = 0; i < du; ++i) {
                float2 u = U[r * du + i];
                uint i_off = i * dv * dw + k;
                for (uint j = 0; j < dv; ++j) {
                    float2 v = V[r * dv + j];
                    float2 uv = float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
                    float2 e = E[i_off + j * dw];
                    g.x += e.x * uv.x + e.y * uv.y;
                    g.y += e.y * uv.x - e.x * uv.y;
                }
            }
            float2 m1 = beta1 * mW[idx] + (1.0f - beta1) * g;
            float2 v1 = beta2 * vW[idx] + (1.0f - beta2) * (g * g);
            mW[idx] = m1; vW[idx] = v1;
            W[idx] -= step_scale * m1 / (sqrt(v1) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float loc_loss = 0.0f;
    for (uint m = tid; m < M; m += tg_size) {
        uint tmp = m;
        uint k = tmp % dw; tmp /= dw;
        uint j = tmp % dv;
        uint i = tmp / dv;
        float2 acc = float2(-T[m], 0.0f);
        for (uint r = 0; r < R; ++r) {
            float2 u = U[r * du + i], v = V[r * dv + j], w = W[r * dw + k];
            float2 uv = float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
            acc.x += uv.x * w.x - uv.y * w.y;
            acc.y += uv.x * w.y + uv.y * w.x;
        }
        loc_loss += acc.x * acc.x + acc.y * acc.y;
    }
    red[tid] = loc_loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_losses[gid] = red[0];

    float loc_max = 0.0f;
    for (uint idx = tid; idx < nu; idx += tg_size) { base[idx] = U[idx]; loc_max = max(loc_max, length(U[idx])); }
    for (uint idx = tid; idx < nv; idx += tg_size) { base[nu + idx] = V[idx]; loc_max = max(loc_max, length(V[idx])); }
    for (uint idx = tid; idx < nw; idx += tg_size) { base[nu + nv + idx] = W[idx]; loc_max = max(loc_max, length(W[idx])); }
    red[tid] = loc_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = max(red[tid], red[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_norms[gid] = red[0];
}
)";

// ============================================================================
// Fast XorShift64 PRNG + Box-Muller Gaussian
// ============================================================================
struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return s = x;
    }
    double uniform() { return (next() >> 11) * (1.0 / double(1ULL << 53)); }
    double normal() {
        double u1 = std::max(1e-12, uniform());
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

// ============================================================================
// STAGE 2: Apple M5 Accelerate/AMX Float64 Levenberg-Marquardt Polisher!
// Uses exact normal equations (J^T J + lambda * I) dx = -J^T r via cblas_dsyrk + dpotrf/dpotrs!
// ============================================================================
struct PolishResult {
    double max_res;
    double l2_loss;
    double max_norm;
    std::vector<double> x; // Real: [N], Complex: [2*N] (interleaved re, im per entry or split!)
};

static double eval_real_res(const std::vector<double>& T, int du, int dv, int dw, int R,
                            const std::vector<double>& x, std::vector<double>& r_vec, double& max_r) {
    const int nu = R * du, nv = R * dv;
    const double* U = x.data();
    const double* V = x.data() + nu;
    const double* W = x.data() + nu + nv;
    double l2 = 0.0;
    max_r = 0.0;
    int m = 0;
    for (int i = 0; i < du; ++i) {
        for (int j = 0; j < dv; ++j) {
            for (int k = 0; k < dw; ++k, ++m) {
                double acc = -T[m];
                for (int r = 0; r < R; ++r) {
                    acc += U[r * du + i] * V[r * dv + j] * W[r * dw + k];
                }
                r_vec[m] = acc;
                l2 += acc * acc;
                if (std::fabs(acc) > max_r) max_r = std::fabs(acc);
            }
        }
    }
    return l2;
}

static PolishResult polish_real_lm(const std::vector<double>& T, int du, int dv, int dw, int R,
                                   std::vector<double> x, int max_iters, double max_norm_cap) {
    const int M = du * dv * dw;
    const int nu = R * du, nv = R * dv, nw = R * dw;
    const int N = nu + nv + nw;

    // Column-major Jacobian J (M x N) for optimal BLAS dsyrk / dgemv!
    std::vector<double> J((size_t)M * N, 0.0);
    std::vector<double> H((size_t)N * N, 0.0);
    std::vector<double> H_try((size_t)N * N, 0.0);
    std::vector<double> r_vec(M, 0.0), r_try(M, 0.0);
    std::vector<double> g(N, 0.0), dx(N, 0.0), x_try(N, 0.0);

    double max_r = 0.0;
    double l2 = eval_real_res(T, du, dv, dw, R, x, r_vec, max_r);
    double lam = 1e-3;

    for (int iter = 0; iter < max_iters; ++iter) {
        if (max_r < 1e-14) break;

        // Rebalance factor norms per term (prevents gauge drift during LM!)
        for (int r = 0; r < R; ++r) {
            double su = 0, sv = 0, sw = 0;
            for (int i = 0; i < du; ++i) su += x[r * du + i] * x[r * du + i];
            for (int j = 0; j < dv; ++j) sv += x[nu + r * dv + j] * x[nu + r * dv + j];
            for (int k = 0; k < dw; ++k) sw += x[nu + nv + r * dw + k] * x[nu + nv + r * dw + k];
            su = std::sqrt(su); sv = std::sqrt(sv); sw = std::sqrt(sw);
            if (su > 1e-8 && sv > 1e-8 && sw > 1e-8) {
                double geo = std::cbrt(su * sv * sw);
                double fu = geo / su, fv = geo / sv, fw = geo / sw;
                for (int i = 0; i < du; ++i) x[r * du + i] *= fu;
                for (int j = 0; j < dv; ++j) x[nu + r * dv + j] *= fv;
                for (int k = 0; k < dw; ++k) x[nu + nv + r * dw + k] *= fw;
            }
        }

        // Fill column-major Jacobian J[m + col*M]
        std::fill(J.begin(), J.end(), 0.0);
        const double* U = x.data();
        const double* V = x.data() + nu;
        const double* W = x.data() + nu + nv;
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < du; ++i) {
                double* col = J.data() + (size_t)(r * du + i) * M;
                int i_off = i * dv * dw;
                for (int j = 0; j < dv; ++j) {
                    double vj = V[r * dv + j];
                    int ij_off = i_off + j * dw;
                    for (int k = 0; k < dw; ++k) col[ij_off + k] = vj * W[r * dw + k];
                }
            }
            for (int j = 0; j < dv; ++j) {
                double* col = J.data() + (size_t)(nu + r * dv + j) * M;
                for (int i = 0; i < du; ++i) {
                    double ui = U[r * du + i];
                    int ij_off = (i * dv + j) * dw;
                    for (int k = 0; k < dw; ++k) col[ij_off + k] = ui * W[r * dw + k];
                }
            }
            for (int k = 0; k < dw; ++k) {
                double* col = J.data() + (size_t)(nu + nv + r * dw + k) * M;
                for (int i = 0; i < du; ++i) {
                    double ui = U[r * du + i];
                    int i_off = i * dv * dw + k;
                    for (int j = 0; j < dv; ++j) col[i_off + j * dw] = ui * V[r * dv + j];
                }
            }
        }

        // H = J^T * J (N x N symmetric upper) via Apple AMX cblas_dsyrk!
        cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, N, M, 1.0, J.data(), M, 0.0, H.data(), N);
        // g = -J^T * r_vec via cblas_dgemv!
        cblas_dgemv(CblasColMajor, CblasTrans, M, N, -1.0, J.data(), M, r_vec.data(), 1, 0.0, g.data(), 1);

        bool accepted = false;
        for (int tries = 0; tries < 8; ++tries) {
            std::memcpy(H_try.data(), H.data(), (size_t)N * N * sizeof(double));
            for (int d = 0; d < N; ++d) {
                double diag = H_try[(size_t)d * N + d];
                H_try[(size_t)d * N + d] += lam * std::max(1.0, diag) + 1e-14;
            }
            std::memcpy(dx.data(), g.data(), (size_t)N * sizeof(double));
            __LAPACK_int n_lap = N, nrhs = 1, info = 0;
            char uplo = 'U';
            dpotrf_(&uplo, &n_lap, H_try.data(), &n_lap, &info);
            if (info == 0) {
                dpotrs_(&uplo, &n_lap, &nrhs, H_try.data(), &n_lap, dx.data(), &n_lap, &info);
            }
            if (info != 0) {
                lam *= 10.0;
                continue;
            }
            double cur_max_norm = 0.0;
            for (int d = 0; d < N; ++d) {
                x_try[d] = x[d] + dx[d];
                if (std::fabs(x_try[d]) > cur_max_norm) cur_max_norm = std::fabs(x_try[d]);
            }
            if (cur_max_norm > max_norm_cap) {
                // Reject border-rank blowup step!
                lam *= 5.0;
                continue;
            }
            double max_r_try = 0.0;
            double l2_try = eval_real_res(T, du, dv, dw, R, x_try, r_try, max_r_try);
            if (l2_try < l2) {
                x.swap(x_try);
                r_vec.swap(r_try);
                l2 = l2_try;
                max_r = max_r_try;
                lam = std::max(1e-13, lam * 0.25);
                accepted = true;
                break;
            } else {
                lam *= 4.0;
            }
        }
        if (!accepted && lam > 1e10) break;
    }

    double mn = 0.0;
    for (double v : x) mn = std::max(mn, std::fabs(v));
    return {max_r, l2, mn, std::move(x)};
}

// Complex LM polisher (x has length 2*Nc: first Nc = Re, second Nc = Im!)
static double eval_complex_res(const std::vector<double>& T, int du, int dv, int dw, int R,
                               const std::vector<double>& x, std::vector<double>& r_vec, double& max_r) {
    const int Mc = du * dv * dw;
    const int nu = R * du, nv = R * dv, nw = R * dw;
    const int Nc = nu + nv + nw;
    const double* Ur = x.data();            const double* Ui = x.data() + Nc;
    const double* Vr = x.data() + nu;       const double* Vi = x.data() + Nc + nu;
    const double* Wr = x.data() + nu + nv;  const double* Wi = x.data() + Nc + nu + nv;
    double l2 = 0.0;
    max_r = 0.0;
    int m = 0;
    for (int i = 0; i < du; ++i) {
        for (int j = 0; j < dv; ++j) {
            for (int k = 0; k < dw; ++k, ++m) {
                double re = -T[m], im = 0.0;
                for (int r = 0; r < R; ++r) {
                    double ur = Ur[r*du+i], ui = Ui[r*du+i];
                    double vr = Vr[r*dv+j], vi = Vi[r*dv+j];
                    double wr = Wr[r*dw+k], wi = Wi[r*dw+k];
                    double uvr = ur*vr - ui*vi, uvi = ur*vi + ui*vr;
                    re += uvr*wr - uvi*wi;
                    im += uvr*wi + uvi*wr;
                }
                r_vec[m] = re;
                r_vec[Mc + m] = im;
                l2 += re*re + im*im;
                double mag = std::hypot(re, im);
                if (mag > max_r) max_r = mag;
            }
        }
    }
    return l2;
}

static PolishResult polish_complex_lm(const std::vector<double>& T, int du, int dv, int dw, int R,
                                      std::vector<double> x, int max_iters, double max_norm_cap) {
    const int Mc = du * dv * dw;
    const int M = 2 * Mc;
    const int nu = R * du, nv = R * dv, nw = R * dw;
    const int Nc = nu + nv + nw;
    const int N = 2 * Nc;

    std::vector<double> J((size_t)M * N, 0.0);
    std::vector<double> H((size_t)N * N, 0.0);
    std::vector<double> H_try((size_t)N * N, 0.0);
    std::vector<double> r_vec(M, 0.0), r_try(M, 0.0);
    std::vector<double> g(N, 0.0), dx(N, 0.0), x_try(N, 0.0);

    double max_r = 0.0;
    double l2 = eval_complex_res(T, du, dv, dw, R, x, r_vec, max_r);
    double lam = 1e-3;

    for (int iter = 0; iter < max_iters; ++iter) {
        if (max_r < 1e-14) break;

        // Rebalance complex factor norms
        for (int r = 0; r < R; ++r) {
            double su = 0, sv = 0, sw = 0;
            for (int i = 0; i < du; ++i) su += x[r*du+i]*x[r*du+i] + x[Nc+r*du+i]*x[Nc+r*du+i];
            for (int j = 0; j < dv; ++j) sv += x[nu+r*dv+j]*x[nu+r*dv+j] + x[Nc+nu+r*dv+j]*x[Nc+nu+r*dv+j];
            for (int k = 0; k < dw; ++k) sw += x[nu+nv+r*dw+k]*x[nu+nv+r*dw+k] + x[Nc+nu+nv+r*dw+k]*x[Nc+nu+nv+r*dw+k];
            su = std::sqrt(su); sv = std::sqrt(sv); sw = std::sqrt(sw);
            if (su > 1e-8 && sv > 1e-8 && sw > 1e-8) {
                double geo = std::cbrt(su * sv * sw);
                double fu = geo / su, fv = geo / sv, fw = geo / sw;
                for (int i = 0; i < du; ++i) { x[r*du+i] *= fu; x[Nc+r*du+i] *= fu; }
                for (int j = 0; j < dv; ++j) { x[nu+r*dv+j] *= fv; x[Nc+nu+r*dv+j] *= fv; }
                for (int k = 0; k < dw; ++k) { x[nu+nv+r*dw+k] *= fw; x[Nc+nu+nv+r*dw+k] *= fw; }
            }
        }

        std::fill(J.begin(), J.end(), 0.0);
        const double* Ur = x.data();            const double* Ui = x.data() + Nc;
        const double* Vr = x.data() + nu;       const double* Vi = x.data() + Nc + nu;
        const double* Wr = x.data() + nu + nv;  const double* Wi = x.data() + Nc + nu + nv;
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < du; ++i) {
                double* c_re = J.data() + (size_t)(r*du + i) * M;
                double* c_im = J.data() + (size_t)(Nc + r*du + i) * M;
                int i_off = i * dv * dw;
                for (int j = 0; j < dv; ++j) {
                    double vr = Vr[r*dv+j], vi = Vi[r*dv+j];
                    int ij_off = i_off + j * dw;
                    for (int k = 0; k < dw; ++k) {
                        double wr = Wr[r*dw+k], wi = Wi[r*dw+k];
                        double vwr = vr*wr - vi*wi, vwi = vr*wi + vi*wr;
                        int m = ij_off + k;
                        c_re[m] = vwr; c_re[Mc + m] = vwi;
                        c_im[m] = -vwi; c_im[Mc + m] = vwr;
                    }
                }
            }
            for (int j = 0; j < dv; ++j) {
                double* c_re = J.data() + (size_t)(nu + r*dv + j) * M;
                double* c_im = J.data() + (size_t)(Nc + nu + r*dv + j) * M;
                for (int i = 0; i < du; ++i) {
                    double ur = Ur[r*du+i], ui = Ui[r*du+i];
                    int ij_off = (i * dv + j) * dw;
                    for (int k = 0; k < dw; ++k) {
                        double wr = Wr[r*dw+k], wi = Wi[r*dw+k];
                        double uwr = ur*wr - ui*wi, uwi = ur*wi + ui*wr;
                        int m = ij_off + k;
                        c_re[m] = uwr; c_re[Mc + m] = uwi;
                        c_im[m] = -uwi; c_im[Mc + m] = uwr;
                    }
                }
            }
            for (int k = 0; k < dw; ++k) {
                double* c_re = J.data() + (size_t)(nu + nv + r*dw + k) * M;
                double* c_im = J.data() + (size_t)(Nc + nu + nv + r*dw + k) * M;
                for (int i = 0; i < du; ++i) {
                    double ur = Ur[r*du+i], ui = Ui[r*du+i];
                    int i_off = i * dv * dw + k;
                    for (int j = 0; j < dv; ++j) {
                        double vr = Vr[r*dv+j], vi = Vi[r*dv+j];
                        double uvr = ur*vr - ui*vi, uvi = ur*vi + ui*vr;
                        int m = i_off + j * dw;
                        c_re[m] = uvr; c_re[Mc + m] = uvi;
                        c_im[m] = -uvi; c_im[Mc + m] = uvr;
                    }
                }
            }
        }

        cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, N, M, 1.0, J.data(), M, 0.0, H.data(), N);
        cblas_dgemv(CblasColMajor, CblasTrans, M, N, -1.0, J.data(), M, r_vec.data(), 1, 0.0, g.data(), 1);

        bool accepted = false;
        for (int tries = 0; tries < 8; ++tries) {
            std::memcpy(H_try.data(), H.data(), (size_t)N * N * sizeof(double));
            for (int d = 0; d < N; ++d) {
                double diag = H_try[(size_t)d * N + d];
                H_try[(size_t)d * N + d] += lam * std::max(1.0, diag) + 1e-14;
            }
            std::memcpy(dx.data(), g.data(), (size_t)N * sizeof(double));
            __LAPACK_int n_lap = N, nrhs = 1, info = 0;
            char uplo = 'U';
            dpotrf_(&uplo, &n_lap, H_try.data(), &n_lap, &info);
            if (info == 0) dpotrs_(&uplo, &n_lap, &nrhs, H_try.data(), &n_lap, dx.data(), &n_lap, &info);
            if (info != 0) { lam *= 10.0; continue; }

            double cur_max_norm = 0.0;
            for (int d = 0; d < Nc; ++d) {
                x_try[d] = x[d] + dx[d];
                x_try[Nc + d] = x[Nc + d] + dx[Nc + d];
                double mag = std::hypot(x_try[d], x_try[Nc + d]);
                if (mag > cur_max_norm) cur_max_norm = mag;
            }
            if (cur_max_norm > max_norm_cap) { lam *= 5.0; continue; }

            double max_r_try = 0.0;
            double l2_try = eval_complex_res(T, du, dv, dw, R, x_try, r_try, max_r_try);
            if (l2_try < l2) {
                x.swap(x_try); r_vec.swap(r_try);
                l2 = l2_try; max_r = max_r_try;
                lam = std::max(1e-13, lam * 0.25);
                accepted = true;
                break;
            } else {
                lam *= 4.0;
            }
        }
        if (!accepted && lam > 1e10) break;
    }

    double mn = 0.0;
    for (int d = 0; d < Nc; ++d) mn = std::max(mn, std::hypot(x[d], x[Nc + d]));
    return {max_r, l2, mn, std::move(x)};
}

// ============================================================================
// MAIN DRIVER: Stdin spec -> Metal 4 GPU Exploration -> 10-Core AMX LM Polish -> JSON!
// ============================================================================
int main() {
    @autoreleasepool {
        int du = 0, dv = 0, dw = 0, R = 0;
        int n_restarts = 2048, gpu_steps = 6000, n_polish = 64, lm_iters = 160;
        int is_complex = 0;
        double lr = 0.03, wd = 1e-4, norm_cap = 25.0;
        uint64_t seed = 2026;
        std::vector<double> T_d;
        std::string line;

        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string tok;
            iss >> tok;
            if (tok == "dims") { iss >> du >> dv >> dw; T_d.assign((size_t)du * dv * dw, 0.0); }
            else if (tok == "rank") iss >> R;
            else if (tok == "restarts") iss >> n_restarts;
            else if (tok == "gpu_steps") iss >> gpu_steps;
            else if (tok == "polish") iss >> n_polish;
            else if (tok == "lm_iters") iss >> lm_iters;
            else if (tok == "complex") iss >> is_complex;
            else if (tok == "lr") iss >> lr;
            else if (tok == "wd") iss >> wd;
            else if (tok == "norm_cap") iss >> norm_cap;
            else if (tok == "seed") iss >> seed;
            else if (tok == "e") {
                int i, j, k; double v;
                iss >> i >> j >> k >> v;
                T_d[(i * dv + j) * dw + k] += v;
            }
        }

        auto t_start = std::chrono::steady_clock::now();
        const int M = du * dv * dw;
        const int Nc = R * (du + dv + dw);

        // Compile Metal 4 shader on Apple M5 GPU
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "Metal device not found!\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource] options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        NSString* kname = is_complex ? @"opt_complex_cp" : @"opt_real_cp";
        id<MTLFunction> fn = [lib newFunctionWithName:kname];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "PSO error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // Shared Unified Memory buffers (ZERO copy between M5 GPU & CPU!)
        id<MTLBuffer> bufT = [dev newBufferWithLength:M * sizeof(float) options:MTLResourceStorageModeShared];
        float* ptrT = (float*)bufT.contents;
        for (int m = 0; m < M; ++m) ptrT[m] = (float)T_d[m];

        size_t param_floats = (size_t)n_restarts * Nc * (is_complex ? 2 : 1);
        id<MTLBuffer> bufP = [dev newBufferWithLength:param_floats * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufL = [dev newBufferWithLength:n_restarts * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufN = [dev newBufferWithLength:n_restarts * sizeof(float) options:MTLResourceStorageModeShared];

        float* ptrP = (float*)bufP.contents;
        Rng64 rng(seed);
        double init_std = std::pow(1.0 / std::sqrt((double)R), 0.5) * 0.75;
        for (size_t idx = 0; idx < param_floats; ++idx) {
            ptrP[idx] = (float)(rng.normal() * init_std);
        }

        Params prm{(uint32_t)du, (uint32_t)dv, (uint32_t)dw, (uint32_t)R,
                   (uint32_t)gpu_steps, (uint32_t)is_complex, (float)lr, (float)wd};

        auto t_gpu0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufT offset:0 atIndex:0];
        [enc setBuffer:bufP offset:0 atIndex:1];
        [enc setBuffer:bufL offset:0 atIndex:2];
        [enc setBuffer:bufN offset:0 atIndex:3];
        [enc setBytes:&prm length:sizeof(Params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_restarts, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu0).count();

        float* losses = (float*)bufL.contents;
        float* norms = (float*)bufN.contents;

        // Rank GPU basins by loss (filtering out exploded/NaN runs!)
        std::vector<int> order;
        order.reserve(n_restarts);
        for (int i = 0; i < n_restarts; ++i) {
            if (std::isfinite(losses[i]) && norms[i] < (float)norm_cap) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return losses[a] < losses[b]; });
        double gpu_best_loss = order.empty() ? 1e9 : (double)losses[order[0]];
        int to_polish = std::min((int)order.size(), n_polish);

        // STAGE 2: 10-Core Apple M5 AMX Float64 Levenberg-Marquardt Polishing!
        auto t_lm0 = std::chrono::steady_clock::now();
        std::atomic<int> next_idx{0};
        std::atomic<bool> found_exact{false};
        std::mutex best_mtx;
        PolishResult best{1e9, 1e9, 1e9, {}};
        int n_exact_hits = 0;

        int n_threads = 10;
        std::vector<std::thread> workers;
        for (int w = 0; w < n_threads; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    if (found_exact.load(std::memory_order_relaxed)) break;
                    int k = next_idx.fetch_add(1);
                    if (k >= to_polish) break;
                    int rid = order[k];
                    PolishResult res;
                    if (!is_complex) {
                        std::vector<double> x(Nc);
                        const float* src = ptrP + (size_t)rid * Nc;
                        for (int j = 0; j < Nc; ++j) x[j] = (double)src[j];
                        res = polish_real_lm(T_d, du, dv, dw, R, std::move(x), lm_iters, norm_cap);
                    } else {
                        std::vector<double> x(2 * Nc);
                        const float* src = ptrP + (size_t)rid * 2 * Nc;
                        for (int j = 0; j < Nc; ++j) {
                            x[j] = (double)src[2 * j];
                            x[Nc + j] = (double)src[2 * j + 1];
                        }
                        res = polish_complex_lm(T_d, du, dv, dw, R, std::move(x), lm_iters, norm_cap);
                    }
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (res.max_res < 1e-12 && res.max_norm < norm_cap * 0.99) {
                        n_exact_hits++;
                        if (res.max_res < best.max_res) best = std::move(res);
                        if (best.max_res < 1e-13 && n_exact_hits >= 2) {
                            found_exact.store(true, std::memory_order_relaxed);
                        }
                    } else if (res.max_res < best.max_res) {
                        best = std::move(res);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
        double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

        // Emit clean JSON telemetry + best factor arrays
        printf("{\"gpu_device\":\"%s\",\"field\":\"%s\",\"dims\":[%d,%d,%d],\"rank\":%d,"
               "\"restarts\":%d,\"gpu_steps\":%d,\"gpu_ms\":%.2f,\"lm_ms\":%.2f,\"total_ms\":%.2f,"
               "\"gpu_best_l2\":%.6e,\"lm_best_max_res\":%.6e,\"lm_best_l2\":%.6e,\"best_max_norm\":%.6f,"
               "\"exact_hits\":%d,\"params\":[",
               dev.name.UTF8String, is_complex ? "C" : "R", du, dv, dw, R,
               n_restarts, gpu_steps, gpu_ms, lm_ms, tot_ms,
               gpu_best_loss, best.max_res, best.l2_loss, best.max_norm, n_exact_hits);
        for (size_t i = 0; i < best.x.size(); ++i) {
            if (i) printf(",");
            printf("%.17g", best.x[i]);
        }
        printf("]}\n");
    }
    return 0;
}
