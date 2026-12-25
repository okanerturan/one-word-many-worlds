// ============================================================================
// m5_spacemode_engine.mm — RSI Gen 7: Universal (G_space x G_mode) Equivariant
// Apple M5 Metal 4 Threadgroup-SRAM GPU + 10-Core Accelerate/AMX Float64 LM!
// ============================================================================
// Supports ANY bilinear tensor T and ANY finite symmetry group
//   G <= Aut(T) x S_3^{mode}
// over BOTH Real (R) and Complex (C) fields!
//
// Zero-atomic, 100% on-chip Apple M5 32KB threadgroup-SRAM Metal 4 GPU kernel
// using forward + transpose CSR sparse orbit maps, handing off via zero-copy
// MTLResourceStorageModeShared to 10-core Apple Accelerate/AMX Float64 LM
// (`cblas_dsyrk`, `dpotrf_`, `dpotrs_`, `dgesvd_`).
//
// Compile:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//           -framework Accelerate -DACCELERATE_NEW_LAPACK \
//           m5_spacemode_engine.mm -o m5_spacemode_engine
// ============================================================================

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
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

struct GpuCfg {
    uint32_t d, R, P, M_inv;
    uint32_t steps, is_complex, B, pad0;
    float lr, wd, norm_pen, init_scale;
};

static const char* kSpaceModeMetal = R"(
#include <metal_stdlib>
using namespace metal;

struct GpuCfg {
    uint d, R, P, M_inv;
    uint steps, is_complex, B, pad0;
    float lr, wd, norm_pen, init_scale;
};

inline uint wang_hash(uint s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

inline float rand_norm(thread uint& state) {
    state = wang_hash(state);
    float u1 = max(1e-6f, float(state & 0x00FFFFFFu) / 16777216.0f);
    state = wang_hash(state);
    float u2 = float(state & 0x00FFFFFFu) / 16777216.0f;
    return sqrt(-2.0f * log(u1)) * cos(6.2831853f * u2);
}

// 1 threadgroup (32 lanes = 1 Apple M5 SIMDgroup) per restart!
// ZERO atomics, ZERO DRAM traffic during optimization loop!
// Limits: Real: P <= 256, 3*R*d <= 2304, M_inv <= 512.
//         Complex: P <= 128 (2*P <= 256), 3*R*d <= 1152 (2*3*R*d <= 2304), M_inv <= 256 (2*M_inv <= 512).
kernel void spacemode_adamw_real(
    constant GpuCfg& cfg          [[buffer(0)]],
    device const uint* eq_abc     [[buffer(1)]], // 3 * M_inv: (a, b, c)
    device const float* eq_T      [[buffer(2)]], // M_inv target values
    device const uint* f_ptr      [[buffer(3)]], // 3*R*d + 1
    device const uint* f_col      [[buffer(4)]], // nnz
    device const float* f_val     [[buffer(5)]], // nnz
    device const uint* t_ptr      [[buffer(6)]], // P + 1 (transpose CSR!)
    device const uint* t_row      [[buffer(7)]], // nnz (factor idx 0..3*R*d-1)
    device const float* t_val     [[buffer(8)]], // nnz
    device float* out_theta       [[buffer(9)]], // B * P
    device float* out_loss        [[buffer(10)]],// B
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (gid >= cfg.B) return;
    const uint d = cfg.d;
    const uint R = cfg.R;
    const uint P = cfg.P;
    const uint M = cfg.M_inv;
    const uint Fsz = 3u * R * d;

    // 25 KB total threadgroup SRAM (fits up to R=53, d=16: 3*53*16=2544 <= 2560!)
    threadgroup float sh_th[256];
    threadgroup float sh_m1[256];
    threadgroup float sh_v1[256];
    threadgroup float sh_F[2560];   // U, V, W packed: idx = (r*3 + mode)*d + i
    threadgroup float sh_dF[2560];  // gradients w.r.t. U, V, W
    threadgroup float sh_res[512];  // M_inv residuals

    uint rng = (gid + 1u) * 1664525u + tid * 1013904223u + 0x9E3779B9u;
    for (uint p = tid; p < P; p += 32u) {
        sh_th[p] = cfg.init_scale * rand_norm(rng);
        sh_m1[p] = 0.0f;
        sh_v1[p] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float b1t = 1.0f, b2t = 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;

    for (uint step = 0u; step < cfg.steps; ++step) {
        // 1. Expand theta -> sh_F via forward CSR (100% parallel across 32 lanes)
        for (uint idx = tid; idx < Fsz; idx += 32u) {
            uint st = f_ptr[idx], en = f_ptr[idx + 1u];
            float acc = 0.0f;
            for (uint e = st; e < en; ++e) {
                acc += f_val[e] * sh_th[f_col[e]];
            }
            sh_F[idx] = acc;
            sh_dF[idx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Evaluate M_inv residuals in parallel
        for (uint m = tid; m < M; m += 32u) {
            uint a = eq_abc[m * 3u + 0u];
            uint b = eq_abc[m * 3u + 1u];
            uint c = eq_abc[m * 3u + 2u];
            float s = -eq_T[m];
            for (uint r = 0u; r < R; ++r) {
                uint base = r * 3u * d;
                s += sh_F[base + a] * sh_F[base + d + b] * sh_F[base + 2u * d + c];
            }
            sh_res[m] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Accumulate dU, dV, dW per term r (ZERO atomics: each lane owns disjoint r!)
        for (uint r = tid; r < R; r += 32u) {
            uint base = r * 3u * d;
            for (uint m = 0u; m < M; ++m) {
                float rm = sh_res[m];
                uint a = eq_abc[m * 3u + 0u];
                uint b = eq_abc[m * 3u + 1u];
                uint c = eq_abc[m * 3u + 2u];
                float ua = sh_F[base + a];
                float vb = sh_F[base + d + b];
                float wc = sh_F[base + 2u * d + c];
                sh_dF[base + a]          += rm * vb * wc;
                sh_dF[base + d + b]      += rm * ua * wc;
                sh_dF[base + 2u * d + c] += rm * ua * vb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Gather parameter gradients via transpose CSR & AdamW update!
        b1t *= b1; b2t *= b2;
        float prog = float(step) / float(max(1u, cfg.steps));
        float lr_t = cfg.lr * (0.04f + 0.96f * 0.5f * (1.0f + cos(3.14159265f * prog)));
        float np_t = cfg.norm_pen * max(0.0f, 1.0f - 1.35f * prog);
        float inv_b1 = 1.0f / (1.0f - b1t);
        float inv_b2 = 1.0f / (1.0f - b2t);

        for (uint p = tid; p < P; p += 32u) {
            uint st = t_ptr[p], en = t_ptr[p + 1u];
            float g = 0.0f;
            for (uint e = st; e < en; ++e) {
                g += t_val[e] * sh_dF[t_row[e]];
            }
            float th = sh_th[p];
            if (np_t > 0.0f) g += np_t * th;
            // Gradient clip to prevent polynomial explosion
            g = clamp(g, -20.0f, 20.0f);
            float m1 = b1 * sh_m1[p] + (1.0f - b1) * g;
            float v1 = b2 * sh_v1[p] + (1.0f - b2) * g * g;
            sh_m1[p] = m1;
            sh_v1[p] = v1;
            float mh = m1 * inv_b1;
            float vh = v1 * inv_b2;
            th -= lr_t * (mh / (sqrt(vh) + eps) + cfg.wd * th);
            sh_th[p] = clamp(th, -12.0f, 12.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final exact L2 loss evaluation
    for (uint idx = tid; idx < Fsz; idx += 32u) {
        uint st = f_ptr[idx], en = f_ptr[idx + 1u];
        float acc = 0.0f;
        for (uint e = st; e < en; ++e) acc += f_val[e] * sh_th[f_col[e]];
        sh_F[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_l2 = 0.0f;
    for (uint m = tid; m < M; m += 32u) {
        uint a = eq_abc[m * 3u + 0u], b = eq_abc[m * 3u + 1u], c = eq_abc[m * 3u + 2u];
        float s = -eq_T[m];
        for (uint r = 0u; r < R; ++r) {
            uint base = r * 3u * d;
            s += sh_F[base + a] * sh_F[base + d + b] * sh_F[base + 2u * d + c];
        }
        local_l2 += s * s;
    }
    float total_l2 = simd_sum(local_l2);
    if (tid == 0u) out_loss[gid] = sqrt(total_l2);
    for (uint p = tid; p < P; p += 32u) {
        out_theta[gid * P + p] = sh_th[p];
    }
}

// Complex-field (C) kernel: each parameter & factor is float2(re, im)!
kernel void spacemode_adamw_complex(
    constant GpuCfg& cfg          [[buffer(0)]],
    device const uint* eq_abc     [[buffer(1)]],
    device const float* eq_T      [[buffer(2)]], // real targets
    device const uint* f_ptr      [[buffer(3)]],
    device const uint* f_col      [[buffer(4)]],
    device const float* f_val     [[buffer(5)]],
    device const uint* t_ptr      [[buffer(6)]],
    device const uint* t_row      [[buffer(7)]],
    device const float* t_val     [[buffer(8)]],
    device float* out_theta       [[buffer(9)]], // B * (2*P)
    device float* out_loss        [[buffer(10)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (gid >= cfg.B) return;
    const uint d = cfg.d, R = cfg.R, P = cfg.P, M = cfg.M_inv;
    const uint Fsz = 3u * R * d;

    threadgroup float2 sh_th[160];
    threadgroup float2 sh_m1[160];
    threadgroup float2 sh_v1[160];
    threadgroup float2 sh_F[1152];
    threadgroup float2 sh_dF[1152];
    threadgroup float2 sh_res[256];

    uint rng = (gid + 1u) * 1664525u + tid * 1013904223u + 0x517CC1B7u;
    for (uint p = tid; p < P; p += 32u) {
        sh_th[p] = float2(cfg.init_scale * rand_norm(rng), cfg.init_scale * rand_norm(rng));
        sh_m1[p] = float2(0.0f);
        sh_v1[p] = float2(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float b1t = 1.0f, b2t = 1.0f;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;

    for (uint step = 0u; step < cfg.steps; ++step) {
        for (uint idx = tid; idx < Fsz; idx += 32u) {
            uint st = f_ptr[idx], en = f_ptr[idx + 1u];
            float2 acc = float2(0.0f);
            for (uint e = st; e < en; ++e) acc += f_val[e] * sh_th[f_col[e]];
            sh_F[idx] = acc;
            sh_dF[idx] = float2(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = tid; m < M; m += 32u) {
            uint a = eq_abc[m * 3u + 0u], b = eq_abc[m * 3u + 1u], c = eq_abc[m * 3u + 2u];
            float2 s = float2(-eq_T[m], 0.0f);
            for (uint r = 0u; r < R; ++r) {
                uint base = r * 3u * d;
                float2 u = sh_F[base + a];
                float2 v = sh_F[base + d + b];
                float2 w = sh_F[base + 2u * d + c];
                float2 uv = float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
                s += float2(uv.x * w.x - uv.y * w.y, uv.x * w.y + uv.y * w.x);
            }
            sh_res[m] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = tid; r < R; r += 32u) {
            uint base = r * 3u * d;
            for (uint m = 0u; m < M; ++m) {
                float2 rm = sh_res[m];
                uint a = eq_abc[m * 3u + 0u], b = eq_abc[m * 3u + 1u], c = eq_abc[m * 3u + 2u];
                float2 u = sh_F[base + a];
                float2 v = sh_F[base + d + b];
                float2 w = sh_F[base + 2u * d + c];
                float2 vw = float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
                float2 uw = float2(u.x * w.x - u.y * w.y, u.x * w.y + u.y * w.x);
                float2 uv = float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
                // grad w.r.t. (re, im) of u is rm * conj(vw) = (rm.x*vw.x + rm.y*vw.y, rm.y*vw.x - rm.x*vw.y)
                sh_dF[base + a]          += float2(rm.x * vw.x + rm.y * vw.y, rm.y * vw.x - rm.x * vw.y);
                sh_dF[base + d + b]      += float2(rm.x * uw.x + rm.y * uw.y, rm.y * uw.x - rm.x * uw.y);
                sh_dF[base + 2u * d + c] += float2(rm.x * uv.x + rm.y * uv.y, rm.y * uv.x - rm.x * uv.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        b1t *= b1; b2t *= b2;
        float prog = float(step) / float(max(1u, cfg.steps));
        float lr_t = cfg.lr * (0.04f + 0.96f * 0.5f * (1.0f + cos(3.14159265f * prog)));
        float np_t = cfg.norm_pen * max(0.0f, 1.0f - 1.35f * prog);
        float inv_b1 = 1.0f / (1.0f - b1t);
        float inv_b2 = 1.0f / (1.0f - b2t);

        for (uint p = tid; p < P; p += 32u) {
            uint st = t_ptr[p], en = t_ptr[p + 1u];
            float2 g = float2(0.0f);
            for (uint e = st; e < en; ++e) g += t_val[e] * sh_dF[t_row[e]];
            float2 th = sh_th[p];
            if (np_t > 0.0f) g += np_t * th;
            g = clamp(g, float2(-20.0f), float2(20.0f));
            float2 m1 = b1 * sh_m1[p] + (1.0f - b1) * g;
            float2 v1 = b2 * sh_v1[p] + (1.0f - b2) * (g * g);
            sh_m1[p] = m1; sh_v1[p] = v1;
            th -= lr_t * ((m1 * inv_b1) / (sqrt(v1 * inv_b2) + eps) + cfg.wd * th);
            sh_th[p] = clamp(th, float2(-12.0f), float2(12.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < Fsz; idx += 32u) {
        uint st = f_ptr[idx], en = f_ptr[idx + 1u];
        float2 acc = float2(0.0f);
        for (uint e = st; e < en; ++e) acc += f_val[e] * sh_th[f_col[e]];
        sh_F[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_l2 = 0.0f;
    for (uint m = tid; m < M; m += 32u) {
        uint a = eq_abc[m * 3u + 0u], b = eq_abc[m * 3u + 1u], c = eq_abc[m * 3u + 2u];
        float2 s = float2(-eq_T[m], 0.0f);
        for (uint r = 0u; r < R; ++r) {
            uint base = r * 3u * d;
            float2 u = sh_F[base + a], v = sh_F[base + d + b], w = sh_F[base + 2u * d + c];
            float2 uv = float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
            s += float2(uv.x * w.x - uv.y * w.y, uv.x * w.y + uv.y * w.x);
        }
        local_l2 += s.x * s.x + s.y * s.y;
    }
    float total_l2 = simd_sum(local_l2);
    if (tid == 0u) out_loss[gid] = sqrt(total_l2);
    for (uint p = tid; p < P; p += 32u) {
        out_theta[(gid * P + p) * 2u + 0u] = sh_th[p].x;
        out_theta[(gid * P + p) * 2u + 1u] = sh_th[p].y;
    }
}
)";

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() { uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return s = x; }
    double uniform() { return (next() >> 11) * (1.0 / double(1ULL << 53)); }
    double normal() {
        double u1 = std::max(1e-12, uniform());
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * uniform());
    }
};

struct Problem {
    int d = 0, R = 0, P = 0, M_inv = 0;
    int is_complex = 0;
    int B_gpu = 4096, gpu_steps = 4000;
    int top_k_lm = 128, rand_lm = 128, lm_iters = 220;
    double gpu_lr = 0.04, gpu_wd = 1e-4, gpu_norm_pen = 2e-3, norm_cap = 15.0;
    uint64_t seed = 2026;

    std::vector<uint32_t> eq_abc; // 3 * M_inv
    std::vector<double> eq_T;     // M_inv
    // Forward CSR: F[idx] = sum f_val[e] * theta[f_col[e]], idx in 0..3*R*d-1
    std::vector<uint32_t> f_ptr, f_col;
    std::vector<double> f_val;
    // Transpose CSR: for parameter p, all (factor_idx, val)
    std::vector<uint32_t> t_ptr, t_row;
    std::vector<double> t_val;
    // Optional per-orbit exact geometric-mean rebalancing triples: (u0,u1, v0,v1, w0,w1) parameter slices!
    std::vector<std::array<int, 6>> rebal_orbits;
};

static void eval_res_jac_real(
    const Problem& pr, const std::vector<double>& th,
    std::vector<double>& F, std::vector<double>& res, std::vector<double>& J
) {
    const int d = pr.d, R = pr.R, P = pr.P, M = pr.M_inv;
    const int Fsz = 3 * R * d;
    for (int idx = 0; idx < Fsz; ++idx) {
        double s = 0.0;
        for (uint32_t e = pr.f_ptr[idx]; e < pr.f_ptr[idx + 1]; ++e)
            s += pr.f_val[e] * th[pr.f_col[e]];
        F[idx] = s;
    }
    std::fill(J.begin(), J.end(), 0.0);
    for (int m = 0; m < M; ++m) {
        int a = pr.eq_abc[m * 3 + 0], b = pr.eq_abc[m * 3 + 1], c = pr.eq_abc[m * 3 + 2];
        double s = -pr.eq_T[m];
        double* Jrow = J.data() + size_t(m) * P;
        for (int r = 0; r < R; ++r) {
            int base = r * 3 * d;
            int iu = base + a, iv = base + d + b, iw = base + 2 * d + c;
            double ua = F[iu], vb = F[iv], wc = F[iw];
            s += ua * vb * wc;
            double d_u = vb * wc, d_v = ua * wc, d_w = ua * vb;
            for (uint32_t e = pr.f_ptr[iu]; e < pr.f_ptr[iu + 1]; ++e) Jrow[pr.f_col[e]] += d_u * pr.f_val[e];
            for (uint32_t e = pr.f_ptr[iv]; e < pr.f_ptr[iv + 1]; ++e) Jrow[pr.f_col[e]] += d_v * pr.f_val[e];
            for (uint32_t e = pr.f_ptr[iw]; e < pr.f_ptr[iw + 1]; ++e) Jrow[pr.f_col[e]] += d_w * pr.f_val[e];
        }
        res[m] = s;
    }
}

static void eval_res_jac_complex(
    const Problem& pr, const std::vector<double>& th, // length 2*P: [re_0, im_0, ...]
    std::vector<double>& F,                           // length 2*3*R*d
    std::vector<double>& res,                         // length 2*M_inv: [re_0, im_0, ...]
    std::vector<double>& J                            // (2*M_inv) x (2*P) row-major
) {
    const int d = pr.d, R = pr.R, P = pr.P, M = pr.M_inv;
    const int Fsz = 3 * R * d;
    const int Nv = 2 * P;
    for (int idx = 0; idx < Fsz; ++idx) {
        double sr = 0.0, si = 0.0;
        for (uint32_t e = pr.f_ptr[idx]; e < pr.f_ptr[idx + 1]; ++e) {
            uint32_t c = pr.f_col[e];
            double w = pr.f_val[e];
            sr += w * th[2 * c];
            si += w * th[2 * c + 1];
        }
        F[2 * idx] = sr;
        F[2 * idx + 1] = si;
    }
    std::fill(J.begin(), J.end(), 0.0);
    for (int m = 0; m < M; ++m) {
        int a = pr.eq_abc[m * 3 + 0], b = pr.eq_abc[m * 3 + 1], c = pr.eq_abc[m * 3 + 2];
        double sr = -pr.eq_T[m], si = 0.0;
        double* Jr = J.data() + size_t(2 * m) * Nv;
        double* Ji = J.data() + size_t(2 * m + 1) * Nv;
        for (int r = 0; r < R; ++r) {
            int base = r * 3 * d;
            int iu = base + a, iv = base + d + b, iw = base + 2 * d + c;
            double ur = F[2 * iu], ui = F[2 * iu + 1];
            double vr = F[2 * iv], vi = F[2 * iv + 1];
            double wr = F[2 * iw], wi = F[2 * iw + 1];
            double uvr = ur * vr - ui * vi, uvi = ur * vi + ui * vr;
            double vwr = vr * wr - vi * wi, vwi = vr * wi + vi * wr;
            double uwr = ur * wr - ui * wi, uwi = ur * wi + ui * wr;
            sr += uvr * wr - uvi * wi;
            si += uvr * wi + uvi * wr;
            // d(re, im)/d(x_r, x_i) for f = z * x:
            //   d(re)/dx_r = z_r,  d(re)/dx_i = -z_i
            //   d(im)/dx_r = z_i,  d(im)/dx_i =  z_r
            auto add_deriv = [&](int ifac, double zr, double zi) {
                for (uint32_t e = pr.f_ptr[ifac]; e < pr.f_ptr[ifac + 1]; ++e) {
                    uint32_t col = pr.f_col[e];
                    double wv = pr.f_val[e];
                    double ar = wv * zr, ai = wv * zi;
                    Jr[2 * col]     += ar; Jr[2 * col + 1] -= ai;
                    Ji[2 * col]     += ai; Ji[2 * col + 1] += ar;
                }
            };
            add_deriv(iu, vwr, vwi);
            add_deriv(iv, uwr, uwi);
            add_deriv(iw, uvr, uvi);
        }
        res[2 * m] = sr;
        res[2 * m + 1] = si;
    }
}

struct LMRes {
    double max_res = 1e9;
    double l2 = 1e9;
    double max_norm = 1e9;
    int rank_J = 0;
    double min_sv = 0.0;
    double cond = 1e30;
    std::vector<double> th;
};

static LMRes run_lm(const Problem& pr, std::vector<double> th) {
    const int mult = pr.is_complex ? 2 : 1;
    const int M = pr.M_inv * mult;
    const int N = pr.P * mult;
    std::vector<double> F(3 * pr.R * pr.d * mult);
    std::vector<double> res(M), res_try(M), J(size_t(M) * N), J_try(size_t(M) * N);
    std::vector<double> H(size_t(N) * N), H_copy(size_t(N) * N), g(N), dx(N), th_try(N);

    auto eval = [&](const std::vector<double>& x, std::vector<double>& r_out, std::vector<double>& J_out) {
        if (pr.is_complex) eval_res_jac_complex(pr, x, F, r_out, J_out);
        else eval_res_jac_real(pr, x, F, r_out, J_out);
    };

    auto rebalance = [&](std::vector<double>& x) {
        if (pr.rebal_orbits.empty()) return;
        for (const auto& rb : pr.rebal_orbits) {
            auto slice_norm = [&](int a, int b) {
                double s = 0.0;
                for (int k = a; k < b; ++k) {
                    if (pr.is_complex) { s += x[2*k]*x[2*k] + x[2*k+1]*x[2*k+1]; }
                    else { s += x[k]*x[k]; }
                }
                return std::sqrt(s);
            };
            double nu = slice_norm(rb[0], rb[1]);
            double nv = slice_norm(rb[2], rb[3]);
            double nw = slice_norm(rb[4], rb[5]);
            if (nu > 1e-12 && nv > 1e-12 && nw > 1e-12) {
                double geo = std::cbrt(nu * nv * nw);
                double su = geo / nu, sv = geo / nv, sw = geo / nw;
                auto scale = [&](int a, int b, double sc) {
                    for (int k = a; k < b; ++k) {
                        if (pr.is_complex) { x[2*k] *= sc; x[2*k+1] *= sc; }
                        else { x[k] *= sc; }
                    }
                };
                scale(rb[0], rb[1], su);
                scale(rb[2], rb[3], sv);
                scale(rb[4], rb[5], sw);
            }
        }
    };

    rebalance(th);
    eval(th, res, J);
    double cost = 0.0;
    for (double v : res) cost += v * v;
    double lam = 1e-3;

    for (int it = 0; it < pr.lm_iters; ++it) {
        double mr = 0.0;
        for (double v : res) mr = std::max(mr, std::abs(v));
        if (mr < 1e-14) break;
        if (it > 0 && (it % 4 == 0) && !pr.rebal_orbits.empty()) {
            rebalance(th);
            eval(th, res, J);
        }

        // H = J^T J (N x N symmetric, row-major -> Apple AMX cblas_dsyrk!)
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, N, M, 1.0, J.data(), N, 0.0, H.data(), N);
        // g = -J^T res
        cblas_dgemv(CblasRowMajor, CblasTrans, M, N, -1.0, J.data(), N, res.data(), 1, 0.0, g.data(), 1);

        bool accepted = false;
        for (int tr = 0; tr < 10; ++tr) {
            H_copy = H;
            for (int i = 0; i < N; ++i) {
                double d_i = H_copy[size_t(i) * N + i];
                H_copy[size_t(i) * N + i] = d_i + lam * std::max(1.0, d_i) + 1e-14;
            }
            dx = g;
            // In row-major CblasUpper == col-major 'L'!
            char uplo = 'L';
            __LAPACK_int n_lap = N, nrhs = 1, info = 0;
            dpotrf_(&uplo, &n_lap, H_copy.data(), &n_lap, &info);
            if (info != 0) { lam *= 10.0; continue; }
            dpotrs_(&uplo, &n_lap, &nrhs, H_copy.data(), &n_lap, dx.data(), &n_lap, &info);
            if (info != 0) { lam *= 10.0; continue; }

            double mx_n = 0.0;
            for (int i = 0; i < N; ++i) {
                th_try[i] = th[i] + dx[i];
                mx_n = std::max(mx_n, std::abs(th_try[i]));
            }
            if (mx_n > pr.norm_cap) { lam *= 5.0; continue; }

            eval(th_try, res_try, J_try);
            double c_try = 0.0;
            for (double v : res_try) c_try += v * v;
            if (c_try < cost) {
                th.swap(th_try);
                res.swap(res_try);
                J.swap(J_try);
                cost = c_try;
                lam = std::max(1e-14, lam * 0.35);
                accepted = true;
                break;
            } else {
                lam = std::min(1e8, lam * 4.5);
            }
        }
        if (!accepted && lam >= 1e7) break;
    }

    LMRes out;
    out.max_res = 0.0;
    for (double v : res) out.max_res = std::max(out.max_res, std::abs(v));
    out.l2 = std::sqrt(cost);
    out.max_norm = 0.0;
    for (double v : th) out.max_norm = std::max(out.max_norm, std::abs(v));
    out.th = std::move(th);

    // If hit (< 1e-11), compute exact Jacobian SVD via LAPACK dgesvd_!
    if (out.max_res < 1e-11) {
        // Transpose J (M x N row-major) into col-major A (M x N)
        std::vector<double> A_cm(size_t(M) * N);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c)
                A_cm[size_t(c) * M + r] = J[size_t(r) * N + c];
        int mn = std::min(M, N);
        std::vector<double> sv(mn);
        char jobu = 'N', jobvt = 'N';
        __LAPACK_int m_l = M, n_l = N, lda = M, ldu = 1, ldvt = 1, lwork = -1, info = 0;
        double wkq = 0.0;
        dgesvd_(&jobu, &jobvt, &m_l, &n_l, A_cm.data(), &lda, sv.data(), nullptr, &ldu, nullptr, &ldvt, &wkq, &lwork, &info);
        lwork = std::max<__LAPACK_int>(1, __LAPACK_int(wkq));
        std::vector<double> work(lwork);
        dgesvd_(&jobu, &jobvt, &m_l, &n_l, A_cm.data(), &lda, sv.data(), nullptr, &ldu, nullptr, &ldvt, work.data(), &lwork, &info);
        if (info == 0 && mn > 0) {
            int rk = 0;
            for (int i = 0; i < mn; ++i) if (sv[i] > 1e-8) rk++;
            out.rank_J = rk;
            out.min_sv = (M <= N) ? sv[M - 1] : sv[mn - 1];
            out.cond = (out.min_sv > 1e-30) ? (sv[0] / out.min_sv) : 1e30;
        }
    }
    return out;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Problem pr;
    std::string tok;
    int nnz = 0;
    while (std::cin >> tok) {
        if (tok == "dims") { std::cin >> pr.d >> pr.R >> pr.P >> pr.M_inv >> pr.is_complex; }
        else if (tok == "gpu") { std::cin >> pr.B_gpu >> pr.gpu_steps >> pr.gpu_lr >> pr.gpu_wd >> pr.gpu_norm_pen; }
        else if (tok == "lm") { std::cin >> pr.top_k_lm >> pr.rand_lm >> pr.lm_iters >> pr.norm_cap >> pr.seed; }
        else if (tok == "eqs") {
            pr.eq_abc.resize(3 * pr.M_inv);
            pr.eq_T.resize(pr.M_inv);
            for (int m = 0; m < pr.M_inv; ++m) {
                std::cin >> pr.eq_abc[3*m] >> pr.eq_abc[3*m+1] >> pr.eq_abc[3*m+2] >> pr.eq_T[m];
            }
        }
        else if (tok == "csr") {
            std::cin >> nnz;
            int Fsz = 3 * pr.R * pr.d;
            pr.f_ptr.resize(Fsz + 1);
            pr.f_col.resize(nnz);
            pr.f_val.resize(nnz);
            for (int i = 0; i <= Fsz; ++i) std::cin >> pr.f_ptr[i];
            for (int i = 0; i < nnz; ++i) std::cin >> pr.f_col[i];
            for (int i = 0; i < nnz; ++i) std::cin >> pr.f_val[i];
        }
        else if (tok == "rebal") {
            int nr = 0; std::cin >> nr;
            pr.rebal_orbits.resize(nr);
            for (int i = 0; i < nr; ++i)
                for (int j = 0; j < 6; ++j) std::cin >> pr.rebal_orbits[i][j];
        }
    }

    // Build exact transpose CSR (parameter p -> list of (factor_idx, val))
    int Fsz = 3 * pr.R * pr.d;
    std::vector<std::vector<std::pair<uint32_t, double>>> cols(pr.P);
    for (int idx = 0; idx < Fsz; ++idx) {
        for (uint32_t e = pr.f_ptr[idx]; e < pr.f_ptr[idx + 1]; ++e) {
            cols[pr.f_col[e]].push_back({uint32_t(idx), pr.f_val[e]});
        }
    }
    pr.t_ptr.assign(pr.P + 1, 0);
    for (int p = 0; p < pr.P; ++p) {
        pr.t_ptr[p + 1] = pr.t_ptr[p] + uint32_t(cols[p].size());
        for (auto& kv : cols[p]) {
            pr.t_row.push_back(kv.first);
            pr.t_val.push_back(kv.second);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<double>> lm_seeds;
    double gpu_ms = 0.0, gpu_best_l2 = 1e9;
    const int mult = pr.is_complex ? 2 : 1;
    const int Nvar = pr.P * mult;

    // Stage 1: Apple M5 Metal 4 GPU batch search (when B_gpu > 0 and fits SRAM caps!)
    bool fits_sram = pr.is_complex
        ? (pr.P <= 160 && Fsz <= 1152 && pr.M_inv <= 256)
        : (pr.P <= 256 && Fsz <= 2560 && pr.M_inv <= 512);

    if (pr.B_gpu > 0 && pr.gpu_steps > 0 && fits_sram) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSpaceModeMetal]
                                                   options:nil error:&err];
            if (!lib) {
                fprintf(stderr, "Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
                return 2;
            }
            NSString* fnName = pr.is_complex ? @"spacemode_adamw_complex" : @"spacemode_adamw_real";
            id<MTLFunction> fn = [lib newFunctionWithName:fnName];
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            id<MTLCommandQueue> q = [dev newCommandQueue];

            GpuCfg cfg{};
            cfg.d = pr.d; cfg.R = pr.R; cfg.P = pr.P; cfg.M_inv = pr.M_inv;
            cfg.steps = pr.gpu_steps; cfg.is_complex = pr.is_complex; cfg.B = pr.B_gpu;
            cfg.lr = float(pr.gpu_lr); cfg.wd = float(pr.gpu_wd);
            cfg.norm_pen = float(pr.gpu_norm_pen); cfg.init_scale = 0.65f;

            std::vector<float> eq_Tf(pr.eq_T.begin(), pr.eq_T.end());
            std::vector<float> f_vf(pr.f_val.begin(), pr.f_val.end());
            std::vector<float> t_vf(pr.t_val.begin(), pr.t_val.end());

            auto mkBuf = [&](const void* data, size_t bytes) {
                return [dev newBufferWithBytes:data length:std::max<size_t>(16, bytes) options:MTLResourceStorageModeShared];
            };
            id<MTLBuffer> b_cfg  = mkBuf(&cfg, sizeof(cfg));
            id<MTLBuffer> b_abc  = mkBuf(pr.eq_abc.data(), pr.eq_abc.size() * sizeof(uint32_t));
            id<MTLBuffer> b_T    = mkBuf(eq_Tf.data(), eq_Tf.size() * sizeof(float));
            id<MTLBuffer> b_fp   = mkBuf(pr.f_ptr.data(), pr.f_ptr.size() * sizeof(uint32_t));
            id<MTLBuffer> b_fc   = mkBuf(pr.f_col.data(), pr.f_col.size() * sizeof(uint32_t));
            id<MTLBuffer> b_fv   = mkBuf(f_vf.data(), f_vf.size() * sizeof(float));
            id<MTLBuffer> b_tp   = mkBuf(pr.t_ptr.data(), pr.t_ptr.size() * sizeof(uint32_t));
            id<MTLBuffer> b_tr   = mkBuf(pr.t_row.data(), pr.t_row.size() * sizeof(uint32_t));
            id<MTLBuffer> b_tv   = mkBuf(t_vf.data(), t_vf.size() * sizeof(float));
            id<MTLBuffer> b_th   = [dev newBufferWithLength:size_t(pr.B_gpu) * Nvar * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_loss = [dev newBufferWithLength:size_t(pr.B_gpu) * sizeof(float) options:MTLResourceStorageModeShared];

            auto tg0 = std::chrono::high_resolution_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:b_cfg  offset:0 atIndex:0];
            [enc setBuffer:b_abc  offset:0 atIndex:1];
            [enc setBuffer:b_T    offset:0 atIndex:2];
            [enc setBuffer:b_fp   offset:0 atIndex:3];
            [enc setBuffer:b_fc   offset:0 atIndex:4];
            [enc setBuffer:b_fv   offset:0 atIndex:5];
            [enc setBuffer:b_tp   offset:0 atIndex:6];
            [enc setBuffer:b_tr   offset:0 atIndex:7];
            [enc setBuffer:b_tv   offset:0 atIndex:8];
            [enc setBuffer:b_th   offset:0 atIndex:9];
            [enc setBuffer:b_loss offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(pr.B_gpu, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tg0).count();

            const float* losses = (const float*)[b_loss contents];
            const float* thetas = (const float*)[b_th contents];
            std::vector<int> order(pr.B_gpu);
            for (int i = 0; i < pr.B_gpu; ++i) order[i] = i;
            int k_keep = std::min(pr.top_k_lm, pr.B_gpu);
            std::partial_sort(order.begin(), order.begin() + k_keep, order.end(),
                              [&](int a, int b) {
                                  float la = std::isfinite(losses[a]) ? losses[a] : 1e30f;
                                  float lb = std::isfinite(losses[b]) ? losses[b] : 1e30f;
                                  return la < lb;
                              });
            if (k_keep > 0) gpu_best_l2 = losses[order[0]];
            for (int k = 0; k < k_keep; ++k) {
                int idx = order[k];
                std::vector<double> v(Nvar);
                for (int j = 0; j < Nvar; ++j) v[j] = double(thetas[size_t(idx) * Nvar + j]);
                lm_seeds.push_back(std::move(v));
            }
        }
    }

    // Add pure random float64 AMX starts too!
    Rng64 rseed(pr.seed);
    for (int k = 0; k < pr.rand_lm; ++k) {
        std::vector<double> v(Nvar);
        for (int j = 0; j < Nvar; ++j) v[j] = 0.65 * rseed.normal();
        lm_seeds.push_back(std::move(v));
    }

    // Stage 2: 10-Core Apple Accelerate/AMX Float64 Levenberg-Marquardt!
    auto tl0 = std::chrono::high_resolution_clock::now();
    std::atomic<int> next_idx{0};
    std::atomic<int> hits{0}, full_hits{0};
    std::mutex mtx;
    LMRes best;
    bool has_full_best = false;
    const int M_eq = pr.M_inv * mult;
    int total_tasks = int(lm_seeds.size());

    auto worker = [&]() {
        while (true) {
            int i = next_idx.fetch_add(1);
            if (i >= total_tasks) break;
            LMRes r = run_lm(pr, lm_seeds[i]);
            bool is_hit = (r.max_res < 1e-11);
            bool is_full = is_hit && (r.rank_J == M_eq) && (r.min_sv > 1e-6);
            if (is_hit) hits.fetch_add(1);
            if (is_full) full_hits.fetch_add(1);

            std::lock_guard<std::mutex> lk(mtx);
            if (is_full) {
                if (!has_full_best || r.cond < best.cond) {
                    best = std::move(r);
                    has_full_best = true;
                }
            } else if (!has_full_best) {
                if (r.max_res < best.max_res) best = std::move(r);
            }
        }
    };

    int n_threads = std::min(10, std::max(1, total_tasks));
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tl0).count();
    double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::cout.precision(17);
    std::cout << "{\"d\":" << pr.d << ",\"R\":" << pr.R << ",\"P\":" << pr.P
              << ",\"M_inv\":" << pr.M_inv << ",\"M_eq\":" << M_eq << ",\"N_var\":" << Nvar
              << ",\"is_complex\":" << pr.is_complex
              << ",\"used_gpu\":" << ((pr.B_gpu > 0 && pr.gpu_steps > 0 && fits_sram) ? "true" : "false")
              << ",\"gpu_ms\":" << gpu_ms << ",\"lm_ms\":" << lm_ms << ",\"total_ms\":" << tot_ms
              << ",\"gpu_best_l2\":" << gpu_best_l2
              << ",\"max_res\":" << best.max_res << ",\"l2\":" << best.l2
              << ",\"max_norm\":" << best.max_norm
              << ",\"rank_J\":" << best.rank_J << ",\"min_sv\":" << best.min_sv << ",\"cond\":" << best.cond
              << ",\"hits\":" << hits.load() << ",\"full_hits\":" << full_hits.load()
              << ",\"theta\":[";
    for (size_t i = 0; i < best.th.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << best.th[i];
    }
    std::cout << "]}\n";
    return 0;
}
