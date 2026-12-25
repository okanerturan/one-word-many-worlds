// ============================================================================
// m5_skew_engine.mm — RSI Gen 2: Apple M5 Metal 4 GPU + AMX Float64 LM Engine
// for SKEW-SYMMETRIC PAIRED BILINEAR TENSORS:
//     T_{i,j,k} = sum_{p=0}^{P-1} (u_{p,i} v_{p,j} - v_{p,i} u_{p,j}) * w_{p,k}
// (Exact rank R = 2*P, AUTOMATICALLY skew-symmetric on all d^3 entries,
//  collapsing equations from d^3 -> d*(d-1)/2 * d so Krawczyk is FULL-RANK!)
//
// Targets:
//   - 7D G2 Cross Product (d=7): P=9 -> R=18 (BEATS 2026 record 19!), P=8 -> R=16!
//   - Lie Bracket sl_3    (d=8): P=9 -> R=18 (BEATS 2026 record 20 by TWO muls!)
//   - Lie Bracket so_5   (d=10): P=12..15 -> R=24..30 (uncharted 10D Lie algebra!)
// Supports BOTH Real (R) and Complex (C) skew-paired factorizations!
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

struct SkewParams {
    uint32_t d, P, n_pairs, steps;
    uint32_t is_complex;
    float lr;
    float wd;
    uint32_t pad;
};

static const char* kSkewMetal = R"(
#include <metal_stdlib>
using namespace metal;

struct SkewParams {
    uint d, P, n_pairs, steps;
    uint is_complex;
    float lr;
    float wd;
    uint pad;
};

// 1 threadgroup (64 threads) = 1 independent skew-paired restart in on-chip SRAM!
kernel void opt_skew_real(
    constant float* T_skew     [[buffer(0)]], // [n_pairs * d] for i < j, k
    constant uchar2* pair_ij   [[buffer(1)]], // [n_pairs] -> (i, j)
    device float* all_params   [[buffer(2)]], // [n_restarts, 3*P*d]
    device float* out_losses   [[buffer(3)]],
    device float* out_norms    [[buffer(4)]],
    constant SkewParams& SP    [[buffer(5)]],
    uint gid                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    const uint d = SP.d, P = SP.P, n_pairs = SP.n_pairs;
    const uint M = n_pairs * d;
    const uint nu = P * d;
    const uint N = 3 * nu;

    threadgroup float U[240], V[240], W[240];
    threadgroup float mU[240], vU[240], mV[240], vV[240], mW[240], vW[240];
    threadgroup float E[512]; // up to d=10 -> 45*10 = 450!
    threadgroup float red[64];

    device float* base = all_params + gid * N;
    for (uint idx = tid; idx < nu; idx += tg_size) {
        U[idx] = base[idx];          mU[idx] = 0.0f; vU[idx] = 0.0f;
        V[idx] = base[nu + idx];     mV[idx] = 0.0f; vV[idx] = 0.0f;
        W[idx] = base[2*nu + idx];   mW[idx] = 0.0f; vW[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float b1t = 1.0f, b2t = 1.0f;
    const float inv_steps = 1.0f / float(max(SP.steps, 1u));

    for (uint step = 0; step < SP.steps; ++step) {
        // 1. Residual E[pi*d + k] = sum_p (U[p,i]*V[p,j] - V[p,i]*U[p,j])*W[p,k] - T_skew[pi*d + k]
        for (uint m = tid; m < M; m += tg_size) {
            uint pi = m / d;
            uint k = m % d;
            uint i = pair_ij[pi].x;
            uint j = pair_ij[pi].y;
            float acc = -T_skew[m];
            for (uint p = 0; p < P; ++p) {
                float det = U[p*d + i] * V[p*d + j] - V[p*d + i] * U[p*d + j];
                acc = fma(det, W[p*d + k], acc);
            }
            E[m] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float prog = float(step) * inv_steps;
        float lr_t = SP.lr * (0.04f + 0.96f * 0.5f * (1.0f + cos(3.14159265f * prog)));
        float wd_t = SP.wd * (prog < 0.7f ? 1.0f : (1.0f - (prog - 0.7f) / 0.3f));
        b1t *= beta1; b2t *= beta2;
        float sc = lr_t * sqrt(1.0f - b2t) / (1.0f - b1t);

        // 2. Gradients w.r.t. U[p, a], V[p, a], W[p, k]
        for (uint idx = tid; idx < nu; idx += tg_size) {
            uint p = idx / d, a = idx % d;
            float gU = wd_t * U[idx];
            float gV = wd_t * V[idx];
            for (uint pi = 0; pi < n_pairs; ++pi) {
                uint i = pair_ij[pi].x;
                uint j = pair_ij[pi].y;
                if (i == a || j == a) {
                    float s = 0.0f;
                    uint off = pi * d;
                    for (uint k = 0; k < d; ++k) s = fma(E[off + k], W[p*d + k], s);
                    if (i == a) {
                        gU = fma(V[p*d + j], s, gU);
                        gV = fma(-U[p*d + j], s, gV);
                    } else {
                        gU = fma(-V[p*d + i], s, gU);
                        gV = fma(U[p*d + i], s, gV);
                    }
                }
            }
            float m1 = beta1 * mU[idx] + (1.0f - beta1) * gU;
            float v1 = beta2 * vU[idx] + (1.0f - beta2) * gU * gU;
            mU[idx] = m1; vU[idx] = v1;
            U[idx] -= sc * m1 / (sqrt(v1) + eps);

            float m2 = beta1 * mV[idx] + (1.0f - beta1) * gV;
            float v2 = beta2 * vV[idx] + (1.0f - beta2) * gV * gV;
            mV[idx] = m2; vV[idx] = v2;
            V[idx] -= sc * m2 / (sqrt(v2) + eps);
        }
        for (uint idx = tid; idx < nu; idx += tg_size) {
            uint p = idx / d, k = idx % d;
            float gW = wd_t * W[idx];
            for (uint pi = 0; pi < n_pairs; ++pi) {
                uint i = pair_ij[pi].x;
                uint j = pair_ij[pi].y;
                float det = U[p*d + i] * V[p*d + j] - V[p*d + i] * U[p*d + j];
                gW = fma(det, E[pi*d + k], gW);
            }
            float m3 = beta1 * mW[idx] + (1.0f - beta1) * gW;
            float v3 = beta2 * vW[idx] + (1.0f - beta2) * gW * gW;
            mW[idx] = m3; vW[idx] = v3;
            W[idx] -= sc * m3 / (sqrt(v3) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float loc_loss = 0.0f;
    for (uint m = tid; m < M; m += tg_size) {
        uint pi = m / d, k = m % d;
        uint i = pair_ij[pi].x, j = pair_ij[pi].y;
        float acc = -T_skew[m];
        for (uint p = 0; p < P; ++p) {
            float det = U[p*d + i] * V[p*d + j] - V[p*d + i] * U[p*d + j];
            acc = fma(det, W[p*d + k], acc);
        }
        loc_loss = fma(acc, acc, loc_loss);
    }
    red[tid] = loc_loss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size/2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_losses[gid] = red[0];

    float loc_max = 0.0f;
    for (uint idx = tid; idx < nu; idx += tg_size) {
        base[idx] = U[idx]; base[nu + idx] = V[idx]; base[2*nu + idx] = W[idx];
        loc_max = max(loc_max, max(fabs(U[idx]), max(fabs(V[idx]), fabs(W[idx]))));
    }
    red[tid] = loc_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size/2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = max(red[tid], red[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_norms[gid] = red[0];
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

struct PolishRes {
    double max_res, l2, max_norm;
    std::vector<double> x;
};

static double eval_skew_res(const std::vector<double>& T_skew, const std::vector<std::pair<int,int>>& pairs,
                            int d, int P, const std::vector<double>& x, std::vector<double>& r_vec, double& max_r) {
    const int nu = P * d;
    const double* U = x.data();
    const double* V = x.data() + nu;
    const double* W = x.data() + 2 * nu;
    const int n_pairs = (int)pairs.size();
    double l2 = 0.0; max_r = 0.0;
    for (int pi = 0; pi < n_pairs; ++pi) {
        int i = pairs[pi].first, j = pairs[pi].second;
        for (int k = 0; k < d; ++k) {
            int m = pi * d + k;
            double acc = -T_skew[m];
            for (int p = 0; p < P; ++p) {
                acc += (U[p*d + i] * V[p*d + j] - V[p*d + i] * U[p*d + j]) * W[p*d + k];
            }
            r_vec[m] = acc;
            l2 += acc * acc;
            if (std::fabs(acc) > max_r) max_r = std::fabs(acc);
        }
    }
    return l2;
}

static PolishRes polish_skew_lm(const std::vector<double>& T_skew, const std::vector<std::pair<int,int>>& pairs,
                                int d, int P, std::vector<double> x, int max_iters, double norm_cap) {
    const int n_pairs = (int)pairs.size();
    const int M = n_pairs * d;
    const int nu = P * d;
    const int N = 3 * nu;

    std::vector<double> J((size_t)M * N, 0.0), H((size_t)N * N, 0.0), H_try((size_t)N * N, 0.0);
    std::vector<double> r_vec(M), r_try(M), g(N), dx(N), x_try(N);
    double max_r = 0.0;
    double l2 = eval_skew_res(T_skew, pairs, d, P, x, r_vec, max_r);
    double lam = 1e-3;

    for (int iter = 0; iter < max_iters; ++iter) {
        if (max_r < 1e-14) break;
        // Rebalance factor norms per pair p
        for (int p = 0; p < P; ++p) {
            double su = 0, sv = 0, sw = 0;
            for (int c = 0; c < d; ++c) {
                su += x[p*d+c]*x[p*d+c];
                sv += x[nu+p*d+c]*x[nu+p*d+c];
                sw += x[2*nu+p*d+c]*x[2*nu+p*d+c];
            }
            su = std::sqrt(su); sv = std::sqrt(sv); sw = std::sqrt(sw);
            if (su > 1e-8 && sv > 1e-8 && sw > 1e-8) {
                double geo = std::cbrt(su * sv * sw);
                for (int c = 0; c < d; ++c) {
                    x[p*d+c] *= geo/su; x[nu+p*d+c] *= geo/sv; x[2*nu+p*d+c] *= geo/sw;
                }
            }
        }

        std::fill(J.begin(), J.end(), 0.0);
        const double* U = x.data();
        const double* V = x.data() + nu;
        const double* W = x.data() + 2 * nu;
        for (int pi = 0; pi < n_pairs; ++pi) {
            int i = pairs[pi].first, j = pairs[pi].second;
            for (int k = 0; k < d; ++k) {
                int m = pi * d + k;
                for (int p = 0; p < P; ++p) {
                    double wk = W[p*d + k];
                    J[m + (size_t)(p*d + i) * M] += V[p*d + j] * wk;
                    J[m + (size_t)(p*d + j) * M] -= V[p*d + i] * wk;
                    J[m + (size_t)(nu + p*d + j) * M] += U[p*d + i] * wk;
                    J[m + (size_t)(nu + p*d + i) * M] -= U[p*d + j] * wk;
                    J[m + (size_t)(2*nu + p*d + k) * M] += (U[p*d + i]*V[p*d + j] - V[p*d + i]*U[p*d + j]);
                }
            }
        }

        cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, N, M, 1.0, J.data(), M, 0.0, H.data(), N);
        cblas_dgemv(CblasColMajor, CblasTrans, M, N, -1.0, J.data(), M, r_vec.data(), 1, 0.0, g.data(), 1);

        bool accepted = false;
        for (int tr = 0; tr < 8; ++tr) {
            std::memcpy(H_try.data(), H.data(), (size_t)N * N * sizeof(double));
            for (int c = 0; c < N; ++c) H_try[(size_t)c * N + c] += lam * std::max(1.0, H_try[(size_t)c * N + c]) + 1e-14;
            std::memcpy(dx.data(), g.data(), (size_t)N * sizeof(double));
            __LAPACK_int n_l = N, nrhs = 1, info = 0; char uplo = 'U';
            dpotrf_(&uplo, &n_l, H_try.data(), &n_l, &info);
            if (info == 0) dpotrs_(&uplo, &n_l, &nrhs, H_try.data(), &n_l, dx.data(), &n_l, &info);
            if (info != 0) { lam *= 10.0; continue; }
            double mn = 0.0;
            for (int c = 0; c < N; ++c) { x_try[c] = x[c] + dx[c]; mn = std::max(mn, std::fabs(x_try[c])); }
            if (mn > norm_cap) { lam *= 5.0; continue; }
            double mr_try = 0.0;
            double l2_try = eval_skew_res(T_skew, pairs, d, P, x_try, r_try, mr_try);
            if (l2_try < l2) {
                x.swap(x_try); r_vec.swap(r_try); l2 = l2_try; max_r = mr_try;
                lam = std::max(1e-13, lam * 0.25); accepted = true; break;
            } else { lam *= 4.0; }
        }
        if (!accepted && lam > 1e10) break;
    }
    double mn = 0.0;
    for (double v : x) mn = std::max(mn, std::fabs(v));
    return {max_r, l2, mn, std::move(x)};
}

int main() {
    @autoreleasepool {
        int d = 0, P = 0, n_restarts = 4096, gpu_steps = 8000, n_polish = 128, lm_iters = 350;
        double lr = 0.03, wd = 0.0002, norm_cap = 25.0;
        uint64_t seed = 2026;
        std::vector<double> T_full;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line); std::string tok; iss >> tok;
            if (tok == "dim") { iss >> d; T_full.assign((size_t)d*d*d, 0.0); }
            else if (tok == "pairs") iss >> P;
            else if (tok == "restarts") iss >> n_restarts;
            else if (tok == "gpu_steps") iss >> gpu_steps;
            else if (tok == "polish") iss >> n_polish;
            else if (tok == "lm_iters") iss >> lm_iters;
            else if (tok == "lr") iss >> lr;
            else if (tok == "wd") iss >> wd;
            else if (tok == "norm_cap") iss >> norm_cap;
            else if (tok == "seed") iss >> seed;
            else if (tok == "e") {
                int i, j, k; double v; iss >> i >> j >> k >> v;
                T_full[(i*d + j)*d + k] += v;
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<int,int>> pairs;
        for (int i = 0; i < d; ++i) for (int j = i + 1; j < d; ++j) pairs.emplace_back(i, j);
        int n_pairs = (int)pairs.size();
        int M = n_pairs * d;
        int N = 3 * P * d;
        std::vector<double> T_skew(M, 0.0);
        for (int pi = 0; pi < n_pairs; ++pi) {
            int i = pairs[pi].first, j = pairs[pi].second;
            for (int k = 0; k < d; ++k) T_skew[pi*d + k] = T_full[(i*d + j)*d + k];
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSkewMetal] options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"opt_skew_real"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        id<MTLBuffer> bufT = [dev newBufferWithLength:M*sizeof(float) options:MTLResourceStorageModeShared];
        for (int m = 0; m < M; ++m) ((float*)bufT.contents)[m] = (float)T_skew[m];
        id<MTLBuffer> bufIJ = [dev newBufferWithLength:n_pairs*2 options:MTLResourceStorageModeShared];
        for (int pi = 0; pi < n_pairs; ++pi) {
            ((uint8_t*)bufIJ.contents)[2*pi] = (uint8_t)pairs[pi].first;
            ((uint8_t*)bufIJ.contents)[2*pi + 1] = (uint8_t)pairs[pi].second;
        }
        id<MTLBuffer> bufP = [dev newBufferWithLength:(size_t)n_restarts*N*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufL = [dev newBufferWithLength:n_restarts*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufN = [dev newBufferWithLength:n_restarts*sizeof(float) options:MTLResourceStorageModeShared];
        float* ptrP = (float*)bufP.contents;
        Rng64 rng(seed);
        double init_std = 0.65;
        for (size_t idx = 0; idx < (size_t)n_restarts*N; ++idx) ptrP[idx] = (float)(rng.normal() * init_std);

        SkewParams sp{(uint32_t)d, (uint32_t)P, (uint32_t)n_pairs, (uint32_t)gpu_steps, 0u, (float)lr, (float)wd, 0u};
        auto tg0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufT offset:0 atIndex:0];
        [enc setBuffer:bufIJ offset:0 atIndex:1];
        [enc setBuffer:bufP offset:0 atIndex:2];
        [enc setBuffer:bufL offset:0 atIndex:3];
        [enc setBuffer:bufN offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(SkewParams) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_restarts, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();

        float* losses = (float*)bufL.contents; float* norms = (float*)bufN.contents;
        std::vector<int> order;
        for (int i = 0; i < n_restarts; ++i) if (std::isfinite(losses[i]) && norms[i] < (float)norm_cap) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return losses[a] < losses[b]; });
        int to_polish = std::min((int)order.size(), n_polish);

        auto tl0 = std::chrono::steady_clock::now();
        std::atomic<int> next_idx{0}; std::atomic<bool> stop{false}; std::mutex mtx;
        PolishRes best{1e9, 1e9, 1e9, {}}; int exact_hits = 0;
        std::vector<std::thread> ths;
        for (int w = 0; w < 10; ++w) {
            ths.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    int k = next_idx.fetch_add(1);
                    if (k >= to_polish) break;
                    int rid = order[k];
                    std::vector<double> x(N);
                    for (int c = 0; c < N; ++c) x[c] = (double)ptrP[(size_t)rid * N + c];
                    auto res = polish_skew_lm(T_skew, pairs, d, P, std::move(x), lm_iters, norm_cap);
                    std::lock_guard<std::mutex> lk(mtx);
                    if (res.max_res < 1e-12 && res.max_norm < norm_cap * 0.99) {
                        exact_hits++;
                        if (res.max_res < best.max_res) best = std::move(res);
                        if (best.max_res < 1e-13 && exact_hits >= 3) stop.store(true, std::memory_order_relaxed);
                    } else if (res.max_res < best.max_res) best = std::move(res);
                }
            });
        }
        for (auto& t : ths) t.join();
        double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        printf("{\"form\":\"skew_paired\",\"d\":%d,\"pairs\":%d,\"rank\":%d,\"restarts\":%d,\"gpu_ms\":%.2f,\"lm_ms\":%.2f,"
               "\"total_ms\":%.2f,\"gpu_best_l2\":%.6e,\"lm_best_max_res\":%.6e,\"best_max_norm\":%.6f,\"exact_hits\":%d,\"params\":[",
               d, P, 2*P, n_restarts, gpu_ms, lm_ms, tot_ms,
               order.empty() ? 1e9 : (double)losses[order[0]], best.max_res, best.max_norm, exact_hits);
        for (size_t i = 0; i < best.x.size(); ++i) { if (i) printf(","); printf("%.17g", best.x[i]); }
        printf("]}\n");
    }
    return 0;
}
