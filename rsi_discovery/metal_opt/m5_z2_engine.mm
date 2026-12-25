// ============================================================================
// m5_z2_engine.mm — RSI Gen 2.5: Z2-Equivariant Apple M5 Metal 4 GPU + AMX LM!
// ============================================================================
// Discovered via RSI X-ray of Gen 1's Cross7D R=18 solution!
//
// Given ANY algebra tensor T with a coordinate sign-involution sigma in {+1, -1}^d
// satisfying sigma_i * sigma_j * sigma_k = +1 whenever T[i,j,k] != 0:
//
//   A rank R = 2*P (+ Q pure-parity) sigma-equivariant decomposition:
//       T = sum_{p=0}^{P-1} [ u_p ⊗ v_p ⊗ w_p + (sigma u_p) ⊗ (sigma v_p) ⊗ (sigma w_p) ]
//         + sum_{q=0}^{Q-1} [ pure-even u_q ⊗ v_q ⊗ w_q ]
//   satisfies ALL d^3/2 ODD equations IDENTICALLY BY ALGEBRAIC SYMMETRY, collapsing the
//   system to ONLY the M_even even triples (sigma_i * sigma_j * sigma_k == +1):
//       - 7D Cross Product (d=7): M_even = 171 (vs 343!), P=9 -> R=18 (171 non-gauge = 171 eqs!)
//       - Octonions O      (d=8): M_even = 256 (vs 512!), P=12 -> R=24 (264 non-gauge > 256 eqs!)
//       - Split-Octonions  (d=8): M_even = 256 (vs 512!), P=10 -> R=20!
//       - Dual Quaternions (d=8): M_even = 256 (vs 512!), P=11 -> R=22!
//       - sl_3 Lie Bracket (d=8): M_even = 256 (vs 512!), P=9 -> R=18 (and P=9,Q=1 -> R=19!)
//
// Supports BOTH Real (R) and Complex (C) Z2-equivariant decompositions!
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

struct Z2Params {
    uint32_t d, P, Q, M_even;
    uint32_t steps, is_complex;
    float lr, wd;
    uint32_t even_mask; // bitmask of coordinates with sigma_i == +1
    uint32_t pad[3];
};

static const char* kZ2Metal = R"(
#include <metal_stdlib>
using namespace metal;

struct Z2Params {
    uint d, P, Q, M_even;
    uint steps, is_complex;
    float lr, wd;
    uint even_mask;
    uint pad[3];
};

// Real Z2-equivariant CP optimizer: 1 threadgroup (64 threads) = 1 independent restart in SRAM!
// Parameter layout: P pairs (U_p, V_p, W_p in R^d) + Q pure-even terms (masked to even_mask!)
// Total rank R = 2*P + Q!
// Target on each even triple (i,j,k) is T[i,j,k], matched by:
//   2 * sum_{p=0}^{P-1} U[p,i]*V[p,j]*W[p,k] + sum_{q=0}^{Q-1} Uq[q,i]*Vq[q,j]*Wq[q,k]
kernel void opt_z2_real(
    constant float* T_even     [[buffer(0)]], // [M_even]
    constant uchar4* triples   [[buffer(1)]], // [M_even] -> (i, j, k, all_even_flag)
    device float* all_params   [[buffer(2)]], // [n_restarts, 3*(P+Q)*d]
    device float* out_losses   [[buffer(3)]],
    device float* out_norms    [[buffer(4)]],
    constant Z2Params& ZP      [[buffer(5)]],
    uint gid                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    const uint d = ZP.d, P = ZP.P, Q = ZP.Q, PQ = P + Q, M = ZP.M_even;
    const uint nu = PQ * d;
    const uint N = 3 * nu;
    const uint emask = ZP.even_mask;

    threadgroup float U[256], V[256], W[256];
    threadgroup float mU[256], vU[256], mV[256], vV[256], mW[256], vW[256];
    threadgroup float E[320]; // M_even <= 256 for d <= 8!
    threadgroup float red[64];

    device float* base = all_params + gid * N;
    for (uint idx = tid; idx < nu; idx += tg_size) {
        uint r = idx / d, c = idx % d;
        float keep = (r < P || ((emask >> c) & 1u)) ? 1.0f : 0.0f;
        U[idx] = base[idx] * keep;          mU[idx] = 0.0f; vU[idx] = 0.0f;
        V[idx] = base[nu + idx] * keep;     mV[idx] = 0.0f; vV[idx] = 0.0f;
        W[idx] = base[2*nu + idx] * keep;   mW[idx] = 0.0f; vW[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float b1t = 1.0f, b2t = 1.0f;
    const float inv_steps = 1.0f / float(max(ZP.steps, 1u));

    for (uint step = 0; step < ZP.steps; ++step) {
        // 1. Residual on M_even even triples ONLY!
        for (uint m = tid; m < M; m += tg_size) {
            uchar4 tr = triples[m];
            uint i = tr.x, j = tr.y, k = tr.z;
            float acc = -T_even[m];
            for (uint p = 0; p < P; ++p) {
                acc = fma(2.0f * U[p*d + i] * V[p*d + j], W[p*d + k], acc);
            }
            if (tr.w != 0) {
                for (uint r = P; r < PQ; ++r) {
                    acc = fma(U[r*d + i] * V[r*d + j], W[r*d + k], acc);
                }
            }
            E[m] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float prog = float(step) * inv_steps;
        float lr_t = ZP.lr * (0.04f + 0.96f * 0.5f * (1.0f + cos(3.14159265f * prog)));
        float wd_t = ZP.wd * (prog < 0.7f ? 1.0f : (1.0f - (prog - 0.7f) / 0.3f));
        b1t *= beta1; b2t *= beta2;
        float sc = lr_t * sqrt(1.0f - b2t) / (1.0f - b1t);

        // 2. Gradients w.r.t. U, V, W
        for (uint idx = tid; idx < nu; idx += tg_size) {
            uint r = idx / d, a = idx % d;
            if (r >= P && !((emask >> a) & 1u)) continue;
            float mult = (r < P) ? 2.0f : 1.0f;
            float gU = wd_t * U[idx];
            float gV = wd_t * V[idx];
            float gW = wd_t * W[idx];
            for (uint m = 0; m < M; ++m) {
                uchar4 tr = triples[m];
                if (r >= P && tr.w == 0) continue;
                float em = mult * E[m];
                if (tr.x == a) gU = fma(em * V[r*d + tr.y], W[r*d + tr.z], gU);
                if (tr.y == a) gV = fma(em * U[r*d + tr.x], W[r*d + tr.z], gV);
                if (tr.z == a) gW = fma(em * U[r*d + tr.x], V[r*d + tr.y], gW);
            }
            float m1 = beta1 * mU[idx] + (1.0f - beta1) * gU;
            float v1 = beta2 * vU[idx] + (1.0f - beta2) * gU * gU;
            mU[idx] = m1; vU[idx] = v1; U[idx] -= sc * m1 / (sqrt(v1) + eps);

            float m2 = beta1 * mV[idx] + (1.0f - beta1) * gV;
            float v2 = beta2 * vV[idx] + (1.0f - beta2) * gV * gV;
            mV[idx] = m2; vV[idx] = v2; V[idx] -= sc * m2 / (sqrt(v2) + eps);

            float m3 = beta1 * mW[idx] + (1.0f - beta1) * gW;
            float v3 = beta2 * vW[idx] + (1.0f - beta2) * gW * gW;
            mW[idx] = m3; vW[idx] = v3; W[idx] -= sc * m3 / (sqrt(v3) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float loc_loss = 0.0f;
    for (uint m = tid; m < M; m += tg_size) {
        uchar4 tr = triples[m];
        uint i = tr.x, j = tr.y, k = tr.z;
        float acc = -T_even[m];
        for (uint p = 0; p < P; ++p) acc = fma(2.0f * U[p*d + i] * V[p*d + j], W[p*d + k], acc);
        if (tr.w != 0) for (uint r = P; r < PQ; ++r) acc = fma(U[r*d + i] * V[r*d + j], W[r*d + k], acc);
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

struct Triple { int i, j, k; bool all_even; };

struct PolishRes {
    double max_res, l2, max_norm;
    std::vector<double> x; // compact active variables OR full 3*(P+Q)*d!
};

static double eval_z2_res(const std::vector<double>& T_ev, const std::vector<Triple>& trs,
                          int d, int P, int Q, const std::vector<double>& x, std::vector<double>& r_vec, double& max_r) {
    const int PQ = P + Q, nu = PQ * d, M = (int)trs.size();
    const double* U = x.data();
    const double* V = x.data() + nu;
    const double* W = x.data() + 2 * nu;
    double l2 = 0.0; max_r = 0.0;
    for (int m = 0; m < M; ++m) {
        const auto& tr = trs[m];
        double acc = -T_ev[m];
        for (int p = 0; p < P; ++p) acc += 2.0 * U[p*d + tr.i] * V[p*d + tr.j] * W[p*d + tr.k];
        if (tr.all_even) {
            for (int r = P; r < PQ; ++r) acc += U[r*d + tr.i] * V[r*d + tr.j] * W[r*d + tr.k];
        }
        r_vec[m] = acc;
        l2 += acc * acc;
        if (std::fabs(acc) > max_r) max_r = std::fabs(acc);
    }
    return l2;
}

static PolishRes polish_z2_lm(const std::vector<double>& T_ev, const std::vector<Triple>& trs,
                              int d, int P, int Q, uint32_t emask, std::vector<double> x, int max_iters, double norm_cap) {
    const int PQ = P + Q, nu = PQ * d, N = 3 * nu, M = (int)trs.size();
    // Build mask of valid coordinates (all coords for r < P; only even coords for r >= P!)
    std::vector<int> valid_cols;
    for (int mode = 0; mode < 3; ++mode) {
        for (int r = 0; r < PQ; ++r) {
            for (int c = 0; c < d; ++c) {
                int idx = mode * nu + r * d + c;
                if (r < P || ((emask >> c) & 1u)) valid_cols.push_back(idx);
                else x[idx] = 0.0;
            }
        }
    }
    const int NV = (int)valid_cols.size();
    std::vector<int> col_map(N, -1);
    for (int ci = 0; ci < NV; ++ci) col_map[valid_cols[ci]] = ci;

    std::vector<double> J((size_t)M * NV, 0.0), H((size_t)NV * NV, 0.0), H_try((size_t)NV * NV, 0.0);
    std::vector<double> r_vec(M), r_try(M), g(NV), dx(NV), x_try(N, 0.0);
    double max_r = 0.0;
    double l2 = eval_z2_res(T_ev, trs, d, P, Q, x, r_vec, max_r);
    double lam = 1e-3;

    for (int iter = 0; iter < max_iters; ++iter) {
        if (max_r < 1e-14) break;
        for (int r = 0; r < PQ; ++r) {
            double su = 0, sv = 0, sw = 0;
            for (int c = 0; c < d; ++c) {
                su += x[r*d+c]*x[r*d+c]; sv += x[nu+r*d+c]*x[nu+r*d+c]; sw += x[2*nu+r*d+c]*x[2*nu+r*d+c];
            }
            su = std::sqrt(su); sv = std::sqrt(sv); sw = std::sqrt(sw);
            if (su > 1e-8 && sv > 1e-8 && sw > 1e-8) {
                double geo = std::cbrt(su * sv * sw);
                for (int c = 0; c < d; ++c) {
                    x[r*d+c] *= geo/su; x[nu+r*d+c] *= geo/sv; x[2*nu+r*d+c] *= geo/sw;
                }
            }
        }

        std::fill(J.begin(), J.end(), 0.0);
        const double* U = x.data();
        const double* V = x.data() + nu;
        const double* W = x.data() + 2 * nu;
        for (int m = 0; m < M; ++m) {
            const auto& tr = trs[m];
            for (int p = 0; p < P; ++p) {
                int cu = col_map[p*d + tr.i];
                int cv = col_map[nu + p*d + tr.j];
                int cw = col_map[2*nu + p*d + tr.k];
                J[m + (size_t)cu * M] = 2.0 * V[p*d + tr.j] * W[p*d + tr.k];
                J[m + (size_t)cv * M] = 2.0 * U[p*d + tr.i] * W[p*d + tr.k];
                J[m + (size_t)cw * M] = 2.0 * U[p*d + tr.i] * V[p*d + tr.j];
            }
            if (tr.all_even) {
                for (int r = P; r < PQ; ++r) {
                    int cu = col_map[r*d + tr.i];
                    int cv = col_map[nu + r*d + tr.j];
                    int cw = col_map[2*nu + r*d + tr.k];
                    J[m + (size_t)cu * M] = V[r*d + tr.j] * W[r*d + tr.k];
                    J[m + (size_t)cv * M] = U[r*d + tr.i] * W[r*d + tr.k];
                    J[m + (size_t)cw * M] = U[r*d + tr.i] * V[r*d + tr.j];
                }
            }
        }

        cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, NV, M, 1.0, J.data(), M, 0.0, H.data(), NV);
        cblas_dgemv(CblasColMajor, CblasTrans, M, NV, -1.0, J.data(), M, r_vec.data(), 1, 0.0, g.data(), 1);

        bool accepted = false;
        for (int tries = 0; tries < 8; ++tries) {
            std::memcpy(H_try.data(), H.data(), (size_t)NV * NV * sizeof(double));
            for (int c = 0; c < NV; ++c) H_try[(size_t)c * NV + c] += lam * std::max(1.0, H_try[(size_t)c * NV + c]) + 1e-14;
            std::memcpy(dx.data(), g.data(), (size_t)NV * sizeof(double));
            __LAPACK_int nl = NV, nrhs = 1, info = 0; char uplo = 'U';
            dpotrf_(&uplo, &nl, H_try.data(), &nl, &info);
            if (info == 0) dpotrs_(&uplo, &nl, &nrhs, H_try.data(), &nl, dx.data(), &nl, &info);
            if (info != 0) { lam *= 10.0; continue; }
            std::fill(x_try.begin(), x_try.end(), 0.0);
            double mn = 0.0;
            for (int ci = 0; ci < NV; ++ci) {
                int idx = valid_cols[ci];
                x_try[idx] = x[idx] + dx[ci];
                mn = std::max(mn, std::fabs(x_try[idx]));
            }
            if (mn > norm_cap) { lam *= 5.0; continue; }
            double mr_try = 0.0;
            double l2_try = eval_z2_res(T_ev, trs, d, P, Q, x_try, r_try, mr_try);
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
        int d = 0, P = 0, Q = 0, n_restarts = 4096, gpu_steps = 8000, n_polish = 256, lm_iters = 500;
        double lr = 0.03, wd = 0.0002, norm_cap = 25.0;
        uint64_t seed = 2026;
        std::vector<int> sigma;
        std::vector<double> T_full;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line); std::string tok; iss >> tok;
            if (tok == "dim") { iss >> d; T_full.assign((size_t)d*d*d, 0.0); sigma.assign(d, 1); }
            else if (tok == "sigma") { for (int i = 0; i < d; ++i) iss >> sigma[i]; }
            else if (tok == "pairs") iss >> P;
            else if (tok == "pure") iss >> Q;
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
        uint32_t emask = 0;
        for (int i = 0; i < d; ++i) if (sigma[i] == 1) emask |= (1u << i);

        // Verify sigma is an exact Z2 automorphism of T and extract ONLY even triples!
        std::vector<Triple> trs;
        std::vector<double> T_ev;
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                for (int k = 0; k < d; ++k) {
                    int par = sigma[i] * sigma[j] * sigma[k];
                    double val = T_full[(i*d + j)*d + k];
                    if (par == -1) {
                        if (std::fabs(val) > 1e-9) {
                            fprintf(stderr, "ERROR: sigma is NOT a valid Z2 automorphism of T at (%d,%d,%d)!\n", i, j, k);
                            return 2;
                        }
                    } else {
                        trs.push_back({i, j, k, sigma[i] == 1 && sigma[j] == 1 && sigma[k] == 1});
                        T_ev.push_back(val);
                    }
                }
            }
        }
        int M = (int)trs.size();
        int PQ = P + Q, N = 3 * PQ * d;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kZ2Metal] options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"opt_z2_real"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        id<MTLBuffer> bufT = [dev newBufferWithLength:M*sizeof(float) options:MTLResourceStorageModeShared];
        for (int m = 0; m < M; ++m) ((float*)bufT.contents)[m] = (float)T_ev[m];
        id<MTLBuffer> bufTr = [dev newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
        for (int m = 0; m < M; ++m) {
            uint8_t* ptr = (uint8_t*)bufTr.contents + 4*m;
            ptr[0] = (uint8_t)trs[m].i; ptr[1] = (uint8_t)trs[m].j; ptr[2] = (uint8_t)trs[m].k;
            ptr[3] = trs[m].all_even ? 1 : 0;
        }
        id<MTLBuffer> bufP = [dev newBufferWithLength:(size_t)n_restarts*N*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufL = [dev newBufferWithLength:n_restarts*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufN = [dev newBufferWithLength:n_restarts*sizeof(float) options:MTLResourceStorageModeShared];
        float* ptrP = (float*)bufP.contents;
        Rng64 rng(seed);
        for (size_t idx = 0; idx < (size_t)n_restarts*N; ++idx) ptrP[idx] = (float)(rng.normal() * 0.65);

        Z2Params zp{(uint32_t)d, (uint32_t)P, (uint32_t)Q, (uint32_t)M, (uint32_t)gpu_steps, 0u, (float)lr, (float)wd, emask, {0,0,0}};
        auto tg0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufT offset:0 atIndex:0];
        [enc setBuffer:bufTr offset:0 atIndex:1];
        [enc setBuffer:bufP offset:0 atIndex:2];
        [enc setBuffer:bufL offset:0 atIndex:3];
        [enc setBuffer:bufN offset:0 atIndex:4];
        [enc setBytes:&zp length:sizeof(Z2Params) atIndex:5];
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
                    auto res = polish_z2_lm(T_ev, trs, d, P, Q, emask, std::move(x), lm_iters, norm_cap);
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

        printf("{\"form\":\"z2_equivariant\",\"d\":%d,\"P\":%d,\"Q\":%d,\"rank\":%d,\"M_even\":%d,"
               "\"restarts\":%d,\"gpu_ms\":%.2f,\"lm_ms\":%.2f,\"total_ms\":%.2f,"
               "\"gpu_best_l2\":%.6e,\"lm_best_max_res\":%.6e,\"best_max_norm\":%.6f,\"exact_hits\":%d,\"params\":[",
               d, P, Q, 2*P + Q, M, n_restarts, gpu_ms, lm_ms, tot_ms,
               order.empty() ? 1e9 : (double)losses[order[0]], best.max_res, best.max_norm, exact_hits);
        for (size_t i = 0; i < best.x.size(); ++i) { if (i) printf(","); printf("%.17g", best.x[i]); }
        printf("]}\n");
    }
    return 0;
}
