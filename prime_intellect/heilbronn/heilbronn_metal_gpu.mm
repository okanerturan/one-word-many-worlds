// ============================================================================
// heilbronn_metal_gpu.mm — Apple M5 Metal 4 GPU Massive-Parallel Global Basin
// Hunter for Heilbronn's Triangle Problem (n = 11, 12, 13 in Unit Triangle!)
// ============================================================================
// Runs 32,768+ independent parallel basins COMPLETELY IN GPU REGISTERS with
// annealed LogSumExp smooth-min continuation (beta: 80 -> 40,000), Adam+cosine
// scheduling, diverse boundary/interior/symmetric topologies, and outputs the
// top 300 distinct basins for Exact HiGHS Active-Set SLP + Fraction Certification!
//
// Target: Beat Google DeepMind AlphaEvolve's standing Dec 2026 world record:
//   Heilbronn n=11 (unit triangle): 0.036529889880030156
//
// Compile:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//           heilbronn_metal_gpu.mm -o heilbronn_metal_gpu
// ============================================================================

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <vector>

struct GpuCfg {
    uint32_t n;       // number of points (11, 12, 13)
    uint32_t batch;   // number of parallel basins (e.g. 32768)
    uint32_t steps;   // optimization steps per launch
    uint32_t seed;
    float beta_start;
    float beta_end;
    float lr_start;
    float lr_end;
};

static const char* kHeilbronnMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

struct GpuCfg {
    uint n;
    uint batch;
    uint steps;
    uint seed;
    float beta_start;
    float beta_end;
    float lr_start;
    float lr_end;
};

inline uint wang_hash(uint s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

inline float rand_u01(thread uint& st) {
    st = wang_hash(st);
    return float(st & 0x00ffffffu) * (1.0f / 16777216.0f);
}

// Exact Euclidean projection of (x, y) onto canonical unit-area triangle {(x,y): x>=0, y>=0, x+y<=1}
inline void proj_simplex(thread float& x, thread float& y) {
    if (x >= 0.0f && y >= 0.0f && (x + y) <= 1.0f) return;
    if (x + y > 1.0f) {
        float t = 0.5f * (x + y - 1.0f);
        x -= t;
        y -= t;
    }
    if (x < 0.0f) { x = 0.0f; y = clamp(y, 0.0f, 1.0f); }
    else if (y < 0.0f) { y = 0.0f; x = clamp(x, 0.0f, 1.0f); }
}

kernel void heilbronn_search_k(
    device float* out_pts   [[buffer(0)]], // batch * n * 2
    device float* out_score [[buffer(1)]], // batch
    constant GpuCfg& cfg    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.batch) return;
    const uint n = cfg.n;
    float px[16], py[16];
    float mx[16], my[16];
    float vx[16], vy[16];

    uint rng = wang_hash(gid * 747796405u + cfg.seed * 2891336453u + 1234567u);
    uint mode = gid % 6u;

    // Diverse topology-aware initializations covering ALL boundary/vertex/interior configurations!
    for (uint i = 0u; i < n; ++i) {
        float u = rand_u01(rng);
        float v = rand_u01(rng);
        if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
        px[i] = u; py[i] = v;
        mx[i] = 0.0f; my[i] = 0.0f;
        vx[i] = 0.0f; vy[i] = 0.0f;
    }
    if (mode == 0u || mode == 1u) {
        // Place 3 points near corners + 5-6 on edges + rest interior (classic high-scoring topology!)
        px[0] = 0.0f; py[0] = 0.0f;
        px[1] = 1.0f; py[1] = 0.0f;
        px[2] = 0.0f; py[2] = 1.0f;
        for (uint e = 0u; e < 6u && (3u + e) < n; ++e) {
            float t = (float(e % 2u) + 0.25f + 0.5f * rand_u01(rng)) * 0.5f;
            if (e < 2u) { px[3u+e] = t; py[3u+e] = 0.0f; }
            else if (e < 4u) { px[3u+e] = 0.0f; py[3u+e] = t; }
            else { px[3u+e] = t; py[3u+e] = 1.0f - t; }
        }
    } else if (mode == 2u) {
        // Pure boundary-heavy (2 vertices + 6 edge + rest interior)
        px[0] = 0.0f; py[0] = 0.0f;
        px[1] = 1.0f; py[1] = 0.0f;
        for (uint e = 0u; e < 6u && (2u + e) < n; ++e) {
            float t = rand_u01(rng);
            if (e < 2u) { px[2u+e] = t; py[2u+e] = 0.0f; }
            else if (e < 4u) { px[2u+e] = 0.0f; py[2u+e] = t; }
            else { px[2u+e] = t; py[2u+e] = 1.0f - t; }
        }
    } else if (mode == 3u) {
        // Near-C3 symmetric perturbation (in barycentric coords!)
        for (uint i = 0u; i + 2u < n; i += 3u) {
            float a = rand_u01(rng), b = rand_u01(rng);
            if (a + b > 1.0f) { a = 1.0f - a; b = 1.0f - b; }
            float c = 1.0f - a - b;
            px[i]   = a; py[i]   = b;
            px[i+1] = b; py[i+1] = c;
            px[i+2] = c; py[i+2] = a;
            for (uint q = 0u; q < 3u; ++q) {
                px[i+q] += (rand_u01(rng) - 0.5f) * 0.08f;
                py[i+q] += (rand_u01(rng) - 0.5f) * 0.08f;
                proj_simplex(px[i+q], py[i+q]);
            }
        }
    } else if (mode == 4u) {
        // Mirror-symmetric across x=y + small symmetry-breaking perturbation
        uint pairs = n / 2u;
        for (uint p = 0u; p < pairs; ++p) {
            float u = rand_u01(rng), v = rand_u01(rng);
            if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
            px[2u*p] = u; py[2u*p] = v;
            px[2u*p+1u] = v + (rand_u01(rng) - 0.5f) * 0.04f;
            py[2u*p+1u] = u + (rand_u01(rng) - 0.5f) * 0.04f;
            proj_simplex(px[2u*p+1u], py[2u*p+1u]);
        }
    }
    // mode == 5u: completely free random uniform!

    float best_min = -1.0f;
    float bx[16], by[16];
    float log_b0 = log(cfg.beta_start);
    float log_b1 = log(cfg.beta_end);
    float log_lr0 = log(cfg.lr_start);
    float log_lr1 = log(cfg.lr_end);

    for (uint step = 0u; step < cfg.steps; ++step) {
        float frac = float(step) / float(cfg.steps - 1u);
        float beta = exp(mix(log_b0, log_b1, frac));
        float lr   = exp(mix(log_lr0, log_lr1, frac));

        // Pass 1: find exact min_area across all C(n, 3) triples (for numerically stable LogSumExp!)
        float min_a = 1e9f;
        for (uint i = 0u; i < n; ++i) {
            float xi = px[i], yi = py[i];
            for (uint j = i + 1u; j < n; ++j) {
                float dxj = px[j] - xi, dyj = py[j] - yi;
                for (uint k = j + 1u; k < n; ++k) {
                    float det = dxj * (py[k] - yi) - (px[k] - xi) * dyj;
                    float a = fabs(det);
                    if (a < min_a) min_a = a;
                }
            }
        }

        if (min_a > best_min) {
            best_min = min_a;
            for (uint i = 0u; i < n; ++i) { bx[i] = px[i]; by[i] = py[i]; }
        }

        // Pass 2: exact LogSumExp smooth-min gradient (ZERO global memory traffic!)
        float gx[16], gy[16];
        for (uint i = 0u; i < n; ++i) { gx[i] = 0.0f; gy[i] = 0.0f; }
        float wsum = 0.0f;

        for (uint i = 0u; i < n; ++i) {
            float xi = px[i], yi = py[i];
            for (uint j = i + 1u; j < n; ++j) {
                float xj = px[j], yj = py[j];
                float dxj = xj - xi, dyj = yj - yi;
                for (uint k = j + 1u; k < n; ++k) {
                    float xk = px[k], yk = py[k];
                    float det = dxj * (yk - yi) - (xk - xi) * dyj;
                    float a = fabs(det);
                    float diff = beta * (a - min_a);
                    if (diff < 22.0f) {
                        float w = exp(-diff);
                        wsum += w;
                        float sgn = (det >= 0.0f) ? w : -w;
                        // d(det)/d(xi,yi) = (yj - yk, xk - xj)
                        // d(det)/d(xj,yj) = (yk - yi, xi - xk)
                        // d(det)/d(xk,yk) = (yi - yj, xj - xi)
                        gx[i] += sgn * (yj - yk); gy[i] += sgn * (xk - xj);
                        gx[j] += sgn * (yk - yi); gy[j] += sgn * (xi - xk);
                        gx[k] += sgn * (yi - yj); gy[k] += sgn * (xj - xi);
                    }
                }
            }
        }

        float inv_w = 1.0f / (wsum + 1e-12f);
        // Adam ascent with tiny annealed thermal jitter in first 30% to escape saddles!
        float jitter = (frac < 0.30f) ? (0.0025f * (1.0f - frac / 0.30f)) : 0.0f;
        for (uint i = 0u; i < n; ++i) {
            float gxi = gx[i] * inv_w;
            float gyi = gy[i] * inv_w;
            mx[i] = 0.85f * mx[i] + 0.15f * gxi;
            my[i] = 0.85f * my[i] + 0.15f * gyi;
            vx[i] = 0.98f * vx[i] + 0.02f * (gxi * gxi);
            vy[i] = 0.98f * vy[i] + 0.02f * (gyi * gyi);
            float sx = mx[i] / (sqrt(vx[i]) + 1e-7f);
            float sy = my[i] / (sqrt(vy[i]) + 1e-7f);
            px[i] += lr * sx;
            py[i] += lr * sy;
            if (jitter > 0.0f) {
                px[i] += jitter * (rand_u01(rng) - 0.5f);
                py[i] += jitter * (rand_u01(rng) - 0.5f);
            }
            proj_simplex(px[i], py[i]);
        }
    }

    // Recompute exact best_min on final saved best configuration
    float final_min = 1e9f;
    for (uint i = 0u; i < n; ++i) {
        for (uint j = i + 1u; j < n; ++j) {
            float dxj = bx[j] - bx[i], dyj = by[j] - by[i];
            for (uint k = j + 1u; k < n; ++k) {
                float a = fabs(dxj * (by[k] - by[i]) - (bx[k] - bx[i]) * dyj);
                if (a < final_min) final_min = a;
            }
        }
    }
    out_score[gid] = final_min;
    uint base = gid * n * 2u;
    for (uint i = 0u; i < n; ++i) {
        out_pts[base + 2u * i]      = bx[i];
        out_pts[base + 2u * i + 1u] = by[i];
    }
}
)";

int main(int argc, char** argv) {
    uint32_t n = (argc > 1) ? (uint32_t)std::atoi(argv[1]) : 11u;
    uint32_t batch = (argc > 2) ? (uint32_t)std::atoi(argv[2]) : 32768u;
    uint32_t steps = (argc > 3) ? (uint32_t)std::atoi(argv[3]) : 3500u;
    uint32_t seed  = (argc > 4) ? (uint32_t)std::atoi(argv[4]) : 20261225u;
    const char* out_path = (argc > 5) ? argv[5] : "heilbronn_top_basins.json";

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU!\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kHeilbronnMetalSrc]
                                               options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err:\n%s\n", [[err localizedDescription] UTF8String]); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"heilbronn_search_k"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "PSO err: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        id<MTLBuffer> bPts   = [dev newBufferWithLength:batch * n * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bScore = [dev newBufferWithLength:batch * sizeof(float) options:MTLResourceStorageModeShared];

        GpuCfg cfg{n, batch, steps, seed, 80.0f, 35000.0f, 0.015f, 0.00004f};
        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto t0 = std::chrono::high_resolution_clock::now();

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bPts offset:0 atIndex:0];
        [enc setBuffer:bScore offset:0 atIndex:1];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        double sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        const float* scores = (const float*)[bScore contents];
        const float* pts    = (const float*)[bPts contents];

        std::vector<uint32_t> order(batch);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

        printf("[Apple M5 Metal 4 GPU] Heilbronn n=%u | %u parallel basins x %u steps in %.2fs (%.1fM tri-evals/s)\n",
               n, batch, steps, sec,
               (double)batch * steps * (n*(n-1)*(n-2)/6.0) / (sec * 1e6));
        printf("  Top 10 GPU basins BEFORE Active-Set SLP polishing:\n");
        for (int k = 0; k < 10 && k < (int)batch; ++k) {
            printf("    #%2d: %.9f (gid=%u, mode=%u)\n", k + 1, scores[order[k]], order[k], order[k] % 6u);
        }

        // Dump top 250 basins to JSON for Exact Float64 HiGHS SLP + Zero-Float-Trust Fraction Certification!
        uint32_t keep = std::min<uint32_t>(250u, batch);
        std::ofstream ofs(out_path);
        ofs << "{\n  \"n\": " << n << ",\n  \"batch\": " << batch << ",\n  \"basins\": [\n";
        for (uint32_t r = 0; r < keep; ++r) {
            uint32_t id = order[r];
            ofs << "    {\"score\": " << scores[id] << ", \"pts\": [";
            for (uint32_t i = 0; i < n; ++i) {
                if (i > 0) ofs << ", ";
                ofs << "[" << pts[id*n*2 + 2*i] << ", " << pts[id*n*2 + 2*i + 1] << "]";
            }
            ofs << "]}" << (r + 1 < keep ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }
    return 0;
}
