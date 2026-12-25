// ============================================================================
// heilbronn_convex_metal.mm — Apple M5 Metal 4 GPU Massive-Parallel Hunter for:
//   1. Heilbronn Convex Region Problem (n = 13, 14):
//      Maximize min_{i<j<k} Area(p_i, p_j, p_k) / Area(conv(P))!
//      AlphaEvolve (May 2025) Records: n=13 >= 0.0309 | n=14 >= 0.0278
//   2. Heilbronn Unit Square Problem (n = 14):
//      Maximize min_{i<j<k} Area(p_i, p_j, p_k) for P in [0,1]^2!
//      Standing 2026 Certified Record (Beyleveld / Sudermann-Merx): 0.02430397962
//
// Compile:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//           heilbronn_convex_metal.mm -o heilbronn_convex_metal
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
    uint32_t n;
    uint32_t batch;
    uint32_t steps;
    uint32_t seed;
    uint32_t domain; // 0 = Convex Region (ratio / Area(conv(P))), 1 = Unit Square [0,1]^2
    float beta_start;
    float beta_end;
    float lr_start;
    float lr_end;
};

static const char* kConvexMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

struct GpuCfg {
    uint n;
    uint batch;
    uint steps;
    uint seed;
    uint domain;
    float beta_start;
    float beta_end;
    float lr_start;
    float lr_end;
};

inline uint wang_hash(uint s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u; s = s ^ (s >> 4u);
    s *= 0x27d4eb2du; s = s ^ (s >> 15u);
    return s;
}
inline float rand_u01(thread uint& st) {
    st = wang_hash(st);
    return float(st & 0x00ffffffu) * (1.0f / 16777216.0f);
}

// Compute exact CCW convex hull indices and 2*Area(conv(P)) for n <= 16 points in GPU registers (Jarvis march!)
inline float convex_hull_2area(
    thread const float px[16],
    thread const float py[16],
    uint n,
    thread uint hull[16],
    thread uint& hlen
) {
    // Leftmost (then lowest) point
    uint start = 0u;
    for (uint i = 1u; i < n; ++i) {
        if (px[i] < px[start] || (px[i] == px[start] && py[i] < py[start])) start = i;
    }
    hlen = 0u;
    uint cur = start;
    for (uint iter = 0u; iter < n; ++iter) {
        hull[hlen++] = cur;
        uint nxt = (cur == 0u) ? 1u : 0u;
        for (uint j = 0u; j < n; ++j) {
            if (j == cur || j == nxt) continue;
            float cross = (px[nxt] - px[cur]) * (py[j] - py[cur]) - (py[nxt] - py[cur]) * (px[j] - px[cur]);
            if (cross < 0.0f) {
                nxt = j;
            } else if (cross == 0.0f) {
                float d_nxt = (px[nxt]-px[cur])*(px[nxt]-px[cur]) + (py[nxt]-py[cur])*(py[nxt]-py[cur]);
                float d_j   = (px[j]-px[cur])*(px[j]-px[cur]) + (py[j]-py[cur])*(py[j]-py[cur]);
                if (d_j > d_nxt) nxt = j;
            }
        }
        cur = nxt;
        if (cur == start) break;
    }
    float area2 = 0.0f;
    for (uint i = 0u; i < hlen; ++i) {
        uint a = hull[i], b = hull[(i + 1u) % hlen];
        area2 += px[a] * py[b] - px[b] * py[a];
    }
    return fabs(area2);
}

kernel void heilbronn_convex_k(
    device float* out_pts   [[buffer(0)]],
    device float* out_score [[buffer(1)]],
    constant GpuCfg& cfg    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.batch) return;
    const uint n = cfg.n;
    float px[16], py[16], mx[16], my[16], vx[16], vy[16];
    uint rng = wang_hash(gid * 747796405u + cfg.seed * 2891336453u + 9876543u);
    uint mode = gid % 5u;

    for (uint i = 0u; i < n; ++i) { mx[i] = 0.0f; my[i] = 0.0f; vx[i] = 0.0f; vy[i] = 0.0f; }

    if (cfg.domain == 0u) {
        // Convex Region domain: sweep ALL outer-hull counts k_out in [n-5 .. n-1] + symmetric + concentric!
        if (mode == 0u || mode == 1u || mode == 3u) {
            uint span = 5u;
            uint k_min = (n > 5u) ? (n - 5u) : 3u;
            uint k_out = k_min + ((gid / 5u) % span);
            if (k_out > n) k_out = n;
            for (uint i = 0u; i < k_out; ++i) {
                float ang = 6.2831853f * (float(i) + 0.45f * (rand_u01(rng) - 0.5f)) / float(k_out);
                float r = 0.46f + 0.12f * (rand_u01(rng) - 0.5f);
                px[i] = 0.5f + r * cos(ang);
                py[i] = 0.5f + r * sin(ang);
            }
            uint rem = n - k_out;
            for (uint i = 0u; i < rem; ++i) {
                float ang = (rem > 0u) ? (6.2831853f * (float(i) + 0.6f * (rand_u01(rng) - 0.5f)) / float(rem)) : 0.0f;
                float r = (mode == 3u) ? (0.14f + 0.18f * rand_u01(rng)) : (0.30f * sqrt(rand_u01(rng)));
                px[k_out + i] = 0.5f + r * cos(ang);
                py[k_out + i] = 0.5f + r * sin(ang);
            }
        } else if (mode == 2u) {
            // Near centrally-symmetric (p, -p) + optional center point (known optimal for many convex Heilbronn!)
            uint pairs = n / 2u;
            for (uint p = 0u; p < pairs; ++p) {
                float ang = 6.2831853f * (float(p) + rand_u01(rng)) / float(pairs);
                float r = (p < pairs * 2u / 3u) ? (0.45f + 0.05f * rand_u01(rng)) : (0.18f + 0.15f * rand_u01(rng));
                float dx = r * cos(ang), dy = r * sin(ang);
                px[2u*p] = 0.5f + dx; py[2u*p] = 0.5f + dy;
                px[2u*p+1u] = 0.5f - dx + 0.03f * (rand_u01(rng) - 0.5f);
                py[2u*p+1u] = 0.5f - dy + 0.03f * (rand_u01(rng) - 0.5f);
            }
            if ((n & 1u) != 0u) {
                px[n - 1u] = 0.5f + 0.05f * (rand_u01(rng) - 0.5f);
                py[n - 1u] = 0.5f + 0.05f * (rand_u01(rng) - 0.5f);
            }
        } else if (mode == 3u) {
            // Near-octagonal / hexagonal / pentagonal boundary + interior ring
            uint k_out = (n == 13u) ? 8u : 9u;
            for (uint i = 0u; i < k_out; ++i) {
                float ang = 6.2831853f * float(i) / float(k_out) + 0.15f * (rand_u01(rng) - 0.5f);
                px[i] = 0.5f + 0.46f * cos(ang); py[i] = 0.5f + 0.46f * sin(ang);
            }
            uint rem = n - k_out;
            for (uint i = 0u; i < rem; ++i) {
                float ang = 6.2831853f * (float(i) + 0.5f) / float(rem) + 0.25f * (rand_u01(rng) - 0.5f);
                px[k_out + i] = 0.5f + 0.20f * cos(ang); py[k_out + i] = 0.5f + 0.20f * sin(ang);
            }
        } else {
            for (uint i = 0u; i < n; ++i) {
                float ang = 6.2831853f * rand_u01(rng);
                float r = 0.48f * sqrt(rand_u01(rng));
                px[i] = 0.5f + r * cos(ang); py[i] = 0.5f + r * sin(ang);
            }
        }
    } else {
        // Unit Square [0,1]^2 domain!
        if (mode == 0u || mode == 1u) {
            // 4 corners + edge points + interior!
            px[0]=0.0f; py[0]=0.0f; px[1]=1.0f; py[1]=0.0f;
            px[2]=1.0f; py[2]=1.0f; px[3]=0.0f; py[3]=1.0f;
            for (uint i = 4u; i < n; ++i) {
                if (i < 10u) {
                    uint edge = (i - 4u) % 4u;
                    float t = 0.15f + 0.7f * rand_u01(rng);
                    if (edge==0u) { px[i]=t; py[i]=0.0f; }
                    else if (edge==1u) { px[i]=1.0f; py[i]=t; }
                    else if (edge==2u) { px[i]=t; py[i]=1.0f; }
                    else { px[i]=0.0f; py[i]=t; }
                } else {
                    px[i] = 0.15f + 0.7f * rand_u01(rng);
                    py[i] = 0.15f + 0.7f * rand_u01(rng);
                }
            }
        } else if (mode == 2u) {
            // Centrally symmetric in [0,1]^2 (Beyleveld / Sudermann-Merx structure!)
            uint pairs = n / 2u;
            for (uint p = 0u; p < pairs; ++p) {
                float x = rand_u01(rng), y = rand_u01(rng);
                if (p < 4u) {
                    if (p == 0u) { x = 0.0f; y = 0.1f + 0.3f * rand_u01(rng); }
                    else if (p == 1u) { x = 0.1f + 0.3f * rand_u01(rng); y = 0.0f; }
                    else if (p == 2u) { x = 0.6f + 0.4f * rand_u01(rng); y = 0.0f; }
                    else { x = 0.0f; y = 0.6f + 0.4f * rand_u01(rng); }
                }
                px[2u*p] = x; py[2u*p] = y;
                px[2u*p+1u] = clamp(1.0f - x + 0.02f*(rand_u01(rng)-0.5f), 0.0f, 1.0f);
                py[2u*p+1u] = clamp(1.0f - y + 0.02f*(rand_u01(rng)-0.5f), 0.0f, 1.0f);
            }
        } else {
            for (uint i = 0u; i < n; ++i) { px[i] = rand_u01(rng); py[i] = rand_u01(rng); }
        }
    }

    float best_score = -1.0f;
    float bx[16], by[16];
    float log_b0 = log(cfg.beta_start), log_b1 = log(cfg.beta_end);
    float log_lr0 = log(cfg.lr_start), log_lr1 = log(cfg.lr_end);
    uint hull[16];
    uint hlen = 0u;

    for (uint step = 0u; step < cfg.steps; ++step) {
        float frac = float(step) / float(cfg.steps - 1u);
        float beta = exp(mix(log_b0, log_b1, frac));
        float lr   = exp(mix(log_lr0, log_lr1, frac));

        float denom2 = (cfg.domain == 0u) ? convex_hull_2area(px, py, n, hull, hlen) : 2.0f;
        if (denom2 < 1e-6f) denom2 = 1e-6f;

        // Pass 1: min 2*Area(p_i, p_j, p_k)
        float min_a2 = 1e9f;
        for (uint i = 0u; i < n; ++i) {
            float xi = px[i], yi = py[i];
            for (uint j = i + 1u; j < n; ++j) {
                float dxj = px[j] - xi, dyj = py[j] - yi;
                for (uint k = j + 1u; k < n; ++k) {
                    float a2 = fabs(dxj * (py[k] - yi) - (px[k] - xi) * dyj);
                    if (a2 < min_a2) min_a2 = a2;
                }
            }
        }
        float cur_score = min_a2 / denom2; // Note: (2*Area_tri)/(2*Area_hull) == Area_tri/Area_hull!
        if (cur_score > best_score) {
            best_score = cur_score;
            for (uint i = 0u; i < n; ++i) { bx[i] = px[i]; by[i] = py[i]; }
        }

        // Pass 2: LogSumExp smooth-min gradient wrt normalized areas a2 / denom2
        float gx[16], gy[16];
        for (uint i = 0u; i < n; ++i) { gx[i] = 0.0f; gy[i] = 0.0f; }
        float wsum = 0.0f;
        float inv_d = 1.0f / denom2;

        for (uint i = 0u; i < n; ++i) {
            float xi = px[i], yi = py[i];
            for (uint j = i + 1u; j < n; ++j) {
                float xj = px[j], yj = py[j];
                float dxj = xj - xi, dyj = yj - yi;
                for (uint k = j + 1u; k < n; ++k) {
                    float xk = px[k], yk = py[k];
                    float det = dxj * (yk - yi) - (xk - xi) * dyj;
                    float a2 = fabs(det);
                    float diff = beta * (a2 - min_a2) * inv_d;
                    if (diff < 22.0f) {
                        float w = exp(-diff);
                        wsum += w;
                        float sgn = (det >= 0.0f) ? w : -w;
                        gx[i] += sgn * (yj - yk); gy[i] += sgn * (xk - xj);
                        gx[j] += sgn * (yk - yi); gy[j] += sgn * (xi - xk);
                        gx[k] += sgn * (yi - yj); gy[k] += sgn * (xj - xi);
                    }
                }
            }
        }

        float inv_w = inv_d / (wsum + 1e-12f);
        for (uint i = 0u; i < n; ++i) { gx[i] *= inv_w; gy[i] *= inv_w; }

        // Quotient rule for convex hull area: d(min_a2 / denom2) = (d(min_a2)/denom2) - (cur_score / denom2) * d(denom2)!
        if (cfg.domain == 0u) {
            float scale_h = cur_score * inv_d;
            // d(2*Area_hull)/d(px[h_m], py[h_m]) = (py[h_{m+1}] - py[h_{m-1}], px[h_{m-1}] - px[h_{m+1}])
            for (uint m = 0u; m < hlen; ++m) {
                uint prev = hull[(m + hlen - 1u) % hlen];
                uint cur_h = hull[m];
                uint nxt  = hull[(m + 1u) % hlen];
                gx[cur_h] -= scale_h * (py[nxt] - py[prev]);
                gy[cur_h] -= scale_h * (px[prev] - px[nxt]);
            }
        }

        float jitter = (frac < 0.25f) ? (0.002f * (1.0f - frac / 0.25f)) : 0.0f;
        for (uint i = 0u; i < n; ++i) {
            mx[i] = 0.85f * mx[i] + 0.15f * gx[i];
            my[i] = 0.85f * my[i] + 0.15f * gy[i];
            vx[i] = 0.98f * vx[i] + 0.02f * gx[i] * gx[i];
            vy[i] = 0.98f * vy[i] + 0.02f * gy[i] * gy[i];
            px[i] += lr * (mx[i] / (sqrt(vx[i]) + 1e-7f));
            py[i] += lr * (my[i] / (sqrt(vy[i]) + 1e-7f));
            if (jitter > 0.0f) {
                px[i] += jitter * (rand_u01(rng) - 0.5f);
                py[i] += jitter * (rand_u01(rng) - 0.5f);
            }
            if (cfg.domain == 1u) {
                px[i] = clamp(px[i], 0.0f, 1.0f);
                py[i] = clamp(py[i], 0.0f, 1.0f);
            }
        }

        // Periodically recenter & rescale convex hull to unit area for numerical stability!
        if (cfg.domain == 0u && ((step & 63u) == 63u)) {
            float d2 = convex_hull_2area(px, py, n, hull, hlen);
            if (d2 > 1e-6f) {
                float cx = 0.0f, cy = 0.0f;
                for (uint i = 0u; i < n; ++i) { cx += px[i]; cy += py[i]; }
                cx /= float(n); cy /= float(n);
                float inv_s = sqrt(2.0f / d2);
                for (uint i = 0u; i < n; ++i) {
                    px[i] = 0.5f + (px[i] - cx) * inv_s;
                    py[i] = 0.5f + (py[i] - cy) * inv_s;
                }
            }
        }
    }

    out_score[gid] = best_score;
    uint base = gid * n * 2u;
    for (uint i = 0u; i < n; ++i) {
        out_pts[base + 2u * i]      = bx[i];
        out_pts[base + 2u * i + 1u] = by[i];
    }
}
)";

int main(int argc, char** argv) {
    uint32_t domain = (argc > 1) ? (uint32_t)std::atoi(argv[1]) : 0u; // 0=convex, 1=square
    uint32_t n      = (argc > 2) ? (uint32_t)std::atoi(argv[2]) : 13u;
    uint32_t batch  = (argc > 3) ? (uint32_t)std::atoi(argv[3]) : 32768u;
    uint32_t steps  = (argc > 4) ? (uint32_t)std::atoi(argv[4]) : 3500u;
    const char* out_path = (argc > 5) ? argv[5] : "heilbronn_convex_gpu.json";

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kConvexMetalSrc]
                                               options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err:\n%s\n", [[err localizedDescription] UTF8String]); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"heilbronn_convex_k"] error:&err];
        id<MTLBuffer> bPts   = [dev newBufferWithLength:batch * n * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bScore = [dev newBufferWithLength:batch * sizeof(float) options:MTLResourceStorageModeShared];

        GpuCfg cfg{n, batch, steps, 20261225u + n * 1337u + domain * 99991u, domain, 80.0f, 35000.0f, 0.015f, 0.00004f};
        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bPts offset:0 atIndex:0];
        [enc setBuffer:bScore offset:0 atIndex:1];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

        const float* scores = (const float*)[bScore contents];
        const float* pts    = (const float*)[bPts contents];
        std::vector<uint32_t> order(batch);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

        printf("[Apple M5 Metal 4 GPU] Heilbronn %s n=%u | %u basins x %u steps in %.2fs\n",
               domain == 0 ? "CONVEX-REGION" : "UNIT-SQUARE", n, batch, steps, sec);
        for (int k = 0; k < 8; ++k) {
            printf("    #%2d: %.9f (gid=%u, mode=%u)\n", k + 1, scores[order[k]], order[k], order[k] % 5u);
        }

        uint32_t keep = std::min<uint32_t>(200u, batch);
        std::ofstream ofs(out_path);
        ofs << "{\n  \"domain\": " << domain << ",\n  \"n\": " << n << ",\n  \"basins\": [\n";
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
