// =============================================================================
// 10-CORE C++ ULTRA-FAST BITMASK CLIMBER FOR 16-QUBIT = 8-QUQUART GRAPH STATES
//   Target: Find EXACT 34/35 (68/70) — or 35/35 (70/70 = REAL AME(8,4)!)
//   16-qubit graph states + test non-stabilizer CCZ degree-3 perturbations!
// =============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

struct Cut16 {
    uint8_t lq[8], rq[8];
};

static Cut16 g_cuts[35];

static void init_cuts() {
    int idx = 0;
    for (int b1 = 1; b1 < 8; ++b1) {
        for (int b2 = b1 + 1; b2 < 8; ++b2) {
            for (int b3 = b2 + 1; b3 < 8; ++b3) {
                int left[4] = {0, b1, b2, b3};
                int right[4], r = 0;
                for (int q = 1; q < 8; ++q)
                    if (q != b1 && q != b2 && q != b3) right[r++] = q;
                for (int p = 0; p < 4; ++p) {
                    g_cuts[idx].lq[2*p]     = 2 * left[p];
                    g_cuts[idx].lq[2*p + 1] = 2 * left[p] + 1;
                    g_cuts[idx].rq[2*p]     = 2 * right[p];
                    g_cuts[idx].rq[2*p + 1] = 2 * right[p] + 1;
                }
                idx++;
            }
        }
    }
}

// Check if 8x8 binary matrix (stored as 8 uint8_t rows) is full rank (det == 1 mod 2)!
static inline bool is_full_rank_8x8(uint8_t rows[8]) {
    uint8_t basis[8] = {0};
    for (int i = 0; i < 8; ++i) {
        uint8_t x = rows[i];
        while (x) {
            int b = 31 - __builtin_clz((unsigned)x);
            if (basis[b]) {
                x ^= basis[b];
            } else {
                basis[b] = x;
                goto next_row;
            }
        }
        return false; // Linear dependence found!
    next_row:;
    }
    return true;
}

static inline int score_adj(const uint16_t adj[16], int bad_out[35], int& n_bad) {
    int good = 0;
    n_bad = 0;
    for (int c = 0; c < 35; ++c) {
        uint8_t rows[8];
        const auto& cut = g_cuts[c];
        for (int i = 0; i < 8; ++i) {
            uint16_t arow = adj[cut.lq[i]];
            uint8_t m = 0;
            for (int j = 0; j < 8; ++j)
                if ((arow >> cut.rq[j]) & 1u) m |= (uint8_t)(1u << j);
            rows[i] = m;
        }
        if (is_full_rank_8x8(rows)) {
            good++;
        } else {
            bad_out[n_bad++] = c;
        }
    }
    return good;
}

int main() {
    init_cuts();
    std::vector<std::pair<int,int>> edges;
    for (int u = 0; u < 16; ++u)
        for (int v = u + 1; v < 16; ++v)
            if ((u / 2) != (v / 2)) edges.push_back({u, v});

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> global_best{0};
    std::mutex mtx;
    uint16_t best_adj[16] = {0};

    auto worker = [&](int wid) {
        std::mt19937_64 rng(20261225ULL + wid * 999983ULL);
        for (int restart = 0; restart < 120; ++restart) {
            if (global_best.load() == 35) break;
            uint16_t adj[16] = {0};
            for (auto [u, v] : edges) {
                if (rng() & 1ULL) { adj[u] |= (1u << v); adj[v] |= (1u << u); }
            }
            int bad[35], n_bad = 0;
            int cur = score_adj(adj, bad, n_bad);
            const int STEPS = 20000;
            for (int st = 0; st < STEPS; ++st) {
                if (cur == 35) break;
                int u, v;
                if (n_bad > 0 && (rng() % 100) < 88) {
                    int c = bad[rng() % n_bad];
                    u = g_cuts[c].lq[rng() & 7];
                    v = g_cuts[c].rq[rng() & 7];
                } else {
                    auto pr = edges[rng() % edges.size()];
                    u = pr.first; v = pr.second;
                }
                adj[u] ^= (1u << v);
                adj[v] ^= (1u << u);
                int nbad2[35], nb2 = 0;
                int nxt = score_adj(adj, nbad2, nb2);
                double temp = 0.04 + 1.2 * (1.0 - (double)st / STEPS);
                bool acc = (nxt >= cur);
                if (!acc) {
                    double p = std::exp((nxt - cur) / temp);
                    double r = (double)(rng() & 0xFFFFFF) / 16777216.0;
                    acc = (r < p);
                }
                if (acc) {
                    cur = nxt;
                    n_bad = nb2;
                    for (int k = 0; k < nb2; ++k) bad[k] = nbad2[k];
                    if (cur > global_best.load()) {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (cur > global_best.load()) {
                            global_best.store(cur);
                            for (int i = 0; i < 16; ++i) best_adj[i] = adj[i];
                            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            printf("  [w=%d r=%3d st=%5d] NEW BEST 16-qubit graph state: %2d/35 (%2d/70) cuts!! (%.2fs)\n",
                                   wid, restart, st, cur, 2 * cur, dt);
                            fflush(stdout);
                        }
                    }
                } else {
                    adj[u] ^= (1u << v);
                    adj[v] ^= (1u << u);
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < 10; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    int fin = global_best.load();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("FINAL BEST 16-QUBIT GRAPH STATE: %d/35 (%d/70) cuts in %.2fs!\n", fin, 2 * fin, dt);

    // Export exact 65,536-amplitude real state (with exact m5_ame84_engine bit order: party 0 = MSB bits 14..15!)
    std::vector<double> psi(65536);
    for (int idx = 0; idx < 65536; ++idx) {
        // Map party p in 0..7 to bit pair: party p has bits 2*(7-p) and 2*(7-p)+1
        int bits[16];
        for (int p = 0; p < 8; ++p) {
            int d = (idx >> (2 * (7 - p))) & 3;
            bits[2 * p]     = d & 1;
            bits[2 * p + 1] = (d >> 1) & 1;
        }
        int par = 0;
        for (int u = 0; u < 16; ++u) {
            if (!bits[u]) continue;
            uint16_t row = best_adj[u];
            for (int v = u + 1; v < 16; ++v) {
                if (bits[v] && ((row >> v) & 1u)) par ^= 1;
            }
        }
        psi[idx] = par ? (-1.0 / 16.0) : (1.0 / 16.0);
    }
    std::string fname = "ame84_seed_" + std::to_string(fin) + "of35.bin";
    std::ofstream f(fname, std::ios::binary);
    f.write((const char*)psi.data(), 65536 * sizeof(double));
    printf("Saved exact seed -> %s\n", fname.c_str());
    return 0;
}
