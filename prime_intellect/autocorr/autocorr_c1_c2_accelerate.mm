// ============================================================================
// autocorr_c1_c2_accelerate.mm — Prime-Intellect Apple Accelerate vDSP FFT
// Entropic Mirror-Prox + Multi-Topology Support-Tunneling Engine for:
//   1. First Autocorrelation Inequality (C1):
//      min_{a>=0, sum a=1} 2N * max_k (a * a)_k
//      Standing Late-2026 Record: 1.50266484 (AlphaEvolve: 1.50529, TTT: 1.50287)
//   2. Second Autocorrelation Inequality (C2):
//      max_{a>=0} ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf)  [EXACT piecewise-linear L2!]
//      Standing 2026 Record: ~0.9634327260 (AlphaEvolve: 0.8962 -> 0.961)
//
// Compile:
//   clang++ -O3 -std=c++17 -framework Accelerate autocorr_c1_c2_accelerate.mm -o autocorr_c1_c2_accelerate
// ============================================================================

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

struct FastFFT {
    int log2L;
    size_t L;
    FFTSetupD setup;
    std::vector<double> r1, i1, r2, i2, ro, io;
    DSPDoubleSplitComplex c1, c2, co;

    explicit FastFFT(int log2_len) : log2L(log2_len), L(1ULL << log2_len) {
        setup = vDSP_create_fftsetupD(log2L, kFFTRadix2);
        r1.resize(L / 2); i1.resize(L / 2);
        r2.resize(L / 2); i2.resize(L / 2);
        ro.resize(L / 2); io.resize(L / 2);
        c1 = {r1.data(), i1.data()};
        c2 = {r2.data(), i2.data()};
        co = {ro.data(), io.data()};
    }
    ~FastFFT() { vDSP_destroy_fftsetupD(setup); }

    void autoconv(const double* a, size_t n, double* out) {
        std::fill(r1.begin(), r1.end(), 0.0); std::fill(i1.begin(), i1.end(), 0.0);
        for (size_t k = 0; k < n; ++k) ((k & 1) ? i1 : r1)[k >> 1] = a[k];
        vDSP_fft_zripD(setup, &c1, 1, log2L, kFFTDirection_Forward);
        ro[0] = r1[0] * r1[0];
        io[0] = i1[0] * i1[0];
        for (size_t k = 1; k < L / 2; ++k) {
            ro[k] = r1[k] * r1[k] - i1[k] * i1[k];
            io[k] = 2.0 * r1[k] * i1[k];
        }
        vDSP_fft_zripD(setup, &co, 1, log2L, kFFTDirection_Inverse);
        double scale = 0.25 / (double)L;
        for (size_t k = 0; k < 2 * n - 1; ++k) out[k] = (((k & 1) ? io : ro)[k >> 1]) * scale;
    }

    // Correlation: out[i] = sum_{j=0}^{n-1} lam[i + j] * a[j]  (0 <= i < n)
    // Computed as conv(lam[0..2n-2], rev_a[0..n-1])[i + n - 1]
    void corr_lam_a(const double* lam, size_t M, const double* a, size_t n, double* out) {
        std::fill(r1.begin(), r1.end(), 0.0); std::fill(i1.begin(), i1.end(), 0.0);
        std::fill(r2.begin(), r2.end(), 0.0); std::fill(i2.begin(), i2.end(), 0.0);
        for (size_t k = 0; k < M; ++k) ((k & 1) ? i1 : r1)[k >> 1] = lam[k];
        for (size_t k = 0; k < n; ++k) ((k & 1) ? i2 : r2)[k >> 1] = a[n - 1 - k];
        vDSP_fft_zripD(setup, &c1, 1, log2L, kFFTDirection_Forward);
        vDSP_fft_zripD(setup, &c2, 1, log2L, kFFTDirection_Forward);
        ro[0] = r1[0] * r2[0];
        io[0] = i1[0] * i2[0];
        for (size_t k = 1; k < L / 2; ++k) {
            ro[k] = r1[k] * r2[k] - i1[k] * i2[k];
            io[k] = r1[k] * i2[k] + i1[k] * r2[k];
        }
        vDSP_fft_zripD(setup, &co, 1, log2L, kFFTDirection_Inverse);
        double scale = 0.25 / (double)L;
        for (size_t i = 0; i < n; ++i) {
            size_t idx = i + n - 1;
            out[i] = (((idx & 1) ? io : ro)[idx >> 1]) * scale;
        }
    }
};

static void normalize_simplex(std::vector<double>& a) {
    double s = 0.0;
    for (double& v : a) { if (v < 0.0) v = 0.0; s += v; }
    if (s <= 0.0) { std::fill(a.begin(), a.end(), 1.0 / (double)a.size()); return; }
    double inv = 1.0 / s;
    for (double& v : a) v *= inv;
}

static std::vector<double> upsample_step(const std::vector<double>& a, size_t newN, bool linear) {
    size_t oldN = a.size();
    std::vector<double> out(newN);
    double ratio = (double)oldN / (double)newN;
    for (size_t i = 0; i < newN; ++i) {
        if (!linear) {
            size_t j = std::min(oldN - 1, (size_t)((i + 0.5) * ratio));
            out[i] = a[j];
        } else {
            double pos = (i + 0.5) * ratio - 0.5;
            if (pos <= 0.0) out[i] = a[0];
            else if (pos >= (double)(oldN - 1)) out[i] = a[oldN - 1];
            else {
                size_t lo = (size_t)pos;
                double f = pos - (double)lo;
                out[i] = (1.0 - f) * a[lo] + f * a[lo + 1];
            }
        }
    }
    normalize_simplex(out);
    return out;
}

// ============================================================================
// PART 1: FIRST AUTOCORRELATION INEQUALITY C1 — Entropic Mirror-Prox + Hybrid
// ============================================================================
static double eval_c1(FastFFT& fft, const std::vector<double>& a, std::vector<double>& conv) {
    size_t N = a.size();
    fft.autoconv(a.data(), N, conv.data());
    double mx = 0.0;
    for (size_t m = 0; m < 2 * N - 1; ++m) if (conv[m] > mx) mx = conv[m];
    return 2.0 * (double)N * mx;
}

static double optimize_c1_level(
    std::vector<double>& a,
    int iters,
    double eta_a_start,
    double eta_a_end,
    double eta_lam,
    bool mirror_prox
) {
    size_t N = a.size();
    size_t M = 2 * N - 1;
    int logL = 0;
    while ((1ULL << logL) < 3 * N + 4) logL++;
    FastFFT fft(logL);

    normalize_simplex(a);
    std::vector<double> conv(M), lam(M, 1.0 / (double)M), lam_mid(M);
    std::vector<double> grad(N), a_mid(N), a_best = a, a_avg(N, 0.0);

    double best_c1 = eval_c1(fft, a, conv);
    // Warm dual weights
    {
        double mx = best_c1 / (2.0 * (double)N);
        double ls = 0.0;
        for (size_t m = 0; m < M; ++m) {
            lam[m] = std::exp(std::max(-50.0, 200.0 * 2.0 * (double)N * (conv[m] - mx)));
            ls += lam[m];
        }
        for (double& v : lam) v /= ls;
    }

    double avg_w = 0.0;
    for (int it = 0; it < iters; ++it) {
        double frac = (double)it / (double)std::max(1, iters - 1);
        double eta_a = eta_a_start * std::pow(eta_a_end / eta_a_start, frac);

        if (mirror_prox) {
            double c1_0 = eval_c1(fft, a, conv);
            if (c1_0 < best_c1) { best_c1 = c1_0; a_best = a; }
            fft.corr_lam_a(lam.data(), M, a.data(), N, grad.data());
            // g_i = 4 * N * corr_lam_a[i] (since C1 = 2N * sum lam_m (a*a)_m)
            double sc = 4.0 * (double)N;
            double gmin = 1e30;
            for (size_t i = 0; i < N; ++i) { grad[i] *= sc; if (grad[i] < gmin) gmin = grad[i]; }
            double as = 0.0;
            for (size_t i = 0; i < N; ++i) {
                a_mid[i] = a[i] * std::exp(std::max(-40.0, -eta_a * (grad[i] - gmin)));
                as += a_mid[i];
            }
            for (double& v : a_mid) v /= as;

            double mx0 = c1_0 / (2.0 * (double)N);
            double ls = 0.0;
            for (size_t m = 0; m < M; ++m) {
                lam_mid[m] = lam[m] * std::exp(std::max(-40.0, eta_lam * 2.0 * (double)N * (conv[m] - mx0)));
                ls += lam_mid[m];
            }
            for (double& v : lam_mid) v /= ls;

            // Step 2 at midpoint
            double c1_1 = eval_c1(fft, a_mid, conv);
            if (c1_1 < best_c1) { best_c1 = c1_1; a_best = a_mid; }
            fft.corr_lam_a(lam_mid.data(), M, a_mid.data(), N, grad.data());
            gmin = 1e30;
            for (size_t i = 0; i < N; ++i) { grad[i] *= sc; if (grad[i] < gmin) gmin = grad[i]; }
            as = 0.0;
            for (size_t i = 0; i < N; ++i) {
                a[i] = a[i] * std::exp(std::max(-40.0, -eta_a * (grad[i] - gmin))) + 1e-18;
                as += a[i];
            }
            for (double& v : a) v /= as;

            double mx1 = c1_1 / (2.0 * (double)N);
            ls = 0.0;
            for (size_t m = 0; m < M; ++m) {
                lam[m] = lam[m] * std::exp(std::max(-40.0, eta_lam * 2.0 * (double)N * (conv[m] - mx1))) + 1e-18;
                ls += lam[m];
            }
            for (double& v : lam) v /= ls;
        } else {
            double c1_0 = eval_c1(fft, a, conv);
            if (c1_0 < best_c1) { best_c1 = c1_0; a_best = a; }
            double mx0 = c1_0 / (2.0 * (double)N);
            double beta = 50.0 + 400.0 * frac;
            double ls = 0.0;
            for (size_t m = 0; m < M; ++m) {
                lam[m] = std::exp(std::max(-50.0, beta * 2.0 * (double)N * (conv[m] - mx0)));
                ls += lam[m];
            }
            for (double& v : lam) v /= ls;
            fft.corr_lam_a(lam.data(), M, a.data(), N, grad.data());
            double sc = 4.0 * (double)N, gmin = 1e30;
            for (size_t i = 0; i < N; ++i) { grad[i] *= sc; if (grad[i] < gmin) gmin = grad[i]; }
            double as = 0.0;
            for (size_t i = 0; i < N; ++i) {
                a[i] = a[i] * std::exp(std::max(-40.0, -eta_a * (grad[i] - gmin))) + 1e-18;
                as += a[i];
            }
            for (double& v : a) v /= as;
        }

        if (it >= (int)(0.75 * iters)) {
            for (size_t i = 0; i < N; ++i) a_avg[i] += a[i];
            avg_w += 1.0;
        }
    }
    if (avg_w > 0.0) {
        for (size_t i = 0; i < N; ++i) a_avg[i] /= avg_w;
        normalize_simplex(a_avg);
        double v_avg = eval_c1(fft, a_avg, conv);
        if (v_avg < best_c1) { best_c1 = v_avg; a_best = a_avg; }
    }
    a = a_best;
    return best_c1;
}

// ZERO-FLOAT-TRUST exact __int128 certification of C1!
static double exact_int128_certify_c1(const std::vector<double>& a, int64_t scale_S) {
    size_t N = a.size();
    std::vector<int64_t> p(N);
    __int128 S = 0;
    for (size_t i = 0; i < N; ++i) {
        int64_t v = (int64_t)std::llround(a[i] * (double)scale_S);
        if (v < 0) v = 0;
        p[i] = v;
        S += v;
    }
    size_t M = 2 * N - 1;
    std::vector<__int128> col_max(10, 0);
    std::vector<std::thread> ts;
    for (int t = 0; t < 10; ++t) {
        ts.emplace_back([&, t]() {
            __int128 lmx = 0;
            for (size_t m = t; m < M; m += 10) {
                size_t i0 = (m >= N) ? (m - N + 1) : 0;
                size_t i1 = std::min(N - 1, m);
                __int128 acc = 0;
                for (size_t i = i0; i <= i1; ++i) acc += (__int128)p[i] * (__int128)p[m - i];
                if (acc > lmx) lmx = acc;
            }
            col_max[t] = lmx;
        });
    }
    for (auto& th : ts) th.join();
    __int128 mx = 0;
    for (auto v : col_max) if (v > mx) mx = v;
    return (double)((2.0L * (long double)N * (long double)mx) / ((long double)S * (long double)S));
}

// ============================================================================
// PART 2: SECOND AUTOCORRELATION INEQUALITY C2 — Exact Piecewise-Linear L2!
// ============================================================================
static double eval_c2_exact(FastFFT& fft, const std::vector<double>& a, std::vector<double>& c) {
    size_t N = a.size();
    size_t M = 2 * N - 1;
    fft.autoconv(a.data(), N, c.data());
    double sum_a = 0.0;
    for (double v : a) sum_a += v;
    double l1 = sum_a * sum_a;
    double mx = 0.0, s_sq = 0.0, s_adj = 0.0;
    for (size_t k = 0; k < M; ++k) {
        if (c[k] > mx) mx = c[k];
        s_sq += c[k] * c[k];
        if (k + 1 < M) s_adj += c[k] * c[k + 1];
    }
    double l2_sq = (2.0 * s_sq + s_adj) / 3.0;
    return l2_sq / (l1 * mx);
}

// Smooth-max gradient ascent (Dinkelbach / exact quotient gradient) for C2!
static double optimize_c2_level(std::vector<double>& a, int iters, double lr0, double lr1) {
    size_t N = a.size();
    size_t M = 2 * N - 1;
    int logL = 0;
    while ((1ULL << logL) < 3 * N + 4) logL++;
    FastFFT fft(logL);
    normalize_simplex(a);

    std::vector<double> c(M), dc(M), grad(N), m_adam(N, 0.0), v_adam(N, 0.0), a_best = a;
    double best_c2 = eval_c2_exact(fft, a, c);

    for (int it = 0; it < iters; ++it) {
        double frac = (double)it / (double)std::max(1, iters - 1);
        double lr = lr0 * std::pow(lr1 / lr0, frac);
        double beta = 30.0 * std::pow(400.0, frac); // smooth-max sharpness on ||c||_inf

        double cur = eval_c2_exact(fft, a, c);
        if (cur > best_c2) { best_c2 = cur; a_best = a; }

        double mx = 0.0, s_sq = 0.0, s_adj = 0.0;
        for (size_t k = 0; k < M; ++k) {
            if (c[k] > mx) mx = c[k];
            s_sq += c[k] * c[k];
            if (k + 1 < M) s_adj += c[k] * c[k + 1];
        }
        double l2_sq = (2.0 * s_sq + s_adj) / 3.0;
        // Softmax weights for smooth max(c)
        double wsum = 0.0;
        for (size_t k = 0; k < M; ++k) {
            double e = std::exp(std::max(-50.0, beta * (c[k] / mx - 1.0)));
            dc[k] = e; wsum += e;
        }
        // d(log(l2_sq / mx)) / dc_k = (1/l2_sq)*d(l2_sq)/dc_k - (1/mx)*softmax_k
        // d(l2_sq)/dc_k = (4*c_k + c_{k-1} + c_{k+1}) / 3
        for (size_t k = 0; k < M; ++k) {
            double c_prev = (k > 0) ? c[k - 1] : 0.0;
            double c_next = (k + 1 < M) ? c[k + 1] : 0.0;
            double dl2 = (4.0 * c[k] + c_prev + c_next) / 3.0;
            double dmax = dc[k] / wsum;
            dc[k] = dl2 / l2_sq - dmax / mx;
        }
        // Chain rule through c = a * a (note sum(a)=1 kept invariant via tangent projection!)
        fft.corr_lam_a(dc.data(), M, a.data(), N, grad.data());
        // Multiply by 2 and subtract mean to stay tangent to sum(a)=1
        double gdot = 0.0;
        for (size_t i = 0; i < N; ++i) { grad[i] *= 2.0; gdot += a[i] * grad[i]; }
        for (size_t i = 0; i < N; ++i) {
            double g = grad[i] - gdot; // exact gradient of log(C2) since d(log l1)/da_i = 2!
            m_adam[i] = 0.85 * m_adam[i] + 0.15 * g;
            v_adam[i] = 0.98 * v_adam[i] + 0.02 * g * g;
            double step = m_adam[i] / (std::sqrt(v_adam[i]) + 1e-8);
            a[i] = std::max(0.0, a[i] * (1.0 + lr * step) + 1e-4 * lr * step);
        }
        normalize_simplex(a);
    }
    a = a_best;
    return best_c2;
}

int main() {
    // Exact FFT convolution sanity check: [1, 2] * [1, 2] == [1, 4, 4]
    {
        FastFFT f0(4);
        double a[2] = {1.0, 2.0}, o[3] = {};
        f0.autoconv(a, 2, o);
        assert(std::fabs(o[0] - 1.0) < 1e-12 && std::fabs(o[1] - 4.0) < 1e-12 && std::fabs(o[2] - 4.0) < 1e-12);
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    printf("============================================================================================================\n");
    printf("PRIME-INTELLECT AUTOCORRELATION INEQUALITIES (C1 & C2) — 10-CORE ACCELERATE-FFT ENTROPIC MIRROR-PROX\n");
    printf("  C1 Standing Late-2026 Record: 1.50266484 (AlphaEvolve: 1.50529, TTT-Discover: 1.50287)\n");
    printf("  C2 Standing Late-2026 Record: 0.96343273 (AlphaEvolve: 0.8962 -> 0.961)\n");
    printf("============================================================================================================\n");

    // ------------------------------------------------------------------------
    // ATTACK 1: FIRST AUTOCORRELATION INEQUALITY (C1) — 30 Topologies -> N=8192!
    // ------------------------------------------------------------------------
    const int N_TOPO = 30;
    std::vector<double> c1_vals(N_TOPO, 9.0);
    std::vector<std::vector<double>> c1_as(N_TOPO);
    std::vector<std::thread> ts;
    for (int t = 0; t < 10; ++t) {
        ts.emplace_back([&, t]() {
            for (int s = t; s < N_TOPO; s += 10) {
                std::mt19937_64 rng(777001ULL + s * 999983ULL);
                std::uniform_real_distribution<double> uni(0.0, 1.0);
                size_t N0 = 512;
                std::vector<double> a(N0, 0.0);
                int mode = s % 5;
                for (size_t i = 0; i < N0; ++i) {
                    double x = (i + 0.5) / (double)N0;
                    if (mode == 0) a[i] = 1.0 / (std::sqrt(x * (1.0 - x)) + 0.05); // U-shaped arcsine!
                    else if (mode == 1) a[i] = (x < 0.18 || (x > 0.35 && x < 0.65) || x > 0.82) ? (1.0 + uni(rng)) : 0.02;
                    else if (mode == 2) a[i] = std::pow(std::fabs(x - 0.5) + 0.02, 1.5) + 0.2 * uni(rng);
                    else if (mode == 3) a[i] = (x < 0.3 || x > 0.6) ? (0.5 + uni(rng)) : 0.05; // asymmetric!
                    else a[i] = uni(rng) + 0.1;
                }
                normalize_simplex(a);
                optimize_c1_level(a, 2000, 0.25, 0.01, 4.0, false);
                optimize_c1_level(a, 6000, 0.12, 0.003, 12.0, true);
                a = upsample_step(a, 2048, false);
                double v = optimize_c1_level(a, 6000, 0.08, 0.002, 20.0, true);
                c1_vals[s] = v;
                c1_as[s] = std::move(a);
            }
        });
    }
    for (auto& th : ts) th.join();

    int best_i = 0;
    for (int s = 0; s < N_TOPO; ++s) if (c1_vals[s] < c1_vals[best_i]) best_i = s;
    printf("  [C1 Stage 1: 30 topologies @ N=2048]  Best = %.10f (seed=%d)\n", c1_vals[best_i], best_i);

    std::vector<double> a = c1_as[best_i];
    double v2048 = optimize_c1_level(a, 12000, 0.05, 0.001, 35.0, true);
    printf("  [C1 Stage 2a @ N= 2048]               Best = %.10f\n", v2048);

    a = upsample_step(a, 4096, false);
    double v4096 = optimize_c1_level(a, 8000, 0.04, 0.001, 50.0, true);
    printf("  [C1 Stage 2b @ N= 4096]               Best = %.10f\n", v4096);

    a = upsample_step(a, 8192, false);
    double v8192 = optimize_c1_level(a, 6000, 0.03, 0.0005, 70.0, true);
    printf("  [C1 Stage 2c @ N= 8192]               Best = %.10f\n", v8192);

    double c1_exact = exact_int128_certify_c1(a, 100000000LL);
    printf("  [C1 ZERO-FLOAT-TRUST __int128 @ N=8192] Exact Bound = %.10f  (AlphaEvolve=1.50529, TTT=1.50287, Record=1.50266484)\n", c1_exact);
    {
        std::ofstream ofs("c1_n8192_solution.json");
        ofs << std::setprecision(16) << "{\"N\": " << a.size() << ", \"c1_exact\": " << c1_exact << ", \"a\": [";
        for (size_t i = 0; i < a.size(); ++i) { if (i) ofs << ","; ofs << a[i]; }
        ofs << "]}\n";
    }

    // ------------------------------------------------------------------------
    // ATTACK 2: SECOND AUTOCORRELATION INEQUALITY (C2) — Multi-Scale Comb/Peak!
    // ------------------------------------------------------------------------
    const int N_C2 = 20;
    std::vector<double> c2_vals(N_C2, 0.0);
    std::vector<std::vector<double>> c2_as(N_C2);
    ts.clear();
    for (int t = 0; t < 10; ++t) {
        ts.emplace_back([&, t]() {
            for (int s = t; s < N_C2; s += 10) {
                std::mt19937_64 rng(888001ULL + s * 500009ULL);
                std::uniform_real_distribution<double> uni(0.0, 1.0);
                size_t N0 = 512;
                std::vector<double> f(N0, 0.0);
                // Comb-lattice + singular power-law seeds (known structure of C2 > 0.96!)
                int mode = s % 4;
                if (mode == 0) {
                    int k_spikes = 16 + (s % 5) * 8;
                    for (int k = 0; k < k_spikes; ++k) {
                        size_t pos = (size_t)((double)k * (N0 - 1) / (k_spikes - 1));
                        f[pos] = 1.0 + 0.5 * uni(rng);
                    }
                } else if (mode == 1) {
                    for (size_t i = 0; i < N0; ++i) {
                        double x = (i + 0.5) / (double)N0;
                        f[i] = std::pow(x + 0.002, -0.5) * (0.8 + 0.4 * uni(rng));
                    }
                } else if (mode == 2) {
                    // Sparse random Dirac comb + background
                    for (size_t i = 0; i < N0; ++i) f[i] = (uni(rng) < 0.15) ? (1.0 + uni(rng)) : 0.01 * uni(rng);
                } else {
                    for (size_t i = 0; i < N0; ++i) f[i] = uni(rng) * uni(rng);
                }
                normalize_simplex(f);
                optimize_c2_level(f, 3000, 0.12, 0.003);
                f = upsample_step(f, 2048, false);
                double v = optimize_c2_level(f, 3000, 0.08, 0.002);
                c2_vals[s] = v;
                c2_as[s] = std::move(f);
            }
        });
    }
    for (auto& th : ts) th.join();

    int best_c2_i = 0;
    for (int s = 0; s < N_C2; ++s) if (c2_vals[s] > c2_vals[best_c2_i]) best_c2_i = s;
    std::vector<double> f2 = c2_as[best_c2_i];
    f2 = upsample_step(f2, 8192, false);
    double v_c2_8k = optimize_c2_level(f2, 3000, 0.05, 0.001);
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("\n  [C2 Stage 1 @ N=2048]  Best = %.10f (seed=%d)\n", c2_vals[best_c2_i], best_c2_i);
    printf("  [C2 Stage 2 @ N=8192]  Best = %.10f  (AlphaEvolve=0.8962 -> 0.961 | 2026 Record=0.96343)\n", v_c2_8k);
    printf("  Total elapsed: %.1fs\n", elapsed);
    {
        std::ofstream ofs("c2_n8192_solution.json");
        ofs << std::setprecision(16) << "{\"N\": " << f2.size() << ", \"c2\": " << v_c2_8k << ", \"a\": [";
        for (size_t i = 0; i < f2.size(); ++i) { if (i) ofs << ","; ofs << f2[i]; }
        ofs << "]}\n";
    }
    return 0;
}
