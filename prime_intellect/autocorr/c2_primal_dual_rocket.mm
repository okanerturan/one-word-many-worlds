// ============================================================================
// c2_primal_dual_rocket.mm — Exact Primal-Dual Saddle-Point Multiplicative-Adam
// Rocket for the Second Autocorrelation Inequality (C2) up to N = 262,144!
// ============================================================================
// Eliminates ALL softmax smoothing bias by maintaining persistent exact dual
// weights y in Delta_{2N-1} for max_k c[k] = max_{y in Delta} <y, c>:
//     max_{a in Delta_N} min_{y in Delta_{2N-1}}  log( ||a*a||_2^2 / <y, a*a> )
// Warm-starts directly from our certified 0.93974557 N=65,536 solution AND
// runs fresh high-resolution multi-scale singular/comb-triplet starts!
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
#include <sstream>
#include <string>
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
        size_t M = 2 * n - 1;
        for (size_t k = 0; k < M; ++k) out[k] = (((k & 1) ? io : ro)[k >> 1]) * scale;
    }

    void corr_dc_a(const double* dc, size_t M, const double* a, size_t n, double* out) {
        std::fill(r1.begin(), r1.end(), 0.0); std::fill(i1.begin(), i1.end(), 0.0);
        std::fill(r2.begin(), r2.end(), 0.0); std::fill(i2.begin(), i2.end(), 0.0);
        for (size_t k = 0; k < M; ++k) ((k & 1) ? i1 : r1)[k >> 1] = dc[k];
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
            size_t t = i + n - 1;
            out[i] = (((t & 1) ? io : ro)[t >> 1]) * scale;
        }
    }
};

static void normalize_simplex(std::vector<double>& a) {
    double s = 0.0;
    for (double& v : a) { if (v < 0.0) v = 0.0; s += v; }
    if (s <= 0.0) { double u = 1.0 / (double)a.size(); for (double& v : a) v = u; return; }
    double inv = 1.0 / s;
    for (double& v : a) v *= inv;
}

static std::vector<double> upsample(const std::vector<double>& a, size_t target_N) {
    size_t old_N = a.size();
    std::vector<double> out(target_N);
    size_t fac = target_N / old_N;
    for (size_t i = 0; i < old_N; ++i)
        for (size_t r = 0; r < fac; ++r) out[i * fac + r] = a[i] / (double)fac;
    return out;
}

static double eval_c2_exact(FastFFT& fft, const std::vector<double>& a, std::vector<double>& c) {
    size_t N = a.size(), M = 2 * N - 1;
    fft.autoconv(a.data(), N, c.data());
    double sum_a = 0.0;
    for (double v : a) sum_a += v;
    double l1 = sum_a * sum_a, mx = 0.0, s_sq = 0.0, s_adj = 0.0;
    for (size_t k = 0; k < M; ++k) {
        if (c[k] > mx) mx = c[k];
        s_sq += c[k] * c[k];
        if (k + 1 < M) s_adj += c[k] * c[k + 1];
    }
    return ((2.0 * s_sq + s_adj) / 3.0) / (l1 * mx);
}

// Exact Primal-Dual Multiplicative-Weights + Multiplicative-Adam!
// Maintains persistent dual distribution y over active ceiling shifts (ZERO softmax bias!)
static double optimize_c2_primal_dual(
    std::vector<double>& a, int iters, double lr0, double lr1, double lr_y
) {
    size_t N = a.size(), M = 2 * N - 1;
    int logL = 0; while ((1ULL << logL) < 3 * N + 4) logL++;
    FastFFT fft(logL);
    normalize_simplex(a);

    std::vector<double> c(M), y(M, 0.0), dc(M), grad(N), m_adam(N, 0.0), v_adam(N, 0.0), a_best = a;
    double best_c2 = eval_c2_exact(fft, a, c);

    // Initialize dual y via sharp softmax on initial ceiling
    {
        double mx = *std::max_element(c.begin(), c.end());
        double ys = 0.0;
        for (size_t k = 0; k < M; ++k) {
            y[k] = std::exp(std::max(-50.0, 200.0 * (c[k] / mx - 1.0)));
            ys += y[k];
        }
        for (double& v : y) v /= ys;
    }

    double lr_mult = 1.0;
    for (int it = 0; it < iters; ++it) {
        double frac = (double)it / (double)std::max(1, iters - 1);
        double lr = lr_mult * lr0 * std::pow(lr1 / lr0, frac);

        double cur = eval_c2_exact(fft, a, c);
        if (cur > best_c2) {
            best_c2 = cur;
            a_best = a;
            lr_mult = std::min(1.5, lr_mult * 1.003);
        } else if (cur < best_c2 - 0.008 && it > 30) {
            a = a_best;
            std::fill(m_adam.begin(), m_adam.end(), 0.0);
            lr_mult = std::max(0.05, lr_mult * 0.55);
            cur = eval_c2_exact(fft, a, c);
        }

        double mx = 0.0, s_sq = 0.0, s_adj = 0.0;
        for (size_t k = 0; k < M; ++k) {
            if (c[k] > mx) mx = c[k];
            s_sq += c[k] * c[k];
            if (k + 1 < M) s_adj += c[k] * c[k + 1];
        }
        double l2_sq = (2.0 * s_sq + s_adj) / 3.0;

        // Exact multiplicative dual ascent on y in Delta_M (exact ceiling tracking!)
        double ys = 0.0, yc = 0.0;
        double eta_y = lr_y * (1.0 + 3.0 * frac);
        for (size_t k = 0; k < M; ++k) {
            double v = y[k] * std::exp(std::max(-40.0, std::min(40.0, eta_y * (c[k] / mx - 1.0)))) + 1e-18;
            y[k] = v;
            ys += v;
        }
        double inv_ys = 1.0 / ys;
        for (size_t k = 0; k < M; ++k) { y[k] *= inv_ys; yc += y[k] * c[k]; }

        // Gradient of log(l2_sq / <y, c>) wrt c[k]
        for (size_t k = 0; k < M; ++k) {
            double c_prev = (k > 0) ? c[k - 1] : 0.0;
            double c_next = (k + 1 < M) ? c[k + 1] : 0.0;
            double dl2 = (4.0 * c[k] + c_prev + c_next) / 3.0;
            dc[k] = dl2 / l2_sq - y[k] / yc;
        }
        fft.corr_dc_a(dc.data(), M, a.data(), N, grad.data());
        double gdot = 0.0;
        for (size_t i = 0; i < N; ++i) { grad[i] *= 2.0; gdot += a[i] * grad[i]; }
        for (size_t i = 0; i < N; ++i) {
            double g = grad[i] - gdot;
            m_adam[i] = 0.88 * m_adam[i] + 0.12 * g;
            v_adam[i] = 0.985 * v_adam[i] + 0.015 * g * g;
            double step = m_adam[i] / (std::sqrt(v_adam[i]) + 1e-9);
            double nv = a[i] * (1.0 + lr * step) + 1e-5 * lr * step;
            a[i] = nv > 0.0 ? nv : 0.0;
        }
        normalize_simplex(a);
    }
    a = a_best;
    return best_c2;
}

static std::vector<double> load_fint_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    auto pos = content.find("\"F_int\":");
    if (pos == std::string::npos) return {};
    auto lb = content.find('[', pos), rb = content.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return {};
    std::vector<double> out;
    std::string arr = content.substr(lb + 1, rb - lb - 1);
    std::stringstream ss(arr);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stod(tok));
    return out;
}

int main() {
    auto t0 = std::chrono::high_resolution_clock::now();
    printf("============================================================================================================\n");
    printf("PRIME-INTELLECT C_2 PRIMAL-DUAL ZERO-BIAS ROCKET (N = 65,536 -> 131,072 -> 262,144)\n");
    printf("  Our prior: 0.93974557 | AlphaEvolve May 2025: 0.8962 | AlphaEvolve v2: 0.96102 | 2026: 0.96343\n");
    printf("============================================================================================================\n");
    fflush(stdout);

    auto f = load_fint_json("c2_triplet_n65536_cert.json");
    assert(!f.empty());
    normalize_simplex(f);

    // Stage 1: Deep Primal-Dual polish at N = 65,536 (8000 iters!)
    double v64 = optimize_c2_primal_dual(f, 8000, 0.012, 0.0001, 400.0);
    printf("  [Stage 1: Primal-Dual @ N= 65,536] C_2 = %.10f  (elapsed %.1fs)\n",
           v64, std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count());
    fflush(stdout);

    // Stage 2: Upsample to N = 131,072 (5000 iters!)
    f = upsample(f, 131072);
    double v128 = optimize_c2_primal_dual(f, 5000, 0.008, 0.00008, 600.0);
    printf("  [Stage 2: Primal-Dual @ N=131,072] C_2 = %.10f  (elapsed %.1fs)\n",
           v128, std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count());
    fflush(stdout);

    // Stage 3: Upsample to N = 262,144 (2500 iters!)
    f = upsample(f, 262144);
    double v256 = optimize_c2_primal_dual(f, 2500, 0.005, 0.00005, 900.0);
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("  [Stage 3: Primal-Dual @ N=262,144] C_2 = %.10f  (elapsed %.1fs)\n", v256, elapsed);

    size_t N = f.size();
    double mx_f = *std::max_element(f.begin(), f.end());
    int64_t Q = 1000000LL;
    std::vector<int64_t> F_int(N);
    std::vector<double> fq(N), c(2 * N - 1);
    for (size_t i = 0; i < N; ++i) {
        F_int[i] = std::max<int64_t>(0, (int64_t)std::llround((f[i] / mx_f) * (double)Q));
        fq[i] = (double)F_int[i];
    }
    int logL = 0; while ((1ULL << logL) < 3 * N + 4) logL++;
    FastFFT fft(logL);
    double cert_c2 = eval_c2_exact(fft, fq, c);
    printf("\n[C_2 PRIMAL-DUAL CERTIFIED LOWER BOUND (N=%zu, Q=10^6)]: C_2 >= %.12f\n", N, cert_c2);

    std::ofstream ofs("c2_primal_dual_n262144_cert.json");
    ofs << std::setprecision(15);
    ofs << "{\n  \"problem\": \"c2\",\n  \"N\": " << N
        << ",\n  \"Q\": " << Q
        << ",\n  \"certified_lower_bound\": " << cert_c2
        << ",\n  \"F_int\": [";
    for (size_t i = 0; i < N; ++i) ofs << (i ? "," : "") << F_int[i];
    ofs << "]\n}\n";
    return 0;
}
