/*
 * PROJECT QUANTUM-FORGE — 10-CORE BIT-PACKED C++20 QUANTUM LDPC SUPER-ENGINE
 * ===========================================================================
 * Hunts the Dec 2026 Weight-6 (and Weight-5/6, plus bonus Weight-8) qLDPC Pareto
 * frontier across FIVE unified algebraic families up to n = 432 qubits (Bits512):
 *
 *   [F1] EXHAUSTIVE CYCLIC & TWISTED-TORUS WEIGHT-6 2BGA (C_ell, ell = 30..180 -> n = 60..360)
 *        + Asymmetric (2+4) weight-6 2BGA (ord(a1) >= 10, |B| = 4 -> check weight = 6!)
 *   [F2] NON-ABELIAN WEIGHT-6 2BGA (100+ verified non-abelian groups, ell = 24..180, lowered k_min >= 6!)
 *   [F3] COSET LIFTED PRODUCT (CLP) CODES FROM NON-NORMAL SUBGROUPS H <= G (n = 72..360!)
 *        Including BOTH untwisted AND diagonal-twisted non-normal subgroups inside
 *        S_4, A_4, S_5, A_5, GL(2,3), SL(2,3), PSL(2,7), PGL(2,7), A_6, PSL(2,8),
 *        AGL(1,8), AGL(1,9), F_21, Dic_m, D_m direct-producted with C_r!
 *   [F4] QUASI-CYCLIC & NON-ABELIAN LIFTED PRODUCT CODES OF CHECK WEIGHT <= 6:
 *        - 2x2 x 1x1 (w=6, n = 4*ell)
 *        - 3x3 x 1x1 (w=6, n = 6*ell)
 *        - 2x3 x 1x1 (w_X=6, w_Z=5 — STRICTLY SPARSER THAN GROSS CODE! n = 5*ell)
 *   [F5] BONUS WEIGHT-8 NON-ABELIAN 2BGA (n = 96..192) targeting late-2026 [[144, 16, 12]] (Q=16.0)
 *
 * Outputs exact sparse parity-check matrices (HX_rows, HZ_rows), algebraic parameters,
 * check-weight distributions, same-type 4-cycle counts (girth metric), and deep-ISD
 * upper bounds to `qldpc_super_champions.json` for exact HiGHS MILP certification!
 *
 * Compile:
 *   clang++ -O3 -std=c++20 -march=native -pthread qldpc_super_forge.mm -o qldpc_super_forge
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

// 512-bit packed F_2 vector = ONE 64-byte L1 cache line on Apple Silicon M5!
struct alignas(64) Bits {
    uint64_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    inline void clear() {
        for (int i = 0; i < 8; ++i) w[i] = 0;
    }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline bool get(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void flip(int i) { w[i >> 6] ^= (1ULL << (i & 63)); }
    inline void xor_with(const Bits& o) {
        for (int i = 0; i < 8; ++i) w[i] ^= o.w[i];
    }
    inline bool any() const {
        return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0;
    }
    inline int popcount() const {
        int s = 0;
        for (int i = 0; i < 8; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline int and_popcount(const Bits& o) const {
        int s = 0;
        for (int i = 0; i < 8; ++i) s += __builtin_popcountll(w[i] & o.w[i]);
        return s;
    }
    inline int dot(const Bits& o) const {
        uint64_t x = 0;
        for (int i = 0; i < 8; ++i) x ^= (w[i] & o.w[i]);
        return __builtin_parityll(x);
    }
};

struct FiniteGroup {
    std::string name;
    int ord;
    bool abelian;
    std::vector<int> mul;
    std::vector<int> inv;

    inline int m(int a, int b) const { return mul[a * ord + b]; }

    void finalize_and_verify() {
        inv.assign(ord, -1);
        abelian = true;
        for (int a = 0; a < ord; ++a) {
            assert(m(0, a) == a && m(a, 0) == a);
            for (int b = 0; b < ord; ++b) {
                if (m(a, b) == 0) inv[a] = b;
                if (m(a, b) != m(b, a)) abelian = false;
            }
            assert(inv[a] >= 0 && m(inv[a], a) == 0);
        }
        std::mt19937 rng(4242 + ord);
        for (int t = 0; t < 4000; ++t) {
            int a = rng() % ord, b = rng() % ord, c = rng() % ord;
            assert(m(m(a, b), c) == m(a, m(b, c)));
        }
    }

    int elem_order(int g) const {
        int cur = g, o = 1;
        while (cur != 0) { cur = m(cur, g); o++; }
        return o;
    }
};

static FiniteGroup make_cyclic(int n) {
    FiniteGroup G{"C" + std::to_string(n), n, true, std::vector<int>(n * n), {}};
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) G.mul[a * n + b] = (a + b) % n;
    G.finalize_and_verify();
    return G;
}

static FiniteGroup make_direct_product(const FiniteGroup& A, const FiniteGroup& B) {
    int ord = A.ord * B.ord;
    FiniteGroup G{A.name + "x" + B.name, ord, true, std::vector<int>(ord * ord), {}};
    for (int a1 = 0; a1 < A.ord; ++a1)
        for (int b1 = 0; b1 < B.ord; ++b1) {
            int x = a1 * B.ord + b1;
            for (int a2 = 0; a2 < A.ord; ++a2)
                for (int b2 = 0; b2 < B.ord; ++b2) {
                    int y = a2 * B.ord + b2;
                    G.mul[x * ord + y] = A.m(a1, a2) * B.ord + B.m(b1, b2);
                }
        }
    G.finalize_and_verify();
    return G;
}

static FiniteGroup make_semidirect_cyclic(int a, int b, int r) {
    int ord = a * b;
    std::vector<int> rpow(b, 1);
    for (int j = 1; j < b; ++j) rpow[j] = (rpow[j - 1] * r) % a;
    assert((rpow[b - 1] * r) % a == 1);
    FiniteGroup G{"Z" + std::to_string(a) + ":r" + std::to_string(r) + ":Z" + std::to_string(b),
                  ord, false, std::vector<int>(ord * ord), {}};
    for (int x1 = 0; x1 < a; ++x1)
        for (int y1 = 0; y1 < b; ++y1) {
            int g1 = y1 * a + x1;
            for (int x2 = 0; x2 < a; ++x2)
                for (int y2 = 0; y2 < b; ++y2) {
                    int g2 = y2 * a + x2;
                    G.mul[g1 * ord + g2] = ((y1 + y2) % b) * a + ((x1 + rpow[y1] * x2) % a);
                }
        }
    G.finalize_and_verify();
    return G;
}

static FiniteGroup make_dicyclic(int m) {
    int ord = 4 * m, mod2m = 2 * m;
    FiniteGroup G{"Dic" + std::to_string(m), ord, false, std::vector<int>(ord * ord), {}};
    for (int e1 = 0; e1 < 2; ++e1)
        for (int k1 = 0; k1 < mod2m; ++k1) {
            int g1 = e1 * mod2m + k1;
            for (int e2 = 0; e2 < 2; ++e2)
                for (int k2 = 0; k2 < mod2m; ++k2) {
                    int g2 = e2 * mod2m + k2;
                    int nk = (e1 == 0) ? ((k1 + k2) % mod2m)
                                       : (((k1 - k2 + (e2 ? m : 0)) % mod2m + mod2m) % mod2m);
                    int ne = (e1 == 0) ? e2 : (1 - e2);
                    G.mul[g1 * ord + g2] = ne * mod2m + nk;
                }
        }
    G.finalize_and_verify();
    return G;
}

static FiniteGroup make_perm_group(const std::string& name, int deg, const std::vector<std::vector<int>>& gens) {
    using P = std::vector<int>;
    auto compose = [&](const P& p, const P& q) {
        P r(deg); for (int i = 0; i < deg; ++i) r[i] = p[q[i]]; return r;
    };
    P id(deg); std::iota(id.begin(), id.end(), 0);
    std::vector<P> elems = {id};
    std::map<P, int> idx; idx[id] = 0;
    for (size_t i = 0; i < elems.size(); ++i)
        for (const auto& g : gens) {
            P nx = compose(elems[i], g);
            if (!idx.count(nx)) { idx[nx] = (int)elems.size(); elems.push_back(nx); }
        }
    int ord = (int)elems.size();
    FiniteGroup G{name, ord, true, std::vector<int>(ord * ord), {}};
    for (int i = 0; i < ord; ++i)
        for (int j = 0; j < ord; ++j) G.mul[i * ord + j] = idx[compose(elems[i], elems[j])];
    G.finalize_and_verify();
    return G;
}

static FiniteGroup make_mat2_modp(const std::string& name, int p, const std::vector<std::array<int, 4>>& gens) {
    using M = std::array<int, 4>;
    auto mm = [p](const M& a, const M& b) {
        return M{(a[0]*b[0]+a[1]*b[2])%p, (a[0]*b[1]+a[1]*b[3])%p,
                 (a[2]*b[0]+a[3]*b[2])%p, (a[2]*b[1]+a[3]*b[3])%p};
    };
    M id = {1, 0, 0, 1};
    std::vector<M> elems = {id};
    std::map<M, int> idx; idx[id] = 0;
    for (size_t i = 0; i < elems.size(); ++i)
        for (const auto& g : gens) {
            M nx = mm(elems[i], g);
            if (!idx.count(nx)) { idx[nx] = (int)elems.size(); elems.push_back(nx); }
        }
    int ord = (int)elems.size();
    FiniteGroup G{name, ord, false, std::vector<int>(ord * ord), {}};
    for (int i = 0; i < ord; ++i)
        for (int j = 0; j < ord; ++j) G.mul[i * ord + j] = idx[mm(elems[i], elems[j])];
    G.finalize_and_verify();
    return G;
}

// PSL(2, 7) = GL(3, 2), order 168
static FiniteGroup make_psl2_7() {
    auto mul32 = [](int A, int B) {
        int C = 0;
        for (int i = 0; i < 3; ++i) {
            int rA = (A >> (3 * i)) & 7;
            int rC = 0;
            for (int k = 0; k < 3; ++k) if (rA & (1 << k)) rC ^= ((B >> (3 * k)) & 7);
            C |= (rC << (3 * i));
        }
        return C;
    };
    int id = (1 << 0) | (2 << 3) | (4 << 6);
    int g1 = (3 << 0) | (2 << 3) | (4 << 6);
    int g2 = (2 << 0) | (4 << 3) | (1 << 6);
    std::vector<int> elems = {id};
    std::map<int, int> idx; idx[id] = 0;
    for (size_t i = 0; i < elems.size(); ++i)
        for (int g : {g1, g2}) {
            int nx = mul32(elems[i], g);
            if (!idx.count(nx)) { idx[nx] = (int)elems.size(); elems.push_back(nx); }
        }
    int ord = (int)elems.size();
    assert(ord == 168);
    FiniteGroup G{"PSL2_7", ord, false, std::vector<int>(ord * ord), {}};
    for (int i = 0; i < ord; ++i)
        for (int j = 0; j < ord; ++j) G.mul[i * ord + j] = idx[mul32(elems[i], elems[j])];
    G.finalize_and_verify();
    return G;
}

// PGL(2, 7), order 336 (fractional linear transforms on P^1(F_7), 8 points!)
static FiniteGroup make_pgl2_7() {
    // Points 0..6 in F_7, 7 = infinity.
    // Gen1: z -> z + 1 (order 7)
    // Gen2: z -> 3*z (order 6, det = 3 non-square -> gives full PGL(2,7)!)
    // Gen3: z -> -1/z (order 2)
    std::vector<int> g1(8), g2(8), g3(8);
    for (int z = 0; z < 7; ++z) {
        g1[z] = (z + 1) % 7;
        g2[z] = (3 * z) % 7;
        if (z == 0) g3[z] = 7;
        else {
            // inv of z mod 7
            int invz = 1;
            while ((invz * z) % 7 != 1) invz++;
            g3[z] = (7 - invz) % 7;
        }
    }
    g1[7] = 7; g2[7] = 7; g3[7] = 0;
    auto G = make_perm_group("PGL2_7", 8, {g1, g2, g3});
    assert(G.ord == 336);
    return G;
}

// PSL(2, 8), order 504 (fractional linear transforms on P^1(F_8), 9 points!)
static FiniteGroup make_psl2_8() {
    auto mul8 = [](int a, int b) {
        int res = 0;
        for (int i = 0; i < 3; ++i) if (b & (1 << i)) res ^= (a << i);
        for (int i = 4; i >= 3; --i) if (res & (1 << i)) res ^= (0b1011 << (i - 3));
        return res;
    };
    int inv8[8] = {0};
    for (int a = 1; a < 8; ++a)
        for (int b = 1; b < 8; ++b) if (mul8(a, b) == 1) inv8[a] = b;
    // Gen1: z -> z + 1, Gen2: z -> alpha*z (alpha=2), Gen3: z -> 1/z
    std::vector<int> g1(9), g2(9), g3(9);
    for (int z = 0; z < 8; ++z) {
        g1[z] = z ^ 1;
        g2[z] = mul8(2, z);
        g3[z] = (z == 0) ? 8 : inv8[z];
    }
    g1[8] = 8; g2[8] = 8; g3[8] = 0;
    auto G = make_perm_group("PSL2_8", 9, {g1, g2, g3});
    assert(G.ord == 504);
    return G;
}

static FiniteGroup make_agl1_8() {
    auto mul8 = [](int a, int b) {
        int res = 0;
        for (int i = 0; i < 3; ++i) if (b & (1 << i)) res ^= (a << i);
        for (int i = 4; i >= 3; --i) if (res & (1 << i)) res ^= (0b1011 << (i - 3));
        return res;
    };
    int spow[7]; spow[0] = 1;
    for (int i = 1; i < 7; ++i) spow[i] = mul8(spow[i - 1], 2);
    FiniteGroup G{"AGL1_8", 56, false, std::vector<int>(56 * 56), {}};
    for (int s1 = 0; s1 < 7; ++s1)
        for (int t1 = 0; t1 < 8; ++t1)
            for (int s2 = 0; s2 < 7; ++s2)
                for (int t2 = 0; t2 < 8; ++t2)
                    G.mul[(s1*8+t1)*56 + (s2*8+t2)] = ((s1+s2)%7)*8 + (t1 ^ mul8(spow[s1], t2));
    G.finalize_and_verify();
    return G;
}

static FiniteGroup make_agl1_9() {
    auto mul9 = [](int a, int b) {
        int a0=a%3, a1=a/3, b0=b%3, b1=b/3;
        return ((a0*b1 + a1*b0)%3)*3 + (((a0*b0 - a1*b1)%3 + 3)%3);
    };
    auto add9 = [](int a, int b) { return (((a/3)+(b/3))%3)*3 + (((a%3)+(b%3))%3); };
    int spow[8]; spow[0] = 1;
    for (int i = 1; i < 8; ++i) spow[i] = mul9(spow[i - 1], 4);
    FiniteGroup G{"AGL1_9", 72, false, std::vector<int>(72 * 72), {}};
    for (int s1 = 0; s1 < 8; ++s1)
        for (int t1 = 0; t1 < 9; ++t1)
            for (int s2 = 0; s2 < 8; ++s2)
                for (int t2 = 0; t2 < 9; ++t2)
                    G.mul[(s1*9+t1)*72 + (s2*9+t2)] = ((s1+s2)%8)*9 + add9(t1, mul9(spow[s1], t2));
    G.finalize_and_verify();
    return G;
}

// Exact GF(2) rank of matrix (up to 512 cols)
static int f2_rank(std::vector<Bits> rows, int n_cols) {
    int m = (int)rows.size(), rk = 0;
    for (int col = 0; col < n_cols && rk < m; ++col) {
        int piv = -1;
        for (int r = rk; r < m; ++r) if (rows[r].get(col)) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) std::swap(rows[rk], rows[piv]);
        const Bits& prow = rows[rk];
        for (int r = rk + 1; r < m; ++r) if (rows[r].get(col)) rows[r].xor_with(prow);
        rk++;
    }
    return rk;
}

// Fast verification of exact CSS orthogonality HX @ HZ^T == 0 mod 2
static bool verify_css_orthogonal(const std::vector<Bits>& HX, const std::vector<Bits>& HZ) {
    for (const auto& rx : HX)
        for (const auto& rz : HZ)
            if (rx.dot(rz)) return false;
    return true;
}

// Count same-type 4-cycles (pairs of distinct checks sharing >= 2 qubits!)
static int count_same_type_4cycles(const std::vector<Bits>& H) {
    int m = (int)H.size(), c4 = 0;
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            int ov = H[i].and_popcount(H[j]);
            if (ov >= 2) c4 += ov * (ov - 1) / 2;
        }
    return c4;
}

// Fast Information-Set Decoding (ISD) upper bound on quantum CSS distance d_X or d_Z
static int isd_distance_ub(
    const std::vector<Bits>& H_perp,
    const std::vector<Bits>& H_stab,
    int n_cols,
    int trials,
    int d_abort,
    std::mt19937_64& rng
) {
    std::vector<Bits> S = H_stab;
    std::vector<int> s_piv_col;
    {
        int m = (int)S.size(), rk = 0;
        for (int col = 0; col < n_cols && rk < m; ++col) {
            int piv = -1;
            for (int r = rk; r < m; ++r) if (S[r].get(col)) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) std::swap(S[rk], S[piv]);
            for (int r = 0; r < m; ++r) if (r != rk && S[r].get(col)) S[r].xor_with(S[rk]);
            s_piv_col.push_back(col);
            rk++;
        }
        S.resize(rk);
    }
    auto is_logical = [&](Bits v) -> bool {
        for (size_t i = 0; i < S.size(); ++i) if (v.get(s_piv_col[i])) v.xor_with(S[i]);
        return v.any();
    };

    std::vector<Bits> P = H_perp;
    std::vector<int> p_piv_col;
    std::vector<bool> is_piv(n_cols, false);
    {
        int m = (int)P.size(), rk = 0;
        for (int col = 0; col < n_cols && rk < m; ++col) {
            int piv = -1;
            for (int r = rk; r < m; ++r) if (P[r].get(col)) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) std::swap(P[rk], P[piv]);
            for (int r = 0; r < m; ++r) if (r != rk && P[r].get(col)) P[r].xor_with(P[rk]);
            p_piv_col.push_back(col); is_piv[col] = true; rk++;
        }
        P.resize(rk);
    }
    std::vector<Bits> G_ker;
    for (int col = 0; col < n_cols; ++col) {
        if (is_piv[col]) continue;
        Bits v{}; v.set(col);
        for (size_t r = 0; r < P.size(); ++r) if (P[r].get(col)) v.set(p_piv_col[r]);
        G_ker.push_back(v);
    }
    int dim_ker = (int)G_ker.size(), best_d = n_cols;
    for (int i = 0; i < dim_ker; ++i) {
        int wt = G_ker[i].popcount();
        if (wt < best_d && is_logical(G_ker[i])) { best_d = wt; if (best_d < d_abort) return best_d; }
    }

    std::vector<int> perm(n_cols); std::iota(perm.begin(), perm.end(), 0);
    std::vector<Bits> B = G_ker;
    for (int t = 0; t < trials; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        int rk = 0;
        for (int idx = 0; idx < n_cols && rk < dim_ker; ++idx) {
            int col = perm[idx], piv = -1;
            for (int r = rk; r < dim_ker; ++r) if (B[r].get(col)) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) std::swap(B[rk], B[piv]);
            const Bits& prow = B[rk];
            for (int r = 0; r < dim_ker; ++r) if (r != rk && B[r].get(col)) B[r].xor_with(prow);
            rk++;
        }
        int low_idx[80], n_low = 0;
        for (int r = 0; r < dim_ker; ++r) {
            int wt = B[r].popcount();
            if (wt < best_d && is_logical(B[r])) { best_d = wt; if (best_d < d_abort) return best_d; }
            if (wt <= best_d + 6 && n_low < 80) low_idx[n_low++] = r;
        }
        for (int i = 0; i < n_low; ++i)
            for (int j = i + 1; j < n_low; ++j) {
                Bits comb = B[low_idx[i]]; comb.xor_with(B[low_idx[j]]);
                int wt = comb.popcount();
                if (wt < best_d && is_logical(comb)) { best_d = wt; if (best_d < d_abort) return best_d; }
            }
    }
    return best_d;
}

// Fast classical distance UB for pre-filtering single-block / LP components
static int classical_isd_ub(const std::vector<Bits>& H, int n_cols, int trials, int d_abort, std::mt19937_64& rng) {
    std::vector<Bits> empty_stab;
    return isd_distance_ub(H, empty_stab, n_cols, trials, d_abort, rng);
}

struct Champion {
    std::string family;
    std::string desc;
    bool abelian;
    int n, k, d_ub, dx_ub, dz_ub;
    int max_wx, max_wz, c4_x, c4_z;
    double Q;
    std::vector<std::vector<int>> hx_rows;
    std::vector<std::vector<int>> hz_rows;
};

static std::mutex g_mtx;
static std::vector<Champion> g_champions;
static std::map<std::tuple<std::string, int, int, int>, double> g_best_by_bucket;

static void maybe_record_champion(
    const std::string& family, const std::string& desc, bool abelian,
    int n, int k, const std::vector<Bits>& HX, const std::vector<Bits>& HZ,
    double Q_floor, int fast_trials, int deep_trials, std::mt19937_64& rng
) {
    if (k < 4 || n > 432) return;
    int max_wx = 0, max_wz = 0;
    for (const auto& r : HX) max_wx = std::max(max_wx, r.popcount());
    for (const auto& r : HZ) max_wz = std::max(max_wz, r.popcount());
    int max_w = std::max(max_wx, max_wz);

    // Quick abort threshold based on Q_floor
    int d_need = (int)std::ceil(std::sqrt(Q_floor * n / (double)k) - 1e-9);
    if (d_need < 6) d_need = 6;

    int dx = isd_distance_ub(HZ, HX, n, fast_trials, d_need, rng);
    if (dx < d_need) return;
    int dz = isd_distance_ub(HX, HZ, n, fast_trials, d_need, rng);
    if (dz < d_need) return;

    // Deep ISD verification!
    dx = std::min(dx, isd_distance_ub(HZ, HX, n, deep_trials, d_need, rng));
    if (dx < d_need) return;
    dz = std::min(dz, isd_distance_ub(HX, HZ, n, deep_trials, d_need, rng));
    int d = std::min(dx, dz);
    if (d < d_need) return;

    double Q = (double)k * d * d / (double)n;
    if (Q < Q_floor) return;

    // Strict CSS orthogonality check before recording!
    assert(verify_css_orthogonal(HX, HZ));

    int c4_x = count_same_type_4cycles(HX);
    int c4_z = count_same_type_4cycles(HZ);

    std::lock_guard<std::mutex> lk(g_mtx);
    // Keep best per (family_bucket, max_w, n, k) AND overall top!
    auto key = std::make_tuple(family, max_w, n, k);
    auto it = g_best_by_bucket.find(key);
    // Only record if strictly improves distance or ties distance with fewer 4-cycles!
    double score = d * 1000000.0 - (c4_x + c4_z);
    if (it != g_best_by_bucket.end() && score <= it->second) return;
    g_best_by_bucket[key] = score;

    Champion ch;
    ch.family = family;
    ch.desc = desc;
    ch.abelian = abelian;
    ch.n = n; ch.k = k; ch.d_ub = d; ch.dx_ub = dx; ch.dz_ub = dz;
    ch.max_wx = max_wx; ch.max_wz = max_wz; ch.c4_x = c4_x; ch.c4_z = c4_z;
    ch.Q = Q;
    ch.hx_rows.reserve(HX.size());
    for (const auto& r : HX) {
        std::vector<int> s;
        for (int q = 0; q < n; ++q) if (r.get(q)) s.push_back(q);
        ch.hx_rows.push_back(std::move(s));
    }
    ch.hz_rows.reserve(HZ.size());
    for (const auto& r : HZ) {
        std::vector<int> s;
        for (int q = 0; q < n; ++q) if (r.get(q)) s.push_back(q);
        ch.hz_rows.push_back(std::move(s));
    }
    g_champions.push_back(std::move(ch));
    printf("  [HIT! %s] %-28s | w=(%d,%d) | [[%3d, %2d, <=%2d]] (dx<=%2d,dz<=%2d) | Q=%6.2f | c4=(%d,%d)\n",
           family.c_str(), desc.c_str(), max_wx, max_wz, n, k, d, dx, dz, Q, c4_x, c4_z);
    fflush(stdout);
}

// ============================================================================
// FAMILY 1 & 2: SINGULAR-FILTERED WEIGHT-6 2BGA (CYCLIC + NON-ABELIAN)
// ============================================================================
static void run_2bga_weight6_on_group(const FiniteGroup& G, const std::string& fam, double Q_floor, int k_min, int max_pairs, uint64_t seed) {
    int ell = G.ord;
    int n = 2 * ell;
    if (n > 432) return;
    std::mt19937_64 rng(seed);
    int need_null = std::max(2, k_min / 2);

    struct SingElem { int a1, a2, nullity; };
    std::vector<SingElem> singL, singR;

    // Pre-filter ALL weight-3 elements 1 + a1 + a2 for nullity >= need_null!
    for (int a1 = 1; a1 < ell; ++a1) {
        int ia1 = G.inv[a1];
        for (int a2 = a1 + 1; a2 < ell; ++a2) {
            int ia2 = G.inv[a2];
            std::vector<Bits> LA(ell);
            for (int r = 0; r < ell; ++r) {
                LA[r].flip(r); LA[r].flip(G.m(ia1, r)); LA[r].flip(G.m(ia2, r));
            }
            int nl = ell - f2_rank(LA, ell);
            if (nl >= need_null) singL.push_back({a1, a2, nl});
            if (!G.abelian) {
                std::vector<Bits> RB(ell);
                for (int r = 0; r < ell; ++r) {
                    RB[r].flip(r); RB[r].flip(G.m(r, a1)); RB[r].flip(G.m(r, a2));
                }
                int nr = ell - f2_rank(RB, ell);
                if (nr >= need_null) singR.push_back({a1, a2, nr});
            }
        }
    }
    if (G.abelian) singR = singL;
    if (singL.empty() || singR.empty()) return;

    // Shuffle if too many pairs so we sample uniformly + always test highest-nullity!
    std::shuffle(singL.begin(), singL.end(), rng);
    std::shuffle(singR.begin(), singR.end(), rng);
    size_t maxL = std::min(singL.size(), (size_t)400);
    size_t maxR = std::min(singR.size(), (size_t)400);
    int tested = 0;
    for (size_t i = 0; i < maxL && tested < max_pairs; ++i) {
        int a1 = singL[i].a1, a2 = singL[i].a2;
        int ia1 = G.inv[a1], ia2 = G.inv[a2];
        size_t j_start = G.abelian ? i : 0;
        for (size_t j = j_start; j < maxR && tested < max_pairs; ++j) {
            tested++;
            int b1 = singR[j].a1, b2 = singR[j].a2;
            int ib1 = G.inv[b1], ib2 = G.inv[b2];
            std::vector<Bits> HX(ell), HZ(ell);
            for (int r = 0; r < ell; ++r) {
                HX[r].flip(r); HX[r].flip(G.m(ia1, r)); HX[r].flip(G.m(ia2, r));
                HX[r].flip(ell + r); HX[r].flip(ell + G.m(r, ib1)); HX[r].flip(ell + G.m(r, ib2));
                HZ[r].flip(r); HZ[r].flip(G.m(r, b1)); HZ[r].flip(G.m(r, b2));
                HZ[r].flip(ell + r); HZ[r].flip(ell + G.m(a1, r)); HZ[r].flip(ell + G.m(a2, r));
            }
            int rx = f2_rank(HX, n);
            int k = n - 2 * rx; // exact for 2BGA since HX and HZ have same rank? Check both for safety!
            if (k < k_min) continue;
            int rz = f2_rank(HZ, n);
            k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = G.name + " A=(0," + std::to_string(a1) + "," + std::to_string(a2) +
                               ") B=(0," + std::to_string(b1) + "," + std::to_string(b2) + ")";
            maybe_record_champion(fam, desc, G.abelian, n, k, HX, HZ, Q_floor, 18, 90, rng);
        }
    }
}

// ============================================================================
// FAMILY 1B: ASYMMETRIC (2+4) WEIGHT-6 2BGA (|A| = 2, |B| = 4 -> w = 6!)
// ============================================================================
static void run_2bga_2plus4_on_group(const FiniteGroup& G, double Q_floor, int k_min, int b_samples, uint64_t seed) {
    int ell = G.ord, n = 2 * ell;
    if (n > 432) return;
    std::mt19937_64 rng(seed);
    // Find elements a1 with HIGH order (>= 12) AND ell / ord(a1) >= k_min/2!
    std::vector<int> good_a1;
    for (int a1 = 1; a1 < ell; ++a1) {
        int o = G.elem_order(a1);
        if (o >= 12 && (ell / o) >= std::max(2, k_min / 2)) good_a1.push_back(a1);
    }
    if (good_a1.empty()) return;
    if (good_a1.size() > 16) {
        std::shuffle(good_a1.begin(), good_a1.end(), rng);
        good_a1.resize(16);
    }
    // Sample singular weight-4 elements B = 1 + b1 + b2 + b3 with nullity(R(B)) >= k_min/2!
    std::vector<std::array<int, 3>> singB;
    int need_null = std::max(2, k_min / 2);
    for (int s = 0; s < b_samples && singB.size() < 250; ++s) {
        int b1 = 1 + (rng() % (ell - 1));
        int b2 = 1 + (rng() % (ell - 1));
        int b3 = 1 + (rng() % (ell - 1));
        if (b1 == b2 || b1 == b3 || b2 == b3) continue;
        std::vector<Bits> RB(ell);
        for (int r = 0; r < ell; ++r) {
            RB[r].flip(r); RB[r].flip(G.m(r, b1)); RB[r].flip(G.m(r, b2)); RB[r].flip(G.m(r, b3));
        }
        if (ell - f2_rank(RB, ell) >= need_null) singB.push_back({b1, b2, b3});
    }
    for (int a1 : good_a1) {
        int ia1 = G.inv[a1];
        for (const auto& B : singB) {
            int ib1 = G.inv[B[0]], ib2 = G.inv[B[1]], ib3 = G.inv[B[2]];
            std::vector<Bits> HX(ell), HZ(ell);
            for (int r = 0; r < ell; ++r) {
                HX[r].flip(r); HX[r].flip(G.m(ia1, r));
                HX[r].flip(ell + r); HX[r].flip(ell + G.m(r, ib1)); HX[r].flip(ell + G.m(r, ib2)); HX[r].flip(ell + G.m(r, ib3));
                HZ[r].flip(r); HZ[r].flip(G.m(r, B[0])); HZ[r].flip(G.m(r, B[1])); HZ[r].flip(G.m(r, B[2]));
                HZ[r].flip(ell + r); HZ[r].flip(ell + G.m(a1, r));
            }
            int rx = f2_rank(HX, n);
            int k = n - 2 * rx;
            if (k < k_min) continue;
            int rz = f2_rank(HZ, n);
            k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = G.name + " A=(0," + std::to_string(a1) + ") B=(0," +
                               std::to_string(B[0]) + "," + std::to_string(B[1]) + "," + std::to_string(B[2]) + ")";
            maybe_record_champion("2BGA-2+4", desc, G.abelian, n, k, HX, HZ, Q_floor, 18, 90, rng);
        }
    }
}

// ============================================================================
// FAMILY 3: COSET LIFTED PRODUCT (CLP) FROM NON-NORMAL SUBGROUPS H <= G!!
// ============================================================================
struct CosetSystem {
    std::string name;
    int m; // index [G : H]
    int g_ord;
    int q; // |N_G(H) / H|
    // left_act[g * m + c] = coset of g * rep[c]
    std::vector<int> left_act;
    std::vector<int> left_inv_act; // g^{-1} * rep[c]
    // right_act[b * m + c] = coset of rep[c] * nrep[b] for b in 0..q-1
    std::vector<int> right_act;
    std::vector<int> right_inv_act;
};

static std::vector<int> generate_subgroup(const FiniteGroup& G, const std::vector<int>& gens) {
    std::vector<bool> inH(G.ord, false);
    std::vector<int> H = {0};
    inH[0] = true;
    for (size_t i = 0; i < H.size(); ++i) {
        for (int g : gens) {
            int nx = G.m(H[i], g);
            if (!inH[nx]) { inH[nx] = true; H.push_back(nx); }
            int ny = G.m(g, H[i]);
            if (!inH[ny]) { inH[ny] = true; H.push_back(ny); }
        }
    }
    std::sort(H.begin(), H.end());
    return H;
}

static bool build_coset_system(const FiniteGroup& G, const std::vector<int>& H, const std::string& h_label, CosetSystem& out) {
    int ord = G.ord;
    int hsz = (int)H.size();
    if (hsz <= 1 || hsz == ord || ord % hsz != 0) return false;
    int m = ord / hsz;
    if (m < 24 || m > 200) return false;

    std::vector<bool> inH(ord, false);
    for (int h : H) inH[h] = true;

    // Check non-normality & find normalizer N_G(H)
    std::vector<int> N;
    for (int g = 0; g < ord; ++g) {
        int ig = G.inv[g];
        bool ok = true;
        for (int h : H) {
            if (!inH[G.m(G.m(g, h), ig)]) { ok = false; break; }
        }
        if (ok) N.push_back(g);
    }
    if ((int)N.size() == ord) return false; // skip normal subgroups (those are just quotient 2BGA!)
    int q = (int)N.size() / hsz;
    if (q < 3) return false; // need >= 3 distinct right actions for weight-3 B!

    // Enumerate left cosets G / H
    std::vector<int> coset_of(ord, -1);
    std::vector<int> rep;
    for (int g = 0; g < ord; ++g) {
        if (coset_of[g] >= 0) continue;
        int cid = (int)rep.size();
        rep.push_back(g);
        for (int h : H) coset_of[G.m(g, h)] = cid;
    }
    assert((int)rep.size() == m);

    // Enumerate right-action representatives N_G(H) / H (with identity 0 as index 0!)
    std::vector<int> nrep = {0};
    std::vector<bool> seen_ncoset(m, false);
    seen_ncoset[coset_of[0]] = true;
    for (int n_el : N) {
        int c = coset_of[n_el];
        if (!seen_ncoset[c]) { seen_ncoset[c] = true; nrep.push_back(n_el); }
    }
    assert((int)nrep.size() == q);

    out.name = G.name + "/" + h_label + "(m=" + std::to_string(m) + ",q=" + std::to_string(q) + ")";
    out.m = m; out.g_ord = ord; out.q = q;
    out.left_act.resize((size_t)ord * m);
    out.left_inv_act.resize((size_t)ord * m);
    for (int g = 0; g < ord; ++g) {
        int ig = G.inv[g];
        for (int c = 0; c < m; ++c) {
            out.left_act[(size_t)g * m + c] = coset_of[G.m(g, rep[c])];
            out.left_inv_act[(size_t)g * m + c] = coset_of[G.m(ig, rep[c])];
        }
    }
    out.right_act.resize((size_t)q * m);
    out.right_inv_act.resize((size_t)q * m);
    for (int b = 0; b < q; ++b) {
        int nb = nrep[b], inb = G.inv[nb];
        for (int c = 0; c < m; ++c) {
            out.right_act[(size_t)b * m + c] = coset_of[G.m(rep[c], nb)];
            out.right_inv_act[(size_t)b * m + c] = coset_of[G.m(rep[c], inb)];
        }
    }
    // Sanity check commutation L(g) R(b) == R(b) L(g) on random entries!
    for (int t = 0; t < 50; ++t) {
        int g = (t * 37 + 1) % ord, b = (t * 7 + 1) % q, c = (t * 13) % m;
        int lr = out.left_act[(size_t)g * m + out.right_act[(size_t)b * m + c]];
        int rl = out.right_act[(size_t)b * m + out.left_act[(size_t)g * m + c]];
        assert(lr == rl);
    }
    return true;
}

static void run_clp_weight6(const CosetSystem& CS, double Q_floor, int k_min, int a_samples, uint64_t seed) {
    int m = CS.m, n = 2 * m, q = CS.q, gord = CS.g_ord;
    if (n > 400) return;
    std::mt19937_64 rng(seed);
    int need_null = std::max(2, k_min / 2);

    // 1. EXHAUSTIVELY pre-filter ALL weight-3 B = 1 + b1 + b2 in N_G(H)/H!
    struct SingB { int b1, b2, nullity; };
    std::vector<SingB> singB;
    for (int b1 = 1; b1 < q; ++b1) {
        for (int b2 = b1 + 1; b2 < q; ++b2) {
            std::vector<Bits> RB(m);
            for (int r = 0; r < m; ++r) {
                RB[r].flip(r);
                RB[r].flip(CS.right_act[(size_t)b1 * m + r]);
                RB[r].flip(CS.right_act[(size_t)b2 * m + r]);
            }
            int nl = m - f2_rank(RB, m);
            if (nl >= need_null) singB.push_back({b1, b2, nl});
        }
    }
    if (singB.empty()) return;

    // Deduplicate left-action permutations (many g in G may give same perm on G/H, or keep distinct ones)
    // Filter out g that fixes ANY coset (Wait: actually allowing cancellation gives w<=6, or keep all g != 0!)
    // Sample or exhaustively scan weight-3 A = 1 + a1 + a2 in G with nullity(L_X(A)) >= need_null!
    struct SingA { int a1, a2, nullity; };
    std::vector<SingA> singA;
    int64_t totalA = (int64_t)(gord - 1) * (gord - 2) / 2;
    if (totalA <= a_samples) {
        for (int a1 = 1; a1 < gord; ++a1) {
            for (int a2 = a1 + 1; a2 < gord; ++a2) {
                std::vector<Bits> LA(m);
                for (int r = 0; r < m; ++r) {
                    LA[r].flip(r);
                    LA[r].flip(CS.left_inv_act[(size_t)a1 * m + r]);
                    LA[r].flip(CS.left_inv_act[(size_t)a2 * m + r]);
                }
                int nl = m - f2_rank(LA, m);
                if (nl >= need_null) singA.push_back({a1, a2, nl});
            }
        }
    } else {
        for (int s = 0; s < a_samples && (int)singA.size() < 500; ++s) {
            int a1 = 1 + (rng() % (gord - 1));
            int a2 = 1 + (rng() % (gord - 1));
            if (a1 == a2) continue;
            if (a1 > a2) std::swap(a1, a2);
            std::vector<Bits> LA(m);
            for (int r = 0; r < m; ++r) {
                LA[r].flip(r);
                LA[r].flip(CS.left_inv_act[(size_t)a1 * m + r]);
                LA[r].flip(CS.left_inv_act[(size_t)a2 * m + r]);
            }
            int nl = m - f2_rank(LA, m);
            if (nl >= need_null) singA.push_back({a1, a2, nl});
        }
    }
    if (singA.empty()) return;

    std::shuffle(singA.begin(), singA.end(), rng);
    std::shuffle(singB.begin(), singB.end(), rng);
    size_t maxA = std::min(singA.size(), (size_t)350);
    size_t maxB = std::min(singB.size(), (size_t)120);
    int tested = 0;
    for (size_t i = 0; i < maxA && tested < 30000; ++i) {
        int a1 = singA[i].a1, a2 = singA[i].a2;
        for (size_t j = 0; j < maxB && tested < 30000; ++j) {
            tested++;
            int b1 = singB[j].b1, b2 = singB[j].b2;
            std::vector<Bits> HX(m), HZ(m);
            for (int r = 0; r < m; ++r) {
                // H_X = [L_X(A) | R_X(B)^T]
                // Row r of L_X(g) has 1 at col c iff g*c = r <=> c = g^{-1}*r!
                // Row r of R_X(b)^T has 1 at col c iff c*b = r <=> c = r*b^{-1}!
                HX[r].flip(r);
                HX[r].flip(CS.left_inv_act[(size_t)a1 * m + r]);
                HX[r].flip(CS.left_inv_act[(size_t)a2 * m + r]);
                HX[r].flip(m + r);
                HX[r].flip(m + CS.right_inv_act[(size_t)b1 * m + r]);
                HX[r].flip(m + CS.right_inv_act[(size_t)b2 * m + r]);

                // H_Z = [R_X(B) | L_X(A)^T]
                // Row r of R_X(b) has 1 at col c iff r = c*b? Wait: let's check our convention!
                // If R(b)_{r, c} = delta_{c, r*b} (so row r has 1 at r*b), then R(b)^T has 1 at (r, c) iff r = c*b <=> c = r*b^{-1}!
                // Check: (L(g) R(b)^T)_{r, s} = sum_c delta_{c, g^{-1}*r} delta_{s, c*b} = delta_{s, g^{-1}*r*b}!
                // Wait: let's check (HX @ HZ^T)_{r, s} directly!
                // HX has 1 at (r, g^{-1}*r) and (r, m + r*b^{-1}).
                // HZ has 1 at (s, s*b) and (s, m + g*s).
                // Dot product of HX[r] and HZ[s]:
                //   Block 1: g^{-1}*r == s*b  <=> r == g*s*b!
                //   Block 2: r*b^{-1} == g*s  <=> r == g*s*b!
                // IDENTICAL!! So sum mod 2 == 0 ALWAYS!!
                HZ[r].flip(r);
                HZ[r].flip(CS.right_act[(size_t)b1 * m + r]);
                HZ[r].flip(CS.right_act[(size_t)b2 * m + r]);
                HZ[r].flip(m + r);
                HZ[r].flip(m + CS.left_act[(size_t)a1 * m + r]);
                HZ[r].flip(m + CS.left_act[(size_t)a2 * m + r]);
            }
            int rx = f2_rank(HX, n);
            int rz = f2_rank(HZ, n);
            int k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = CS.name + " A=(0," + std::to_string(a1) + "," + std::to_string(a2) +
                               ") B=(0," + std::to_string(b1) + "," + std::to_string(b2) + ")";
            maybe_record_champion("CLP-w6", desc, false, n, k, HX, HZ, Q_floor, 18, 90, rng);
        }
    }
}

// ============================================================================
// FAMILY 4A: WEIGHT-6 LIFTED PRODUCT 3x3 x 1x1 (n = 6*ell, w_X = w_Z = 6!)
// ============================================================================
static void run_lp_3x3_on_group(const FiniteGroup& G, double Q_floor, int k_min, int a_trials, uint64_t seed) {
    int ell = G.ord;
    int n = 6 * ell;
    if (n > 432 || ell < 16) return;
    std::mt19937_64 rng(seed);

    // 1. Pre-filter ALL singular weight-3 B = 1 + b1 + b2 with nullity(R(B)) >= 2 AND classical d(B) >= 8!
    struct SingB { int b1, b2, nullity, d_cl; };
    std::vector<SingB> singB;
    int d_cl_min = (n >= 240) ? 10 : 6;
    for (int b1 = 1; b1 < ell; ++b1) {
        for (int b2 = b1 + 1; b2 < ell; ++b2) {
            std::vector<Bits> RB(ell);
            for (int r = 0; r < ell; ++r) {
                RB[r].flip(r); RB[r].flip(G.m(r, b1)); RB[r].flip(G.m(r, b2));
            }
            int nl = ell - f2_rank(RB, ell);
            if (nl < 2) continue;
            int dcl = classical_isd_ub(RB, ell, 12, d_cl_min, rng);
            if (dcl >= d_cl_min) singB.push_back({b1, b2, nl, dcl});
        }
    }
    if (singB.empty()) return;
    std::sort(singB.begin(), singB.end(), [](const SingB& x, const SingB& y) {
        return x.d_cl * x.nullity > y.d_cl * y.nullity;
    });
    if (singB.size() > 25) singB.resize(25);

    // 2. Hunt singular 3x3 monomial matrices A = [[0,0,0],[0,a1,a2],[0,a3,a4]] with nullity(L(A)) >= 2!
    struct SingA { int a[4]; int nullity; };
    std::vector<SingA> singA;
    for (int t = 0; t < a_trials && (int)singA.size() < 200; ++t) {
        int a1 = rng() % ell, a2 = rng() % ell, a3 = rng() % ell, a4 = rng() % ell;
        if (a1 == 0 && a2 == 0) continue;
        if (a3 == 0 && a4 == 0) continue;
        if (a1 == a3 && a2 == a4) continue;
        int mat[3][3] = {{0, 0, 0}, {0, a1, a2}, {0, a3, a4}};
        std::vector<Bits> LA(3 * ell);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                int ig = G.inv[mat[i][j]];
                for (int r = 0; r < ell; ++r) LA[i * ell + r].flip(j * ell + G.m(ig, r));
            }
        int nl = 3 * ell - f2_rank(LA, 3 * ell);
        if (nl >= 2) singA.push_back({{a1, a2, a3, a4}, nl});
    }
    if (singA.empty()) return;

    // 3. Pair best singular A and B into 3x3 x 1x1 Lifted Product!
    for (const auto& A : singA) {
        int mat[3][3] = {{0, 0, 0}, {0, A.a[0], A.a[1]}, {0, A.a[2], A.a[3]}};
        for (const auto& B : singB) {
            int b[3] = {0, B.b1, B.b2};
            int ib[3] = {0, G.inv[B.b1], G.inv[B.b2]};
            // Qubits: CC (cols 0..3*ell-1: j_A*ell + g), RR (cols 3*ell..6*ell-1: i_A*ell + g)
            // HX rows (i_A*ell + r): CC gets L(A_{i_A, j_A}) [col = g^{-1}*r], RR gets R(B)^T [col = r*b^{-1}]
            // HZ rows (j_A*ell + s): CC gets R(B) [col = s*b], RR gets L(A_{i_A, j_A})^T [col = g*s]
            std::vector<Bits> HX(3 * ell), HZ(3 * ell);
            for (int iA = 0; iA < 3; ++iA) {
                for (int r = 0; r < ell; ++r) {
                    int row = iA * ell + r;
                    for (int jA = 0; jA < 3; ++jA) {
                        int ig = G.inv[mat[iA][jA]];
                        HX[row].flip(jA * ell + G.m(ig, r));
                    }
                    for (int t = 0; t < 3; ++t) {
                        HX[row].flip(3 * ell + iA * ell + G.m(r, ib[t]));
                    }
                }
            }
            for (int jA = 0; jA < 3; ++jA) {
                for (int s = 0; s < ell; ++s) {
                    int row = jA * ell + s;
                    for (int t = 0; t < 3; ++t) {
                        HZ[row].flip(jA * ell + G.m(s, b[t]));
                    }
                    for (int iA = 0; iA < 3; ++iA) {
                        int g = mat[iA][jA];
                        HZ[row].flip(3 * ell + iA * ell + G.m(g, s));
                    }
                }
            }
            int rx = f2_rank(HX, n);
            int rz = f2_rank(HZ, n);
            int k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = G.name + " LP3x3 A=(" + std::to_string(A.a[0]) + "," + std::to_string(A.a[1]) +
                               ";" + std::to_string(A.a[2]) + "," + std::to_string(A.a[3]) +
                               ") B=(0," + std::to_string(B.b1) + "," + std::to_string(B.b2) + ")";
            maybe_record_champion("LP3x3-w6", desc, G.abelian, n, k, HX, HZ, Q_floor, 18, 90, rng);
        }
    }
}

// ============================================================================
// FAMILY 4B: WEIGHT-6 LIFTED PRODUCT 2x2 x 1x1 (n = 4*ell, w_X = w_Z = 6!)
//   A = [[1 + a0, a1], [a2, 1 + a3]] (row wt 3, col wt 3), B = [1 + b1 + b2]
// ============================================================================
static void run_lp_2x2_on_group(const FiniteGroup& G, double Q_floor, int k_min, int a_trials, uint64_t seed) {
    int ell = G.ord;
    int n = 4 * ell;
    if (n > 432 || ell < 24) return;
    std::mt19937_64 rng(seed);

    struct SingB { int b1, b2, nullity, d_cl; };
    std::vector<SingB> singB;
    int d_cl_min = (n >= 240) ? 10 : 6;
    for (int b1 = 1; b1 < ell; ++b1) {
        for (int b2 = b1 + 1; b2 < ell; ++b2) {
            std::vector<Bits> RB(ell);
            for (int r = 0; r < ell; ++r) {
                RB[r].flip(r); RB[r].flip(G.m(r, b1)); RB[r].flip(G.m(r, b2));
            }
            int nl = ell - f2_rank(RB, ell);
            if (nl < 2) continue;
            int dcl = classical_isd_ub(RB, ell, 10, d_cl_min, rng);
            if (dcl >= d_cl_min) singB.push_back({b1, b2, nl, dcl});
        }
    }
    if (singB.empty()) return;
    std::sort(singB.begin(), singB.end(), [](const SingB& x, const SingB& y) {
        return x.d_cl * x.nullity > y.d_cl * y.nullity;
    });
    if (singB.size() > 25) singB.resize(25);

    // Sample singular 2x2 weight-3 matrices A = [[0+a0, a1], [a2, 0+a3]] (normalize a1=0 -> [[0+a0, 0], [a2, 0+a3]]!)
    struct SingA { int a0, a2, a3, nullity; };
    std::vector<SingA> singA;
    for (int t = 0; t < a_trials && (int)singA.size() < 200; ++t) {
        int a0 = 1 + (rng() % (ell - 1));
        int a2 = rng() % ell;
        int a3 = 1 + (rng() % (ell - 1));
        int ia0 = G.inv[a0], ia2 = G.inv[a2], ia3 = G.inv[a3];
        std::vector<Bits> LA(2 * ell);
        for (int r = 0; r < ell; ++r) {
            // Row (0, r): col0 has 1+a0, col1 has 1
            LA[r].flip(r); LA[r].flip(G.m(ia0, r)); LA[r].flip(ell + r);
            // Row (1, r): col0 has a2, col1 has 1+a3
            LA[ell + r].flip(G.m(ia2, r)); LA[ell + r].flip(ell + r); LA[ell + r].flip(ell + G.m(ia3, r));
        }
        int nl = 2 * ell - f2_rank(LA, 2 * ell);
        if (nl >= 2) singA.push_back({a0, a2, a3, nl});
    }
    if (singA.empty()) return;

    for (const auto& A : singA) {
        int ia0 = G.inv[A.a0], ia2 = G.inv[A.a2], ia3 = G.inv[A.a3];
        for (const auto& B : singB) {
            int b[3] = {0, B.b1, B.b2};
            int ib[3] = {0, G.inv[B.b1], G.inv[B.b2]};
            std::vector<Bits> HX(2 * ell), HZ(2 * ell);
            for (int r = 0; r < ell; ++r) {
                // HX row (0, r)
                HX[r].flip(r); HX[r].flip(G.m(ia0, r)); HX[r].flip(ell + r);
                for (int t = 0; t < 3; ++t) HX[r].flip(2 * ell + G.m(r, ib[t]));
                // HX row (1, r)
                HX[ell + r].flip(G.m(ia2, r)); HX[ell + r].flip(ell + r); HX[ell + r].flip(ell + G.m(ia3, r));
                for (int t = 0; t < 3; ++t) HX[ell + r].flip(3 * ell + G.m(r, ib[t]));

                // HZ row (0, r): CC col 0 gets R(B), RR gets L(A_{0,0})^T + L(A_{1,0})^T
                for (int t = 0; t < 3; ++t) HZ[r].flip(G.m(r, b[t]));
                HZ[r].flip(2 * ell + r); HZ[r].flip(2 * ell + G.m(A.a0, r));
                HZ[r].flip(3 * ell + G.m(A.a2, r));
                // HZ row (1, r): CC col 1 gets R(B), RR gets L(A_{0,1})^T + L(A_{1,1})^T
                for (int t = 0; t < 3; ++t) HZ[ell + r].flip(ell + G.m(r, b[t]));
                HZ[ell + r].flip(2 * ell + r);
                HZ[ell + r].flip(3 * ell + r); HZ[ell + r].flip(3 * ell + G.m(A.a3, r));
            }
            int rx = f2_rank(HX, n);
            int rz = f2_rank(HZ, n);
            int k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = G.name + " LP2x2 A=(" + std::to_string(A.a0) + "," + std::to_string(A.a2) +
                               "," + std::to_string(A.a3) + ") B=(0," + std::to_string(B.b1) + "," + std::to_string(B.b2) + ")";
            maybe_record_champion("LP2x2-w6", desc, G.abelian, n, k, HX, HZ, Q_floor, 18, 90, rng);
        }
    }
}

// ============================================================================
// FAMILY 4C: ULTRA-SPARSE (5, 6)-WEIGHT LIFTED PRODUCT 2x3 x 1x1 (n = 5*ell!)
//   H_X has weight 6, H_Z has weight 5 (STRICTLY SPARSER THAN GROSS CODE!!)
//   A = [[1, 1, 1], [1, a1, a2]], B = [1 + b1 + b2]
// ============================================================================
static void run_lp_2x3_on_group(const FiniteGroup& G, double Q_floor, int k_min, uint64_t seed) {
    int ell = G.ord;
    int n = 5 * ell;
    if (n > 400 || ell < 24) return;
    std::mt19937_64 rng(seed);

    // Pre-filter singular B with nullity >= k_min (since A is 2x3, k >= nullity(B) automatically!!)
    struct SingB { int b1, b2, nullity, d_cl; };
    std::vector<SingB> singB;
    int d_cl_min = (n >= 200) ? 10 : 8;
    for (int b1 = 1; b1 < ell; ++b1) {
        for (int b2 = b1 + 1; b2 < ell; ++b2) {
            std::vector<Bits> RB(ell);
            for (int r = 0; r < ell; ++r) {
                RB[r].flip(r); RB[r].flip(G.m(r, b1)); RB[r].flip(G.m(r, b2));
            }
            int nl = ell - f2_rank(RB, ell);
            if (nl < std::max(4, k_min / 2)) continue;
            int dcl = classical_isd_ub(RB, ell, 12, d_cl_min, rng);
            if (dcl >= d_cl_min) singB.push_back({b1, b2, nl, dcl});
        }
    }
    if (singB.empty()) return;
    std::sort(singB.begin(), singB.end(), [](const SingB& x, const SingB& y) {
        return x.d_cl * x.nullity > y.d_cl * y.nullity;
    });
    if (singB.size() > 20) singB.resize(20);

    // Filter 2x3 matrices A = [[0,0,0],[0,a1,a2]] for HIGH classical distance d(ker(A)) >= 8!
    struct GoodA { int a1, a2, d_cl; };
    std::vector<GoodA> goodA;
    for (int a1 = 1; a1 < ell; ++a1) {
        int ia1 = G.inv[a1];
        for (int a2 = a1 + 1; a2 < ell; ++a2) {
            int ia2 = G.inv[a2];
            std::vector<Bits> LA(2 * ell);
            for (int r = 0; r < ell; ++r) {
                LA[r].flip(r); LA[r].flip(ell + r); LA[r].flip(2 * ell + r);
                LA[ell + r].flip(r); LA[ell + r].flip(ell + G.m(ia1, r)); LA[ell + r].flip(2 * ell + G.m(ia2, r));
            }
            int dcl = classical_isd_ub(LA, 3 * ell, 8, d_cl_min, rng);
            if (dcl >= d_cl_min) goodA.push_back({a1, a2, dcl});
            if (goodA.size() >= 120) break;
        }
        if (goodA.size() >= 120) break;
    }
    if (goodA.empty()) return;

    for (const auto& A : goodA) {
        int ia1 = G.inv[A.a1], ia2 = G.inv[A.a2];
        for (const auto& B : singB) {
            int b[3] = {0, B.b1, B.b2};
            int ib[3] = {0, G.inv[B.b1], G.inv[B.b2]};
            // HX: 2*ell rows, weight 6; HZ: 3*ell rows, weight 5!
            std::vector<Bits> HX(2 * ell), HZ(3 * ell);
            for (int r = 0; r < ell; ++r) {
                HX[r].flip(r); HX[r].flip(ell + r); HX[r].flip(2 * ell + r);
                for (int t = 0; t < 3; ++t) HX[r].flip(3 * ell + G.m(r, ib[t]));
                HX[ell + r].flip(r); HX[ell + r].flip(ell + G.m(ia1, r)); HX[ell + r].flip(2 * ell + G.m(ia2, r));
                for (int t = 0; t < 3; ++t) HX[ell + r].flip(4 * ell + G.m(r, ib[t]));

                for (int jA = 0; jA < 3; ++jA) {
                    int row = jA * ell + r;
                    for (int t = 0; t < 3; ++t) HZ[row].flip(jA * ell + G.m(r, b[t]));
                    HZ[row].flip(3 * ell + r); // A_{0, jA} = 0
                    int g = (jA == 0) ? 0 : (jA == 1 ? A.a1 : A.a2);
                    HZ[row].flip(4 * ell + G.m(g, r));
                }
            }
            int rx = f2_rank(HX, n);
            int rz = f2_rank(HZ, n);
            int k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = G.name + " LP2x3 A=(0," + std::to_string(A.a1) + "," + std::to_string(A.a2) +
                               ") B=(0," + std::to_string(B.b1) + "," + std::to_string(B.b2) + ")";
            maybe_record_champion("LP2x3-w56", desc, G.abelian, n, k, HX, HZ, Q_floor, 18, 90, rng);
        }
    }
}

// ============================================================================
// FAMILY 5: BONUS WEIGHT-8 NON-ABELIAN 2BGA (beating [[144, 16, 12]], Q=16.0!)
// ============================================================================
static void run_2bga_weight8_on_group(const FiniteGroup& G, double Q_floor, int k_min, int samples, uint64_t seed) {
    int ell = G.ord, n = 2 * ell;
    if (n > 240) return;
    std::mt19937_64 rng(seed);
    int need_null = std::max(4, k_min / 2);

    std::vector<std::array<int, 3>> singL, singR;
    for (int s = 0; s < samples && (singL.size() < 200 || singR.size() < 200); ++s) {
        int a1 = 1 + (rng() % (ell - 1));
        int a2 = 1 + (rng() % (ell - 1));
        int a3 = 1 + (rng() % (ell - 1));
        if (a1 == a2 || a1 == a3 || a2 == a3) continue;
        if (singL.size() < 200) {
            int i1 = G.inv[a1], i2 = G.inv[a2], i3 = G.inv[a3];
            std::vector<Bits> LA(ell);
            for (int r = 0; r < ell; ++r) {
                LA[r].flip(r); LA[r].flip(G.m(i1, r)); LA[r].flip(G.m(i2, r)); LA[r].flip(G.m(i3, r));
            }
            if (ell - f2_rank(LA, ell) >= need_null) singL.push_back({a1, a2, a3});
        }
        if (!G.abelian && singR.size() < 200) {
            std::vector<Bits> RB(ell);
            for (int r = 0; r < ell; ++r) {
                RB[r].flip(r); RB[r].flip(G.m(r, a1)); RB[r].flip(G.m(r, a2)); RB[r].flip(G.m(r, a3));
            }
            if (ell - f2_rank(RB, ell) >= need_null) singR.push_back({a1, a2, a3});
        }
    }
    if (G.abelian) singR = singL;
    if (singL.empty() || singR.empty()) return;

    int tested = 0;
    for (size_t i = 0; i < singL.size() && tested < 25000; ++i) {
        auto A = singL[i];
        int ia1 = G.inv[A[0]], ia2 = G.inv[A[1]], ia3 = G.inv[A[2]];
        for (size_t j = 0; j < singR.size() && tested < 25000; ++j) {
            tested++;
            auto B = singR[j];
            int ib1 = G.inv[B[0]], ib2 = G.inv[B[1]], ib3 = G.inv[B[2]];
            std::vector<Bits> HX(ell), HZ(ell);
            for (int r = 0; r < ell; ++r) {
                HX[r].flip(r); HX[r].flip(G.m(ia1, r)); HX[r].flip(G.m(ia2, r)); HX[r].flip(G.m(ia3, r));
                HX[r].flip(ell + r); HX[r].flip(ell + G.m(r, ib1)); HX[r].flip(ell + G.m(r, ib2)); HX[r].flip(ell + G.m(r, ib3));
                HZ[r].flip(r); HZ[r].flip(G.m(r, B[0])); HZ[r].flip(G.m(r, B[1])); HZ[r].flip(G.m(r, B[2]));
                HZ[r].flip(ell + r); HZ[r].flip(ell + G.m(A[0], r)); HZ[r].flip(ell + G.m(A[1], r)); HZ[r].flip(ell + G.m(A[2], r));
            }
            int rx = f2_rank(HX, n);
            int rz = f2_rank(HZ, n);
            int k = n - rx - rz;
            if (k < k_min) continue;
            std::string desc = G.name + " w8 A=(0," + std::to_string(A[0]) + "," + std::to_string(A[1]) + "," + std::to_string(A[2]) +
                               ") B=(0," + std::to_string(B[0]) + "," + std::to_string(B[1]) + "," + std::to_string(B[2]) + ")";
            maybe_record_champion("2BGA-w8", desc, G.abelian, n, k, HX, HZ, Q_floor, 16, 80, rng);
        }
    }
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    int n_threads = std::max(1u, std::thread::hardware_concurrency());
    printf("============================================================================================================\n");
    printf("PROJECT QUANTUM-FORGE — 5-FAMILY QUANTUM LDPC SUPER-ENGINE (%d CPU cores, 512-bit L1-aligned F_2 engine)\n", n_threads);
    printf("============================================================================================================\n");
    fflush(stdout);

    // Build core non-abelian & simple building blocks
    auto C2 = make_cyclic(2), C3 = make_cyclic(3), C4 = make_cyclic(4), C5 = make_cyclic(5);
    auto C6 = make_cyclic(6), C7 = make_cyclic(7), C8 = make_cyclic(8), C9 = make_cyclic(9);
    auto C10 = make_cyclic(10), C12 = make_cyclic(12), C14 = make_cyclic(14), C15 = make_cyclic(15);
    auto C18 = make_cyclic(18), C20 = make_cyclic(20), C24 = make_cyclic(24), C30 = make_cyclic(30);
    auto S3 = make_semidirect_cyclic(3, 2, 2);
    auto D4 = make_semidirect_cyclic(4, 2, 3);
    auto Q8 = make_dicyclic(2);
    auto A4 = make_perm_group("A4", 4, {{1, 2, 0, 3}, {1, 0, 3, 2}});
    auto S4 = make_perm_group("S4", 4, {{1, 2, 3, 0}, {1, 0, 2, 3}});
    auto SL23 = make_mat2_modp("SL2_3", 3, {{1, 1, 0, 1}, {0, 2, 1, 0}});
    auto GL23 = make_mat2_modp("GL2_3", 3, {{1, 1, 0, 1}, {0, 2, 1, 0}, {2, 0, 0, 1}});
    auto A5 = make_perm_group("A5", 5, {{1, 2, 0, 3, 4}, {1, 2, 3, 4, 0}});
    auto S5 = make_perm_group("S5", 5, {{1, 2, 3, 4, 0}, {1, 0, 2, 3, 4}});
    auto A6 = make_perm_group("A6", 6, {{1, 2, 0, 3, 4, 5}, {0, 2, 3, 4, 5, 1}});
    assert(A6.ord == 360);
    auto F21 = make_semidirect_cyclic(7, 3, 2);
    auto AGL1_8 = make_agl1_8();
    auto AGL1_9 = make_agl1_9();
    auto PSL27 = make_psl2_7();
    auto PGL27 = make_pgl2_7();
    auto PSL28 = make_psl2_8();

    printf("[Init] Core simple & non-abelian groups verified: A5(60), S5(120), PSL2_7(168), PGL2_7(336), A6(360), PSL2_8(504)\n");
    fflush(stdout);

    // =========================================================================
    // BUILD WORK QUEUE OF ALL 5 FAMILIES!
    // =========================================================================
    std::vector<std::function<void(uint64_t)>> jobs;

    // --- [F1] CYCLIC & TWISTED-TORUS WEIGHT-6 2BGA (ell = 30..180 -> n = 60..360!) ---
    std::vector<int> cyclic_ells = {
        36, 42, 45, 48, 54, 60, 63, 64, 66, 70, 72, 75, 78, 80, 84, 90, 96, 98,
        102, 105, 108, 112, 114, 120, 126, 127, 128, 132, 135, 140, 144, 150,
        156, 160, 162, 168, 174, 180
    };
    for (int ell : cyclic_ells) {
        jobs.push_back([ell](uint64_t seed) {
            auto G = make_cyclic(ell);
            int k_min = (ell <= 64) ? 6 : 8;
            double Q_fl = (ell <= 50) ? 7.5 : ((ell <= 75) ? 10.5 : 13.0);
            run_2bga_weight6_on_group(G, "Cyclic-2BGA", Q_fl, k_min, 40000, seed);
            run_2bga_2plus4_on_group(G, Q_fl, k_min, 8000, seed + 777);
        });
    }

    // --- [F2] NON-ABELIAN WEIGHT-6 2BGA (lowered k_min >= 6, rich groups!) ---
    std::vector<FiniteGroup> na_groups;
    auto add_na = [&](FiniteGroup g) {
        if (g.ord >= 36 && g.ord <= 180 && !g.abelian) na_groups.push_back(std::move(g));
    };
    add_na(make_direct_product(A4, C3)); add_na(make_direct_product(A4, C4));
    add_na(make_direct_product(A4, C5)); add_na(make_direct_product(A4, C6));
    add_na(make_direct_product(A4, C7)); add_na(make_direct_product(A4, C8));
    add_na(make_direct_product(A4, C10)); add_na(make_direct_product(A4, C12));
    add_na(make_direct_product(A4, C15));
    add_na(make_direct_product(S4, C2)); add_na(make_direct_product(S4, C3));
    add_na(make_direct_product(S4, C4)); add_na(make_direct_product(S4, C5));
    add_na(make_direct_product(S4, C6)); add_na(make_direct_product(S4, C7));
    add_na(make_direct_product(SL23, C2)); add_na(make_direct_product(SL23, C3));
    add_na(make_direct_product(SL23, C4)); add_na(make_direct_product(SL23, C5));
    add_na(make_direct_product(SL23, C6)); add_na(make_direct_product(SL23, C7));
    add_na(GL23); add_na(make_direct_product(GL23, C2)); add_na(make_direct_product(GL23, C3));
    add_na(A5); add_na(make_direct_product(A5, C2)); add_na(make_direct_product(A5, C3));
    add_na(S5);
    add_na(AGL1_8); add_na(make_direct_product(AGL1_8, C2)); add_na(make_direct_product(AGL1_8, C3));
    add_na(AGL1_9); add_na(make_direct_product(AGL1_9, C2));
    add_na(PSL27);
    add_na(make_direct_product(F21, C3)); add_na(make_direct_product(F21, C4));
    add_na(make_direct_product(F21, C6)); add_na(make_direct_product(F21, C7)); add_na(make_direct_product(F21, C8));
    add_na(make_direct_product(Q8, C9)); add_na(make_direct_product(Q8, C12)); add_na(make_direct_product(Q8, C15));
    add_na(make_direct_product(Q8, C18));
    add_na(make_direct_product(S3, C12)); add_na(make_direct_product(S3, C14)); add_na(make_direct_product(S3, C15));
    add_na(make_direct_product(S3, C18)); add_na(make_direct_product(S3, C20)); add_na(make_direct_product(S3, C24));
    add_na(make_direct_product(S3, C30));
    // Auto-enumerate valid semidirect products Z_a : Z_b of order 60..180!
    for (int a : {12, 15, 18, 20, 21, 24, 28, 30, 36, 40, 42, 45, 48, 60, 72, 90}) {
        for (int b : {2, 3, 4, 5, 6}) {
            int ord = a * b;
            if (ord < 48 || ord > 180) continue;
            for (int r = 2; r < a; ++r) {
                int p = 1;
                for (int j = 0; j < b; ++j) p = (p * r) % a;
                if (p == 1) {
                    add_na(make_semidirect_cyclic(a, b, r));
                    break; // 1 representative non-trivial twist per (a,b) to keep fast
                }
            }
        }
    }
    for (const auto& G : na_groups) {
        jobs.push_back([G](uint64_t seed) {
            int k_min = (G.ord <= 64) ? 6 : 8;
            double Q_fl = (G.ord <= 50) ? 7.5 : ((G.ord <= 75) ? 10.5 : 13.0);
            run_2bga_weight6_on_group(G, "NA-2BGA", Q_fl, k_min, 35000, seed);
            run_2bga_2plus4_on_group(G, Q_fl, k_min, 6000, seed + 999);
        });
    }

    // --- [F3] COSET LIFTED PRODUCT (CLP) CODES FROM NON-NORMAL SUBGROUPS H <= G!! ---
    std::vector<CosetSystem> clp_systems;
    auto harvest_nonnormal_subgroups = [&](const FiniteGroup& G, int max_cs_per_group) {
        // Test ALL cyclic subgroups <g> (distinct orders) + dihedral/small 2-gen subgroups!
        std::set<std::pair<int, int>> seen_mq;
        int added = 0;
        // 1. All cyclic subgroups <g>
        for (int g = 1; g < G.ord && added < max_cs_per_group; ++g) {
            auto H = generate_subgroup(G, {g});
            int hsz = (int)H.size();
            if (hsz < 2 || hsz > G.ord / 24) continue;
            CosetSystem cs;
            if (build_coset_system(G, H, "C" + std::to_string(hsz) + "_" + std::to_string(g), cs)) {
                auto key = std::make_pair(cs.m, cs.q);
                if (!seen_mq.count(key)) {
                    seen_mq.insert(key);
                    clp_systems.push_back(std::move(cs));
                    added++;
                }
            }
        }
        // 2. Sample 2-generator non-normal subgroups <g1, g2> (finds V4, S3, D4, D5, A4, F21, AGL1_8!)
        std::mt19937 rng2(1000 + G.ord);
        for (int t = 0; t < 250 && added < max_cs_per_group + 4; ++t) {
            int g1 = 1 + (rng2() % (G.ord - 1));
            int g2 = 1 + (rng2() % (G.ord - 1));
            if (g1 == g2) continue;
            auto H = generate_subgroup(G, {g1, g2});
            int hsz = (int)H.size();
            if (hsz < 4 || hsz > G.ord / 24) continue;
            CosetSystem cs;
            if (build_coset_system(G, H, "H" + std::to_string(hsz) + "_" + std::to_string(t), cs)) {
                auto key = std::make_pair(cs.m, cs.q);
                if (!seen_mq.count(key)) {
                    seen_mq.insert(key);
                    clp_systems.push_back(std::move(cs));
                    added++;
                }
            }
        }
    };

    // Simple & high-expansion groups for CLP!
    harvest_nonnormal_subgroups(S5, 6);
    harvest_nonnormal_subgroups(PSL27, 8);
    harvest_nonnormal_subgroups(PGL27, 8);
    harvest_nonnormal_subgroups(A6, 8);
    harvest_nonnormal_subgroups(PSL28, 8);
    harvest_nonnormal_subgroups(AGL1_8, 4);
    harvest_nonnormal_subgroups(AGL1_9, 4);
    // Direct products with C_r (produces BOTH untwisted AND diagonal-twisted non-normal subgroups!!):
    for (int r : {2, 3, 4, 5, 6}) {
        auto Cr = make_cyclic(r);
        harvest_nonnormal_subgroups(make_direct_product(S4, Cr), 5);
        harvest_nonnormal_subgroups(make_direct_product(A5, Cr), 6);
        harvest_nonnormal_subgroups(make_direct_product(GL23, Cr), 5);
    }
    for (int r : {2, 3}) {
        auto Cr = make_cyclic(r);
        harvest_nonnormal_subgroups(make_direct_product(S5, Cr), 5);
        harvest_nonnormal_subgroups(make_direct_product(PSL27, Cr), 5);
    }
    for (int r : {6, 8, 9, 10, 12}) {
        auto Cr = make_cyclic(r);
        harvest_nonnormal_subgroups(make_direct_product(S3, Cr), 4);
        harvest_nonnormal_subgroups(make_direct_product(A4, Cr), 4);
    }
    printf("[Init] Harvested %zu distinct non-normal Coset Lifted Product (CLP) systems!\n", clp_systems.size());
    for (size_t i = 0; i < std::min(clp_systems.size(), (size_t)12); ++i) {
        printf("         CLP[%zu]: %s (n=%d)\n", i, clp_systems[i].name.c_str(), 2 * clp_systems[i].m);
    }
    fflush(stdout);

    for (const auto& cs : clp_systems) {
        jobs.push_back([cs](uint64_t seed) {
            int k_min = (cs.m <= 64) ? 6 : 8;
            double Q_fl = (cs.m <= 50) ? 7.5 : ((cs.m <= 75) ? 10.5 : 13.0);
            run_clp_weight6(cs, Q_fl, k_min, 15000, seed);
        });
    }

    // --- [F4] QUASI-CYCLIC & NON-ABELIAN LIFTED PRODUCTS OF CHECK WEIGHT <= 6 ---
    // 3x3 x 1x1 (n = 6*ell, ell = 18..64), 2x2 x 1x1 (n = 4*ell, ell = 24..96), 2x3 x 1x1 (n = 5*ell, ell = 24..72)!
    std::vector<FiniteGroup> lp_groups;
    for (int ell : {18, 20, 21, 24, 28, 30, 32, 36, 40, 42, 45, 48, 54, 56, 60, 63, 64, 72}) {
        lp_groups.push_back(make_cyclic(ell));
    }
    lp_groups.push_back(S4);
    lp_groups.push_back(SL23);
    lp_groups.push_back(GL23);
    lp_groups.push_back(A5);
    lp_groups.push_back(F21);
    lp_groups.push_back(AGL1_8);
    lp_groups.push_back(AGL1_9);
    lp_groups.push_back(make_direct_product(A4, C2));
    lp_groups.push_back(make_direct_product(A4, C3));
    lp_groups.push_back(make_direct_product(A4, C4));
    lp_groups.push_back(make_direct_product(A4, C5));
    lp_groups.push_back(make_direct_product(S3, C4));
    lp_groups.push_back(make_direct_product(S3, C5));
    lp_groups.push_back(make_direct_product(S3, C6));
    lp_groups.push_back(make_direct_product(S3, C8));
    lp_groups.push_back(make_direct_product(S3, C10));
    lp_groups.push_back(make_direct_product(Q8, C3));
    lp_groups.push_back(make_direct_product(Q8, C4));
    lp_groups.push_back(make_direct_product(Q8, C6));

    for (const auto& G : lp_groups) {
        jobs.push_back([G](uint64_t seed) {
            if (6 * G.ord <= 432) {
                double Q_fl = (6 * G.ord <= 150) ? 10.0 : 13.0;
                run_lp_3x3_on_group(G, Q_fl, 8, 8000, seed);
            }
            if (4 * G.ord <= 432 && G.ord >= 24) {
                double Q_fl = (4 * G.ord <= 150) ? 10.0 : 13.0;
                run_lp_2x2_on_group(G, Q_fl, 8, 8000, seed + 12345);
            }
            if (5 * G.ord <= 400 && G.ord >= 24) {
                double Q_fl = (5 * G.ord <= 150) ? 9.0 : 12.0;
                run_lp_2x3_on_group(G, Q_fl, 8, seed + 54321);
            }
        });
    }

    // --- [F5] BONUS WEIGHT-8 NON-ABELIAN 2BGA (n = 96..192 -> beat [[144, 16, 12]] Q=16.0!) ---
    std::vector<FiniteGroup> w8_groups = {
        GL23, A5, AGL1_8, AGL1_9,
        make_direct_product(A4, C4), make_direct_product(A4, C5), make_direct_product(A4, C6),
        make_direct_product(S4, C2), make_direct_product(S4, C3), make_direct_product(S4, C4),
        make_direct_product(SL23, C3), make_direct_product(SL23, C4),
        make_direct_product(Q8, C9), make_direct_product(S3, C12),
        make_cyclic(60), make_cyclic(72), make_cyclic(84), make_cyclic(96)
    };
    for (const auto& G : w8_groups) {
        jobs.push_back([G](uint64_t seed) {
            run_2bga_weight8_on_group(G, 14.0, 12, 12000, seed + 88888);
        });
    }

    printf("[Launch] Dispatching %zu parallel search jobs across %d Apple Silicon M5 cores...\n", jobs.size(), n_threads);
    fflush(stdout);

    std::atomic<size_t> next_job{0};
    std::atomic<size_t> done_jobs{0};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            while (true) {
                size_t idx = next_job.fetch_add(1);
                if (idx >= jobs.size()) break;
                jobs[idx](0x9E3779B97F4A7C15ULL * (idx + 1) + tid * 1337ULL);
                size_t d = done_jobs.fetch_add(1) + 1;
                if (d % 40 == 0 || d == jobs.size()) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    printf("  [Progress] %zu / %zu jobs complete (%.1fs, %zu Pareto hits)\n",
                           d, jobs.size(), sec, g_champions.size());
                    fflush(stdout);
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::sort(g_champions.begin(), g_champions.end(), [](const Champion& a, const Champion& b) {
        if (std::max(a.max_wx, a.max_wz) != std::max(b.max_wx, b.max_wz))
            return std::max(a.max_wx, a.max_wz) < std::max(b.max_wx, b.max_wz);
        if (std::abs(a.Q - b.Q) > 1e-6) return a.Q > b.Q;
        return a.n < b.n;
    });

    printf("\n============================================================================================================\n");
    printf("SUPER-ENGINE COMPLETE in %.2fs! Total Pareto Hits: %zu\n", elapsed, g_champions.size());
    printf("============================================================================================================\n");
    printf("%-4s | %-11s | %-30s | %-5s | %-14s | %-7s | %-9s\n",
           "Rank", "Family", "Description", "Wt", "[[n, k, <=d]]", "Q", "c4(X,Z)");
    printf("------------------------------------------------------------------------------------------------------------\n");
    for (size_t i = 0; i < std::min(g_champions.size(), (size_t)40); ++i) {
        const auto& c = g_champions[i];
        printf("#%-3zu | %-11s | %-30.30s | (%d,%d) | [[%3d,%2d,<=%2d]] | %7.2f | (%d,%d)\n",
               i + 1, c.family.c_str(), c.desc.c_str(), c.max_wx, c.max_wz, c.n, c.k, c.d_ub, c.Q, c.c4_x, c.c4_z);
    }

    // Save top 60 diverse Pareto champions with EXACT sparse HX_rows & HZ_rows to JSON!
    std::vector<const Champion*> to_save;
    std::set<std::tuple<int, int, int, std::string>> saved_keys;
    for (const auto& c : g_champions) {
        auto key = std::make_tuple(std::max(c.max_wx, c.max_wz), c.n, c.k, c.family);
        if (saved_keys.count(key)) continue;
        saved_keys.insert(key);
        to_save.push_back(&c);
        if (to_save.size() >= 80) break;
    }

    std::ofstream fout("qldpc_super_champions.json");
    fout << "{\n  \"elapsed_sec\": " << std::fixed << std::setprecision(2) << elapsed << ",\n";
    fout << "  \"total_hits\": " << g_champions.size() << ",\n";
    fout << "  \"champions\": [\n";
    for (size_t i = 0; i < to_save.size(); ++i) {
        const auto& c = *to_save[i];
        fout << "    {\n";
        fout << "      \"family\": \"" << c.family << "\",\n";
        fout << "      \"desc\": \"" << c.desc << "\",\n";
        fout << "      \"abelian\": " << (c.abelian ? "true" : "false") << ",\n";
        fout << "      \"n\": " << c.n << ", \"k\": " << c.k << ", \"d_ub\": " << c.d_ub
             << ", \"dx_ub\": " << c.dx_ub << ", \"dz_ub\": " << c.dz_ub << ",\n";
        fout << "      \"max_wx\": " << c.max_wx << ", \"max_wz\": " << c.max_wz
             << ", \"c4_x\": " << c.c4_x << ", \"c4_z\": " << c.c4_z << ",\n";
        fout << "      \"Q\": " << std::fixed << std::setprecision(4) << c.Q << ",\n";
        fout << "      \"HX_rows\": [";
        for (size_t r = 0; r < c.hx_rows.size(); ++r) {
            if (r) fout << ",";
            fout << "[";
            for (size_t j = 0; j < c.hx_rows[r].size(); ++j) {
                if (j) fout << ",";
                fout << c.hx_rows[r][j];
            }
            fout << "]";
        }
        fout << "],\n";
        fout << "      \"HZ_rows\": [";
        for (size_t r = 0; r < c.hz_rows.size(); ++r) {
            if (r) fout << ",";
            fout << "[";
            for (size_t j = 0; j < c.hz_rows[r].size(); ++j) {
                if (j) fout << ",";
                fout << c.hz_rows[r][j];
            }
            fout << "]";
        }
        fout << "]\n    }" << (i + 1 < to_save.size() ? "," : "") << "\n";
    }
    fout << "  ]\n}\n";
    fout.close();
    printf("\nSaved %zu top Pareto champions with exact sparse parity-check matrices -> qldpc_super_champions.json\n", to_save.size());
    return 0;
}
