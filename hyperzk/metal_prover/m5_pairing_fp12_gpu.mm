// ============================================================================
// m5_pairing_fp12_gpu.mm — Apple M5 Metal 4 GPU Batched 381-bit BLS12-381 &
// 254-bit BN254 F_{p^12} Pairing Arithmetic:
//   Zero-Div3 Imaginary-Point Toom-3 (45/30 muls, Z3-proved!) vs Karatsuba (54/36 muls)
// ============================================================================
// Lifts our Z3-proved Zero-Div3 Imaginary-Point Toom-3 (`algosynth_zk`) straight onto
// the 10-core Apple M5 Metal 4 GPU using zero-copy unified memory, pass-by-reference
// register-efficient 32-bit CIOS Montgomery arithmetic (`8x u32` BN254, `12x u32` BLS12-381),
// and branchless 1-bit `div2` shifts (ZERO `div3`!).
//
// Compile:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//           m5_pairing_fp12_gpu.mm -o m5_pairing_fp12_gpu
// ============================================================================

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// BN254 p (254-bit, 8 limbs)
static constexpr uint32_t BN254_P[8] = {
    0xd87cfd47u, 0x3c208c16u, 0x6871ca8du, 0x97816a91u,
    0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u
};
// BLS12-381 p (381-bit, 12 limbs)
static constexpr uint32_t BLS_P[12] = {
    0xffffaaabu, 0xb9feffffu, 0xb153ffffu, 0x1eabfffeu,
    0xf6b0f624u, 0x6730d2a0u, 0xf38512bfu, 0x64774b84u,
    0x434bacd7u, 0x4b1ba7b6u, 0x397fe69au, 0x1a0111eau
};

static uint32_t compute_inv_neg_p0(uint32_t p0) {
    uint32_t inv = 1u;
    for (int i = 0; i < 5; ++i) inv = inv * (2u - p0 * inv);
    return (uint32_t)(0u - inv);
}

// ============================================================================
// Exact CPU Reference (8 limbs BN254, 12 limbs BLS12-381)
// ============================================================================
template <int L> struct Fp   { uint32_t d[L]; };
template <int L> struct Fp2  { Fp<L> c0, c1; };
template <int L> struct Fp6  { Fp2<L> c0, c1, c2; };
template <int L> struct Fp12 { Fp6<L> c0, c1; };

template <int L>
static inline bool fp_gte(const Fp<L>& a, const uint32_t* p) {
    for (int i = L - 1; i >= 0; --i) {
        if (a.d[i] != p[i]) return a.d[i] > p[i];
    }
    return true;
}

template <int L>
static inline Fp<L> fp_add(const Fp<L>& a, const Fp<L>& b, const uint32_t* p) {
    Fp<L> r;
    uint64_t c = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t s = (uint64_t)a.d[i] + b.d[i] + c;
        r.d[i] = (uint32_t)s; c = s >> 32;
    }
    if (c || fp_gte<L>(r, p)) {
        uint64_t br = 0;
        for (int i = 0; i < L; ++i) {
            uint64_t lhs = r.d[i], rhs = (uint64_t)p[i] + br;
            if (lhs >= rhs) { r.d[i] = (uint32_t)(lhs - rhs); br = 0; }
            else { r.d[i] = (uint32_t)((1ULL << 32) + lhs - rhs); br = 1; }
        }
    }
    return r;
}

template <int L>
static inline Fp<L> fp_sub(const Fp<L>& a, const Fp<L>& b, const uint32_t* p) {
    Fp<L> r;
    uint64_t br = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t lhs = a.d[i], rhs = (uint64_t)b.d[i] + br;
        if (lhs >= rhs) { r.d[i] = (uint32_t)(lhs - rhs); br = 0; }
        else { r.d[i] = (uint32_t)((1ULL << 32) + lhs - rhs); br = 1; }
    }
    if (br) {
        uint64_t c = 0;
        for (int i = 0; i < L; ++i) {
            uint64_t s = (uint64_t)r.d[i] + p[i] + c;
            r.d[i] = (uint32_t)s; c = s >> 32;
        }
    }
    return r;
}

template <int L>
static inline Fp<L> fp_div2(const Fp<L>& a, const uint32_t* p) {
    Fp<L> t = a;
    if (t.d[0] & 1u) {
        uint64_t c = 0;
        for (int i = 0; i < L; ++i) {
            uint64_t s = (uint64_t)t.d[i] + p[i] + c;
            t.d[i] = (uint32_t)s; c = s >> 32;
        }
    }
    Fp<L> r;
    for (int i = 0; i < L - 1; ++i) r.d[i] = (t.d[i] >> 1) | (t.d[i + 1] << 31);
    r.d[L - 1] = t.d[L - 1] >> 1;
    return r;
}

template <int L>
static inline Fp<L> fp_mul(const Fp<L>& a, const Fp<L>& b, const uint32_t* p, uint32_t mu) {
    uint32_t t[L + 1] = {};
    for (int i = 0; i < L; ++i) {
        uint64_t c = 0, ai = a.d[i];
        for (int j = 0; j < L; ++j) {
            uint64_t s = ai * b.d[j] + t[j] + c;
            t[j] = (uint32_t)s; c = s >> 32;
        }
        uint64_t top = (uint64_t)t[L] + c;
        t[L] = (uint32_t)top;
        uint32_t m = t[0] * mu;
        uint64_t c2 = ((uint64_t)t[0] + (uint64_t)m * p[0]) >> 32;
        for (int j = 1; j < L; ++j) {
            uint64_t s = (uint64_t)t[j] + (uint64_t)m * p[j] + c2;
            t[j - 1] = (uint32_t)s; c2 = s >> 32;
        }
        uint64_t s_last = (uint64_t)t[L] + c2;
        t[L - 1] = (uint32_t)s_last;
        t[L] = (uint32_t)(s_last >> 32);
    }
    Fp<L> r;
    for (int i = 0; i < L; ++i) r.d[i] = t[i];
    if (t[L] || fp_gte<L>(r, p)) {
        uint64_t br = 0;
        for (int i = 0; i < L; ++i) {
            uint64_t lhs = r.d[i], rhs = (uint64_t)p[i] + br;
            if (lhs >= rhs) { r.d[i] = (uint32_t)(lhs - rhs); br = 0; }
            else { r.d[i] = (uint32_t)((1ULL << 32) + lhs - rhs); br = 1; }
        }
    }
    return r;
}

template <int L, int XI_RE> static inline Fp2<L> fp2_add(Fp2<L> a, Fp2<L> b, const uint32_t* p) { return {fp_add<L>(a.c0,b.c0,p), fp_add<L>(a.c1,b.c1,p)}; }
template <int L, int XI_RE> static inline Fp2<L> fp2_sub(Fp2<L> a, Fp2<L> b, const uint32_t* p) { return {fp_sub<L>(a.c0,b.c0,p), fp_sub<L>(a.c1,b.c1,p)}; }
template <int L, int XI_RE> static inline Fp2<L> fp2_div2(Fp2<L> a, const uint32_t* p) { return {fp_div2<L>(a.c0,p), fp_div2<L>(a.c1,p)}; }
template <int L, int XI_RE> static inline Fp2<L> fp2_mul_i(Fp2<L> a, const uint32_t* p) { Fp<L> z{}; return {fp_sub<L>(z,a.c1,p), a.c0}; }
template <int L, int XI_RE> static inline Fp2<L> fp2_mul_mi(Fp2<L> a, const uint32_t* p) { Fp<L> z{}; return {a.c1, fp_sub<L>(z,a.c0,p)}; }
template <int L, int XI_RE> static inline Fp2<L> fp2_mul_xi(Fp2<L> a, const uint32_t* p) {
    if constexpr (XI_RE == 1) return {fp_sub<L>(a.c0,a.c1,p), fp_add<L>(a.c0,a.c1,p)};
    else {
        auto m9 = [&](Fp<L> x) { Fp<L> x2=fp_add<L>(x,x,p), x4=fp_add<L>(x2,x2,p), x8=fp_add<L>(x4,x4,p); return fp_add<L>(x8,x,p); };
        return {fp_sub<L>(m9(a.c0), a.c1, p), fp_add<L>(a.c0, m9(a.c1), p)};
    }
}
template <int L, int XI_RE> static inline Fp2<L> fp2_mul(Fp2<L> a, Fp2<L> b, const uint32_t* p, uint32_t mu) {
    Fp<L> aa = fp_mul<L>(a.c0, b.c0, p, mu);
    Fp<L> bb = fp_mul<L>(a.c1, b.c1, p, mu);
    Fp<L> ab = fp_mul<L>(fp_add<L>(a.c0,a.c1,p), fp_add<L>(b.c0,b.c1,p), p, mu);
    return {fp_sub<L>(aa,bb,p), fp_sub<L>(fp_sub<L>(ab,aa,p),bb,p)};
}
template <int L, int XI_RE> static inline Fp6<L> fp6_add(Fp6<L> a, Fp6<L> b, const uint32_t* p) { return {fp2_add<L,XI_RE>(a.c0,b.c0,p), fp2_add<L,XI_RE>(a.c1,b.c1,p), fp2_add<L,XI_RE>(a.c2,b.c2,p)}; }
template <int L, int XI_RE> static inline Fp6<L> fp6_sub(Fp6<L> a, Fp6<L> b, const uint32_t* p) { return {fp2_sub<L,XI_RE>(a.c0,b.c0,p), fp2_sub<L,XI_RE>(a.c1,b.c1,p), fp2_sub<L,XI_RE>(a.c2,b.c2,p)}; }
template <int L, int XI_RE> static inline Fp6<L> fp6_mul_v(Fp6<L> a, const uint32_t* p) { return {fp2_mul_xi<L,XI_RE>(a.c2,p), a.c0, a.c1}; }

template <int L, int XI_RE>
static inline Fp6<L> fp6_mul_karatsuba(Fp6<L> a, Fp6<L> b, const uint32_t* p, uint32_t mu) {
    auto aa = fp2_mul<L,XI_RE>(a.c0, b.c0, p, mu);
    auto bb = fp2_mul<L,XI_RE>(a.c1, b.c1, p, mu);
    auto cc = fp2_mul<L,XI_RE>(a.c2, b.c2, p, mu);
    auto t1 = fp2_sub<L,XI_RE>(fp2_sub<L,XI_RE>(fp2_mul<L,XI_RE>(fp2_add<L,XI_RE>(a.c1,a.c2,p), fp2_add<L,XI_RE>(b.c1,b.c2,p), p, mu), bb, p), cc, p);
    auto r0 = fp2_add<L,XI_RE>(fp2_mul_xi<L,XI_RE>(t1,p), aa, p);
    auto t2 = fp2_sub<L,XI_RE>(fp2_sub<L,XI_RE>(fp2_mul<L,XI_RE>(fp2_add<L,XI_RE>(a.c0,a.c1,p), fp2_add<L,XI_RE>(b.c0,b.c1,p), p, mu), aa, p), bb, p);
    auto r1 = fp2_add<L,XI_RE>(fp2_mul_xi<L,XI_RE>(cc,p), t2, p);
    auto t3 = fp2_sub<L,XI_RE>(fp2_sub<L,XI_RE>(fp2_mul<L,XI_RE>(fp2_add<L,XI_RE>(a.c0,a.c2,p), fp2_add<L,XI_RE>(b.c0,b.c2,p), p, mu), aa, p), cc, p);
    auto r2 = fp2_add<L,XI_RE>(t3, bb, p);
    return {r0, r1, r2};
}

template <int L, int XI_RE>
static inline Fp6<L> fp6_mul_imag_toom3(Fp6<L> a, Fp6<L> b, const uint32_t* p, uint32_t mu) {
    auto a02 = fp2_add<L,XI_RE>(a.c0, a.c2, p), b02 = fp2_add<L,XI_RE>(b.c0, b.c2, p);
    auto p0 = fp2_mul<L,XI_RE>(a.c0, b.c0, p, mu);
    auto p1 = fp2_mul<L,XI_RE>(fp2_add<L,XI_RE>(a02, a.c1, p), fp2_add<L,XI_RE>(b02, b.c1, p), p, mu);
    auto pm = fp2_mul<L,XI_RE>(fp2_sub<L,XI_RE>(a02, a.c1, p), fp2_sub<L,XI_RE>(b02, b.c1, p), p, mu);
    auto pi = fp2_mul<L,XI_RE>(fp2_add<L,XI_RE>(fp2_sub<L,XI_RE>(a.c0, a.c2, p), fp2_mul_i<L,XI_RE>(a.c1, p), p),
                               fp2_add<L,XI_RE>(fp2_sub<L,XI_RE>(b.c0, b.c2, p), fp2_mul_i<L,XI_RE>(b.c1, p), p), p, mu);
    auto pf = fp2_mul<L,XI_RE>(a.c2, b.c2, p, mu);
    auto s  = fp2_div2<L,XI_RE>(fp2_add<L,XI_RE>(p1, pm, p), p);
    auto d  = fp2_div2<L,XI_RE>(fp2_sub<L,XI_RE>(p1, pm, p), p);
    auto c04 = fp2_add<L,XI_RE>(p0, pf, p);
    auto c2 = fp2_sub<L,XI_RE>(s, c04, p);
    auto e  = fp2_mul_mi<L,XI_RE>(fp2_sub<L,XI_RE>(pi, fp2_sub<L,XI_RE>(c04, c2, p), p), p);
    auto c1 = fp2_div2<L,XI_RE>(fp2_add<L,XI_RE>(d, e, p), p);
    auto c3 = fp2_div2<L,XI_RE>(fp2_sub<L,XI_RE>(d, e, p), p);
    return {fp2_add<L,XI_RE>(p0, fp2_mul_xi<L,XI_RE>(c3, p), p),
            fp2_add<L,XI_RE>(c1, fp2_mul_xi<L,XI_RE>(pf, p), p), c2};
}

template <int L, int XI_RE, bool USE_TOOM3>
static inline Fp12<L> fp12_mul_cpu(Fp12<L> a, Fp12<L> b, const uint32_t* p, uint32_t mu) {
    auto m6 = [&](Fp6<L> x, Fp6<L> y) {
        if constexpr (USE_TOOM3) return fp6_mul_imag_toom3<L,XI_RE>(x, y, p, mu);
        else return fp6_mul_karatsuba<L,XI_RE>(x, y, p, mu);
    };
    auto aa = m6(a.c0, b.c0);
    auto bb = m6(a.c1, b.c1);
    auto ab = m6(fp6_add<L,XI_RE>(a.c0, a.c1, p), fp6_add<L,XI_RE>(b.c0, b.c1, p));
    return {fp6_add<L,XI_RE>(aa, fp6_mul_v<L,XI_RE>(bb, p), p),
            fp6_sub<L,XI_RE>(fp6_sub<L,XI_RE>(ab, aa, p), bb, p)};
}

template <int L, int XI_RE, bool USE_TOOM3>
static inline Fp12<L> fp12_sqr_cpu(Fp12<L> a, const uint32_t* p, uint32_t mu) {
    auto m6 = [&](Fp6<L> x, Fp6<L> y) {
        if constexpr (USE_TOOM3) return fp6_mul_imag_toom3<L,XI_RE>(x, y, p, mu);
        else return fp6_mul_karatsuba<L,XI_RE>(x, y, p, mu);
    };
    auto ab = m6(a.c0, a.c1);
    auto t  = m6(fp6_add<L,XI_RE>(a.c0, a.c1, p), fp6_add<L,XI_RE>(a.c0, fp6_mul_v<L,XI_RE>(a.c1, p), p));
    return {fp6_sub<L,XI_RE>(fp6_sub<L,XI_RE>(t, ab, p), fp6_mul_v<L,XI_RE>(ab, p), p),
            fp6_add<L,XI_RE>(ab, ab, p)};
}

// ============================================================================
// Metal 4 GPU Shader — Flat `uint` Buffers + Pass-by-Reference (Zero Stack-Alias Bugs!)
// ============================================================================
static const char* kPairingMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

#define DEFINE_CURVE_FP12(PFX, L, XI_RE)                                                   \
struct PFX##_Cfg { uint p[L]; uint mu; uint n; };                                          \
struct PFX##_Fp  { uint d[L]; };                                                           \
struct PFX##_Fp2 { PFX##_Fp c0, c1; };                                                     \
struct PFX##_Fp6 { PFX##_Fp2 c0, c1, c2; };                                                \
                                                                                           \
inline void PFX##_load_fp(thread PFX##_Fp& dst, device const uint* ptr) {                  \
    for (int i = 0; i < L; ++i) dst.d[i] = ptr[i];                                         \
}                                                                                          \
inline void PFX##_store_fp(device uint* ptr, thread const PFX##_Fp& src) {                 \
    for (int i = 0; i < L; ++i) ptr[i] = src.d[i];                                         \
}                                                                                          \
inline void PFX##_load_fp6(thread PFX##_Fp6& dst, device const uint* ptr) {                \
    PFX##_load_fp(dst.c0.c0, ptr + 0*L); PFX##_load_fp(dst.c0.c1, ptr + 1*L);              \
    PFX##_load_fp(dst.c1.c0, ptr + 2*L); PFX##_load_fp(dst.c1.c1, ptr + 3*L);              \
    PFX##_load_fp(dst.c2.c0, ptr + 4*L); PFX##_load_fp(dst.c2.c1, ptr + 5*L);              \
}                                                                                          \
inline void PFX##_store_fp6(device uint* ptr, thread const PFX##_Fp6& src) {               \
    PFX##_store_fp(ptr + 0*L, src.c0.c0); PFX##_store_fp(ptr + 1*L, src.c0.c1);            \
    PFX##_store_fp(ptr + 2*L, src.c1.c0); PFX##_store_fp(ptr + 3*L, src.c1.c1);            \
    PFX##_store_fp(ptr + 4*L, src.c2.c0); PFX##_store_fp(ptr + 5*L, src.c2.c1);            \
}                                                                                          \
inline bool PFX##_gte(thread const PFX##_Fp& a, constant uint* p) {                        \
    for (int i = L - 1; i >= 0; --i) {                                                     \
        if (a.d[i] != p[i]) return a.d[i] > p[i];                                          \
    }                                                                                      \
    return true;                                                                           \
}                                                                                          \
inline void PFX##_add(thread PFX##_Fp& r, thread const PFX##_Fp& a, thread const PFX##_Fp& b, constant uint* p) { \
    uint c = 0u;                                                                           \
    for (int i = 0; i < L; ++i) {                                                          \
        uint ai = a.d[i], bi = b.d[i];                                                     \
        uint s1 = ai + bi; uint c1 = uint(s1 < ai);                                        \
        uint s2 = s1 + c;  uint c2 = uint(s2 < s1);                                        \
        r.d[i] = s2; c = c1 + c2;                                                          \
    }                                                                                      \
    if (c != 0u || PFX##_gte(r, p)) {                                                      \
        uint br = 0u;                                                                      \
        for (int i = 0; i < L; ++i) {                                                      \
            uint ri = r.d[i], pi = p[i];                                                   \
            uint d1 = ri - pi; uint b1 = uint(ri < pi);                                    \
            uint d2 = d1 - br; uint b2 = uint(d1 < br);                                    \
            r.d[i] = d2; br = b1 + b2;                                                     \
        }                                                                                  \
    }                                                                                      \
}                                                                                          \
inline void PFX##_sub(thread PFX##_Fp& r, thread const PFX##_Fp& a, thread const PFX##_Fp& b, constant uint* p) { \
    uint br = 0u;                                                                          \
    for (int i = 0; i < L; ++i) {                                                          \
        uint ai = a.d[i], bi = b.d[i];                                                     \
        uint d1 = ai - bi; uint b1 = uint(ai < bi);                                        \
        uint d2 = d1 - br; uint b2 = uint(d1 < br);                                        \
        r.d[i] = d2; br = b1 + b2;                                                         \
    }                                                                                      \
    if (br != 0u) {                                                                        \
        uint c = 0u;                                                                       \
        for (int i = 0; i < L; ++i) {                                                      \
            uint ri = r.d[i], pi = p[i];                                                   \
            uint s1 = ri + pi; uint c1 = uint(s1 < ri);                                    \
            uint s2 = s1 + c;  uint c2 = uint(s2 < s1);                                    \
            r.d[i] = s2; c = c1 + c2;                                                      \
        }                                                                                  \
    }                                                                                      \
}                                                                                          \
inline void PFX##_div2(thread PFX##_Fp& r, thread const PFX##_Fp& a, constant uint* p) {   \
    uint mask = 0u - (a.d[0] & 1u);                                                        \
    uint tmp[L];                                                                           \
    uint c = 0u;                                                                           \
    for (int i = 0; i < L; ++i) {                                                          \
        uint ai = a.d[i], pi = p[i] & mask;                                                \
        uint s1 = ai + pi; uint c1 = uint(s1 < ai);                                        \
        uint s2 = s1 + c;  uint c2 = uint(s2 < s1);                                        \
        tmp[i] = s2; c = c1 + c2;                                                          \
    }                                                                                      \
    for (int i = 0; i < L - 1; ++i) r.d[i] = (tmp[i] >> 1u) | (tmp[i + 1] << 31u);         \
    r.d[L - 1] = tmp[L - 1] >> 1u;                                                         \
}                                                                                          \
inline void PFX##_mul(thread PFX##_Fp& r, thread const PFX##_Fp& a, thread const PFX##_Fp& b, constant uint* p, uint mu) { \
    uint t[L + 1];                                                                         \
    for (int i = 0; i <= L; ++i) t[i] = 0u;                                                \
    for (int i = 0; i < L; ++i) {                                                          \
        uint ai = a.d[i], c = 0u;                                                          \
        for (int j = 0; j < L; ++j) {                                                      \
            uint bj = b.d[j];                                                              \
            uint lo = ai * bj; uint hi = mulhi(ai, bj);                                    \
            uint s1 = lo + t[j]; uint c1 = uint(s1 < lo);                                  \
            uint s2 = s1 + c;    uint c2 = uint(s2 < s1);                                  \
            t[j] = s2; c = hi + c1 + c2;                                                   \
        }                                                                                  \
        t[L] += c;                                                                         \
        uint m = t[0] * mu;                                                                \
        uint mp_lo = m * p[0]; uint mp_hi = mulhi(m, p[0]);                                \
        uint c2 = mp_hi + uint((t[0] + mp_lo) < t[0]);                                     \
        for (int j = 1; j < L; ++j) {                                                      \
            uint pj = p[j];                                                                \
            uint lo = m * pj; uint hi = mulhi(m, pj);                                      \
            uint s1 = lo + t[j]; uint cr1 = uint(s1 < lo);                                 \
            uint s2 = s1 + c2;   uint cr2 = uint(s2 < s1);                                 \
            t[j - 1] = s2; c2 = hi + cr1 + cr2;                                            \
        }                                                                                  \
        uint s_last = t[L] + c2;                                                           \
        t[L - 1] = s_last;                                                                 \
        t[L] = uint(s_last < t[L]);                                                        \
    }                                                                                      \
    for (int i = 0; i < L; ++i) r.d[i] = t[i];                                             \
    if (t[L] != 0u || PFX##_gte(r, p)) {                                                   \
        uint br = 0u;                                                                      \
        for (int i = 0; i < L; ++i) {                                                      \
            uint ri = r.d[i], pi = p[i];                                                   \
            uint d1 = ri - pi; uint b1 = uint(ri < pi);                                    \
            uint d2 = d1 - br; uint b2 = uint(d1 < br);                                    \
            r.d[i] = d2; br = b1 + b2;                                                     \
        }                                                                                  \
    }                                                                                      \
}                                                                                          \
inline void PFX##_fp2_add(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, thread const PFX##_Fp2& b, constant uint* p) { \
    PFX##_add(r.c0, a.c0, b.c0, p); PFX##_add(r.c1, a.c1, b.c1, p);                        \
}                                                                                          \
inline void PFX##_fp2_sub(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, thread const PFX##_Fp2& b, constant uint* p) { \
    PFX##_sub(r.c0, a.c0, b.c0, p); PFX##_sub(r.c1, a.c1, b.c1, p);                        \
}                                                                                          \
inline void PFX##_fp2_div2(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, constant uint* p) { \
    PFX##_div2(r.c0, a.c0, p); PFX##_div2(r.c1, a.c1, p);                                  \
}                                                                                          \
inline void PFX##_fp2_mul_i(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, constant uint* p) { \
    PFX##_Fp z; for (int i = 0; i < L; ++i) z.d[i] = 0u;                                   \
    PFX##_Fp nc1; PFX##_sub(nc1, z, a.c1, p);                                              \
    r.c1 = a.c0; r.c0 = nc1;                                                               \
}                                                                                          \
inline void PFX##_fp2_mul_mi(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, constant uint* p) { \
    PFX##_Fp z; for (int i = 0; i < L; ++i) z.d[i] = 0u;                                   \
    PFX##_Fp nc0; PFX##_sub(nc0, z, a.c0, p);                                              \
    r.c0 = a.c1; r.c1 = nc0;                                                               \
}                                                                                          \
inline void PFX##_fp2_mul_xi(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, constant uint* p) { \
    if (XI_RE == 1) {                                                                      \
        PFX##_Fp t0, t1;                                                                   \
        PFX##_sub(t0, a.c0, a.c1, p); PFX##_add(t1, a.c0, a.c1, p);                        \
        r.c0 = t0; r.c1 = t1;                                                              \
    } else {                                                                               \
        PFX##_Fp a2, a4, a8, a9, b2, b4, b8, b9, t0, t1;                                   \
        PFX##_add(a2, a.c0, a.c0, p); PFX##_add(a4, a2, a2, p);                            \
        PFX##_add(a8, a4, a4, p);     PFX##_add(a9, a8, a.c0, p);                          \
        PFX##_add(b2, a.c1, a.c1, p); PFX##_add(b4, b2, b2, p);                            \
        PFX##_add(b8, b4, b4, p);     PFX##_add(b9, b8, a.c1, p);                          \
        PFX##_sub(t0, a9, a.c1, p);   PFX##_add(t1, a.c0, b9, p);                          \
        r.c0 = t0; r.c1 = t1;                                                              \
    }                                                                                      \
}                                                                                          \
inline void PFX##_fp2_mul(thread PFX##_Fp2& r, thread const PFX##_Fp2& a, thread const PFX##_Fp2& b, constant uint* p, uint mu) { \
    PFX##_Fp aa, bb, s1, s2, ab, t;                                                        \
    PFX##_mul(aa, a.c0, b.c0, p, mu);                                                      \
    PFX##_mul(bb, a.c1, b.c1, p, mu);                                                      \
    PFX##_add(s1, a.c0, a.c1, p); PFX##_add(s2, b.c0, b.c1, p);                            \
    PFX##_mul(ab, s1, s2, p, mu);                                                          \
    PFX##_sub(r.c0, aa, bb, p);                                                            \
    PFX##_sub(t, ab, aa, p); PFX##_sub(r.c1, t, bb, p);                                    \
}                                                                                          \
inline void PFX##_fp6_add(thread PFX##_Fp6& r, thread const PFX##_Fp6& a, thread const PFX##_Fp6& b, constant uint* p) { \
    PFX##_fp2_add(r.c0, a.c0, b.c0, p); PFX##_fp2_add(r.c1, a.c1, b.c1, p); PFX##_fp2_add(r.c2, a.c2, b.c2, p); \
}                                                                                          \
inline void PFX##_fp6_sub(thread PFX##_Fp6& r, thread const PFX##_Fp6& a, thread const PFX##_Fp6& b, constant uint* p) { \
    PFX##_fp2_sub(r.c0, a.c0, b.c0, p); PFX##_fp2_sub(r.c1, a.c1, b.c1, p); PFX##_fp2_sub(r.c2, a.c2, b.c2, p); \
}                                                                                          \
inline void PFX##_fp6_mul_v(thread PFX##_Fp6& r, thread const PFX##_Fp6& a, constant uint* p) { \
    PFX##_Fp2 t; PFX##_fp2_mul_xi(t, a.c2, p);                                             \
    r.c2 = a.c1; r.c1 = a.c0; r.c0 = t;                                                    \
}                                                                                          \
void PFX##_fp6_mul_kara(thread PFX##_Fp6& r, thread const PFX##_Fp6& a, thread const PFX##_Fp6& b, constant uint* p, uint mu) { \
    PFX##_Fp2 aa, bb, cc, u, v, m, t, tx;                                                  \
    PFX##_fp2_mul(aa, a.c0, b.c0, p, mu);                                                  \
    PFX##_fp2_mul(bb, a.c1, b.c1, p, mu);                                                  \
    PFX##_fp2_mul(cc, a.c2, b.c2, p, mu);                                                  \
    PFX##_fp2_add(u, a.c1, a.c2, p); PFX##_fp2_add(v, b.c1, b.c2, p);                      \
    PFX##_fp2_mul(m, u, v, p, mu); PFX##_fp2_sub(t, m, bb, p); PFX##_fp2_sub(t, t, cc, p); \
    PFX##_fp2_mul_xi(tx, t, p); PFX##_fp2_add(r.c0, tx, aa, p);                            \
    PFX##_fp2_add(u, a.c0, a.c1, p); PFX##_fp2_add(v, b.c0, b.c1, p);                      \
    PFX##_fp2_mul(m, u, v, p, mu); PFX##_fp2_sub(t, m, aa, p); PFX##_fp2_sub(t, t, bb, p); \
    PFX##_fp2_mul_xi(tx, cc, p); PFX##_fp2_add(r.c1, tx, t, p);                            \
    PFX##_fp2_add(u, a.c0, a.c2, p); PFX##_fp2_add(v, b.c0, b.c2, p);                      \
    PFX##_fp2_mul(m, u, v, p, mu); PFX##_fp2_sub(t, m, aa, p); PFX##_fp2_sub(t, t, cc, p); \
    PFX##_fp2_add(r.c2, t, bb, p);                                                         \
}                                                                                          \
/* OUR Z3-PROVED ZERO-DIV3 IMAGINARY-POINT TOOM-3 ON METAL 4 GPU! (5 Fp2 muls vs 6!) */    \
void PFX##_fp6_mul_toom3(thread PFX##_Fp6& r, thread const PFX##_Fp6& a, thread const PFX##_Fp6& b, constant uint* p, uint mu) { \
    PFX##_Fp2 a02, b02, u, v, p0, p1, pm, pi, pf, s, d, c04, c2, e, c1, c3, t;             \
    PFX##_fp2_add(a02, a.c0, a.c2, p); PFX##_fp2_add(b02, b.c0, b.c2, p);                  \
    PFX##_fp2_mul(p0, a.c0, b.c0, p, mu);                                                  \
    PFX##_fp2_add(u, a02, a.c1, p); PFX##_fp2_add(v, b02, b.c1, p); PFX##_fp2_mul(p1, u, v, p, mu); \
    PFX##_fp2_sub(u, a02, a.c1, p); PFX##_fp2_sub(v, b02, b.c1, p); PFX##_fp2_mul(pm, u, v, p, mu); \
    PFX##_fp2_sub(u, a.c0, a.c2, p); PFX##_fp2_mul_i(t, a.c1, p); PFX##_fp2_add(u, u, t, p); \
    PFX##_fp2_sub(v, b.c0, b.c2, p); PFX##_fp2_mul_i(t, b.c1, p); PFX##_fp2_add(v, v, t, p); \
    PFX##_fp2_mul(pi, u, v, p, mu);                                                        \
    PFX##_fp2_mul(pf, a.c2, b.c2, p, mu);                                                  \
    PFX##_fp2_add(t, p1, pm, p); PFX##_fp2_div2(s, t, p);                                  \
    PFX##_fp2_sub(t, p1, pm, p); PFX##_fp2_div2(d, t, p);                                  \
    PFX##_fp2_add(c04, p0, pf, p);                                                         \
    PFX##_fp2_sub(c2, s, c04, p);                                                          \
    PFX##_fp2_sub(t, c04, c2, p); PFX##_fp2_sub(t, pi, t, p); PFX##_fp2_mul_mi(e, t, p);   \
    PFX##_fp2_add(t, d, e, p); PFX##_fp2_div2(c1, t, p);                                   \
    PFX##_fp2_sub(t, d, e, p); PFX##_fp2_div2(c3, t, p);                                   \
    PFX##_fp2_mul_xi(t, c3, p); PFX##_fp2_add(r.c0, p0, t, p);                             \
    PFX##_fp2_mul_xi(t, pf, p); PFX##_fp2_add(r.c1, c1, t, p);                             \
    r.c2 = c2;                                                                             \
}                                                                                          \
kernel void PFX##_fp12_mul_kara_k(                                                         \
    device const uint* A [[buffer(0)]],                                                    \
    device const uint* B [[buffer(1)]],                                                    \
    device uint* Out     [[buffer(2)]],                                                    \
    constant PFX##_Cfg& cfg [[buffer(3)]],                                                 \
    uint gid [[thread_position_in_grid]]                                                   \
) {                                                                                        \
    if (gid >= cfg.n) return;                                                              \
    uint off = gid * (12u * L);                                                            \
    PFX##_Fp6 a0, a1, b0, b1, aa, bb, sA, sB, ab, vbb, o0, o1;                             \
    PFX##_load_fp6(a0, A + off); PFX##_load_fp6(a1, A + off + 6*L);                        \
    PFX##_load_fp6(b0, B + off); PFX##_load_fp6(b1, B + off + 6*L);                        \
    PFX##_fp6_mul_kara(aa, a0, b0, cfg.p, cfg.mu);                                         \
    PFX##_fp6_mul_kara(bb, a1, b1, cfg.p, cfg.mu);                                         \
    PFX##_fp6_add(sA, a0, a1, cfg.p); PFX##_fp6_add(sB, b0, b1, cfg.p);                    \
    PFX##_fp6_mul_kara(ab, sA, sB, cfg.p, cfg.mu);                                         \
    PFX##_fp6_mul_v(vbb, bb, cfg.p); PFX##_fp6_add(o0, aa, vbb, cfg.p);                    \
    PFX##_fp6_sub(o1, ab, aa, cfg.p); PFX##_fp6_sub(o1, o1, bb, cfg.p);                    \
    PFX##_store_fp6(Out + off, o0); PFX##_store_fp6(Out + off + 6*L, o1);                  \
}                                                                                          \
kernel void PFX##_fp12_mul_toom3_k(                                                        \
    device const uint* A [[buffer(0)]],                                                    \
    device const uint* B [[buffer(1)]],                                                    \
    device uint* Out     [[buffer(2)]],                                                    \
    constant PFX##_Cfg& cfg [[buffer(3)]],                                                 \
    uint gid [[thread_position_in_grid]]                                                   \
) {                                                                                        \
    if (gid >= cfg.n) return;                                                              \
    uint off = gid * (12u * L);                                                            \
    PFX##_Fp6 a0, a1, b0, b1, aa, bb, sA, sB, ab, vbb, o0, o1;                             \
    PFX##_load_fp6(a0, A + off); PFX##_load_fp6(a1, A + off + 6*L);                        \
    PFX##_load_fp6(b0, B + off); PFX##_load_fp6(b1, B + off + 6*L);                        \
    PFX##_fp6_mul_toom3(aa, a0, b0, cfg.p, cfg.mu);                                        \
    PFX##_fp6_mul_toom3(bb, a1, b1, cfg.p, cfg.mu);                                        \
    PFX##_fp6_add(sA, a0, a1, cfg.p); PFX##_fp6_add(sB, b0, b1, cfg.p);                    \
    PFX##_fp6_mul_toom3(ab, sA, sB, cfg.p, cfg.mu);                                        \
    PFX##_fp6_mul_v(vbb, bb, cfg.p); PFX##_fp6_add(o0, aa, vbb, cfg.p);                    \
    PFX##_fp6_sub(o1, ab, aa, cfg.p); PFX##_fp6_sub(o1, o1, bb, cfg.p);                    \
    PFX##_store_fp6(Out + off, o0); PFX##_store_fp6(Out + off + 6*L, o1);                  \
}                                                                                          \
kernel void PFX##_fp12_sqr_kara_k(                                                         \
    device const uint* A [[buffer(0)]],                                                    \
    device uint* Out     [[buffer(1)]],                                                    \
    constant PFX##_Cfg& cfg [[buffer(2)]],                                                 \
    uint gid [[thread_position_in_grid]]                                                   \
) {                                                                                        \
    if (gid >= cfg.n) return;                                                              \
    uint off = gid * (12u * L);                                                            \
    PFX##_Fp6 a0, a1, ab, va1, s1, s2, t, vab, o0, o1;                                     \
    PFX##_load_fp6(a0, A + off); PFX##_load_fp6(a1, A + off + 6*L);                        \
    PFX##_fp6_mul_kara(ab, a0, a1, cfg.p, cfg.mu);                                         \
    PFX##_fp6_add(s1, a0, a1, cfg.p);                                                      \
    PFX##_fp6_mul_v(va1, a1, cfg.p); PFX##_fp6_add(s2, a0, va1, cfg.p);                    \
    PFX##_fp6_mul_kara(t, s1, s2, cfg.p, cfg.mu);                                          \
    PFX##_fp6_mul_v(vab, ab, cfg.p);                                                       \
    PFX##_fp6_sub(o0, t, ab, cfg.p); PFX##_fp6_sub(o0, o0, vab, cfg.p);                    \
    PFX##_fp6_add(o1, ab, ab, cfg.p);                                                      \
    PFX##_store_fp6(Out + off, o0); PFX##_store_fp6(Out + off + 6*L, o1);                  \
}                                                                                          \
kernel void PFX##_fp12_sqr_toom3_k(                                                        \
    device const uint* A [[buffer(0)]],                                                    \
    device uint* Out     [[buffer(1)]],                                                    \
    constant PFX##_Cfg& cfg [[buffer(2)]],                                                 \
    uint gid [[thread_position_in_grid]]                                                   \
) {                                                                                        \
    if (gid >= cfg.n) return;                                                              \
    uint off = gid * (12u * L);                                                            \
    PFX##_Fp6 a0, a1, ab, va1, s1, s2, t, vab, o0, o1;                                     \
    PFX##_load_fp6(a0, A + off); PFX##_load_fp6(a1, A + off + 6*L);                        \
    PFX##_fp6_mul_toom3(ab, a0, a1, cfg.p, cfg.mu);                                        \
    PFX##_fp6_add(s1, a0, a1, cfg.p);                                                      \
    PFX##_fp6_mul_v(va1, a1, cfg.p); PFX##_fp6_add(s2, a0, va1, cfg.p);                    \
    PFX##_fp6_mul_toom3(t, s1, s2, cfg.p, cfg.mu);                                         \
    PFX##_fp6_mul_v(vab, ab, cfg.p);                                                       \
    PFX##_fp6_sub(o0, t, ab, cfg.p); PFX##_fp6_sub(o0, o0, vab, cfg.p);                    \
    PFX##_fp6_add(o1, ab, ab, cfg.p);                                                      \
    PFX##_store_fp6(Out + off, o0); PFX##_store_fp6(Out + off + 6*L, o1);                  \
}

DEFINE_CURVE_FP12(bn254, 8, 9)
DEFINE_CURVE_FP12(bls, 12, 1)
)";

template <int L> struct CurveCfgHost { uint32_t p[L]; uint32_t mu; uint32_t n; };

static double ms_since(std::chrono::high_resolution_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
}

template <int L, int XI_RE>
static void bench_curve(
    const char* title,
    const uint32_t* p,
    id<MTLDevice> dev,
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso_mul_k,
    id<MTLComputePipelineState> pso_mul_t,
    id<MTLComputePipelineState> pso_sqr_k,
    id<MTLComputePipelineState> pso_sqr_t,
    uint32_t batch_n
) {
    uint32_t mu = compute_inv_neg_p0(p[0]);
    assert((uint32_t)(p[0] * mu) == 0xffffffffu);

    std::vector<Fp12<L>> A(batch_n), B(batch_n), cpu_mk(batch_n), cpu_mt(batch_n), cpu_sk(batch_n), cpu_st(batch_n);
    uint64_t rng = 0xfeedfacecafebeefULL ^ p[0];
    auto rand_fp = [&]() -> Fp<L> {
        Fp<L> x{};
        for (int i = 0; i < L; ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            x.d[i] = (uint32_t)(rng >> 32);
        }
        x.d[L - 1] %= p[L - 1];
        return x;
    };
    auto rand_fp12 = [&]() -> Fp12<L> {
        Fp12<L> r;
        r.c0.c0 = {rand_fp(), rand_fp()}; r.c0.c1 = {rand_fp(), rand_fp()}; r.c0.c2 = {rand_fp(), rand_fp()};
        r.c1.c0 = {rand_fp(), rand_fp()}; r.c1.c1 = {rand_fp(), rand_fp()}; r.c1.c2 = {rand_fp(), rand_fp()};
        return r;
    };
    for (uint32_t i = 0; i < batch_n; ++i) { A[i] = rand_fp12(); B[i] = rand_fp12(); }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < batch_n; ++i) cpu_mk[i] = fp12_mul_cpu<L, XI_RE, false>(A[i], B[i], p, mu);
    double cpu_mk_ms = ms_since(t0);

    auto t1 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < batch_n; ++i) cpu_mt[i] = fp12_mul_cpu<L, XI_RE, true>(A[i], B[i], p, mu);
    double cpu_mt_ms = ms_since(t1);
    assert(std::memcmp(cpu_mk.data(), cpu_mt.data(), batch_n * sizeof(Fp12<L>)) == 0);

    auto t2 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < batch_n; ++i) cpu_sk[i] = fp12_sqr_cpu<L, XI_RE, false>(A[i], p, mu);
    double cpu_sk_ms = ms_since(t2);

    auto t3 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < batch_n; ++i) cpu_st[i] = fp12_sqr_cpu<L, XI_RE, true>(A[i], p, mu);
    double cpu_st_ms = ms_since(t3);
    assert(std::memcmp(cpu_sk.data(), cpu_st.data(), batch_n * sizeof(Fp12<L>)) == 0);

    size_t bytes = batch_n * sizeof(Fp12<L>);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bO = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CurveCfgHost<L> cfg{};
    std::memcpy(cfg.p, p, L * 4);
    cfg.mu = mu; cfg.n = batch_n;

    auto run_gpu_mul = [&](id<MTLComputePipelineState> pso, const std::vector<Fp12<L>>& ref, bool is_sqr) -> double {
        auto dispatch = [&]() {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            if (is_sqr) {
                [enc setBuffer:bO offset:0 atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
            } else {
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bO offset:0 atIndex:2];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            }
            [enc dispatchThreads:MTLSizeMake(batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert([cb status] == MTLCommandBufferStatusCompleted);
        };
        for (int w = 0; w < 3; ++w) dispatch();
        assert(std::memcmp([bO contents], ref.data(), bytes) == 0 && "GPU Fp12 bit-exact mismatch!");
        double best = 1e9;
        for (int rep = 0; rep < 10; ++rep) {
            auto ts = std::chrono::high_resolution_clock::now();
            dispatch();
            best = std::min(best, ms_since(ts));
        }
        return best;
    };

    double gpu_mk_ms = run_gpu_mul(pso_mul_k, cpu_mk, false);
    double gpu_mt_ms = run_gpu_mul(pso_mul_t, cpu_mk, false);
    double gpu_sk_ms = run_gpu_mul(pso_sqr_k, cpu_sk, true);
    double gpu_st_ms = run_gpu_mul(pso_sqr_t, cpu_sk, true);

    printf("\n==================================================================================================================\n");
    printf("APPLE M5 METAL 4 GPU PAIRING F_{p^12} — %s (Batch = %u, 100%% BIT-EXACT!)\n", title, batch_n);
    printf("==================================================================================================================\n");
    printf("  [Fp12::mul] CPU Karatsuba (54): %7.2f ms (%6.1f ns/op) | CPU Zero-Div3 Toom3 (45): %7.2f ms (%.2fx)\n",
           cpu_mk_ms, cpu_mk_ms * 1e6 / batch_n, cpu_mt_ms, cpu_mk_ms / cpu_mt_ms);
    printf("              GPU Karatsuba (54): %7.3f ms (%6.1f ns/op, %5.1fx) | GPU Zero-Div3 Toom3 (45): %7.3f ms (%6.1f ns/op, %5.1fx vs CPU | %+.1f%% vs GPU Kara!)\n",
           gpu_mk_ms, gpu_mk_ms * 1e6 / batch_n, cpu_mk_ms / gpu_mk_ms,
           gpu_mt_ms, gpu_mt_ms * 1e6 / batch_n, cpu_mk_ms / gpu_mt_ms, (gpu_mk_ms / gpu_mt_ms - 1.0) * 100.0);
    printf("  [Fp12::sqr] CPU Karatsuba (36): %7.2f ms (%6.1f ns/op) | CPU Zero-Div3 Toom3 (30): %7.2f ms (%.2fx)\n",
           cpu_sk_ms, cpu_sk_ms * 1e6 / batch_n, cpu_st_ms, cpu_sk_ms / cpu_st_ms);
    printf("              GPU Karatsuba (36): %7.3f ms (%6.1f ns/op, %5.1fx) | GPU Zero-Div3 Toom3 (30): %7.3f ms (%6.1f ns/op, %5.1fx vs CPU | %+.1f%% vs GPU Kara!)\n",
           gpu_sk_ms, gpu_sk_ms * 1e6 / batch_n, cpu_sk_ms / gpu_sk_ms,
           gpu_st_ms, gpu_st_ms * 1e6 / batch_n, cpu_sk_ms / gpu_st_ms, (gpu_sk_ms / gpu_st_ms - 1.0) * 100.0);
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU!\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kPairingMetalSrc] options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]); return 1; }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]] error:&e];
            if (!pso) { fprintf(stderr, "PSO %s err: %s\n", name, [[e localizedDescription] UTF8String]); exit(1); }
            return pso;
        };
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bench_curve<8, 9>("BN254 / alt_bn128 (254-bit, 8x32-bit limbs)", BN254_P, dev, q,
                          mk("bn254_fp12_mul_kara_k"), mk("bn254_fp12_mul_toom3_k"),
                          mk("bn254_fp12_sqr_kara_k"), mk("bn254_fp12_sqr_toom3_k"), 65536);
        bench_curve<12, 1>("BLS12-381 (381-bit, 12x32-bit limbs)", BLS_P, dev, q,
                           mk("bls_fp12_mul_kara_k"), mk("bls_fp12_mul_toom3_k"),
                           mk("bls_fp12_sqr_kara_k"), mk("bls_fp12_sqr_toom3_k"), 65536);
    }
    return 0;
}
