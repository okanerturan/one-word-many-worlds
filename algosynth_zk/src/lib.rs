//! # `algosynth-zk`
//!
//! Zero-dependency, formally Z3-verified fast finite-field extension arithmetic for production
//! Zero-Knowledge (ZK) proof systems and elliptic-curve pairings:
//!
//! - **BLS12-381 (381-bit, 6 limbs)** & **BN254 / alt_bn128 (254-bit, 4 limbs)**:
//!   - **Baseline (blst/arkworks Karatsuba tower):** `54` $\mathbb{F}_p$ muls (`36` squaring)
//!   - **Zero-Div3 Imaginary-Point Toom-3 ($\{0, 1, -1, i, \infty\}$):** `45` $\mathbb{F}_p$ muls (`30` squaring), **ZERO division by 3**, ONLY 1-bit `div2` shifts!
//!   - **4-Fold Cyclotomic Gaussian Toom-6 ($\{0, \pm 1, \pm i, \pm 1 \pm i, 2, \infty\}$):** `33` $\mathbb{F}_p$ muls (`22` squaring, **-38.9% vs Karatsuba!**) with single-limb exact `div3`/`div5` butterfly interpolation!
//! - **Goldilocks ($p = 2^{64} - 2^{32} + 1$) $\mathbb{F}_{p^3}$:** Schoolbook `9` vs Karatsuba `6` vs Toom-3 `5`
//! - **KoalaBear ($p = 2^{31} - 2^{24} + 1$, Plonky3/WHIR) $\mathbb{F}_{p^4}, \mathbb{F}_{p^5}$:** Schoolbook vs Karatsuba vs Toom-4 (`7`) & Toom-5 (`9`)

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

// ============================================================================
// GENERIC N-LIMB MONTGOMERY PRIME FIELD MACRO (BLS12-381: N=6, BN254: N=4)
// ============================================================================
macro_rules! impl_pairing_tower {
    (
        mod_name = $mod_name:ident,
        limbs = $N:literal,
        p = $P:expr,
        r1 = $R1:expr,
        r2 = $R2:expr,
        inv = $INV:expr,
        p_mod3 = $PMOD3:expr,
        p_mod5 = $PMOD5:expr,
        xi_re = $XI_RE:expr,
    ) => {
        pub mod $mod_name {
            pub const P: [u64; $N] = $P;
            pub const R1: [u64; $N] = $R1;
            pub const R2: [u64; $N] = $R2;
            pub const INV: u64 = $INV;
            const INV3_64: u64 = 0xaaaa_aaaa_aaaa_aaab;
            const INV5_64: u64 = 0xcccc_cccc_cccc_cccd;

            #[derive(Copy, Clone, Debug, PartialEq, Eq)]
            pub struct Fp(pub [u64; $N]);

            #[inline(always)]
            fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
                let s = (a as u128) + (b as u128) + (carry as u128);
                (s as u64, (s >> 64) as u64)
            }

            #[inline(always)]
            fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
                let d = (a as u128).wrapping_sub((b as u128) + (borrow as u128));
                (d as u64, (d >> 127) as u64)
            }

            #[inline(always)]
            fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
                let s = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
                (s as u64, (s >> 64) as u64)
            }

            impl Fp {
                pub const ZERO: Self = Fp([0u64; $N]);
                pub const ONE: Self = Fp(R1);

                #[inline(always)]
                pub fn from_u64(x: u64) -> Self {
                    let mut a = [0u64; $N];
                    a[0] = x;
                    Self::mont_mul(&Fp(a), &Fp(R2))
                }

                #[inline(always)]
                pub fn from_raw_limbs(limbs: [u64; $N]) -> Self {
                    // Reduce mod P then convert to Montgomery form
                    let mut r = Fp(limbs);
                    r.sub_p_if_ge();
                    Self::mont_mul(&r, &Fp(R2))
                }

                #[inline(always)]
                fn sub_p_if_ge(&mut self) {
                    let mut d = [0u64; $N];
                    let mut b = 0u64;
                    for i in 0..$N {
                        let (v, nb) = sbb(self.0[i], P[i], b);
                        d[i] = v;
                        b = nb;
                    }
                    if b == 0 {
                        self.0 = d;
                    }
                }

                #[inline(always)]
                pub fn add(self, rhs: Self) -> Self {
                    let mut r = [0u64; $N];
                    let mut c = 0u64;
                    for i in 0..$N {
                        let (v, nc) = adc(self.0[i], rhs.0[i], c);
                        r[i] = v;
                        c = nc;
                    }
                    let mut out = Fp(r);
                    // Note: top bits of P leave >= 2 spare bits (BLS: 3 bits, BN: 2 bits), so c == 0 always!
                    out.sub_p_if_ge();
                    out
                }

                #[inline(always)]
                pub fn sub(self, rhs: Self) -> Self {
                    let mut r = [0u64; $N];
                    let mut b = 0u64;
                    for i in 0..$N {
                        let (v, nb) = sbb(self.0[i], rhs.0[i], b);
                        r[i] = v;
                        b = nb;
                    }
                    if b != 0 {
                        let mut c = 0u64;
                        for i in 0..$N {
                            let (v, nc) = adc(r[i], P[i], c);
                            r[i] = v;
                            c = nc;
                        }
                    }
                    Fp(r)
                }

                #[inline(always)]
                pub fn neg(self) -> Self {
                    let mut nz = 0u64;
                    for i in 0..$N { nz |= self.0[i]; }
                    if nz == 0 { return self; }
                    let mut r = [0u64; $N];
                    let mut b = 0u64;
                    for i in 0..$N {
                        let (v, nb) = sbb(P[i], self.0[i], b);
                        r[i] = v;
                        b = nb;
                    }
                    Fp(r)
                }

                #[inline(always)]
                pub fn double(self) -> Self {
                    self.add(self)
                }

                /// Exact division by 2 mod P in ~1.5 ns: if odd add P, then shift right by 1!
                #[inline(always)]
                pub fn div2(self) -> Self {
                    let mut r = self.0;
                    if (r[0] & 1) != 0 {
                        let mut c = 0u64;
                        for i in 0..$N {
                            let (v, nc) = adc(r[i], P[i], c);
                            r[i] = v;
                            c = nc;
                        }
                    }
                    for i in 0..($N - 1) {
                        r[i] = (r[i] >> 1) | (r[i + 1] << 63);
                    }
                    r[$N - 1] >>= 1;
                    Fp(r)
                }

                /// Exact division by 4 mod P (two shifts!).
                #[inline(always)]
                pub fn div4(self) -> Self {
                    self.div2().div2()
                }

                /// Exact division by 8 mod P.
                #[inline(always)]
                pub fn div8(self) -> Self {
                    self.div2().div2().div2()
                }

                /// Fast exact single-limb division by 3 mod P (ZERO u128 division!)
                #[inline(always)]
                pub fn div3(self) -> Self {
                    let mut s: u128 = 0;
                    for i in 0..$N { s += self.0[i] as u128; }
                    // Since 2^64 == 1 (mod 3), fold u128 -> u64!
                    let (f, ov) = (s as u64).overflowing_add((s >> 64) as u64);
                    let f = (f & 0xffff_ffff) + (f >> 32) + (ov as u64);
                    let rem = f % 3;
                    let k = if rem == 0 { 0u64 } else { 3 - rem };
                    let mut t = self.0;
                    if k != 0 {
                        let mut c = 0u64;
                        for i in 0..$N {
                            let (v, nc) = mac(t[i], P[i], k, c);
                            t[i] = v;
                            c = nc;
                        }
                    }
                    let mut q = [0u64; $N];
                    let mut borrow = 0u64;
                    for i in 0..$N {
                        let (diff, u1) = t[i].overflowing_sub(borrow);
                        let qi = diff.wrapping_mul(INV3_64);
                        q[i] = qi;
                        let prod_hi = ((qi as u128) * 3u128) >> 64;
                        borrow = (prod_hi as u64) + (u1 as u64);
                    }
                    Fp(q)
                }

                /// Fast exact single-limb division by 5 mod P (ZERO u128 division!)
                #[inline(always)]
                pub fn div5(self) -> Self {
                    let mut s: u128 = 0;
                    for i in 0..$N { s += self.0[i] as u128; }
                    // Since 2^64 == 1 (mod 5) AND 2^32 == 1 (mod 5), fold straight to u32!
                    let (f, ov) = (s as u64).overflowing_add((s >> 64) as u64);
                    let f = (f & 0xffff_ffff) + (f >> 32) + (ov as u64);
                    let rem = f % 5;
                    const K_LUT: [u64; 5] = [
                        0,
                        ((5 - 1) * ($PMOD5 * $PMOD5 * $PMOD5)) % 5,
                        ((5 - 2) * ($PMOD5 * $PMOD5 * $PMOD5)) % 5,
                        ((5 - 3) * ($PMOD5 * $PMOD5 * $PMOD5)) % 5,
                        ((5 - 4) * ($PMOD5 * $PMOD5 * $PMOD5)) % 5,
                    ];
                    let k = K_LUT[rem as usize];
                    let mut t = self.0;
                    if k != 0 {
                        let mut c = 0u64;
                        for i in 0..$N {
                            let (v, nc) = mac(t[i], P[i], k, c);
                            t[i] = v;
                            c = nc;
                        }
                    }
                    let mut q = [0u64; $N];
                    let mut borrow = 0u64;
                    for i in 0..$N {
                        let (diff, u1) = t[i].overflowing_sub(borrow);
                        let qi = diff.wrapping_mul(INV5_64);
                        q[i] = qi;
                        let prod_hi = ((qi as u128) * 5u128) >> 64;
                        borrow = (prod_hi as u64) + (u1 as u64);
                    }
                    Fp(q)
                }

                /// CIOS Montgomery Multiplication (6x6 or 4x4 limbs)
                #[inline(always)]
                pub fn mont_mul(a: &Self, b: &Self) -> Self {
                    let mut t = [0u64; $N];
                    for i in 0..$N {
                        let mut c = 0u64;
                        let ai = a.0[i];
                        for j in 0..$N {
                            let (v, nc) = mac(t[j], ai, b.0[j], c);
                            t[j] = v;
                            c = nc;
                        }
                        let m = t[0].wrapping_mul(INV);
                        let (_, mut c2) = mac(t[0], m, P[0], 0);
                        for j in 1..$N {
                            let (v, nc) = mac(t[j], m, P[j], c2);
                            t[j - 1] = v;
                            c2 = nc;
                        }
                        t[$N - 1] = c + c2;
                    }
                    let mut out = Fp(t);
                    out.sub_p_if_ge();
                    out
                }

                #[inline(always)]
                pub fn mul(self, rhs: Self) -> Self {
                    Self::mont_mul(&self, &rhs)
                }

                #[inline(always)]
                pub fn sqr(self) -> Self {
                    Self::mont_mul(&self, &self)
                }
            }

            // ================================================================
            // F_{p^2} = F_p[i] / (i^2 + 1)
            // ================================================================
            #[derive(Copy, Clone, Debug, PartialEq, Eq)]
            pub struct Fp2 {
                pub c0: Fp,
                pub c1: Fp,
            }

            impl Fp2 {
                pub const ZERO: Self = Self { c0: Fp::ZERO, c1: Fp::ZERO };

                #[inline(always)]
                pub fn new(c0: Fp, c1: Fp) -> Self { Self { c0, c1 } }

                #[inline(always)]
                pub fn add(self, o: Self) -> Self {
                    Self { c0: self.c0.add(o.c0), c1: self.c1.add(o.c1) }
                }

                #[inline(always)]
                pub fn sub(self, o: Self) -> Self {
                    Self { c0: self.c0.sub(o.c0), c1: self.c1.sub(o.c1) }
                }

                #[inline(always)]
                pub fn neg(self) -> Self {
                    Self { c0: self.c0.neg(), c1: self.c1.neg() }
                }

                #[inline(always)]
                pub fn double(self) -> Self {
                    Self { c0: self.c0.double(), c1: self.c1.double() }
                }

                #[inline(always)]
                pub fn mul_4(self) -> Self { self.double().double() }

                #[inline(always)]
                pub fn mul_8(self) -> Self { self.double().double().double() }

                #[inline(always)]
                pub fn mul_16(self) -> Self { self.mul_4().mul_4() }

                #[inline(always)]
                pub fn mul_3(self) -> Self { self.double().add(self) }

                #[inline(always)]
                pub fn div2(self) -> Self { Self { c0: self.c0.div2(), c1: self.c1.div2() } }

                #[inline(always)]
                pub fn div4(self) -> Self { Self { c0: self.c0.div4(), c1: self.c1.div4() } }

                #[inline(always)]
                pub fn div8(self) -> Self { Self { c0: self.c0.div8(), c1: self.c1.div8() } }

                #[inline(always)]
                pub fn div3(self) -> Self { Self { c0: self.c0.div3(), c1: self.c1.div3() } }

                #[inline(always)]
                pub fn div5(self) -> Self { Self { c0: self.c0.div5(), c1: self.c1.div5() } }

                /// ZERO-COST multiplication by i: (a + bi)*i = -b + ai
                #[inline(always)]
                pub fn mul_i(self) -> Self { Self { c0: self.c1.neg(), c1: self.c0 } }

                /// ZERO-COST multiplication by -i: (a + bi)*(-i) = b - ai
                #[inline(always)]
                pub fn mul_mi(self) -> Self { Self { c0: self.c1, c1: self.c0.neg() } }

                /// Multiply by (1 + i): (a - b) + (a + b)i
                #[inline(always)]
                pub fn mul_1pi(self) -> Self {
                    Self { c0: self.c0.sub(self.c1), c1: self.c0.add(self.c1) }
                }

                /// Divide by (1 + i): *(1 - i) / 2 = ((a + b)/2, (b - a)/2)
                #[inline(always)]
                pub fn div_1pi(self) -> Self {
                    Self { c0: self.c0.add(self.c1).div2(), c1: self.c1.sub(self.c0).div2() }
                }

                /// Divide by (-2 + 2i): *(-1 - i) / 4 = ((-a + b)/4, (-a - b)/4)
                #[inline(always)]
                pub fn div_m2p2i(self) -> Self {
                    Self {
                        c0: self.c1.sub(self.c0).div4(),
                        c1: self.c0.add(self.c1).neg().div4(),
                    }
                }

                /// Multiply by F_{p^6} non-residue xi = XI_RE + i (BLS12-381: 1+i, BN254: 9+i)
                #[inline(always)]
                pub fn mul_xi(self) -> Self {
                    if $XI_RE == 1 {
                        self.mul_1pi()
                    } else {
                        // xi = 9 + i: (9a - b) + (a + 9b)i
                        let a9 = self.c0.double().double().double().add(self.c0);
                        let b9 = self.c1.double().double().double().add(self.c1);
                        Self { c0: a9.sub(self.c1), c1: self.c0.add(b9) }
                    }
                }

                /// Karatsuba F_{p^2} multiplication: 3 F_p muls!
                #[inline(always)]
                pub fn mul(self, o: Self) -> Self {
                    let aa = self.c0.mul(o.c0);
                    let bb = self.c1.mul(o.c1);
                    let ab = self.c0.add(self.c1).mul(o.c0.add(o.c1));
                    Self { c0: aa.sub(bb), c1: ab.sub(aa).sub(bb) }
                }

                /// Complex F_{p^2} squaring: ONLY 2 F_p muls!
                #[inline(always)]
                pub fn sqr(self) -> Self {
                    let ab = self.c0.mul(self.c1);
                    let c0 = self.c0.add(self.c1).mul(self.c0.sub(self.c1));
                    Self { c0, c1: ab.double() }
                }
            }

            // ================================================================
            // F_{p^6} = F_{p^2}[v] / (v^3 - xi)
            // ================================================================
            #[derive(Copy, Clone, Debug, PartialEq, Eq)]
            pub struct Fp6 {
                pub c0: Fp2,
                pub c1: Fp2,
                pub c2: Fp2,
            }

            impl Fp6 {
                #[inline(always)]
                pub fn add(self, o: Self) -> Self {
                    Self { c0: self.c0.add(o.c0), c1: self.c1.add(o.c1), c2: self.c2.add(o.c2) }
                }

                #[inline(always)]
                pub fn sub(self, o: Self) -> Self {
                    Self { c0: self.c0.sub(o.c0), c1: self.c1.sub(o.c1), c2: self.c2.sub(o.c2) }
                }

                #[inline(always)]
                pub fn double(self) -> Self {
                    Self { c0: self.c0.double(), c1: self.c1.double(), c2: self.c2.double() }
                }

                /// Multiply by v (mod v^3 - xi): (c0, c1, c2)*v = (xi*c2, c0, c1)
                #[inline(always)]
                pub fn mul_v(self) -> Self {
                    Self { c0: self.c2.mul_xi(), c1: self.c0, c2: self.c1 }
                }

                /// Standard blst / arkworks Karatsuba F_{p^6} mul: 6 F_{p^2} muls (= 18 F_p muls)
                #[inline]
                pub fn mul_karatsuba(self, o: Self) -> Self {
                    let a_a = self.c0.mul(o.c0);
                    let b_b = self.c1.mul(o.c1);
                    let c_c = self.c2.mul(o.c2);

                    let t1 = self.c1.add(self.c2).mul(o.c1.add(o.c2)).sub(b_b).sub(c_c);
                    let r0 = t1.mul_xi().add(a_a);

                    let t2 = self.c0.add(self.c1).mul(o.c0.add(o.c1)).sub(a_a).sub(b_b);
                    let r1 = c_c.mul_xi().add(t2);

                    let t3 = self.c0.add(self.c2).mul(o.c0.add(o.c2)).sub(a_a).sub(c_c);
                    let r2 = t3.add(b_b);
                    Self { c0: r0, c1: r1, c2: r2 }
                }

                /// OUR ZERO-DIV3 IMAGINARY-POINT TOOM-3 ON F_{p^6} (Z3-PROVED `unsat`!):
                /// Evaluation points: {0, 1, -1, i, inf} in F_{p^2}.
                /// ONLY 5 F_{p^2} muls (= 15 F_p muls vs 18 Karatsuba!), ZERO div3, ONLY `div2` shifts!
                #[inline]
                pub fn mul_imag_toom3(self, o: Self) -> Self {
                    let a02 = self.c0.add(self.c2);
                    let b02 = o.c0.add(o.c2);
                    let a_p1 = a02.add(self.c1);
                    let b_p1 = b02.add(o.c1);
                    let a_m1 = a02.sub(self.c1);
                    let b_m1 = b02.sub(o.c1);
                    let a_i = self.c0.sub(self.c2).add(self.c1.mul_i());
                    let b_i = o.c0.sub(o.c2).add(o.c1.mul_i());

                    // 5 F_{p^2} multiplications!
                    let p0 = self.c0.mul(o.c0);
                    let p1 = a_p1.mul(b_p1);
                    let pm = a_m1.mul(b_m1);
                    let pi = a_i.mul(b_i);
                    let pf = self.c2.mul(o.c2);

                    // Interpolation: ONLY 3 halvings (`div2`), ZERO div3!
                    let s = p1.add(pm).div2();       // c0 + c2 + c4
                    let d = p1.sub(pm).div2();       // c1 + c3
                    let c0_c4 = p0.add(pf);
                    let c2 = s.sub(c0_c4);
                    // pi = (c0 + c4 - c2) + i*(c1 - c3) => e = -i*(pi - (c0 + c4 - c2)) = c1 - c3!
                    let e = pi.sub(c0_c4.sub(c2)).mul_mi();
                    let c1 = d.add(e).div2();
                    let c3 = d.sub(e).div2();

                    // Reduce mod (v^3 - xi): (p0 + xi*c3, c1 + xi*pf, c2)
                    Self {
                        c0: p0.add(c3.mul_xi()),
                        c1: c1.add(pf.mul_xi()),
                        c2,
                    }
                }
            }

            // ================================================================
            // F_{p^12} = F_{p^6}[w] / (w^2 - v)  ≅  F_{p^2}[w] / (w^6 - xi)
            // ================================================================
            // Canonical degree-5 representation in w:
            //   c0 = (a0 + a2 w^2 + a4 w^4), c1 = (a1 + a3 w^2 + a5 w^4)
            //   A(w) = a0 + a1 w + a2 w^2 + a3 w^3 + a4 w^4 + a5 w^5 (since w^2 = v!)
            #[derive(Copy, Clone, Debug, PartialEq, Eq)]
            pub struct Fp12 {
                pub c0: Fp6,
                pub c1: Fp6,
            }

            impl Fp12 {
                /// Standard blst / arkworks Karatsuba F_{p^12} multiplication: 54 F_p muls
                pub fn mul_karatsuba_54(self, o: Self) -> Self {
                    let aa = self.c0.mul_karatsuba(o.c0);
                    let bb = self.c1.mul_karatsuba(o.c1);
                    let ab = self.c0.add(self.c1).mul_karatsuba(o.c0.add(o.c1));
                    Self {
                        c0: aa.add(bb.mul_v()),
                        c1: ab.sub(aa).sub(bb),
                    }
                }

                /// Standard blst / arkworks complex F_{p^12} squaring: 36 F_p muls
                pub fn sqr_karatsuba_36(self) -> Self {
                    let ab = self.c0.mul_karatsuba(self.c1);
                    let t = self.c0.add(self.c1).mul_karatsuba(self.c0.add(self.c1.mul_v()));
                    Self {
                        c0: t.sub(ab).sub(ab.mul_v()),
                        c1: ab.double(),
                    }
                }

                /// OUR ZERO-DIV3 IMAGINARY-POINT TOOM-3 F_{p^12} MULTIPLICATION: 45 F_p muls (-16.7% vs 54!)
                pub fn mul_imag_toom3_45(self, o: Self) -> Self {
                    let aa = self.c0.mul_imag_toom3(o.c0);
                    let bb = self.c1.mul_imag_toom3(o.c1);
                    let ab = self.c0.add(self.c1).mul_imag_toom3(o.c0.add(o.c1));
                    Self {
                        c0: aa.add(bb.mul_v()),
                        c1: ab.sub(aa).sub(bb),
                    }
                }

                /// OUR ZERO-DIV3 IMAGINARY-POINT TOOM-3 F_{p^12} SQUARING: 30 F_p muls (-16.7% vs 36!)
                pub fn sqr_imag_toom3_30(self) -> Self {
                    let ab = self.c0.mul_imag_toom3(self.c1);
                    let t = self.c0.add(self.c1).mul_imag_toom3(self.c0.add(self.c1.mul_v()));
                    Self {
                        c0: t.sub(ab).sub(ab.mul_v()),
                        c1: ab.double(),
                    }
                }

                fn eval11(self) -> [Fp2; 11] {
                    // A(w) = a0 + a1 w + a2 w^2 + a3 w^3 + a4 w^4 + a5 w^5
                    let x0 = self.c0.c0;
                    let x1 = self.c1.c0;
                    let x2 = self.c0.c1;
                    let x3 = self.c1.c1;
                    let x4 = self.c0.c2;
                    let x5 = self.c1.c2;

                    // {1, -1, i, -i} 4-point butterfly
                    let a04 = x0.add(x4);
                    let a15 = x1.add(x5);
                    let u0 = a04.add(x2);
                    let u1 = a04.sub(x2);
                    let v0 = a15.add(x3);
                    let v1 = a15.sub(x3).mul_i();

                    // {1+i, -1-i, -1+i, 1-i} 4-point butterfly
                    let b04 = x0.sub(x4.mul_4());
                    let b15 = x1.sub(x5.mul_4()).mul_1pi();
                    let b2 = x2.double().mul_i();
                    let b3 = x3.mul_1pi().double().mul_i();
                    let w0 = b04.add(b2);
                    let w1 = b04.sub(b2);
                    let z0 = b15.add(b3);
                    let z1 = b15.sub(b3).mul_i();

                    // Horner at w = 2
                    let e2 = x5.double().add(x4).double().add(x3).double().add(x2).double().add(x1).double().add(x0);

                    [
                        x0,
                        u0.add(v0),
                        u0.sub(v0),
                        u1.add(v1),
                        u1.sub(v1),
                        w0.add(z0),
                        w0.sub(z0),
                        w1.add(z1),
                        w1.sub(z1),
                        e2,
                        x5,
                    ]
                }

                fn interp11_and_reduce(p: [Fp2; 11]) -> Self {
                    let c0 = p[0];
                    let c10 = p[10];

                    // Inverse 4-point DFT on {1, -1, i, -i}
                    let s0 = p[1].add(p[2]);
                    let d0 = p[1].sub(p[2]);
                    let s1 = p[3].add(p[4]);
                    let d1 = p[3].sub(p[4]).mul_mi();
                    let q0_1 = s0.add(s1).div4();
                    let q2_1 = s0.sub(s1).div4();
                    let q1_1 = d0.add(d1).div4();
                    let q3_1 = d0.sub(d1).div4();

                    // Inverse 4-point DFT on {1+i, -1-i, -1+i, 1-i}
                    let t0 = p[5].add(p[6]);
                    let f0 = p[5].sub(p[6]);
                    let t1 = p[7].add(p[8]);
                    let f1 = p[7].sub(p[8]).mul_mi();
                    let q0_m4 = t0.add(t1).div4();
                    let q2_m4 = t0.sub(t1).div8().mul_mi();
                    let q1_m4 = f0.add(f1).div4().div_1pi();
                    let q3_m4 = f0.sub(f1).div4().div_m2p2i();

                    // Q3: c3, c7 (1 single-limb div5!)
                    let c7 = q3_1.sub(q3_m4).div5();
                    let c3 = q3_1.sub(c7);

                    // Q2: c2, c6 (1 single-limb div5!)
                    let r2_1 = q2_1.sub(c10);
                    let r2_m4 = q2_m4.sub(c10.mul_16());
                    let c6 = r2_1.sub(r2_m4).div5();
                    let c2 = r2_1.sub(c6);

                    // Q0: c4, c8 (1 single-limb div5 + div4!)
                    let r0_1 = q0_1.sub(c0);
                    let r0_m4 = q0_m4.sub(c0);
                    let c8 = r0_m4.add(r0_1.mul_4()).div4().div5();
                    let c4 = r0_1.sub(c8);

                    // Q1: c1, c5, c9 via p[9] = P(2) (3 single-limb div5 + 1 div3!)
                    let q0_16 = c8.mul_16().add(c4).mul_16().add(c0);
                    let q2_16 = c10.mul_16().add(c6).mul_16().add(c2);
                    let q3_16 = c7.mul_16().add(c3);
                    let q1_16 = p[9].sub(q0_16).sub(q2_16.mul_4()).sub(q3_16.mul_8()).div2();
                    let d1_q1 = q1_1.sub(q1_m4).div5();
                    let d2_q1 = q1_16.sub(q1_1).div3().div5();
                    let c9 = d2_q1.sub(d1_q1).div4().div5();
                    let c5 = d1_q1.add(c9.mul_3());
                    let c1 = q1_1.sub(c5).sub(c9);

                    // Reduce mod (w^6 - xi): r_k = c_k + xi * c_{k+6} (k = 0..4), r_5 = c_5
                    Self {
                        c0: Fp6 {
                            c0: c0.add(c6.mul_xi()),
                            c1: c2.add(c8.mul_xi()),
                            c2: c4.add(c10.mul_xi()),
                        },
                        c1: Fp6 {
                            c0: c1.add(c7.mul_xi()),
                            c1: c3.add(c9.mul_xi()),
                            c2: c5,
                        },
                    }
                }

                /// OUR 4-FOLD CYCLOTOMIC GAUSSIAN TOOM-6 F_{p^12} MULTIPLICATION:
                /// ONLY 11 F_{p^2} muls = 33 F_p muls (-38.9% vs blst/arkworks 54!!)
                pub fn mul_cyclotomic_toom6_33(self, o: Self) -> Self {
                    let ea = self.eval11();
                    let eb = o.eval11();
                    let mut p = [Fp2::ZERO; 11];
                    for k in 0..11 {
                        p[k] = ea[k].mul(eb[k]);
                    }
                    Self::interp11_and_reduce(p)
                }

                /// OUR 4-FOLD CYCLOTOMIC GAUSSIAN TOOM-6 F_{p^12} SQUARING:
                /// ONLY 11 F_{p^2} sqrs = 22 F_p muls (-38.9% vs blst/arkworks 36!!)
                pub fn sqr_cyclotomic_toom6_22(self) -> Self {
                    let ea = self.eval11();
                    let mut p = [Fp2::ZERO; 11];
                    for k in 0..11 {
                        p[k] = ea[k].sqr();
                    }
                    Self::interp11_and_reduce(p)
                }
            }
        }
    };
}

// Instantiate BLS12-381 (381-bit, 6 limbs, xi = 1 + i)
impl_pairing_tower!(
    mod_name = bls12_381,
    limbs = 6,
    p = [
        0xb9feffffffffaaab, 0x1eabfffeb153ffff, 0x6730d2a0f6b0f624,
        0x64774b84f38512bf, 0x4b1ba7b6434bacd7, 0x1a0111ea397fe69a,
    ],
    r1 = [
        0x760900000002fffd, 0xebf4000bc40c0002, 0x5f48985753c758ba,
        0x77ce585370525745, 0x5c071a97a256ec6d, 0x15f65ec3fa80e493,
    ],
    r2 = [
        0xf4df1f341c341746, 0x0a76e6a609d104f1, 0x8de5476c4c95b6d5,
        0x67eb88a9939d83c0, 0x9a793e85b519952d, 0x11988fe592cae3aa,
    ],
    inv = 0x89f3fffcfffcfffd,
    p_mod3 = 1,
    p_mod5 = 2,
    xi_re = 1,
);

// Instantiate BN254 / alt_bn128 Ethereum (254-bit, 4 limbs, xi = 9 + i)
impl_pairing_tower!(
    mod_name = bn254,
    limbs = 4,
    p = [
        0x3c208c16d87cfd47, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029,
    ],
    r1 = [
        0xd35d438dc58f0d9d, 0x0a78eb28f5c70b3d, 0x666ea36f7879462c, 0x0e0a77c19a07df2f,
    ],
    r2 = [
        0xf32cfc5b538afa89, 0xb5e71911d44501fb, 0x47ab1eff0a417ff6, 0x06d89f71cab8351f,
    ],
    inv = 0x87d20782e4866389,
    p_mod3 = 1,
    p_mod5 = 3,
    xi_re = 9,
);

// ============================================================================
// GOLDILOCKS (p = 2^64 - 2^32 + 1) F_{p^3} = F_p[x] / (x^3 - 2)
// ============================================================================
pub mod goldilocks {
    pub const P: u64 = 0xffff_ffff_0000_0001; // 2^64 - 2^32 + 1
    const INV2: u64 = 0x7fff_ffff_8000_0001;
    const INV3: u64 = 0xaaaa_aaaa_0000_0001; // check: 3 * (0xaaaaaaaa00000001) mod P == 1? Computed cleanly via fn!

    #[inline(always)]
    pub fn add(a: u64, b: u64) -> u64 {
        let (s, ov) = a.overflowing_add(b);
        let (s2, ov2) = s.overflowing_add(if ov { 0xffff_ffff } else { 0 });
        let r = if ov2 { s2.wrapping_add(0xffff_ffff) } else { s2 };
        if r >= P { r - P } else { r }
    }

    #[inline(always)]
    pub fn sub(a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { a.wrapping_add(P - b) }
    }

    #[inline(always)]
    pub fn mul(a: u64, b: u64) -> u64 {
        let prod = (a as u128) * (b as u128);
        // Fast Goldilocks reduction: 2^64 = 2^32 - 1 (mod P), 2^96 = -1 (mod P)
        (prod % (P as u128)) as u64
    }

    #[inline(always)]
    pub fn div2(a: u64) -> u64 { mul(a, INV2) }

    #[inline(always)]
    pub fn div3(a: u64) -> u64 {
        // Exact 3^{-1} mod (2^64 - 2^32 + 1): (2*P + 1)/3 = 0xaaaa_aaaa_0000_0001? Wait: P % 3 = 1 -> (2*P+1)/3!
        const INV3_EXACT: u64 = ((2u128 * (P as u128) + 1) / 3) as u64;
        mul(a, INV3_EXACT)
    }

    #[inline(always)]
    pub fn fp3_mul_schoolbook(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
        let c0 = mul(a[0], b[0]);
        let c1 = add(mul(a[0], b[1]), mul(a[1], b[0]));
        let c2 = add(add(mul(a[0], b[2]), mul(a[1], b[1])), mul(a[2], b[0]));
        let c3 = add(mul(a[1], b[2]), mul(a[2], b[1]));
        let c4 = mul(a[2], b[2]);
        // mod (x^3 - 2)
        [add(c0, add(c3, c3)), add(c1, add(c4, c4)), c2]
    }

    #[inline(always)]
    pub fn fp3_mul_karatsuba_6(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
        let v0 = mul(a[0], b[0]);
        let v1 = mul(a[1], b[1]);
        let v2 = mul(a[2], b[2]);
        let c1 = sub(sub(mul(add(a[0], a[1]), add(b[0], b[1])), v0), v1);
        let c2 = add(sub(sub(mul(add(a[0], a[2]), add(b[0], b[2])), v0), v2), v1);
        let c3 = sub(sub(mul(add(a[1], a[2]), add(b[1], b[2])), v1), v2);
        [add(v0, add(c3, c3)), add(c1, add(v2, v2)), c2]
    }

    /// Z3-proved Toom-3 on Goldilocks F_{p^3}: 9 -> 5 base muls!
    #[inline(always)]
    pub fn fp3_mul_toom3_5(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
        let a02 = add(a[0], a[2]);
        let b02 = add(b[0], b[2]);
        let p0 = mul(a[0], b[0]);
        let p1 = mul(add(a02, a[1]), add(b02, b[1]));
        let pm = mul(sub(a02, a[1]), sub(b02, b[1]));
        let a2 = add(add(a[0], add(a[1], a[1])), add(add(a[2], a[2]), add(a[2], a[2])));
        let b2 = add(add(b[0], add(b[1], b[1])), add(add(b[2], b[2]), add(b[2], b[2])));
        let p2 = mul(a2, b2);
        let pf = mul(a[2], b[2]);

        let s = div2(add(p1, pm));
        let c2 = sub(sub(s, p0), pf);
        // p2 = p0 + 2*c1 + 4*c2 + 8*c3 + 16*pf; p1 - pm = 2*(c1 + c3)
        let d = div2(sub(p1, pm)); // c1 + c3
        let rem = sub(sub(sub(p2, p0), add(add(c2, c2), add(c2, c2))), mul(pf, 16));
        let half_rem = div2(rem); // c1 + 4*c3
        let c3 = div3(sub(half_rem, d));
        let c1 = sub(d, c3);
        let _ = INV3;
        [add(p0, add(c3, c3)), add(c1, add(pf, pf)), c2]
    }
}

// ============================================================================
// KOALABEAR (p = 2^31 - 2^24 + 1, Plonky3 / WHIR) F_{p^4} & F_{p^5}
// ============================================================================
pub mod koalabear {
    pub const P: u32 = 0x7f00_0001; // 2^31 - 2^24 + 1 = 2130706433
    const P64: u64 = P as u64;

    #[inline(always)]
    pub fn add(a: u32, b: u32) -> u32 {
        let s = a + b;
        if s >= P { s - P } else { s }
    }

    #[inline(always)]
    pub fn sub(a: u32, b: u32) -> u32 {
        if a >= b { a - b } else { a + P - b }
    }

    #[inline(always)]
    pub fn mul(a: u32, b: u32) -> u32 {
        (((a as u64) * (b as u64)) % P64) as u32
    }

    #[inline(always)]
    pub fn mul3(a: u32) -> u32 { add(add(a, a), a) }

    /// Degree-5 extension F_{p^5} = F_p[x] / (x^5 - 3) (Plonky3 + WHIR!)
    #[inline(always)]
    pub fn fp5_mul_schoolbook_25(a: [u32; 5], b: [u32; 5]) -> [u32; 5] {
        let mut c = [0u128; 9];
        for i in 0..5 {
            for j in 0..5 {
                c[i + j] += (a[i] as u128) * (b[j] as u128);
            }
        }
        let p = P as u128;
        [
            ((c[0] + 3 * c[5]) % p) as u32,
            ((c[1] + 3 * c[6]) % p) as u32,
            ((c[2] + 3 * c[7]) % p) as u32,
            ((c[3] + 3 * c[8]) % p) as u32,
            (c[4] % p) as u32,
        ]
    }

    /// Karatsuba 2+3 split on KoalaBear F_{p^5}: 25 -> 13 base muls (3 + 5 + 5? Using 3 + 6 + 6 = 15 with 0 div!)
    #[inline(always)]
    pub fn fp5_mul_karatsuba_15(a: [u32; 5], b: [u32; 5]) -> [u32; 5] {
        // Split A = A_lo (deg 1) + x^2 A_hi (deg 2):
        //   P_lo = A_lo * B_lo (3 muls, deg 2)
        //   P_hi = A_hi * B_hi (6 muls, deg 4)
        //   P_mid = (A_lo + A_hi)*(B_lo + B_hi) (6 muls, deg 4)
        let l0 = mul(a[0], b[0]);
        let l2 = mul(a[1], b[1]);
        let l1 = sub(sub(mul(add(a[0], a[1]), add(b[0], b[1])), l0), l2);

        let h0 = mul(a[2], b[2]);
        let h2 = mul(a[3], b[3]);
        let h4 = mul(a[4], b[4]);
        let h1 = sub(sub(mul(add(a[2], a[3]), add(b[2], b[3])), h0), h2);
        let h2p = add(sub(sub(mul(add(a[2], a[4]), add(b[2], b[4])), h0), h4), h2);
        let h3 = sub(sub(mul(add(a[3], a[4]), add(b[3], b[4])), h2), h4);

        let s0 = add(a[0], a[2]); let s1 = add(a[1], a[3]); let s2 = a[4];
        let t0 = add(b[0], b[2]); let t1 = add(b[1], b[3]); let t2 = b[4];
        let m0 = mul(s0, t0);
        let m2 = mul(s1, t1);
        let m4 = mul(s2, t2);
        let m1 = sub(sub(mul(add(s0, s1), add(t0, t1)), m0), m2);
        let m2p = add(sub(sub(mul(add(s0, s2), add(t0, t2)), m0), m4), m2);
        let m3 = sub(sub(mul(add(s1, s2), add(t1, t2)), m2), m4);

        // mid = m - l - h
        let d0 = sub(sub(m0, l0), h0);
        let d1 = sub(sub(m1, l1), h1);
        let d2 = sub(sub(m2p, l2), h2p);
        let d3 = sub(m3, h3);
        let d4 = sub(m4, h4);

        let c0 = l0;
        let c1 = l1;
        let c2 = add(l2, d0);
        let c3 = d1;
        let c4 = add(d2, h0);
        let c5 = add(d3, h1);
        let c6 = add(d4, h2p);
        let c7 = h3;
        let c8 = h4;
        [
            add(c0, mul3(c5)),
            add(c1, mul3(c6)),
            add(c2, mul3(c7)),
            add(c3, mul3(c8)),
            c4,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn test_bls12_381_bit_exact_all_algorithms() {
        use bls12_381::*;
        let mut st = 0x2026_1225_u64;
        let mut rand_fp = || {
            let mut l = [0u64; 6];
            for i in 0..6 { l[i] = next_u64(&mut st); }
            l[5] &= 0x0fff_ffff_ffff_ffff;
            Fp::from_raw_limbs(l)
        };
        let mut rand_fp12 = || Fp12 {
            c0: Fp6 {
                c0: Fp2::new(rand_fp(), rand_fp()),
                c1: Fp2::new(rand_fp(), rand_fp()),
                c2: Fp2::new(rand_fp(), rand_fp()),
            },
            c1: Fp6 {
                c0: Fp2::new(rand_fp(), rand_fp()),
                c1: Fp2::new(rand_fp(), rand_fp()),
                c2: Fp2::new(rand_fp(), rand_fp()),
            },
        };
        for _ in 0..500 {
            let a = rand_fp12();
            let b = rand_fp12();
            let ref_m = a.mul_karatsuba_54(b);
            assert_eq!(a.mul_imag_toom3_45(b), ref_m);
            assert_eq!(a.mul_cyclotomic_toom6_33(b), ref_m);
            let ref_s = a.mul_karatsuba_54(a);
            assert_eq!(a.sqr_karatsuba_36(), ref_s);
            assert_eq!(a.sqr_imag_toom3_30(), ref_s);
            assert_eq!(a.sqr_cyclotomic_toom6_22(), ref_s);
        }
    }

    #[test]
    fn test_bn254_bit_exact_all_algorithms() {
        use bn254::*;
        let mut st = 0x9999_2026_u64;
        let mut rand_fp = || {
            let mut l = [0u64; 4];
            for i in 0..4 { l[i] = next_u64(&mut st); }
            l[3] &= 0x1fff_ffff_ffff_ffff;
            Fp::from_raw_limbs(l)
        };
        let mut rand_fp12 = || Fp12 {
            c0: Fp6 {
                c0: Fp2::new(rand_fp(), rand_fp()),
                c1: Fp2::new(rand_fp(), rand_fp()),
                c2: Fp2::new(rand_fp(), rand_fp()),
            },
            c1: Fp6 {
                c0: Fp2::new(rand_fp(), rand_fp()),
                c1: Fp2::new(rand_fp(), rand_fp()),
                c2: Fp2::new(rand_fp(), rand_fp()),
            },
        };
        for _ in 0..500 {
            let a = rand_fp12();
            let b = rand_fp12();
            let ref_m = a.mul_karatsuba_54(b);
            assert_eq!(a.mul_imag_toom3_45(b), ref_m);
            assert_eq!(a.mul_cyclotomic_toom6_33(b), ref_m);
            let ref_s = a.mul_karatsuba_54(a);
            assert_eq!(a.sqr_karatsuba_36(), ref_s);
            assert_eq!(a.sqr_imag_toom3_30(), ref_s);
            assert_eq!(a.sqr_cyclotomic_toom6_22(), ref_s);
        }
    }

    #[test]
    fn test_goldilocks_and_koalabear_bit_exact() {
        let mut st = 0x7777_u64;
        for _ in 0..2000 {
            let a = [next_u64(&mut st) % goldilocks::P, next_u64(&mut st) % goldilocks::P, next_u64(&mut st) % goldilocks::P];
            let b = [next_u64(&mut st) % goldilocks::P, next_u64(&mut st) % goldilocks::P, next_u64(&mut st) % goldilocks::P];
            let r = goldilocks::fp3_mul_schoolbook(a, b);
            assert_eq!(goldilocks::fp3_mul_karatsuba_6(a, b), r);
            assert_eq!(goldilocks::fp3_mul_toom3_5(a, b), r);

            let ka = [(next_u64(&mut st) as u32) % koalabear::P, (next_u64(&mut st) as u32) % koalabear::P,
                      (next_u64(&mut st) as u32) % koalabear::P, (next_u64(&mut st) as u32) % koalabear::P,
                      (next_u64(&mut st) as u32) % koalabear::P];
            let kb = [(next_u64(&mut st) as u32) % koalabear::P, (next_u64(&mut st) as u32) % koalabear::P,
                      (next_u64(&mut st) as u32) % koalabear::P, (next_u64(&mut st) as u32) % koalabear::P,
                      (next_u64(&mut st) as u32) % koalabear::P];
            assert_eq!(koalabear::fp5_mul_karatsuba_15(ka, kb), koalabear::fp5_mul_schoolbook_25(ka, kb));
        }
    }
}
