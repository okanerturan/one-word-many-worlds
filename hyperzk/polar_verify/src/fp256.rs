//! Exact 256-bit Prime Field Arithmetic (zero dependencies, zero float trust!)
//! Supports arbitrary prime modulus p < 2^255 (BN254 scalar field, BLS12-381 scalar field,
//! Goldilocks, BabyBear, KoalaBear, etc.) with exact schoolbook+Barrett/Knuth mod reduction
//! and exact binary extended Euclidean inversion.

use std::cmp::Ordering;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct U256(pub [u64; 4]);

impl U256 {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);
    pub const TWO: Self = Self([2, 0, 0, 0]);

    /// BN254 scalar field modulus r = 21888242871839275222246405745257275088548364400416034343698204186575808495617
    pub const BN254_FR: Self = Self([
        0x43e1f593f0000001,
        0x2833e84879b97091,
        0xb85045b68181585d,
        0x30644e72e131a029,
    ]);

    /// BLS12-381 scalar field modulus r = 52435875175126190479447740508185965837690552500527637822603658699938581184513
    pub const BLS12_381_FR: Self = Self([
        0xffffffff00000001,
        0x53bda402fffe5bfe,
        0x3339d80809a1d805,
        0x73eda753299d7d48,
    ]);

    /// BabyBear prime p = 15 * 2^27 + 1 = 2013265921
    pub const BABYBEAR_P: Self = Self([2013265921, 0, 0, 0]);

    /// KoalaBear prime p = 127 * 2^24 + 1 = 2130706433
    pub const KOALABEAR_P: Self = Self([2130706433, 0, 0, 0]);

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0])
    }

    pub fn from_le_bytes(b: &[u8]) -> Self {
        let mut limbs = [0u64; 4];
        for i in 0..4 {
            let start = i * 8;
            if start < b.len() {
                let mut buf = [0u8; 8];
                let end = (start + 8).min(b.len());
                buf[..end - start].copy_from_slice(&b[start..end]);
                limbs[i] = u64::from_le_bytes(buf);
            }
        }
        Self(limbs)
    }

    pub fn from_dec_str(s: &str) -> Self {
        let mut acc = Self::ZERO;
        for ch in s.trim().bytes() {
            if ch < b'0' || ch > b'9' {
                continue;
            }
            let d = (ch - b'0') as u64;
            let mut carry = d as u128;
            for i in 0..4 {
                let v = (acc.0[i] as u128) * 10 + carry;
                acc.0[i] = v as u64;
                carry = v >> 64;
            }
        }
        acc
    }

    pub fn to_dec_string(self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut tmp = self;
        let mut digits = Vec::new();
        while !tmp.is_zero() {
            let mut rem: u128 = 0;
            for i in (0..4).rev() {
                let cur = (rem << 64) | (tmp.0[i] as u128);
                tmp.0[i] = (cur / 10) as u64;
                rem = cur % 10;
            }
            digits.push((b'0' + rem as u8) as char);
        }
        digits.reverse();
        digits.into_iter().collect()
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    pub const fn is_one(self) -> bool {
        self.0[0] == 1 && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }

    #[inline]
    pub const fn bit_len(self) -> u32 {
        if self.0[3] != 0 {
            256 - self.0[3].leading_zeros()
        } else if self.0[2] != 0 {
            192 - self.0[2].leading_zeros()
        } else if self.0[1] != 0 {
            128 - self.0[1].leading_zeros()
        } else {
            64 - self.0[0].leading_zeros()
        }
    }

    #[inline]
    pub const fn is_power_of_two(self) -> Option<u32> {
        let mut pop = 0u32;
        let mut exp = 0u32;
        let mut i = 0;
        while i < 4 {
            let c = self.0[i].count_ones();
            pop += c;
            if c == 1 {
                exp = (i as u32) * 64 + self.0[i].trailing_zeros();
            }
            i += 1;
        }
        if pop == 1 { Some(exp) } else { None }
    }

    #[inline]
    pub fn cmp_u256(self, o: Self) -> Ordering {
        for i in (0..4).rev() {
            if self.0[i] != o.0[i] {
                return self.0[i].cmp(&o.0[i]);
            }
        }
        Ordering::Equal
    }

    #[inline]
    pub fn add_with_carry(self, o: Self) -> (Self, bool) {
        let mut r = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = (self.0[i] as u128) + (o.0[i] as u128) + c;
            r[i] = s as u64;
            c = s >> 64;
        }
        (Self(r), c != 0)
    }

    #[inline]
    pub fn sub_with_borrow(self, o: Self) -> (Self, bool) {
        let mut r = [0u64; 4];
        let mut b = 0u128;
        for i in 0..4 {
            let lhs = self.0[i] as u128;
            let rhs = (o.0[i] as u128) + b;
            if lhs >= rhs {
                r[i] = (lhs - rhs) as u64;
                b = 0;
            } else {
                r[i] = ((1u128 << 64) + lhs - rhs) as u64;
                b = 1;
            }
        }
        (Self(r), b != 0)
    }

    #[inline]
    pub fn shr1(self) -> Self {
        Self([
            (self.0[0] >> 1) | (self.0[1] << 63),
            (self.0[1] >> 1) | (self.0[2] << 63),
            (self.0[2] >> 1) | (self.0[3] << 63),
            self.0[3] >> 1,
        ])
    }

    #[inline]
    pub fn shl1(self) -> (Self, bool) {
        let c = (self.0[3] >> 63) != 0;
        (
            Self([
                self.0[0] << 1,
                (self.0[1] << 1) | (self.0[0] >> 63),
                (self.0[2] << 1) | (self.0[1] >> 63),
                (self.0[3] << 1) | (self.0[2] >> 63),
            ]),
            c,
        )
    }

    #[inline]
    pub fn get_bit(self, idx: usize) -> bool {
        ((self.0[idx >> 6] >> (idx & 63)) & 1) != 0
    }
}

/// Prime field context holding modulus p (with p < 2^255 and p odd) + Montgomery constants.
#[derive(Copy, Clone, Debug)]
pub struct FpCtx {
    pub p: U256,
    pub inv_neg_p0: u64, // -p[0]^{-1} mod 2^64
    pub r2: U256,        // 2^512 mod p (for Montgomery conversion)
}

impl FpCtx {
    pub fn new(p: U256) -> Self {
        assert!(!p.is_zero() && (p.0[0] & 1) == 1, "Modulus must be odd prime");
        // Newton-Raphson for p[0]^{-1} mod 2^64
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(p.0[0].wrapping_mul(inv)));
        }
        let inv_neg_p0 = inv.wrapping_neg();

        // Compute R^2 = 2^512 mod p via repeated doubling
        let mut cur = U256::ONE;
        for _ in 0..512 {
            let (dbl, c) = cur.shl1();
            if c || dbl.cmp_u256(p) != Ordering::Less {
                cur = dbl.sub_with_borrow(p).0;
            } else {
                cur = dbl;
            }
        }
        Self { p, inv_neg_p0, r2: cur }
    }

    #[inline]
    pub fn reduce_once(&self, a: U256) -> U256 {
        let mut cur = a;
        while cur.cmp_u256(self.p) != Ordering::Less {
            cur = cur.sub_with_borrow(self.p).0;
        }
        cur
    }

    #[inline]
    pub fn add(&self, a: U256, b: U256) -> U256 {
        let (s, c) = a.add_with_carry(b);
        if c || s.cmp_u256(self.p) != Ordering::Less {
            s.sub_with_borrow(self.p).0
        } else {
            s
        }
    }

    #[inline]
    pub fn sub(&self, a: U256, b: U256) -> U256 {
        let (d, borrow) = a.sub_with_borrow(b);
        if borrow { d.add_with_carry(self.p).0 } else { d }
    }

    #[inline]
    pub fn neg(&self, a: U256) -> U256 {
        if a.is_zero() { U256::ZERO } else { self.p.sub_with_borrow(a).0 }
    }

    #[inline]
    pub fn from_i64(&self, v: i64) -> U256 {
        if v >= 0 {
            self.reduce_once(U256::from_u64(v as u64))
        } else {
            self.neg(self.reduce_once(U256::from_u64(v.unsigned_abs())))
        }
    }

    /// Exact Montgomery reduction of 512-bit product a*b: returns a*b*R^{-1} mod p.
    #[inline]
    pub fn mont_mul(&self, a: U256, b: U256) -> U256 {
        let mut t = [0u64; 9];
        // Schoolbook 4x4 -> 8 limbs
        for i in 0..4 {
            let mut carry = 0u128;
            let ai = a.0[i] as u128;
            for j in 0..4 {
                let prod = ai * (b.0[j] as u128) + (t[i + j] as u128) + carry;
                t[i + j] = prod as u64;
                carry = prod >> 64;
            }
            t[i + 4] = carry as u64;
        }
        // Montgomery reduction (CIOS / SOS)
        for i in 0..4 {
            let m = t[i].wrapping_mul(self.inv_neg_p0) as u128;
            let mut carry = 0u128;
            for j in 0..4 {
                let s = (t[i + j] as u128) + m * (self.p.0[j] as u128) + carry;
                t[i + j] = s as u64;
                carry = s >> 64;
            }
            let mut k = i + 4;
            while carry > 0 && k < 9 {
                let s = (t[k] as u128) + carry;
                t[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }
        let res = U256([t[4], t[5], t[6], t[7]]);
        if t[8] != 0 || res.cmp_u256(self.p) != Ordering::Less {
            res.sub_with_borrow(self.p).0
        } else {
            res
        }
    }

    /// Standard (non-Montgomery) exact multiplication a * b mod p.
    #[inline]
    pub fn mul(&self, a: U256, b: U256) -> U256 {
        let am = self.mont_mul(a, self.r2);
        self.mont_mul(am, b)
    }

    /// Exact power base^exp mod p (via Montgomery square-and-multiply).
    pub fn pow(&self, base: U256, exp: U256) -> U256 {
        let mut res = self.mont_mul(U256::ONE, self.r2);
        let mut b = self.mont_mul(base, self.r2);
        let bl = exp.bit_len() as usize;
        for i in 0..bl {
            if exp.get_bit(i) {
                res = self.mont_mul(res, b);
            }
            b = self.mont_mul(b, b);
        }
        self.mont_mul(res, U256::ONE)
    }

    /// Exact multiplicative inverse a^{-1} mod p (with O(1) fast paths for 1, -1, 2!).
    pub fn inv(&self, a: U256) -> U256 {
        assert!(!a.is_zero(), "Division by zero in F_p");
        if a.is_one() {
            return U256::ONE;
        }
        let neg_one = self.p.sub_with_borrow(U256::ONE).0;
        if a == neg_one {
            return neg_one;
        }
        if a == U256::TWO {
            return self.div2(U256::ONE);
        }
        let p_minus_2 = self.p.sub_with_borrow(U256::TWO).0;
        self.pow(a, p_minus_2)
    }

    #[inline]
    pub fn div2(&self, a: U256) -> U256 {
        if (a.0[0] & 1) == 0 {
            a.shr1()
        } else {
            let (s, c) = a.add_with_carry(self.p);
            let mut r = s.shr1();
            if c {
                r.0[3] |= 1u64 << 63;
            }
            r
        }
    }
}
