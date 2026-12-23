//! The sine and cosine.
//!
//! `|x| = k pi/512 + r` with `|r| <= pi/1024` (a little more, as `k` comes
//! from a rounded product), by a Cody–Waite reduction in binary64 below
//! `2^20` and from an integer product with the bits of `1/pi` (Payne–Hanek)
//! above. With `j = k mod 1024`, the quadrant `j >> 8` and `i = j mod 256`,
//! `sin(pi i/512 + r) = T[i] cos(r) + T[256 - i] sin(r)` and
//! `cos(pi i/512 + r) = T[256 - i] cos(r) - T[i] sin(r)`, from a table of
//! `T[i] = sin(pi i/512)` in double-double and polynomials for `sin(r)` and
//! `cos(r)` in binary64. Where the rounding test fails, the accurate path
//! computes the value in fixed point from the exact input. See
//! `docs/functions/f64-sin-cos.md`.

use super::tables::trig::{
    COS_FAST, INV_PI, PI_32_FIX, PI_512, REDUCE, SIN_ANCHOR_FIX, SIN_FAST, SIN_T,
};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
pub(super) const SIGN: u64 = 1 << 63;

/// The fraction bits of a binary64.
pub(super) const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
pub(super) const INF: u64 = 0x7ff0_0000_0000_0000;

/// `2^-26`: below it in magnitude, `sin(x)` rounds to `x`. `x - sin(x)` is
/// under `|x|^3/6`, below `2^-54.58 |x|`, and the midpoint between `x` and
/// its neighbour toward zero lies at least `2^-54 |x|` away.
const SIN_TINY: u64 = 0x3e50_0000_0000_0000;

/// `2^-27`: below it in magnitude, `cos(x)` rounds to 1. `1 - cos(x)` is
/// under `x^2/2 < 2^-55`, and the midpoint below 1 is `1 - 2^-54`.
const COS_TINY: u64 = 0x3e40_0000_0000_0000;

/// `2^20`: below it, the Cody–Waite reduction, with `k < 2^27.35`.
const MODERATE: u64 = 0x4130_0000_0000_0000;

/// `1.5 * 2^52`, whose binary64 neighbours are 1 apart. For `|t| < 2^51`,
/// `t + SHIFT` is `t` rounded to the nearest integer `k`, ties to even, plus
/// `SHIFT`, and its bits less those of `SHIFT` are `k`.
pub(super) const SHIFT: f64 = 6_755_399_441_055_744.0;

/// The fast path's error bound relative to `|hi|`: `2^-65`, above what the
/// polynomials, their evaluation and the sum can lose on either path, with
/// the rounding test's own margin. See `docs/functions/f64-sin-cos.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 65) << 52);

/// The Cody–Waite reduction's error bound per unit of `k`: `2^-112`, above
/// its `k 2^-112.99`.
const ERR_K: f64 = f64::from_bits((1023 - 112) << 52);

/// The integer reduction's absolute error bound: `2^-134`, above its
/// `2^-134.77` (the window of `1/pi` and the 128 bits kept).
const ERR_LARGE: f64 = f64::from_bits((1023 - 134) << 52);

/// The quarter turns added to the angle: the sine is the value at
/// `x + 0 pi/2`, the cosine at `x + pi/2`.
pub(super) const SIN_QUARTER: usize = 0;
pub(super) const COS_QUARTER: usize = 1;

/// Returns the sine of `x` (in radians), correctly rounded.
///
/// Replaces [`f64::sin`](https://doc.rust-lang.org/std/primitive.f64.html#method.sin).
/// [`sin_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `sin(-x) = -sin(x)`. The result is `x` itself for `|x| < 2^-26`, and
/// exact only at zero.
///
/// # Method
///
/// `|x| = k pi/512 + r` with `|r| <= pi/1024`, by a Cody–Waite reduction in
/// binary64 below `2^20` and from an integer product with the bits of `1/pi`
/// above, and `sin(x)` from a 257-entry table of `sin(pi i/512)` in
/// double-double and degree-7 and degree-6 polynomials for `sin(r)` and
/// `cos(r)`. If the rounding test fails (about one input in 2^11), the sine
/// is computed in 126-bit fixed point from the exact input, and in 382-bit
/// fixed point where that cannot decide. On AArch64 the fast path uses the
/// hardware's fused multiply-add; elsewhere, and in [`sin_const`], only
/// binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn sin(x: f64) -> f64 {
    hw_or_portable!(sin_hw(x), sin_const(x))
}

/// Returns the sine of `x` (in radians), correctly rounded, as a `const fn`.
///
/// The same function as [`sin`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn sin_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(SIN_TINY) >= INF - SIN_TINY {
        return rare(x, SIN_TINY, x);
    }
    let red = reduce(ax);
    let poly = Poly::portable(&red);
    let fast = poly.value_portable(red.j, SIN_QUARTER, &red, x.is_sign_negative());
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => accurate(x, SIN_QUARTER),
    }
}

/// Returns the cosine of `x` (in radians), correctly rounded.
///
/// Replaces [`f64::cos`](https://doc.rust-lang.org/std/primitive.f64.html#method.cos).
/// [`cos_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `cos(-x) = cos(x)`. The result is 1 for `|x| < 2^-27`, and exact only
/// at zero.
///
/// # Method
///
/// As for [`sin`], a quarter turn on: `cos(x) = sin(|x| + pi/2)`.
#[must_use]
#[inline]
pub fn cos(x: f64) -> f64 {
    hw_or_portable!(cos_hw(x), cos_const(x))
}

/// Returns the cosine of `x` (in radians), correctly rounded, as a `const fn`.
///
/// The same function as [`cos`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn cos_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(COS_TINY) >= INF - COS_TINY {
        return rare(x, COS_TINY, 1.0);
    }
    let red = reduce(ax);
    let poly = Poly::portable(&red);
    let fast = poly.value_portable(red.j, COS_QUARTER, &red, false);
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => accurate(x, COS_QUARTER),
    }
}

/// Returns `(sin(x), cos(x))` (in radians), each correctly rounded.
///
/// Replaces [`f64::sin_cos`](https://doc.rust-lang.org/std/primitive.f64.html#method.sin_cos).
/// [`sin_cos_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// The results are always exactly `(sin(x), cos(x))`: the argument reduction
/// and the polynomials in the reduced argument are computed once and shared,
/// and each value is then finished by the same code as the single function.
///
/// # Special values
///
/// As for [`sin`] and [`cos`].
#[must_use]
#[inline]
pub fn sin_cos(x: f64) -> (f64, f64) {
    hw_or_portable!(sin_cos_hw(x), sin_cos_const(x))
}

/// Returns `(sin(x), cos(x))` (in radians), each correctly rounded, as a
/// `const fn`.
///
/// The same function as [`sin_cos`], with the same result for every input.
#[must_use]
#[inline]
pub const fn sin_cos_const(x: f64) -> (f64, f64) {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(COS_TINY) >= INF - COS_TINY {
        return (rare(x, SIN_TINY, x), rare(x, COS_TINY, 1.0));
    }
    if ax < SIN_TINY {
        return (x, cos_const(x));
    }
    let red = reduce(ax);
    let poly = Poly::portable(&red);
    let s = poly.value_portable(red.j, SIN_QUARTER, &red, x.is_sign_negative());
    let c = poly.value_portable(red.j, COS_QUARTER, &red, false);
    (finish(s, x, SIN_QUARTER), finish(c, x, COS_QUARTER))
}

with_hw! {
    /// [`sin_const`] with hardware fused multiply-add in the polynomials and
    /// the sum; see `docs/functions/f64-sin-cos.md`.
    #[inline(always)]
    fn sin_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(SIN_TINY) >= INF - SIN_TINY {
            return rare(x, SIN_TINY, x);
        }
        let red = reduce(ax);
        let poly = Poly::hw(&red);
        let fast = poly.value_hw(red.j, SIN_QUARTER, &red, x.is_sign_negative());
        finish(fast, x, SIN_QUARTER)
    }

    /// [`cos_const`] with hardware fused multiply-add.
    #[inline(always)]
    fn cos_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(COS_TINY) >= INF - COS_TINY {
            return rare(x, COS_TINY, 1.0);
        }
        let red = reduce(ax);
        let poly = Poly::hw(&red);
        let fast = poly.value_hw(red.j, COS_QUARTER, &red, false);
        finish(fast, x, COS_QUARTER)
    }

    /// [`sin_cos_const`] with hardware fused multiply-add.
    #[inline(always)]
    fn sin_cos_hw(x: f64) -> (f64, f64) {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(COS_TINY) >= INF - COS_TINY {
            return (rare(x, SIN_TINY, x), rare(x, COS_TINY, 1.0));
        }
        if ax < SIN_TINY {
            return (x, cos_hw(x));
        }
        let red = reduce(ax);
        let poly = Poly::hw(&red);
        let s = poly.value_hw(red.j, SIN_QUARTER, &red, x.is_sign_negative());
        let c = poly.value_hw(red.j, COS_QUARTER, &red, false);
        (finish(s, x, SIN_QUARTER), finish(c, x, COS_QUARTER))
    }
}

/// The result for `|x|` below the threshold `tiny` (`small`: `x` for the
/// sine and the tangent, 1 for the cosine), and for `±inf` and NaN.
#[inline(always)]
pub(super) const fn rare(x: f64, tiny: u64, small: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax < tiny {
        small
    } else if ax == INF {
        F64_DOMAIN_NAN
    } else {
        quiet_f64(x)
    }
}

/// The fast path's result if its rounding test passes, and the accurate
/// path's otherwise.
#[inline(always)]
const fn finish(fast: Fast, x: f64, quarter: usize) -> f64 {
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => accurate(x, quarter),
    }
}

/// `|x| = k pi/512 + rh + rl`, within `err` of the exact reduction.
pub(super) struct Reduced {
    /// `k mod 1024`.
    pub(super) j: usize,
    pub(super) rh: f64,
    pub(super) rl: f64,
    /// The bound on `|rh + rl - (|x| - k pi/512)|`.
    pub(super) err: f64,
}

/// The fast path's result, `hi + lo`, unnormalized, and the bound on its
/// error for the rounding test.
pub(super) struct Fast {
    pub(super) hi: f64,
    pub(super) lo: f64,
    pub(super) err: f64,
}

/// The reduction of `|x|`, with bits `ax`, `2^-27 <= |x| < inf`.
///
/// Below `2^20`, Cody–Waite: `k = round(RN(|x| RN(512/pi)))`, below
/// `2^27.35`, and `r = ((|x| - k P1) - k P2) - k P3` with
/// `P1 + P2 + P3 = pi/512` to `2^-117.04` and `P1`, `P2` of 25 bits.
/// `RN(|x| RN(512/pi))` is within `2^-52` relative of `u = 512 |x|/pi`, so
/// `|u - k| <= 1/2 + 2^-24.6`.
///
/// - `k P1` and `k P2` are exact (28 + 25 bits).
/// - `a = |x| - k P1` is exact. For `k = 0` trivially. With
///   `2^e <= |x| < 2^(e + 1)`, `|x|` is a multiple of `2^(e - 52)`. For
///   `k = 1`, `|x| >= (pi/1024) (1 - 2^-23) > 2^-9`, `P1` is a multiple of
///   `2^-32`, and `|a| < 2^-8 <= 2^(e + 1)`. For `k >= 2`,
///   `k P1 >= 0.79 |x| >= 2^(e - 1)` is a multiple of `2^(e - 53)`, and
///   `|a| <= |x|/3 + k |P2 + P3| < 2^e`. Either way 53 bits suffice.
/// - `a - k P2` is exact as `s + t` (TwoSum), and `t - k P3` rounds once,
///   by under `2^-53 (|t| + k |P3|)`, `k P3` too, with `|P3| < 2^-61.85` and
///   `|t| <= 2^-53 |s| < 2^-53 (2^-8.3 + k 2^-33.9)`; the final TwoSum is
///   exact.
///
/// In all, within `k (2^-117.04 + 2^-114.85 + 2^-114.85 + 2^-114.35)`, under
/// `k 2^-112.99` ([`ERR_K`]). For `k = 0`, `r = |x|` exactly.
///
/// From `2^20` up, [`reduce_large`].
#[inline(always)]
pub(super) const fn reduce(ax: u64) -> Reduced {
    if ax >= MODERATE {
        return reduce_large(ax);
    }
    let x = f64::from_bits(ax);
    let [inv, p1, p2, p3] = REDUCE;
    let shifted = x * inv + SHIFT;
    let k = shifted - SHIFT;
    let a = x - k * p1;
    let s = dd::two_sum(a, -(k * p2));
    let r = dd::two_sum(s.hi, s.lo - k * p3);
    #[allow(clippy::cast_possible_truncation, reason = "the low bits of k")]
    let j = shifted.to_bits() as usize & 1023;
    Reduced {
        j,
        rh: r.hi,
        rl: r.lo,
        err: k * ERR_K,
    }
}

/// [`reduce`] for `|x| >= 2^20`, from the integer product of the significand
/// with 192 bits of `1/pi`.
///
/// `|x| = m 2^(e - 52)` with the integer `m < 2^53`, so
/// `|x| / (2 pi) = m 2^p / pi` with `p = e - 53`, and the bits of `1/pi` above
/// `2^-p` contribute integers, which do not matter modulo 1. With `W` the 192
/// bits from `2^-(p + 1)` down (`p >= -33`), `v = frac(|x| / (2 pi))` is
/// `frac(m W 2^-192)` to within `m 2^-192 < 2^-139`, short. Then
/// `k = round(1024 v) mod 1024`, and the 128 bits below `k`, read as signed,
/// give `d = 1024 v - k` in `[-1/2, 1/2)` to within `2^-128 + 2^-129`, and
/// `r = d pi/512` to within `2^-134.77` ([`ERR_LARGE`]), less its rounding
/// to double-double: under `2^-102.9` relative, which the fast path's
/// relative bound absorbs.
#[inline(never)]
const fn reduce_large(ax: u64) -> Reduced {
    let m = (ax & FRAC) | (1 << 52);
    let w = window::<3>(ax);
    // m W, keeping the fraction: the three low words of the product.
    let p2 = (m as u128).wrapping_mul(w[2] as u128);
    let p1 = (m as u128)
        .wrapping_mul(w[1] as u128)
        .wrapping_add(p2 >> 64);
    let top = m.wrapping_mul(w[0]).wrapping_add((p1 >> 64) as u64);
    #[allow(clippy::cast_possible_truncation, reason = "the low words")]
    let frac = ((top as u128) << 64) | (p1 as u64 as u128);
    #[allow(clippy::cast_possible_truncation, reason = "the low word")]
    let low = p2 as u64;
    // 1024 v = frac 2^-118 + low 2^-182: k is the top 10 bits, rounded by
    // the sign of the 128 bits below them.
    let below = (frac << 10) | ((low >> 54) as u128);
    #[allow(clippy::cast_possible_truncation, reason = "ten bits")]
    let k = ((frac >> 118) as usize).wrapping_add((below >> 127) as usize) & 1023;
    #[allow(clippy::cast_possible_wrap, reason = "d as a signed fraction")]
    let d = below as i128;
    let r = dd::mul(signed_fraction(d), Dd::from_pair(PI_512));
    Reduced {
        j: k,
        rh: r.hi,
        rl: r.lo,
        err: ERR_LARGE,
    }
}

/// `d 2^-128` as a double-double, within `2^-106` relative: the nearest
/// double, and the remainder, below `2^75` units, rounded to nearest.
const fn signed_fraction(d: i128) -> Dd {
    let scale = f64::from_bits((1023 - 128) << 52);
    let mag = d.unsigned_abs();
    #[allow(clippy::cast_precision_loss, reason = "rounded to nearest")]
    let hi = mag as f64;
    // hi <= 2^127 is an integer, so `hi as u128` is exact and the remainder,
    // under half an ulp of hi, fits in i128.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "hi is an integer below 2^128"
    )]
    #[allow(clippy::cast_sign_loss, reason = "hi >= 0")]
    let rem = (mag as i128).wrapping_sub(hi as u128 as i128);
    #[allow(clippy::cast_precision_loss, reason = "rounded to nearest")]
    let lo = rem as f64;
    let v = Dd {
        hi: hi * scale,
        lo: lo * scale,
    };
    if d < 0 {
        Dd {
            hi: -v.hi,
            lo: -v.lo,
        }
    } else {
        v
    }
}

/// The `N` words of `1/pi` from bit `p + 1` of its fraction on, most
/// significant first, for `|x|` with bits `ax` and `p = e - 53`
/// (`|x| = m 2^(e - 52)`); bits above the binary point are zero.
///
/// `2^-27 <= |x| < 2^1024` gives `p` in `[-80, 970]`, and the window starts
/// at bit `p + 64` counted from the top of word 0 (bit 63 of word 0 is
/// `2^0`), at least -16. The words read run to index
/// `floor((970 + 64)/64) + N <= 24` for `N <= 8`, the last of [`INV_PI`].
#[inline(always)]
const fn window<const N: usize>(ax: u64) -> [u64; N] {
    #[allow(clippy::cast_possible_wrap, reason = "an 11-bit exponent field")]
    let start = ((ax >> 52) as i64).wrapping_sub(1023 + 53 - 64);
    let word = start.div_euclid(64);
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "in 0..64"
    )]
    let shift = start.rem_euclid(64) as u32;
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        #[allow(clippy::cast_possible_wrap, reason = "i < 8")]
        let at = word.wrapping_add(i as i64);
        let a = inv_pi_word(at);
        let b = inv_pi_word(at.wrapping_add(1));
        out[i] = if shift == 0 {
            a
        } else {
            (a << shift) | (b >> (64_u32.wrapping_sub(shift)))
        };
        i = i.wrapping_add(1);
    }
    out
}

/// Word `i` of [`INV_PI`], or 0 above it (`i < 0`).
#[inline(always)]
const fn inv_pi_word(i: i64) -> u64 {
    if i < 0 {
        0
    } else {
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "i >= 0"
        )]
        INV_PI[i as usize]
    }
}

/// The polynomial parts shared by the sine and the cosine of one reduced
/// argument: `rh`, `rl`, `rh ps(rh^2)` with `sin(r) ~ r + r ps(r^2)`, and
/// `pc(rh^2) - rh rl` with `cos(r) - 1 ~ pc(r^2)`, the last term the
/// first-order effect of `rl`.
pub(super) struct Poly {
    rh: f64,
    rl: f64,
    rps: f64,
    cpart: f64,
}

impl Poly {
    /// The parts in binary64 arithmetic.
    #[inline(always)]
    pub(super) const fn portable(red: &Reduced) -> Self {
        let [s3, s5, s7] = SIN_FAST;
        let [c2, c4, c6] = COS_FAST;
        let rh = red.rh;
        let z = rh * rh;
        let ps = z * (s3 + z * (s5 + z * s7));
        let pc = z * (c2 + z * (c4 + z * c6));
        Self {
            rh,
            rl: red.rl,
            rps: rh * ps,
            cpart: pc - rh * red.rl,
        }
    }

    /// `A cos(r) + B sin(r)` at the angle `pi j/512 + r` plus `quarter`
    /// quarter turns, negated if `negate`: with `jj = j + 256 quarter`, its
    /// quadrant `q = (jj >> 8) mod 4` and `i = jj mod 256`, `(A, B)` is
    /// `(T[i], T[256 - i])` for even `q` and `(T[256 - i], -T[i])` for odd
    /// `q`, and the value is negated for `q >= 2`.
    ///
    /// `B rh` is exact (TwoProduct), and its sum with `A.hi` too
    /// (FastTwoSum: `|A| >= sin(pi/512) > 2^-8` exceeds `|B rh| < 2^-8`
    /// unless `A = 0`). The remaining terms go to `lo`, the two of order
    /// `r^2` summed apart from the small ones so that only two roundings
    /// touch them.
    #[inline(always)]
    pub(super) const fn value_portable(
        &self,
        j: usize,
        quarter: usize,
        red: &Reduced,
        negate: bool,
    ) -> Fast {
        let (a, b, flip) = coefficients(j, quarter, negate);
        let p = dd::two_prod(b.hi, self.rh);
        let s = dd::fast_two_sum(a.hi, p.hi);
        let small = s.lo + (p.lo + (a.lo + (b.hi * self.rl + b.lo * self.rh)));
        let big = a.hi * self.cpart + b.hi * self.rps;
        signed(s.hi, big + small, red.err, flip)
    }
}

with_hw! {
    impl Poly {
        /// [`Poly::portable`] with fused multiply-add.
        #[inline(always)]
        pub(super) fn hw(red: &Reduced) -> Self {
            use crate::common::hw::fma;
            let [s3, s5, s7] = SIN_FAST;
            let [c2, c4, c6] = COS_FAST;
            let rh = red.rh;
            let z = rh * rh;
            let ps = z * fma(z, fma(z, s7, s5), s3);
            let pc = z * fma(z, fma(z, c6, c4), c2);
            Self {
                rh,
                rl: red.rl,
                rps: rh * ps,
                cpart: fma(-rh, red.rl, pc),
            }
        }

        /// [`Poly::value_portable`] with fused multiply-add: the exact
        /// product from one, and the terms of order `r^2` added with one
        /// rounding each.
        #[inline(always)]
        pub(super) fn value_hw(&self, j: usize, quarter: usize, red: &Reduced, negate: bool) -> Fast {
            use crate::common::hw::fma;
            let (a, b, flip) = coefficients(j, quarter, negate);
            let p_hi = b.hi * self.rh;
            let p_lo = fma(b.hi, self.rh, -p_hi);
            let s = dd::fast_two_sum(a.hi, p_hi);
            let small = s.lo + (p_lo + (a.lo + fma(b.hi, self.rl, b.lo * self.rh)));
            let lo = fma(a.hi, self.cpart, fma(b.hi, self.rps, small));
            signed(s.hi, lo, red.err, flip)
        }
    }
}

/// The table values `(A, B)` for [`Poly::value_portable`], and whether to
/// negate the result: for the quadrant, and once more if `negate`.
#[inline(always)]
const fn coefficients(j: usize, quarter: usize, negate: bool) -> (Dd, Dd, bool) {
    let jj = j.wrapping_add(quarter << 8) & 1023;
    let q = jj >> 8;
    let i = jj & 255;
    let lower = Dd::from_pair(SIN_T[i]);
    let upper = Dd::from_pair(SIN_T[256_usize.wrapping_sub(i)]);
    let (a, b) = if q & 1 == 0 {
        (lower, upper)
    } else {
        (
            upper,
            Dd {
                hi: -lower.hi,
                lo: -lower.lo,
            },
        )
    };
    (a, b, (q >= 2) != negate)
}

/// The [`Fast`] result `±(hi + lo)` with the bound `ERR_REL |hi| + err_r`,
/// where `err_r` bounds the reduction's error.
#[inline(always)]
const fn signed(hi: f64, lo: f64, err_r: f64, flip: bool) -> Fast {
    let err = ERR_REL * hi.abs() + err_r;
    if flip {
        Fast {
            hi: -hi,
            lo: -lo,
            err,
        }
    } else {
        Fast { hi, lo, err }
    }
}

/// The sine (`quarter = 0`) or cosine (`quarter = 1`) of `x`,
/// `2^-27 <= |x| < inf`, where the fast path's rounding test failed: from
/// [`fixed_value`] at 126 fractional bits, or at 382 where those cannot
/// decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64, quarter: usize) -> f64 {
    let (bits, decided) = fixed_value::<2>(x, quarter);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within about 2^-119 of a
    // midpoint between two f64 values, absolute; the worst cases are far
    // from 2^-370.
    f64::from_bits(fixed_value::<6>(x, quarter).0)
}

/// The bound of [`fixed_value`]'s error, in units of `2^-F`: `F/2 + 24`,
/// above the `0.40 F + 9` of the error analysis in
/// `docs/functions/f64-sin-cos.md`.
pub(super) const fn fixed_err<const N: usize>() -> u64 {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let f = fixed::frac_bits::<N>() as u64;
    (f / 2).wrapping_add(24)
}

/// The sine (`quarter = 0`) or cosine (`quarter = 1`) of `x` in `N`-limb
/// fixed point, `2^-27 <= |x| < inf`: the bits of its rounding to `f64`, and
/// whether every value within [`fixed_err`] units of it rounds the same way.
const fn fixed_value<const N: usize>(x: f64, quarter: usize) -> (u64, bool) {
    let (value, negative) = fixed_signed::<N>(x, quarter);
    round_within(
        &value,
        0,
        negative,
        &fixed::add_units(&[0; N], fixed_err::<N>()),
    )
}

/// The bits of `±value 2^exp` rounded to `f64`, and whether every value
/// within `err` of `value` (`err <= value`), scaled the same way, rounds the
/// same way, with no tie.
pub(super) const fn round_within<const N: usize>(
    value: &[u64; N],
    exp: i32,
    negative: bool,
    err: &[u64; N],
) -> (u64, bool) {
    let (lo, lo_tie) = fixed::round_f64(&fixed::sub(value, err), exp);
    let (hi, hi_tie) = fixed::round_f64(&fixed::add(value, err), exp);
    let (bits, _) = fixed::round_f64(value, exp);
    let sign = (negative as u64) << 63;
    (bits | sign, lo == hi && !lo_tie && !hi_tie)
}

/// The sine (`quarter = 0`) or cosine (`quarter = 1`) of `x` in `N`-limb
/// fixed point, `2^-27 <= |x| < inf`, as its magnitude, within
/// [`fixed_err`] units, and its sign.
///
/// With `|x| = (n + f) pi/32` modulo `2 pi` ([`fixed_phase`]) and the
/// quarter turns added,
/// the quadrant `Q = (n >> 4) + quarter` and `j = n mod 16`, the value is
/// `±sin(phi)` for even `Q` and `±cos(phi)` for odd `Q`, negative for
/// `Q mod 4 >= 2` (and for the sine of a negative `x`), where
/// `phi = (j + f) pi/32` lies in `[0, pi/2)`. Both are sums of nonnegative
/// terms, `sin(phi) = S_j cos(t) + S_(16 - j) sin(t)` with `t = f pi/32`, and
/// `cos(phi) = sin(pi/2 - phi)`, the same with `j' = 15 - j` and
/// `f' = 1 - f`, so nothing cancels.
const fn fixed_signed<const N: usize>(x: f64, quarter: usize) -> ([u64; N], bool) {
    let (n, f) = fixed_phase::<N>(x);
    fixed_signed_at(
        n,
        &f,
        quarter,
        quarter == SIN_QUARTER && x.is_sign_negative(),
    )
}

/// The sine (`quarter = 0`) or cosine (`quarter = 1`) of the angle
/// `(n + f) pi/32`, `n` in `0..64` and `f` in `[0, 1)`, as in
/// [`fixed_signed`]: its magnitude, within [`fixed_err`] units when `f` is,
/// and its sign, negated once more if `negate`.
pub(super) const fn fixed_signed_at<const N: usize>(
    n: usize,
    f: &[u64; N],
    quarter: usize,
    negate: bool,
) -> ([u64; N], bool) {
    let q = (n >> 4).wrapping_add(quarter) & 3;
    let j = n & 15;
    let (jj, ff) = if q & 1 == 0 {
        (j, *f)
    } else {
        (15_usize.wrapping_sub(j), fixed::sub(&fixed::one::<N>(), f))
    };
    let t = fixed::mul(&ff, &fixed::truncate::<N>(&PI_32_FIX));
    let (sin_t, cos_t) = sin_cos_series(&t);
    let value = fixed::add(
        &fixed::mul(&fixed::truncate::<N>(&SIN_ANCHOR_FIX[jj]), &cos_t),
        &fixed::mul(
            &fixed::truncate::<N>(&SIN_ANCHOR_FIX[16_usize.wrapping_sub(jj)]),
            &sin_t,
        ),
    );
    (value, (q >= 2) != negate)
}

/// `|x| = (n + f) pi/32` modulo `2 pi`, for `2^-27 <= |x| < inf`: `n` in
/// `0..64` and `f` in `[0, 1)`, `N`-limb fixed point, short by under
/// `1 + 2^-450` units.
///
/// `frac(|x| / (2 pi))` comes from the product of the significand with 512
/// bits of `1/pi` ([`window`]), short by under `2^-459`; times 64, its
/// integer part is `n` and the rest, truncated, `f`.
pub(super) const fn fixed_phase<const N: usize>(x: f64) -> (usize, [u64; N]) {
    let ax = x.to_bits() & !SIGN;
    let m = (ax & FRAC) | (1 << 52);
    let w = window::<8>(ax);
    // The window least significant word first, times m: the fraction of the
    // product is that of |x| / (2 pi), in 512 bits.
    let mut limbs = [0; 8];
    let mut i = 0;
    while i < 8 {
        limbs[i] = w[7_usize.wrapping_sub(i)];
        i = i.wrapping_add(1);
    }
    let (v, _) = fixed::mul_small(&limbs, m);
    #[allow(clippy::cast_possible_truncation, reason = "six bits")]
    let n = (v[7] >> 58) as usize;
    (n, fraction::<N>(&fixed::shl(&v, 6)))
}

/// The 512-bit fraction `g 2^-512` (least significant word first) in
/// `N`-limb fixed point, rounded down: `floor(g 2^(F - 512))`.
const fn fraction<const N: usize>(g: &[u64; 8]) -> [u64; N] {
    #[allow(clippy::cast_possible_truncation, reason = "N <= 6")]
    let shift = 64_u32
        .wrapping_mul(8_u32.wrapping_sub(N as u32))
        .wrapping_add(2);
    let shifted = fixed::shr(g, shift);
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        out[i] = shifted[i];
        i = i.wrapping_add(1);
    }
    out
}

/// `(sin(t), cos(t))` for `0 <= t <= pi/32` by their Taylor series, each
/// term from the one before, `t^2/((2n)(2n + 1))` or `t^2/((2n - 1)(2n))`
/// times it, the terms of either sign summed apart. Each term falls short of
/// its exact value by under 1.2 units for the sine and 2.02 for the cosine,
/// as the ratios are below `2^-9.28` and `2^-7.7`;
/// the series stop at the first zero term, after at most `F/9.28 + 1` and
/// `F/7.7 + 1` nonzero terms.
pub(super) const fn sin_cos_series<const N: usize>(t: &[u64; N]) -> ([u64; N], [u64; N]) {
    series_with(t, &fixed::mul(t, t))
}

/// The two series of [`sin_cos_series`] with `w` in place of `t^2`:
/// `t sum (-w)^n/(2n + 1)!` and `sum (-w)^n/(2n)!`. With `w = t^2 2^-2s`
/// they are `2^s sin(t 2^-s)` and `cos(t 2^-s)`, which keeps a tiny angle's
/// relative precision.
pub(super) const fn series_with<const N: usize>(
    t: &[u64; N],
    w: &[u64; N],
) -> ([u64; N], [u64; N]) {
    let w = *w;
    let mut sin_pos = *t;
    let mut sin_neg = [0; N];
    let mut term = *t;
    let mut n: u32 = 1;
    loop {
        let d = n
            .wrapping_mul(2)
            .wrapping_mul(n.wrapping_mul(2).wrapping_add(1));
        term = fixed::div_small(&fixed::mul(&term, &w), d);
        if fixed::is_zero(&term) {
            break;
        }
        if n & 1 == 1 {
            sin_neg = fixed::add(&sin_neg, &term);
        } else {
            sin_pos = fixed::add(&sin_pos, &term);
        }
        n = n.wrapping_add(1);
    }
    let mut cos_pos = fixed::one::<N>();
    let mut cos_neg = [0; N];
    let mut term = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        let d = n
            .wrapping_mul(2)
            .wrapping_sub(1)
            .wrapping_mul(n.wrapping_mul(2));
        term = fixed::div_small(&fixed::mul(&term, &w), d);
        if fixed::is_zero(&term) {
            break;
        }
        if n & 1 == 1 {
            cos_neg = fixed::add(&cos_neg, &term);
        } else {
            cos_pos = fixed::add(&cos_pos, &term);
        }
        n = n.wrapping_add(1);
    }
    (
        fixed::sub(&sin_pos, &sin_neg),
        fixed::sub(&cos_pos, &cos_neg),
    )
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
pub(super) mod tests {
    use super::*;
    use crate::common::exact_pow2;

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    type Pair = fn(f64) -> (f64, f64);

    /// The sine and cosine by every entry point: the single functions and
    /// `sin_cos`, at run time and as `const fn`.
    fn each(x: f64) -> [(f64, f64); 4] {
        let pairs: [Pair; 4] = [
            |x| (sin(x), cos(x)),
            |x| (sin_const(x), cos_const(x)),
            sin_cos,
            sin_cos_const,
        ];
        pairs.map(|pair| pair(x))
    }

    #[test]
    fn special_values() {
        let nan = f64::from_bits(0xfff0_0000_0000_0001);
        for (s, c) in each(nan) {
            assert_eq!(s.to_bits(), 0xfff8_0000_0000_0001);
            assert_eq!(c.to_bits(), 0xfff8_0000_0000_0001);
        }
        for x in [f64::INFINITY, f64::NEG_INFINITY] {
            for (s, c) in each(x) {
                assert_eq!(s.to_bits(), F64_DOMAIN_NAN.to_bits());
                assert_eq!(c.to_bits(), F64_DOMAIN_NAN.to_bits());
            }
        }
        for x in [0.0, -0.0, f64::from_bits(1), -f64::MIN_POSITIVE] {
            for (s, c) in each(x) {
                assert_eq!(s.to_bits(), x.to_bits());
                assert_eq!(c, 1.0);
            }
        }
        // The thresholds: below 2^-26, sin(x) = x, and below 2^-27,
        // cos(x) = 1; at them, the general path gives the same.
        let below_sin = f64::from_bits(SIN_TINY - 1);
        let below_cos = f64::from_bits(COS_TINY - 1);
        for x in [below_sin, exact_pow2(-26), -exact_pow2(-26)] {
            for (s, _) in each(x) {
                assert_eq!(s, x);
            }
        }
        for x in [below_cos, exact_pow2(-27), -exact_pow2(-27)] {
            for (_, c) in each(x) {
                assert_eq!(c, 1.0);
            }
        }
        for (_, c) in each(exact_pow2(-26)) {
            assert_eq!(c.to_bits(), 0x3fef_ffff_ffff_ffff);
        }
    }

    /// MPFR's results (from `crmath-verify`'s reference, and mpmath at 3000
    /// bits): at 1, `RN(pi)`, `RN(pi/2)`, `10^22`, `f64::MAX`, the `f64`
    /// nearest a multiple of `pi/2` (`6381956970095103 2^797`, whose cosine
    /// is `-2^-60.89`), and on either side of `2^20`, where the reductions
    /// meet.
    #[test]
    fn known_values() {
        let cases: [(u64, u64, u64); 8] = [
            (
                0x3ff0_0000_0000_0000,
                0x3fea_ed54_8f09_0cee,
                0x3fe1_4a28_0fb5_068c,
            ),
            (
                0x4009_21fb_5444_2d18,
                0x3ca1_a626_3314_5c07,
                0xbff0_0000_0000_0000,
            ),
            (
                0x3ff9_21fb_5444_2d18,
                0x3ff0_0000_0000_0000,
                0x3c91_a626_3314_5c07,
            ),
            (
                0x4480_f0cf_064d_d592,
                0xbfeb_453a_b76b_f397,
                0x3fe0_be2c_ef01_c8f4,
            ),
            (
                0x7fef_ffff_ffff_ffff,
                0x3f74_52fc_98b3_4e97,
                0xbfef_ffe6_2ecf_ab75,
            ),
            (
                0x7506_ac5b_262c_a1ff,
                0x3ff0_0000_0000_0000,
                0xbc21_4ae7_2e6b_a22f,
            ),
            (
                0x4130_0000_0000_0000,
                0x3fd5_26cc_b2fc_8656,
                0x3fee_33ad_a92f_e2ae,
            ),
            (
                0x412f_ffff_ffff_ffff,
                0x3fd5_26cc_b2de_52a8,
                0x3fee_33ad_a935_2c61,
            ),
        ];
        for (x, want_sin, want_cos) in cases {
            for sign in [0, SIGN] {
                let x = f64::from_bits(x | sign);
                for (s, c) in each(x) {
                    assert_eq!(s.to_bits(), want_sin ^ sign, "sin({x:e})");
                    assert_eq!(c.to_bits(), want_cos, "cos({x:e})");
                }
                // The accurate path on its own: at 382 bits it decides, and
                // at 126 bits it either agrees or defers (as it must for the
                // cosine of 2^-60.89).
                for (quarter, want) in [(SIN_QUARTER, want_sin ^ sign), (COS_QUARTER, want_cos)] {
                    assert_eq!(
                        fixed_value::<6>(x, quarter),
                        (want, true),
                        "{x:e} {quarter}"
                    );
                    let (bits, decided) = fixed_value::<2>(x, quarter);
                    assert!(!decided || bits == want, "{x:e} {quarter}");
                }
            }
        }
    }

    /// The fast path's values for the sine and cosine of `x`, on each path
    /// this target has.
    fn fast_values(x: f64) -> [Option<[Fast; 2]>; 2] {
        let red = reduce(x.to_bits() & !SIGN);
        let negative = x.is_sign_negative();
        let poly = Poly::portable(&red);
        let portable = [
            poly.value_portable(red.j, SIN_QUARTER, &red, negative),
            poly.value_portable(red.j, COS_QUARTER, &red, false),
        ];
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = {
            let poly = Poly::hw(&red);
            Some([
                poly.value_hw(red.j, SIN_QUARTER, &red, negative),
                poly.value_hw(red.j, COS_QUARTER, &red, false),
            ])
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// Inputs for the tests, of either sign, from `2^-27` up: any
    /// finite bits; below `pi/1024`, where `k = 0`; next to multiples of
    /// `pi/512` in the Cody–Waite range, where the result is small when the
    /// multiple is one of `pi/2`; next to `2^20`; and large.
    pub(in crate::f64) fn inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).filter_map(move |i| {
            let r = next(&mut seed);
            let x = match i % 5 {
                0 => f64::from_bits(r % 0x7ff0_0000_0000_0000),
                1 => f64::from_bits(COS_TINY + r % (0x3f6a_0000_0000_0000 - COS_TINY)),
                2 => {
                    let k = if r & 1 == 0 {
                        (r >> 8) % 1024
                    } else {
                        ((r >> 8) % (1 << 19)) * 256
                    };
                    let near = (k as f64 * PI_512.0).to_bits();
                    if r & 2 == 0 {
                        f64::from_bits(near + (r >> 40) % 64)
                    } else {
                        f64::from_bits(near.saturating_sub((r >> 40) % 64))
                    }
                }
                3 => f64::from_bits(MODERATE + (r >> 40) % 4096 - 2048),
                _ => f64::from_bits(MODERATE + r % (INF - MODERATE)),
            };
            let x = if r >> 63 == 0 { x } else { -x };
            (x.abs() >= exact_pow2(-27)).then_some(x)
        })
    }

    /// `±(hi + lo)` as a magnitude in 382-bit fixed point and its sign.
    fn to_fixed(hi: f64, lo: f64) -> ([u64; 6], bool) {
        let hi_fixed = fixed::from_f64::<6>(hi.abs(), 0);
        if lo == 0.0 {
            return (hi_fixed, hi < 0.0);
        }
        let lo_fixed = fixed::from_f64::<6>(lo.abs(), 0);
        if (lo < 0.0) == (hi < 0.0) {
            (fixed::add(&hi_fixed, &lo_fixed), hi < 0.0)
        } else {
            (fixed::sub(&hi_fixed, &lo_fixed), hi < 0.0)
        }
    }

    /// `|a - b|` for signed fixed-point values, as an `f64`.
    fn distance(a: ([u64; 6], bool), b: ([u64; 6], bool)) -> f64 {
        let diff = if a.1 != b.1 {
            fixed::add(&a.0, &b.0)
        } else if fixed::less(&a.0, &b.0) {
            fixed::sub(&b.0, &a.0)
        } else {
            fixed::sub(&a.0, &b.0)
        };
        f64::from_bits(fixed::round_f64(&diff, 0).0)
    }

    /// The fast path's value, on each path, is within the bound it hands the
    /// rounding test, with the test's own margin, measured against the
    /// accurate path's value in 382-bit fixed point; and the largest ratio of
    /// error to bound stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let mut worst: f64 = 0.0;
        for x in inputs(count, 0x0123_4567_89ab_cdef) {
            for values in fast_values(x).into_iter().flatten() {
                for (quarter, fast) in [SIN_QUARTER, COS_QUARTER].into_iter().zip(values) {
                    let reference = fixed_signed::<6>(x, quarter);
                    let error = distance(to_fixed(fast.hi, fast.lo), reference);
                    let margin = exact_pow2(-53) * (fast.lo.abs() + fast.err);
                    assert!(
                        error * (1.0 + exact_pow2(-40)) + margin <= fast.err,
                        "{x:e} {quarter}: error {error:e}, bound {:e}",
                        fast.err
                    );
                    worst = worst.max((error + margin) / fast.err);
                }
            }
        }
        assert!(worst < 0.5, "{worst}");
    }

    /// The accurate path's bound covers its error analysis, `0.40 F + 9`
    /// units, and its decision defers exactly when the interval reaches a
    /// midpoint or a tie: here `1 + 2^-53`, halfway between 1 and its
    /// successor, at 126 bits.
    #[test]
    fn accurate_decision() {
        let f = fixed::frac_bits::<2>() as u64;
        assert!(fixed_err::<2>() * 10 >= 4 * f + 90);
        let f6 = fixed::frac_bits::<6>() as u64;
        assert!(fixed_err::<6>() * 10 >= 4 * f6 + 90);
        let one = fixed::one::<2>();
        let mid = fixed::add(&one, &fixed::shr(&one, 53));
        let err = fixed_err::<2>();
        let bound = fixed::add_units(&[0; 2], err);
        // Unscaled, and scaled by 2^3 and 2^-70.
        for (exp, one_bits) in [
            (0, 0x3ff0_0000_0000_0000),
            (3, 0x4020_0000_0000_0000),
            (-70, 0x3b90_0000_0000_0000),
        ] {
            for negative in [false, true] {
                let sign = (negative as u64) << 63;
                // Within the bound of the midpoint on either side: undecided.
                for value in [
                    fixed::add_units(&mid, err),
                    fixed::sub_units(&mid, err),
                    mid,
                ] {
                    assert!(!round_within(&value, exp, negative, &bound).1);
                }
                // Just beyond it: decided, toward the side it lies on.
                let above = fixed::add_units(&mid, err + 1);
                let below = fixed::sub_units(&mid, err + 1);
                assert_eq!(
                    round_within(&above, exp, negative, &bound),
                    ((one_bits + 1) | sign, true)
                );
                assert_eq!(
                    round_within(&below, exp, negative, &bound),
                    (one_bits | sign, true)
                );
            }
        }
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for x in inputs(count, 0xfedc_ba98_7654_3210) {
            for values in fast_values(x).into_iter().flatten() {
                for (quarter, fast) in [SIN_QUARTER, COS_QUARTER].into_iter().zip(values) {
                    let Some(y) = f64_if_unambiguous(fast.hi, fast.lo, fast.err) else {
                        continue;
                    };
                    decided += 1;
                    assert_eq!(fixed_value::<2>(x, quarter), (y.to_bits(), true), "{x:e}");
                    assert_eq!(fixed_value::<6>(x, quarter), (y.to_bits(), true), "{x:e}");
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }
}
