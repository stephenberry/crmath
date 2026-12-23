//! Sine, cosine and tangent, of an angle in radians and of `pi` times the
//! argument.
//!
//! Every function reduces its argument to a table index `j` and a remainder
//! `t` with `|t| <= pi/64`, so that the angle is `pi j/32 + t` modulo `2 pi`,
//! and then `sin(pi j/32 + t) = S[j] cos(t) + S[j + 16] sin(t)` with
//! `S[i] = sin(pi i/32)` from a 64-entry table. The cosine is the same sum at
//! index `j + 16`, and the tangent their quotient.
//!
//! For radians below `2^16` in magnitude, `j` and `t` come from a Cody–Waite
//! reduction in binary64 with `32/pi` split in three. From `2^16` up, from an
//! exact integer product of the input's significand with a window of the bits
//! of `1/pi` (Payne–Hanek reduction). For the `pi` forms, `32 x` is exact in
//! binary64 and so is its distance to the nearest integer. Every reduction is
//! exactly odd in `x`, so the sine and tangent need no sign applied after the
//! fast path.

use super::tables::trig::{
    COS_ACC, COS_ACC_DD, COS_FAST, INV_PI, PI, REDUCE, SIN, SIN_ACC, SIN_ACC_DD, SIN_FAST,
};
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
use crate::common::{hw_or_portable, with_hw};

/// Relative error bound of every fast path's result before the final
/// rounding: under 2^-48.5 (see `docs/functions/f32-sin-cos-tan.md`). The test
/// uses 2^-47.
const FAST_REL_ERR_LOG2: u32 = 47;

/// The bits of `|x|` from which the radian functions take the general path:
/// `2^-12`. Below, `sin(x)` and `tan(x)` round to `x` and `cos(x)` to 1.
const RAD_TINY: u32 = 0x3980_0000;

/// The bits of `|x|` from which the `pi` forms take the general path:
/// `2^-32`. Below, `sin(pi x)` and `tan(pi x)` round like `pi x`.
const PI_TINY: u32 = 0x2f80_0000;

/// The bits of `|x| = 2^24`, from which every `f32` is an even integer.
const PI_HUGE: u32 = 0x4b80_0000;

/// The bits of `|x| = 2^16`, below which the radian functions reduce their
/// argument in binary64 rather than by Payne–Hanek.
const MODERATE: u32 = 0x4780_0000;

/// The bits of `+inf`.
const INF: u32 = 0x7f80_0000;

/// `pi/32` in double-double.
pub(super) const PI_32: Dd = Dd::from_pair(PI).scale(1.0 / 32.0);

/// `RN(pi)/32 * 2^-64` and `RN(pi)/32 * 2^-128`: the binary64 scale factors
/// from the two words of the reduced argument to radians.
const K_HI: f64 = PI.0 * f64::from_bits((1023 - 69) << 52);
const K_LO: f64 = PI.0 * f64::from_bits((1023 - 133) << 52);

/// `2^52 + 2^51`: adding it to a binary64 `v` with `|v| < 2^51` rounds `v` to
/// an integer and leaves that integer in the low bits.
pub(super) const SHIFT: f64 = 6_755_399_441_055_744.0;

/// Which function of the angle the shared code computes: the offset of its
/// index into the sine table.
const SIN_OFFSET: usize = 0;
const COS_OFFSET: usize = 16;

/// `x` with its sign flipped where `sign` (a sign bit in `f32` position) is set.
#[inline(always)]
const fn flip(x: f32, sign: u32) -> f32 {
    f32::from_bits(x.to_bits() ^ sign)
}

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns the sine of `x` (in radians), correctly rounded.
///
/// Replaces [`f32::sin`](https://doc.rust-lang.org/std/primitive.f32.html#method.sin).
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
/// `sin(-x) = -sin(x)`. The result is exact only at zero, and `x` itself for
/// `|x| < 2^-12`.
///
/// # Method
///
/// `x * 32/pi = k + d` with `k` an integer and `|d| <= 1/2`, by a Cody–Waite
/// reduction in binary64 for `|x| < 2^16`, and from `2^16` up from an exact
/// integer product of the significand with 128 bits of `1/pi` (Payne–Hanek).
/// Then `sin(x) = sin(pi j/32 + t)` with
/// `j = k mod 64` and `t = d pi/32`, from a 64-entry table and degree-7 and
/// degree-6 polynomials for `sin(t)` and `cos(t)` in binary64. If the rounding
/// test fails, a 192-bit reduction and degree-13 and degree-12 polynomials in
/// double-double decide. On AArch64 the fast path uses the hardware's fused
/// multiply-add. Each path is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn sin(x: f32) -> f32 {
    hw_or_portable!(radians_hw(x, SIN_OFFSET), radians_portable(x, SIN_OFFSET))
}

/// Returns the sine of `x` (in radians), correctly rounded, as a `const fn`.
///
/// The same function as [`sin`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`sin`]
/// runs on targets without the hardware instructions [`sin`] can use.
#[must_use]
#[inline]
pub const fn sin_const(x: f32) -> f32 {
    radians_portable(x, SIN_OFFSET)
}

/// Returns the cosine of `x` (in radians), correctly rounded.
///
/// Replaces [`f32::cos`](https://doc.rust-lang.org/std/primitive.f32.html#method.cos).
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
/// `cos(-x) = cos(x)`. The result is exact only at zero, and 1 for
/// `|x| < 2^-12`.
///
/// # Method
///
/// As for [`sin`], with the table index moved by a quarter turn.
#[must_use]
#[inline]
pub fn cos(x: f32) -> f32 {
    hw_or_portable!(radians_hw(x, COS_OFFSET), radians_portable(x, COS_OFFSET))
}

/// Returns the cosine of `x` (in radians), correctly rounded, as a `const fn`.
///
/// The same function as [`cos`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn cos_const(x: f32) -> f32 {
    radians_portable(x, COS_OFFSET)
}

/// Returns `(sin(x), cos(x))` (in radians), each correctly rounded.
///
/// Replaces [`f32::sin_cos`](https://doc.rust-lang.org/std/primitive.f32.html#method.sin_cos).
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
pub fn sin_cos(x: f32) -> (f32, f32) {
    hw_or_portable!(sin_cos_hw(x), sin_cos_portable(x))
}

/// Returns `(sin(x), cos(x))` (in radians), each correctly rounded, as a
/// `const fn`.
///
/// The same function as [`sin_cos`], with the same result for every input.
#[must_use]
#[inline]
pub const fn sin_cos_const(x: f32) -> (f32, f32) {
    sin_cos_portable(x)
}

/// Returns the tangent of `x` (in radians), correctly rounded.
///
/// Replaces [`f32::tan`](https://doc.rust-lang.org/std/primitive.f32.html#method.tan).
/// [`tan_const`] is the same function as a `const fn`, with the same result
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
/// `tan(-x) = -tan(x)`. No `f32` is close enough to a pole for the result to
/// overflow: `|tan(x)| < 2^30` for every `f32`. The result is exact only at
/// zero, and `x` itself for `|x| < 2^-12`.
///
/// # Method
///
/// The sine and cosine of the reduced argument as for [`sin`], and their
/// quotient: in binary64 on the fast path, in double-double on the accurate
/// path.
#[must_use]
#[inline]
pub fn tan(x: f32) -> f32 {
    hw_or_portable!(tan_hw(x), tan_portable(x))
}

/// Returns the tangent of `x` (in radians), correctly rounded, as a
/// `const fn`.
///
/// The same function as [`tan`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn tan_const(x: f32) -> f32 {
    tan_portable(x)
}

/// Returns `sin(pi x)`, correctly rounded.
///
/// [`sin_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | integer `n > 0` | `+0` |
/// | integer `n < 0` | `-0` |
/// | `n + 1/2` | `±1` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `sin_pi(-x) = -sin_pi(x)`, and the zeros' signs follow IEEE 754's `sinPi`.
/// The results at integers and half-integers are the only exact ones.
///
/// # Method
///
/// `32 x = k + r` exactly, with `k` an integer and `|r| <= 1/2`, then
/// `sin(pi x) = sin(pi j/32 + t)` with `j = k mod 64` and `t = r pi/32`, as
/// for [`sin`].
#[must_use]
#[inline]
pub fn sin_pi(x: f32) -> f32 {
    hw_or_portable!(pi_hw(x, SIN_OFFSET), pi_portable(x, SIN_OFFSET))
}

/// Returns `sin(pi x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`sin_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn sin_pi_const(x: f32) -> f32 {
    pi_portable(x, SIN_OFFSET)
}

/// Returns `cos(pi x)`, correctly rounded.
///
/// [`cos_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | integer `n` | `(-1)^n` |
/// | `n + 1/2` | `+0` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `cos_pi(-x) = cos_pi(x)`, and the zeros' signs follow IEEE 754's `cosPi`.
/// The results at integers and half-integers are the only exact ones.
///
/// # Method
///
/// As for [`sin_pi`], with the table index moved by a quarter turn.
#[must_use]
#[inline]
pub fn cos_pi(x: f32) -> f32 {
    hw_or_portable!(pi_hw(x, COS_OFFSET), pi_portable(x, COS_OFFSET))
}

/// Returns `cos(pi x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`cos_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn cos_pi_const(x: f32) -> f32 {
    pi_portable(x, COS_OFFSET)
}

/// Returns `tan(pi x)`, correctly rounded.
///
/// [`tan_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | integer `n` | `±0`: `+0` for even `n > 0` and odd `n < 0`, else `-0` |
/// | `n + 1/2` | `+inf` for even `n`, `-inf` for odd `n` |
/// | `n ± 1/4` | `±1` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `tan_pi(-x) = -tan_pi(x)`, and the signs follow IEEE 754's `tanPi`. The
/// results at multiples of `1/4` are the only exact ones.
///
/// # Method
///
/// The sine and cosine of the reduced argument as for [`sin_pi`], and their
/// quotient.
#[must_use]
#[inline]
pub fn tan_pi(x: f32) -> f32 {
    hw_or_portable!(tan_pi_hw(x), tan_pi_portable(x))
}

/// Returns `tan(pi x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`tan_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn tan_pi_const(x: f32) -> f32 {
    tan_pi_portable(x)
}

// ---------------------------------------------------------------------------
// Fast paths
// ---------------------------------------------------------------------------

/// The fast path's polynomials in the reduced argument `t`, shared by its
/// sine and cosine: `sin(t) ~ t + t z ps` and `cos(t) ~ 1 + z pc`, `z = t^2`.
#[derive(Clone, Copy)]
struct Poly {
    t: f64,
    z: f64,
    ps: f64,
    pc: f64,
}

impl Poly {
    /// The polynomials with binary64 arithmetic only, by Estrin's scheme.
    #[inline(always)]
    const fn portable(t: f64) -> Self {
        let z = t * t;
        let z2 = z * z;
        let (s, c) = (&SIN_FAST, &COS_FAST);
        Self {
            t,
            z,
            ps: (s[0] + s[1] * z) + s[2] * z2,
            pc: (c[0] + c[1] * z) + c[2] * z2,
        }
    }

    /// `sin(pi i/32 + t)`, for any index `i` (taken modulo 64), as
    /// `(S + C t) + ((C t z) ps + (S z) pc)` with `S = SIN[i]` and
    /// `C = SIN[i + 16]`, the sine and cosine of `pi i/32`.
    #[inline(always)]
    const fn eval_portable(&self, i: usize) -> f64 {
        let s = SIN[i & 63].0;
        let c = SIN[i.wrapping_add(16) & 63].0;
        let ct = c * self.t;
        (s + ct) + ((ct * self.z) * self.ps + (s * self.z) * self.pc)
    }
}

with_hw! {
    impl Poly {
        /// [`Poly::portable`] with hardware fused multiply-add.
        #[inline(always)]
        fn hw(t: f64) -> Self {
            use crate::common::hw::fma;
            let z = t * t;
            let z2 = z * z;
            let (s, c) = (&SIN_FAST, &COS_FAST);
            Self {
                t,
                z,
                ps: fma(s[2], z2, fma(s[1], z, s[0])),
                pc: fma(c[2], z2, fma(c[1], z, c[0])),
            }
        }

        /// [`Poly::eval_portable`] with hardware fused multiply-add: the same
        /// terms with fewer roundings.
        #[inline(always)]
        fn eval_hw(&self, i: usize) -> f64 {
            use crate::common::hw::fma;
            let s = SIN[i & 63].0;
            let c = SIN[i.wrapping_add(16) & 63].0;
            let ct = c * self.t;
            fma(s * self.z, self.pc, fma(ct * self.z, self.ps, fma(c, self.t, s)))
        }
    }
}

/// The radian reduction's integer part: for `|x|` with bits `ax`,
/// `2^-12 <= |x| < inf`, the index `j = round(32 |x| / pi) mod 64` and
/// `d = 32 |x| / pi - round(32 |x| / pi)` in units of `2^-128`, as two words
/// `(hi, lo)` with `d = hi 2^64 + lo`.
///
/// `|x| = m 2^(e - 23)` with `m` the 24-bit integer significand, so
/// `|x| / (2 pi) = m 2^(e - 24) / pi`. The bits of `1/pi` above `2^-(e - 23)`
/// contribute integers to that product, which do not matter modulo 1; the
/// window `W` of the 128 bits from `2^-(e - 23)` down gives
/// `frac(|x| / (2 pi)) ~ (m W mod 2^128) / 2^128`, the 64 turns of `u = 32 |x| / pi`
/// modulo 64. The bits of `1/pi` beyond the window add less than `m < 2^24`
/// units of `2^-128` to the fraction: under `2^-98` in `u`.
#[inline(always)]
const fn reduce_radians(ax: u32) -> (usize, i64, u64) {
    let m = ((ax & 0x007f_ffff) | 0x0080_0000) as u128;
    // The window starts at bit e + 40 of INV_PI, counting from the top of word
    // 0 (bit 63 of word 0 is 2^0, bit 64 is 2^-1): `(ax >> 23) - 87` is in
    // 28..=167 here, so `w <= 2` and the indices below stay within the table.
    let start = (ax >> 23).wrapping_sub(87);
    let w = (start >> 6) as usize;
    let s = start & 63;
    let a = ((INV_PI[w & 7] as u128) << 64) | INV_PI[w.wrapping_add(1) & 7] as u128;
    let b = INV_PI[w.wrapping_add(2) & 7] as u128;
    let window = (a << s) | ((b << s) >> 64);
    let r = m.wrapping_mul(window);
    // u = r / 2^122. Round to nearest: j = floor(u + 1/2) mod 64, and the
    // fraction below the six integer bits, read as signed, is u - round(u).
    let j = (r.wrapping_add(1 << 121) >> 122) as usize & 63;
    let d = (r << 6) as i128;
    (j, (d >> 64) as i64, d as u64)
}

/// The radian reduction, binary64 arithmetic only: `j = k mod 64` and
/// `t = (32 x/pi - k) pi/32` for an integer `k` with `|t| <= pi/64 (1 + 2^-40)`,
/// for `x` with bits `ux`, `2^-12 <= |x| < inf`. Relative error of `t` under
/// 3.4 * 2^-53. Exactly odd: `x` and `-x` give `-j mod 64` and `-t`, so the
/// sine needs no sign applied afterwards.
#[inline(always)]
const fn reduce_portable(ux: u32) -> (usize, f64) {
    if ux & 0x7fff_ffff < MODERATE {
        // Cody-Waite in units of pi/32, with C = 32/pi = C1 + C2 + C3 to
        // 2^-114.45 and C1, C2 of 29 bits. x C1 and x C2 are exact (24 + 29
        // bits). So is x C1 - k: for k = 0 trivially, and otherwise
        // |x| >= 2^-5, so x C1 is a multiple of 2^(e - 48) >= 2^-53 (C1 is a
        // multiple of 2^-25), as is k, and |x C1 - k| < 1. Then
        // d = 32 x/pi - k to 2^-53 |d| for each of the two additions, plus
        // under 2^-93 absolute from x C3 and C's own error (|x| < 2^16), which
        // against |d| >= 2^-29.86 is under 2^-63 relative. The product with
        // RN(pi/32) adds 2^-53 + 2^-54.6: under 3.4 * 2^-53 in all.
        let x = f32::from_bits(ux) as f64;
        let shifted = x * REDUCE[0] + SHIFT;
        let k = shifted - SHIFT;
        let d = ((x * REDUCE[1] - k) + x * REDUCE[2]) + x * REDUCE[3];
        (shifted.to_bits() as usize & 63, d * PI_32.hi)
    } else {
        with_sign(reduce_large_portable(ux & 0x7fff_ffff), ux)
    }
}

/// The reduction `(j, t)` of `|x|` turned into that of `x`, whose bits are
/// `ux`.
#[inline(always)]
const fn with_sign(reduced: (usize, f64), ux: u32) -> (usize, f64) {
    if ux >> 31 == 0 {
        reduced
    } else {
        (reduced.0.wrapping_neg() & 63, -reduced.1)
    }
}

/// [`reduce_portable`] for `|x| >= 2^16`, by [`reduce_radians`].
#[inline(never)]
const fn reduce_large_portable(ax: u32) -> (usize, f64) {
    let (j, hi, lo) = reduce_radians(ax);
    // t = d pi/32 2^-128. |d| >= 2^98 (|u - round(u)| >= 2^-29.86 for every
    // f32), so lo's part is below 2^-34 of t.
    (j, hi as f64 * K_HI + lo as f64 * K_LO)
}

with_hw! {
    /// [`reduce_portable`] with hardware fused multiply-add: `k` from the
    /// exact product, the same exact `|x| C1 - k`, and fewer roundings after.
    #[inline(always)]
    fn reduce_hw(ux: u32) -> (usize, f64) {
        use crate::common::hw::fma;
        if ux & 0x7fff_ffff < MODERATE {
            let x = f32::from_bits(ux) as f64;
            let shifted = fma(x, REDUCE[0], SHIFT);
            let k = shifted - SHIFT;
            let d = fma(x, REDUCE[2], fma(x, REDUCE[1], -k));
            (shifted.to_bits() as usize & 63, fma(d, PI_32.hi, x * REDUCE[4]))
        } else {
            with_sign(reduce_large_hw(ux & 0x7fff_ffff), ux)
        }
    }

    /// [`reduce_large_portable`] with hardware fused multiply-add.
    #[inline(never)]
    fn reduce_large_hw(ax: u32) -> (usize, f64) {
        use crate::common::hw::fma;
        let (j, hi, lo) = reduce_radians(ax);
        (j, fma(lo as f64, K_LO, hi as f64 * K_HI))
    }
}

/// Shared by [`sin`] and [`cos`]: the function at index offset `offset`.
#[inline(always)]
const fn radians_portable(x: f32, offset: usize) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax.wrapping_sub(RAD_TINY) >= INF - RAD_TINY {
        return radians_rare(x, offset);
    }
    let (j, t) = reduce_portable(x.to_bits());
    let y = Poly::portable(t).eval_portable(j.wrapping_add(offset));
    finish_radians(y, ax, offset, sign_for(x, offset))
}

with_hw! {
    /// [`radians_portable`] with hardware fused multiply-add.
    #[inline(always)]
    fn radians_hw(x: f32, offset: usize) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax.wrapping_sub(RAD_TINY) >= INF - RAD_TINY {
            return radians_rare(x, offset);
        }
        let (j, t) = reduce_hw(x.to_bits());
        let y = Poly::hw(t).eval_hw(j.wrapping_add(offset));
        finish_radians(y, ax, offset, sign_for(x, offset))
    }
}

/// The sign bit to apply to the function of `|x|`: `x`'s for the sine, none
/// for the cosine.
#[inline(always)]
const fn sign_for(x: f32, offset: usize) -> u32 {
    if offset == SIN_OFFSET {
        x.to_bits() & 0x8000_0000
    } else {
        0
    }
}

#[inline(always)]
const fn sin_cos_portable(x: f32) -> (f32, f32) {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax.wrapping_sub(RAD_TINY) >= INF - RAD_TINY {
        return (radians_rare(x, SIN_OFFSET), radians_rare(x, COS_OFFSET));
    }
    // Exactly the operations of `radians_portable` for each offset, with the
    // shared ones done once.
    let (j, t) = reduce_portable(x.to_bits());
    let p = Poly::portable(t);
    let s = p.eval_portable(j.wrapping_add(SIN_OFFSET));
    let c = p.eval_portable(j.wrapping_add(COS_OFFSET));
    (
        finish_radians(s, ax, SIN_OFFSET, sign_for(x, SIN_OFFSET)),
        finish_radians(c, ax, COS_OFFSET, sign_for(x, COS_OFFSET)),
    )
}

with_hw! {
    /// [`sin_cos_portable`] with hardware fused multiply-add, sharing the
    /// operations of [`radians_hw`] in the same way.
    #[inline(always)]
    fn sin_cos_hw(x: f32) -> (f32, f32) {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax.wrapping_sub(RAD_TINY) >= INF - RAD_TINY {
            return (radians_rare(x, SIN_OFFSET), radians_rare(x, COS_OFFSET));
        }
        let (j, t) = reduce_hw(x.to_bits());
        let p = Poly::hw(t);
        let s = p.eval_hw(j.wrapping_add(SIN_OFFSET));
        let c = p.eval_hw(j.wrapping_add(COS_OFFSET));
        (
            finish_radians(s, ax, SIN_OFFSET, sign_for(x, SIN_OFFSET)),
            finish_radians(c, ax, COS_OFFSET, sign_for(x, COS_OFFSET)),
        )
    }
}

#[inline(always)]
const fn tan_portable(x: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax.wrapping_sub(RAD_TINY) >= INF - RAD_TINY {
        return radians_rare(x, SIN_OFFSET);
    }
    let (j, t) = reduce_portable(x.to_bits());
    let p = Poly::portable(t);
    let y = p.eval_portable(j) / p.eval_portable(j.wrapping_add(16));
    finish_tan(y, ax, x.to_bits() & 0x8000_0000)
}

with_hw! {
    /// [`tan_portable`] with hardware fused multiply-add.
    #[inline(always)]
    fn tan_hw(x: f32) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax.wrapping_sub(RAD_TINY) >= INF - RAD_TINY {
            return radians_rare(x, SIN_OFFSET);
        }
        let (j, t) = reduce_hw(x.to_bits());
        let p = Poly::hw(t);
        let y = p.eval_hw(j) / p.eval_hw(j.wrapping_add(16));
        finish_tan(y, ax, x.to_bits() & 0x8000_0000)
    }
}

/// The radian functions outside `2^-12 <= |x| < inf`. For the tangent, pass
/// `SIN_OFFSET`: below `2^-12` it rounds to `x` like the sine.
#[cold]
#[inline(never)]
const fn radians_rare(x: f32, offset: usize) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax > INF {
        quiet_f32(x)
    } else if ax == INF {
        F32_DOMAIN_NAN
    } else if offset == SIN_OFFSET {
        x
    } else {
        1.0
    }
}

/// The rounding test on the fast path's `y` for `|x|`, with the sign then
/// applied, falling back to the accurate path when it cannot decide. Every
/// result here is a normal `f32`: `|x| >= 2^-12`, and `|x|` is never within
/// `2^-29.86 pi/32` of a nonzero multiple of `pi/32`.
#[inline(always)]
const fn finish_radians(y: f64, ax: u32, offset: usize, sign: u32) -> f32 {
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => flip(radians_accurate(ax, offset), sign),
    }
}

/// As [`finish_radians`], for the tangent.
#[inline(always)]
const fn finish_tan(y: f64, ax: u32, sign: u32) -> f32 {
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => flip(tan_accurate(ax), sign),
    }
}

// ---------------------------------------------------------------------------
// The `pi` forms
// ---------------------------------------------------------------------------

/// The `pi` reduction for `x` with bits `ux`, `2^-32 <= |x| < 2^24`:
/// `32 x = k + r` with `k` an integer and `|r| <= 1/2`, both exact, and
/// `j = k mod 64`. Exactly odd, like [`reduce_portable`].
#[inline(always)]
const fn reduce_pi(ux: u32) -> (usize, f64) {
    // Exact: |32 x| < 2^29 has at most 24 significant bits, so the shifted
    // sum holds k = round(32 x) in its low bits (as 2^51 + k) and v - k is
    // exact.
    let v = f32::from_bits(ux) as f64 * 32.0;
    let shifted = v + SHIFT;
    let r = v - (shifted - SHIFT);
    (shifted.to_bits() as usize & 63, r)
}

/// `sin(pi x)` or `cos(pi x)`, by `offset`.
#[inline(always)]
const fn pi_portable(x: f32, offset: usize) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax.wrapping_sub(PI_TINY) >= PI_HUGE - PI_TINY {
        return pi_rare(x, offset);
    }
    let (j, r) = reduce_pi(x.to_bits());
    let sign = sign_for(x, offset);
    if r == 0.0 && j & 15 == 0 {
        return pi_exact(ax, offset, sign);
    }
    let y = Poly::portable(r * PI_32.hi).eval_portable(j.wrapping_add(offset));
    finish_pi(y, ax, offset, sign)
}

with_hw! {
    /// [`pi_portable`] with hardware fused multiply-add.
    #[inline(always)]
    fn pi_hw(x: f32, offset: usize) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax.wrapping_sub(PI_TINY) >= PI_HUGE - PI_TINY {
            return pi_rare(x, offset);
        }
        let (j, r) = reduce_pi(x.to_bits());
        let sign = sign_for(x, offset);
        if r == 0.0 && j & 15 == 0 {
            return pi_exact(ax, offset, sign);
        }
        let y = Poly::hw(r * PI_32.hi).eval_hw(j.wrapping_add(offset));
        finish_pi(y, ax, offset, sign)
    }
}

#[inline(always)]
const fn tan_pi_portable(x: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax.wrapping_sub(PI_TINY) >= PI_HUGE - PI_TINY {
        return pi_rare(x, SIN_OFFSET);
    }
    let (j, r) = reduce_pi(x.to_bits());
    let sign = x.to_bits() & 0x8000_0000;
    if r == 0.0 && j & 7 == 0 {
        return tan_pi_exact(ax, sign);
    }
    let p = Poly::portable(r * PI_32.hi);
    let y = p.eval_portable(j) / p.eval_portable(j.wrapping_add(16));
    finish_tan_pi(y, ax, sign)
}

with_hw! {
    /// [`tan_pi_portable`] with hardware fused multiply-add.
    #[inline(always)]
    fn tan_pi_hw(x: f32) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax.wrapping_sub(PI_TINY) >= PI_HUGE - PI_TINY {
            return pi_rare(x, SIN_OFFSET);
        }
        let (j, r) = reduce_pi(x.to_bits());
        let sign = x.to_bits() & 0x8000_0000;
        if r == 0.0 && j & 7 == 0 {
            return tan_pi_exact(ax, sign);
        }
        let p = Poly::hw(r * PI_32.hi);
        let y = p.eval_hw(j) / p.eval_hw(j.wrapping_add(16));
        finish_tan_pi(y, ax, sign)
    }
}

/// `sin(pi x)` or `cos(pi x)`, by `offset`, for `x` a multiple of `1/2`
/// with bits `ax | sign`: `S[i]` at `i = 32 |x| + offset` (modulo 64), one of
/// `0`, `1`, `+0`, `-1`, with the sign applied. IEEE 754 makes
/// `sinPi(n) = +0` for every integer `n > 0`, and `cosPi(n + 1/2) = +0` for
/// every `n`.
#[inline(always)]
const fn pi_exact(ax: u32, offset: usize, sign: u32) -> f32 {
    let y = match reduce_pi(ax).0.wrapping_add(offset) & 63 {
        16 => 1.0,
        48 => -1.0,
        _ => 0.0,
    };
    flip(y, sign)
}

/// `tan(pi x)` for `x` a multiple of `1/4` with bits `ax | sign`: the value at
/// `|x|`, with IEEE 754's signs (`tanPi(n) = (-1)^n 0` and
/// `tanPi(n + 1/2) = (-1)^n inf` for `n >= 0`), then the sign applied.
#[inline(always)]
const fn tan_pi_exact(ax: u32, sign: u32) -> f32 {
    let y = match reduce_pi(ax).0 & 63 {
        0 => 0.0,
        8 | 40 => 1.0,
        16 => f32::INFINITY,
        24 | 56 => -1.0,
        32 => -0.0,
        _ => f32::NEG_INFINITY,
    };
    flip(y, sign)
}

/// The `pi` forms outside `2^-32 <= |x| < 2^24`. For the tangent, pass
/// `SIN_OFFSET`: it matches the sine here.
#[cold]
#[inline(never)]
const fn pi_rare(x: f32, offset: usize) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if ax > INF {
        quiet_f32(x)
    } else if ax == INF {
        F32_DOMAIN_NAN
    } else if offset == COS_OFFSET {
        1.0
    } else if ax >= PI_HUGE || ax == 0 {
        // x is an even integer, or zero: +0 for x >= 0 and -0 for x <= -0.
        flip(0.0, x.to_bits() & 0x8000_0000)
    } else {
        // |x| < 2^-32: sin(pi x) and tan(pi x) are within 2^-61 of pi x,
        // relative, and round like it (which the exhaustive runs confirm).
        // The product is exact to 2^-105 relative, subnormal results included.
        f32_nearest(dd::mul_f64(Dd::from_pair(PI), x as f64))
    }
}

/// As [`finish_radians`], for `sin(pi x)` and `cos(pi x)`. Every result here
/// is a normal `f32`: the exact zeros are handled before, and otherwise `x`
/// lies at least `min(|x|, ulp(x)) >= 2^-32` from every multiple of `1/2`.
#[inline(always)]
const fn finish_pi(y: f64, ax: u32, offset: usize, sign: u32) -> f32 {
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => flip(pi_accurate(ax, offset), sign),
    }
}

/// As [`finish_tan`], for `tan(pi x)`.
#[inline(always)]
const fn finish_tan_pi(y: f64, ax: u32, sign: u32) -> f32 {
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => flip(tan_pi_accurate(ax), sign),
    }
}

// ---------------------------------------------------------------------------
// Accurate paths
// ---------------------------------------------------------------------------

/// `sin(t)` and `cos(t)` in double-double for `|t| <= pi/64 (1 + 2^-20)`:
/// the degree-13 and degree-12 polynomials, relative errors 2^-113.98 and
/// 2^-110.09, by Horner's scheme in `z = t^2`.
pub(super) const fn sin_cos_dd(t: Dd) -> (Dd, Dd) {
    let z = dd::mul(t, t);
    let mut s = Dd::from_f64(SIN_ACC[2]);
    let mut c = Dd::from_f64(COS_ACC[2]);
    let mut k: usize = 2;
    while k > 0 {
        k = k.wrapping_sub(1);
        s = dd::add_f64(dd::mul(s, z), SIN_ACC[k]);
        c = dd::add_f64(dd::mul(c, z), COS_ACC[k]);
    }
    let mut k: usize = 3;
    while k > 0 {
        k = k.wrapping_sub(1);
        s = dd::add(dd::mul(s, z), Dd::from_pair(SIN_ACC_DD[k]));
        c = dd::add(dd::mul(c, z), Dd::from_pair(COS_ACC_DD[k]));
    }
    // sin(t) = t (1 + z s), cos(t) = 1 + z c.
    let sin = dd::mul(t, dd::add_f64(dd::mul(z, s), 1.0));
    let cos = dd::add_f64(dd::mul(z, c), 1.0);
    (sin, cos)
}

/// `sin(pi i/32 + t)` in double-double, from `(sin(t), cos(t))`, for any index
/// `i` (taken modulo 64).
pub(super) const fn eval_dd(i: usize, sc: (Dd, Dd)) -> Dd {
    let s = Dd::from_pair(SIN[i & 63]);
    let c = Dd::from_pair(SIN[i.wrapping_add(16) & 63]);
    dd::add(dd::mul(s, sc.1), dd::mul(c, sc.0))
}

/// One 64-bit word of `1/pi` starting `s` bits into word `k` (masked indices,
/// in range for every caller).
#[inline(always)]
const fn inv_pi_word(k: usize, s: u32) -> u64 {
    let pair = ((INV_PI[k & 7] as u128) << 64) | INV_PI[k.wrapping_add(1) & 7] as u128;
    ((pair << s) >> 64) as u64
}

/// [`reduce_radians`] with a 192-bit window of `1/pi`, the reduced argument
/// `t` in double-double: `j` and `t = (32 |x|/pi - round(32 |x|/pi)) pi/32`,
/// relative error under 2^-97.
///
/// The product is exact to `2^-168` in `u` (`m < 2^24` units of `2^-192`),
/// and the fraction is kept to 128 bits, an error under `2^-128` in `u`:
/// relative to `|u - round(u)| >= 2^-29.86`, under 2^-98.1. The conversion to
/// double-double keeps 106 bits (2^-105), and the product with `pi/32` adds
/// `7 * 2^-106`.
const fn reduce_radians_dd(ax: u32) -> (usize, Dd) {
    let m = ((ax & 0x007f_ffff) | 0x0080_0000) as u128;
    let start = (ax >> 23).wrapping_sub(87);
    let w = (start >> 6) as usize;
    let s = start & 63;
    // INV_PI[w + 3] is the last word read, and w <= 2.
    let w0 = inv_pi_word(w, s) as u128;
    let w1 = inv_pi_word(w.wrapping_add(1), s) as u128;
    let w2 = inv_pi_word(w.wrapping_add(2), s) as u128;
    // m (w0, w1, w2) modulo 2^192, as three words p0, p1, p2 (low words of the
    // partial sums; none overflows, as m < 2^24).
    let p2 = m.wrapping_mul(w2);
    let p1 = m.wrapping_mul(w1).wrapping_add(p2 >> 64);
    let p0 = m.wrapping_mul(w0).wrapping_add(p1 >> 64);
    let top = ((p0 as u64 as u128) << 64) | p1 as u64 as u128;
    let j = (top.wrapping_add(1 << 121) >> 122) as usize & 63;
    let d = ((top << 6) | ((p2 as u64) >> 58) as u128) as i128;

    // |d| = v 2^-lz with v's top bit set; v's leading 106 bits as two
    // binary64 integers, their sum exact as a double-double.
    let a = d.unsigned_abs();
    let lz = a.leading_zeros();
    let v = a << lz;
    let hi = (v >> 75) as u64 as f64;
    let lo = ((v >> 22) as u64 & ((1 << 53) - 1)) as f64;
    // u - round(u) = v 2^(-128 - lz): hi 2^(-53 - lz) + lo 2^(-106 - lz).
    // lz <= 30, so the scales are normal.
    let scale_hi = f64::from_bits(((1023 - 53) as u64).wrapping_sub(lz as u64) << 52);
    let scale_lo = f64::from_bits(((1023 - 106) as u64).wrapping_sub(lz as u64) << 52);
    let f = dd::fast_two_sum(hi * scale_hi, lo * scale_lo);
    let f = if d < 0 {
        Dd {
            hi: -f.hi,
            lo: -f.lo,
        }
    } else {
        f
    };
    (j, dd::mul(f, PI_32))
}

/// The radian sine or cosine of `|x|` (bits `ax`), by `offset`, from the
/// double-double evaluation: relative error under 2^-96 before rounding.
#[cold]
#[inline(never)]
const fn radians_accurate(ax: u32, offset: usize) -> f32 {
    let (j, t) = reduce_radians_dd(ax);
    f32_nearest(eval_dd(j.wrapping_add(offset), sin_cos_dd(t)))
}

/// The radian tangent of `|x|`: the double-double sine and cosine and their
/// quotient (relative error under `14 * 2^-106`), under 2^-95 in all.
#[cold]
#[inline(never)]
const fn tan_accurate(ax: u32) -> f32 {
    let (j, t) = reduce_radians_dd(ax);
    let sc = sin_cos_dd(t);
    f32_nearest(dd::div(eval_dd(j, sc), eval_dd(j.wrapping_add(16), sc)))
}

/// `t = r pi/32` in double-double for the `pi` forms, from the exact `r`.
const fn pi_reduced_dd(ax: u32) -> (usize, Dd) {
    let (j, r) = reduce_pi(ax);
    (j, dd::mul_f64(PI_32, r))
}

/// `sin(pi |x|)` or `cos(pi |x|)`, by `offset`, in double-double.
#[cold]
#[inline(never)]
const fn pi_accurate(ax: u32, offset: usize) -> f32 {
    let (j, t) = pi_reduced_dd(ax);
    f32_nearest(eval_dd(j.wrapping_add(offset), sin_cos_dd(t)))
}

/// `tan(pi |x|)` in double-double.
#[cold]
#[inline(never)]
const fn tan_pi_accurate(ax: u32) -> f32 {
    let (j, t) = pi_reduced_dd(ax);
    let sc = sin_cos_dd(t);
    f32_nearest(dd::div(eval_dd(j, sc), eval_dd(j.wrapping_add(16), sc)))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;

    type F = fn(f32) -> f32;

    /// Each function with its `const` twin.
    const PAIRS: [(&str, F, F); 6] = [
        ("sin", sin, |x| sin_const(x)),
        ("cos", cos, |x| cos_const(x)),
        ("tan", tan, |x| tan_const(x)),
        ("sin_pi", sin_pi, |x| sin_pi_const(x)),
        ("cos_pi", cos_pi, |x| cos_pi_const(x)),
        ("tan_pi", tan_pi, |x| tan_pi_const(x)),
    ];

    fn sample() -> impl Iterator<Item = f32> {
        let step = if cfg!(miri) { 1_000_003 } else { 4099 };
        (0..=u32::MAX).step_by(step).map(f32::from_bits)
    }

    /// The run-time and `const` functions agree; the full 2^32 comparison is
    /// the digest run.
    #[test]
    fn both_paths_agree_on_a_sample() {
        for x in sample() {
            for (name, f, g) in PAIRS {
                assert_eq!(f(x).to_bits(), g(x).to_bits(), "{name}({x:e})");
            }
        }
    }

    /// `sin_cos` returns exactly `sin` and `cos`, on both paths.
    #[test]
    fn sin_cos_is_sin_and_cos() {
        for x in sample() {
            let (s, c) = sin_cos(x);
            assert_eq!(s.to_bits(), sin(x).to_bits(), "sin_cos({x:e}).0");
            assert_eq!(c.to_bits(), cos(x).to_bits(), "sin_cos({x:e}).1");
            let (s, c) = sin_cos_const(x);
            assert_eq!(
                s.to_bits(),
                sin_const(x).to_bits(),
                "sin_cos_const({x:e}).0"
            );
            assert_eq!(
                c.to_bits(),
                cos_const(x).to_bits(),
                "sin_cos_const({x:e}).1"
            );
        }
    }

    #[test]
    fn special_values() {
        let nan = f32::from_bits(0x7f80_0001);
        let neg_nan = f32::from_bits(0xffc0_1234);
        for (name, f, g) in PAIRS {
            for f in [f, g] {
                assert_eq!(f(nan).to_bits(), 0x7fc0_0001, "{name}");
                assert_eq!(f(neg_nan).to_bits(), 0xffc0_1234, "{name}");
                assert_eq!(f(f32::INFINITY).to_bits(), 0x7fc0_0000, "{name}");
                assert_eq!(f(f32::NEG_INFINITY).to_bits(), 0x7fc0_0000, "{name}");
            }
        }
        for f in [
            sin,
            tan,
            sin_pi,
            tan_pi,
            |x| sin_const(x),
            |x| tan_pi_const(x),
        ] {
            assert_eq!(f(0.0).to_bits(), 0);
            assert_eq!(f(-0.0).to_bits(), 0x8000_0000);
        }
        for f in [cos, cos_pi, |x| cos_const(x), |x| cos_pi_const(x)] {
            assert_eq!(f(0.0), 1.0);
            assert_eq!(f(-0.0), 1.0);
        }
        let (s, c) = sin_cos(f32::INFINITY);
        assert_eq!((s.to_bits(), c.to_bits()), (0x7fc0_0000, 0x7fc0_0000));
    }

    /// Below `2^-12`, `sin(x)` and `tan(x)` are `x` and `cos(x)` is 1; the
    /// first input above takes the general path to the same answer.
    #[test]
    fn tiny_radians() {
        for bits in [1, 0x0080_0000, 0x3000_0000, 0x397f_ffff, 0x3980_0000] {
            let x = f32::from_bits(bits);
            for x in [x, -x] {
                assert_eq!(sin(x), x);
                assert_eq!(tan(x), x);
                assert_eq!(cos(x), 1.0);
            }
        }
    }

    /// Values from MPFR: large and hard inputs for the reduction.
    #[test]
    fn known_radian_values() {
        // (x, sin, cos, tan), as bits.
        let cases: [(u32, u32, u32, u32); 8] = [
            (0x7f7f_ffff, 0xbf05_99b3, 0x3f5a_5f96, 0xbf1c_9eca), // f32::MAX
            (0x6d79_be45, 0x3f61_c598, 0xbef1_5aea, 0xbfef_789e), // closest to a multiple of pi/32
            (0x3f80_0000, 0x3f57_6aa4, 0x3f0a_5140, 0x3fc7_5923), // 1
            (0x4049_0fdb, 0xb3bb_bd2e, 0xbf80_0000, 0x33bb_bd2e), // RN(pi)
            (0x3fc9_0fdb, 0x3f80_0000, 0xb33b_bd2e, 0xcbae_8a4a), // RN(pi/2)
            (0x4b7f_ffff, 0xbf72_bf60, 0xbea2_9962, 0x403f_1803), // 2^24 - 1
            (0x3e00_0001, 0x3dff_5579, 0x3f7e_00ab, 0x3e00_abbe), // just above 1/8
            // The one input whose sine needs the reduced argument's low part.
            (0x6916_271e, 0xbe94_a0bf, 0xbf74_f9f5, 0x3e9b_50e4),
        ];
        for (x, s, c, t) in cases {
            let x = f32::from_bits(x);
            for sign in [1.0, -1.0] {
                let x = sign * x;
                assert_eq!(sin(x), sign * f32::from_bits(s), "sin({x:e})");
                assert_eq!(cos(x), f32::from_bits(c), "cos({x:e})");
                assert_eq!(tan(x), sign * f32::from_bits(t), "tan({x:e})");
                assert_eq!(sin_const(x), sign * f32::from_bits(s), "sin_const({x:e})");
                assert_eq!(cos_const(x), f32::from_bits(c), "cos_const({x:e})");
                assert_eq!(tan_const(x), sign * f32::from_bits(t), "tan_const({x:e})");
            }
        }
    }

    /// The exact cases of the `pi` forms, with IEEE 754's signs (which MPFR
    /// follows too).
    #[test]
    fn exact_pi_values() {
        let check = |f: F, x: f32, want: f32, name: &str| {
            assert_eq!(f(x).to_bits(), want.to_bits(), "{name}({x:e})");
        };
        let half = core::f32::consts::FRAC_1_SQRT_2;
        for (name, f, g) in PAIRS[3..].iter().copied() {
            for f in [f, g] {
                for (x, sin_v, cos_v, tan_v) in [
                    (1.0, 0.0, -1.0, -0.0),
                    (-1.0, -0.0, -1.0, 0.0),
                    (2.0, 0.0, 1.0, 0.0),
                    (-2.0, -0.0, 1.0, -0.0),
                    (0.5, 1.0, 0.0, f32::INFINITY),
                    (-0.5, -1.0, 0.0, f32::NEG_INFINITY),
                    (1.5, -1.0, 0.0, f32::NEG_INFINITY),
                    (-1.5, 1.0, 0.0, f32::INFINITY),
                    (0.25, half, half, 1.0),
                    (-0.25, -half, half, -1.0),
                    (0.75, half, -half, -1.0),
                    (1.25, -half, -half, 1.0),
                    (8_388_607.5, -1.0, 0.0, f32::NEG_INFINITY),
                    (16_777_215.0, 0.0, -1.0, -0.0),
                    (16_777_216.0, 0.0, 1.0, 0.0),
                    (-f32::MAX, -0.0, 1.0, -0.0),
                ] {
                    let want = match name {
                        "sin_pi" => sin_v,
                        "cos_pi" => cos_v,
                        _ => tan_v,
                    };
                    check(f, x, want, name);
                }
            }
        }
    }

    /// Below `2^-32`, `sin(pi x)` and `tan(pi x)` round like `pi x`, including
    /// to subnormal results, and `cos(pi x)` is 1.
    #[test]
    fn tiny_pi() {
        // pi 2^-149 rounds to 3 * 2^-149.
        assert_eq!(sin_pi(f32::from_bits(1)).to_bits(), 3);
        assert_eq!(tan_pi(-f32::from_bits(1)).to_bits(), 0x8000_0003);
        assert_eq!(cos_pi(f32::from_bits(1)), 1.0);
        let x = f32::from_bits(0x2f7f_ffff);
        let want = (core::f64::consts::PI * x as f64) as f32;
        assert_eq!(sin_pi(x), want);
        assert_eq!(sin_pi_const(-x), -want);
    }

    #[test]
    fn is_const() {
        const ONE: f32 = sin_pi_const(0.5);
        const SIN_COS: (f32, f32) = sin_cos_const(0.0);
        const T: f32 = tan_const(1.0);
        assert_eq!(ONE, 1.0);
        assert_eq!(SIN_COS, (0.0, 1.0));
        assert_eq!(T, f32::from_bits(0x3fc7_5923));
    }
}
