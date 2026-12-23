//! The two-argument arctangent, in radians and in half-turns.
//!
//! `atan2(y, x)` reduces to `theta = atan(u/v)` with `u = min(|x|, |y|)` and
//! `v = max(|x|, |y|)`, so `0 <= u/v <= 1`, and then to `c0 ± theta` with
//! `c0` one of 0, `pi/2` and `pi`, and the sign of `y`. `theta` is computed
//! as [`atan`](super::atan) computes it, from the anchor table indexed by the
//! leading bits of `u/v`; for `u/v <= 1` every anchor is `a = k/16`, and
//! `t = (u - a v)/(a u + v)` has an exact numerator and denominator.
//!
//! The function has 2^64 inputs, so no exhaustive run can show that one
//! accurate path decides every rounding, as it does for the one-argument
//! functions. The accurate path therefore follows Ziv's strategy: it sums the
//! arctangent series in integer fixed point from the exact rational `t`, with
//! a proven error bound and a rounding test of its own, first with 190
//! fractional bits and, if that test fails, with 382. See
//! `docs/functions/f32-atan2.md`.

use super::inv_trig::{FAST_REL_ERR_LOG2, INF, INV_PI_HI, PI_HI, atan_anchor, flip};
use super::tables::inv_trig::{ATAN_BASE, ATAN_FAST, ATAN_P, ATAN_Q};
use crate::common::fixed;
use crate::common::fixed_math::atan_series;
use crate::common::fixed_tables::{ATAN_FIX, HALF_PI_FIX, INV_PI_FIX, PI_FIX};
use crate::common::round::f32_if_unambiguous_normal;
use crate::common::special::quiet_f32;
use crate::common::{hw_or_portable, with_hw};

/// `RN(3 pi/4)`, the result of `atan2(inf, -inf)`.
const THREE_PI_4: f32 = f32::from_bits(0x4016_cbe4);

/// The error bound of [`atan2_fixed`]'s value, in units of its last place;
/// the error analysis gives under 170.
const FIXED_ERR_UNITS: u64 = 256;

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns the angle of the point `(x, y)` from the positive `x` axis, in
/// radians in `[-pi, pi]`, correctly rounded: the arctangent of `y/x`, in the
/// quadrant of `(x, y)`.
///
/// Replaces [`f32::atan2`](https://doc.rust-lang.org/std/primitive.f32.html#method.atan2):
/// `y.atan2(x)` becomes `atan2(y, x)`. [`atan2_const`] is the same function as
/// a `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `y` | `x` | result |
/// |---|---|---|
/// | `±0` | `+0` or `x > 0` | `±0` |
/// | `±0` | `-0` or `x < 0` | `±pi`, rounded |
/// | `y != 0` | `±0` | `±pi/2`, rounded, with the sign of `y` |
/// | `±inf` | `+inf` | `±pi/4`, rounded |
/// | `±inf` | `-inf` | `±3pi/4`, rounded |
/// | `±inf` | finite | `±pi/2`, rounded |
/// | finite `y != 0` | `+inf` | `±0` |
/// | finite `y != 0` | `-inf` | `±pi`, rounded |
/// | NaN | any | `y`, quieted |
/// | not NaN | NaN | `x`, quieted |
///
/// `atan2(-y, x) = -atan2(y, x)`. The result is exact only when it is 0.
///
/// # Method
///
/// With `u = min(|x|, |y|)` and `v = max(|x|, |y|)`, the anchor `a = k/16`
/// nearest `u/v` from a table, and `t = (u - a v)/(a u + v)`, `|t| < 2^-5`,
/// `atan(u/v) = atan(a) + atan(t)`, with a polynomial for `atan(t)`. If the
/// rounding test fails, the arctangent series is summed in integer fixed
/// point from the exact `t`, with a rounding test of its own, at 190 and then
/// 382 bits. On AArch64 the fast path uses the hardware's fused multiply-add.
#[must_use]
#[inline]
pub fn atan2(y: f32, x: f32) -> f32 {
    hw_or_portable!(atan2_hw::<false>(y, x), atan2_portable::<false>(y, x))
}

/// Returns the angle of the point `(x, y)` from the positive `x` axis, in
/// radians, correctly rounded, as a `const fn`.
///
/// The same function as [`atan2`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`atan2`] runs on targets without the hardware instructions [`atan2`] can
/// use.
#[must_use]
#[inline]
pub const fn atan2_const(y: f32, x: f32) -> f32 {
    atan2_portable::<false>(y, x)
}

/// Returns the angle of the point `(x, y)` from the positive `x` axis, in
/// half-turns in `[-1, 1]`: `atan2(y, x)/pi`, IEEE 754's `atan2Pi`, correctly
/// rounded.
///
/// [`atan2_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// As for [`atan2`], with `pi` as 1: `±1`, `±1/2`, `±1/4` and `±3/4`,
/// exactly.
///
/// `atan2_pi(-y, x) = -atan2_pi(y, x)`. The result is exact only at 0, `±1/4`,
/// `±1/2`, `±3/4` and `±1`: where `y` or `x` is 0 or infinite, or
/// `|y| = |x|`.
///
/// # Method
///
/// As for [`atan2`], with the result scaled by `1/pi`.
#[must_use]
#[inline]
pub fn atan2_pi(y: f32, x: f32) -> f32 {
    hw_or_portable!(atan2_hw::<true>(y, x), atan2_portable::<true>(y, x))
}

/// Returns `atan2(y, x)/pi`, correctly rounded, as a `const fn`.
///
/// The same function as [`atan2_pi`], with the same result for every input;
/// see there and [`atan2`] for special values and the method.
#[must_use]
#[inline]
pub const fn atan2_pi_const(y: f32, x: f32) -> f32 {
    atan2_portable::<true>(y, x)
}

// ---------------------------------------------------------------------------
// Reduction
// ---------------------------------------------------------------------------

/// `(y, x)` for both finite and nonzero, reduced: the result is
/// `sign (c0 ± theta)` with `theta = atan(u/v)`.
#[derive(Clone, Copy)]
struct Reduced {
    /// The bits of `min(|x|, |y|)`.
    u: u32,
    /// The bits of `max(|x|, |y|)`.
    v: u32,
    /// `c0` in units of `pi/2`: 0, 1 or 2.
    half_pis: u32,
    /// Whether `theta` is subtracted from `c0`.
    minus: bool,
    /// The sign bit of `y`, in `f32` position.
    sign: u32,
}

#[inline(always)]
const fn reduce(uy: u32, ux: u32) -> Reduced {
    let ay = uy & 0x7fff_ffff;
    let ax = ux & 0x7fff_ffff;
    let swap = ay > ax;
    let (u, v) = if swap { (ax, ay) } else { (ay, ax) };
    let (half_pis, minus) = match (swap, ux >> 31 != 0) {
        // atan(|y|/|x|) and pi - atan(|y|/|x|).
        (false, false) => (0, false),
        (false, true) => (2, true),
        // pi/2 - atan(|x|/|y|) and pi/2 + atan(|x|/|y|).
        (true, false) => (1, true),
        (true, true) => (1, false),
    };
    Reduced {
        u,
        v,
        half_pis,
        minus,
        sign: uy & 0x8000_0000,
    }
}

/// The anchor for `u/v`: an index into the `atan` tables, `k` for the anchor
/// `k/16`. From the bits of `RN(u/v)` in `f32`; every cell up to 1 has a
/// side-0 anchor, so the index is at most 16 (a unit test checks).
#[inline(always)]
const fn anchor(r: Reduced) -> usize {
    let q = f32::from_bits(r.u) / f32::from_bits(r.v);
    atan_anchor(q.to_bits())
}

/// `c0` and the multiplier `m` of `theta`, both with the sign of `y`: the
/// result is `c0 + m theta`.
#[inline(always)]
const fn coeffs(r: Reduced, pi: bool) -> (f64, f64) {
    let (unit, scale) = if pi {
        (0.5, INV_PI_HI)
    } else {
        (0.5 * PI_HI, 1.0)
    };
    let c0 = r.half_pis as f64 * unit;
    let m = if r.minus { -scale } else { scale };
    if r.sign != 0 { (-c0, -m) } else { (c0, m) }
}

/// The bits of `2^-126` in binary64. A result below it may be subnormal in
/// `f32`, which the fast path's rounding test does not handle.
const MIN_NORMAL_F64: u64 = 0x3810_0000_0000_0000;

/// The rounding of the fast path's `result`, or `None` if the test cannot
/// decide it or `|result| < 2^-126`.
#[inline(always)]
const fn decide(result: f64) -> Option<f32> {
    if result.to_bits() & 0x7fff_ffff_ffff_ffff < MIN_NORMAL_F64 {
        None
    } else {
        f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(result)
    }
}

/// Whether the bits `a` of `|x|` are 0, infinite or NaN.
#[inline(always)]
const fn is_special(a: u32) -> bool {
    a.wrapping_sub(1) >= INF.wrapping_sub(1)
}

// ---------------------------------------------------------------------------
// Fast path
// ---------------------------------------------------------------------------

/// `theta ~ atan(u/v)` for anchor `b`.
#[inline(always)]
const fn theta_portable(r: Reduced, b: usize) -> f64 {
    let (p, q) = (ATAN_P[b], ATAN_Q[b]);
    let u = f32::from_bits(r.u) as f64;
    let v = f32::from_bits(r.v) as f64;
    // Exact numerator and denominator; see the module docs.
    let t = (p * u - q * v) / (q * u + p * v);
    let z = t * t;
    let c = &ATAN_FAST;
    let poly = (c[0] + c[1] * z) + (c[2] + c[3] * z) * (z * z);
    (ATAN_BASE[b] + t) + (t * z) * poly
}

#[inline(always)]
const fn atan2_portable<const PI_FORM: bool>(y: f32, x: f32) -> f32 {
    let (uy, ux) = (y.to_bits(), x.to_bits());
    if is_special(uy & 0x7fff_ffff) || is_special(ux & 0x7fff_ffff) {
        return atan2_special(y, x, PI_FORM);
    }
    let r = reduce(uy, ux);
    let b = anchor(r);
    let (c0, m) = coeffs(r, PI_FORM);
    match decide(c0 + m * theta_portable(r, b)) {
        Some(result) => result,
        None => atan2_accurate(r, b, PI_FORM),
    }
}

with_hw! {
    /// [`atan2_portable`] with hardware fused multiply-add. The numerator and
    /// denominator of `t` are exact either way, so `t` is the same; the
    /// polynomial and the sums have fewer roundings.
    #[inline(always)]
    fn atan2_hw<const PI_FORM: bool>(y: f32, x: f32) -> f32 {
        use crate::common::hw::fma;
        let (uy, ux) = (y.to_bits(), x.to_bits());
        if is_special(uy & 0x7fff_ffff) || is_special(ux & 0x7fff_ffff) {
            return atan2_special(y, x, PI_FORM);
        }
        let r = reduce(uy, ux);
        let b = anchor(r);
        let (p, q) = (ATAN_P[b], ATAN_Q[b]);
        let u = f32::from_bits(r.u) as f64;
        let v = f32::from_bits(r.v) as f64;
        let t = fma(p, u, -q * v) / fma(q, u, p * v);
        let z = t * t;
        let c = &ATAN_FAST;
        let poly = fma(fma(c[3], z, c[2]), z * z, fma(c[1], z, c[0]));
        let theta = fma(t * z, poly, ATAN_BASE[b] + t);
        let (c0, m) = coeffs(r, PI_FORM);
        match decide(fma(m, theta, c0)) {
            Some(result) => result,
            None => atan2_accurate(r, b, PI_FORM),
        }
    }
}

// ---------------------------------------------------------------------------
// Special values
// ---------------------------------------------------------------------------

/// `atan2(y, x)` where `y` or `x` is 0, infinite or NaN.
#[cold]
#[inline(never)]
const fn atan2_special(y: f32, x: f32, pi: bool) -> f32 {
    let (uy, ux) = (y.to_bits(), x.to_bits());
    let (ay, ax) = (uy & 0x7fff_ffff, ux & 0x7fff_ffff);
    if ay > INF {
        return quiet_f32(y);
    }
    if ax > INF {
        return quiet_f32(x);
    }
    let x_neg = ux >> 31 != 0;
    // The magnitude in units of pi/4: 0, 1, 2, 3 or 4.
    let quarters = if ay == 0 || ax == INF && ay != INF {
        // y = ±0, or finite y against an infinite x: 0 or pi.
        if x_neg { 4 } else { 0 }
    } else if ay == INF && ax == INF {
        if x_neg { 3 } else { 1 }
    } else {
        // x = ±0 with y != 0, or y infinite against a finite x.
        2
    };
    let magnitude = match (quarters, pi) {
        (0, _) => 0.0,
        (1, false) => core::f32::consts::FRAC_PI_4,
        (2, false) => core::f32::consts::FRAC_PI_2,
        (3, false) => THREE_PI_4,
        (_, false) => core::f32::consts::PI,
        (1, true) => 0.25,
        (2, true) => 0.5,
        (3, true) => 0.75,
        (_, true) => 1.0,
    };
    flip(magnitude, uy & 0x8000_0000)
}

// ---------------------------------------------------------------------------
// Accurate path
// ---------------------------------------------------------------------------

/// The rounding of `c0 ± atan(u/v)` (over `pi` for the `pi` form), from
/// [`atan2_fixed`] at 190 fractional bits, or at 382 where those cannot
/// decide it.
#[cold]
#[inline(never)]
const fn atan2_accurate(r: Reduced, b: usize, pi: bool) -> f32 {
    let (bits, decided) = atan2_fixed::<3>(r, b, pi);
    let bits = if decided {
        bits
    } else {
        // Undecided at this level too only if the result is within about
        // 2^-370 of a midpoint; see the docs.
        atan2_fixed::<6>(r, b, pi).0
    };
    f32::from_bits(bits | r.sign)
}

/// The significand and exponent of the positive finite `f32` with bits `a`:
/// `a = sig 2^exp` with `sig < 2^24`.
#[inline(always)]
const fn sig_exp(a: u32) -> (u32, i32) {
    let field = a >> 23;
    let frac = a & 0x7f_ffff;
    if field == 0 {
        (frac, -149)
    } else {
        #[allow(clippy::cast_possible_wrap, reason = "field < 256")]
        let e = (field as i32).wrapping_sub(150);
        (frac | 0x80_0000, e)
    }
}

/// `c0 ± atan(u/v)` (over `pi` for the `pi` form) for anchor `b`, in
/// `N`-limb fixed point within [`FIXED_ERR_UNITS`] units: the bits of its
/// rounding to `f32` (without the sign), and whether every value within the
/// error bound rounds the same way.
const fn atan2_fixed<const N: usize>(r: Reduced, b: usize, pi: bool) -> (u32, bool) {
    let k = if b > 16 { 16 } else { b };
    let (us, ue) = sig_exp(r.u);
    let (vs, ve) = sig_exp(r.v);
    // theta = theta_m 2^theta_e, in fixed point.
    let (theta_m, theta_e) = if k == 0 {
        // atan(r) = r S(r^2) for r = rho 2^-d, relative to r: rho = U/V for
        // the normalized significands, in (1/2, 2).
        let su = us.leading_zeros().wrapping_sub(8);
        let sv = vs.leading_zeros().wrapping_sub(8);
        let un = us << su;
        let vn = vs << sv;
        #[allow(clippy::cast_possible_wrap, reason = "su, sv < 24")]
        let d = (ve.wrapping_sub(sv as i32)).wrapping_sub(ue.wrapping_sub(su as i32));
        let rho = fixed::ratio::<N>(un as u64, vn as u64);
        // d >= 4, since u/v < 2^-5 (1 + 2^-24) here.
        #[allow(clippy::cast_sign_loss, reason = "d >= 4")]
        let w = fixed::shr(&fixed::mul(&rho, &rho), (d as u32).wrapping_mul(2));
        let theta = fixed::mul(&rho, &atan_series(&w));
        (theta, d.wrapping_neg())
    } else {
        // atan(u/v) = atan(k/16) + atan(t), t = (16 u - k v)/(k u + 16 v),
        // with u and v as integers over the smaller exponent, ue (u <= v and
        // u/v >= 2^-5 (1 - 2^-24) give ve - 6 <= ue <= ve).
        #[allow(clippy::cast_sign_loss, reason = "ue <= ve")]
        let dv = (ve.wrapping_sub(ue)) as u32;
        let ui = us as u64;
        let vi = (vs as u64) << dv;
        let k64 = k as u64;
        let a = ui.wrapping_mul(16);
        let c = vi.wrapping_mul(k64);
        let den = ui.wrapping_mul(k64).wrapping_add(vi.wrapping_mul(16));
        let (num, t_neg) = if a >= c {
            (a.wrapping_sub(c), false)
        } else {
            (c.wrapping_sub(a), true)
        };
        let t = fixed::ratio::<N>(num, den);
        let at = fixed::mul(&t, &atan_series(&fixed::mul(&t, &t)));
        let base = fixed::truncate::<N>(&ATAN_FIX[k]);
        let theta = if t_neg {
            fixed::sub(&base, &at)
        } else {
            fixed::add(&base, &at)
        };
        (theta, 0)
    };
    let theta_m = if pi {
        fixed::mul(&theta_m, &fixed::truncate::<N>(&INV_PI_FIX))
    } else {
        theta_m
    };
    let (value, exp) = if r.half_pis == 0 {
        (theta_m, theta_e)
    } else {
        #[allow(clippy::cast_sign_loss, reason = "theta_e <= 0")]
        let aligned = fixed::shr(&theta_m, theta_e.wrapping_neg() as u32);
        let c0 = match (pi, r.half_pis) {
            (true, 1) => fixed::half::<N>(),
            (true, _) => fixed::one::<N>(),
            (false, 1) => fixed::truncate::<N>(&HALF_PI_FIX),
            (false, _) => fixed::truncate::<N>(&PI_FIX),
        };
        let value = if r.minus {
            fixed::sub(&c0, &aligned)
        } else {
            fixed::add(&c0, &aligned)
        };
        (value, 0)
    };
    let (lo, lo_tie) = fixed::round_f32(&fixed::sub_units(&value, FIXED_ERR_UNITS), exp);
    let (hi, hi_tie) = fixed::round_f32(&fixed::add_units(&value, FIXED_ERR_UNITS), exp);
    let (bits, _) = fixed::round_f32(&value, exp);
    (bits, lo == hi && !lo_tie && !hi_tie)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32::inv_trig::atan_reference;

    /// Pairs `(y, x, atan2, atan2_pi)` of bits, from mpmath at 400 bits.
    const KNOWN: [(u32, u32, u32, u32); 10] = [
        (0x3f80_0000, 0x4000_0000, 0x3eed_6338, 0x3e17_2029),
        (0xc040_0000, 0xc080_0000, 0xc01f_e0bb, 0xbf4b_9014),
        (0x0da2_4260, 0x5015_02f9, 0x0001_16c2, 0x0000_58bb),
        (0x0000_0001, 0x447a_0000, 0x0000_0000, 0x0000_0000),
        (0x3f80_0000, 0x3f80_0000, 0x3f49_0fdb, 0x3e80_0000),
        (0xbf80_0000, 0xbf80_0000, 0xc016_cbe4, 0xbf40_0000),
        // y/x = 1.5 2^-149, a midpoint; atan2 is just below it.
        (0x0000_0003, 0x4000_0000, 0x0000_0001, 0x0000_0000),
        (0x7f7f_ffff, 0x0000_0001, 0x3fc9_0fdb, 0x3f00_0000),
        (0x3a83_126f, 0xbf80_0000, 0x4048_ff78, 0x3f7f_eb24),
        (0x0080_0000, 0x3f80_0000, 0x0080_0000, 0x0028_be61),
    ];

    fn sample() -> impl Iterator<Item = (f32, f32)> {
        let n = if cfg!(miri) { 300 } else { 200_000 };
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        (0..n).map(move |_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Half the pairs share an exponent neighbourhood, so u/v spans
            // the anchors rather than mostly underflowing.
            let y = (s >> 32) as u32;
            let mut x = s as u32;
            if s & 1 == 0 {
                x = (x & 0x807f_ffff) | (y & 0x7f80_0000);
            }
            (f32::from_bits(y), f32::from_bits(x))
        })
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn known_values() {
        for &(y, x, want, want_pi) in &KNOWN {
            let (y, x) = (f32::from_bits(y), f32::from_bits(x));
            assert_eq!(atan2(y, x).to_bits(), want, "atan2({y:e}, {x:e})");
            assert_eq!(
                atan2_const(y, x).to_bits(),
                want,
                "atan2_const({y:e}, {x:e})"
            );
            assert_eq!(atan2_pi(y, x).to_bits(), want_pi, "atan2_pi({y:e}, {x:e})");
            assert_eq!(
                atan2_pi_const(y, x).to_bits(),
                want_pi,
                "atan2_pi_const({y:e}, {x:e})"
            );
        }
    }

    #[test]
    fn special_values() {
        use core::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let inf = f32::INFINITY;
        let cases: [(f32, f32, f32, f32); 16] = [
            (0.0, 0.0, 0.0, 0.0),
            (-0.0, 0.0, -0.0, -0.0),
            (0.0, -0.0, PI, 1.0),
            (-0.0, -0.0, -PI, -1.0),
            (0.0, 3.0, 0.0, 0.0),
            (-0.0, -3.0, -PI, -1.0),
            (2.0, 0.0, FRAC_PI_2, 0.5),
            (-2.0, -0.0, -FRAC_PI_2, -0.5),
            (inf, inf, FRAC_PI_4, 0.25),
            (-inf, -inf, -THREE_PI_4, -0.75),
            (inf, -5.0, FRAC_PI_2, 0.5),
            (-inf, 0.0, -FRAC_PI_2, -0.5),
            (5.0, inf, 0.0, 0.0),
            (-5.0, inf, -0.0, -0.0),
            (5.0, -inf, PI, 1.0),
            (-5.0, -inf, -PI, -1.0),
        ];
        for (y, x, want, want_pi) in cases {
            assert_eq!(atan2(y, x).to_bits(), want.to_bits(), "atan2({y}, {x})");
            assert_eq!(
                atan2_const(y, x).to_bits(),
                want.to_bits(),
                "atan2_const({y}, {x})"
            );
            assert_eq!(
                atan2_pi(y, x).to_bits(),
                want_pi.to_bits(),
                "atan2_pi({y}, {x})"
            );
            assert_eq!(
                atan2_pi_const(y, x).to_bits(),
                want_pi.to_bits(),
                "atan2_pi_const({y}, {x})"
            );
        }
        // The first NaN argument, quieted.
        let y = f32::from_bits(0x7f80_0123);
        let x = f32::from_bits(0xff80_0456);
        assert_eq!(atan2(y, x).to_bits(), 0x7fc0_0123);
        assert_eq!(atan2(1.0, x).to_bits(), 0xffc0_0456);
        assert_eq!(atan2_pi(y, 1.0).to_bits(), 0x7fc0_0123);
    }

    #[test]
    fn exact_pi_forms() {
        for v in [1e-30_f32, 0.5, 3.0, 7e20, f32::MAX, f32::from_bits(1)] {
            assert_eq!(atan2_pi(v, v), 0.25);
            assert_eq!(atan2_pi(-v, v), -0.25);
            assert_eq!(atan2_pi(v, -v), 0.75);
            assert_eq!(atan2_pi(-v, -v), -0.75);
        }
    }

    #[test]
    fn anchors_are_side_zero() {
        // Every f32 ratio in [0, 1] maps to an anchor k/16.
        let mut bits: u32 = 0;
        while bits <= 0x3f80_0000 {
            assert!(atan_anchor(bits) <= 16, "{bits:08x}");
            bits += 1 << 18;
        }
        assert!(atan_anchor(0x3f80_0000) <= 16);
    }

    #[test]
    fn constants_agree() {
        fn check<const N: usize>() {
            let pi = fixed::truncate::<N>(&PI_FIX);
            let half_pi = fixed::truncate::<N>(&HALF_PI_FIX);
            let units = |a: [u64; N], b: [u64; N]| {
                let d = if fixed::less(&a, &b) {
                    fixed::sub(&b, &a)
                } else {
                    fixed::sub(&a, &b)
                };
                assert!(d[1..].iter().all(|&l| l == 0));
                d[0]
            };
            assert!(units(fixed::add(&half_pi, &half_pi), pi) <= 2);
            assert!(units(fixed::shr(&pi, 2), fixed::truncate(&ATAN_FIX[16])) <= 2);
            let inv_pi = fixed::truncate::<N>(&INV_PI_FIX);
            assert!(units(fixed::mul(&pi, &inv_pi), fixed::one()) <= 4);
            // The series against the tabulated atan(k/16), for t = k/16 with
            // anchor 0: atan(t) = t S(t^2).
            for k in 1..=2_u64 {
                let t = fixed::ratio::<N>(k, 16);
                let at = fixed::mul(&t, &atan_series(&fixed::mul(&t, &t)));
                assert!(
                    units(at, fixed::truncate(&ATAN_FIX[k as usize])) <= 100,
                    "k = {k}"
                );
            }
        }
        check::<1>();
        check::<3>();
        check::<6>();
    }

    #[test]
    fn second_level_decides_midpoint_ratios() {
        // y/x = 3 2^-150, halfway between the two least subnormals: atan2 is
        // below it by about (y/x)^3/3, within the first level's error but
        // far outside the second's.
        let r = reduce(0x0000_0003, 0x4000_0000);
        let b = anchor(r);
        assert!(!atan2_fixed::<3>(r, b, false).1);
        assert_eq!(atan2_fixed::<6>(r, b, false), (0x0000_0001, true));
        // y/x = 7 2^-150, where ties to even would give 0x4.
        let r = reduce(0x0000_0007, 0x4000_0000);
        assert_eq!(atan2_fixed::<6>(r, anchor(r), false), (0x0000_0003, true));
        assert_eq!(atan2(f32::from_bits(7), 2.0).to_bits(), 0x0000_0003);
    }

    #[test]
    fn levels_agree_with_the_fast_path() {
        // Where the fast path decides, both fixed-point levels must give the
        // same rounding, and be decided.
        for (y, x) in sample().take(if cfg!(miri) { 30 } else { 20_000 }) {
            let (uy, ux) = (y.to_bits(), x.to_bits());
            if is_special(uy & 0x7fff_ffff) || is_special(ux & 0x7fff_ffff) {
                continue;
            }
            let r = reduce(uy, ux);
            let b = anchor(r);
            for pi in [false, true] {
                let (c0, m) = coeffs(r, pi);
                if let Some(want) = decide(c0 + m * theta_portable(r, b)) {
                    let want = want.to_bits() & 0x7fff_ffff;
                    assert_eq!(atan2_fixed::<3>(r, b, pi), (want, true), "{y:e} {x:e} {pi}");
                    assert_eq!(atan2_fixed::<6>(r, b, pi), (want, true), "{y:e} {x:e} {pi}");
                }
            }
        }
    }

    /// The portable fast path's `theta` is within the error analysis's bound,
    /// 7.02 units of 2^-53 relative, of `atan(k/16) + atan(t)`. The
    /// sweep of `u/v` over `[0, 1]` reaches the edges of every cell, where
    /// `|t|` and the polynomial's higher terms are largest.
    #[test]
    fn fast_theta_within_its_bound() {
        let u = f64::EPSILON / 2.0;
        let steps = if cfg!(miri) { 64 } else { 1 << 16 };
        let mut largest_t: f64 = 0.0;
        for i in 1..=steps {
            let y = (f64::from(i) / f64::from(steps)) as f32;
            for (y, x) in [(y, 1.0_f32), (1.0, y), (y * 1.000_001, 1.0)] {
                let r = reduce(y.to_bits(), x.to_bits());
                let b = anchor(r);
                let (p, q) = (ATAN_P[b], ATAN_Q[b]);
                let (uu, vv) = (
                    f64::from(f32::from_bits(r.u)),
                    f64::from(f32::from_bits(r.v)),
                );
                let t = (p * uu - q * vv) / (q * uu + p * vv);
                largest_t = largest_t.max(t.abs());
                let (hi, lo) = atan_reference(ATAN_BASE[b], t);
                let got = theta_portable(r, b);
                let err = ((got - hi) - lo).abs();
                assert!(
                    err <= 7.5 * u * hi.abs(),
                    "atan2({y:e}, {x:e}): {err:e} at b = {b}"
                );
            }
        }
        assert!(cfg!(miri) || largest_t > 0.03, "{largest_t}");
    }

    #[test]
    fn both_paths_agree_on_a_sample() {
        for (y, x) in sample() {
            assert!(same(atan2(y, x), atan2_const(y, x)), "atan2({y:e}, {x:e})");
            assert!(
                same(atan2_pi(y, x), atan2_pi_const(y, x)),
                "atan2_pi({y:e}, {x:e})"
            );
            // Odd in y.
            assert!(same(atan2(-y, x), -atan2(y, x)) || y.is_nan() || x.is_nan());
        }
    }

    /// How often each path runs, over pseudo-random pairs of two kinds: bit
    /// patterns uniform over all finite pairs, and pairs whose exponents are
    /// within 8 of each other (ratios from about 2^-9 to 2^9). Prints the
    /// counts; run with `cargo test --release -p crmath path_frequencies --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement; run in release mode"]
    fn path_frequencies() {
        extern crate std;
        const N: u64 = 1 << 26;
        for near in [false, true] {
            for pi in [false, true] {
                let (mut special, mut tiny, mut fast, mut level3, mut level6) = (0, 0, 0, 0, 0);
                let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
                for _ in 0..N {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let uy = (s >> 32) as u32;
                    let mut ux = s as u32;
                    if near {
                        let ey = (uy >> 23) & 0xff;
                        let ex = (ey + ((s >> 20) as u32 & 15))
                            .saturating_sub(8)
                            .clamp(1, 254);
                        ux = (ux & 0x807f_ffff) | (ex << 23);
                    }
                    if is_special(uy & 0x7fff_ffff) || is_special(ux & 0x7fff_ffff) {
                        special += 1;
                        continue;
                    }
                    let r = reduce(uy, ux);
                    let b = anchor(r);
                    let (c0, m) = coeffs(r, pi);
                    let result = c0 + m * theta_portable(r, b);
                    if result.to_bits() & 0x7fff_ffff_ffff_ffff < MIN_NORMAL_F64 {
                        tiny += 1;
                    } else if decide(result).is_some() {
                        fast += 1;
                    } else if atan2_fixed::<3>(r, b, pi).1 {
                        level3 += 1;
                    } else {
                        level6 += 1;
                    }
                }
                std::println!(
                    "near {near:5} pi {pi:5}: {N} pairs, {special} special, {tiny} tiny results, \
                     {fast} fast, {level3} level 3, {level6} level 6"
                );
            }
        }
    }

    #[test]
    fn is_const() {
        const QUARTER: f32 = atan2_pi_const(2.0, 2.0);
        const ANGLE: f32 = atan2_const(1.0, 2.0);
        assert_eq!(QUARTER, 0.25);
        assert_eq!(ANGLE.to_bits(), 0x3eed_6338);
    }
}
