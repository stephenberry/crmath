//! The tangent.
//!
//! The sine and the cosine of `|x|` from the reduction, table and
//! polynomials of [`super::trig`], each to within `2^-66.11` relative, and
//! their quotient as a double-double. Where the rounding test fails, the
//! accurate path divides the sine by the cosine of the reduced angle in fixed
//! point, scaled so that the quotient keeps its relative precision near the
//! zeros and poles. See `docs/functions/f64-tan.md`.

use super::tables::trig::{PI_32_FIX, SIN_ANCHOR_FIX};
use super::trig::{
    self, COS_QUARTER, Fast, INF, Poly, Reduced, SIGN, SIN_QUARTER, fixed_err, fixed_phase,
    round_within, sin_cos_series,
};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::round::f64_if_unambiguous;
use crate::common::{hw_or_portable, with_hw};

/// `2^-27`: below it in magnitude, `tan(x)` rounds to `x`. `tan(x) - x` is
/// under `|x|^3/3 (1 + x^2)`, below `2^-55.58 |x|`, and the midpoint between
/// `x` and its neighbour away from zero lies at least `2^-54 |x|` away.
const TAN_TINY: u64 = 0x3e40_0000_0000_0000;

/// The fast path's error bound relative to `|hi|`: `2^-65`, above the
/// `2^-65.11` of the sine's and cosine's errors and the division. See
/// `docs/functions/f64-tan.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 65) << 52);

/// Returns the tangent of `x` (in radians), correctly rounded.
///
/// Replaces [`f64::tan`](https://doc.rust-lang.org/std/primitive.f64.html#method.tan).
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
/// `tan(-x) = -tan(x)`. The result is `x` itself for `|x| < 2^-27`, and
/// exact only at zero. No `f64` lies close enough to a pole for the result
/// to overflow: `|tan(x)| < 2^61`.
///
/// # Method
///
/// The sine and the cosine of `x` as for [`sin`](super::sin), from one
/// reduction and one evaluation of the polynomials, each as a
/// double-double, and their quotient in double-double. If the rounding test
/// fails (about one input in 2^10), the sine and the cosine of the reduced
/// angle are computed in 126-bit fixed point from the exact input, scaled,
/// and divided, and in 382-bit fixed point where that cannot decide. On
/// AArch64 the fast path uses the hardware's fused multiply-add; elsewhere,
/// and in [`tan_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn tan(x: f64) -> f64 {
    hw_or_portable!(tan_hw(x), tan_const(x))
}

/// Returns the tangent of `x` (in radians), correctly rounded, as a
/// `const fn`.
///
/// The same function as [`tan`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn tan_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(TAN_TINY) >= INF - TAN_TINY {
        return trig::rare(x, TAN_TINY, x);
    }
    let red = trig::reduce(ax);
    finish(quotient_portable(&red, x.is_sign_negative()), red.err, x)
}

with_hw! {
    /// [`tan_const`] with hardware fused multiply-add in the polynomials,
    /// the sums and the division; see `docs/functions/f64-tan.md`.
    #[inline(always)]
    fn tan_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(TAN_TINY) >= INF - TAN_TINY {
            return trig::rare(x, TAN_TINY, x);
        }
        let red = trig::reduce(ax);
        finish(quotient_hw(&red, x.is_sign_negative()), red.err, x)
    }
}

/// The fast path's tangent of the reduced argument, negated if `negative`:
/// the sine `s` over the cosine `c`, each normalized, as
/// `s/c = th + (s - th c)/c` with `th = RN(s.hi/c.hi)`. `s.hi - th c.hi` is
/// exact (the remainder of a correctly rounded division), from TwoProduct
/// and Sterbenz's lemma, and the correction is multiplied by `RN(1/c.hi)`,
/// computed alongside `th` rather than after it: within `16 u^2 |s/c|`
/// (`u = 2^-53`).
#[inline(always)]
pub(super) const fn quotient_portable(red: &Reduced, negative: bool) -> Dd {
    let poly = Poly::portable(red);
    let s = poly.value_portable(red.j, SIN_QUARTER, red, negative);
    let c = poly.value_portable(red.j, COS_QUARTER, red, false);
    let (s, c) = (normalize(&s), normalize(&c));
    let th = s.hi / c.hi;
    let inv = 1.0 / c.hi;
    let p = dd::two_prod(th, c.hi);
    let rem = (s.hi - p.hi) - p.lo;
    let tl = ((rem + s.lo) - th * c.lo) * inv;
    Dd { hi: th, lo: tl }
}

with_hw! {
    /// [`quotient_portable`] with fused multiply-add for the remainder and
    /// the correction.
    #[inline(always)]
    pub(super) fn quotient_hw(red: &Reduced, negative: bool) -> Dd {
        use crate::common::hw::fma;
        let poly = Poly::hw(red);
        let s = normalize(&poly.value_hw(red.j, SIN_QUARTER, red, negative));
        let c = normalize(&poly.value_hw(red.j, COS_QUARTER, red, false));
        let th = s.hi / c.hi;
        let inv = 1.0 / c.hi;
        let rem = fma(-th, c.hi, s.hi);
        let tl = fma(-th, c.lo, rem + s.lo) * inv;
        Dd { hi: th, lo: tl }
    }
}

/// A fast-path value `hi + lo` as a normalized double-double, exactly
/// (FastTwoSum: `|lo| < |hi|`).
#[inline(always)]
const fn normalize(v: &Fast) -> Dd {
    dd::fast_two_sum(v.hi, v.lo)
}

/// The bound handed to the rounding test with the fast path's quotient `t`:
/// `ERR_REL |t.hi| + err_r (1 + t.hi^2)`, the second term the reduction's
/// error `err_r` times the derivative of the tangent.
#[inline(always)]
pub(super) const fn bound(t: &Dd, err_r: f64) -> f64 {
    ERR_REL * t.hi.abs() + err_r * (1.0 + t.hi * t.hi)
}

/// The fast path's quotient `t` if its rounding test passes, and the
/// accurate path's result otherwise.
#[inline(always)]
const fn finish(t: Dd, err_r: f64, x: f64) -> f64 {
    match f64_if_unambiguous(t.hi, t.lo, bound(&t, err_r)) {
        Some(result) => result,
        None => accurate(x),
    }
}

/// The tangent of `x`, `2^-27 <= |x| < inf`, where the fast path's rounding
/// test failed: from [`fixed_value`] at 126 fractional bits, or at 382
/// where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64) -> f64 {
    let (bits, decided) = fixed_value::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within 2^-114.7 relative
    // of a midpoint between two f64 values, for |tan(x)| in [1/2, 2] (more
    // near a zero or a pole); at 382 bits the bound is under 2^-309
    // relative.
    f64::from_bits(fixed_value::<6>(x).0)
}

/// The tangent of `x` in `N`-limb fixed point, `2^-27 <= |x| < inf`: the
/// bits of its rounding to `f64`, and whether every value within the bound of
/// its error rounds the same way.
const fn fixed_value<const N: usize>(x: f64) -> (u64, bool) {
    let q = fixed_quotient::<N>(x);
    round_within(&q.value, q.exp, q.negative, &q.err)
}

/// The tangent of `x` in scaled fixed point, `±value 2^exp`, with `value` in
/// `[1/2, 2)` within `err`.
pub(super) struct Quotient<const N: usize> {
    pub(super) value: [u64; N],
    pub(super) exp: i32,
    pub(super) negative: bool,
    pub(super) err: [u64; N],
}

/// The tangent of `x`, `2^-27 <= |x| < inf`, as a [`Quotient`] in `N`-limb
/// fixed point.
///
/// With `|x| = (n + f) pi/32` modulo `2 pi` ([`fixed_phase`]), the quadrant
/// `Q = n >> 4` and `j = n mod 16`, `phi = (j + f) pi/32` lies in
/// `[0, pi/2)` and `tan(|x|)` is `tan(phi)` for even `Q` and `-1/tan(phi)`
/// for odd `Q`. With `t = f pi/32` and the anchors `S_j = sin(pi j/32)`,
/// `sin(phi) = S_j cos(t) + S_(16 - j) sin(t)` and
/// `cos(phi) = S_(16 - j) cos(t) - S_j sin(t)`, each within [`fixed_err`]
/// units `E`, and both at least `2^-60.89`. Each is shifted left by `s` bits
/// (right by one if it reached 1), to `[1/2, 1)`, within `E 2^max(s, 0)`
/// units, and their quotient `q` in `[1/2, 2)` is within
/// `2 e_num + 4.01 e_den + 1` units, `e` the shifted bounds: the quotient
/// moves by `(e_num + q e_den) / den` and the division truncates once.
const fn fixed_quotient<const N: usize>(x: f64) -> Quotient<N> {
    let (n, f) = fixed_phase::<N>(x);
    fixed_quotient_at(n, &f, x.is_sign_negative())
}

/// The tangent of the angle `(n + f) pi/32`, `n` in `0..64` and `f` in
/// `[0, 1)`, negated if `negate`, as in [`fixed_quotient`].
pub(super) const fn fixed_quotient_at<const N: usize>(
    n: usize,
    f: &[u64; N],
    negate: bool,
) -> Quotient<N> {
    let j = n & 15;
    let t = fixed::mul(f, &fixed::truncate::<N>(&PI_32_FIX));
    let (sin_t, cos_t) = sin_cos_series(&t);
    let lower = fixed::truncate::<N>(&SIN_ANCHOR_FIX[j]);
    let upper = fixed::truncate::<N>(&SIN_ANCHOR_FIX[16_usize.wrapping_sub(j)]);
    let sin_phi = fixed::add(&fixed::mul(&lower, &cos_t), &fixed::mul(&upper, &sin_t));
    let cos_phi = fixed::sub(&fixed::mul(&upper, &cos_t), &fixed::mul(&lower, &sin_t));
    let odd = (n >> 4) & 1 == 1;
    let (num, den) = if odd {
        (cos_phi, sin_phi)
    } else {
        (sin_phi, cos_phi)
    };
    let e = fixed_err::<N>();
    let (num, num_shift) = scale(&num);
    let (den, den_shift) = scale(&den);
    let num_err = fixed::shl(
        &fixed::add_units(&[0; N], e.wrapping_mul(2)),
        shift_bound(num_shift),
    );
    let den_err = fixed::shl(
        &fixed::add_units(&[0; N], e.wrapping_mul(5)),
        shift_bound(den_shift),
    );
    Quotient {
        value: fixed::div(&num, &den),
        exp: den_shift.wrapping_sub(num_shift),
        negative: odd != negate,
        err: fixed::add_units(&fixed::add(&num_err, &den_err), 2),
    }
}

/// `a` scaled by `2^s` into `[1/2, 1)`, and `s`: shifted left by
/// `s = F - 1 - h` bits, `h` its highest set bit, or right by one bit
/// (`s = -1`, truncating by under one unit) if it reached 1. Requires
/// `0 < a < 2`.
const fn scale<const N: usize>(a: &[u64; N]) -> ([u64; N], i32) {
    let top = fixed::frac_bits::<N>().wrapping_sub(1);
    #[allow(clippy::cast_possible_truncation, reason = "below 64 N")]
    let h = match fixed::highest_bit(a) {
        Some(h) => h as i32,
        None => top,
    };
    let s = top.wrapping_sub(h);
    #[allow(clippy::cast_sign_loss, reason = "s >= 0 on this branch")]
    if s >= 0 {
        (fixed::shl(a, s as u32), s)
    } else {
        (fixed::shr(a, 1), -1)
    }
}

/// The shift of the error bound for a value scaled by `2^s`: `s` bits up,
/// or none for `s = -1`, where the bound `E` covers `E/2` and the one unit
/// the right shift truncates.
#[allow(clippy::cast_sign_loss, reason = "clamped at 0")]
const fn shift_bound(s: i32) -> u32 {
    if s > 0 { s as u32 } else { 0 }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;
    use crate::common::special::F64_DOMAIN_NAN;

    /// `tan` and `tan_const`.
    const EACH: [fn(f64) -> f64; 2] = [tan, tan_const];

    #[test]
    fn special_values() {
        let nan = f64::from_bits(0xfff0_0000_0000_0001);
        for f in EACH {
            assert_eq!(f(nan).to_bits(), 0xfff8_0000_0000_0001);
            for x in [f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(f(x).to_bits(), F64_DOMAIN_NAN.to_bits());
            }
            // Below 2^-27, tan(x) = x; at it, the general path gives the
            // same (tan(x) - x = 2^-82.58).
            let below = f64::from_bits(TAN_TINY - 1);
            for x in [
                0.0,
                -0.0,
                f64::from_bits(1),
                -f64::MIN_POSITIVE,
                below,
                exact_pow2(-27),
            ] {
                assert_eq!(f(x).to_bits(), x.to_bits());
                assert_eq!(f(-x).to_bits(), (-x).to_bits());
            }
            // Above 2^-26.2, tan(x) rounds up: at 1.25 2^-26 by 0.65 ulp.
            let x = exact_pow2(-26) * 1.25;
            assert_eq!(f(x).to_bits(), x.to_bits() + 1);
        }
    }

    /// MPFR's results (mpmath at 3000 bits, and `crmath-verify`'s
    /// reference): at 1, `RN(pi)` (a tangent near `-2^-52.86`), `RN(pi/2)`
    /// (near `2^53.86`), `10^22`, `f64::MAX`, the `f64` nearest a multiple of
    /// `pi/2` (`6381956970095103 2^797`, a tangent near `-2^60.89`), and on
    /// either side of `2^20`, where the reductions meet.
    #[test]
    fn known_values() {
        let cases: [(u64, u64); 8] = [
            (0x3ff0_0000_0000_0000, 0x3ff8_eb24_5cbe_e3a6),
            (0x4009_21fb_5444_2d18, 0xbca1_a626_3314_5c07),
            (0x3ff9_21fb_5444_2d18, 0x434d_0296_7c31_cdb5),
            (0x4480_f0cf_064d_d592, 0xbffa_0f79_c1b6_b257),
            (0x7fef_ffff_ffff_ffff, 0xbf74_530c_fe72_9484),
            (0x7506_ac5b_262c_a1ff, 0xc3bd_9ba9_a797_5636),
            (0x4130_0000_0000_0000, 0x3fd6_692e_5779_206f),
            (0x412f_ffff_ffff_ffff, 0x3fd6_692e_5755_33f1),
        ];
        for (x, want) in cases {
            for sign in [0, SIGN] {
                let x = f64::from_bits(x | sign);
                for f in EACH {
                    assert_eq!(f(x).to_bits(), want ^ sign, "tan({x:e})");
                }
                // The accurate path on its own: at 382 bits it decides, and
                // at 126 bits it either agrees or defers.
                assert_eq!(fixed_value::<6>(x), (want ^ sign, true), "{x:e}");
                let (bits, decided) = fixed_value::<2>(x);
                assert!(!decided || bits == want ^ sign, "{x:e}");
            }
        }
    }

    /// The fast path's quotient and bound for `x`, on each path this target
    /// has.
    fn fast_values(x: f64) -> [Option<(Dd, f64)>; 2] {
        let red = trig::reduce(x.to_bits() & !SIGN);
        let negative = x.is_sign_negative();
        let portable = quotient_portable(&red, negative);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = {
            let t = quotient_hw(&red, negative);
            Some((t, bound(&t, red.err)))
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some((portable, bound(&portable, red.err))), hw]
    }

    /// `|hi + lo|` in 382-bit fixed point scaled by `2^-exp`.
    fn to_fixed(t: &Dd, exp: i32) -> [u64; 6] {
        let hi = fixed::from_f64::<6>(t.hi.abs(), exp);
        if t.lo == 0.0 {
            return hi;
        }
        let lo = fixed::from_f64::<6>(t.lo.abs(), exp);
        if (t.lo < 0.0) == (t.hi < 0.0) {
            fixed::add(&hi, &lo)
        } else {
            fixed::sub(&hi, &lo)
        }
    }

    /// The fast path's value, on each path, is within the bound it hands the
    /// rounding test, with the test's own margin, measured against the
    /// accurate path's value in 382-bit fixed point; and the largest ratio of
    /// error to bound stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let mut worst: f64 = 0.0;
        for x in trig::tests::inputs(count, 0x0123_4567_89ab_cdef) {
            let reference = fixed_quotient::<6>(x);
            for (t, err) in fast_values(x).into_iter().flatten() {
                assert_eq!(t.hi < 0.0, reference.negative, "{x:e}");
                let fast = to_fixed(&t, reference.exp);
                let diff = if fixed::less(&fast, &reference.value) {
                    fixed::sub(&reference.value, &fast)
                } else {
                    fixed::sub(&fast, &reference.value)
                };
                let error = f64::from_bits(fixed::round_f64(&diff, reference.exp).0);
                let margin = exact_pow2(-53) * (t.lo.abs() + err);
                assert!(
                    error * (1.0 + exact_pow2(-40)) + margin <= err,
                    "{x:e}: error {error:e}, bound {err:e}"
                );
                worst = worst.max((error + margin) / err);
            }
        }
        assert!(worst < 0.5, "{worst}");
    }

    /// `scale` keeps the value, `a = scaled 2^-s`: shifting left below 1/2,
    /// not at all in `[1/2, 1)`, and right by one bit, truncating, from 1.
    #[test]
    fn scaling() {
        let one = fixed::one::<2>();
        let half = fixed::half::<2>();
        assert_eq!(scale(&half), (half, 0));
        let below = fixed::sub_units(&one, 1);
        assert_eq!(scale(&below), (below, 0));
        let tiny = fixed::shr(&fixed::add_units(&half, 3), 60);
        assert_eq!(scale(&tiny), (fixed::shl(&tiny, 60), 60));
        let above = fixed::add_units(&one, 3);
        assert_eq!(scale(&above), (fixed::add_units(&half, 1), -1));
        for s in [-1, 0] {
            assert_eq!(shift_bound(s), 0);
        }
        assert_eq!(shift_bound(1), 1);
        assert_eq!(shift_bound(60), 60);
    }

    /// The 126-bit quotient lies within its bound of the 382-bit one, near
    /// the zeros and poles too, where the scaling shifts the bound by up to
    /// 60 bits.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 4 } else { 20_000 };
        let extremes = [
            0x4009_21fb_5444_2d18_u64,
            0x3ff9_21fb_5444_2d18,
            0x7506_ac5b_262c_a1ff,
            0x3e40_0000_0000_0000,
        ]
        .map(f64::from_bits);
        let mut widest = 0;
        for x in trig::tests::inputs(count, 0x5a5a_a5a5_0f0f_f0f0).chain(extremes) {
            let fine = fixed_quotient::<6>(x);
            let coarse = fixed_quotient::<2>(x);
            assert_eq!(coarse.negative, fine.negative, "{x:e}");
            // The coarse value and bound at the fine scale: 256 more
            // fractional bits, and the exponents matched.
            let widen = |a: &[u64; 2]| {
                let mut out = [0; 6];
                out[4] = a[0];
                out[5] = a[1];
                match coarse.exp - fine.exp {
                    0 => out,
                    1 => fixed::shl(&out, 1),
                    -1 => fixed::shr(&out, 1),
                    d => panic!("{x:e}: exponents {d} apart"),
                }
            };
            let value = widen(&coarse.value);
            let err = widen(&coarse.err);
            let diff = if fixed::less(&value, &fine.value) {
                fixed::sub(&fine.value, &value)
            } else {
                fixed::sub(&value, &fine.value)
            };
            assert!(!fixed::less(&err, &diff), "{x:e}");
            widest = widest.max(fixed::highest_bit(&err).unwrap_or(0));
        }
        // Some inputs lie near a zero or a pole: a bound shifted by over 50
        // bits.
        assert!(widest > 256 + 50 + 9, "{widest}");
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for x in trig::tests::inputs(count, 0xfedc_ba98_7654_3210) {
            for (t, err) in fast_values(x).into_iter().flatten() {
                let Some(y) = f64_if_unambiguous(t.hi, t.lo, err) else {
                    continue;
                };
                decided += 1;
                assert_eq!(fixed_value::<2>(x), (y.to_bits(), true), "{x:e}");
                assert_eq!(fixed_value::<6>(x), (y.to_bits(), true), "{x:e}");
            }
        }
        assert!(cfg!(miri) || decided > count / 2, "{decided}");
    }
}
