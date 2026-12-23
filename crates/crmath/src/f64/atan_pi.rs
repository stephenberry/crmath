//! The arctangent divided by pi.
//!
//! `atan_pi(x) = atan(x)/pi`. The fast path of [`super::atan`] gives
//! `atan(|x|)` as a double-double, which is normalized and multiplied by
//! `1/pi` as a double-double; where the rounding test fails, the accurate
//! path multiplies `atan`'s fixed-point value by `1/pi`, at 126 and then 382
//! bits. Tiny arguments, whose results may be subnormal, take the accurate
//! path directly, and from `2^53` on the result is `±1/2` or its neighbour
//! toward zero. See `docs/functions/f64-atan-pi.md`.

use super::atan::{ERR_REL, INF, SIGN, fast_portable, fixed_atan, fixed_err};
use super::tables::atan::INV_PI;
use super::trig::round_within;
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_tables::INV_PI_FIX;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// `2^-960`: below it in magnitude, `atan_pi` goes straight to the accurate
/// path, as the fast path's exact products would leave the normal range.
/// Results are subnormal from about `2^-1020.35` down.
const FAST_MIN: u64 = 0x03f0_0000_0000_0000;

/// `2^53`: from it on, `atan_pi(x)` rounds to `±1/2` or to its neighbour
/// toward zero, `±(1/2 - 2^-54)`.
const LARGE: u64 = 0x4340_0000_0000_0000;

/// `0x1.45f306dc9c883p53`, the `f64` just above `2^55/pi`: from it on,
/// `atan_pi(x)` rounds to `±1/2`, and below it, from `2^53`, to
/// `±(1/2 - 2^-54)`. `1/2 - atan_pi(|x|) = atan(1/|x|)/pi` lies within
/// `1/(3 pi |x|^3) < 2^-160` below `1/(pi |x|)`, which is `2^-55`, the
/// midpoint below `1/2`, at `|x| = 2^55/pi`; the `f64` values on either side
/// lie `2^-52.98` and `2^-53.85` from it, relative, so nothing near decides
/// otherwise. Under `2^-54.65` from `2^53` on, it stays clear of the next
/// midpoint, `1.5 * 2^-54` below `1/2`.
const HALF: u64 = 0x4344_5f30_6dc9_c883;

/// `1/2 - 2^-54`, the `f64` below `1/2`.
const BELOW_HALF: f64 = f64::from_bits(0x3fdf_ffff_ffff_ffff);

/// Returns the arctangent of `x` divided by pi, `atan(x)/pi`, in half-turns
/// in `[-1/2, 1/2]`, correctly rounded.
///
/// [`atan_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±1` | `±1/4` |
/// | `±inf` | `±1/2` |
/// | NaN | `x`, quieted |
///
/// `atan_pi(-x) = -atan_pi(x)`. The result is `±1/2` from
/// `|x| >= 0x1.45f306dc9c883p53` (about `2^53.35`) on, and exact only at 0
/// and `±1`. It is subnormal for `|x|` below about `2^-1020.35`, and zero
/// for the least subnormal.
///
/// # Method
///
/// The fast path of [`atan`](super::atan) gives `atan(|x|)` as a
/// double-double within `2^-65.88`, relative; it is normalized and multiplied
/// by `1/pi` as a double-double, within `2^-103.3` more. If the rounding test
/// fails (about one input in 2^11), `atan`'s accurate path, its arctangent
/// series in fixed point, is multiplied by `1/pi`, at 126 bits and, where
/// that cannot decide, at 382. Below `2^-960` the accurate path runs alone.
/// On AArch64 the fast path uses the hardware's fused multiply-add; elsewhere,
/// and in [`atan_pi_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn atan_pi(x: f64) -> f64 {
    hw_or_portable!(atan_pi_hw(x), atan_pi_const(x))
}

/// Returns the arctangent of `x` divided by pi, `atan(x)/pi`, correctly
/// rounded, as a `const fn`.
///
/// The same function as [`atan_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn atan_pi_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(FAST_MIN) >= LARGE - FAST_MIN {
        return rare(x);
    }
    finish(mul_inv_pi_portable(fast_portable(ax)), x)
}

with_hw! {
    use super::atan::fast_hw;

    /// [`atan_pi_const`] with hardware fused multiply-add in `atan`'s fast
    /// path and in the product by `1/pi`.
    #[inline(always)]
    fn atan_pi_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(FAST_MIN) >= LARGE - FAST_MIN {
            return rare(x);
        }
        finish(mul_inv_pi_hw(fast_hw(ax)), x)
    }

    /// [`mul_inv_pi_portable`] with fused multiply-add: the exact product's
    /// low part, and `hi INV_PI.1` added to `RN(lo INV_PI.0)` with one
    /// rounding. Each step rounds no more than the portable one, so its
    /// bound holds.
    #[inline(always)]
    pub(super) fn mul_inv_pi_hw(v: Dd) -> Dd {
        use crate::common::hw::fma;
        let n = dd::fast_two_sum(v.hi, v.lo);
        let hi = n.hi * INV_PI.0;
        let lo = fma(n.hi, INV_PI.0, -hi);
        let cross = fma(n.hi, INV_PI.1, n.lo * INV_PI.0);
        Dd {
            hi,
            lo: lo + cross,
        }
    }
}

/// `atan_pi(x)` for `|x| < 2^-960` (zeros, and the accurate path), for
/// `|x| >= 2^53`, `±inf` and NaN.
#[cold]
#[inline(never)]
const fn rare(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax == 0 {
        x
    } else if ax < FAST_MIN {
        accurate(x)
    } else if ax <= INF {
        let r = if ax < HALF { BELOW_HALF } else { 0.5 };
        if x.is_sign_negative() { -r } else { r }
    } else {
        quiet_f64(x)
    }
}

/// `v/pi` for a positive double-double `v` with `|v.lo| < v.hi` and
/// `v.hi >= 2^-960` (the fast path's value of `atan(|x|)`, `asin(|x|)` or
/// `acos(x)`), as an unnormalized double-double with `|lo| < 2^-51.8 |hi|`,
/// within `2^-103.3` relative of `(v.hi + v.lo)/pi`.
///
/// `v` is normalized first (FastTwoSum, exact), so that `|n.lo| <= 2^-53 |n.hi|`;
/// then `n.hi INV_PI.0` by TwoProduct, exact, and the cross terms
/// `n.hi INV_PI.1 + n.lo INV_PI.0` rounded, `n.lo INV_PI.1` left out. The
/// products stay normal: `n.hi >= 2^-960`.
#[inline(always)]
pub(super) const fn mul_inv_pi_portable(v: Dd) -> Dd {
    let n = dd::fast_two_sum(v.hi, v.lo);
    let p = dd::two_prod(n.hi, INV_PI.0);
    let cross = n.hi * INV_PI.1 + n.lo * INV_PI.0;
    Dd {
        hi: p.hi,
        lo: p.lo + cross,
    }
}

/// The fast path's value `v` of `atan_pi(|x|)`, with the sign of `x`, if its
/// rounding test passes, and the accurate path's result otherwise.
#[inline(always)]
const fn finish(v: Dd, x: f64) -> f64 {
    let err = ERR_REL * v.hi;
    let (hi, lo) = if x.is_sign_negative() {
        (-v.hi, -v.lo)
    } else {
        (v.hi, v.lo)
    };
    match f64_if_unambiguous(hi, lo, err) {
        Some(result) => result,
        None => accurate(x),
    }
}

/// `atan_pi(x)` for `0 < |x| < 2^53` where the fast path's rounding test
/// failed or `|x| < 2^-960`: from [`fixed_value`] at 126 fractional bits, or
/// at 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64) -> f64 {
    let (bits, decided) = fixed_value::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within 2^-114 relative of
    // a midpoint between two f64 values; at 382 bits the bound is under
    // 2^-369 relative, and the worst cases are far from it.
    f64::from_bits(fixed_value::<6>(x).0)
}

/// `atan_pi(x)` in `N`-limb fixed point, `0 < |x| < 2^53`: the bits of its
/// rounding to `f64`, subnormal results on the subnormal grid, and whether
/// every value within [`fixed_err`] units of it rounds the same way.
const fn fixed_value<const N: usize>(x: f64) -> (u64, bool) {
    let (value, exp) = fixed_atan_pi::<N>(x.to_bits() & !SIGN);
    round_within(
        &value,
        exp,
        x.is_sign_negative(),
        &fixed::add_units(&[0; N], fixed_err::<N>()),
    )
}

/// `atan(|x|)/pi` for `0 < |x| < 2^53`, from the bits `ax` of `|x|`, as
/// `value 2^exp` in `N`-limb fixed point, within [`fixed_err`] units:
/// [`fixed_atan`]'s value, within `E` = [`fixed_err`] units of `atan(|x|)`,
/// times `1/pi` truncated to `N` limbs. Its error shrinks to `E/pi`; the
/// truncated `1/pi`, under one unit low, costs under 2 units against a value
/// below 2; the product's truncation one more: `E/pi + 3 <= E`, as
/// `E >= 18`.
const fn fixed_atan_pi<const N: usize>(ax: u64) -> ([u64; N], i32) {
    let (value, exp) = fixed_atan::<N>(ax);
    (fixed::mul(&value, &fixed::truncate::<N>(&INV_PI_FIX)), exp)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::super::atan::tests::{distance, inputs, next, to_fixed};
    use super::*;
    use crate::common::exact_pow2;

    /// `atan_pi` at run time and as `const fn`.
    const BOTH: [fn(f64) -> f64; 2] = [atan_pi, atan_pi_const];

    fn check(x: f64, want: f64) {
        for f in BOTH {
            let got = f(x);
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "{x:e}: got {got:e} ({:#x}), want {want:e} ({:#x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn special_values() {
        for f in BOTH {
            assert_eq!(
                f(f64::from_bits(0xfff0_0000_0000_0001)).to_bits(),
                0xfff8_0000_0000_0001
            );
            assert_eq!(
                f(f64::from_bits(0x7ff4_0000_0000_0000)).to_bits(),
                0x7ffc_0000_0000_0000
            );
        }
        for (x, want) in [
            (0.0, 0.0),
            (1.0, 0.25),
            (f64::INFINITY, 0.5),
            (f64::MAX, 0.5),
            (f64::from_bits(HALF), 0.5),
            (f64::from_bits(HALF - 1), BELOW_HALF),
            (exact_pow2(53), BELOW_HALF),
            // 2^-1074/pi lies below half the least subnormal.
            (f64::from_bits(1), 0.0),
        ] {
            check(x, want);
            check(-x, -want);
        }
    }

    /// MPFR's results (mpmath at 4000 bits): `[x, atan_pi(x)]`, at both
    /// sides of every threshold and branch, in the subnormal range and at
    /// its boundary, and three of CORE-MATH's worst cases (the two hardest,
    /// `2^-61.0` and `2^-60.7` ulp from a midpoint, and one with a subnormal
    /// result).
    #[test]
    fn known_values() {
        let cases: [[u64; 2]; 25] = [
            [0x03f0_0000_0000_0000, 0x03d4_5f30_6dc9_c883],
            [0x03ef_ffff_ffff_ffff, 0x03d4_5f30_6dc9_c882],
            [0x3e40_0000_0000_0000, 0x3e24_5f30_6dc9_c883],
            [0x3f80_0000_0000_0000, 0x3f64_5f15_4475_10ac],
            [0x3f7f_ffff_ffff_ffff, 0x3f64_5f15_4475_10ab],
            [0x3fa0_0000_0000_0000, 0x3f84_5d7e_1590_4628],
            [0x3f9f_ffff_ffff_ffff, 0x3f84_5d7e_1590_4627],
            [0x3ff0_0000_0000_0001, 0x3fd0_0000_0000_0001],
            [0x3fef_ffff_ffff_ffff, 0x3fcf_ffff_ffff_ffff],
            [0x4080_0000_0000_0000, 0x3fdf_f5d0_68a2_67aa],
            [0x407f_ffff_ffff_ffff, 0x3fdf_f5d0_68a2_67aa],
            [0x433f_ffff_ffff_ffff, 0x3fdf_ffff_ffff_ffff],
            [0x3fb9_9999_9999_999a, 0x3fa0_3e53_b7a0_3528],
            [0x4024_0000_0000_0000, 0x3fdd_f835_890b_f95b],
            [0x3fd5_5555_5555_5555, 0x3fba_37f5_c4c4_19ef],
            [0x0000_0000_0000_0002, 0x0000_0000_0000_0001],
            [0x0000_0000_0000_0003, 0x0000_0000_0000_0001],
            [0x000f_ffff_ffff_ffff, 0x0005_17cc_1b72_7220],
            [0x0010_0000_0000_0000, 0x0005_17cc_1b72_7221],
            [0x0029_2200_0000_0000, 0x0010_0002_f93a_4b0b],
            [0x0019_2200_0000_0000, 0x0008_0001_7c9d_2586],
            [0x0000_0000_0000_0001, 0x0000_0000_0000_0000],
            [0x42ae_1a23_5bab_7461, 0x3fdf_ffff_ffff_fea6],
            [0x4170_d818_bbae_d9fe, 0x3fdf_ffff_eca6_2a42],
            [0x0015_08ec_b38f_52f9, 0x0006_b213_223e_5e69],
        ];
        for [x, want] in cases {
            for sign in [0, SIGN] {
                let x = f64::from_bits(x | sign);
                check(x, f64::from_bits(want | sign));
                // The accurate path on its own: at 382 bits it decides, and
                // at 126 bits it agrees or defers.
                assert_eq!(fixed_value::<6>(x), (want | sign, true), "{x:e}");
                let (bits, decided) = fixed_value::<2>(x);
                assert!(!decided || bits == want | sign, "{x:e}");
            }
        }
    }

    /// Inputs for the tests, positive and negative: those of `atan`'s tests,
    /// from `2^-27` up to `2^53`, and as many below, from `2^-960`.
    fn fast_inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed ^ 0x9e37_79b9_7f4a_7c15;
        inputs(count, seed).chain((0..count / 4).map(move |_| {
            let r = next(&mut seed);
            let ax = FAST_MIN + r % (0x3e40_0000_0000_0000 - FAST_MIN);
            f64::from_bits(ax | (r & SIGN))
        }))
    }

    /// Inputs for the accurate path: [`fast_inputs`], and as many below
    /// `2^-960`, subnormals among them.
    fn all_inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed ^ 0x3c6e_f372_fe94_f82b;
        fast_inputs(count, seed).chain((0..count / 4).map(move |i| {
            let r = next(&mut seed);
            let ax = if i % 2 == 0 {
                1 + r % (FAST_MIN - 1)
            } else {
                1 + r % (1 << 52)
            };
            f64::from_bits(ax | (r & SIGN))
        }))
    }

    /// The fast path's values of `atan_pi(|x|)` for `x`, on each path this
    /// target has.
    fn fast_values(x: f64) -> [Option<Dd>; 2] {
        let ax = x.to_bits() & !SIGN;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(mul_inv_pi_hw(super::super::atan::fast_hw(ax)));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(mul_inv_pi_portable(fast_portable(ax))), hw]
    }

    /// The fast path's values, on each path, lie within the bound handed to
    /// the rounding test, with the test's own margin, measured against the
    /// accurate path's 382-bit values; the largest ratio of error to bound
    /// stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let mut worst: f64 = 0.0;
        for x in fast_inputs(count, 0x0123_4567_89ab_cdef) {
            let (value, exp) = fixed_atan_pi::<6>(x.to_bits() & !SIGN);
            for v in fast_values(x).into_iter().flatten() {
                // Measured at the value's scale, exactly, so that nothing
                // underflows for tiny `x`.
                let scale = exact_pow2(-exp);
                let v = Dd {
                    hi: v.hi * scale,
                    lo: v.lo * scale,
                };
                let err = ERR_REL * v.hi;
                // The reference's error, and the unit `to_fixed` may
                // truncate.
                let error = distance(&to_fixed(v.hi, v.lo, 0), &value, 0)
                    + exact_pow2(-382) * (fixed_err::<6>() + 1) as f64;
                let margin = exact_pow2(-53) * (v.lo.abs() + err);
                assert!(
                    error + margin <= err,
                    "{x:e}: error {error:e}, bound {err:e}"
                );
                assert!(v.lo.abs() <= exact_pow2(-51) * v.hi, "{x:e}");
                worst = worst.max((error + margin) / err);
            }
        }
        assert!(worst < 0.6, "{worst}");
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for x in fast_inputs(count, 0xfedc_ba98_7654_3210) {
            for v in fast_values(x).into_iter().flatten() {
                let (hi, lo) = if x < 0.0 {
                    (-v.hi, -v.lo)
                } else {
                    (v.hi, v.lo)
                };
                if let Some(y) = f64_if_unambiguous(hi, lo, ERR_REL * v.hi) {
                    decided += 1;
                    assert_eq!(fixed_value::<2>(x), (y.to_bits(), true), "{x:e}");
                    assert_eq!(fixed_value::<6>(x), (y.to_bits(), true), "{x:e}");
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }

    /// The accurate path at 126 bits lies within its bound of the value at
    /// 382 bits, itself within a small fraction of a 126-bit unit of the
    /// exact value, in every branch and down to the least subnormal; and the
    /// 126-bit rounding, where it decides, is the 382-bit one.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 8 } else { 50_000 };
        for x in all_inputs(count, 0x5555_aaaa_3333_cccc) {
            let ax = x.to_bits() & !SIGN;
            let (narrow, exp) = fixed_atan_pi::<2>(ax);
            let (wide, wide_exp) = fixed_atan_pi::<6>(ax);
            assert_eq!(exp, wide_exp);
            let wide2 = [wide[4], wide[5]];
            let (lo, hi) = if fixed::less(&narrow, &wide2) {
                (narrow, wide2)
            } else {
                (wide2, narrow)
            };
            assert!(
                !fixed::less(&fixed::add_units(&lo, fixed_err::<2>() - 1), &hi),
                "{x:e}"
            );
            let (bits, decided) = fixed_value::<2>(x);
            let (wide_bits, wide_decided) = fixed_value::<6>(x);
            assert!(wide_decided, "{x:e}");
            assert!(!decided || bits == wide_bits, "{x:e}");
        }
    }
}
