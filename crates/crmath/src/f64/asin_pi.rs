//! The arcsine and arccosine divided by pi.
//!
//! `asin_pi(x) = asin(x)/pi` and `acos_pi(x) = acos(x)/pi`. The fast path of
//! [`super::asin`] gives `P = |x| F(x^2)` or `2 y F(y^2)`, which is
//! normalized and multiplied by `1/pi` as a double-double, then combined with
//! the exact constants `1/2` and 1 in place of `pi/2` and `pi`. Where the
//! rounding test fails, the accurate path forms `m/32 ± s/pi` from `asin`'s
//! fixed-point parts, at 126 and then 382 bits. Tiny arguments of `asin_pi`,
//! whose results may be subnormal, take the accurate path directly. See
//! `docs/functions/f64-asin-acos-pi.md`.

use super::asin::{HALF, combine, fixed_value, large_portable, large_t, small_portable};
use super::atan_pi::mul_inv_pi_portable;
use super::trig::SIGN;
use crate::common::dd::Dd;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// `2^-960`: below it in magnitude, `asin_pi` goes straight to the accurate
/// path, as the fast path's exact products would leave the normal range.
/// Results are subnormal from about `2^-1020.35` (`pi 2^-1022`) down.
const FAST_MIN: u64 = 0x03f0_0000_0000_0000;

/// `2^-54`: below it in magnitude, `acos_pi(x)` rounds to `1/2`.
/// `|asin(x)|/pi` is then under `2^-54 (1 + 2^-100)/pi < 2^-55.6`, inside
/// the midpoints `2^-55` below `1/2` and `2^-54` above.
const ACOS_PI_TINY: u64 = 0x3c90_0000_0000_0000;

/// `1/2` and 1 as double-doubles, for [`combine`].
const HALF_DD: (f64, f64) = (0.5, 0.0);
const ONE_DD: (f64, f64) = (1.0, 0.0);

/// The fast path's error bound relative to `|hi|`: `2^-67`, above the
/// `2^-67.93` of the error analysis in `docs/functions/f64-asin-acos-pi.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 67) << 52);

/// Returns the arcsine of `x` divided by pi, `asin(x)/pi`, in half-turns in
/// `[-1/2, 1/2]`, correctly rounded.
///
/// [`asin_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±1` | `±1/2` |
/// | `\|x\| > 1`, `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `asin_pi(-x) = -asin_pi(x)`, exact only at 0 and `±1`. The result is
/// subnormal for `|x|` below about `2^-1020.35` (`pi 2^-1022`), and zero for
/// the least subnormal.
///
/// # Method
///
/// The fast path of [`asin`](super::asin), `|x| F(x^2)` for `|x| <= 1/2`
/// and `2 y F(y^2)` with `y = sqrt((1 - |x|)/2)` above, multiplied by `1/pi`
/// as a double-double and, above `1/2`, subtracted from `1/2`. If the
/// rounding test fails (about one input in 2^13.4), `asin`'s accurate path
/// gives `m/32 ± s/pi`, at 126 bits and, where that cannot decide, at 382.
/// Below `2^-960` the accurate path runs alone. The hardware paths are
/// `asin`'s: on AArch64, fused multiply-add and square root; on x86 and
/// x86-64, and on WebAssembly with `simd128`, only the square root, which
/// returns the portable square root's bits; elsewhere, and in
/// [`asin_pi_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn asin_pi(x: f64) -> f64 {
    hw_or_portable!(
        family_hw::<false>(x),
        family_sqrt_hw::<false>(x),
        family_portable::<false>(x),
    )
}

/// Returns the arcsine of `x` divided by pi, `asin(x)/pi`, correctly
/// rounded, as a `const fn`.
///
/// The same function as [`asin_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn asin_pi_const(x: f64) -> f64 {
    family_portable::<false>(x)
}

/// Returns the arccosine of `x` divided by pi, `acos(x)/pi`, in half-turns
/// in `[0, 1]`, correctly rounded.
///
/// [`acos_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `1` | `+0` |
/// | `-1` | `1` |
/// | `±0` | `1/2` |
/// | `\|x\| > 1`, `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `acos_pi(-x) = 1 - acos_pi(x)`. The result is `1/2` for `|x| < 2^-54`,
/// and exact only at 0 and `±1`.
///
/// # Method
///
/// As for [`asin_pi`]: `1/2 ∓ |x| F(x^2)/pi` for `|x| <= 1/2`, and above,
/// `2 y F(y^2)/pi` for positive `x` and `1 - 2 y F(y^2)/pi` for negative.
#[must_use]
#[inline]
pub fn acos_pi(x: f64) -> f64 {
    hw_or_portable!(
        family_hw::<true>(x),
        family_sqrt_hw::<true>(x),
        family_portable::<true>(x),
    )
}

/// Returns the arccosine of `x` divided by pi, `acos(x)/pi`, correctly
/// rounded, as a `const fn`.
///
/// The same function as [`acos_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn acos_pi_const(x: f64) -> f64 {
    family_portable::<true>(x)
}

/// Whether `x`, with bits `ax` for `|x|`, takes [`rare`]: `|x|` below
/// [`FAST_MIN`] for `asin_pi` or [`ACOS_PI_TINY`] for `acos_pi`, from 1 on,
/// or NaN.
#[inline(always)]
const fn is_rare(ax: u64, acos: bool) -> bool {
    let tiny = if acos { ACOS_PI_TINY } else { FAST_MIN };
    ax.wrapping_sub(tiny) >= ONE.wrapping_sub(tiny)
}

/// `asin_pi(x)` (`ACOS` false) or `acos_pi(x)` in binary64 and integer
/// arithmetic.
#[inline(always)]
const fn family_portable<const ACOS: bool>(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if is_rare(ax, ACOS) {
        return rare(x, ACOS);
    }
    let a = f64::from_bits(ax);
    let large = ax > HALF;
    let p = if large {
        let t = large_t(a);
        large_portable(t, sqrt_f64(t))
    } else {
        small_portable(a)
    };
    let q = mul_inv_pi_portable(p);
    finish(
        combine(q, large, x.is_sign_negative(), ACOS, HALF_DD, ONE_DD),
        x,
        ACOS,
    )
}

with_sqrt_hw! {
    /// [`family_portable`] with the hardware square root, which returns the
    /// same bits as [`sqrt_f64`]: every other operation is the portable
    /// path's, in the same order, so the result is the same for every input.
    #[inline(always)]
    fn family_sqrt_hw<const ACOS: bool>(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if is_rare(ax, ACOS) {
            return rare(x, ACOS);
        }
        let a = f64::from_bits(ax);
        let large = ax > HALF;
        let p = if large {
            let t = large_t(a);
            large_portable(t, crate::common::hw::sqrt(t))
        } else {
            small_portable(a)
        };
        let q = mul_inv_pi_portable(p);
        finish(
            combine(q, large, x.is_sign_negative(), ACOS, HALF_DD, ONE_DD),
            x,
            ACOS,
        )
    }
}

with_hw! {
    use super::asin::{large_hw, small_hw};
    use super::atan_pi::mul_inv_pi_hw;

    /// [`family_portable`] with hardware fused multiply-add and square root,
    /// in `asin`'s fast path and in the product by `1/pi`.
    #[inline(always)]
    fn family_hw<const ACOS: bool>(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if is_rare(ax, ACOS) {
            return rare(x, ACOS);
        }
        let a = f64::from_bits(ax);
        let large = ax > HALF;
        let p = if large {
            let t = large_t(a);
            large_hw(t, crate::common::hw::sqrt(t))
        } else {
            small_hw(a)
        };
        let q = mul_inv_pi_hw(p);
        finish(
            combine(q, large, x.is_sign_negative(), ACOS, HALF_DD, ONE_DD),
            x,
            ACOS,
        )
    }
}

/// The fast path's value `v` if its rounding test passes, and the accurate
/// path's result otherwise.
#[inline(always)]
const fn finish(v: Dd, x: f64, acos: bool) -> f64 {
    let err = ERR_REL * v.hi.abs();
    match f64_if_unambiguous(v.hi, v.lo, err) {
        Some(result) => result,
        None => accurate(x, acos),
    }
}

/// `asin_pi(x)` for `|x| < 2^-960` (zeros, and the accurate path),
/// `acos_pi(x)` for `|x| < 2^-54`, both from `|x| = 1` on, and for NaN.
#[cold]
#[inline(never)]
const fn rare(x: f64, acos: bool) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax < ONE {
        if acos {
            0.5
        } else if ax == 0 {
            x
        } else {
            accurate(x, false)
        }
    } else if ax == ONE {
        match (acos, x.is_sign_negative()) {
            (false, false) => 0.5,
            (false, true) => -0.5,
            (true, false) => 0.0,
            (true, true) => 1.0,
        }
    } else if x.is_nan() {
        quiet_f64(x)
    } else {
        F64_DOMAIN_NAN
    }
}

/// `asin_pi(x)` or `acos_pi(x)` where the fast path's rounding test failed
/// or `0 < |x| < 2^-960`: from `asin`'s [`fixed_value`] divided by `pi`, at
/// 126 fractional bits, or at 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64, acos: bool) -> f64 {
    let (bits, decided) = fixed_value::<2>(x, acos, true);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within 2^-114 relative of
    // a midpoint between two f64 values; at 382 bits the bound is under
    // 2^-369 relative, and the worst cases are far from it.
    f64::from_bits(fixed_value::<6>(x, acos, true).0)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::super::asin::{fixed_result, tests::inputs};
    use super::super::atan::tests::{distance, next, to_fixed};
    use super::*;
    use crate::common::exact_pow2;

    /// `asin_pi` and `acos_pi`, at run time and as `const fn`.
    const ASIN: [fn(f64) -> f64; 2] = [asin_pi, asin_pi_const];
    const ACOS: [fn(f64) -> f64; 2] = [acos_pi, acos_pi_const];

    fn check(fs: [fn(f64) -> f64; 2], x: f64, want: f64) {
        for f in fs {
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
        let domain = f64::from_bits(0x7ff8_0000_0000_0000);
        for fs in [ASIN, ACOS] {
            for f in fs {
                assert_eq!(
                    f(f64::from_bits(0xfff0_0000_0000_0001)).to_bits(),
                    0xfff8_0000_0000_0001
                );
                assert_eq!(
                    f(f64::from_bits(0x7ff4_0000_0000_0000)).to_bits(),
                    0x7ffc_0000_0000_0000
                );
                for x in [
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    2.0,
                    -1.0 - f64::EPSILON,
                    f64::MAX,
                ] {
                    assert_eq!(f(x).to_bits(), domain.to_bits(), "{x:e}");
                }
            }
        }
        check(ASIN, 0.0, 0.0);
        check(ASIN, -0.0, -0.0);
        check(ASIN, 1.0, 0.5);
        check(ASIN, -1.0, -0.5);
        check(ACOS, 1.0, 0.0);
        check(ACOS, -1.0, 1.0);
        for x in [0.0, f64::from_bits(1), f64::from_bits(ACOS_PI_TINY - 1)] {
            check(ACOS, x, 0.5);
            check(ACOS, -x, 0.5);
        }
    }

    /// MPFR's results (mpmath at 4000 bits): `[x, asin_pi(x), acos_pi(x),
    /// acos_pi(-x)]`, at both sides of the thresholds `2^-54`, `2^-960` and
    /// `1/2`, of the first, middle and last of the accurate path's splits,
    /// next to 1, at subnormal results and the boundary of the normal range,
    /// and at the hardest of CORE-MATH's worst cases.
    #[test]
    fn known_values() {
        let cases: [[u64; 4]; 28] = [
            [
                0x3c90_0000_0000_0000,
                0x3c74_5f30_6dc9_c883,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x3c8f_ffff_ffff_ffff,
                0x3c74_5f30_6dc9_c882,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x03f0_0000_0000_0000,
                0x03d4_5f30_6dc9_c883,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x03ef_ffff_ffff_ffff,
                0x03d4_5f30_6dc9_c882,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x3fe0_0000_0000_0000,
                0x3fc5_5555_5555_5555,
                0x3fd5_5555_5555_5555,
                0x3fe5_5555_5555_5555,
            ],
            [
                0x3fe0_0000_0000_0001,
                0x3fc5_5555_5555_5557,
                0x3fd5_5555_5555_5555,
                0x3fe5_5555_5555_5556,
            ],
            [
                0x3fdf_ffff_ffff_ffff,
                0x3fc5_5555_5555_5555,
                0x3fd5_5555_5555_5556,
                0x3fe5_5555_5555_5555,
            ],
            [
                0x3fef_ffff_ffff_ffff,
                0x3fdf_ffff_fae8_33e5,
                0x3e34_5f30_6dc9_c883,
                0x3fef_ffff_fd74_19f2,
            ],
            [
                0x3fef_ffff_ffff_fffe,
                0x3fdf_ffff_f8cc_26f6,
                0x3e3c_cf64_29be_6621,
                0x3fef_ffff_fc66_137b,
            ],
            [
                0x3fb9_9999_9999_999a,
                0x3fa0_5322_eb66_7bed,
                0x3fdd_f59b_a293_3082,
                0x3fe1_0532_2eb6_67bf,
            ],
            [
                0x3fd5_5555_5555_5555,
                0x3fbb_b141_4d52_f82d,
                0x3fd9_13af_acab_41f5,
                0x3fe3_7628_29aa_5f06,
            ],
            [
                0x3fe6_a09e_667f_3bcd,
                0x3fd0_0000_0000_0000,
                0x3fcf_ffff_ffff_ffff,
                0x3fe8_0000_0000_0000,
            ],
            [
                0x3fa9_1f65_f10d_d814,
                0x3f90_0000_0000_0000,
                0x3fdf_0000_0000_0000,
                0x3fe0_8000_0000_0000,
            ],
            [
                0x3fa9_1f65_f10d_d813,
                0x3f8f_ffff_ffff_ffff,
                0x3fdf_0000_0000_0000,
                0x3fe0_8000_0000_0000,
            ],
            [
                0x3fe5_7d69_348c_eca0,
                0x3fce_0000_0000_0001,
                0x3fd1_0000_0000_0000,
                0x3fe7_8000_0000_0000,
            ],
            [
                0x3fe5_7d69_348c_ec9f,
                0x3fcd_ffff_ffff_ffff,
                0x3fd1_0000_0000_0001,
                0x3fe7_8000_0000_0000,
            ],
            [
                0x3fef_f621_e379_6d7e,
                0x3fdf_0000_0000_0001,
                0x3f8f_ffff_ffff_ffd2,
                0x3fef_8000_0000_0001,
            ],
            [
                0x3fef_f621_e379_6d7d,
                0x3fde_ffff_ffff_fff4,
                0x3f90_0000_0000_00b9,
                0x3fef_7fff_ffff_fffa,
            ],
            [
                0x3fa0_0000_0000_0000,
                0x3f84_6009_d2ee_e445,
                0x3fdf_5cff_b168_88de,
                0x3fe0_5180_274b_bb91,
            ],
            [
                0x3e50_0000_0000_0000,
                0x3e34_5f30_6dc9_c883,
                0x3fdf_ffff_fae8_33e5,
                0x3fe0_0000_028b_e60e,
            ],
            [
                0x0000_0000_0000_0001,
                0x0000_0000_0000_0000,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x000f_ffff_ffff_ffff,
                0x0005_17cc_1b72_7220,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x0010_0000_0000_0000,
                0x0005_17cc_1b72_7221,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x0029_21fb_5444_2d17,
                0x000f_ffff_ffff_ffff,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x0029_21fb_5444_2d18,
                0x0010_0000_0000_0000,
                0x3fe0_0000_0000_0000,
                0x3fe0_0000_0000_0000,
            ],
            [
                0x3e27_7185_43a5_606a,
                0x3e0d_d95f_913d_2d23,
                0x3fdf_ffff_ff11_3503,
                0x3fe0_0000_0077_657e,
            ],
            [
                0x3ce6_c6cb_c45d_c8de,
                0x3ccd_0000_0000_0000,
                0x3fdf_ffff_ffff_fff1,
                0x3fe0_0000_0000_0007,
            ],
            [
                0x3f44_ba8a_6aa7_d40f,
                0x3f2a_647f_768e_bc00,
                0x3fdf_fcb3_7011_2e29,
                0x3fe0_01a6_47f7_68ec,
            ],
        ];
        for [x, s, c, c_neg] in cases {
            for (x, s, c) in [(x, s, c), (x | SIGN, s | SIGN, c_neg)] {
                let x = f64::from_bits(x);
                check(ASIN, x, f64::from_bits(s));
                check(ACOS, x, f64::from_bits(c));
                // The accurate path on its own: at 382 bits it decides, and
                // at 126 bits it agrees or defers.
                for (acos, want, tiny) in [(false, s, 1), (true, c, ACOS_PI_TINY)] {
                    if x.to_bits() & !SIGN >= tiny {
                        assert_eq!(fixed_value::<6>(x, acos, true), (want, true), "{x:e}");
                        let (bits, decided) = fixed_value::<2>(x, acos, true);
                        assert!(!decided || bits == want, "{x:e}");
                    }
                }
            }
        }
    }

    /// Inputs for the tests, positive and negative: those of `asin`'s tests,
    /// in `[2^-55, 1)`, and one in six uniform over the bit patterns from
    /// `2^-960` to `2^-55`.
    fn all_inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed2 = seed ^ 0x9e37_79b9_7f4a_7c15;
        inputs(count, seed).enumerate().map(move |(i, x)| {
            if i % 6 == 5 {
                let r = next(&mut seed2);
                let ax = FAST_MIN + r % (0x3c80_0000_0000_0000 - FAST_MIN);
                f64::from_bits(ax | (r & SIGN))
            } else {
                x
            }
        })
    }

    /// The fast path's values of `asin_pi(x)` and `acos_pi(x)`, on each path
    /// this target has.
    fn fast_values(x: f64, acos: bool) -> [Option<Dd>; 2] {
        let a = x.abs();
        let large = a > 0.5;
        let negative = x.is_sign_negative();
        let portable = if large {
            large_portable(large_t(a), sqrt_f64(large_t(a)))
        } else {
            small_portable(a)
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = {
            use super::super::asin::{large_hw, small_hw};
            use super::super::atan_pi::mul_inv_pi_hw;
            let p = if large {
                large_hw(large_t(a), crate::common::hw::sqrt(large_t(a)))
            } else {
                small_hw(a)
            };
            Some(combine(
                mul_inv_pi_hw(p),
                large,
                negative,
                acos,
                HALF_DD,
                ONE_DD,
            ))
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [
            Some(combine(
                mul_inv_pi_portable(portable),
                large,
                negative,
                acos,
                HALF_DD,
                ONE_DD,
            )),
            hw,
        ]
    }

    /// Whether the fast path handles `x` for `acos_pi` (`acos`) or
    /// `asin_pi`.
    fn takes_fast_path(x: f64, acos: bool) -> bool {
        !is_rare(x.to_bits() & !SIGN, acos)
    }

    /// The fast path's values, on each path and for both functions, lie
    /// within the bound handed to the rounding test, with the test's own
    /// margin, measured against the accurate path's 382-bit values; the
    /// largest ratio of error to bound stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 240_000 };
        let mut worst: f64 = 0.0;
        for x in all_inputs(count, 0x0123_4567_89ab_cdef) {
            for acos in [false, true] {
                if !takes_fast_path(x, acos) {
                    continue;
                }
                let (value, exp) = fixed_result::<6>(x, acos, true);
                for v in fast_values(x, acos).into_iter().flatten() {
                    // Measured on the magnitude, at the value's scale.
                    let scale = exact_pow2(-exp);
                    let (hi, lo) = if v.hi < 0.0 {
                        (-v.hi, -v.lo)
                    } else {
                        (v.hi, v.lo)
                    };
                    let (hi, lo) = (hi * scale, lo * scale);
                    let err = ERR_REL * hi;
                    let error = distance(&to_fixed(hi, lo, 0), &value, 0)
                        + exact_pow2(-382) * (super::super::asin::fixed_err::<6>() + 1) as f64;
                    let margin = exact_pow2(-53) * (lo.abs() + err);
                    assert!(
                        error + margin <= err,
                        "{x:e} {acos}: error {error:e}, bound {err:e}"
                    );
                    worst = worst.max((error + margin) / err);
                }
            }
        }
        assert!(worst < 0.2, "{worst}");
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 24_000 };
        let mut decided = 0;
        for x in all_inputs(count, 0xfedc_ba98_7654_3210) {
            for acos in [false, true] {
                if !takes_fast_path(x, acos) {
                    continue;
                }
                for v in fast_values(x, acos).into_iter().flatten() {
                    if let Some(y) = f64_if_unambiguous(v.hi, v.lo, ERR_REL * v.hi.abs()) {
                        decided += 1;
                        assert_eq!(
                            fixed_value::<2>(x, acos, true),
                            (y.to_bits(), true),
                            "{x:e}"
                        );
                        assert_eq!(
                            fixed_value::<6>(x, acos, true),
                            (y.to_bits(), true),
                            "{x:e}"
                        );
                    }
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }
}
