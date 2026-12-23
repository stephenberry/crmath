//! The arctangent.
//!
//! For `2^-7 <= |x| < 2^9`, `atan(|x|) = atan(a) + atan(h)`, with `a` the
//! centre of the cell of `|x|` (its exponent and four leading fraction bits),
//! `atan(a)` from a table, and `h = (|x| - a)/(1 + |x| a)` as a
//! double-double, `|h| < 2^-6`. Below `2^-7`, `h = |x|`; from `2^9` on,
//! `atan(|x|) = pi/2 - atan(h)` with `h = 1/|x|`. In every case
//! `atan(h) = h + h^3 Q(h^2)`. Where the rounding test fails, the accurate
//! path sums the arctangent series in fixed point from an exact rational
//! argument, at 126 and then 382 bits. See `docs/functions/f64-atan.md`.

use super::tables::atan::{ATAN_POLY, ATAN_T, HALF_PI};
use super::trig::round_within;
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::{atan_series, atan_series_err};
use crate::common::fixed_tables::{ATAN_FIX, HALF_PI_FIX};
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
pub(super) const SIGN: u64 = 1 << 63;

/// The bits of `+inf`.
pub(super) const INF: u64 = 0x7ff0_0000_0000_0000;

/// The fraction field.
const FRAC: u64 = (1 << 52) - 1;

/// `2^-27`: below it in magnitude, `atan(x)` rounds to `x`. `x - atan(x)` is
/// under `|x|^3/3 < 2^-55.58 |x|`, and the midpoint between `x` and its
/// neighbour toward zero lies at least `2^-54 |x|` away.
const TINY: u64 = 0x3e40_0000_0000_0000;

/// `2^-7`: from it on, `|x|` has a cell and an anchor; below it, `h = |x|`.
pub(super) const CELLS: u64 = 0x3f80_0000_0000_0000;

/// `2^9`: from it on, `atan(|x|) = pi/2 - atan(1/|x|)`.
const RECIPROCAL: u64 = 0x4080_0000_0000_0000;

/// `2^53`: from it on, `atan(x)` rounds to `±RN(pi/2)`. `pi/2 - atan(|x|)`
/// is under `1/|x| <= 2^-53`, `RN(pi/2)` lies `2^-53.86` below `pi/2`, and
/// the midpoints on either side of it `2^-53` away.
const HALF_PI_ROUNDED: u64 = 0x4340_0000_0000_0000;

/// `2^-5`: below it, the accurate path works in fixed point scaled to `|x|`.
const SCALED: u64 = 0x3fa0_0000_0000_0000;

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// The fast path's error bound relative to `|hi|`: `2^-65`, above the
/// `2^-65.88` of the error analysis in `docs/functions/f64-atan.md`.
pub(super) const ERR_REL: f64 = f64::from_bits((1023 - 65) << 52);

/// Returns the arctangent of `x`, in radians in `[-pi/2, pi/2]`, correctly
/// rounded.
///
/// Replaces [`f64::atan`](https://doc.rust-lang.org/std/primitive.f64.html#method.atan).
/// [`atan_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±inf` | `±pi/2`, rounded |
/// | NaN | `x`, quieted |
///
/// `atan(-x) = -atan(x)`. The result is `x` itself for `|x| < 2^-27`,
/// `±RN(pi/2)` for `|x| >= 2^53`, and exact only at zero.
///
/// # Method
///
/// `atan(|x|) = atan(a) + atan(h)`, with the anchor `a` the centre of the
/// cell of `|x|` (its exponent and four leading fraction bits), from a table
/// of 256 values, and `h = (|x| - a)/(1 + |x| a)`, `|h| < 2^-6`, as a
/// double-double. Below `2^-7`, `h = |x|`; from `2^9` on,
/// `atan(|x|) = pi/2 - atan(1/|x|)`. `atan(h)` is `h` plus a polynomial in
/// `h`. If the rounding test fails (about one input in 2^11), the arctangent
/// series is summed in 126-bit fixed point from an exact rational argument,
/// and in 382-bit fixed point where that cannot decide. On AArch64 the fast
/// path uses the hardware's fused multiply-add; elsewhere, and in
/// [`atan_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn atan(x: f64) -> f64 {
    hw_or_portable!(atan_hw(x), atan_const(x))
}

/// Returns the arctangent of `x`, in radians, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`atan`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn atan_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(TINY) >= HALF_PI_ROUNDED - TINY {
        return rare(x);
    }
    finish(fast_portable(ax), x)
}

with_hw! {
    /// [`atan_const`] with hardware fused multiply-add in the products, the
    /// remainder of the division and the polynomial.
    #[inline(always)]
    fn atan_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(TINY) >= HALF_PI_ROUNDED - TINY {
            return rare(x);
        }
        finish(fast_hw(ax), x)
    }
}

/// `atan(x)` for `|x| < 2^-27`, `|x| >= 2^53`, `±inf` and NaN.
#[cold]
#[inline(never)]
const fn rare(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax < TINY {
        x
    } else if ax <= INF {
        if x.is_sign_negative() {
            -HALF_PI.0
        } else {
            HALF_PI.0
        }
    } else {
        quiet_f64(x)
    }
}

/// The index of the cell of `|x|` with bits `ax` in [`ATAN_T`], and its
/// anchor: `|x|` with its exponent and four leading fraction bits, and the
/// fifth set, the centre of the cell. For `2^-7 <= |x| < 2^9` the index is
/// below 256, and the mask only keeps it in range for the compiler.
#[inline(always)]
pub(super) const fn cell(ax: u64) -> (usize, f64) {
    let i = ((ax >> 48).wrapping_sub(CELLS >> 48) & 255) as usize;
    let a = f64::from_bits((ax & !((1 << 48) - 1)) | (1 << 47));
    (i, a)
}

/// `atan(|x|)` from `h` (`th + tl`, within `2^-101.5 |h|`) and its
/// correction `corr ~ th^3 Q(th^2)`: `base + atan(h)` with `base` the
/// double-double `(bh, bl)`, `|bh| >= |th|`, as an unnormalized
/// double-double whose `lo` holds every small term.
#[inline(always)]
pub(super) const fn sum(bh: f64, bl: f64, th: f64, tl: f64, corr: f64) -> Dd {
    let s = dd::fast_two_sum(bh, th);
    Dd {
        hi: s.hi,
        lo: ((bl + tl) + s.lo) + corr,
    }
}

/// The fast path's value of `atan(|x|)` for `2^-27 <= |x| < 2^53`, from the
/// bits `ax` of `|x|`, as an unnormalized double-double within `2^-65.88` of
/// it, relative, with the rounding test's margin. The bound holds below
/// `2^-27` too, down to `2^-960`, where `atan_pi` uses it: the correction
/// only shrinks, and its underflow costs under `2^-115 |x|`.
#[inline(always)]
pub(super) const fn fast_portable(ax: u64) -> Dd {
    let x = f64::from_bits(ax);
    if ax < CELLS {
        return Dd {
            hi: x,
            lo: correction_portable(x),
        };
    }
    if ax >= RECIPROCAL {
        // h = 1/x: th = RN(1/x), and 1 - th x is exact, the remainder of a
        // correctly rounded division (TwoProduct and Sterbenz's lemma).
        let th = 1.0 / x;
        let p = dd::two_prod(th, x);
        let rem = (1.0 - p.hi) - p.lo;
        let tl = rem * th;
        return sum(HALF_PI.0, HALF_PI.1, -th, -tl, -correction_portable(th));
    }
    let (i, a) = cell(ax);
    // x - a is exact: both lie in one binade, at most 2^-5 apart relative.
    let n = x - a;
    // d = 1 + x a = dh + dl, from TwoProduct and TwoSum, dl rounded once.
    let p = dd::two_prod(x, a);
    let d = dd::two_sum(1.0, p.hi);
    let dl = d.lo + p.lo;
    // h = n/d = th + tl: th = RN(n/dh), its remainder exact, and the
    // correction for the remainder and for dl multiplied by RN(1/dh),
    // computed alongside th.
    let th = n / d.hi;
    let inv = 1.0 / d.hi;
    let q = dd::two_prod(th, d.hi);
    let rem = (n - q.hi) - q.lo;
    let tl = (rem - th * dl) * inv;
    let (bh, bl) = ATAN_T[i];
    sum(bh, bl, th, tl, correction_portable(th))
}

/// `h^3 Q(h^2)` for `|h| <= 2^-6`, within `2^-50.68` of it, relative.
#[inline(always)]
pub(super) const fn correction_portable(h: f64) -> f64 {
    let z = h * h;
    let c = &ATAN_POLY;
    let q = (c[0] + c[1] * z) + (c[2] + c[3] * z) * (z * z);
    (h * z) * q
}

with_hw! {
    /// [`fast_portable`] with fused multiply-add for the products, the
    /// remainders and the correction. Each step rounds no more than the
    /// portable one, so its bound holds.
    #[inline(always)]
    pub(super) fn fast_hw(ax: u64) -> Dd {
        use crate::common::hw::fma;
        let x = f64::from_bits(ax);
        if ax < CELLS {
            return Dd {
                hi: x,
                lo: correction_hw(x),
            };
        }
        if ax >= RECIPROCAL {
            let th = 1.0 / x;
            let tl = fma(-th, x, 1.0) * th;
            return sum(HALF_PI.0, HALF_PI.1, -th, -tl, -correction_hw(th));
        }
        let (i, a) = cell(ax);
        let n = x - a;
        let ph = x * a;
        let d = dd::two_sum(1.0, ph);
        let dl = d.lo + fma(x, a, -ph);
        let th = n / d.hi;
        let inv = 1.0 / d.hi;
        let tl = fma(-th, dl, fma(-th, d.hi, n)) * inv;
        let (bh, bl) = ATAN_T[i];
        sum(bh, bl, th, tl, correction_hw(th))
    }

    /// [`correction_portable`] with fused multiply-add.
    #[inline(always)]
    pub(super) fn correction_hw(h: f64) -> f64 {
        use crate::common::hw::fma;
        let z = h * h;
        let c = &ATAN_POLY;
        let q = fma(fma(c[3], z, c[2]), z * z, fma(c[1], z, c[0]));
        (h * z) * q
    }
}

/// The fast path's value `v` of `atan(|x|)`, with the sign of `x`, if its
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

/// The arctangent of `x`, `2^-27 <= |x| < 2^53`, where the fast path's
/// rounding test failed: from [`fixed_value`] at 126 fractional bits, or at
/// 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64) -> f64 {
    let (bits, decided) = fixed_value::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within 2^-116 relative of
    // a midpoint between two f64 values; at 382 bits the bound is under
    // 2^-372 relative, and the worst cases are far from it.
    f64::from_bits(fixed_value::<6>(x).0)
}

/// The bound of [`fixed_atan`]'s error, in units of `2^-F` at its scale:
/// [`atan_series_err`] plus 7, above the series' error plus `6.1` of the
/// error analysis in `docs/functions/f64-atan.md`.
pub(super) const fn fixed_err<const N: usize>() -> u64 {
    atan_series_err::<N>().wrapping_add(7)
}

/// The arctangent of `x` in `N`-limb fixed point, `2^-27 <= |x| < 2^53`: the
/// bits of its rounding to `f64`, and whether every value within
/// [`fixed_err`] units of it rounds the same way.
const fn fixed_value<const N: usize>(x: f64) -> (u64, bool) {
    let (value, exp) = fixed_atan::<N>(x.to_bits() & !SIGN);
    round_within(
        &value,
        exp,
        x.is_sign_negative(),
        &fixed::add_units(&[0; N], fixed_err::<N>()),
    )
}

/// `atan(|x|)` for `0 < |x| < 2^53`, from the bits `ax` of `|x|`, as
/// `value 2^exp` in `N`-limb fixed point, within [`fixed_err`] units. `atan`
/// uses it from `2^-27` on, `atan_pi` below that too, subnormals included.
///
/// With `|x| = A 2^-s`, `A` the 53-bit significand (normalized for a
/// subnormal `x`):
///
/// - Below `2^-5`, `|x| = X 2^-s'` with `X = A 2^-53` in `[1/2, 1)`, exact,
///   and `s' = s - 53 >= 5`: the value is `X S(X^2 2^-2s')`, at the scale
///   `2^-s'`, from [`atan_series`].
/// - Up to 1, `atan(|x|) = atan(k/16) + atan(t)` with `k = round(16 |x|)`
///   and `t = (16 A - k 2^s)/(16 2^s + k A)`, an exact ratio of integers
///   below `2^62`, `|t| <= 2^-5`.
/// - Above 1, `atan(|x|) = pi/2 - atan(k/16) - atan(t)` with
///   `k = round(16/|x|)` (from the rounded quotient, so within `1/2` and a
///   little) and `t = (16 2^s - k A)/(16 A + k 2^s)`, `|t| <= 2^-5 (1 + 2^-48)`.
pub(super) const fn fixed_atan<const N: usize>(ax: u64) -> ([u64; N], i32) {
    if ax < SCALED {
        // |x| = sig 2^-s with sig in [2^52, 2^53): s from 57 (below 2^-5)
        // up to 1126 (at the least subnormal).
        let (sig, s) = if ax >> 52 == 0 {
            let lz = ax.leading_zeros().wrapping_sub(11);
            (ax << lz, 1074_u32.wrapping_add(lz))
        } else {
            #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
            let field = (ax >> 52) as u32;
            ((ax & FRAC) | (1 << 52), 1075_u32.wrapping_sub(field))
        };
        // X = sig 2^-53, placed at the top of the fraction.
        #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 53")]
        let shift = (fixed::frac_bits::<N>() as u32).wrapping_sub(53);
        let mut low = [0; N];
        low[0] = sig;
        let big_x = fixed::shl(&low, shift);
        // s' = s - 53 in 5..=1073; w is 0 once 2 s' reaches 64 N.
        let s_x = s.wrapping_sub(53);
        let w = fixed::shr(&fixed::mul(&big_x, &big_x), s_x.wrapping_mul(2));
        let value = fixed::mul(&big_x, &atan_series(&w));
        #[allow(clippy::cast_possible_wrap, reason = "s' <= 1073")]
        return (value, (s_x as i32).wrapping_neg());
    }
    let Rational {
        num,
        den,
        k,
        t_negative,
        above_one,
    } = rational(ax);
    let t = fixed::ratio::<N>(num, den);
    let at = fixed::mul(&t, &atan_series(&fixed::mul(&t, &t)));
    // k <= 16 in both branches; the clamp only keeps the index in range for
    // the compiler.
    let k = if k > 16 { 16 } else { k as usize };
    let base = fixed::truncate::<N>(&ATAN_FIX[k]);
    // atan(k/16) + atan(t) for the argument up to 1, or for 1/|x| above:
    // with k >= 1 below 1 and atan(1/16) > 2^-4, the difference is positive.
    let angle = if t_negative {
        fixed::sub(&base, &at)
    } else {
        fixed::add(&base, &at)
    };
    let value = if above_one {
        fixed::sub(&fixed::truncate::<N>(&HALF_PI_FIX), &angle)
    } else {
        angle
    };
    (value, 0)
}

/// The reduced argument of [`fixed_atan`] from `2^-5` up: `atan(|x|)` is
/// `atan(k/16) ± atan(t)` up to 1, and `pi/2` minus that above, with
/// `|t| = num/den`.
struct Rational {
    num: u64,
    den: u64,
    k: u64,
    t_negative: bool,
    above_one: bool,
}

/// The [`Rational`] for the bits `ax` of `|x|`, `2^-5 <= |x| < 2^53`, as
/// in [`fixed_atan`]: `|t| <= 2^-5 (1 + 2^-48)`.
const fn rational(ax: u64) -> Rational {
    let sig = (ax & FRAC) | (1 << 52);
    let s = 1075_u64.wrapping_sub(ax >> 52);
    let (num, den, k, t_negative, above_one) = if ax <= ONE {
        // s in 52..=57; floor(32 |x|) = sig >> (s - 5), and round(16 |x|),
        // ties up, from it.
        let k = ((sig >> s.wrapping_sub(5)).wrapping_add(1)) >> 1;
        let a = sig.wrapping_mul(16);
        let c = k.wrapping_mul(1 << s);
        let den = (1_u64 << s.wrapping_add(4)).wrapping_add(k.wrapping_mul(sig));
        if a >= c {
            (a.wrapping_sub(c), den, k, false, false)
        } else {
            (c.wrapping_sub(a), den, k, true, false)
        }
    } else {
        // s in 0..=52; 16/|x| < 16 rounds to at most 16.
        let q = 16.0 / f64::from_bits(ax);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "0 <= q < 16"
        )]
        let k = (q + 0.5) as u64;
        let a = 1_u64 << s.wrapping_add(4);
        let c = k.wrapping_mul(sig);
        let den = sig.wrapping_mul(16).wrapping_add(k << s);
        if a >= c {
            (a.wrapping_sub(c), den, k, false, true)
        } else {
            (c.wrapping_sub(a), den, k, true, true)
        }
    };
    Rational {
        num,
        den,
        k,
        t_negative,
        above_one,
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
pub(super) mod tests {
    use super::*;
    use crate::common::exact_pow2;

    pub(in crate::f64) fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// `atan` at run time and as `const fn`.
    const BOTH: [fn(f64) -> f64; 2] = [atan, atan_const];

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
        let half_pi = f64::from_bits(0x3ff9_21fb_5444_2d18);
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
            (f64::from_bits(1), f64::from_bits(1)),
            (f64::MIN_POSITIVE, f64::MIN_POSITIVE),
            (f64::from_bits(TINY - 1), f64::from_bits(TINY - 1)),
            (f64::INFINITY, half_pi),
            (f64::MAX, half_pi),
            (exact_pow2(53), half_pi),
        ] {
            check(x, want);
            check(-x, -want);
        }
    }

    /// MPFR's results (mpmath at 4000 bits): `[x, atan(x)]`, at both sides
    /// of every threshold and branch, at `1.25 * 2^52`, below the threshold
    /// of `RN(pi/2)` (about `2^52.37`), and three of CORE-MATH's worst cases.
    #[test]
    fn known_values() {
        let cases: [[u64; 2]; 21] = [
            [0x3e40_0000_0000_0000, 0x3e40_0000_0000_0000],
            [0x3f80_0000_0000_0000, 0x3f7f_ffd5_55bb_ba97],
            [0x3f7f_ffff_ffff_ffff, 0x3f7f_ffd5_55bb_ba96],
            [0x3fa0_0000_0000_0000, 0x3f9f_fd55_bba9_7625],
            [0x3f9f_ffff_ffff_ffff, 0x3f9f_fd55_bba9_7624],
            [0x3fe0_0000_0000_0000, 0x3fdd_ac67_0561_bb4f],
            [0x3ff0_0000_0000_0000, 0x3fe9_21fb_5444_2d18],
            [0x3ff0_0000_0000_0001, 0x3fe9_21fb_5444_2d19],
            [0x3fef_ffff_ffff_ffff, 0x3fe9_21fb_5444_2d18],
            [0x4080_0000_0000_0000, 0x3ff9_19fb_54ee_d7a9],
            [0x407f_ffff_ffff_ffff, 0x3ff9_19fb_54ee_d7a9],
            [0x433f_ffff_ffff_ffff, 0x3ff9_21fb_5444_2d18],
            [0x4334_0000_0000_0000, 0x3ff9_21fb_5444_2d17],
            [0x4202_a05f_2000_0000, 0x3ff9_21fb_543d_4de0],
            [0x3fb9_9999_9999_999a, 0x3fb9_83e2_82e2_cc4d],
            [0x4024_0000_0000_0000, 0x3ff7_89bd_2c16_0054],
            [0x3f50_0032_1dec_01a8, 0x3f50_0031_c893_8d9e],
            [0x3ff0_00ad_aedb_43f3, 0x3fe9_22a8_ff70_d000],
            [0x40a0_0046_968c_6c71, 0x3ff9_1ffb_5d19_8240],
            [0x3fd5_5555_5555_5555, 0x3fd4_978f_a326_9ee1],
            [0x3e40_0000_0000_0001, 0x3e40_0000_0000_0001],
        ];
        for [x, want] in cases {
            for sign in [0, SIGN] {
                let x = f64::from_bits(x | sign);
                check(x, f64::from_bits(want | sign));
                // The accurate path on its own: at 382 bits it decides, and
                // at 126 bits it agrees or defers.
                if (x.to_bits() & !SIGN) < HALF_PI_ROUNDED {
                    assert_eq!(fixed_value::<6>(x), (want | sign, true), "{x:e}");
                    let (bits, decided) = fixed_value::<2>(x);
                    assert!(!decided || bits == want | sign, "{x:e}");
                }
            }
        }
    }

    /// Inputs for the tests, positive and negative, from `2^-27` up to
    /// `2^53`: uniform over the bit patterns, uniform in `[0, 4)`, next to
    /// cell boundaries and to the thresholds of the branches, and large.
    pub(in crate::f64) fn inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let ax = match i % 5 {
                0 => TINY + r % (HALF_PI_ROUNDED - TINY),
                1 => ((r >> 11) as f64 * exact_pow2(-51)).to_bits().max(TINY),
                2 => {
                    // A cell boundary, 2^e (1 + m/16), and its neighbours.
                    let edge = CELLS + (((r >> 8) % 257) << 48);
                    let d = (r >> 40) % 64;
                    if r & 1 == 0 { edge + d } else { edge - d }
                }
                3 => {
                    let edges = [TINY, CELLS, SCALED, ONE, RECIPROCAL, HALF_PI_ROUNDED];
                    let edge = edges[(r >> 8) as usize % edges.len()];
                    let d = (r >> 40) % 4096;
                    if r & 1 == 0 { edge + d } else { edge - d - 1 }
                }
                _ => RECIPROCAL + r % (HALF_PI_ROUNDED - RECIPROCAL),
            };
            let ax = ax.clamp(TINY, HALF_PI_ROUNDED - 1);
            f64::from_bits(ax | (r & SIGN))
        })
    }

    /// The fast path's values of `atan(|x|)` for `x`, on each path this
    /// target has.
    fn fast_values(x: f64) -> [Option<Dd>; 2] {
        let ax = x.to_bits() & !SIGN;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(fast_hw(ax));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(fast_portable(ax)), hw]
    }

    /// `hi + lo`, both positive or `lo` smaller, in 382-bit fixed point
    /// scaled by `2^-exp`, with `lo` truncated to the grid: within one unit.
    pub(in crate::f64) fn to_fixed(hi: f64, lo: f64, exp: i32) -> [u64; 6] {
        let h = fixed::from_f64::<6>(hi, exp);
        let unit = exact_pow2(exp - 382);
        let lo_abs = (lo.abs() / unit).trunc() * unit;
        if lo_abs == 0.0 {
            return h;
        }
        let l = fixed::from_f64::<6>(lo_abs, exp);
        if lo < 0.0 {
            fixed::sub(&h, &l)
        } else {
            fixed::add(&h, &l)
        }
    }

    /// `|a - b| 2^exp` as an `f64`.
    pub(in crate::f64) fn distance(a: &[u64; 6], b: &[u64; 6], exp: i32) -> f64 {
        let diff = if fixed::less(a, b) {
            fixed::sub(b, a)
        } else {
            fixed::sub(a, b)
        };
        f64::from_bits(fixed::round_f64(&diff, exp).0)
    }

    /// The fast path's values, on each path, lie within the bound handed to
    /// the rounding test, with the test's own margin, measured against the
    /// accurate path's 382-bit values; the largest ratio of error to bound
    /// stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let mut worst: f64 = 0.0;
        for x in inputs(count, 0x0123_4567_89ab_cdef) {
            let (value, exp) = fixed_atan::<6>(x.to_bits() & !SIGN);
            for v in fast_values(x).into_iter().flatten() {
                let err = ERR_REL * v.hi;
                // The reference's error, and the unit `to_fixed` may
                // truncate.
                let error = distance(&to_fixed(v.hi, v.lo, exp), &value, exp)
                    + exact_pow2(exp - 382) * (fixed_err::<6>() + 1) as f64;
                let margin = exact_pow2(-53) * (v.lo.abs() + err);
                assert!(
                    error + margin <= err,
                    "{x:e}: error {error:e}, bound {err:e}"
                );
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
        let (mut decided, mut evaluated) = (0, 0);
        for x in inputs(count, 0xfedc_ba98_7654_3210) {
            for v in fast_values(x).into_iter().flatten() {
                evaluated += 1;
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
        // Each path that the target has (the hardware one on AArch64 only)
        // gives a value; nearly all must be decided.
        assert!(
            cfg!(miri) || decided * 10 > evaluated * 9,
            "{decided} of {evaluated}"
        );
    }

    /// The accurate path at 126 bits lies within its bound of the value at
    /// 382 bits, itself within a small fraction of a 126-bit unit of the
    /// exact value, in every branch.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 8 } else { 50_000 };
        for x in inputs(count, 0x5555_aaaa_3333_cccc) {
            let ax = x.to_bits() & !SIGN;
            let (narrow, exp) = fixed_atan::<2>(ax);
            let (wide, wide_exp) = fixed_atan::<6>(ax);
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
        }
    }

    /// Every anchor lies in its cell, at its centre, and the table's
    /// `atan(a)` matches the accurate path's 382-bit value within
    /// `2^-105` relative.
    #[test]
    fn cells_and_table() {
        for i in 0..256_u64 {
            let first = CELLS + (i << 48);
            for ax in [first, first + (1 << 48) - 1] {
                let (j, a) = cell(ax);
                assert_eq!(j as u64, i);
                let x = f64::from_bits(ax);
                assert!((x - a).abs() <= a * exact_pow2(-5), "{x:e}");
                assert_eq!(a.to_bits() >> 48, ax >> 48);
            }
            let (_, a) = cell(first);
            let (value, exp) = fixed_atan::<6>(a.to_bits());
            let (bh, bl) = ATAN_T[i as usize];
            let error = distance(&to_fixed(bh, bl, exp), &value, exp);
            assert!(error <= exact_pow2(-105) * bh, "{a:e}: {error:e}");
        }
    }

    /// The rational argument is exact and small: `|t| <= 2^-5 (1 + 2^-48)`,
    /// so `k` is the nearest anchor, and `num/den` is `t` to within the
    /// rounding of the binary64 check.
    #[test]
    fn rational_argument() {
        let count = if cfg!(miri) { 64 } else { 200_000 };
        for x in inputs(count, 0x2468_ace0_1357_9bdf) {
            let ax = x.to_bits() & !SIGN;
            if ax < SCALED {
                continue;
            }
            let r = rational(ax);
            assert!(r.k <= 16, "{x:e}");
            let lhs = u128::from(r.num) * (1 << 53);
            let rhs = (u128::from(r.den) << 48) + u128::from(r.den);
            assert!(lhs <= rhs, "{x:e}: k = {}", r.k);
            let y = f64::from_bits(ax);
            let k = r.k as f64;
            let t = if r.above_one {
                (16.0 - k * y) / (16.0 * y + k)
            } else {
                (16.0 * y - k) / (16.0 + k * y)
            };
            let got = r.num as f64 / r.den as f64;
            let got = if r.t_negative { -got } else { got };
            assert!((got - t).abs() <= exact_pow2(-40) * exact_pow2(-5), "{x:e}");
        }
    }
}
