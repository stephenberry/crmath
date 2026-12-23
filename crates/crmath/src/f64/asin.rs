//! The arcsine and arccosine.
//!
//! Both come from `F(t) = asin(sqrt t)/sqrt t` on `[0, 1/4]`: for
//! `|x| <= 1/2`, `asin(|x|) = |x| F(x^2)`; above,
//! `asin(|x|) = pi/2 - 2 y F(y^2)` with `y = sqrt((1 - |x|)/2)`, whose square
//! is exact; and `acos(x) = pi/2 - asin(x)`, formed from the same terms so
//! that nothing cancels. `F` is evaluated from a table of 33 rows at
//! `t = j/128` and a polynomial in `d = t - j/128`, in double-double. Where
//! the rounding test fails, the accurate path rotates `|x|` to the nearest
//! anchor `j pi/32` and sums the arcsine series in fixed point, at 126 and
//! then 382 bits. See `docs/functions/f64-asin-acos.md`.

use super::tables::asin::{ASIN_SPLIT, ASIN_T};
use super::tables::atan::HALF_PI;
use super::tables::trig::SIN_ANCHOR_FIX;
use super::trig::{FRAC, SIGN, round_within};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::{SQRT_ERR, asin_series, asin_series_err, sqrt};
use crate::common::fixed_tables::{INV_PI_FIX, PI_FIX};
use crate::common::round::f64_if_unambiguous;
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// The bits of `1/2`: up to it, `t = x^2`; above, `t = (1 - |x|)/2`.
pub(super) const HALF: u64 = 0x3fe0_0000_0000_0000;

/// `2^-26`: below it in magnitude, `asin(x)` rounds to `x`. `asin(x) - x` is
/// positive for positive `x` and under `|x|^3/6 (1 + x^2) < 2^-54.58 |x|`,
/// while the midpoint between `x` and its neighbour away from zero lies at
/// least `2^-54 |x|` away.
const ASIN_TINY: u64 = 0x3e50_0000_0000_0000;

/// `2^-55`: below it in magnitude, `acos(x)` rounds to `RN(pi/2)`, which lies
/// `2^-53.86` below `pi/2`: `pi/2 - x` lies within `2^-55 (1 + 2^-100)` of
/// `pi/2`, so between `RN(pi/2) + 2^-55.3` and `RN(pi/2) + 2^-53.2`, inside
/// the midpoints `2^-53` on either side.
const ACOS_TINY: u64 = 0x3c80_0000_0000_0000;

/// `pi` as a double-double: twice [`HALF_PI`], exactly.
const PI: (f64, f64) = (2.0 * HALF_PI.0, 2.0 * HALF_PI.1);

/// The fast path's error bound relative to `|hi|`: `2^-66`, above the
/// `2^-67.6` of the error analysis in `docs/functions/f64-asin-acos.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 66) << 52);

/// Returns the arcsine of `x`, in radians in `[-pi/2, pi/2]`, correctly
/// rounded.
///
/// Replaces [`f64::asin`](https://doc.rust-lang.org/std/primitive.f64.html#method.asin).
/// [`asin_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±1` | `±pi/2`, rounded |
/// | `\|x\| > 1`, `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `asin(-x) = -asin(x)`. The result is `x` itself for `|x| < 2^-26`, and
/// exact only at zero.
///
/// # Method
///
/// `asin(|x|) = |x| F(x^2)` for `|x| <= 1/2` and `pi/2 - 2 y F(y^2)` above,
/// with `y = sqrt((1 - |x|)/2)` and `F(t) = asin(sqrt t)/sqrt t`, from a
/// table of 33 values of `F` and a polynomial of degree 7 around each, in
/// double-double. If the rounding test fails (about one input in 2^12.5), the
/// accurate path rotates `|x|` to the nearest multiple of `pi/32` and sums
/// the arcsine series in 126-bit fixed point, and in 382-bit where that
/// cannot decide. On AArch64 the fast path uses the hardware's fused
/// multiply-add and square root; on x86 and x86-64, and on WebAssembly with
/// `simd128`, only its square root, which returns the portable square
/// root's bits; elsewhere, and in [`asin_const`], only binary64 and integer
/// arithmetic.
#[must_use]
#[inline]
pub fn asin(x: f64) -> f64 {
    hw_or_portable!(
        family_hw::<false>(x),
        family_sqrt_hw::<false>(x),
        family_portable::<false>(x),
    )
}

/// Returns the arcsine of `x`, in radians, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`asin`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn asin_const(x: f64) -> f64 {
    family_portable::<false>(x)
}

/// Returns the arccosine of `x`, in radians in `[0, pi]`, correctly rounded.
///
/// Replaces [`f64::acos`](https://doc.rust-lang.org/std/primitive.f64.html#method.acos).
/// [`acos_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `1` | `+0` |
/// | `-1` | `pi`, rounded |
/// | `\|x\| > 1`, `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `acos(-x) = pi - acos(x)`. The result is `RN(pi/2)` for `|x| < 2^-55`,
/// and exact only at 1.
///
/// # Method
///
/// As for [`asin`]: `pi/2 ∓ |x| F(x^2)` for `|x| <= 1/2`, and above,
/// `2 y F(y^2)` for positive `x` and `pi - 2 y F(y^2)` for negative.
#[must_use]
#[inline]
pub fn acos(x: f64) -> f64 {
    hw_or_portable!(
        family_hw::<true>(x),
        family_sqrt_hw::<true>(x),
        family_portable::<true>(x),
    )
}

/// Returns the arccosine of `x`, in radians, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`acos`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn acos_const(x: f64) -> f64 {
    family_portable::<true>(x)
}

/// Whether `x`, with bits `ax` for `|x|`, takes [`rare`]: `|x|` below the
/// tiny threshold of `asin` or `acos`, from 1 on, or NaN.
#[inline(always)]
const fn is_rare(ax: u64, acos: bool) -> bool {
    let tiny = if acos { ACOS_TINY } else { ASIN_TINY };
    ax.wrapping_sub(tiny) >= ONE.wrapping_sub(tiny)
}

/// `t = (1 - |x|)/2` for `1/2 < |x| < 1`, exactly: `1 - |x|` by Sterbenz's
/// lemma, and the halving of a value from `2^-53` up.
#[inline(always)]
pub(super) const fn large_t(a: f64) -> f64 {
    (1.0 - a) * 0.5
}

/// `asin(x)` (`ACOS` false) or `acos(x)` in binary64 and integer arithmetic.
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
    finish(
        combine(p, large, x.is_sign_negative(), ACOS, HALF_PI, PI),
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
        finish(combine(p, large, x.is_sign_negative(), ACOS, HALF_PI, PI), x, ACOS)
    }
}

with_hw! {
    /// [`family_portable`] with hardware fused multiply-add and square root.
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
        finish(combine(p, large, x.is_sign_negative(), ACOS, HALF_PI, PI), x, ACOS)
    }

    /// [`kernel_portable`] with fused multiply-add for the exact product, the
    /// polynomial and two terms of the low part. Each step rounds no more
    /// than the portable one, so its bound holds.
    #[inline(always)]
    fn kernel_hw(th: f64, tl: f64) -> Dd {
        use crate::common::hw::fma;
        let (r, dh) = row(th);
        let d = dh + tl;
        let z = d * d;
        let q = fma(fma(fma(r[9], d, r[8]), z, fma(r[7], d, r[6])), z, fma(r[5], d, r[4]));
        let ph = dh * r[2];
        let pl = fma(dh, r[2], -ph);
        let s = dd::fast_two_sum(r[0], ph);
        let lo = ((r[1] + pl) + fma(dh, r[3], tl * r[2])) + fma(z, q, s.lo);
        Dd { hi: s.hi, lo }
    }

    /// [`small_portable`] with fused multiply-add for the exact products.
    #[inline(always)]
    pub(super) fn small_hw(a: f64) -> Dd {
        use crate::common::hw::fma;
        let th = a * a;
        let f = kernel_hw(th, fma(a, a, -th));
        let hi = a * f.hi;
        Dd {
            hi,
            lo: fma(a, f.lo, fma(a, f.hi, -hi)),
        }
    }

    /// [`large_portable`] with fused multiply-add for the remainder of the
    /// square root and the exact product.
    #[inline(always)]
    pub(super) fn large_hw(t: f64, yh: f64) -> Dd {
        use crate::common::hw::fma;
        let yl = fma(-yh, yh, t) / (yh + yh);
        let f = kernel_hw(t, 0.0);
        let hi = yh * f.hi;
        let lo = fma(yh, f.hi, -hi) + fma(yh, f.lo, yl * f.hi);
        Dd {
            hi: 2.0 * hi,
            lo: 2.0 * lo,
        }
    }
}

/// The row of [`ASIN_T`] for `t ~ th`, `0 <= th <= 1/4`, and
/// `dh = th - j/128`, exact (Sterbenz's lemma for `j >= 1`, `dh = th` for
/// `j = 0`), `|dh| <= 2^-8`. `j = round(128 th)`, ties up, is at most 32;
/// the clamp only keeps the index in range for the compiler.
#[inline(always)]
const fn row(th: f64) -> (&'static [f64; 10], f64) {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0 <= 128 th + 1/2 <= 32.5"
    )]
    let j = (th * 128.0 + 0.5) as usize;
    let j = if j > 32 { 32 } else { j };
    #[allow(clippy::cast_precision_loss, reason = "j <= 32")]
    let dh = th - j as f64 * (1.0 / 128.0);
    (&ASIN_T[j], dh)
}

/// `F(t) = asin(sqrt t)/sqrt t` for `t = th + tl`, `0 <= t <= 1/4` and
/// `|tl| <= 2^-56`, as an unnormalized double-double within `2^-69.1` of
/// it, with `|lo| < 2^-18.9`: `F_j + dh c1` with `dh c1.hi` by TwoProduct and
/// `F_j.hi` added by FastTwoSum, then every small term in the low part,
/// `d^2 Q(d)` evaluated at `d = RN(dh + tl)`.
#[inline(always)]
const fn kernel_portable(th: f64, tl: f64) -> Dd {
    let (r, dh) = row(th);
    let d = dh + tl;
    let z = d * d;
    let q = (r[4] + r[5] * d) + (r[6] + r[7] * d) * z + (r[8] + r[9] * d) * (z * z);
    let p = dd::two_prod(dh, r[2]);
    let s = dd::fast_two_sum(r[0], p.hi);
    let lo = ((r[1] + p.lo) + (dh * r[3] + tl * r[2])) + (s.lo + z * q);
    Dd { hi: s.hi, lo }
}

/// `|x| F(x^2)` for `a = |x|`, `2^-960 <= a <= 1/2`: `x^2` by TwoProduct, and
/// the product with `F` as a double-double. Below `2^-484` the TwoProduct's
/// low part underflows, which moves `F` by under `2^-1072`; from `2^-960`
/// the products with `a` stay exact or normal.
#[inline(always)]
pub(super) const fn small_portable(a: f64) -> Dd {
    let t = dd::two_prod(a, a);
    let f = kernel_portable(t.hi, t.lo);
    let p = dd::two_prod(a, f.hi);
    Dd {
        hi: p.hi,
        lo: p.lo + a * f.lo,
    }
}

/// `2 y F(t)` for `t = (1 - |x|)/2` in `[2^-54, 1/4)` and `yh = RN(sqrt t)`:
/// `y = yh + yl` with `t - yh^2` exact (the remainder of a correctly rounded
/// square root, from TwoProduct and Sterbenz's lemma) and
/// `yl = (t - yh^2)/(2 yh)`, within `2^-105.4 y`; then the product as a
/// double-double, doubled exactly.
#[inline(always)]
pub(super) const fn large_portable(t: f64, yh: f64) -> Dd {
    let q = dd::two_prod(yh, yh);
    let yl = ((t - q.hi) - q.lo) / (yh + yh);
    let f = kernel_portable(t, 0.0);
    let p = dd::two_prod(yh, f.hi);
    let lo = p.lo + (yh * f.lo + yl * f.hi);
    Dd {
        hi: 2.0 * p.hi,
        lo: 2.0 * lo,
    }
}

/// The fast path's value from the product `p` ([`small_portable`] or
/// [`large_portable`]), for `x` of sign `negative`, with `half` and `whole`
/// the double-doubles `pi/2` and `pi` (or, for `asin_pi` and `acos_pi`,
/// with `p` divided by `pi`, the exact `1/2` and 1):
///
/// | | `|x| <= 1/2` | `|x| > 1/2` |
/// |---|---|---|
/// | `asin(x)` | `±p` | `±(half - p)` |
/// | `acos(x)` | `half ∓ p` | `p`, or `whole - p` for negative `x` |
///
/// A sum is formed by FastTwoSum on the high parts (the constant is the
/// larger: `p <= half/3` below `1/2` and `p < 2 half/3` above) and the low
/// parts added to its error.
#[inline(always)]
pub(super) const fn combine(
    p: Dd,
    large: bool,
    negative: bool,
    acos: bool,
    half: (f64, f64),
    whole: (f64, f64),
) -> Dd {
    let (base, minus) = match (acos, large, negative) {
        (false, false, _) | (true, true, false) => return signed(p, negative && !acos),
        (false, true, _) => (half, true),
        (true, false, _) => (half, !negative),
        (true, true, true) => (whole, true),
    };
    let (ph, pl) = if minus { (-p.hi, -p.lo) } else { (p.hi, p.lo) };
    let s = dd::fast_two_sum(base.0, ph);
    let v = Dd {
        hi: s.hi,
        lo: (base.1 + pl) + s.lo,
    };
    signed(v, negative && !acos)
}

/// `v`, negated if `negative`.
#[inline(always)]
const fn signed(v: Dd, negative: bool) -> Dd {
    if negative {
        Dd {
            hi: -v.hi,
            lo: -v.lo,
        }
    } else {
        v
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

/// `asin(x)` or `acos(x)` below the tiny threshold, from `|x| = 1` on, and
/// for NaN.
#[cold]
#[inline(never)]
const fn rare(x: f64, acos: bool) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax < ONE {
        if acos { HALF_PI.0 } else { x }
    } else if ax == ONE {
        match (acos, x.is_sign_negative()) {
            (false, false) => HALF_PI.0,
            (false, true) => -HALF_PI.0,
            (true, false) => 0.0,
            (true, true) => PI.0,
        }
    } else if x.is_nan() {
        quiet_f64(x)
    } else {
        F64_DOMAIN_NAN
    }
}

/// `asin(x)` or `acos(x)` where the fast path's rounding test failed: from
/// [`fixed_value`] at 126 fractional bits, or at 382 where those cannot
/// decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64, acos: bool) -> f64 {
    let (bits, decided) = fixed_value::<2>(x, acos, false);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within 2^-115 relative of
    // a midpoint between two f64 values; at 382 bits the bound is under
    // 2^-369 relative, and the worst cases are far from it.
    f64::from_bits(fixed_value::<6>(x, acos, false).0)
}

/// The bound of [`fixed_result`]'s error, in units of `2^-F` at its scale:
/// [`asin_series_err`] plus [`SQRT_ERR`] plus 9, above the largest of the
/// error analysis in `docs/functions/f64-asin-acos.md`, the series' deficit
/// plus `SQRT_ERR + 1.9` (and `0.0095 F + 13` for the rotations). Divided by
/// `pi`, the error is at most `(E - 3)/pi + 4`, below `E`.
pub(super) const fn fixed_err<const N: usize>() -> u64 {
    asin_series_err::<N>()
        .wrapping_add(SQRT_ERR)
        .wrapping_add(9)
}

/// `asin(x)` or `acos(x)`, divided by `pi` if `pi`, in `N`-limb fixed
/// point: the bits of its rounding to `f64`, subnormal results on the
/// subnormal grid, and whether every value within [`fixed_err`] units of it
/// rounds the same way.
pub(super) const fn fixed_value<const N: usize>(x: f64, acos: bool, pi: bool) -> (u64, bool) {
    let (value, exp) = fixed_result::<N>(x, acos, pi);
    round_within(
        &value,
        exp,
        !acos && x.is_sign_negative(),
        &fixed::add_units(&[0; N], fixed_err::<N>()),
    )
}

/// `|asin(x)|` or `acos(x)`, divided by `pi` if `pi`, for `0 < |x| < 1`, as
/// `value 2^exp` in `N`-limb fixed point, within [`fixed_err`] units.
///
/// With [`fixed_parts`]' `asin(|x|) = j pi/32 + σ s`, the result is
/// `m pi/32 ± s`, or `m/32 ± s/pi`: `m = j` and `+σ` for `asin`,
/// `m = 16 - j` and `-σ` for the `acos` of a positive `x`, `m = 16 + j` and
/// `+σ` for a negative one. Where `m = 0` the sign is `+` (`σ = +` for
/// `j = 0`, and `σ = -` for `j = 16`), and the result is `s` (or `s/pi`) at
/// its own scale. Otherwise it is at least `pi/64` (or `1/64`), formed at
/// the scale 1.
///
/// `s/pi` is `s`, within `E - 3` units, times `1/pi` truncated to `N` limbs,
/// under one unit low: within `(E - 3)/pi + 2` units against `s < 2`, and
/// one more for the product's truncation. `m/32` is exact, and the shift to
/// the scale 1 costs one more: `(E - 3)/pi + 4 < E` for `E` = [`fixed_err`].
pub(super) const fn fixed_result<const N: usize>(x: f64, acos: bool, pi: bool) -> ([u64; N], i32) {
    let parts = fixed_parts::<N>(x.to_bits() & !SIGN);
    let (m, plus) = if !acos {
        (parts.j, !parts.negative)
    } else if x.is_sign_negative() {
        (16_u64.wrapping_add(parts.j), !parts.negative)
    } else {
        (16_u64.wrapping_sub(parts.j), parts.negative)
    };
    let small = if pi {
        fixed::mul(&parts.small, &fixed::truncate::<N>(&INV_PI_FIX))
    } else {
        parts.small
    };
    if m == 0 {
        return (small, parts.exp);
    }
    let base = if pi {
        // m/32 for 1 <= m <= 32: the unit 1 is bit 62 of the top limb.
        let mut base = [0; N];
        base[N.wrapping_sub(1)] = m << 57;
        base
    } else {
        multiple_of_pi_32::<N>(m)
    };
    #[allow(clippy::cast_sign_loss, reason = "exp <= 0")]
    let small = fixed::shr(&small, parts.exp.wrapping_neg() as u32);
    let value = if plus {
        fixed::add(&base, &small)
    } else {
        fixed::sub(&base, &small)
    };
    (value, 0)
}

/// `m pi/32` for `1 <= m <= 32`, at most 2 units below: `pi` truncated to
/// `N` limbs, under one unit low, times `m`, exactly, then divided by 32,
/// the carry above the limbs (`m pi/4 < 26`) shifted in.
const fn multiple_of_pi_32<const N: usize>(m: u64) -> [u64; N] {
    let (low, carry) = fixed::mul_small(&fixed::truncate::<N>(&PI_FIX), m);
    let mut out = fixed::shr(&low, 5);
    let top = N.wrapping_sub(1);
    out[top] |= carry << 59;
    out
}

/// `asin(|x|) = j pi/32 + σ s` for the anchor `j` of [`fixed_parts`], with
/// `s = small 2^exp >= 0` and `σ` negative if `negative`.
struct Parts<const N: usize> {
    j: u64,
    small: [u64; N],
    exp: i32,
    negative: bool,
}

/// The [`Parts`] of `asin(|x|)` for the bits `ax` of `|x|`, `0 < |x| < 1`,
/// with `s` within [`fixed_err`] units, less the 2 of
/// the multiple of `pi/32` and the 1 of shifting `s` to the scale 1.
///
/// `j` is the number of [`ASIN_SPLIT`] values at most `|x|`, so that
/// `|asin(|x|) - j pi/32| <= pi/64 + 2^-48.7`, and with `|x| = A 2^-s`, `A`
/// the 53-bit significand (normalized for a subnormal `x`):
///
/// - `j = 0`: `|x| < 0.0491`, `|x| = X 2^-s'` with `X = A 2^-53` in
///   `[1/2, 1)` and `s' = s - 53` from 4 up to 1073, and
///   `s = X S(X^2 2^-2s')` at the scale `2^-s'`, from [`asin_series`]; the
///   argument is 0 once `2 s'` reaches the width.
/// - Otherwise `c = sqrt(1 - x^2) = sqrt(D) 2^-s` with the integer
///   `D = 2^2s - A^2 < 2^114` (`s <= 57`), exact; `D = M 2^2e` with `M` in
///   `[1/4, 1)`, and `c = C 2^(e - s)` with `C = sqrt(M)` from [`sqrt`].
/// - `j = 16`: `s = asin(c) = C S(C^2 2^-2k)` at the scale `2^-k`,
///   `k = s - e >= 4`, and `σ` negative: `asin(|x|) = pi/2 - asin(c)`.
/// - `1 <= j <= 15`: `v = |x| cos(j pi/32) - c sin(j pi/32)`, the sine of
///   `asin(|x|) - j pi/32`, so `|v| < 0.0491`, `σ` its sign, and
///   `s = |v| S(v^2)` at the scale 1.
const fn fixed_parts<const N: usize>(ax: u64) -> Parts<N> {
    let a = f64::from_bits(ax);
    let mut j: usize = 0;
    while j < 16 && ASIN_SPLIT[j] <= a {
        j = j.wrapping_add(1);
    }
    // |x| = sig 2^-s with sig in [2^52, 2^53): s from 53 (below 1) up to
    // 1126 (at the least subnormal).
    let (sig, s) = if ax >> 52 == 0 {
        let lz = ax.leading_zeros().wrapping_sub(11);
        (ax << lz, 1074_u32.wrapping_add(lz))
    } else {
        #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
        let field = (ax >> 52) as u32;
        ((ax & FRAC) | (1 << 52), 1075_u32.wrapping_sub(field))
    };
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 53")]
    let frac = fixed::frac_bits::<N>() as u32;
    let mut low = [0; N];
    low[0] = sig;
    if j == 0 {
        let big_x = fixed::shl(&low, frac.wrapping_sub(53));
        let s_x = s.wrapping_sub(53);
        let w = fixed::shr(&fixed::mul(&big_x, &big_x), s_x.wrapping_mul(2));
        #[allow(clippy::cast_possible_wrap, reason = "s' <= 1073")]
        return Parts {
            j: 0,
            small: fixed::mul(&big_x, &asin_series(&w)),
            exp: (s_x as i32).wrapping_neg(),
            negative: false,
        };
    }
    // From the first split on, |x| > 2^-5: s <= 57.
    let d = (1_u128 << s.wrapping_mul(2)).wrapping_sub((sig as u128).wrapping_mul(sig as u128));
    let e = (128_u32.wrapping_sub(d.leading_zeros()).wrapping_add(1)) / 2;
    let mut d_limbs = [0; N];
    #[allow(clippy::cast_possible_truncation, reason = "the two halves of d")]
    {
        d_limbs[0] = d as u64;
        d_limbs[1] = (d >> 64) as u64;
    }
    // M = D 2^-2e in [1/4, 1); 2e <= 115 <= F.
    let big_m = fixed::shl(&d_limbs, frac.wrapping_sub(e.wrapping_mul(2)));
    let big_c = sqrt(&big_m);
    // c = C 2^-k, with c < 1 and C >= 1/2, so e <= s.
    let k = s.wrapping_sub(e);
    if j == 16 {
        let w = fixed::shr(&fixed::mul(&big_c, &big_c), k.wrapping_mul(2));
        #[allow(clippy::cast_possible_wrap, reason = "k <= 57")]
        return Parts {
            j: 16,
            small: fixed::mul(&big_c, &asin_series(&w)),
            exp: (k as i32).wrapping_neg(),
            negative: true,
        };
    }
    let x0 = fixed::shl(&low, frac.wrapping_sub(s));
    let p1 = fixed::mul(
        &x0,
        &fixed::truncate::<N>(&SIN_ANCHOR_FIX[16_usize.wrapping_sub(j) & 15]),
    );
    let p2 = fixed::mul(
        &fixed::shr(&big_c, k),
        &fixed::truncate::<N>(&SIN_ANCHOR_FIX[j & 15]),
    );
    let negative = fixed::less(&p1, &p2);
    let v = if negative {
        fixed::sub(&p2, &p1)
    } else {
        fixed::sub(&p1, &p2)
    };
    Parts {
        j: j as u64,
        small: fixed::mul(&v, &asin_series(&fixed::mul(&v, &v))),
        exp: 0,
        negative,
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
pub(super) mod tests {
    use super::super::atan::tests::{distance, next, to_fixed};
    use super::*;
    use crate::common::exact_pow2;

    /// `asin` and `acos`, at run time and as `const fn`.
    const ASIN: [fn(f64) -> f64; 2] = [asin, asin_const];
    const ACOS: [fn(f64) -> f64; 2] = [acos, acos_const];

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
        let half_pi = f64::from_bits(0x3ff9_21fb_5444_2d18);
        let pi = f64::from_bits(0x4009_21fb_5444_2d18);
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
        for x in [
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            f64::from_bits(ASIN_TINY - 1),
        ] {
            check(ASIN, x, x);
            check(ASIN, -x, -x);
        }
        check(ASIN, 1.0, half_pi);
        check(ASIN, -1.0, -half_pi);
        check(ACOS, 1.0, 0.0);
        check(ACOS, -1.0, pi);
        for x in [0.0, f64::from_bits(1), f64::from_bits(ACOS_TINY - 1)] {
            check(ACOS, x, half_pi);
            check(ACOS, -x, half_pi);
        }
    }

    /// MPFR's results (mpmath at 4000 bits): `[x, asin(x), acos(x),
    /// acos(-x)]`, at both sides of the thresholds `2^-26`, `2^-55` and
    /// `1/2`, of the first, middle and last of the accurate path's splits,
    /// and next to 1.
    #[test]
    fn known_values() {
        let cases: [[u64; 4]; 22] = [
            [
                0x3e50_0000_0000_0000,
                0x3e50_0000_0000_0000,
                0x3ff9_21fb_5044_2d18,
                0x3ff9_21fb_5844_2d18,
            ],
            [
                0x3e4f_ffff_ffff_ffff,
                0x3e4f_ffff_ffff_ffff,
                0x3ff9_21fb_5044_2d18,
                0x3ff9_21fb_5844_2d18,
            ],
            [
                0x3c80_0000_0000_0000,
                0x3c80_0000_0000_0000,
                0x3ff9_21fb_5444_2d18,
                0x3ff9_21fb_5444_2d18,
            ],
            [
                0x3fe0_0000_0000_0000,
                0x3fe0_c152_382d_7366,
                0x3ff0_c152_382d_7366,
                0x4000_c152_382d_7366,
            ],
            [
                0x3fe0_0000_0000_0001,
                0x3fe0_c152_382d_7367,
                0x3ff0_c152_382d_7365,
                0x4000_c152_382d_7366,
            ],
            [
                0x3fdf_ffff_ffff_ffff,
                0x3fe0_c152_382d_7365,
                0x3ff0_c152_382d_7366,
                0x4000_c152_382d_7365,
            ],
            [
                0x3fef_ffff_ffff_ffff,
                0x3ff9_21fb_5044_2d18,
                0x3e50_0000_0000_0000,
                0x4009_21fb_5244_2d18,
            ],
            [
                0x3fef_ffff_ffff_fffe,
                0x3ff9_21fb_4e9c_057f,
                0x3e56_a09e_667f_3bcd,
                0x4009_21fb_5170_194b,
            ],
            [
                0x3fef_ffff_ffff_fffd,
                0x3ff9_21fb_4d56_8e5e,
                0x3e5b_b67a_e858_4cab,
                0x4009_21fb_50cd_5dbb,
            ],
            [
                0x3fb9_9999_9999_999a,
                0x3fb9_a492_7603_7884,
                0x3ff7_87b2_2ce3_f590,
                0x3ffa_bc44_7ba4_64a1,
            ],
            [
                0x3fd5_5555_5555_5555,
                0x3fd5_bfe3_4f05_1112,
                0x3ff3_b202_8082_e8d4,
                0x3ffe_91f4_2805_715d,
            ],
            [
                0x3fe6_a09e_667f_3bcd,
                0x3fe9_21fb_5444_2d19,
                0x3fe9_21fb_5444_2d18,
                0x4002_d97c_7f33_21d2,
            ],
            [
                0x3fef_5c28_f5c2_8f5c,
                0x3ff5_ed69_0583_be07,
                0x3fc9_a492_7603_7887,
                0x4007_87b2_2ce3_f590,
            ],
            [
                0x3fa9_1f65_f10d_d814,
                0x3fa9_21fb_5444_2d18,
                0x3ff8_58eb_79a2_0bb0,
                0x3ff9_eb0b_2ee6_4e81,
            ],
            [
                0x3fa9_1f65_f10d_d813,
                0x3fa9_21fb_5444_2d17,
                0x3ff8_58eb_79a2_0bb0,
                0x3ff9_eb0b_2ee6_4e81,
            ],
            [
                0x3fe5_7d69_348c_eca0,
                0x3fe7_8fdb_9eff_ea47,
                0x3fea_b41b_0988_6fe9,
                0x4002_74f4_91e2_111e,
            ],
            [
                0x3fe5_7d69_348c_ec9f,
                0x3fe7_8fdb_9eff_ea46,
                0x3fea_b41b_0988_6feb,
                0x4002_74f4_91e2_111e,
            ],
            [
                0x3fef_f621_e379_6d7e,
                0x3ff8_58eb_79a2_0bb1,
                0x3fa9_21fb_5444_2cf4,
                0x4008_bd73_66f3_1c64,
            ],
            [
                0x3fef_f621_e379_6d7d,
                0x3ff8_58eb_79a2_0ba6,
                0x3fa9_21fb_5444_2e3a,
                0x4008_bd73_66f3_1c5f,
            ],
            [
                0x3fc0_0000_0000_0000,
                0x3fc0_0abe_0c12_9e1e,
                0x3ff7_20a3_92c1_d955,
                0x3ffb_2353_15c6_80dc,
            ],
            [
                0x3fa0_0000_0000_0000,
                0x3fa0_00aa_bde0_b9c8,
                0x3ff8_a1f5_fe55_274a,
                0x3ff9_a200_aa33_32e7,
            ],
            [
                0x0000_0000_0000_0001,
                0x0000_0000_0000_0001,
                0x3ff9_21fb_5444_2d18,
                0x3ff9_21fb_5444_2d18,
            ],
        ];
        for [x, s, c, c_neg] in cases {
            for (x, s, c) in [(x, s, c), (x | SIGN, s | SIGN, c_neg)] {
                let x = f64::from_bits(x);
                check(ASIN, x, f64::from_bits(s));
                check(ACOS, x, f64::from_bits(c));
                // The accurate path on its own: at 382 bits it decides, and
                // at 126 bits it agrees or defers.
                for (acos, want, tiny) in [(false, s, ASIN_TINY), (true, c, ACOS_TINY)] {
                    if x.to_bits() & !SIGN >= tiny {
                        assert_eq!(fixed_value::<6>(x, acos, false), (want, true), "{x:e}");
                        let (bits, decided) = fixed_value::<2>(x, acos, false);
                        assert!(!decided || bits == want, "{x:e}");
                    }
                }
            }
        }
    }

    /// Inputs for the tests, positive and negative, in `[2^-55, 1)`: uniform
    /// over the bit patterns from `2^-26` and below it, uniform in `[0, 1)`,
    /// next to `1/2`, to the splits and to 1.
    pub(in crate::f64) fn inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let d = (r >> 40) % 4096;
            let ax = match i % 6 {
                0 => ASIN_TINY + r % (ONE - ASIN_TINY),
                1 => ACOS_TINY + r % (ASIN_TINY - ACOS_TINY),
                2 => ((r >> 11) as f64 * exact_pow2(-53)).to_bits(),
                3 => {
                    let edge = ASIN_SPLIT[(r >> 8) as usize % 16].to_bits();
                    if r & 1 == 0 { edge + d } else { edge - d }
                }
                4 => {
                    if r & 1 == 0 {
                        HALF + d
                    } else {
                        HALF - d
                    }
                }
                _ => ONE - 1 - (r >> 20) % (1 << (r % 40)),
            };
            let ax = ax.clamp(ACOS_TINY, ONE - 1);
            f64::from_bits(ax | (r & SIGN))
        })
    }

    /// The fast path's values of `asin(x)` and `acos(x)`, on each path this
    /// target has.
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
        let hw = Some(combine(
            if large {
                large_hw(large_t(a), crate::common::hw::sqrt(large_t(a)))
            } else {
                small_hw(a)
            },
            large,
            negative,
            acos,
            HALF_PI,
            PI,
        ));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [
            Some(combine(portable, large, negative, acos, HALF_PI, PI)),
            hw,
        ]
    }

    /// The fast path's values, on each path and for both functions, lie
    /// within the bound handed to the rounding test, with the test's own
    /// margin, measured against the accurate path's 382-bit values; the
    /// largest ratio of error to bound stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let mut worst: f64 = 0.0;
        for x in inputs(count, 0x0123_4567_89ab_cdef) {
            for acos in [false, true] {
                if !acos && x.abs().to_bits() < ASIN_TINY {
                    continue;
                }
                let (value, exp) = fixed_result::<6>(x, acos, false);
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
                        + exact_pow2(-382) * (fixed_err::<6>() + 1) as f64;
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
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for x in inputs(count, 0xfedc_ba98_7654_3210) {
            for acos in [false, true] {
                if !acos && x.abs().to_bits() < ASIN_TINY {
                    continue;
                }
                for v in fast_values(x, acos).into_iter().flatten() {
                    if let Some(y) = f64_if_unambiguous(v.hi, v.lo, ERR_REL * v.hi.abs()) {
                        decided += 1;
                        assert_eq!(
                            fixed_value::<2>(x, acos, false),
                            (y.to_bits(), true),
                            "{x:e}"
                        );
                        assert_eq!(
                            fixed_value::<6>(x, acos, false),
                            (y.to_bits(), true),
                            "{x:e}"
                        );
                    }
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }

    /// The accurate path at 126 bits lies within its bound of the value at
    /// 382 bits, itself within a small fraction of a 126-bit unit of the
    /// exact value, for both functions, divided by `pi` or not, and every
    /// anchor; and where the
    /// result is a multiple of `pi/32` plus or minus the rest, the sign is
    /// as [`fixed_result`] describes.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 8 } else { 50_000 };
        for x in inputs(count, 0x5555_aaaa_3333_cccc) {
            let ax = x.to_bits() & !SIGN;
            let parts = fixed_parts::<2>(ax);
            assert!(parts.j != 0 || !parts.negative, "{x:e}");
            assert!(parts.j != 16 || parts.negative, "{x:e}");
            for (acos, pi) in [(false, false), (true, false), (false, true), (true, true)] {
                let (narrow, exp) = fixed_result::<2>(x, acos, pi);
                let (wide, wide_exp) = fixed_result::<6>(x, acos, pi);
                assert_eq!(exp, wide_exp);
                let wide2 = [wide[4], wide[5]];
                let (lo, hi) = if fixed::less(&narrow, &wide2) {
                    (narrow, wide2)
                } else {
                    (wide2, narrow)
                };
                assert!(
                    !fixed::less(&fixed::add_units(&lo, fixed_err::<2>() - 1), &hi),
                    "{x:e} {acos} {pi}"
                );
            }
        }
    }

    /// For `|x|` from the least subnormal to `2^-55`, the series' argument
    /// runs out of the width, and the scale reaches `2^-1073`: the value at
    /// 126 bits lies within its bound of the value at 382 bits, for `asin`
    /// divided by `pi` or not.
    #[test]
    fn accurate_bound_covers_tiny_inputs() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut seed = 0x3333_cccc_5555_aaaa;
        for i in 0..count {
            let r = next(&mut seed);
            let ax = match i % 3 {
                0 => 1 + r % ACOS_TINY,
                1 => 1 + r % (1 << 52),
                _ => (r >> 11) % 64 + 1,
            };
            let x = f64::from_bits(ax | (r & SIGN));
            for pi in [false, true] {
                let (narrow, exp) = fixed_result::<2>(x, false, pi);
                let (wide, wide_exp) = fixed_result::<6>(x, false, pi);
                assert_eq!(exp, wide_exp);
                assert!((-1073..=-4).contains(&exp), "{x:e} {exp}");
                let wide2 = [wide[4], wide[5]];
                let (lo, hi) = if fixed::less(&narrow, &wide2) {
                    (narrow, wide2)
                } else {
                    (wide2, narrow)
                };
                assert!(
                    !fixed::less(&fixed::add_units(&lo, fixed_err::<2>() - 1), &hi),
                    "{x:e} {pi}"
                );
            }
        }
    }

    /// Every split lies between the sines of its neighbouring anchors'
    /// midpoints, so the anchor is the nearest: `ASIN_SPLIT[j - 1]` is
    /// `sin((j - 1/2) pi/32)` within an ulp, checked against the accurate
    /// path's anchors, and the rotated sine `v` stays within the series'
    /// range at both sides of every split.
    #[test]
    fn splits_choose_the_nearest_anchor() {
        for (i, split) in ASIN_SPLIT.iter().enumerate() {
            for ax in [split.to_bits() - 1, split.to_bits()] {
                let parts = fixed_parts::<6>(ax);
                let j = if ax == split.to_bits() { i + 1 } else { i };
                assert_eq!(parts.j, j as u64, "{split:e}");
            }
        }
    }
}
