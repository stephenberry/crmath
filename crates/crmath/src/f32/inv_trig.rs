//! Inverse sine, cosine and tangent, in radians and in half-turns (the `pi`
//! forms, `asin(x)/pi` and so on).
//!
//! `asin` and `acos` reduce every argument to `asin(a)` with `0 <= |a| <= 1/2`:
//! `a = x` for `|x| <= 1/2`, and above it `a = sqrt((1 - |x|)/2)`, since
//! `asin(|x|) = pi/2 - 2 asin(a)` and `acos(|x|) = 2 asin(a)`. A single
//! polynomial in `a^2` gives `asin(a)`, and each function is then
//! `c0 + m asin(a)` for constants `c0` and `m` chosen by the range and sign of
//! `x`. The `pi` forms scale `c0` and `m` by `1/pi`.
//!
//! `atan` takes an anchor `a` near `x` from a table indexed by the leading bits
//! of `|x|`: `k/16` or `16/k` (or infinity), with the sign of `x`. Then
//! `atan(x) = atan(a) + atan(t)` with `t = (x - a)/(1 + a x)`, `|t| < 0.0321`,
//! computed exactly up to one division, and a polynomial gives `atan(t)`. The
//! `pi` form multiplies the result by `1/pi`.
//!
//! The accurate paths refine the fast path's value `y0` by one Newton step on
//! `sin(y) = a` or `sin(y) - x cos(y) = 0`, with the sine and cosine of `y0` in
//! double-double from the trigonometric functions' kernel.

use super::tables::inv_trig::{ASIN_FAST, ATAN_BASE, ATAN_CELL, ATAN_FAST, ATAN_P, ATAN_Q, INV_PI};
use super::tables::trig::PI;
use super::trig::{PI_32, SHIFT, eval_dd, sin_cos_dd};
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// Relative error bound of every fast path's result before the final
/// rounding: under 2^-49 (see `docs/functions/f32-asin-acos.md` and
/// `f32-atan.md`). The test uses 2^-47.
pub(super) const FAST_REL_ERR_LOG2: u32 = 47;

/// The bits of `|x| = 2^-12`, below which `asin(x)` and `atan(x)` round to
/// `x`.
const RAD_TINY: u32 = 0x3980_0000;

/// The bits of `|x| = 2^-124`, below which the `pi` forms of `asin` and
/// `atan` may be subnormal and round like `x/pi`. From here up they are
/// normal: `|asin(x)/pi| >= |atan(x)/pi| >= 2^-124 0.318 > 2^-126`.
const PI_TINY: u32 = 0x0180_0000;

/// The bits of `|x| = 1/2`, above which `asin` and `acos` take
/// `a = sqrt((1 - |x|)/2)`.
const HALF: u32 = 0x3f00_0000;

/// The bits of `|x| = 1`.
const ONE: u32 = 0x3f80_0000;

/// The bits of `+inf`.
pub(super) const INF: u32 = 0x7f80_0000;

/// `RN(pi)` and `RN(1/pi)` in binary64.
pub(super) const PI_HI: f64 = PI.0;
pub(super) const INV_PI_HI: f64 = INV_PI.0;

/// `pi` and `pi/2` in double-double.
const PI_DD: Dd = Dd::from_pair(PI);
const PI_2_DD: Dd = Dd::from_pair(PI).scale(0.5);

/// `RN(32/pi)`, for the index of the reduction in [`sin_cos_of`].
const INV_PI_32: f64 = 32.0 * INV_PI.0;

/// The first cell of [`ATAN_CELL`] is at `|x| = 2^-6`, whose bits shifted
/// right by 18 are this; the last one, 352, holds every `|x| >= 2^5`.
const ATAN_CELL_FIRST: u32 = 0x3c80_0000 >> 18;
const ATAN_CELL_LAST: u32 = 352;

/// `x` with its sign flipped where `sign` (a sign bit in `f32` position) is
/// set.
#[inline(always)]
pub(super) const fn flip(x: f32, sign: u32) -> f32 {
    f32::from_bits(x.to_bits() ^ sign)
}

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns the arcsine of `x` in radians, correctly rounded.
///
/// Replaces [`f32::asin`](https://doc.rust-lang.org/std/primitive.f32.html#method.asin).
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
/// `asin(-x) = -asin(x)`. The result is exact only at zero, and `x` itself
/// for `|x| < 2^-12`.
///
/// # Method
///
/// `asin(x) = x (1 + z p(z))` with `z = x^2` and a degree-10 polynomial `p`
/// for `|x| <= 1/2`; above, `pi/2 - 2 asin(a)` with `a = sqrt((1 - |x|)/2)`.
/// If the rounding test fails, one Newton step on `sin(y) = a` in
/// double-double decides. On AArch64 the fast path uses the hardware's fused
/// multiply-add and square root; on x86 and x86-64, and on WebAssembly with
/// `simd128`, only its square root, which returns the portable square root's
/// bits. Each path is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn asin(x: f32) -> f32 {
    hw_or_portable!(
        asin_family_hw::<false, false>(x),
        asin_family_sqrt_hw::<false, false>(x),
        asin_family_portable::<false, false>(x),
    )
}

/// Returns the arcsine of `x` in radians, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`asin`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`asin`]
/// runs on targets without the hardware instructions [`asin`] can use.
#[must_use]
#[inline]
pub const fn asin_const(x: f32) -> f32 {
    asin_family_portable::<false, false>(x)
}

/// Returns the arccosine of `x` in radians, correctly rounded.
///
/// Replaces [`f32::acos`](https://doc.rust-lang.org/std/primitive.f32.html#method.acos).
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
/// `acos(-x) = pi - acos(x)`. The result is exact only at 1.
///
/// # Method
///
/// As for [`asin`]: `pi/2 - asin(x)` for `|x| <= 1/2`, and above,
/// `2 asin(a)` or `pi - 2 asin(a)` with `a = sqrt((1 - |x|)/2)`.
#[must_use]
#[inline]
pub fn acos(x: f32) -> f32 {
    hw_or_portable!(
        asin_family_hw::<true, false>(x),
        asin_family_sqrt_hw::<true, false>(x),
        asin_family_portable::<true, false>(x),
    )
}

/// Returns the arccosine of `x` in radians, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`acos`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn acos_const(x: f32) -> f32 {
    asin_family_portable::<true, false>(x)
}

/// Returns the arctangent of `x` in radians, correctly rounded.
///
/// Replaces [`f32::atan`](https://doc.rust-lang.org/std/primitive.f32.html#method.atan).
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
/// `atan(-x) = -atan(x)`. The result is exact only at zero, and `x` itself
/// for `|x| < 2^-12`.
///
/// # Method
///
/// `atan(x) = atan(a) + atan(t)` with `t = (x - a)/(1 + a x)`, for an anchor
/// `a` (`k/16` or `16/k`) from a table indexed by the leading bits of `|x|`,
/// so that `|t| < 0.0321`, and a degree-9 polynomial for `atan(t)`. If the
/// rounding test fails, one Newton step on `sin(y) - x cos(y) = 0` in
/// double-double decides. On AArch64 the fast path uses the hardware's fused
/// multiply-add. Each path is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn atan(x: f32) -> f32 {
    hw_or_portable!(atan_hw::<false>(x), atan_portable::<false>(x))
}

/// Returns the arctangent of `x` in radians, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`atan`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn atan_const(x: f32) -> f32 {
    atan_portable::<false>(x)
}

/// Returns `asin(x)/pi`, correctly rounded: the arcsine in half-turns.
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
/// `asin_pi(-x) = -asin_pi(x)`. The results at 0 and `±1` are the only exact
/// ones.
///
/// # Method
///
/// As for [`asin`], with the constants scaled by `1/pi`. Below `2^-124`, where
/// the result may be subnormal, it is rounded as `x/pi`.
#[must_use]
#[inline]
pub fn asin_pi(x: f32) -> f32 {
    hw_or_portable!(
        asin_family_hw::<false, true>(x),
        asin_family_sqrt_hw::<false, true>(x),
        asin_family_portable::<false, true>(x),
    )
}

/// Returns `asin(x)/pi`, correctly rounded, as a `const fn`.
///
/// The same function as [`asin_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn asin_pi_const(x: f32) -> f32 {
    asin_family_portable::<false, true>(x)
}

/// Returns `acos(x)/pi`, correctly rounded: the arccosine in half-turns.
///
/// [`acos_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1/2` |
/// | `1` | `+0` |
/// | `-1` | `1` |
/// | `\|x\| > 1`, `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `acos_pi(-x) = 1 - acos_pi(x)`. The results at 0 and `±1` are the only
/// exact ones.
///
/// # Method
///
/// As for [`acos`], with the constants scaled by `1/pi`.
#[must_use]
#[inline]
pub fn acos_pi(x: f32) -> f32 {
    hw_or_portable!(
        asin_family_hw::<true, true>(x),
        asin_family_sqrt_hw::<true, true>(x),
        asin_family_portable::<true, true>(x),
    )
}

/// Returns `acos(x)/pi`, correctly rounded, as a `const fn`.
///
/// The same function as [`acos_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn acos_pi_const(x: f32) -> f32 {
    asin_family_portable::<true, true>(x)
}

/// Returns `atan(x)/pi`, correctly rounded: the arctangent in half-turns.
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
/// `atan_pi(-x) = -atan_pi(x)`. The results at 0 and `±1` are the only exact
/// ones.
///
/// # Method
///
/// As for [`atan`], and the result multiplied by `1/pi`. Below `2^-124`, where
/// the result may be subnormal, it is rounded as `x/pi`.
#[must_use]
#[inline]
pub fn atan_pi(x: f32) -> f32 {
    hw_or_portable!(atan_hw::<true>(x), atan_portable::<true>(x))
}

/// Returns `atan(x)/pi`, correctly rounded, as a `const fn`.
///
/// The same function as [`atan_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn atan_pi_const(x: f32) -> f32 {
    atan_portable::<true>(x)
}

// ---------------------------------------------------------------------------
// asin, acos and their `pi` forms
// ---------------------------------------------------------------------------

/// Whether `|x|`, with bits `ax`, leaves the general path of the function:
/// for `asin` and its `pi` form, `|x|` below the tiny threshold or `|x| >= 1`;
/// for `acos` and its `pi` form, `|x| >= 1`.
#[inline(always)]
const fn asin_family_is_rare(ax: u32, acos: bool, pi: bool) -> bool {
    let tiny = if acos {
        0
    } else if pi {
        PI_TINY
    } else {
        RAD_TINY
    };
    ax.wrapping_sub(tiny) >= ONE.wrapping_sub(tiny)
}

/// `(c0, m)` with the function `c0 + m asin(a)`: for `|x| <= 1/2`, where
/// `a = x`; otherwise, where `a = sqrt((1 - |x|)/2)`, for `x` of sign `neg`.
/// The radian constants are binary64 roundings of `0`, `±pi/2` and `pi`, and
/// `±1` and `±2`; the `pi` forms divide both by `pi`, the constant term
/// exactly.
#[inline(always)]
const fn asin_family_coeffs(acos: bool, pi: bool, large: bool, neg: bool) -> (f64, f64) {
    let (c0, m) = match (acos, large, neg) {
        // asin(x) and pi/2 - asin(x), with a = x carrying the sign.
        (false, false, _) => (0.0, 1.0),
        (true, false, _) => (0.5, -1.0),
        // asin(|x|) = pi/2 - 2 asin(a), with the sign of x.
        (false, true, false) => (0.5, -2.0),
        (false, true, true) => (-0.5, 2.0),
        // acos(|x|) = 2 asin(a), and acos(-|x|) = pi - 2 asin(a).
        (true, true, false) => (0.0, 2.0),
        (true, true, true) => (1.0, -2.0),
    };
    // c0 is in units of pi.
    if pi {
        (c0, m * INV_PI_HI)
    } else {
        (c0 * PI_HI, m)
    }
}

/// `p(z)` of the fast polynomial, `asin(a) ~ a (1 + z p(z))`, by Estrin's
/// scheme.
#[inline(always)]
const fn asin_poly_portable(z: f64) -> f64 {
    let p = &ASIN_FAST;
    let z2 = z * z;
    let z4 = z2 * z2;
    let z8 = z4 * z4;
    let f0 = (p[0] + p[1] * z) + (p[2] + p[3] * z) * z2;
    let f1 = (p[4] + p[5] * z) + (p[6] + p[7] * z) * z2;
    let f2 = (p[8] + p[9] * z) + p[10] * z2;
    (f0 + f1 * z4) + f2 * z8
}

/// `z = (1 - |x|)/2` for `|x| > 1/2` with bits `ax`, exactly: `1 - |x|` by
/// Sterbenz's lemma, and the halving.
#[inline(always)]
const fn asin_family_z_large(ax: u32) -> f64 {
    0.5 - 0.5 * f32::from_bits(ax) as f64
}

/// The `asin` family's fast path for `x` with bits `ux`, `|x|` in the general
/// range, from the reduced argument `a` and `z`, which is `a^2` (exactly the
/// square of the exact square root behind `a` for `|x| > 1/2`): `y ~ c0 +
/// m asin(a)`, before the rounding test.
#[inline(always)]
const fn asin_family_fast_from(ux: u32, acos: bool, pi: bool, a: f64, z: f64) -> f64 {
    let large = (ux & 0x7fff_ffff) > HALF;
    let (c0, m) = asin_family_coeffs(acos, pi, large, ux >> 31 != 0);
    let w = 1.0 + z * asin_poly_portable(z);
    c0 + (m * a) * w
}

/// The `asin` family's portable fast path for `x` with bits `ux`, `|x|` in the
/// general range: `y ~ c0 + m asin(a)`, before the rounding test.
#[inline(always)]
const fn asin_family_fast_portable(ux: u32, acos: bool, pi: bool) -> f64 {
    let ax = ux & 0x7fff_ffff;
    let (a, z) = if ax > HALF {
        let z = asin_family_z_large(ax);
        (sqrt_f64(z), z)
    } else {
        let x = f32::from_bits(ux) as f64;
        (x, x * x)
    };
    asin_family_fast_from(ux, acos, pi, a, z)
}

#[inline(always)]
const fn asin_family_portable<const ACOS: bool, const PI_FORM: bool>(x: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if asin_family_is_rare(ax, ACOS, PI_FORM) {
        return asin_family_rare(x, ACOS, PI_FORM);
    }
    let y = asin_family_fast_portable(x.to_bits(), ACOS, PI_FORM);
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => asin_family_accurate(x.to_bits(), ACOS, PI_FORM),
    }
}

with_sqrt_hw! {
    /// [`asin_family_portable`] with the hardware square root, which returns
    /// the same bits as [`sqrt_f64`]: every other operation is the portable
    /// path's, in the same order, so the result is the same for every input.
    #[inline(always)]
    fn asin_family_sqrt_hw<const ACOS: bool, const PI_FORM: bool>(x: f32) -> f32 {
        let ux = x.to_bits();
        let ax = ux & 0x7fff_ffff;
        if asin_family_is_rare(ax, ACOS, PI_FORM) {
            return asin_family_rare(x, ACOS, PI_FORM);
        }
        let (a, z) = if ax > HALF {
            let z = asin_family_z_large(ax);
            (crate::common::hw::sqrt(z), z)
        } else {
            let x = x as f64;
            (x, x * x)
        };
        let y = asin_family_fast_from(ux, ACOS, PI_FORM, a, z);
        match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
            Some(result) => result,
            None => asin_family_accurate(ux, ACOS, PI_FORM),
        }
    }
}

with_hw! {
    /// [`asin_poly_portable`] with hardware fused multiply-add.
    #[inline(always)]
    fn asin_poly_hw(z: f64) -> f64 {
        use crate::common::hw::fma;
        let p = &ASIN_FAST;
        let z2 = z * z;
        let z4 = z2 * z2;
        let z8 = z4 * z4;
        let f0 = fma(fma(p[3], z, p[2]), z2, fma(p[1], z, p[0]));
        let f1 = fma(fma(p[7], z, p[6]), z2, fma(p[5], z, p[4]));
        let f2 = fma(p[10], z2, fma(p[9], z, p[8]));
        fma(f2, z8, fma(f1, z4, f0))
    }

    /// [`asin_family_portable`] with hardware fused multiply-add and square
    /// root. Both reductions are computed and one selected, so the range of
    /// `|x|` costs no branch.
    #[inline(always)]
    fn asin_family_hw<const ACOS: bool, const PI_FORM: bool>(x: f32) -> f32 {
        use crate::common::hw::{fma, sqrt};
        let ux = x.to_bits();
        let ax = ux & 0x7fff_ffff;
        if asin_family_is_rare(ax, ACOS, PI_FORM) {
            return asin_family_rare(x, ACOS, PI_FORM);
        }
        let large = ax > HALF;
        let (c0, m) = asin_family_coeffs(ACOS, PI_FORM, large, ux >> 31 != 0);
        let xd = x as f64;
        // Exact, as on the portable path.
        let z_large = fma(-0.5, f32::from_bits(ax) as f64, 0.5);
        let z = if large { z_large } else { xd * xd };
        let a = if large { sqrt(z_large) } else { xd };
        let w = fma(z, asin_poly_hw(z), 1.0);
        let y = fma(m * a, w, c0);
        match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
            Some(result) => result,
            None => asin_family_accurate(ux, ACOS, PI_FORM),
        }
    }
}

/// The `asin` family outside its general range: NaN, `|x| >= 1`, and for
/// `asin` and `asin_pi` tiny `|x|`.
#[cold]
#[inline(never)]
const fn asin_family_rare(x: f32, acos: bool, pi: bool) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    let sign = ux & 0x8000_0000;
    if ax > INF {
        quiet_f32(x)
    } else if ax > ONE {
        F32_DOMAIN_NAN
    } else if ax == ONE {
        match (acos, pi, sign != 0) {
            (false, false, _) => flip(core::f32::consts::FRAC_PI_2, sign),
            (false, true, _) => flip(0.5, sign),
            (true, _, false) => 0.0,
            (true, false, true) => core::f32::consts::PI,
            (true, true, true) => 1.0,
        }
    } else if !pi || ax == 0 {
        // asin(x) for |x| < 2^-12 rounds to x: asin(x) - x < |x|^3/6 (1 +
        // 2^-20), under half the spacing of f32 values above |x|.
        x
    } else {
        tiny_over_pi(x)
    }
}

/// `x/pi` rounded, for the `pi` forms of `asin` and `atan` at
/// `0 < |x| < 2^-124`. Their results lie within `x^2/3 < 2^-249` of `x/pi`,
/// relative, and the double-double product is exact to `2^-105`, so they
/// round alike unless `x/pi` lies within `2^-104` of a midpoint, relative.
/// With `x = n 2^-149`, `n < 2^25`, the midpoints are the multiples of
/// `2^-150`, and `x/pi` lies `2^-150 dist(2n/pi, Z)` from the nearest, which
/// is at least `2^-150 2^-25.3` (at `n = 5419351`, a denominator of a
/// convergent of `2/pi`), far more than `2^-104 x/pi < 2^-229`. Subnormal
/// results included.
#[cold]
#[inline(never)]
const fn tiny_over_pi(x: f32) -> f32 {
    f32_nearest(dd::mul_f64(Dd::from_pair(INV_PI), x as f64))
}

/// `sin(y)` and `cos(y)` in double-double for `0 <= y <= pi/2 (1 + 2^-40)`,
/// from the trigonometric functions' kernel: `j = round(32 y/pi)` and
/// `t = y - j pi/32` in double-double.
const fn sin_cos_of(y: f64) -> (Dd, Dd) {
    let shifted = y * INV_PI_32 + SHIFT;
    let k = shifted - SHIFT;
    let j = shifted.to_bits() as usize & 63;
    // k pi/32 to 2^-104 relative, k <= 16: the reduction's error is under
    // 2^-104.2 absolute, and nothing for k = 0.
    let kp = dd::mul_f64(PI_32, k);
    let t = dd::add_f64(
        Dd {
            hi: -kp.hi,
            lo: -kp.lo,
        },
        y,
    );
    let sc = sin_cos_dd(t);
    (eval_dd(j, sc), eval_dd(j.wrapping_add(16), sc))
}

/// `asin(a)` in double-double for `0 <= a <= 1/2`, from `y0` within 2^-48 of
/// it, relative: one Newton step `y0 - (sin(y0) - a)/cos(y0)`, which leaves
/// `tan(y) e^2/2 < 2^-97` relative for an error `e` of `y0`, plus the
/// evaluation's error, under 2^-97.
const fn asin_dd(a: Dd, y0: f64) -> Dd {
    let (s, c) = sin_cos_of(y0);
    let r = dd::add(
        s,
        Dd {
            hi: -a.hi,
            lo: -a.lo,
        },
    );
    dd::fast_two_sum(y0, -(r.hi / c.hi))
}

/// The `asin` family's accurate path for `x` with bits `ux`, in its general
/// range: relative error under 2^-95 before rounding.
#[cold]
#[inline(never)]
const fn asin_family_accurate(ux: u32, acos: bool, pi: bool) -> f32 {
    let ax = ux & 0x7fff_ffff;
    let large = ax > HALF;
    let neg = ux >> 31 != 0;
    let xa = f32::from_bits(ax) as f64;
    // a = |x|, or sqrt(z) in double-double: z - hi^2 is exact (TwoProduct and
    // Sterbenz's lemma), and the correction hi + (z - hi^2)/(2 hi) leaves
    // under 2^-104 relative.
    let a = if large {
        let z = 0.5 - 0.5 * xa;
        let hi = sqrt_f64(z);
        let sq = dd::two_prod(hi, hi);
        dd::fast_two_sum(hi, ((z - sq.hi) - sq.lo) / (2.0 * hi))
    } else {
        Dd::from_f64(xa)
    };
    // The fast path's asin(a), recomputed here so that this path depends on
    // x alone.
    let z = if large { 0.5 - 0.5 * xa } else { xa * xa };
    let y0 = a.hi * (1.0 + z * asin_poly_portable(z));
    let r = asin_dd(a, y0);
    // c0 + m asin(a) in radians, with a = |x| carrying no sign: m and c0 for
    // |x| <= 1/2 take the sign of x here.
    let (c0, m) = match (acos, large, neg) {
        (false, false, false) => (Dd::from_f64(0.0), 1.0),
        (false, false, true) => (Dd::from_f64(0.0), -1.0),
        (true, false, false) => (PI_2_DD, -1.0),
        (true, false, true) => (PI_2_DD, 1.0),
        (false, true, false) => (PI_2_DD, -2.0),
        (false, true, true) => (
            Dd {
                hi: -PI_2_DD.hi,
                lo: -PI_2_DD.lo,
            },
            2.0,
        ),
        (true, true, false) => (Dd::from_f64(0.0), 2.0),
        (true, true, true) => (PI_DD, -2.0),
    };
    let y = dd::add(c0, r.scale(m));
    f32_nearest(if pi {
        dd::mul(y, Dd::from_pair(INV_PI))
    } else {
        y
    })
}

// ---------------------------------------------------------------------------
// atan and atan_pi
// ---------------------------------------------------------------------------

/// The anchor for `x` with bits `ux`: its index into [`ATAN_P`], [`ATAN_Q`]
/// and [`ATAN_BASE`], the entries from 34 on for negative `x`.
#[inline(always)]
pub(super) const fn atan_anchor(ux: u32) -> usize {
    let c = (ux & 0x7fff_ffff) >> 18;
    let cell = if c < ATAN_CELL_FIRST {
        0
    } else if c.wrapping_sub(ATAN_CELL_FIRST) > ATAN_CELL_LAST {
        ATAN_CELL_LAST
    } else {
        c.wrapping_sub(ATAN_CELL_FIRST)
    };
    // Every entry is below 34 (a unit test checks); the bound lets the
    // compiler see the indices in range.
    let b = ATAN_CELL[cell as usize] as usize;
    let b = if b > 33 { 33 } else { b };
    b.wrapping_add(((ux >> 31) as usize).wrapping_mul(34))
}

/// The fast path's `atan(x)` in radians, for `2^-124 <= |x| < inf`.
///
/// `t = (p x - q)/(q x + p)` with `(p, q) = (1, a)` or `(a', 1)` for
/// `a' = 1/a`; both products and both sums are exact (see
/// `docs/functions/f32-atan.md`), so `t` has a single rounding.
#[inline(always)]
const fn atan_fast_portable(x: f32) -> f64 {
    let b = atan_anchor(x.to_bits());
    let (p, q) = (ATAN_P[b], ATAN_Q[b]);
    let xd = x as f64;
    let t = (p * xd - q) / (q * xd + p);
    let z = t * t;
    let c = &ATAN_FAST;
    let poly = (c[0] + c[1] * z) + (c[2] + c[3] * z) * (z * z);
    (ATAN_BASE[b] + t) + (t * z) * poly
}

#[inline(always)]
const fn atan_portable<const PI_FORM: bool>(x: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    let tiny = if PI_FORM { PI_TINY } else { RAD_TINY };
    if ax.wrapping_sub(tiny) >= INF.wrapping_sub(tiny) {
        return atan_rare(x, PI_FORM);
    }
    let y = atan_fast_portable(x);
    let y = if PI_FORM { y * INV_PI_HI } else { y };
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => atan_accurate(x.to_bits(), PI_FORM),
    }
}

with_hw! {
    /// [`atan_portable`] with hardware fused multiply-add. The products in
    /// `t` are exact, so it is the same `t`.
    #[inline(always)]
    fn atan_hw<const PI_FORM: bool>(x: f32) -> f32 {
        use crate::common::hw::fma;
        let ax = x.to_bits() & 0x7fff_ffff;
        let tiny = if PI_FORM { PI_TINY } else { RAD_TINY };
        if ax.wrapping_sub(tiny) >= INF.wrapping_sub(tiny) {
            return atan_rare(x, PI_FORM);
        }
        let b = atan_anchor(x.to_bits());
        let (p, q) = (ATAN_P[b], ATAN_Q[b]);
        let xd = x as f64;
        let t = fma(p, xd, -q) / fma(q, xd, p);
        let z = t * t;
        let c = &ATAN_FAST;
        let poly = fma(fma(c[3], z, c[2]), z * z, fma(c[1], z, c[0]));
        let y = fma(t * z, poly, ATAN_BASE[b] + t);
        let y = if PI_FORM { y * INV_PI_HI } else { y };
        match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
            Some(result) => result,
            None => atan_accurate(x.to_bits(), PI_FORM),
        }
    }
}

/// `atan` and `atan_pi` outside their general range: NaN, infinities, and
/// tiny `|x|`.
#[cold]
#[inline(never)]
const fn atan_rare(x: f32, pi: bool) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    let sign = ux & 0x8000_0000;
    if ax > INF {
        quiet_f32(x)
    } else if ax == INF {
        flip(
            if pi {
                0.5
            } else {
                core::f32::consts::FRAC_PI_2
            },
            sign,
        )
    } else if !pi || ax == 0 {
        // atan(x) for |x| < 2^-12 rounds to x: x - atan(x) < |x|^3/3, under
        // half the spacing of f32 values below |x|.
        x
    } else {
        tiny_over_pi(x)
    }
}

/// `atan(|x|)` in double-double for `0 < |x| < inf`, from `y0` within 2^-48
/// of it, relative: one Newton step on `f(y) = sin(y) - |x| cos(y)`. The
/// correction `f(y0)/f'(y0)` is exactly `tan(y0 - y)` for the true `y`, so
/// the step leaves `(y0 - y)^3/3`; the evaluation's error, divided by `f'`,
/// is under `2^-97 sin(y0 + y)`, so under 2^-96 relative in all.
const fn atan_dd(xa: f64, y0: f64) -> Dd {
    let (s, c) = sin_cos_of(y0);
    let xc = dd::mul_f64(c, xa);
    let f = dd::add(
        s,
        Dd {
            hi: -xc.hi,
            lo: -xc.lo,
        },
    );
    let df = c.hi + xa * s.hi;
    dd::fast_two_sum(y0, -(f.hi / df))
}

/// The accurate path of `atan` and `atan_pi` for `x` with bits `ux`, in the
/// general range: relative error under 2^-95 before rounding.
#[cold]
#[inline(never)]
const fn atan_accurate(ux: u32, pi: bool) -> f32 {
    let ax = ux & 0x7fff_ffff;
    let xa = f32::from_bits(ax);
    let y = atan_dd(xa as f64, atan_fast_portable(xa));
    let y = if pi {
        dd::mul(y, Dd::from_pair(INV_PI))
    } else {
        y
    };
    flip(f32_nearest(y), ux & 0x8000_0000)
}

/// `atan(base + t)`'s reference for the fast paths' tests: `base + atan(t)`
/// as a double-double, with `atan(t)` from its Taylor series, accurate to
/// about a unit of `t` for `|t| < 2^-4`.
#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
pub(super) fn atan_reference(base: f64, t: f64) -> (f64, f64) {
    let z = t * t;
    let mut sum = 0.0;
    for n in (1..12).rev() {
        let term = 1.0 / f64::from(2 * n + 1);
        sum = (if n % 2 == 0 { term } else { -term }) + z * sum;
    }
    let at = t + t * z * sum;
    let hi = base + at;
    // |base| >= |at| unless base is 0, so this sum is exact.
    (hi, (base - hi) + at)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;

    type F = fn(f32) -> f32;

    /// The portable fast path's `atan(x)` is within the error analysis's
    /// bound, 7.02 units of 2^-53 relative, of `atan(a) + atan(t)`. The sweep
    /// over `x` from 2^-12 to 2^12 of both signs reaches the edges of every
    /// cell, where `|t|` and the polynomial's higher terms are largest.
    #[test]
    fn fast_atan_within_its_bound() {
        let u = f64::EPSILON / 2.0;
        let (lo, hi) = (0x3980_0000_u32, 0x4580_0000_u32); // 2^-12 and 2^12
        let step = if cfg!(miri) { 1 << 20 } else { 1 << 9 };
        let mut largest_t: f64 = 0.0;
        for bits in (lo..hi).step_by(step).chain([0x3f80_0000, 0x3f7f_ffff]) {
            for x in [f32::from_bits(bits), -f32::from_bits(bits)] {
                let b = atan_anchor(x.to_bits());
                let (p, q) = (ATAN_P[b], ATAN_Q[b]);
                let xd = f64::from(x);
                let t = (p * xd - q) / (q * xd + p);
                largest_t = largest_t.max(t.abs());
                let (want_hi, want_lo) = atan_reference(ATAN_BASE[b], t);
                let err = ((atan_fast_portable(x) - want_hi) - want_lo).abs();
                assert!(
                    err <= 7.5 * u * want_hi.abs(),
                    "atan({x:e}): {err:e} at b = {b}"
                );
            }
        }
        assert!(cfg!(miri) || largest_t > 0.03, "{largest_t}");
    }

    /// Each function with its `const` twin.
    const PAIRS: [(&str, F, F); 6] = [
        ("asin", asin, |x| asin_const(x)),
        ("acos", acos, |x| acos_const(x)),
        ("atan", atan, |x| atan_const(x)),
        ("asin_pi", asin_pi, |x| asin_pi_const(x)),
        ("acos_pi", acos_pi, |x| acos_pi_const(x)),
        ("atan_pi", atan_pi, |x| atan_pi_const(x)),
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

    /// The anchor table's entries are in range, as [`atan_anchor`] assumes.
    #[test]
    fn anchors_are_in_range() {
        assert!(ATAN_CELL.iter().all(|&b| b < 34));
        assert_eq!(ATAN_CELL[ATAN_CELL_LAST as usize], 17);
    }

    #[test]
    fn special_values() {
        let nan = f32::from_bits(0x7f80_0001);
        let neg_nan = f32::from_bits(0xffc0_1234);
        for (name, f, g) in PAIRS {
            for f in [f, g] {
                assert_eq!(f(nan).to_bits(), 0x7fc0_0001, "{name}");
                assert_eq!(f(neg_nan).to_bits(), 0xffc0_1234, "{name}");
            }
        }
        let half_pi = core::f32::consts::FRAC_PI_2;
        let pi = core::f32::consts::PI;
        for f in [asin, acos, asin_pi, acos_pi] {
            for x in [f32::INFINITY, f32::NEG_INFINITY, 1.0 + f32::EPSILON, -2.0] {
                assert_eq!(f(x).to_bits(), 0x7fc0_0000, "{x}");
            }
        }
        assert_eq!(asin(1.0), half_pi);
        assert_eq!(asin(-1.0), -half_pi);
        assert_eq!(acos(1.0).to_bits(), 0);
        assert_eq!(acos(-1.0), pi);
        assert_eq!(acos(0.0), half_pi);
        assert_eq!(acos(-0.0), half_pi);
        assert_eq!(asin_pi(1.0), 0.5);
        assert_eq!(asin_pi(-1.0), -0.5);
        assert_eq!(acos_pi(1.0).to_bits(), 0);
        assert_eq!(acos_pi(-1.0), 1.0);
        assert_eq!(acos_pi(0.0), 0.5);
        assert_eq!(acos_pi(-0.0), 0.5);
        assert_eq!(atan(f32::INFINITY), half_pi);
        assert_eq!(atan(f32::NEG_INFINITY), -half_pi);
        assert_eq!(atan_pi(f32::INFINITY), 0.5);
        assert_eq!(atan_pi(f32::NEG_INFINITY), -0.5);
        assert_eq!(atan_pi(1.0), 0.25);
        assert_eq!(atan_pi(-1.0), -0.25);
        assert_eq!(atan(f32::MAX), half_pi);
        for f in [asin, atan, asin_pi, atan_pi] {
            assert_eq!(f(0.0).to_bits(), 0);
            assert_eq!(f(-0.0).to_bits(), 0x8000_0000);
        }
    }

    /// Below `2^-12`, `asin(x)` and `atan(x)` are `x`; the first input above
    /// takes the general path to the same answer.
    #[test]
    fn tiny_radians() {
        for bits in [1, 0x0080_0000, 0x3000_0000, 0x397f_ffff, 0x3980_0000] {
            let x = f32::from_bits(bits);
            for x in [x, -x] {
                assert_eq!(asin(x), x);
                assert_eq!(atan(x), x);
                assert_eq!(asin_const(x), x);
                assert_eq!(atan_const(x), x);
            }
        }
    }

    /// Below `2^-124`, the `pi` forms round like `x/pi`, including to
    /// subnormal results.
    #[test]
    fn tiny_pi() {
        // 2^-149/pi rounds to 0 (it is below 2^-150), 4 * 2^-149 / pi to 1.
        assert_eq!(asin_pi(f32::from_bits(1)).to_bits(), 0);
        assert_eq!(atan_pi(f32::from_bits(4)).to_bits(), 1);
        assert_eq!(atan_pi(-f32::from_bits(4)).to_bits(), 0x8000_0001);
        for bits in [0x0017_ffff, 0x017f_ffff, 0x0180_0000] {
            let x = f32::from_bits(bits);
            let want = (x as f64 / core::f64::consts::PI) as f32;
            assert_eq!(asin_pi(x), want, "{x:e}");
            assert_eq!(atan_pi_const(-x), -want, "{x:e}");
        }
    }

    /// Values from MPFR (and mpmath).
    #[test]
    fn known_values() {
        // (x, asin, acos, atan, asin_pi, acos_pi, atan_pi), as bits.
        let cases: [[u32; 7]; 6] = [
            // 1/2, at the switch of reduction
            [
                0x3f00_0000,
                0x3f06_0a92,
                0x3f86_0a92,
                0x3eed_6338,
                0x3e2a_aaab,
                0x3eaa_aaab,
                0x3e17_2029,
            ],
            // 1/2 + 2^-24, just above it
            [
                0x3f00_0001,
                0x3f06_0a93,
                0x3f86_0a91,
                0x3eed_633a,
                0x3e2a_aaac,
                0x3eaa_aaaa,
                0x3e17_202a,
            ],
            // 1 - 2^-24
            [
                0x3f7f_ffff,
                0x3fc9_048a,
                0x39b5_04f3,
                0x3f49_0fda,
                0x3eff_f198,
                0x38e6_7b21,
                0x3e7f_ffff,
            ],
            // 1/4
            [
                0x3e80_0000,
                0x3e81_5f4e,
                0x3fa8_b807,
                0x3e7a_dbb0,
                0x3da4_b8d0,
                0x3ed6_d1cc,
                0x3d9f_b386,
            ],
            // RN(1/sqrt(2)): asin_pi and acos_pi round to 1/4
            [
                0x3f35_04f3,
                0x3f49_0fda,
                0x3f49_0fdb,
                0x3f1d_9014,
                0x3e80_0000,
                0x3e80_0000,
                0x3e48_9d7d,
            ],
            // 2^23 + 1, past every anchor
            [
                0x4b00_0001,
                0x7fc0_0000,
                0x7fc0_0000,
                0x3fc9_0fda,
                0x7fc0_0000,
                0x7fc0_0000,
                0x3eff_ffff,
            ],
        ];
        let funcs: [(&str, F, F); 6] = [PAIRS[0], PAIRS[1], PAIRS[2], PAIRS[3], PAIRS[4], PAIRS[5]];
        for case in cases {
            let x = f32::from_bits(case[0]);
            for ((name, f, g), want) in funcs.iter().zip(&case[1..]) {
                for f in [f, g] {
                    assert_eq!(f(x).to_bits(), *want, "{name}({x:e})");
                }
            }
            // The odd functions at -x.
            for (i, (name, f, g)) in funcs.iter().enumerate() {
                if matches!(i, 0 | 2 | 3 | 5) && case[i + 1] != 0x7fc0_0000 {
                    for f in [f, g] {
                        assert_eq!(
                            f(-x).to_bits(),
                            case[i + 1] ^ 0x8000_0000,
                            "{name}({:e})",
                            -x
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn is_const() {
        const HALF_PI: f32 = asin_const(1.0);
        const QUARTER: f32 = atan_pi_const(1.0);
        const HALF: f32 = acos_pi_const(0.0);
        assert_eq!(HALF_PI, core::f32::consts::FRAC_PI_2);
        assert_eq!(QUARTER, 0.25);
        assert_eq!(HALF, 0.5);
    }
}
