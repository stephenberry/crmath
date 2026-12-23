//! Inverse hyperbolic functions: `asinh`, `acosh` and `atanh`.
//!
//! Each is a logarithm of an argument formed without cancellation, for
//! `a = |x|`:
//!
//! ```text
//! asinh(a) = ln(1 + t),     t = a + (sqrt(1 + a^2) - 1)
//! acosh(a) = ln(1 + t),     t = d + sqrt(d (d + 2)),  d = a - 1
//! atanh(a) = ln(1 + t)/2,   t = 2a/(1 - a)
//! ```
//!
//! with `t` a double-double and `ln(1 + t)` from `ln_1p`'s reduction, tables
//! and polynomial. Below `2^-13`, `asinh` and `atanh` take their Taylor
//! series instead, and from `2^28`, `asinh` and `acosh` take
//! `ln(2a) ± 1/(4a^2)`. Where the rounding test fails, the accurate path
//! forms `t` in fixed point from the exact input and takes `ln(1 + t)` there.
//! See `docs/functions/f64-asinh-acosh-atanh.md`.

use super::log::{Fast, fast_ln, ln_1p_fixed_of, ln_1p_fixed_of_err, reduce_1p_dd, reduce_dd};
use super::trig::round_within;
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::sqrt;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction bits of a binary64.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// Which function a shared path computes.
const ASINH: u8 = 0;
const ACOSH: u8 = 1;
const ATANH: u8 = 2;

/// The bits of `2^-26`. Below it in magnitude, `asinh(x)` rounds to `x`:
/// `x - asinh(x) < x^3/6` lies under `2^-54.58 |x|`, less than half the
/// spacing of `f64` values below `x`, even where `x` is a power of 2.
const ASINH_TINY: u64 = 0x3e50_0000_0000_0000;

/// The bits of `2^-27`. Below it in magnitude, `atanh(x)` rounds to `x`:
/// `atanh(x) - x < x^3/3 (1 + 2^-50)` lies under `2^-55.58 |x|`, less than
/// half the spacing of `f64` values above `x`.
const ATANH_TINY: u64 = 0x3e40_0000_0000_0000;

/// The bits of `2^-13`. Below it, `asinh` and `atanh` take their Taylor
/// series in `x`.
const SERIES: u64 = 0x3f20_0000_0000_0000;

/// The bits of `2^28`. From it on, `asinh` and `acosh` take
/// `ln(a ± 1/(4a)) + ln 2 = ln(2a) ± 1/(4a^2) - 1/(32 a^4)`, within
/// `1/(16 a^4) < 2^-116` of the functions, which are over 20.
const BIG: u64 = 0x41b0_0000_0000_0000;

/// The series' error bound relative to `|x|`: `2^-76`, above the `2^-77.9`
/// of the error analysis.
const SERIES_ERR: f64 = f64::from_bits((1023 - 76) << 52);

/// The Taylor coefficients of `asinh(x)/x - 1` and `atanh(x)/x - 1` in
/// `x^2`, rounded to nearest: `-1/6, 3/40, -5/112` and `1/3, 1/5, 1/7`.
const ASINH_C: [f64; 3] = [-1.0 / 6.0, 3.0 / 40.0, -5.0 / 112.0];
const ATANH_C: [f64; 3] = [1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0];

/// Returns the inverse hyperbolic sine of `x`, correctly rounded.
///
/// Replaces [`f64::asinh`](https://doc.rust-lang.org/std/primitive.f64.html#method.asinh).
/// [`asinh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±inf` | `x` |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-26` | `x` |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// `asinh(|x|) = ln(1 + t)` with `t = |x| + (sqrt(1 + x^2) - 1)` as a
/// double-double, and `ln_1p`'s reduction, tables and polynomial; below
/// `2^-13` its Taylor series, and from `2^28` `ln(2|x|) + 1/(4x^2)`. If the
/// rounding test fails, `t` and `ln(1 + t)` are computed in 126-bit fixed
/// point from the exact input, and in 382-bit fixed point where that cannot
/// decide. On AArch64 the fast path uses the hardware's fused multiply-add
/// and square root; on x86, x86-64 and WebAssembly with `simd128`, only its
/// square root, which returns the portable square root's bits; elsewhere,
/// and in [`asinh_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn asinh(x: f64) -> f64 {
    hw_or_portable!(
        general_hw::<ASINH>(x),
        general_sqrt_hw::<ASINH>(x),
        asinh_const(x)
    )
}

/// Returns the inverse hyperbolic sine of `x`, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`asinh`], with the same result for every input, on
/// the portable path.
#[must_use]
#[inline]
pub const fn asinh_const(x: f64) -> f64 {
    general::<ASINH>(x)
}

/// Returns the inverse hyperbolic cosine of `x`, correctly rounded.
///
/// Replaces [`f64::acosh`](https://doc.rust-lang.org/std/primitive.f64.html#method.acosh).
/// [`acosh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `1` | `+0` |
/// | `+inf` | `+inf` |
/// | `x < 1`, `-inf` included | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// The result is exact only at 1.
///
/// # Method
///
/// `acosh(x) = ln(1 + t)` with `t = d + sqrt(d (d + 2))` and `d = x - 1`,
/// exact, as a double-double, and `ln_1p`'s reduction, tables and
/// polynomial; from `2^28`, `ln(2x) - 1/(4x^2)`. If the rounding test fails,
/// `t` and `ln(1 + t)` are computed in fixed point from the exact input. The
/// paths are those of [`asinh`].
#[must_use]
#[inline]
pub fn acosh(x: f64) -> f64 {
    hw_or_portable!(
        general_hw::<ACOSH>(x),
        general_sqrt_hw::<ACOSH>(x),
        acosh_const(x)
    )
}

/// Returns the inverse hyperbolic cosine of `x`, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`acosh`], with the same result for every input, on
/// the portable path.
#[must_use]
#[inline]
pub const fn acosh_const(x: f64) -> f64 {
    general::<ACOSH>(x)
}

/// Returns the inverse hyperbolic tangent of `x`, correctly rounded.
///
/// Replaces [`f64::atanh`](https://doc.rust-lang.org/std/primitive.f64.html#method.atanh).
/// [`atanh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±1` | `±inf` |
/// | `\|x\| > 1`, `±inf` included | NaN (domain error) |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-27` | `x` |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// `atanh(|x|) = ln(1 + t)/2` with `t = 2|x|/(1 - |x|)` as a double-double,
/// and `ln_1p`'s reduction, tables and polynomial; below `2^-13`, its Taylor
/// series. If the rounding test fails, `t` and `ln(1 + t)` are computed in
/// fixed point from the exact input. On AArch64 the fast path uses the
/// hardware's fused multiply-add; elsewhere, and in [`atanh_const`], only
/// binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn atanh(x: f64) -> f64 {
    hw_or_portable!(general_hw::<ATANH>(x), atanh_const(x))
}

/// Returns the inverse hyperbolic tangent of `x`, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`atanh`], with the same result for every input, on
/// the portable path.
#[must_use]
#[inline]
pub const fn atanh_const(x: f64) -> f64 {
    general::<ATANH>(x)
}

/// The bits that pick `KIND`'s path for `x`, those of `|x|` for the odd
/// functions and of `x` for `acosh`, and whether `x` lies off its general
/// path: `[2^-26, inf)`, `(1, inf)` and `[2^-27, 1)`, each tested with one
/// comparison.
#[inline(always)]
const fn classify<const KIND: u8>(x: f64) -> (u64, bool) {
    let (u, low, high) = match KIND {
        ASINH => (x.to_bits() & !SIGN, ASINH_TINY, INF),
        ACOSH => (x.to_bits(), ONE.wrapping_add(1), INF),
        _ => (x.to_bits() & !SIGN, ATANH_TINY, ONE),
    };
    (u, u.wrapping_sub(low) >= high.wrapping_sub(low))
}

/// `KIND` of `x` on the portable path.
#[inline(always)]
const fn general<const KIND: u8>(x: f64) -> f64 {
    let (u, is_rare) = classify::<KIND>(x);
    if is_rare {
        return rare(x, KIND);
    }
    finish(value::<KIND>(f64::from_bits(u)), x, KIND)
}

/// The fast path's value of `KIND` at `a`, `|x|` or `x` on its general
/// path, from binary64 and integer arithmetic alone.
#[inline(always)]
const fn value<const KIND: u8>(a: f64) -> Fast {
    let u = a.to_bits();
    match KIND {
        ASINH if u < SERIES => series(a, ASINH_C),
        ATANH if u < SERIES => series(a, ATANH_C),
        ATANH => half(fast_ln(reduce_1p_dd_of(atanh_t(a)))),
        ASINH if u < BIG => {
            let y = asinh_square(a);
            let sh = sqrt_f64(y.hi);
            fast_ln(reduce_1p_dd_of(asinh_t(a, sh, sqrt_lo(y, sh))))
        }
        ACOSH if u < BIG => {
            let d = a - 1.0;
            let y = acosh_square(d);
            let sh = sqrt_f64(y.hi);
            fast_ln(reduce_1p_dd_of(acosh_t(d, sh, sqrt_lo(y, sh))))
        }
        _ => fast_ln(reduce_dd(a, big_correction::<KIND>(a), 1)),
    }
}

/// The low part `±1/(4a)` of the argument `a ± 1/(4a)` of the logarithm
/// for `a >= 2^28` ([`BIG`]): `+` for `asinh`, `-` for `acosh`.
#[inline(always)]
const fn big_correction<const KIND: u8>(a: f64) -> f64 {
    if KIND == ASINH { 0.25 / a } else { -0.25 / a }
}

/// [`reduce_1p_dd`] for the double-double `t`.
#[inline(always)]
const fn reduce_1p_dd_of(t: Dd) -> super::log::Reduced {
    reduce_1p_dd(t.hi, t.lo)
}

/// Half of a fast value, exactly: its parts and bound are far from the
/// subnormal range.
#[inline(always)]
const fn half(v: Fast) -> Fast {
    Fast {
        hi: v.hi * 0.5,
        lo: v.lo * 0.5,
        err: v.err * 0.5,
    }
}

/// `a (1 + a^2 P(a^2))` for `2^-27 <= a < 2^-13` and the Taylor coefficients
/// `c`, as the unnormalized pair `a + a p`, `p = a^2 (c0 + a^2 (c1 + a^2 c2))`:
/// the next term lies under `2^-107.2 a`, and the evaluation within
/// `2^-78.26 a`; see the docs.
#[inline(always)]
const fn series(a: f64, c: [f64; 3]) -> Fast {
    let a2 = a * a;
    let p = a2 * (c[0] + a2 * (c[1] + a2 * c[2]));
    Fast {
        hi: a,
        lo: a * p,
        err: SERIES_ERR * a,
    }
}

/// `1 + a^2` as a double-double for `2^-13 <= a < 2^28`: `a^2` exactly by
/// TwoProduct, its sum with 1 by TwoSum, and the low parts added with one
/// rounding, under `2^-105 (1 + a^2)`.
#[inline(always)]
const fn asinh_square(a: f64) -> Dd {
    let p = dd::two_prod(a, a);
    let y = dd::two_sum(1.0, p.hi);
    Dd {
        hi: y.hi,
        lo: y.lo + p.lo,
    }
}

/// `d (d + 2) = d^2 + 2d` as a double-double for `2^-52 <= d < 2^28`: as
/// [`asinh_square`], with `2d` exact.
#[inline(always)]
const fn acosh_square(d: f64) -> Dd {
    let p = dd::two_prod(d, d);
    let y = dd::two_sum(2.0 * d, p.hi);
    Dd {
        hi: y.hi,
        lo: y.lo + p.lo,
    }
}

/// The low part of `sqrt(y)` for the double-double `y` and `sh = RN(sqrt(y.hi))`:
/// `(y - sh^2)/(2 sh)`, with `y.hi - sh^2` exact (TwoProduct and Sterbenz's
/// lemma, as `sh^2` lies within `2^-52` of `y.hi`) and `1/(2 sh)` as
/// `sh (1/2)/y.hi`, whose reciprocal needs no square root. It lies under
/// `2^-52 sh`, within `2^-103.4 sh` of `sqrt(y) - sh`.
#[inline(always)]
const fn sqrt_lo(y: Dd, sh: f64) -> f64 {
    let q = dd::two_prod(sh, sh);
    let r = (y.hi - q.hi) - q.lo;
    (r + y.lo) * sh * (0.5 / y.hi)
}

/// `t = a + (sqrt(1 + a^2) - 1)` as a double-double from `y = 1 + a^2` and
/// `sqrt(y) = sh + sl`: `sh - 1` is exact (`sh` in `[1, 2^28]`), its sum with
/// `a` by TwoSum, and `sl` joins the low part with one rounding. Every term
/// is nonnegative.
#[inline(always)]
const fn asinh_t(a: f64, sh: f64, sl: f64) -> Dd {
    let t = dd::two_sum(a, sh - 1.0);
    Dd {
        hi: t.hi,
        lo: t.lo + sl,
    }
}

/// `t = d + sqrt(d (d + 2))` as a double-double from `sqrt(y) = sh + sl`:
/// `d + sh` by TwoSum, and `sl` joins the low part with one rounding.
#[inline(always)]
const fn acosh_t(d: f64, sh: f64, sl: f64) -> Dd {
    let t = dd::two_sum(d, sh);
    Dd {
        hi: t.hi,
        lo: t.lo + sl,
    }
}

/// `t = 2a/(1 - a)` as a double-double for `2^-13 <= a < 1`: `1 - a` exactly
/// by Fast2Sum, `q = RN(2a/(1 - a).hi)`, the remainder `2a - q (1 - a).hi`
/// exact by TwoProduct and Sterbenz's lemma, and the correction
/// `(2a - q (1 - a)) RN(1/(1 - a).hi)` with the reciprocal formed beside the
/// first division. Within `2^-102.9 t`.
#[inline(always)]
const fn atanh_t(a: f64) -> Dd {
    let den = dd::fast_two_sum(1.0, -a);
    let num = 2.0 * a;
    let qh = num / den.hi;
    let rd = 1.0 / den.hi;
    let p = dd::two_prod(qh, den.hi);
    let r = (num - p.hi) - p.lo;
    Dd {
        hi: qh,
        lo: (r - qh * den.lo) * rd,
    }
}

with_sqrt_hw! {
    /// [`general`] with the hardware square root, which returns the same
    /// bits as [`sqrt_f64`]: every other operation is the portable path's,
    /// in the same order, so the result is the same for every input.
    #[inline(always)]
    fn general_sqrt_hw<const KIND: u8>(x: f64) -> f64 {
        let (u, is_rare) = classify::<KIND>(x);
        if is_rare {
            return rare(x, KIND);
        }
        finish(value_sqrt_hw::<KIND>(f64::from_bits(u)), x, KIND)
    }

    /// [`value`] with the hardware square root.
    #[inline(always)]
    fn value_sqrt_hw<const KIND: u8>(a: f64) -> Fast {
        let u = a.to_bits();
        match KIND {
            ASINH if (SERIES..BIG).contains(&u) => {
                let y = asinh_square(a);
                let sh = crate::common::hw::sqrt(y.hi);
                fast_ln(reduce_1p_dd_of(asinh_t(a, sh, sqrt_lo(y, sh))))
            }
            ACOSH if u < BIG => {
                let d = a - 1.0;
                let y = acosh_square(d);
                let sh = crate::common::hw::sqrt(y.hi);
                fast_ln(reduce_1p_dd_of(acosh_t(d, sh, sqrt_lo(y, sh))))
            }
            _ => value::<KIND>(a),
        }
    }
}

with_hw! {
    /// [`general`] with hardware fused multiply-add and square root.
    #[inline(always)]
    fn general_hw<const KIND: u8>(x: f64) -> f64 {
        let (u, is_rare) = classify::<KIND>(x);
        if is_rare {
            return rare(x, KIND);
        }
        finish(value_hw::<KIND>(f64::from_bits(u)), x, KIND)
    }

    /// [`value`] with hardware fused multiply-add and square root: the
    /// exact products and the remainders in one instruction each, and
    /// `ln_1p`'s hardware reduction and evaluation.
    #[inline(always)]
    fn value_hw<const KIND: u8>(a: f64) -> Fast {
        use super::log::{fast_ln_hw, reduce_1p_dd_hw, reduce_dd_hw};
        use crate::common::hw::fma;
        let u = a.to_bits();
        match KIND {
            ASINH if u < SERIES => series_hw(a, ASINH_C),
            ATANH if u < SERIES => series_hw(a, ATANH_C),
            ATANH => {
                let den = dd::fast_two_sum(1.0, -a);
                let num = 2.0 * a;
                let qh = num / den.hi;
                let rd = 1.0 / den.hi;
                let r = fma(-qh, den.hi, num);
                let ql = fma(-qh, den.lo, r) * rd;
                half(fast_ln_hw(reduce_1p_dd_hw(qh, ql)))
            }
            ASINH if u < BIG => {
                let y = square_hw(a, 1.0);
                let sh = crate::common::hw::sqrt(y.hi);
                let t = asinh_t(a, sh, sqrt_lo_hw(y, sh));
                fast_ln_hw(reduce_1p_dd_hw(t.hi, t.lo))
            }
            ACOSH if u < BIG => {
                let d = a - 1.0;
                let y = square_hw(d, 2.0 * d);
                let sh = crate::common::hw::sqrt(y.hi);
                let t = acosh_t(d, sh, sqrt_lo_hw(y, sh));
                fast_ln_hw(reduce_1p_dd_hw(t.hi, t.lo))
            }
            _ => fast_ln_hw(reduce_dd_hw(a, big_correction::<KIND>(a), 1)),
        }
    }

    /// [`series`] with fused multiply-add.
    #[inline(always)]
    fn series_hw(a: f64, c: [f64; 3]) -> Fast {
        use crate::common::hw::fma;
        let a2 = a * a;
        let p = a2 * fma(a2, fma(a2, c[2], c[1]), c[0]);
        Fast {
            hi: a,
            lo: a * p,
            err: SERIES_ERR * a,
        }
    }

    /// `m^2 + s` as a double-double, `m^2` exact by one fused multiply-add,
    /// as [`asinh_square`] (`s = 1`) and [`acosh_square`] (`s = 2d`).
    #[inline(always)]
    fn square_hw(m: f64, s: f64) -> Dd {
        use crate::common::hw::fma;
        let p_hi = m * m;
        let p_lo = fma(m, m, -p_hi);
        let y = dd::two_sum(s, p_hi);
        Dd {
            hi: y.hi,
            lo: y.lo + p_lo,
        }
    }

    /// [`sqrt_lo`] with the remainder `y.hi - sh^2` in one fused
    /// multiply-add, exact.
    #[inline(always)]
    fn sqrt_lo_hw(y: Dd, sh: f64) -> f64 {
        use crate::common::hw::fma;
        let r = fma(-sh, sh, y.hi);
        (r + y.lo) * sh * (0.5 / y.hi)
    }
}

/// The result from the fast value `v`, with the sign of `x` for `asinh` and
/// `atanh`, if the rounding test passes, and the accurate path's otherwise.
#[inline(always)]
const fn finish(v: Fast, x: f64, kind: u8) -> f64 {
    match f64_if_unambiguous(v.hi, v.lo, v.err) {
        Some(r) => {
            let sign = if kind == ACOSH { 0 } else { x.to_bits() & SIGN };
            f64::from_bits(r.to_bits() | sign)
        }
        None => accurate(x, kind),
    }
}

/// The result for `x` off the general path of `kind`: tiny inputs, the
/// domain's ends and outside, infinities and NaNs.
#[cold]
#[inline(never)]
const fn rare(x: f64, kind: u8) -> f64 {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax > INF {
        return quiet_f64(x);
    }
    match kind {
        ASINH => x,
        ACOSH => {
            if ux == ONE {
                0.0
            } else if ux == INF {
                f64::INFINITY
            } else {
                F64_DOMAIN_NAN
            }
        }
        _ => {
            if ax < ATANH_TINY {
                x
            } else if ax == ONE {
                f64::from_bits(INF | (ux & SIGN))
            } else {
                F64_DOMAIN_NAN
            }
        }
    }
}

/// The result of `kind` where the fast path's rounding test failed: from
/// [`fixed_value`] at 126 fractional bits, or at 382 where those cannot
/// decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64, kind: u8) -> f64 {
    let (bits, decided) = fixed_value::<2>(x, kind);
    if decided {
        return f64::from_bits(bits);
    }
    f64::from_bits(fixed_value::<6>(x, kind).0)
}

/// The result of `kind` in `N`-limb fixed point, for `x` on its general
/// path: the bits of its rounding to `f64`, and whether every value within
/// the error bound rounds the same way.
const fn fixed_value<const N: usize>(x: f64, kind: u8) -> (u64, bool) {
    let (value, exp, err) = fixed_parts::<N>(x, kind);
    let negative = kind != ACOSH && x.is_sign_negative();
    round_within(&value, exp, negative, &fixed::add_units(&[0; N], err))
}

/// The result of `kind` for `|x|` in `N`-limb fixed point, as `(V, exp, err)`:
/// within `err` units of `V 2^exp`, either way. `t` lies within `e_t` units
/// of `T 2^tau`, `T` in `[1, 2)`, so within `e_t 2^-F` relatively, and
/// `ln(1 + t)`, whose relative change is at most `t`'s, within that of
/// [`ln_1p_fixed_of`]'s value `V < 4`: `4 e_t` units more than its own
/// bound, and one of margin. `atanh` halves the value by its exponent.
const fn fixed_parts<const N: usize>(x: f64, kind: u8) -> ([u64; N], i32, u64) {
    let ax = x.to_bits() & !SIGN;
    let (t, tau, err_t) = match kind {
        ASINH => asinh_fixed_t::<N>(ax),
        ACOSH => acosh_fixed_t::<N>(ax),
        _ => atanh_fixed_t::<N>(ax),
    };
    let (value, exp) = ln_1p_fixed_of::<N>(&t, tau);
    let err = ln_1p_fixed_of_err::<N>()
        .wrapping_add(err_t.wrapping_mul(4))
        .wrapping_add(1);
    let exp = if kind == ATANH {
        exp.wrapping_sub(1)
    } else {
        exp
    };
    (value, exp, err)
}

/// `|x|` with bits `ax`, normal, as `(A, q)` with `|x| = A 2^q` and `A` in
/// `[1, 2)` in fixed point, exactly.
const fn significand<const N: usize>(ax: u64) -> ([u64; N], i32) {
    let mut limbs = [0; N];
    limbs[0] = (ax & FRAC) | (1 << 52);
    #[allow(clippy::cast_sign_loss, reason = "F > 52")]
    let a = fixed::shl(&limbs, fixed::frac_bits::<N>().wrapping_sub(52) as u32);
    #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
    let q = ((ax >> 52) as i32).wrapping_sub(1023);
    (a, q)
}

/// A nonzero `v` below 4 as `(W, j)` with `v = W 2^j` and `W` in `[1, 2)`:
/// exact when `v < 2`, and otherwise one unit short at most.
const fn normalize<const N: usize>(v: &[u64; N]) -> ([u64; N], i32) {
    let frac_bits = fixed::frac_bits::<N>();
    #[allow(clippy::cast_possible_truncation, reason = "below 64 N")]
    let h = match fixed::highest_bit(v) {
        Some(h) => h as i32,
        None => frac_bits,
    };
    #[allow(clippy::cast_sign_loss, reason = "the sign is tested")]
    let w = if h > frac_bits {
        fixed::shr(v, h.wrapping_sub(frac_bits) as u32)
    } else {
        fixed::shl(v, frac_bits.wrapping_sub(h) as u32)
    };
    (w, h.wrapping_sub(frac_bits))
}

/// `sqrt(u)` for `u` in `[1/4, 4)`, within `2 (SQRT_ERR + 1) = 14` units:
/// from 1 on, `2 sqrt(u/4)`, `u/4` one unit short at most, which moves the
/// square root by under one unit, before the doubling.
const fn sqrt_wide<const N: usize>(u: &[u64; N]) -> [u64; N] {
    let top = N.wrapping_sub(1);
    if u[top] >> 62 == 0 {
        sqrt(u)
    } else {
        fixed::shl(&sqrt(&fixed::shr(u, 2)), 1)
    }
}

/// `t = 2a/(1 - a)` for `atanh`, `a = |x|` on its general path, as
/// `(T, tau, e_t)`: `1 - a` is exact in fixed point (`a >= 2^-27` has no bit
/// below `2^-79`) and normalized to `D 2^j` exactly, and `A/D` in `(1/2, 2)`
/// by [`fixed::div`], one unit short, doubled into `[1, 2)` where below 1:
/// within 2 units.
const fn atanh_fixed_t<const N: usize>(ax: u64) -> ([u64; N], i32, u64) {
    let (a, q) = significand::<N>(ax);
    #[allow(clippy::cast_sign_loss, reason = "q < 0")]
    let one_minus = fixed::sub(&fixed::one::<N>(), &fixed::shr(&a, q.wrapping_neg() as u32));
    let (den, j) = normalize(&one_minus);
    let ratio = fixed::div(&a, &den);
    let tau = q.wrapping_sub(j).wrapping_add(1);
    if fixed::less(&ratio, &fixed::one::<N>()) {
        (fixed::shl(&ratio, 1), tau.wrapping_sub(1), 2)
    } else {
        (ratio, tau, 2)
    }
}

/// `t = a (1 + g)` with `g = a/(1 + sqrt(1 + a^2))` for `asinh`, `a = |x|`
/// on its general path, as `(T, tau, e_t)`, `a = A 2^q` exactly:
///
/// - For `q >= 0`, `g = (A/2)/(2^-(q+1) + sqrt(2^-(2q+2) + (A/2)^2))`, the
///   square root's argument in `[1/4, 5/4)`, its denominator in `[1/2, 1.62)`
///   and `g` in `[0.3, 1)`.
/// - For `q < 0`, `g 2^-q = A/(1 + sqrt(1 + A^2 2^(2q)))`, the denominator in
///   `[2, 2.42)` and `g 2^-q` in `[0.41, 1)`, keeping `g`'s relative
///   precision before the shift.
///
/// The square root is within 14 units, and 2 more for its argument's
/// truncations; the denominator within 17, `g` within `17/0.5 + 1 = 35`,
/// `1 + g` within 36, and `A (1 + g)` in `[1, 4)` within `2 * 36 + 1 = 73`,
/// halved into `[1, 2)` where it reaches 2: under 80 units in all.
const fn asinh_fixed_t<const N: usize>(ax: u64) -> ([u64; N], i32, u64) {
    let (a, q) = significand::<N>(ax);
    let one = fixed::one::<N>();
    let g = if q >= 0 {
        let half_a = fixed::shr(&a, 1);
        #[allow(clippy::cast_sign_loss, reason = "q >= 0")]
        let small = fixed::shr(&one, q.wrapping_mul(2).wrapping_add(2) as u32);
        let root = sqrt_wide(&fixed::add(&fixed::mul(&half_a, &half_a), &small));
        #[allow(clippy::cast_sign_loss, reason = "q >= 0")]
        let den = fixed::add(&fixed::shr(&one, q.wrapping_add(1) as u32), &root);
        fixed::div(&half_a, &den)
    } else {
        #[allow(clippy::cast_sign_loss, reason = "q < 0")]
        let square = fixed::shr(&fixed::mul(&a, &a), q.wrapping_mul(-2) as u32);
        let root = sqrt_wide(&fixed::add(&one, &square));
        let den = fixed::add(&one, &root);
        #[allow(clippy::cast_sign_loss, reason = "q < 0")]
        fixed::shr(&fixed::div(&a, &den), q.wrapping_neg() as u32)
    };
    let t = fixed::mul(&a, &fixed::add(&one, &g));
    let top = N.wrapping_sub(1);
    if t[top] >> 63 != 0 {
        (fixed::shr(&t, 1), q.wrapping_add(1), 80)
    } else {
        (t, q, 80)
    }
}

/// `t = d + sqrt(d (d + 2))` for `acosh`, `d = a - 1` for `a = x` on its
/// general path, as `(T, tau, e_t)`, `a = A 2^q` exactly, `q >= 0`.
/// `d = D 2^p` with `D` in `[1, 2)`: exact for `q = 0`, where `d = A - 1`,
/// and otherwise `2^q (A - 2^-q)`, with `2^-q` dropped past the precision,
/// one unit at most.
///
/// - For `p < 0` (`a < 2`), with `p + 1 = 2r + rho`, `rho` in `{0, 1}`,
///   `sqrt(d (d + 2)) = 2^(r+1) sqrt(u)` with
///   `u = 2^rho D (1 + D 2^(p-1))/4` in `[1/4, 3/2)`, and
///   `t = 2^(r+1) (sqrt(u) + D 2^(p-r-1))`, the sum in `[1/2, 2)`.
/// - For `p >= 0`, `t = d (1 + sqrt(1 + 2^(1-p)/D))`, as
///   `2^(p+1) D (1 + sqrt(...))/2`, the product in `[1, 2.74)`.
///
/// Each takes at most a division or a product of two values within a few
/// units, the square root within 14 units and 2.5 more for its argument, and
/// a doubling or halving at the end: under 64 units in all.
const fn acosh_fixed_t<const N: usize>(ax: u64) -> ([u64; N], i32, u64) {
    let (a, q) = significand::<N>(ax);
    let one = fixed::one::<N>();
    let (d, p) = if q == 0 {
        normalize(&fixed::sub(&a, &one))
    } else {
        #[allow(clippy::cast_sign_loss, reason = "q > 0")]
        let (d, j) = normalize(&fixed::sub(&a, &fixed::shr(&one, q as u32)));
        (d, q.wrapping_add(j))
    };
    let (t, tau) = if p < 0 {
        #[allow(clippy::cast_sign_loss, reason = "p < 0")]
        let inner = fixed::add(&one, &fixed::shr(&d, 1_i32.wrapping_sub(p) as u32));
        let prod = fixed::mul(&d, &inner);
        let sum = p.wrapping_add(1);
        let rho = sum & 1;
        let r = (sum.wrapping_sub(rho)) / 2;
        #[allow(clippy::cast_sign_loss, reason = "rho is 0 or 1")]
        let u4 = fixed::shr(&prod, 2_u32.wrapping_sub(rho as u32));
        let root = sqrt_wide(&u4);
        #[allow(clippy::cast_sign_loss, reason = "r + 1 - p >= 1")]
        let t = fixed::add(
            &root,
            &fixed::shr(&d, r.wrapping_add(1).wrapping_sub(p) as u32),
        );
        (t, r.wrapping_add(1))
    } else {
        let two = fixed::shl(&one, 1);
        #[allow(clippy::cast_sign_loss, reason = "p >= 0")]
        let c = fixed::shr(&two, p as u32);
        let w = fixed::div(&c, &d);
        let root = sqrt_wide(&fixed::add(&one, &w));
        let half_sum = fixed::shr(&fixed::add(&one, &root), 1);
        (fixed::mul(&d, &half_sum), p.wrapping_add(1))
    };
    let (t, j) = normalize(&t);
    (t, tau.wrapping_add(j), 64)
}

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "test code"
)]
mod tests {
    use super::super::atan::tests::{distance, next, to_fixed};
    use super::*;
    use crate::common::exact_pow2;

    /// A function at run time and as `const fn`.
    type Pair = [fn(f64) -> f64; 2];

    /// Each function at run time and as `const fn`, by kind.
    const FUNCS: [Pair; 3] = [
        [asinh, asinh_const],
        [acosh, acosh_const],
        [atanh, atanh_const],
    ];

    fn check(kind: u8, x: f64, want: f64) {
        for f in FUNCS[kind as usize] {
            let got = f(x);
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "kind {kind}, {x:e}: got {got:e} ({:#x}), want {want:e} ({:#x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn special_values() {
        let nan = f64::from_bits(0x7ff4_0000_0000_0001);
        for kind in [ASINH, ACOSH, ATANH] {
            for f in FUNCS[kind as usize] {
                let r = f(nan);
                assert!(r.is_nan() && r.to_bits() & (1 << 51) != 0);
            }
        }
        for x in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY] {
            check(ASINH, x, x);
        }
        for (tiny, kind) in [(ASINH_TINY, ASINH), (ATANH_TINY, ATANH)] {
            for bits in [0, 1, 0x000f_ffff_ffff_ffff, 0x0010_0000_0000_0000, tiny - 1] {
                let x = f64::from_bits(bits);
                check(kind, x, x);
                check(kind, -x, -x);
            }
        }
        check(ACOSH, 1.0, 0.0);
        check(ACOSH, f64::INFINITY, f64::INFINITY);
        let below_one = f64::from_bits(ONE - 1);
        for x in [
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            0.5,
            below_one,
            -f64::MAX,
        ] {
            check(ACOSH, x, f64::NAN);
        }
        check(ATANH, 1.0, f64::INFINITY);
        check(ATANH, -1.0, f64::NEG_INFINITY);
        let above_one = f64::from_bits(ONE + 1);
        for x in [above_one, 2.0, f64::MAX, f64::INFINITY] {
            check(ATANH, x, f64::NAN);
            check(ATANH, -x, f64::NAN);
        }
    }

    /// MPFR's results (from mpmath at 600 bits) as `[x, f(x)]`: at the
    /// thresholds, at small integers and halves, at the domain's ends, and
    /// at some of CORE-MATH's worst cases on each branch.
    const ASINH_KNOWN: [[u64; 2]; 27] = [
        [0x3e50_0000_0000_0000, 0x3e50_0000_0000_0000],
        [0x3e4f_ffff_ffff_ffff, 0x3e4f_ffff_ffff_ffff],
        [0x3e50_0000_0000_0001, 0x3e50_0000_0000_0001],
        [0x3f1f_ffff_ffff_ffff, 0x3f1f_ffff_feaa_aaaa],
        [0x3f20_0000_0000_0000, 0x3f1f_ffff_feaa_aaab],
        [0x3fe0_0000_0000_0000, 0x3fde_cc2c_aec5_160a],
        [0x3ff0_0000_0000_0000, 0x3fec_3436_6179_d427],
        [0x4000_0000_0000_0000, 0x3ff7_1921_8313_d087],
        [0x4024_0000_0000_0000, 0x4007_fc5c_506d_2bdb],
        [0x41af_ffff_ffff_ffff, 0x4034_19ec_b712_c481],
        [0x41b0_0000_0000_0000, 0x4034_19ec_b712_c481],
        [0x7e37_e43c_8800_759c, 0x4085_9bbf_d8b8_3e44],
        [0x7fef_ffff_ffff_ffff, 0x4086_33ce_8fb9_f87e],
        [0x3fb0_70b6_701f_6931, 0x3fb0_6dd3_3896_8b7b],
        [0x3ff8_8ff4_dcbb_7785, 0x3ff3_6cf5_ea24_5c34],
        [0x3fde_71a0_4f00_e511, 0x3fdd_6623_17e0_e8b3],
        [0x40ff_1e7b_62a2_515c, 0x4028_e5c0_7c25_64ab],
        [0x3fd5_cb3d_3c97_028a, 0x3fd5_64ad_5ff2_5fe2],
        [0x3fb0_6f17_682c_b590, 0x3fb0_6c35_0af9_6238],
        [0x4159_a05b_d099_dde6, 0x4030_69d5_dce8_129f],
        [0x4055_4182_71dd_e131, 0x4014_8b60_8b0c_d83e],
        [0x3e8a_b011_1c4f_6797, 0x3e8a_b011_1c4f_6765],
        [0x3e8b_3763_ec73_f720, 0x3e8b_3763_ec73_f6eb],
        [0x3ead_aadd_3a14_1a94, 0x3ead_aadd_3a14_1654],
        [0x77bc_f0af_159d_fce0, 0x4083_5c95_a7e8_c2d5],
        [0x524c_0e18_6730_b19f, 0x4069_8b19_6808_d204],
        [0x4aa6_757c_e957_1d7a, 0x405d_e3dd_d6ba_6a3f],
    ];

    const ACOSH_KNOWN: [[u64; 2]; 22] = [
        [0x3ff0_0000_0000_0001, 0x3e56_a09e_667f_3bcc],
        [0x3ff0_0000_0000_0002, 0x3e60_0000_0000_0000],
        [0x3ff0_0000_0400_0000, 0x3f26_a09e_6606_8dd5],
        [0x3ff8_0000_0000_0000, 0x3fee_cc2c_aec5_160a],
        [0x3fff_ffff_ffff_ffff, 0x3ff5_1242_7198_0434],
        [0x4000_0000_0000_0000, 0x3ff5_1242_7198_0435],
        [0x4000_0000_0000_0001, 0x3ff5_1242_7198_0436],
        [0x4024_0000_0000_0000, 0x4007_f21e_d1ce_05d4],
        [0x41af_ffff_ffff_ffff, 0x4034_19ec_b712_c481],
        [0x41b0_0000_0000_0000, 0x4034_19ec_b712_c481],
        [0x7fef_ffff_ffff_ffff, 0x4086_33ce_8fb9_f87e],
        [0x4021_b5d7_71f1_c46c, 0x4006_f7b1_6c79_b6dc],
        [0x4170_9e7e_8d41_53b1, 0x4031_5ddc_6ab0_f7b2],
        [0x4048_b2f4_de33_5b44, 0x4012_5f30_05d6_34ec],
        [0x3ff0_80a1_479a_81f8, 0x3fcf_fecb_6d74_f980],
        [0x40bc_d073_cca3_7c26, 0x4023_32c9_b8c9_c697],
        [0x40b5_3498_3a9f_395f, 0x4022_95cd_6799_14ed],
        [0x4163_d2c8_413c_a6df, 0x4030_d98c_d317_01e2],
        [0x3ff0_0b1d_57c5_b2c5, 0x3fb2_dada_7ee4_a108],
        [0x5289_4e82_636c_49f3, 0x4069_e085_da1f_ccbf],
        [0x6b46_74f9_beaa_88c0, 0x407e_1621_6630_d350],
        [0x7f38_d3a0_c632_edde, 0x4085_f4c7_8619_6ca2],
    ];

    const ATANH_KNOWN: [[u64; 2]; 21] = [
        [0x3e40_0000_0000_0000, 0x3e40_0000_0000_0000],
        [0x3e3f_ffff_ffff_ffff, 0x3e3f_ffff_ffff_ffff],
        [0x3e40_0000_0000_0001, 0x3e40_0000_0000_0001],
        [0x3f1f_ffff_ffff_ffff, 0x3f20_0000_0155_5555],
        [0x3f20_0000_0000_0000, 0x3f20_0000_0155_5556],
        [0x3fe0_0000_0000_0000, 0x3fe1_93ea_7aad_030b],
        [0x3fe8_0000_0000_0000, 0x3fef_2272_ae32_5a57],
        [0x3fec_cccc_cccc_cccd, 0x3ff7_8e36_0604_b32d],
        [0x3fef_ffff_ffff_ffff, 0x4032_b708_8723_20e2],
        [0x3fe0_0000_0000_0001, 0x3fe1_93ea_7aad_030c],
        [0x3f87_780f_7e95_c6ce, 0x3f87_7852_d35b_a0c8],
        [0x3fd6_58d2_2b9b_59a7, 0x3fd7_53f5_fe35_33a7],
        [0x3f81_c119_4445_0279, 0x3f81_c136_6a7e_c94a],
        [0x3f84_af3c_f127_b99f, 0x3f84_af6b_09b2_06a0],
        [0x3f41_1330_d8f0_c0d4, 0x3f41_1330_f2de_7651],
        [0x3f42_d2c2_2834_30a9, 0x3f42_d2c2_4af0_b35f],
        [0x3faa_d3c0_be62_a7bb, 0x3faa_da0c_59af_ff09],
        [0x3fae_1781_ef57_4503, 0x3fae_2065_6085_b2dc],
        [0x3e73_bacd_6561_ff53, 0x3e73_bacd_6561_ff5d],
        [0x3e73_bacd_6561_ff5d, 0x3e73_bacd_6561_ff67],
        [0x3e92_2bd4_26d7_0544, 0x3e92_2bd4_26d7_05c1],
    ];

    #[test]
    fn known_values() {
        let tables: [&[[u64; 2]]; 3] = [&ASINH_KNOWN, &ACOSH_KNOWN, &ATANH_KNOWN];
        for kind in [ASINH, ACOSH, ATANH] {
            for &[x, y] in tables[kind as usize] {
                let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                check(kind, x, y);
                if kind != ACOSH {
                    check(kind, -x, -y);
                }
                if !is_rare(x, kind) {
                    let (wide, decided) = fixed_value::<6>(x, kind);
                    assert_eq!(wide, y.to_bits(), "kind {kind}, {x:e}");
                    assert!(decided);
                    let (bits, decided) = fixed_value::<2>(x, kind);
                    if decided {
                        assert_eq!(bits, y.to_bits(), "kind {kind}, {x:e}");
                    }
                    assert_eq!(accurate(x, kind), y, "kind {kind}, {x:e}");
                }
            }
        }
    }

    /// Whether `x` lies off `kind`'s general path.
    fn is_rare(x: f64, kind: u8) -> bool {
        match kind {
            ASINH => classify::<ASINH>(x).1,
            ACOSH => classify::<ACOSH>(x).1,
            _ => classify::<ATANH>(x).1,
        }
    }

    /// Inputs on `kind`'s general path, of both signs for the odd functions:
    /// log-uniform over the range, next to the series' and the large
    /// branch's thresholds, at `t` from `2^-52` to 1 (`acosh` near 1, `atanh`
    /// near 1), and uniform where `t` is near 1.
    fn inputs(kind: u8, count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let s = next(&mut seed);
            let frac = s & FRAC;
            let near = |edge: u64| edge.wrapping_add((s % 128).wrapping_sub(64));
            let (low, high) = match kind {
                ASINH => (ASINH_TINY, INF),
                ACOSH => (ONE + 1, INF),
                _ => (ATANH_TINY, ONE),
            };
            let small = f64::from_bits(((1022 - r % 52) << 52) | frac);
            let u = match (kind, i % 4) {
                (ASINH, 0) => ((997 + r % 1050) << 52) | frac,
                (ACOSH, 0) => ((1023 + r % 1024) << 52) | frac,
                (_, 0) => ((996 + r % 27) << 52) | frac,
                (ACOSH, 1) => near(BIG),
                (_, 1) => near(if kind == ASINH && r & 1 != 0 {
                    BIG
                } else {
                    SERIES
                }),
                (ASINH, 2) => ((1010 + r % 18) << 52) | frac,
                (ACOSH, 2) => (1.0 + small).to_bits(),
                (_, 2) => (1.0 - small).to_bits(),
                (ATANH, _) => ((1010 + r % 12) << 52) | frac,
                _ => ((1023 + r % 3) << 52) | frac,
            };
            let u = u.clamp(low, high - 1);
            let sign = if kind == ACOSH { 0 } else { r & SIGN };
            f64::from_bits(u | sign)
        })
    }

    /// The fast path's value of `kind` at `a`, on each path this target has.
    fn fast_values(a: f64, kind: u8) -> [Option<Fast>; 2] {
        let portable = match kind {
            ASINH => value::<ASINH>(a),
            ACOSH => value::<ACOSH>(a),
            _ => value::<ATANH>(a),
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(match kind {
            ASINH => value_hw::<ASINH>(a),
            ACOSH => value_hw::<ACOSH>(a),
            _ => value_hw::<ATANH>(a),
        });
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// `|x|` for the odd functions, `x` for `acosh`.
    fn fold(x: f64, kind: u8) -> f64 {
        if kind == ACOSH { x } else { x.abs() }
    }

    /// The largest ratio, over every path, of the fast value's error at `x`
    /// to the bound handed to the rounding test, with the test's own margin,
    /// against the accurate path's 382-bit value; it panics past 1.
    fn bound_ratio(x: f64, kind: u8) -> f64 {
        let (value, exp, err) = fixed_parts::<6>(x, kind);
        let mut worst: f64 = 0.0;
        for v in fast_values(fold(x, kind), kind).into_iter().flatten() {
            let error = distance(&to_fixed(v.hi, v.lo, exp), &value, exp)
                + exact_pow2(exp - 382) * (err + 1) as f64;
            let margin = exact_pow2(-53) * (v.lo.abs() + v.err);
            assert!(
                error + margin <= v.err,
                "kind {kind}, {x:e}: error {error:e}, bound {:e}",
                v.err
            );
            worst = worst.max((error + margin) / v.err);
        }
        worst
    }

    /// The fast values, on each path and for each function, lie within the
    /// bound handed to the rounding test, the largest ratio of error to
    /// bound well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 12 } else { 100_000 };
        for (kind, seed) in [
            (ASINH, 0x0123_4567_89ab_cdef),
            (ACOSH, 0x1111_2222_3333_4444),
            (ATANH, 0x5555_6666_7777_8888),
        ] {
            let worst = inputs(kind, count, seed)
                .map(|x| bound_ratio(x, kind))
                .fold(0.0, f64::max);
            assert!(worst < 0.5, "kind {kind}: {worst}");
        }
    }

    /// The fast path decides nearly every input in each of its branches,
    /// the series, the logarithm of `1 + t` and the large inputs', on each
    /// path: no bound handed to the rounding test is so loose that the
    /// accurate path takes over.
    #[test]
    fn fast_path_decides() {
        let count = if cfg!(miri) { 6 } else { 40_000 };
        for (kind, seed) in [
            (ASINH, 0x2222_4444_6666_8888),
            (ACOSH, 0x3333_5555_7777_9999),
            (ATANH, 0x1212_3434_5656_7878),
        ] {
            let mut failed = [0_u64; 3];
            let mut total = [0_u64; 3];
            for x in inputs(kind, count, seed) {
                let a = fold(x, kind);
                let u = a.to_bits();
                let branch = if kind != ACOSH && u < SERIES {
                    0
                } else if u < BIG {
                    1
                } else {
                    2
                };
                for v in fast_values(a, kind).into_iter().flatten() {
                    total[branch] += 1;
                    if f64_if_unambiguous(v.hi, v.lo, v.err).is_none() {
                        failed[branch] += 1;
                    }
                }
            }
            for branch in 0..3 {
                assert!(
                    failed[branch] * 64 <= total[branch],
                    "kind {kind}, branch {branch}: {} of {}",
                    failed[branch],
                    total[branch]
                );
            }
            // The branches each function has: no series for `acosh`, no
            // large inputs for `atanh`.
            let has = [kind != ACOSH, true, kind != ATANH];
            for branch in 0..3 {
                assert!(
                    cfg!(miri) || (total[branch] > 0) == has[branch],
                    "kind {kind}: {total:?}"
                );
            }
        }
    }

    /// Halving scales the value and its bound alike, exactly.
    #[test]
    fn half_scales_value_and_bound() {
        let v = half(Fast {
            hi: 3.0,
            lo: -0.75,
            err: 0.5,
        });
        assert_eq!((v.hi, v.lo, v.err), (1.5, -0.375, 0.25));
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 6 } else { 20_000 };
        for (kind, seed) in [
            (ASINH, 0xfedc_ba98_7654_3210),
            (ACOSH, 0x0f0f_1e1e_2d2d_3c3c),
            (ATANH, 0x4b4b_5a5a_6969_7878),
        ] {
            let (mut decided, mut evaluated) = (0, 0);
            for x in inputs(kind, count, seed) {
                for v in fast_values(fold(x, kind), kind).into_iter().flatten() {
                    evaluated += 1;
                    if let Some(r) = f64_if_unambiguous(v.hi, v.lo, v.err) {
                        decided += 1;
                        let sign = if kind == ACOSH { 0 } else { x.to_bits() & SIGN };
                        let want = r.to_bits() | sign;
                        assert_eq!(
                            fixed_value::<2>(x, kind),
                            (want, true),
                            "kind {kind}, {x:e}"
                        );
                        assert_eq!(
                            fixed_value::<6>(x, kind),
                            (want, true),
                            "kind {kind}, {x:e}"
                        );
                    }
                }
            }
            // Each path that the target has (the hardware one on AArch64
            // only) gives a value; nearly all must be decided.
            assert!(
                cfg!(miri) || decided * 10 > evaluated * 9,
                "kind {kind}: {decided} of {evaluated}"
            );
        }
    }

    /// `t` at 126 bits lies within its bound of `t` at 382 bits, and the
    /// accurate value at 126 bits within its bound of the value at 382.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 6 } else { 50_000 };
        let mut worst_t = [0; 3];
        for (kind, seed) in [
            (ASINH, 0x5555_aaaa_3333_cccc),
            (ACOSH, 0x6666_9999_cccc_3333),
            (ATANH, 0x7777_8888_9999_aaaa),
        ] {
            for x in inputs(kind, count, seed) {
                let ax = x.to_bits() & !SIGN;
                let t_of = |n: bool| -> ([u64; 6], i32, u64) {
                    if n {
                        let (t, tau, e) = match kind {
                            ASINH => asinh_fixed_t::<2>(ax),
                            ACOSH => acosh_fixed_t::<2>(ax),
                            _ => atanh_fixed_t::<2>(ax),
                        };
                        ([0, 0, 0, 0, t[0], t[1]], tau, e)
                    } else {
                        match kind {
                            ASINH => asinh_fixed_t::<6>(ax),
                            ACOSH => acosh_fixed_t::<6>(ax),
                            _ => atanh_fixed_t::<6>(ax),
                        }
                    }
                };
                let (narrow_t, tau, err_t) = t_of(true);
                let (wide_t, wide_tau, _) = t_of(false);
                assert_eq!(tau, wide_tau, "kind {kind}, {x:e}");
                let gap = distance(&narrow_t, &wide_t, 0) / exact_pow2(-126);
                assert!(gap <= err_t as f64, "kind {kind}, {x:e}: t off by {gap}");
                worst_t[kind as usize] = worst_t[kind as usize].max(gap as u64);

                let (narrow, exp, err) = fixed_parts::<2>(x, kind);
                let (wide, wide_exp, wide_err) = fixed_parts::<6>(x, kind);
                assert_eq!(exp, wide_exp, "kind {kind}, {x:e}");
                let wide_low = fixed::sub_units(&wide, wide_err);
                let wide_high = fixed::add_units(&wide, wide_err);
                let (wide_low, wide_high) =
                    ([wide_low[4], wide_low[5]], [wide_high[4], wide_high[5]]);
                assert!(
                    !fixed::less(&fixed::add_units(&narrow, err), &wide_high),
                    "kind {kind}, {x:e}"
                );
                assert!(
                    !fixed::less(
                        &fixed::add_units(&wide_low, 1),
                        &fixed::sub_units(&narrow, err)
                    ),
                    "kind {kind}, {x:e}"
                );
            }
        }
        assert!(worst_t[0] > 0, "{worst_t:?}");
    }

    /// The rounding test's bound scales with the value: just inside it the
    /// accurate path decides, and well clear of it the fast value stands,
    /// with the sign of `x` for the odd functions.
    #[test]
    fn finish_scales_its_bound() {
        for (h, kind) in [
            (0.75_f64, ASINH),
            (2.5, ACOSH),
            (1.5 * exact_pow2(-20), ATANH),
        ] {
            let half_ulp = (f64::from_bits(h.to_bits() + 1) - h) / 2.0;
            let err = exact_pow2(-70) * h;
            let x = if kind == ACOSH { 3.0 } else { -0.25 };
            let v = Fast {
                hi: h,
                lo: half_ulp - err / 4.0,
                err,
            };
            assert_eq!(finish(v, x, kind), accurate(x, kind), "{h:e}");
            let v = Fast {
                hi: h,
                lo: half_ulp / 2.0,
                err,
            };
            let want = if kind == ACOSH { h } else { -h };
            assert_eq!(finish(v, x, kind), want, "{h:e}");
        }
    }
}
