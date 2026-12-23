//! Logarithms: `log2`, `ln`, `log10` and `ln(1 + x)`.
//!
//! All reduce `x = 2^e * m` the same way: the leading 7 fraction bits of `m`
//! select `R ~ 1/m` from a 128-entry table such that `z = m * R - 1` is exact,
//! and `log_b(x) = E log_b(2) + L_b[i] + log_b(1 + z)`. They share the
//! reduction, the evaluation, the rounding test and the accurate path, and
//! differ only in their tables (`L_b`, `log_b(2)` and the polynomials).
//! `ln_1p` reduces `1 + x`, formed in binary64, with `ln`'s tables.

use super::tables::log2::{R, SPLIT};
use super::tables::{ln as tab_ln, ln_1p as tab_1p, log2 as tab_2, log10 as tab_10};
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
use crate::common::{hw_or_portable, with_hw};

/// Relative error bound of every fast path's `log_b(x)` before the final
/// rounding. The polynomial contributes at most 2^-52.05 relative to
/// `log_b(1 + z)` (Sollya, for each base). `E log_b(2) + L[i]` is formed with
/// up to four roundings (`log_b(2)`, the product, `L[i]` and the sum), the
/// Estrin evaluation and the final addition add a few more. The terms never
/// cancel by much: `|L[i]| <= log_b(2)/2`, `E log_b(2) + L[i]` has the sign
/// of `E` and magnitude at least `log_b(2)/2` when `E != 0`, and
/// `|log_b(1 + z)| < |L[i]| / 2` whenever `L[i] != 0`, so each rounding costs
/// at most six units of 2^-53 of the result. That keeps the total under
/// 2^-49. The test uses 2^-47.
const FAST_REL_ERR_LOG2: u32 = 47;

/// One base's tables, as generated.
struct Base {
    /// `log_b(2)` as a double-double; `(1, 0)` for `log2`.
    scale: (f64, f64),
    /// `-log_b(R[i])`, less `log_b(2)` for `i >= SPLIT`, as double-doubles.
    l: [(f64, f64); 128],
    /// `c1..=c6` of the fast `c1 z + ... + c6 z^6 ~ log_b(1 + z)`.
    fast: [f64; 6],
    /// `c1..=c4` of the accurate `c1 z + ... + c11 z^11`, double-double.
    acc_dd: [(f64, f64); 4],
    /// `c5..=c11` of the accurate polynomial.
    acc: [f64; 7],
}

const BASE_2: Base = Base {
    scale: (1.0, 0.0),
    l: tab_2::L,
    fast: tab_2::P_FAST,
    acc_dd: tab_2::P_ACC_DD,
    acc: tab_2::P_ACC,
};

const BASE_E: Base = Base {
    scale: tab_ln::SCALE[0],
    l: tab_ln::L,
    fast: tab_ln::P_FAST,
    acc_dd: tab_ln::P_ACC_DD,
    acc: tab_ln::P_ACC,
};

const BASE_10: Base = Base {
    scale: tab_10::SCALE[0],
    l: tab_10::L,
    fast: tab_10::P_FAST,
    acc_dd: tab_10::P_ACC_DD,
    acc: tab_10::P_ACC,
};

/// `ln`'s tables with polynomials that cover the slightly wider range of `z`
/// that `ln_1p` reaches.
const BASE_1P: Base = Base {
    scale: tab_ln::SCALE[0],
    l: tab_ln::L,
    fast: tab_1p::P_FAST,
    acc_dd: tab_1p::P_ACC_DD,
    acc: tab_1p::P_ACC,
};

/// The bits of `2^-25`. Below it in magnitude, `ln_1p(x)` rounds to `x`:
/// `x - ln(1 + x)` is about `x^2 / 2`, under `2^-26 |x|`, which is less than
/// half the spacing of `f32` values next to `x`, or a quarter of it below a
/// power of two (where the result moves, for positive `x`).
const LN_1P_TINY: u32 = 0x3300_0000;

/// Returns the base-2 logarithm of `x`, correctly rounded.
///
/// Replaces [`f32::log2`](https://doc.rust-lang.org/std/primitive.f32.html#method.log2).
/// [`log2_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `-inf` |
/// | `1` | `+0` |
/// | `+inf` | `+inf` |
/// | `x < 0`, including `-inf` | NaN (domain error, `0x7fc0_0000`) |
/// | NaN | `x`, quieted |
///
/// The result is exact when `x` is a power of two, and is never exact or
/// halfway otherwise (`log2(x)` is irrational for every other `f32`).
///
/// # Method
///
/// `x = 2^e * m`, and the leading 7 fraction bits of `m` select `R ~ 1/m` from
/// a 128-entry table such that `z = m * R - 1` is exact. Then
/// `log2(x) = E + L + log2(1 + z)` with tabulated `L ~ -log2(R)`, `|z| <= 2^-7`
/// and a degree-6 polynomial in binary64. If the rounding test fails, a
/// degree-11 polynomial and the table in double-double decide. On AArch64 the
/// fast path uses the hardware's fused multiply-add. Each path is verified on
/// all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn log2(x: f32) -> f32 {
    hw_or_portable!(log_hw(x, &BASE_2), log_portable(x, &BASE_2))
}

/// Returns the base-2 logarithm of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`log2`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`log2`]
/// runs on targets without the hardware instructions [`log2`] can use.
#[must_use]
#[inline]
pub const fn log2_const(x: f32) -> f32 {
    log_portable(x, &BASE_2)
}

/// Returns the natural logarithm of `x`, correctly rounded.
///
/// Replaces [`f32::ln`](https://doc.rust-lang.org/std/primitive.f32.html#method.ln).
/// [`ln_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// As for [`log2`]: `±0` gives `-inf`, `1` gives `+0`, `+inf` gives `+inf`,
/// `x < 0` (including `-inf`) gives NaN (`0x7fc0_0000`), and a NaN is
/// returned quieted.
///
/// The result is exact only for `x = 1`: `ln(x)` is transcendental for every
/// other `f32`, so it is never exact or halfway.
///
/// # Method
///
/// As for [`log2`]: `ln(x) = E ln(2) + L + ln(1 + z)` with the same reduction
/// and tables of `L ~ -ln(R)`.
#[must_use]
#[inline]
pub fn ln(x: f32) -> f32 {
    hw_or_portable!(log_hw(x, &BASE_E), log_portable(x, &BASE_E))
}

/// Returns the natural logarithm of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`ln`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`ln`] runs
/// on targets without the hardware instructions [`ln`] can use.
#[must_use]
#[inline]
pub const fn ln_const(x: f32) -> f32 {
    log_portable(x, &BASE_E)
}

/// Returns the base-10 logarithm of `x`, correctly rounded.
///
/// Replaces [`f32::log10`](https://doc.rust-lang.org/std/primitive.f32.html#method.log10).
/// [`log10_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// As for [`log2`]: `±0` gives `-inf`, `1` gives `+0`, `+inf` gives `+inf`,
/// `x < 0` (including `-inf`) gives NaN (`0x7fc0_0000`), and a NaN is
/// returned quieted.
///
/// The result is exact when `x` is `10^k` for an integer `k` in `[0, 10]`
/// (the powers of ten an `f32` holds exactly). `log10(x)` is irrational for
/// every other `f32`, so it is never exact or halfway.
///
/// # Method
///
/// As for [`log2`]: `log10(x) = E log10(2) + L + log10(1 + z)` with the same
/// reduction and tables of `L ~ -log10(R)`.
#[must_use]
#[inline]
pub fn log10(x: f32) -> f32 {
    hw_or_portable!(log_hw(x, &BASE_10), log_portable(x, &BASE_10))
}

/// Returns the base-10 logarithm of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`log10`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`log10`]
/// runs on targets without the hardware instructions [`log10`] can use.
#[must_use]
#[inline]
pub const fn log10_const(x: f32) -> f32 {
    log_portable(x, &BASE_10)
}

/// Returns `ln(1 + x)`, correctly rounded, accurate even when `x` is near zero.
///
/// Replaces [`f32::ln_1p`](https://doc.rust-lang.org/std/primitive.f32.html#method.ln_1p).
/// [`ln_1p_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `-1` | `-inf` |
/// | `+inf` | `+inf` |
/// | `x < -1`, including `-inf` | NaN (domain error, `0x7fc0_0000`) |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-25` | `x` |
///
/// The result is exact only for `x = 0`: `ln(1 + x)` is transcendental for
/// every other `f32` `x`, so it is never exact or halfway.
///
/// # Method
///
/// `u = 1 + x` is formed in binary64, exactly for `x < 2^53`, and reduced as
/// in [`ln`]: `ln(u) = E ln(2) + L + ln(1 + z)` with a degree-6 polynomial.
/// Near `x = 0` the table entry is `R = 1` (or `1/2`) and `z = x` exactly, so
/// nothing cancels. If the rounding test fails, a degree-11 polynomial and the
/// table in double-double decide. On AArch64 the fast path uses the hardware's
/// fused multiply-add. Each path is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn ln_1p(x: f32) -> f32 {
    hw_or_portable!(ln_1p_hw(x), ln_1p_portable(x))
}

/// Returns `ln(1 + x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`ln_1p`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`ln_1p`]
/// runs on targets without the hardware instructions [`ln_1p`] can use.
#[must_use]
#[inline]
pub const fn ln_1p_const(x: f32) -> f32 {
    ln_1p_portable(x)
}

/// A logarithm with binary64 arithmetic only.
#[inline(always)]
const fn log_portable(x: f32, base: &Base) -> f32 {
    let Reduced { m, i, big_e } = match reduce(x) {
        Ok(reduced) => reduced,
        Err(result) => return result,
    };
    // Exact: m * R[i] has at most 49 significant bits and lies within 2^-7
    // of 1, so the subtraction is exact too (Sterbenz).
    let z = m * R[i] - 1.0;

    finish(
        eval(z, offset(big_e, i, base), &base.fast),
        z,
        i,
        big_e,
        base,
    )
}

with_hw! {
    /// A logarithm with hardware fused multiply-add: the same exact `z`, and
    /// a polynomial value with fewer roundings, so the same error bound holds.
    #[inline(always)]
    fn log_hw(x: f32, base: &Base) -> f32 {
        use crate::common::hw::fma;
        let Reduced { m, i, big_e } = match reduce(x) {
            Ok(reduced) => reduced,
            Err(result) => return result,
        };
        let z = fma(m, R[i], -1.0); // exact, as in `log_portable`
        finish(eval_hw(z, offset(big_e, i, base), &base.fast), z, i, big_e, base)
    }
}

/// `offset + z q(z)`, with `z q(z) ~ log_b(1 + z)`, by Estrin's scheme: a
/// dependent chain of seven operations up to the result, against Horner's
/// thirteen. The small terms of `q` are summed first. `offset` is ready long
/// before the polynomial, so it is added last.
#[inline(always)]
const fn eval(z: f64, offset: f64, c: &[f64; 6]) -> f64 {
    let z2 = z * z;
    let q = (c[0] + c[1] * z) + (z2 * (c[2] + c[3] * z) + (z2 * z2) * (c[4] + c[5] * z));
    offset + z * q
}

with_hw! {
    /// [`eval`] with hardware fused multiply-add: fewer roundings, so the
    /// same error bound holds.
    #[inline(always)]
    fn eval_hw(z: f64, offset: f64, c: &[f64; 6]) -> f64 {
        use crate::common::hw::fma;
        let z2 = z * z;
        let q = fma(z2 * z2, fma(c[5], z, c[4]), fma(z2, fma(c[3], z, c[2]), fma(c[1], z, c[0])));
        fma(z, q, offset)
    }
}

/// `ln_1p` with binary64 arithmetic only.
#[inline(always)]
const fn ln_1p_portable(x: f32) -> f32 {
    let u = match ln_1p_u(x) {
        Ok(u) => u,
        Err(result) => return result,
    };
    let Reduced { m, i, big_e } = reduce_f64(u);
    let (m_hi, m_lo) = split_m(m);
    // m R[i] - 1, exact for x < 2^24: m_hi R[i] has at most 49 bits and lies
    // within 2^-7 of 1, so subtracting 1 is exact, and m_lo R[i] is exact for
    // those inputs too (see `docs/functions/f32-ln-1p.md`); the exact sum is
    // a binary64 number, so the rounding returns it.
    let z = (m_hi * R[i] - 1.0) + m_lo * R[i];
    ln_1p_finish(eval(z, offset(big_e, i, &BASE_1P), &BASE_1P.fast), x)
}

with_hw! {
    /// `ln_1p` with hardware fused multiply-add: `z` with one rounding, exact
    /// whenever the portable path's is, and the evaluation with fewer
    /// roundings, so the same error bound holds.
    #[inline(always)]
    fn ln_1p_hw(x: f32) -> f32 {
        use crate::common::hw::fma;
        let u = match ln_1p_u(x) {
            Ok(u) => u,
            Err(result) => return result,
        };
        let Reduced { m, i, big_e } = reduce_f64(u);
        let z = fma(m, R[i], -1.0);
        ln_1p_finish(eval_hw(z, offset(big_e, i, &BASE_1P), &BASE_1P.fast), x)
    }
}

/// `ln(1 + t)` before the final rounding, for a binary64 `t` with
/// `2^-13 <= t < 2^1000`, for the inverse hyperbolic functions: relative error
/// under 2^-48.7 for an exact `t` (see `docs/functions/f32-asinh-acosh-atanh.md`).
///
/// `1 + t = u + u_lo` exactly, and `ln(1 + t) = ln(u) + u_lo/u` to within
/// 2^-106 relative (`|u_lo| <= 2^-53 u`). `u` is reduced as in `ln_1p`, but
/// its significand may have all 53 bits, so `z = m R[i] - 1` takes one
/// rounding in the sum (`m_hi R[i] - 1` stays exact, and `m_lo R[i]` is under
/// 2^-22). For `i = 0`, `R[0] = 1` and `z = m - 1` is exact. The correction
/// joins the offset, off the critical path.
#[inline(always)]
pub(super) const fn ln_1p_f64_fast(t: f64) -> f64 {
    let u = dd::two_sum(1.0, t);
    let Reduced { m, i, big_e } = reduce_f64(u.hi);
    let (m_hi, m_lo) = split_m(m);
    let z = (m_hi * R[i] - 1.0) + m_lo * R[i];
    eval(z, offset(big_e, i, &BASE_1P) + u.lo / u.hi, &BASE_1P.fast)
}

with_hw! {
    /// [`ln_1p_f64_fast`] with hardware fused multiply-add: `z` with one
    /// rounding, and the evaluation with fewer roundings, so the same error
    /// bound holds.
    #[inline(always)]
    pub(super) fn ln_1p_f64_fast_hw(t: f64) -> f64 {
        use crate::common::hw::fma;
        let u = dd::two_sum(1.0, t);
        let Reduced { m, i, big_e } = reduce_f64(u.hi);
        let z = fma(m, R[i], -1.0);
        eval_hw(z, offset(big_e, i, &BASE_1P) + u.lo / u.hi, &BASE_1P.fast)
    }
}

/// `ln(1 + t)` in double-double for a double-double `t` with
/// `2^-13 <= t < 2^1000`: relative error under 2^-91 for an exact `t`.
///
/// As in [`ln_1p_accurate`]: `1 + t = u + u_lo` to within 2^-105 relative,
/// `z = m R[i] - 1 = zh + zl` exactly from `m_hi R[i] - 1` and
/// `two_prod(m_lo, R[i])`, and the terms `ln(1 + zl/(1 + zh))` and
/// `ln(1 + u_lo/u)`, each its argument to within its square, added as one
/// binary64 correction.
pub(super) const fn ln_1p_dd(t: Dd) -> Dd {
    let u = dd::add_f64(t, 1.0);
    let Reduced { m, i, big_e } = reduce_f64(u.hi);
    let (m_hi, m_lo) = split_m(m);
    let z = dd::add(Dd::from_f64(m_hi * R[i] - 1.0), dd::two_prod(m_lo, R[i]));
    let correction = z.lo / (1.0 + z.hi) + u.lo / u.hi;
    dd::add_f64(log_dd(z.hi, i, big_e, &BASE_1P), correction)
}

/// `x` reduced for the general path.
struct Reduced {
    /// The significand `m` of `x`, in `[1, 2)`.
    m: f64,
    /// The table index: the leading 7 fraction bits of `m`.
    i: usize,
    /// `E`: the exponent, plus one for `i >= SPLIT`.
    big_e: f64,
}

/// Reduces `x`, or returns the result for special values.
///
/// Powers of two need no special case: `z = 0` and `L[0] = 0`, so the fast
/// path's `y` is `E log_b(2)` rounded, or exactly `E` for `log2`, and exactly
/// `+0` for `x = 1`, which the rounding test passes as it stands.
#[inline(always)]
const fn reduce(x: f32) -> Result<Reduced, f32> {
    let ux = x.to_bits();
    // Positive normal inputs here; zeros, subnormals, negative inputs,
    // infinities and NaNs on a cold path, which keeps the leading-zero count
    // that subnormals need off this one.
    if ux.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
        return reduce_rare(x);
    }
    // x = 2^e * (1 + frac / 2^23).
    Ok(reduce_parts(
        ((ux >> 23) as i32).wrapping_sub(127),
        ux & 0x007f_ffff,
    ))
}

/// [`reduce`] for every `x` that is not a positive normal number.
#[cold]
#[inline(never)]
const fn reduce_rare(x: f32) -> Result<Reduced, f32> {
    let ux = x.to_bits();
    // Subnormal inputs below, everything else here.
    if ux.wrapping_sub(1) >= 0x007f_ffff {
        return Err(if ux & 0x7fff_ffff > 0x7f80_0000 {
            quiet_f32(x)
        } else if ux & 0x7fff_ffff == 0 {
            f32::NEG_INFINITY
        } else if ux == 0x7f80_0000 {
            f32::INFINITY
        } else {
            F32_DOMAIN_NAN
        });
    }
    // x = 2^e * (1 + frac / 2^23), with the leading bit shifted to bit 23.
    let shift = ux.leading_zeros().wrapping_sub(8);
    let mant = ux << shift;
    Ok(reduce_parts(
        (-126_i32).wrapping_sub(shift as i32),
        mant & 0x007f_ffff,
    ))
}

/// [`reduce`] for `x = 2^e * (1 + frac / 2^23)`.
#[inline(always)]
const fn reduce_parts(e: i32, frac: u32) -> Reduced {
    let i = (frac >> 16) as usize;
    let m = f64::from_bits(0x3ff0_0000_0000_0000 | (frac as u64) << 29);
    let big_e = (if i >= SPLIT { e.wrapping_add(1) } else { e }) as f64;
    Reduced { m, i, big_e }
}

/// [`reduce_parts`] for a positive normal binary64 `u`, for `ln_1p`.
#[inline(always)]
const fn reduce_f64(u: f64) -> Reduced {
    let bits = u.to_bits();
    let e = ((bits >> 52) as i32).wrapping_sub(1023);
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let i = (frac >> 45) as usize;
    let m = f64::from_bits(0x3ff0_0000_0000_0000 | frac);
    let big_e = (if i >= SPLIT { e.wrapping_add(1) } else { e }) as f64;
    Reduced { m, i, big_e }
}

/// `m = m_hi + m_lo` exactly, with `m_hi` the leading 24 significant bits of
/// `m` (truncated), so that `m_hi R[i]` is exact.
#[inline(always)]
const fn split_m(m: f64) -> (f64, f64) {
    let m_hi = f64::from_bits(m.to_bits() & !((1_u64 << 29) - 1));
    (m_hi, m - m_hi)
}

/// For `ln_1p`: `u = 1 + x` in binary64 for the general path, or the result
/// for inputs decided from their bits alone.
///
/// On the general path `2^-25 <= |x|` and `-1 < x < +inf`, so `u` is a
/// positive normal binary64, exactly `1 + x` for `x < 2^53` (`x` is a
/// multiple of `2^-48` when it is below 1 in magnitude, and an integer up to
/// `2^53` beyond), and the result is a normal `f32`, at least `2^-25.1` in
/// magnitude.
#[inline(always)]
const fn ln_1p_u(x: f32) -> Result<f64, f32> {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax < LN_1P_TINY {
        return Err(x);
    }
    if ax >= 0x7f80_0000 || ux >= 0xbf80_0000 {
        return Err(ln_1p_rare(x));
    }
    Ok(1.0 + x as f64)
}

/// [`ln_1p_u`]'s result for NaN, `+inf` and `x <= -1`.
#[cold]
#[inline(never)]
const fn ln_1p_rare(x: f32) -> f32 {
    let ux = x.to_bits();
    if ux & 0x7fff_ffff > 0x7f80_0000 {
        quiet_f32(x)
    } else if ux == 0x7f80_0000 {
        f32::INFINITY
    } else if ux == 0xbf80_0000 {
        f32::NEG_INFINITY
    } else {
        F32_DOMAIN_NAN
    }
}

/// `E log_b(2) + L[i].hi`. Ready long before the polynomial, so it is added
/// last. For `log2` the product is `E` itself, and the sum is exact when
/// `E = 0`.
#[inline(always)]
const fn offset(big_e: f64, i: usize, base: &Base) -> f64 {
    big_e * base.scale.0 + base.l[i].0
}

/// The rounding test on the fast path's `y`, falling back to the accurate
/// path when it cannot decide.
#[inline(always)]
const fn finish(y: f64, z: f64, i: usize, big_e: f64, base: &Base) -> f32 {
    // Every result here is a normal f32 (`|log_b(x)| >= 2^-25.2` for
    // `x != 1`, and at most 149), or exactly `+0` for `x = 1`.
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => accurate(z, i, big_e, base),
    }
}

/// `E log_b(2) + L[i] + log_b(1 + z)` in double-double, then rounded:
/// relative error under 2^-92 before rounding (polynomial 2^-93.89 at worst,
/// plus double-double arithmetic, with the same bounded cancellation as the
/// fast path).
#[cold]
#[inline(never)]
const fn accurate(z: f64, i: usize, big_e: f64, base: &Base) -> f32 {
    f32_nearest(log_dd(z, i, big_e, base))
}

/// `E log_b(2) + L[i] + log_b(1 + z)` in double-double, for exact `z`.
#[inline(always)]
const fn log_dd(z: f64, i: usize, big_e: f64, base: &Base) -> Dd {
    // Horner from c11 down to c1, then the final factor z.
    let mut q = Dd::from_f64(base.acc[6]);
    q = dd::add_f64(dd::mul_f64(q, z), base.acc[5]);
    q = dd::add_f64(dd::mul_f64(q, z), base.acc[4]);
    q = dd::add_f64(dd::mul_f64(q, z), base.acc[3]);
    q = dd::add_f64(dd::mul_f64(q, z), base.acc[2]);
    q = dd::add_f64(dd::mul_f64(q, z), base.acc[1]);
    q = dd::add_f64(dd::mul_f64(q, z), base.acc[0]);
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(base.acc_dd[3]));
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(base.acc_dd[2]));
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(base.acc_dd[1]));
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(base.acc_dd[0]));
    let q = dd::mul_f64(q, z);
    // E log_b(2): exact for log2, and within 2^-104 relative otherwise.
    let e_scaled = dd::mul_f64(Dd::from_pair(base.scale), big_e);
    dd::add(dd::add(Dd::from_pair(base.l[i]), q), e_scaled)
}

/// The rounding test on `ln_1p`'s fast-path `y`, falling back to the accurate
/// path when it cannot decide.
#[inline(always)]
const fn ln_1p_finish(y: f64, x: f32) -> f32 {
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => ln_1p_accurate(x),
    }
}

/// The accurate path of `ln_1p`, from `x` alone.
///
/// `1 + x = u + u_lo` exactly by `two_sum` (`u_lo` is nonzero only for
/// `x >= 2^53`), and `z = m R[i] - 1 = zh + zl` as a double-double from the
/// exact `m_hi R[i] - 1` and `two_prod(m_lo, R[i])` (`zl` is nonzero only for
/// `x >= 2^24`). Then
/// `ln(1 + x) = E ln(2) + L[i] + ln(1 + zh) + ln(1 + zl/(1 + zh)) + ln(1 + u_lo/u)`,
/// and each of the last two terms is its argument to within its square, under
/// 2^-106: `|zl| <= 2^-53 |zh|` and `|u_lo| <= 2^-53 u`, where the result
/// is above 16. So they are added as one binary64 correction.
#[cold]
#[inline(never)]
const fn ln_1p_accurate(x: f32) -> f32 {
    let u = dd::two_sum(1.0, x as f64);
    let Reduced { m, i, big_e } = reduce_f64(u.hi);
    let (m_hi, m_lo) = split_m(m);
    let z = dd::add(Dd::from_f64(m_hi * R[i] - 1.0), dd::two_prod(m_lo, R[i]));
    let correction = z.lo / (1.0 + z.hi) + u.lo / u.hi;
    f32_nearest(dd::add_f64(log_dd(z.hi, i, big_e, &BASE_1P), correction))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::{ln, ln_1p, ln_1p_const, ln_const, log2, log2_const, log10, log10_const};

    type F = fn(f32) -> f32;

    /// Each run-time function and its `const` twin, by name.
    const PAIRS: [(&str, F, F); 3] = [
        ("log2", log2, |x| log2_const(x)),
        ("ln", ln, |x| ln_const(x)),
        ("log10", log10, |x| log10_const(x)),
    ];

    /// The run-time and `const` functions agree; the full 2^32 comparison is
    /// the digest run.
    #[test]
    fn both_paths_agree_on_a_sample() {
        let step = if cfg!(miri) { 1_000_003 } else { 4099 };
        for (name, f, f_const) in PAIRS {
            for bits in (0..=u32::MAX).step_by(step) {
                let x = f32::from_bits(bits);
                assert_eq!(f(x).to_bits(), f_const(x).to_bits(), "{name}({x:e})");
            }
        }
    }

    #[test]
    fn special_values() {
        for (name, f, f_const) in PAIRS {
            for f in [f, f_const] {
                assert_eq!(f(0.0), f32::NEG_INFINITY, "{name}");
                assert_eq!(f(-0.0), f32::NEG_INFINITY, "{name}");
                assert_eq!(f(1.0).to_bits(), 0, "{name}");
                assert_eq!(f(f32::INFINITY), f32::INFINITY, "{name}");
                assert_eq!(f(-1.0).to_bits(), 0x7fc0_0000, "{name}");
                assert_eq!(f(f32::NEG_INFINITY).to_bits(), 0x7fc0_0000, "{name}");
                assert_eq!(f(-f32::from_bits(1)).to_bits(), 0x7fc0_0000, "{name}");
                assert_eq!(
                    f(f32::from_bits(0x7f80_0001)).to_bits(),
                    0x7fc0_0001,
                    "{name}"
                );
                assert_eq!(
                    f(f32::from_bits(0xffc0_1234)).to_bits(),
                    0xffc0_1234,
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn exact_results() {
        for f in [log2 as F, |x| log2_const(x)] {
            for k in -149..=127 {
                let x = f32::from_bits(if k >= -126 {
                    ((k + 127) as u32) << 23
                } else {
                    1 << (k + 149)
                });
                assert_eq!(f(x), k as f32, "log2(2^{k})");
            }
        }
        for f in [log10 as F, |x| log10_const(x)] {
            let mut p = 1.0_f32;
            for k in 0..=10 {
                assert_eq!(f(p), k as f32, "log10(10^{k})");
                p *= 10.0;
            }
        }
    }

    #[test]
    fn ln_1p_paths_agree_on_a_sample() {
        let step = if cfg!(miri) { 1_000_003 } else { 4099 };
        for bits in (0..=u32::MAX).step_by(step) {
            let x = f32::from_bits(bits);
            assert_eq!(ln_1p(x).to_bits(), ln_1p_const(x).to_bits(), "ln_1p({x:e})");
        }
    }

    #[test]
    fn ln_1p_special_values() {
        for f in [ln_1p as F, |x| ln_1p_const(x)] {
            assert_eq!(f(0.0).to_bits(), 0);
            assert_eq!(f(-0.0).to_bits(), 0x8000_0000);
            assert_eq!(f(-1.0), f32::NEG_INFINITY);
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(-1.0 - f32::EPSILON).to_bits(), 0x7fc0_0000);
            assert_eq!(f(f32::NEG_INFINITY).to_bits(), 0x7fc0_0000);
            assert_eq!(f(f32::from_bits(0x7f80_0001)).to_bits(), 0x7fc0_0001);
            assert_eq!(f(f32::from_bits(0xffc0_1234)).to_bits(), 0xffc0_1234);
            // Tiny inputs return themselves, subnormal ones included.
            for bits in [1, 0x0080_0000, 0x32ff_ffff] {
                let x = f32::from_bits(bits);
                assert_eq!(f(x), x);
                assert_eq!(f(-x), -x);
            }
            // The largest finite input, where 1 + x rounds to x in binary64.
            assert_eq!(f(f32::MAX), ln(f32::MAX));
        }
    }

    #[test]
    fn is_const() {
        const THREE: f32 = log2_const(8.0);
        // `E` as an f32 is 8.3e-8 below e, so its logarithm, 1 - 3.03e-8, lies
        // just below the midpoint 1 - 2^-25 and rounds down.
        const LN_E: f32 = ln_const(core::f32::consts::E);
        const TWO: f32 = log10_const(100.0);
        const LN_2: f32 = ln_1p_const(1.0);
        assert_eq!(THREE, 3.0);
        assert_eq!(LN_E, 1.0 - f32::EPSILON / 2.0);
        assert_eq!(TWO, 2.0);
        assert_eq!(LN_2, core::f32::consts::LN_2);
    }
}
