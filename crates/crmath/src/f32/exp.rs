//! Exponential functions: `2^x`, `e^x`, `10^x` and `e^x - 1`.
//!
//! All write `b^x = 2^e * 2^(i/64) * b^z` with `k = 64 e + i` the nearest
//! integer to `64 x / log_b(2)`. They share the 64-entry table of `2^(i/64)`,
//! the evaluation of the fast path, the rounding test and the shape of the
//! accurate path, and differ in how they find `k` and `z`: `exp2` exactly in
//! `f32`, `exp`, `exp10` and `exp_m1` by a Cody-Waite reduction in binary64.
//! `exp_m1` then subtracts 1 in a way that keeps its relative accuracy near
//! `x = 0`.

use super::tables::exp2::T;
use super::tables::{exp as tab_e, exp_m1 as tab_m1, exp2 as tab_2, exp10 as tab_10};
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous, f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::quiet_f32;
use crate::common::{hw_or_portable, with_hw};

/// Relative error bound of every fast path's `b^x` before the final rounding.
///
/// Each fast path computes `y = s + (s z) r(z)`, where `s = T[i] * 2^e` and
/// `1 + z r(z)` is the polynomial: 2^-48.54 (Sollya, for each base). Two
/// roundings act on the whole result, the table value's and the final
/// addition's. The term `(s z) r(z)` is below 2^-7.4 of `s`
/// (`|z r(z)| < 0.0055`), so the handful of roundings inside it add under
/// 2^-59 of the result. For `exp` and `exp10`, `z` itself carries an error
/// under 2^-60 (see [`cody_waite`]), which moves `b^z` by under 2^-58
/// relative. Under 2^-48.3 in all. The test uses 2^-47 for margin, which
/// costs nothing measurable: the fast path still decides all but about one
/// input in 2^22.
///
/// `exp_m1`'s fast path, `(s - 1) + s (e^z - 1)`, stays under 2^-48.8: its
/// terms cancel by at most a factor of two, so each rounding costs at most two
/// units of 2^-53 of the result (`docs/functions/f32-exp-m1.md`).
const FAST_REL_ERR_LOG2: u32 = 47;

/// `2^-FAST_REL_ERR_LOG2`, for the general rounding test.
const FAST_REL_ERR: f64 = f64::from_bits((1023 - FAST_REL_ERR_LOG2 as u64) << 52);

/// The bits of `2^-126`, the least normal `f32`, as a binary64.
const F32_MIN_NORMAL_BITS: u64 = (1023 - 126) << 52;

/// `2^e` as a binary64, for `e` in `[-1022, 1023]`.
pub(super) const fn pow2(e: i64) -> f64 {
    f64::from_bits(((e.wrapping_add(1023)) as u64) << 52)
}

/// The bits of `T[i].hi`, as integers, for [`scaled_table`]. A separate
/// 8-byte-stride array, so the load's address takes one instruction.
const T_BITS: [u64; 64] = {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = T[i].0.to_bits();
        i = i.wrapping_add(1);
    }
    t
};

/// `1.5 * 2^17`, whose `f32` neighbours are `2^-6` apart. For an `f32` `x`
/// with `|x| < 2^15`, `x + SHIFT_F32` is `x` rounded to the nearest multiple
/// of 1/64, ties to even, plus `SHIFT_F32`, and its bits less those of
/// `SHIFT_F32` are `k = round(64 x)`.
const SHIFT_F32: f32 = 196_608.0;

/// `1.5 * 2^52`, whose binary64 neighbours are 1 apart. For `|t| < 2^51`,
/// `t + SHIFT_F64` is `t` rounded to the nearest integer `k`, ties to even,
/// plus `SHIFT_F64`, and its bits less those of `SHIFT_F64` are `k`.
pub(super) const SHIFT_F64: f64 = 6_755_399_441_055_744.0;

// `scaled_table` reads `k & 63` and `k >> 6` from the bits `b` of a shifted
// sum directly. That needs each shift's own bits to contribute nothing: zero
// in the low 6 bits, and, after `>> 6`, a multiple of 2^12, which `<< 52`
// discards modulo 2^64.
const _: () = {
    let b32 = SHIFT_F32.to_bits() as u64;
    let b64 = SHIFT_F64.to_bits();
    assert!(b32 & 63 == 0 && (b32 >> 6) & 0xfff == 0);
    assert!(b64 & 63 == 0 && (b64 >> 6) & 0xfff == 0);
};

/// The inputs a base's special-value filter decides from their bits.
struct Range {
    /// The bits of the least positive `x` whose result rounds to `+inf`.
    overflow: u32,
    /// The bits of the least `|x|`, for negative `x`, whose result rounds to
    /// `+0`. Above `overflow` for every base, which [`special`] relies on.
    underflow: u32,
    /// The bits of a `|x|` below which the result rounds to 1.
    one: u32,
}

/// One base's polynomials for `b^z`, as generated.
struct Poly {
    /// `c1..=c4` of the fast `1 + c1 z + ... + c4 z^4`.
    fast: [f64; 4],
    /// `c1..=c3` of the accurate `1 + c1 z + ... + c8 z^8`, double-double.
    acc_dd: [(f64, f64); 3],
    /// `c4..=c8` of the accurate polynomial.
    acc: [f64; 5],
}

/// A base reduced by Cody-Waite: `exp` and `exp10`.
struct Base {
    range: Range,
    poly: Poly,
    /// `[RN(1/C), C_HI, C_MID, C_LO]` for `C = log_b(2)/64`; `C_HI` has 39
    /// significant bits.
    reduce: [f64; 4],
}

const RANGE_2: Range = Range {
    overflow: 0x4300_0000,  // 128
    underflow: 0x4316_0000, // 150: 2^-150 is a tie and rounds to the even 0
    one: 0x3300_0000,       // 2^-25: |2^x - 1| < 2^-25 ln 2
};

const POLY_2: Poly = Poly {
    fast: tab_2::P_FAST,
    acc_dd: tab_2::P_ACC_DD,
    acc: tab_2::P_ACC,
};

const BASE_E: Base = Base {
    range: Range {
        overflow: 0x42b1_7218,  // 88.72284 > ln(2^128 (1 - 2^-25))
        underflow: 0x42cf_f1b5, // 103.97208 > 150 ln 2
        one: 0x3300_0000,       // 2^-25: |e^x - 1| < 2^-25 (1 + 2^-25)
    },
    poly: Poly {
        fast: tab_e::P_FAST,
        acc_dd: tab_e::P_ACC_DD,
        acc: tab_e::P_ACC,
    },
    reduce: tab_e::REDUCE,
};

const BASE_10: Base = Base {
    range: Range {
        overflow: 0x421a_209b,  // 38.53184 > log10(2^128 (1 - 2^-25))
        underflow: 0x4234_9e36, // 45.154503 > 150 log10(2)
        one: 0x3200_0000,       // 2^-27: |10^x - 1| < 2^-27 ln 10 (1 + 2^-26)
    },
    poly: Poly {
        fast: tab_10::P_FAST,
        acc_dd: tab_10::P_ACC_DD,
        acc: tab_10::P_ACC,
    },
    reduce: tab_10::REDUCE,
};

const _: () = {
    assert!(RANGE_2.overflow < RANGE_2.underflow);
    assert!(BASE_E.range.overflow < BASE_E.range.underflow);
    assert!(BASE_10.range.overflow < BASE_10.range.underflow);
    assert!(M1_NEG_ONE < BASE_E.range.overflow);
};

/// The bits of the least `|x|`, for negative `x`, from which `exp_m1(x)`
/// rounds to `-1`: 17.32868, the least `f32` above `25 ln 2`, where `e^x`
/// falls below `2^-25`, half the spacing of `f32` values just above `-1`. It
/// cannot equal `2^-25`, since `25 ln 2` is irrational. `exp_m1` overflows
/// from the same threshold as `exp`: `ln(2^128 (1 - 2^-25) + 1)` has the same
/// least `f32` above it.
const M1_NEG_ONE: u32 = 0x418a_a123;

/// The bits of `2^-25`. Below it in magnitude, `exp_m1(x)` rounds to `x`:
/// `e^x - 1 - x` is about `x^2 / 2`, under `2^-26 |x|`, which is less than
/// half the spacing of `f32` values next to `x`, or a quarter of it below a
/// power of two (where the result moves, for negative `x`).
const M1_TINY: u32 = 0x3300_0000;

/// Returns `2^x`, correctly rounded.
///
/// Replaces [`f32::exp2`](https://doc.rust-lang.org/std/primitive.f32.html#method.exp2).
/// [`exp2_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | `+inf` | `+inf` |
/// | `-inf` | `+0` |
/// | NaN | `x`, quieted |
/// | `x >= 128` | `+inf` (overflow) |
/// | `x <= -150` | `+0` (underflow; `2^-150` is a tie and rounds to even) |
///
/// The result is exact when `x` is an integer in `[-149, 127]`, and, as `2^x`
/// is irrational for every other `f32` `x`, never exact or halfway otherwise.
///
/// # Method
///
/// `x = e + i/64 + z` with `|z| <= 1/128`, so `2^x = 2^e * 2^(i/64) * 2^z`
/// with a 64-entry table and a degree-4 polynomial in binary64. If the
/// rounding test fails (about one input in 2^22), a degree-8 polynomial and
/// the table in double-double decide. On AArch64 the fast path uses the
/// hardware's fused multiply-add. Each path is verified on all 2^32 inputs
/// against MPFR.
#[must_use]
#[inline]
pub fn exp2(x: f32) -> f32 {
    if let Some(result) = special(x, &RANGE_2) {
        return result;
    }
    let (b, z) = exp2_reduce(x);
    let s = scaled_table(b as u64);
    let y = hw_or_portable!(fast_hw(s, z, &POLY_2.fast), fast(s, z, &POLY_2.fast));
    match round(y) {
        Some(result) => result,
        None => exp2_accurate(z, b),
    }
}

/// Returns `2^x`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp2`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`exp2`]
/// runs on targets without the hardware instructions [`exp2`] can use.
#[must_use]
#[inline]
pub const fn exp2_const(x: f32) -> f32 {
    if let Some(result) = special(x, &RANGE_2) {
        return result;
    }
    let (b, z) = exp2_reduce(x);
    match round(fast(scaled_table(b as u64), z, &POLY_2.fast)) {
        Some(result) => result,
        None => exp2_accurate(z, b),
    }
}

/// Returns `e^x`, correctly rounded.
///
/// Replaces [`f32::exp`](https://doc.rust-lang.org/std/primitive.f32.html#method.exp).
/// [`exp_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | `+inf` | `+inf` |
/// | `-inf` | `+0` |
/// | NaN | `x`, quieted |
/// | `x >= 88.72284` (`0x42b1_7218`) | `+inf` (overflow) |
/// | `x <= -103.97208` (`0xc2cf_f1b5`) | `+0` (underflow) |
///
/// The result is exact only for `x = 0`: `e^x` is transcendental for every
/// other `f32` `x`, so it is never exact or halfway.
///
/// # Method
///
/// `k = round(64 x / ln 2)` and `z = x - k ln(2)/64` by a Cody-Waite
/// reduction, so `e^x = 2^(k >> 6) * 2^((k & 63)/64) * e^z` with
/// `|z| <= ln(2)/128`, the table of [`exp2`] and a degree-4 polynomial in
/// binary64. If the rounding test fails (about one input in 2^22), `z` in
/// double-double, a degree-8 polynomial and the table in double-double decide.
/// On AArch64 the fast path uses the hardware's fused multiply-add. Each path
/// is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn exp(x: f32) -> f32 {
    hw_or_portable!(exp_hw(x, &BASE_E), exp_portable(x, &BASE_E))
}

/// Returns `e^x`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`exp`]
/// runs on targets without the hardware instructions [`exp`] can use.
#[must_use]
#[inline]
pub const fn exp_const(x: f32) -> f32 {
    exp_portable(x, &BASE_E)
}

/// Returns `10^x`, correctly rounded.
///
/// `std` has no `f32` counterpart. [`exp10_const`] is the same function as a
/// `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | `+inf` | `+inf` |
/// | `-inf` | `+0` |
/// | NaN | `x`, quieted |
/// | `x >= 38.53184` (`0x421a_209b`) | `+inf` (overflow) |
/// | `x <= -45.154503` (`0xc234_9e36`) | `+0` (underflow) |
///
/// The result is exact when `x` is an integer in `[0, 10]`. It is never exact
/// or halfway otherwise: `10^x = 2^x 5^x` needs more than 25 significant bits
/// for an integer `x >= 11`, is not dyadic for a negative integer, and is
/// irrational for every other `f32` `x`.
///
/// # Method
///
/// As for [`exp`], with `log10(2)` in place of `ln 2`:
/// `10^x = 2^(k >> 6) * 2^((k & 63)/64) * 10^z` with `|z| <= log10(2)/128`.
#[must_use]
#[inline]
pub fn exp10(x: f32) -> f32 {
    hw_or_portable!(exp_hw(x, &BASE_10), exp_portable(x, &BASE_10))
}

/// Returns `10^x`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp10`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`exp10`]
/// runs on targets without the hardware instructions [`exp10`] can use.
#[must_use]
#[inline]
pub const fn exp10_const(x: f32) -> f32 {
    exp_portable(x, &BASE_10)
}

/// Returns `e^x - 1`, correctly rounded, accurate even when `x` is near zero.
///
/// Replaces [`f32::exp_m1`](https://doc.rust-lang.org/std/primitive.f32.html#method.exp_m1).
/// [`exp_m1_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `+inf` | `+inf` |
/// | `-inf` | `-1` |
/// | NaN | `x`, quieted |
/// | `x >= 88.72284` (`0x42b1_7218`) | `+inf` (overflow) |
/// | `x <= -17.32868` (`0xc18a_a123`) | `-1` |
/// | `\|x\| < 2^-25` | `x` |
///
/// The result is exact only for `x = 0`: `e^x - 1` is transcendental for
/// every other `f32` `x`, so it is never exact or halfway.
///
/// # Method
///
/// The reduction of [`exp`], `e^x = s e^z` with `s = 2^(k >> 6) 2^((k & 63)/64)`
/// and `|z| <= ln(2)/128`, then `e^x - 1 = (s - 1) + s (e^z - 1)` with a
/// degree-5 polynomial for `e^z - 1` in binary64 and `s` from the table in
/// double-double, so that the subtraction loses nothing when `x` is small. If
/// the rounding test fails, `z` in double-double, a degree-9 polynomial and
/// the table in double-double decide. On AArch64 the fast path uses the
/// hardware's fused multiply-add. Each path is verified on all 2^32 inputs
/// against MPFR.
#[must_use]
#[inline]
pub fn exp_m1(x: f32) -> f32 {
    hw_or_portable!(exp_m1_hw(x), exp_m1_portable(x))
}

/// Returns `e^x - 1`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp_m1`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`exp_m1`]
/// runs on targets without the hardware instructions [`exp_m1`] can use.
#[must_use]
#[inline]
pub const fn exp_m1_const(x: f32) -> f32 {
    exp_m1_portable(x)
}

/// `exp` or `exp10` with binary64 arithmetic only.
#[inline(always)]
const fn exp_portable(x: f32, base: &Base) -> f32 {
    if let Some(result) = special(x, &base.range) {
        return result;
    }
    let (b, kd) = round_to_k(x, base);
    let [_, c_hi, c_mid, _] = base.reduce;
    // x - kd C_HI is exact (see `cody_waite`); one rounding in each step after.
    let z = (x as f64 - kd * c_hi) - kd * c_mid;
    match round(fast(scaled_table(b), z, &base.poly.fast)) {
        Some(result) => result,
        None => exp_accurate(x, b, base),
    }
}

with_hw! {
    /// `exp` or `exp10` with hardware fused multiply-add: the same `k` and
    /// `s`, a `z` with one rounding instead of two, and the same evaluation
    /// with fewer roundings, so the same error bound holds.
    #[inline(always)]
    fn exp_hw(x: f32, base: &Base) -> f32 {
        use crate::common::hw::fma;
        if let Some(result) = special(x, &base.range) {
            return result;
        }
        let (b, kd) = round_to_k(x, base);
        let [_, c_hi, c_mid, _] = base.reduce;
        let z = fma(-kd, c_mid, fma(-kd, c_hi, x as f64));
        match round(fast_hw(scaled_table(b), z, &base.poly.fast)) {
            Some(result) => result,
            None => exp_accurate(x, b, base),
        }
    }
}

/// `exp_m1` with binary64 arithmetic only.
#[inline(always)]
const fn exp_m1_portable(x: f32) -> f32 {
    if let Some(result) = exp_m1_special(x) {
        return result;
    }
    let (b, kd) = round_to_k(x, &BASE_E);
    let [_, c_hi, c_mid, _] = BASE_E.reduce;
    let z = (x as f64 - kd * c_hi) - kd * c_mid;
    let (s, s_m1) = scaled_table_m1(b);
    let c = &tab_m1::P_FAST;
    let z2 = z * z;
    let r = (c[0] + c[1] * z) + z2 * (c[2] + c[3] * z);
    let w = s * z;
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>((w + s_m1) + (w * z) * r) {
        Some(result) => result,
        None => exp_m1_accurate(x, b),
    }
}

with_hw! {
    /// `exp_m1` with hardware fused multiply-add: the same `k`, `s` and
    /// `s - 1`, and `z` and the evaluation with fewer roundings, so the same
    /// error bound holds.
    #[inline(always)]
    fn exp_m1_hw(x: f32) -> f32 {
        use crate::common::hw::fma;
        if let Some(result) = exp_m1_special(x) {
            return result;
        }
        let (b, kd) = round_to_k(x, &BASE_E);
        let [_, c_hi, c_mid, _] = BASE_E.reduce;
        let z = fma(-kd, c_mid, fma(-kd, c_hi, x as f64));
        let (s, s_m1) = scaled_table_m1(b);
        let c = &tab_m1::P_FAST;
        let z2 = z * z;
        let r = fma(z2, fma(c[3], z, c[2]), fma(c[1], z, c[0]));
        let w = s * z;
        match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(fma(w * z, r, w + s_m1)) {
            Some(result) => result,
            None => exp_m1_accurate(x, b),
        }
    }
}

/// The result for inputs decided from their bits alone, or `None` for the
/// general path, which then has a finite result that is not `+0` and does not
/// round to 1.
#[inline(always)]
const fn special(x: f32, range: &Range) -> Option<f32> {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax >= range.overflow {
        // Overflow, underflow, infinite or NaN, or a negative x between the
        // two thresholds, whose result is on the general path.
        if ax > 0x7f80_0000 {
            return Some(quiet_f32(x));
        }
        if ux >> 31 == 0 {
            return Some(f32::INFINITY);
        }
        if ax >= range.underflow {
            return Some(0.0);
        }
    }
    if ax < range.one {
        return Some(1.0);
    }
    None
}

/// The result of `exp_m1` for inputs decided from their bits alone, or `None`
/// for the general path: `2^-25 <= |x|` and `-17.32868 < x < 88.72284`, whose
/// result is a normal `f32` (at least `2^-25.1` in magnitude), finite, and
/// not `-1`.
#[inline(always)]
const fn exp_m1_special(x: f32) -> Option<f32> {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax >= M1_NEG_ONE {
        // NaN, a negative x whose result rounds to -1, overflow, or a positive
        // x below the overflow threshold, whose result is on the general path.
        if ax > 0x7f80_0000 {
            return Some(quiet_f32(x));
        }
        if ux >> 31 != 0 {
            return Some(-1.0);
        }
        if ax >= BASE_E.range.overflow {
            return Some(f32::INFINITY);
        }
    }
    if ax < M1_TINY {
        return Some(x);
    }
    None
}

/// For `x` on `exp2`'s general path (`-150 < x < 128`): the bits `b` of
/// `x + SHIFT_F32`, which encode `k = round(64 x)` (ties to even), and
/// `z = x - k/64` as a binary64, with `|z| <= 1/128`.
///
/// Done in `f32`, so the table index needs no conversion, multiplication or
/// round-to-integer instruction. Every step is exact: `shifted - SHIFT_F32`
/// by Sterbenz's lemma (both lie in `[2^17, 2^18)`), and `x - k/64` because it
/// is a multiple of `ulp(x)` (or `x` itself, when `k = 0`) below `2^-7`, so
/// at most 2^23 times `ulp(x)`.
#[inline(always)]
const fn exp2_reduce(x: f32) -> (u32, f64) {
    let shifted = x + SHIFT_F32;
    (shifted.to_bits(), (x - (shifted - SHIFT_F32)) as f64)
}

/// For `x` on the general path of `exp` or `exp10`: the bits `b` of
/// `RN(x / C) + SHIFT_F64`, which encode `k`, the nearest integer to
/// `RN(x / C)`, and `k` as a binary64. `|x / C| < 2^14` on the general path,
/// far inside the range where the shift works. `k` may differ from
/// `round(x / C)` where `x / C` is within 2^-39 of a half-integer, which only
/// widens `|z| <= C/2` by that much; the polynomials cover `C/2 (1 + 2^-20)`.
#[inline(always)]
const fn round_to_k(x: f32, base: &Base) -> (u64, f64) {
    let shifted = x as f64 * base.reduce[0] + SHIFT_F64;
    (shifted.to_bits(), shifted - SHIFT_F64)
}

/// `k` from the bits `b` of a shifted sum, given the shift's own bits.
#[inline(always)]
pub(super) const fn k_from_bits(b: u64, shift_bits: u64) -> i64 {
    b.wrapping_sub(shift_bits) as i64
}

/// `s = T[k & 63] * 2^(k >> 6)`, from the bits `b` of a shifted sum, by adding
/// `k >> 6` to the table value's exponent field: exact, as `2^-151 < s < 2^128`
/// is far inside the binary64 normal range, and shorter than a multiplication
/// on the way to `s z`, which the evaluation needs early. Every value the fast
/// path derives from `s` stays above 2^-200, so each rounding commutes with
/// the scaling and the error bound is that of `T[i]` alone.
#[inline(always)]
pub(super) const fn scaled_table(b: u64) -> f64 {
    f64::from_bits(T_BITS[(b & 63) as usize].wrapping_add((b >> 6) << 52))
}

/// For `exp_m1`: `s` as [`scaled_table`] gives it, and `s - 1` with the
/// table's low word, `RN((T[i].hi 2^e - 1) + T[i].lo 2^e)`. The subtraction is
/// exact for `s` in `[1/2, 2]` (Sterbenz), the range where it cancels, and the
/// low word makes `s - 1` accurate to `2^-53` of itself there, where `s`'s own
/// rounding error would be up to `2^8` times larger relative to the result.
/// `2^e` is formed like `s`, from `1.0`'s bits.
#[inline(always)]
const fn scaled_table_m1(b: u64) -> (f64, f64) {
    let s = scaled_table(b);
    let scale = f64::from_bits(1.0_f64.to_bits().wrapping_add((b >> 6) << 52));
    (s, (s - 1.0) + T[(b & 63) as usize].1 * scale)
}

/// `s b^z = s + (s z) r(z)` with `r(z) = c1 + c2 z + c3 z^2 + c4 z^3` by
/// Estrin's scheme. Multiplying by `s` inside the last addition instead of
/// after it, and forming `s z` beside `z^2`, leaves a dependent chain of five
/// operations after `z` (Horner's `p(z)` then `s * p` took nine).
#[inline(always)]
pub(super) const fn fast(s: f64, z: f64, c: &[f64; 4]) -> f64 {
    let z2 = z * z;
    let r = (c[0] + c[1] * z) + z2 * (c[2] + c[3] * z);
    s + (s * z) * r
}

with_hw! {
    /// [`fast`] with hardware fused multiply-add: fewer roundings, so the same
    /// error bound holds.
    #[inline(always)]
    pub(super) fn fast_hw(s: f64, z: f64, c: &[f64; 4]) -> f64 {
        use crate::common::hw::fma;
        let z2 = z * z;
        let r = fma(z2, fma(c[3], z, c[2]), fma(c[1], z, c[0]));
        fma(s * z, r, s)
    }
}

/// The rounding test on a fast path's `y`, or `None` when the accurate path
/// must decide.
#[inline(always)]
const fn round(y: f64) -> Option<f32> {
    // y > 0, so comparing bits compares values. Below 2^-126 the result is
    // subnormal and needs the general test, on a cold path so that the
    // functions stay small enough to inline. y stays below 2^128: every
    // general-path input has a result below 2^128 (1 - 2^-25), and y is
    // within 2^-47 of it.
    if y.to_bits() < F32_MIN_NORMAL_BITS {
        return round_subnormal(y);
    }
    f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y)
}

/// [`round`] for `y < 2^-126`, whose result is subnormal (or the least normal
/// `f32`).
#[cold]
#[inline(never)]
const fn round_subnormal(y: f64) -> Option<f32> {
    f32_if_unambiguous(y, y * FAST_REL_ERR)
}

/// The accurate path of `exp2`: `z` is exact.
#[cold]
#[inline(never)]
const fn exp2_accurate(z: f64, b: u32) -> f32 {
    let k = k_from_bits(b as u64, SHIFT_F32.to_bits() as u64);
    accurate_finish(accurate_poly(z, &POLY_2), k)
}

/// The accurate path of `exp` and `exp10`: `z` in double-double, then
/// `b^z = b^zh * b^zl ~ q(zh) (1 + zl ln b)`. `|zl| <= 2^-61`, so the
/// neglected `(zl ln b)^2 / 2` is under 2^-118.
#[cold]
#[inline(never)]
const fn exp_accurate(x: f32, b: u64, base: &Base) -> f32 {
    let k = k_from_bits(b, SHIFT_F64.to_bits());
    let z = cody_waite(x, k as f64, &base.reduce);
    let q = accurate_poly(z.hi, &base.poly);
    // ln b is c1 of the accurate polynomial.
    let q = dd::add(q, dd::mul_f64(q, z.lo * base.poly.acc_dd[0].0));
    accurate_finish(q, k)
}

/// The accurate path of `exp_m1`: `z` in double-double, then
/// `e^z - 1 = (e^zh - 1) + e^zh (e^zl - 1) ~ q + (1 + q) zl` with `q` the
/// degree-9 polynomial at `zh`, and `(s - 1) + s (e^z - 1)` with `s` from the
/// table in double-double. `|zl| <= 2^-61`, so the neglected `zl^2 / 2` is
/// under 2^-122, and `zl = 0` when `k = 0`. The terms cancel by at most a
/// factor of two (`docs/functions/f32-exp-m1.md`), so the relative error
/// before rounding stays under 2^-95.
#[cold]
#[inline(never)]
const fn exp_m1_accurate(x: f32, b: u64) -> f32 {
    let k = k_from_bits(b, SHIFT_F64.to_bits());
    let z = cody_waite(x, k as f64, &BASE_E.reduce);
    // z + c2 z^2 + ... + c9 z^9 at zh, by Horner's scheme.
    let zh = z.hi;
    let mut q = Dd::from_f64(tab_m1::P_ACC[4]);
    q = dd::add_f64(dd::mul_f64(q, zh), tab_m1::P_ACC[3]);
    q = dd::add_f64(dd::mul_f64(q, zh), tab_m1::P_ACC[2]);
    q = dd::add_f64(dd::mul_f64(q, zh), tab_m1::P_ACC[1]);
    q = dd::add_f64(dd::mul_f64(q, zh), tab_m1::P_ACC[0]);
    q = dd::add(dd::mul_f64(q, zh), Dd::from_pair(tab_m1::P_ACC_DD[2]));
    q = dd::add(dd::mul_f64(q, zh), Dd::from_pair(tab_m1::P_ACC_DD[1]));
    q = dd::add(dd::mul_f64(q, zh), Dd::from_pair(tab_m1::P_ACC_DD[0]));
    q = dd::add_f64(dd::mul_f64(q, zh), 1.0);
    let q = dd::mul_f64(q, zh);
    let q = dd::add_f64(q, z.lo * (1.0 + q.hi));
    let s = Dd::from_pair(T[(k & 63) as usize]).scale(pow2(k >> 6));
    f32_nearest(dd::add(dd::add_f64(s, -1.0), dd::mul(s, q)))
}

/// `z = x - kd C` in double-double, for the accurate path.
///
/// `x - kd C_HI` is exact. `kd C_HI` is exact (`|k| < 2^14` and 39-bit
/// `C_HI`) and a multiple of `ulp(C_HI)`; when `k != 0`, `|x| > C/4`, so `x`
/// is a multiple of that too, and the difference, below `C` in magnitude,
/// fits in 53 bits. When `k = 0` it is `x`. `kd C_MID` is exact as a
/// double-double, and `kd C_LO` and `C`'s own remainder (2^-156 relative) are
/// far below 2^-100 of `z`. The fast paths use the same first two terms with
/// one or two roundings, an error under 2^-60.
#[inline(always)]
pub(super) const fn cody_waite(x: f32, kd: f64, reduce: &[f64; 4]) -> Dd {
    let [_, c_hi, c_mid, c_lo] = *reduce;
    let z0 = Dd::from_f64(x as f64 - kd * c_hi);
    let p = dd::two_prod(kd, c_mid);
    let z = dd::add(
        z0,
        Dd {
            hi: -p.hi,
            lo: -p.lo,
        },
    );
    dd::add_f64(z, -(kd * c_lo))
}

/// `1 + c1 z + ... + c8 z^8` in double-double, by Horner's scheme.
#[inline(always)]
const fn accurate_poly(z: f64, p: &Poly) -> Dd {
    let mut q = Dd::from_f64(p.acc[4]);
    q = dd::add_f64(dd::mul_f64(q, z), p.acc[3]);
    q = dd::add_f64(dd::mul_f64(q, z), p.acc[2]);
    q = dd::add_f64(dd::mul_f64(q, z), p.acc[1]);
    q = dd::add_f64(dd::mul_f64(q, z), p.acc[0]);
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(p.acc_dd[2]));
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(p.acc_dd[1]));
    q = dd::add(dd::mul_f64(q, z), Dd::from_pair(p.acc_dd[0]));
    dd::add_f64(dd::mul_f64(q, z), 1.0)
}

/// `T[k & 63] * 2^(k >> 6) * q` in double-double, then rounded: relative
/// error under 2^-93 before rounding (polynomial 2^-93.85 at worst, plus
/// double-double arithmetic). The scaling is exact, so a subnormal result
/// comes from a single rounding.
#[inline(always)]
const fn accurate_finish(q: Dd, k: i64) -> f32 {
    let t = Dd::from_pair(T[(k & 63) as usize]);
    f32_nearest(dd::mul(t, q).scale(pow2(k >> 6)))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::{exp, exp_const, exp_m1, exp_m1_const, exp2, exp2_const, exp10, exp10_const};

    type F = fn(f32) -> f32;

    /// Each run-time function and its `const` twin, by name.
    const PAIRS: [(&str, F, F); 3] = [
        ("exp2", exp2, |x| exp2_const(x)),
        ("exp", exp, |x| exp_const(x)),
        ("exp10", exp10, |x| exp10_const(x)),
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
                assert_eq!(f(0.0), 1.0, "{name}");
                assert_eq!(f(-0.0), 1.0, "{name}");
                assert_eq!(f(f32::INFINITY), f32::INFINITY, "{name}");
                assert_eq!(f(f32::NEG_INFINITY).to_bits(), 0, "{name}");
                assert_eq!(f(f32::MAX), f32::INFINITY, "{name}");
                assert_eq!(f(f32::MIN).to_bits(), 0, "{name}");
                assert_eq!(
                    f(f32::from_bits(0x7f80_0001)).to_bits(),
                    0x7fc0_0001,
                    "{name}"
                );
                assert_eq!(
                    f(f32::from_bits(0xffa0_0000)).to_bits(),
                    0xffe0_0000,
                    "{name}"
                );
            }
        }
    }

    /// The overflow and underflow thresholds: the last finite result and the
    /// first infinite one, and the least subnormal and the first `+0`.
    #[test]
    fn thresholds() {
        let cases: [(F, u32, u32); 6] = [
            (exp2, 0x4300_0000, 0x4316_0000),
            (|x| exp2_const(x), 0x4300_0000, 0x4316_0000),
            (exp, 0x42b1_7218, 0x42cf_f1b5),
            (|x| exp_const(x), 0x42b1_7218, 0x42cf_f1b5),
            (exp10, 0x421a_209b, 0x4234_9e36),
            (|x| exp10_const(x), 0x421a_209b, 0x4234_9e36),
        ];
        for (f, overflow, underflow) in cases {
            assert!(f(f32::from_bits(overflow - 1)).is_finite());
            assert_eq!(f(f32::from_bits(overflow)), f32::INFINITY);
            assert_eq!(f(-f32::from_bits(underflow - 1)).to_bits(), 1);
            assert_eq!(f(-f32::from_bits(underflow)).to_bits(), 0);
        }
    }

    #[test]
    fn exact_results() {
        for (f, f_const) in [(exp2 as F, (|x| exp2_const(x)) as F)] {
            for k in -149..=127 {
                let want = f32::from_bits(if k >= -126 {
                    ((k + 127) as u32) << 23
                } else {
                    1 << (k + 149)
                });
                assert_eq!(f(k as f32), want, "2^{k}");
                assert_eq!(f_const(k as f32), want, "2^{k}");
            }
        }
        let mut p = 1.0_f32;
        for k in 0..=10 {
            assert_eq!(exp10(k as f32), p, "10^{k}");
            assert_eq!(exp10_const(k as f32), p, "10^{k}");
            p *= 10.0;
        }
    }

    #[test]
    fn exp_m1_paths_agree_on_a_sample() {
        let step = if cfg!(miri) { 1_000_003 } else { 4099 };
        for bits in (0..=u32::MAX).step_by(step) {
            let x = f32::from_bits(bits);
            assert_eq!(
                exp_m1(x).to_bits(),
                exp_m1_const(x).to_bits(),
                "exp_m1({x:e})"
            );
        }
    }

    #[test]
    fn exp_m1_special_values_and_thresholds() {
        for f in [exp_m1 as F, |x| exp_m1_const(x)] {
            assert_eq!(f(0.0).to_bits(), 0);
            assert_eq!(f(-0.0).to_bits(), 0x8000_0000);
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(f32::NEG_INFINITY), -1.0);
            assert_eq!(f(f32::from_bits(0x7f80_0001)).to_bits(), 0x7fc0_0001);
            assert_eq!(f(f32::from_bits(0xffa0_0000)).to_bits(), 0xffe0_0000);
            // Tiny inputs return themselves, subnormal ones included.
            for bits in [1, 0x0080_0000, 0x32ff_ffff] {
                let x = f32::from_bits(bits);
                assert_eq!(f(x), x);
                assert_eq!(f(-x), -x);
            }
            // Overflow, and the last result above -1 before it rounds to -1.
            assert!(f(f32::from_bits(0x42b1_7217)).is_finite());
            assert_eq!(f(f32::from_bits(0x42b1_7218)), f32::INFINITY);
            assert_eq!(f(-f32::from_bits(0x418a_a122)), -1.0 + f32::EPSILON / 2.0);
            assert_eq!(f(-f32::from_bits(0x418a_a123)), -1.0);
        }
    }

    #[test]
    fn is_const() {
        const HALF: f32 = exp2_const(-1.0);
        const ROOT2: f32 = exp2_const(0.5);
        const E: f32 = exp_const(1.0);
        const HUNDRED: f32 = exp10_const(2.0);
        const E_M1: f32 = exp_m1_const(1.0);
        assert_eq!(HALF, 0.5);
        assert_eq!(ROOT2, core::f32::consts::SQRT_2);
        assert_eq!(E, core::f32::consts::E);
        assert_eq!(HUNDRED, 100.0);
        // e - 1 = 1.71828183, nearer the f32 1.71828187 than `E - 1.0`'s
        // 1.71828175.
        assert_eq!(E_M1, 1.718_281_9);
    }
}
