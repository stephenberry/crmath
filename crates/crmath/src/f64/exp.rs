//! Exponential functions: `2^x`, `e^x`, `10^x` and `e^x - 1`.
//!
//! All write `b^x = 2^e * 2^(i0/64) * 2^(i1/4096) * b^z` with
//! `k = 4096 e + 64 i0 + i1` the nearest integer to `4096 x log2(b)`: two
//! 64-entry tables in double-double and a degree-4 polynomial, after the
//! structure of CORE-MATH's `exp2`, `exp` and `exp10` (Sibidanov). `exp2`
//! finds `k` and `z` exactly; `exp`, `exp10` and `exp_m1` by a Cody-Waite
//! reduction, `exp_m1` with `z` as a double-double, as it subtracts 1.
//! The portable path forms its exact products without fused multiply-add; the
//! run-time functions on AArch64 use the hardware's. Where the rounding test
//! fails, the accurate path computes `b^x` in fixed point from the exact
//! input. See `docs/functions/f64-exp2.md`, `f64-exp-exp10.md` and
//! `f64-exp-m1.md`.

use super::tables::exp::{
    LN2_4096_HI, LN2_4096_LO, LOG10_2_4096_HI, LOG10_2_4096_LO, P_EXP, P_EXP_M1, P_EXP10, SCALE_10,
    SCALE_E,
};
use super::tables::exp2::{P_FAST, T0, T1};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::{exp2_frac, exp2_frac_err};
use crate::common::fixed_tables::{INV_LN2_FIX, LOG2_10_FIX};
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction bits of a binary64.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// `1.5 * 2^52`, whose binary64 neighbours are 1 apart. For `|t| < 2^51`,
/// `t + SHIFT` is `t` rounded to the nearest integer `k`, ties to even, plus
/// `SHIFT`, and its bits less those of `SHIFT` are `k`.
pub(super) const SHIFT: f64 = 6_755_399_441_055_744.0;

/// The inputs of an exponential whose results follow from their bits alone,
/// as magnitudes (the bits of `|x|`). The underflow threshold lies above the
/// overflow one, which [`special`] relies on.
struct Range {
    /// From it up, a positive `x` overflows to `+inf`.
    overflow: u64,
    /// From it up, a negative `x` gives `+0`.
    underflow: u64,
    /// Below it, the result rounds to 1.
    one: u64,
}

/// `2^x`'s thresholds:
///
/// - 1024: from it on, `2^x` overflows. Below it the result is finite: the
///   largest such `x`, `1024 - 2^-42`, gives `2^1024 (1 - 2^-42.5)`, below
///   the overflow boundary `2^1024 (1 - 2^-54)`.
/// - -1075: from it down, `2^x <= 2^-1075`, half the least subnormal, and
///   rounds to `+0` (at `x = -1075` exactly, a tie, to even).
/// - `2^-54`: below it in magnitude, `2^x` rounds to 1:
///   `|2^x - 1| < 2^-54 ln 2 (1 + 2^-54)`, inside `(1 - 2^-54, 1 + 2^-53)`,
///   the values that round to 1.
const RANGE_2: Range = Range {
    overflow: 0x4090_0000_0000_0000,
    underflow: 0x4090_cc00_0000_0000,
    one: 0x3c90_0000_0000_0000,
};

/// The fast path's error bound per unit of `|z|` for `2^x`: `2^-50`, above
/// the `7 * 2^-53 |z|` that the evaluation can lose. See [`fast_value`].
const ERR_Z_2: f64 = f64::from_bits((1023 - 50) << 52);

/// The fast path's error bound relative to the result for `2^x`: `2^-69`,
/// above the polynomial's `2^-69.77` and the tables' and products'
/// `2^-102.8`, with the rounding test's own `2^-104` margin.
const ERR_REL_2: f64 = f64::from_bits((1023 - 69) << 52);

/// An exponential `b^x` reduced by Cody-Waite, `e^x` or `10^x`.
struct Base {
    range: Range,
    /// `RN(4096 log2(b))`.
    scale: f64,
    /// `log_b(2)/4096` as `C_HI + C_LO`, `C_HI` with 30 significant bits.
    c_hi: f64,
    c_lo: f64,
    /// `1 + z (c1 + c2 z + c3 z^2 + c4 z^3) ~ b^z`.
    poly: [f64; 4],
    /// The fast path's error bound per unit of `|z|`, and relative to the
    /// result; see `docs/functions/f64-exp-exp10.md`.
    err_z: f64,
    err_rel: f64,
    /// `log2(b)` in fixed point, for the accurate path.
    log2_b: &'static [u64; 6],
    /// Whether integer powers come from [`POW10`] (for `b = 10`).
    pow10: bool,
}

/// `e^x`'s thresholds, the reduction for `b = e` and its error bounds:
///
/// - 709.782712893384 (`0x1.62e42fefa39fp+9`), the least `f64` above
///   `ln(2^1024 (1 - 2^-54))`, from which `e^x` rounds to `+inf`;
/// - 745.1332191019412 (`0x1.74910d52d3052p+9`), the least `f64` magnitude
///   above `1075 ln 2`, from which `e^-|x|` lies below `2^-1075` and rounds
///   to `+0` (`e^x` is never exactly `2^-1075`);
/// - `2^-54`, as for `2^x`: `|e^x - 1| < 2^-54 (1 + 2^-54)`.
///
/// The bounds `2^-49 |z|` and `2^-75` cover the fast path's `12.1 * 2^-53 |z|`
/// and `2^-76.1`.
const BASE_E: Base = Base {
    range: Range {
        overflow: 0x4086_2e42_fefa_39f0,
        underflow: 0x4087_4910_d52d_3052,
        one: 0x3c90_0000_0000_0000,
    },
    scale: SCALE_E,
    c_hi: LN2_4096_HI,
    c_lo: LN2_4096_LO,
    poly: P_EXP,
    err_z: f64::from_bits((1023 - 49) << 52),
    err_rel: f64::from_bits((1023 - 75) << 52),
    log2_b: &INV_LN2_FIX,
    pow10: false,
};

/// `10^x`'s thresholds, the reduction for `b = 10` and its error bounds:
///
/// - 308.25471555991675 (`0x1.34413509f79ffp+8`), the least `f64` above
///   `log10(2^1024 (1 - 2^-54))`, from which `10^x` rounds to `+inf`;
/// - 323.60642622752616 (`0x1.439b746e36b53p+8`), the least `f64` magnitude
///   above `1075 log10(2)`, from which `10^-|x|` rounds to `+0`;
/// - `0x1.bcb7b1526e50fp-56`, the least `f64` above `2^-54/ln(10)` with
///   `10^-x` below `1 - 2^-54`: below it in magnitude, `10^x` rounds to 1.
///
/// The bounds `2^-48 |z|` and `2^-67` cover the fast path's
/// `27.7 * 2^-53 |z|` and `2^-68.2`.
const BASE_10: Base = Base {
    range: Range {
        overflow: 0x4073_4413_509f_79ff,
        underflow: 0x4074_39b7_46e3_6b53,
        one: 0x3c7b_cb7b_1526_e50f,
    },
    scale: SCALE_10,
    c_hi: LOG10_2_4096_HI,
    c_lo: LOG10_2_4096_LO,
    poly: P_EXP10,
    err_z: f64::from_bits((1023 - 48) << 52),
    err_rel: f64::from_bits((1023 - 67) << 52),
    log2_b: &LOG2_10_FIX,
    pow10: true,
};

const _: () = {
    assert!(RANGE_2.overflow < RANGE_2.underflow);
    assert!(BASE_E.range.overflow < BASE_E.range.underflow);
    assert!(BASE_10.range.overflow < BASE_10.range.underflow);
};

/// `10^n` for `n` in `0..24`: exact up to `10^22`, and `10^23`, which lies
/// halfway between two `f64` values (`5^23` has 54 significant bits), rounded
/// to even. Each product rounds once, from an exact `10^(n - 1)`.
const POW10: [f64; 24] = {
    let mut table = [1.0; 24];
    let mut n = 1;
    while n < 24 {
        table[n] = table[n.wrapping_sub(1)] * 10.0;
        n = n.wrapping_add(1);
    }
    table
};

/// `e^x - 1`'s thresholds, as magnitudes (the bits of `|x|`):
///
/// - `2^-53`: below it, `e^x - 1` rounds to `x` itself, as `e^x - 1 - x` is
///   about `x^2/2`, under a quarter of the spacing of `f64` values next to
///   `x`.
/// - 37.42994775023705 (`0x1.2b708872320e2p+5`), the least `f64` above
///   `54 ln 2`: from it down, `e^x < 2^-54` and `e^x - 1` rounds to -1.
/// - The overflow threshold is `e^x`'s: `ln(2^1024 (1 - 2^-54) + 1)` lies
///   below the same least `f64`, 709.782712893384.
const EXP_M1_TINY: u64 = 0x3ca0_0000_0000_0000;
const EXP_M1_MINUS_ONE: u64 = 0x4042_b708_8723_20e2;

/// Below it in magnitude, `2^-14`, `exp_m1`'s reduction gives `k = 0` and
/// `z = x`, and the fast path is the polynomial alone.
const EXP_M1_SMALL: u64 = 0x3f10_0000_0000_0000;

/// `exp_m1`'s fast-path error bound per unit of `|z|`: `2^-63`, above the
/// `1.5 * 2^-64 |z|` that the polynomial and its evaluation can lose,
/// scaled by the table value `t < 2`. See `docs/functions/f64-exp-m1.md`.
const ERR_Z_M1: f64 = f64::from_bits((1023 - 63) << 52);

/// `exp_m1`'s fast-path error bound relative to the result: `2^-74`, above
/// the reduction's `|k| 2^-98.1`, the table's `2^-101.8` and the sums'
/// `2^-104` absolute, relative to results at least `|k| 2^-14.56`, or `1/2`
/// for `|x| > ln 2`, and the rounding test's own margin.
const ERR_REL_M1: f64 = f64::from_bits((1023 - 74) << 52);

/// Returns `2^x`, correctly rounded.
///
/// Replaces [`f64::exp2`](https://doc.rust-lang.org/std/primitive.f64.html#method.exp2).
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
/// | `x >= 1024` | `+inf` (overflow) |
/// | `x <= -1075` | `+0` (underflow; `2^-1075` is a tie and rounds to even) |
///
/// The result is exact when `x` is an integer in `[-1074, 1023]`, and, as
/// `2^x` is irrational for every other `f64` `x`, never exact or halfway
/// otherwise.
///
/// # Method
///
/// `x = e + i0/64 + i1/4096 + z` with `|z| <= 2^-13`, so
/// `2^x = 2^e * 2^(i0/64) * 2^(i1/4096) * 2^z` with two 64-entry tables in
/// double-double and a degree-4 polynomial. If the rounding test fails (about
/// one input in 2^11), `2^x` is computed in 126-bit fixed point from the
/// exact input, and in 382-bit fixed point where that cannot decide. On
/// AArch64 the fast path uses the hardware's fused multiply-add; elsewhere,
/// and in [`exp2_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn exp2(x: f64) -> f64 {
    hw_or_portable!(exp2_hw(x), exp2_const(x))
}

/// Returns `2^x`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp2`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn exp2_const(x: f64) -> f64 {
    if let Some(result) = special(x, &RANGE_2) {
        return result;
    }
    let (k, z) = reduce(x);
    match round_fast(fast_value(k, z, P_FAST, ERR_Z_2, ERR_REL_2)) {
        Some(result) => result,
        None => accurate(x),
    }
}

/// Returns `e^x`, correctly rounded.
///
/// Replaces [`f64::exp`](https://doc.rust-lang.org/std/primitive.f64.html#method.exp).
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
/// | `x >= 709.782712893384` (`0x1.62e42fefa39fp+9`) | `+inf` (overflow) |
/// | `x <= -745.1332191019412` (`-0x1.74910d52d3052p+9`) | `+0` (underflow) |
///
/// The result is exact only for `x = 0`: `e^x` is transcendental for every
/// other `f64` `x` (Lindemann), so never exact or halfway.
///
/// # Method
///
/// `k = round(4096 x / ln 2)` and `z = x - k ln(2)/4096` by a Cody-Waite
/// reduction, `|z| < 2^-13.52`, so `e^x = 2^(k/4096) e^z` with the tables of
/// [`exp2`] and a degree-4 polynomial. If the rounding test fails (about one
/// input in 2^10), `e^x = 2^(x/ln 2)` is computed in fixed point from the
/// exact input, as for [`exp2`]. On AArch64 the fast path uses the hardware's
/// fused multiply-add; elsewhere, and in [`exp_const`], only binary64 and
/// integer arithmetic.
#[must_use]
#[inline]
pub fn exp(x: f64) -> f64 {
    hw_or_portable!(base_hw(x, &BASE_E), base_const(x, &BASE_E))
}

/// Returns `e^x`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn exp_const(x: f64) -> f64 {
    base_const(x, &BASE_E)
}

/// Returns `10^x`, correctly rounded.
///
/// `std` has no `f64` counterpart. [`exp10_const`] is the same function as a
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
/// | `x >= 308.25471555991675` (`0x1.34413509f79ffp+8`) | `+inf` (overflow) |
/// | `x <= -323.60642622752616` (`-0x1.439b746e36b53p+8`) | `+0` (underflow) |
///
/// The result is exact when `x` is an integer in `[0, 22]`, and halfway
/// between two `f64` values for `x = 23` (it rounds to even,
/// `0x1.52d02c7e14af6p+76`). It is never exact or halfway otherwise:
/// `10^x = 2^x 5^x` needs more than 54 significant bits for an integer
/// `x >= 24`, is not dyadic for a negative integer, and is irrational for
/// every other `f64` `x`.
///
/// # Method
///
/// As for [`exp`], with `log10(2)` in place of `ln 2`:
/// `10^x = 2^(k/4096) 10^z` with `|z| < 2^-14.73`. Integers in `[1, 23]`
/// come from a table.
#[must_use]
#[inline]
pub fn exp10(x: f64) -> f64 {
    hw_or_portable!(base_hw(x, &BASE_10), base_const(x, &BASE_10))
}

/// Returns `10^x`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp10`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn exp10_const(x: f64) -> f64 {
    base_const(x, &BASE_10)
}

/// Returns `e^x - 1`, correctly rounded, accurate even when `x` is near zero.
///
/// Replaces [`f64::exp_m1`](https://doc.rust-lang.org/std/primitive.f64.html#method.exp_m1).
/// [`exp_m1_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `+inf` | `+inf` |
/// | `-inf` | `-1` |
/// | NaN | `x`, quieted |
/// | `x >= 709.782712893384` (`0x1.62e42fefa39fp+9`) | `+inf` (overflow) |
/// | `x <= -37.42994775023705` (`-0x1.2b708872320e2p+5`) | `-1` |
/// | `\|x\| < 2^-53` | `x` |
///
/// The result is exact only for `x = 0`: `e^x - 1` is transcendental for
/// every other `f64` `x` (Lindemann), so never exact or halfway.
///
/// # Method
///
/// The reduction of [`exp`], `e^x = 2^(k/4096) e^z` with `|z| < 2^-13.52`,
/// but with `z` as a double-double, and `e^x - 1 = (t - 2^-e) + t (e^z - 1)`
/// in units of `2^e`, with `t` from the tables of [`exp2`] in double-double
/// and a degree-5 polynomial for `e^z - 1`, summed with exact products and
/// sums, so that the subtraction loses nothing when `x` is small. Below
/// `2^-14` in magnitude, `k = 0` and the polynomial alone gives the result.
/// If the rounding test fails (about one input in 2^9 near zero, fewer
/// elsewhere), `e^x - 1` is computed in fixed point from the exact input: by
/// its series below `1/4` in magnitude, and from [`exp`]'s above. On AArch64
/// the fast path uses the hardware's fused multiply-add; elsewhere, and in
/// [`exp_m1_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn exp_m1(x: f64) -> f64 {
    hw_or_portable!(exp_m1_hw(x), exp_m1_const(x))
}

/// Returns `e^x - 1`, correctly rounded, as a `const fn`.
///
/// The same function as [`exp_m1`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn exp_m1_const(x: f64) -> f64 {
    if !exp_m1_general(x) {
        return exp_m1_special(x);
    }
    let fast = if x.to_bits() & !SIGN < EXP_M1_SMALL {
        exp_m1_small(x)
    } else {
        exp_m1_value(x)
    };
    match round_fast(fast) {
        Some(result) => result,
        None => exp_m1_accurate(x),
    }
}

/// The fast path's value: `hi + lo ~ b^x 2^-e`, with `hi` in `(1/2, 2)` and
/// `|lo| < 2^-12.5`, not necessarily normalized, and `err`, a bound of the
/// error of `hi + lo` plus `2^-53 (|lo| + err)`, as the rounding test
/// ([`f64_if_unambiguous`]) requires. For `exp_m1`, `hi + lo ~ (e^x - 1)
/// 2^-e`, of any sign, below `2^56` in magnitude.
#[derive(Clone, Copy)]
pub(super) struct Fast {
    pub(super) e: i64,
    pub(super) hi: f64,
    pub(super) lo: f64,
    pub(super) err: f64,
}

with_hw! {
    /// [`exp2_const`] with hardware fused multiply-add in the reduction and
    /// the fast path's value. The reduction's results are the same, and the
    /// value rounds fewer times, so the same error bound holds; see
    /// `docs/functions/f64-exp2.md`.
    #[inline(always)]
    fn exp2_hw(x: f64) -> f64 {
        if let Some(result) = special(x, &RANGE_2) {
            return result;
        }
        let (k, z) = reduce_hw(x);
        match round_fast(fast_value_hw(k, z, P_FAST, ERR_Z_2, ERR_REL_2)) {
            Some(result) => result,
            None => accurate(x),
        }
    }

    /// [`reduce`] with fused multiply-add, with the same results:
    /// `4096 x + SHIFT` and `x - k/4096` each round once where [`reduce`]
    /// rounds them in two exact steps and one inexact step, so to the same
    /// values.
    #[inline(always)]
    fn reduce_hw(x: f64) -> (i64, f64) {
        use crate::common::hw::fma;
        let shifted = fma(x, 4096.0, SHIFT);
        let kd = shifted - SHIFT;
        let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        (k, fma(kd, -1.0 / 4096.0, x))
    }

    /// [`base_const`] with hardware fused multiply-add in the reduction and
    /// the fast path's value. The reduction may pick a `k` one away from
    /// [`reduce_base`]'s where `4096 x log2(b)` lies within `2^-30` of a
    /// half-integer, inside the polynomial's range either way, and its `z`
    /// rounds once instead of twice; the value rounds fewer times. The same
    /// error bounds hold; see `docs/functions/f64-exp-exp10.md`.
    #[inline(always)]
    fn base_hw(x: f64, base: &Base) -> f64 {
        if let Some(result) = special(x, &base.range) {
            return result;
        }
        if let Some(result) = power_of_ten(x, base) {
            return result;
        }
        let (k, z) = reduce_base_hw(x, base);
        match round_fast(fast_value_hw(k, z, base.poly, base.err_z, base.err_rel)) {
            Some(result) => result,
            None => base_accurate(x, base),
        }
    }

    /// [`reduce_base`] with fused multiply-add: `k` the integer nearest
    /// `RN(x scale + SHIFT)`, and `z = RN(x - k C_HI - k C_LO)`, where
    /// `x - k C_HI` is exact, as in [`reduce_base`].
    #[inline(always)]
    fn reduce_base_hw(x: f64, base: &Base) -> (i64, f64) {
        use crate::common::hw::fma;
        let shifted = fma(x, base.scale, SHIFT);
        let kd = shifted - SHIFT;
        let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        (k, fma(-kd, base.c_lo, fma(-kd, base.c_hi, x)))
    }

    /// [`fast_value`] with fused multiply-add: the tables' product as
    /// `p + t_lo`, `p = RN(T0.hi T1.hi)` and `t_lo` its exact error plus the
    /// cross terms, unnormalized (`|t_lo| < 2^-50.7`), within the same
    /// `7 * 2^-106` as [`dd::mul`]; the polynomial with fewer roundings; and
    /// the value as `p + RN(p q + t_lo)`, unnormalized. Leaving out
    /// [`fast_value`]'s last Fast2Sum adds `2^-53 |lo|`, under `2^-52 |q|
    /// + 2^-103.7`, to what the bound must cover, which it does; see
    /// `docs/functions/f64-exp2.md`.
    #[inline(always)]
    fn fast_value_hw(k: i64, z: f64, poly: [f64; 4], err_z: f64, err_rel: f64) -> Fast {
        use crate::common::hw::fma;
        let (a_hi, a_lo) = T0[((k >> 6) & 63) as usize];
        let (b_hi, b_lo) = T1[(k & 63) as usize];
        let p = a_hi * b_hi;
        let t_lo = fma(a_hi, b_hi, -p) + fma(a_hi, b_lo, a_lo * b_hi);
        let [c1, c2, c3, c4] = poly;
        let q = z * fma(z * z, fma(z, c4, c3), fma(z, c2, c1));
        Fast {
            e: k >> 12,
            hi: p,
            lo: fma(p, q, t_lo),
            err: err_z * z.abs() + err_rel * p,
        }
    }

    /// [`exp_m1_const`] with hardware fused multiply-add in the reduction,
    /// the polynomial and the products; see `docs/functions/f64-exp-m1.md`.
    #[inline(always)]
    fn exp_m1_hw(x: f64) -> f64 {
        if !exp_m1_general(x) {
            return exp_m1_special(x);
        }
        let fast = if x.to_bits() & !SIGN < EXP_M1_SMALL {
            exp_m1_small_hw(x)
        } else {
            exp_m1_value_hw(x)
        };
        match round_fast(fast) {
            Some(result) => result,
            None => exp_m1_accurate(x),
        }
    }

    /// [`exp_m1_small`] with fused multiply-add in the polynomial.
    #[inline(always)]
    fn exp_m1_small_hw(x: f64) -> Fast {
        Fast {
            e: 0,
            hi: x,
            lo: exp_m1_tail_hw(x, 0.0),
            err: ERR_Z_M1 * x.abs(),
        }
    }

    /// [`exp_m1_value`] with fused multiply-add. `k` may be one away from
    /// the portable path's, as in [`reduce_base_hw`], and `z` is the same
    /// double-double up to the product `k C_LO`, which is exact here. The
    /// table value is left unnormalized as `p + t_lo`, as in
    /// [`fast_value_hw`], and so is the result, as `h.hi + lo`, with the
    /// relative term taken on `h.hi`.
    #[inline(always)]
    fn exp_m1_value_hw(x: f64) -> Fast {
        use crate::common::hw::fma;
        let shifted = fma(x, SCALE_E, SHIFT);
        let kd = shifted - SHIFT;
        let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        let dx = fma(-kd, LN2_4096_HI, x);
        let c_hi = kd * LN2_4096_LO;
        let c_lo = fma(kd, LN2_4096_LO, -c_hi);
        let z = dd::two_sum(dx, -c_hi);
        let zl = z.lo - c_lo;
        let (a_hi, a_lo) = T0[((k >> 6) & 63) as usize];
        let (b_hi, b_lo) = T1[(k & 63) as usize];
        let t = a_hi * b_hi;
        let t_lo = fma(a_hi, b_hi, -t) + fma(a_hi, b_lo, a_lo * b_hi);
        let ql = exp_m1_tail_hw(z.hi, zl);
        let e = k >> 12;
        let a = dd::two_sum(t, -unit_below(e));
        let p_hi = t * z.hi;
        let p_lo = fma(t, z.hi, -p_hi);
        let h = dd::two_sum(a.hi, p_hi);
        let lo = h.lo + ((a.lo + p_lo) + fma(t, ql, fma(t_lo, z.hi, t_lo)));
        Fast {
            e,
            hi: h.hi,
            lo,
            err: ERR_Z_M1 * z.hi.abs() + ERR_REL_M1 * h.hi.abs(),
        }
    }

    /// [`exp_m1_tail`] with fused multiply-add.
    #[inline(always)]
    fn exp_m1_tail_hw(zh: f64, zl: f64) -> f64 {
        use crate::common::hw::fma;
        let [c2, c3, c4, c5] = P_EXP_M1;
        let p = fma(zh * zh, fma(zh, c5, c4), fma(zh, c3, c2));
        fma(zh, fma(zh, p, zl), zl)
    }
}

/// `b^x` for `b = e` or 10 ([`BASE_E`] or [`BASE_10`]): the portable path
/// that [`exp_const`] and [`exp10_const`] run.
#[inline(always)]
const fn base_const(x: f64, base: &Base) -> f64 {
    if let Some(result) = special(x, &base.range) {
        return result;
    }
    if let Some(result) = power_of_ten(x, base) {
        return result;
    }
    let (k, z) = reduce_base(x, base);
    match round_fast(fast_value(k, z, base.poly, base.err_z, base.err_rel)) {
        Some(result) => result,
        None => base_accurate(x, base),
    }
}

/// For `10^x` ([`BASE_10`]) and an integer `x` in `[1, 23]`, the result from
/// [`POW10`]; otherwise `None`. `10^23` is halfway between two `f64` values,
/// which no rounding test can decide.
///
/// Such an `x` is positive with an exponent `e` in `0..=4` and no fraction
/// bits below the units, `x = (2^52 + frac) >> (52 - e)`. The conditions are
/// combined without branches, as `e > 4` alone would be taken for about half
/// of all inputs, unpredictably.
#[inline(always)]
const fn power_of_ten(x: f64, base: &Base) -> Option<f64> {
    if !base.pow10 {
        return None;
    }
    let ux = x.to_bits();
    // Negative x, x < 1 and x >= 32 all give e > 4, where the shifts below
    // are masked to stay defined and their results are ignored.
    let e = (ux >> 52).wrapping_sub(1023);
    let fraction_below_units = ux << (12_u64.wrapping_add(e) & 63);
    let n = ((ux & FRAC) | (1 << 52)) >> (52_u64.wrapping_sub(e) & 63);
    #[allow(clippy::needless_bitwise_bool, reason = "branchless on purpose")]
    let integer = (e <= 4) & (fraction_below_units == 0) & (n < 24);
    if !integer {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, reason = "n < 24")]
    Some(POW10[n as usize])
}

/// The fast path's value for `k` and `z` from [`reduce`] or [`reduce_base`]:
/// `e = k >> 12` and a normalized double-double `v ~ b^x 2^-e` in `(1/2, 2)`,
/// with a bound of its error for the rounding test, `err_z |z| + err_rel v`.
/// See [`round_fast`].
#[inline(always)]
const fn fast_value(k: i64, z: f64, poly: [f64; 4], err_z: f64, err_rel: f64) -> Fast {
    let t = dd::mul(
        Dd::from_pair(T0[((k >> 6) & 63) as usize]),
        Dd::from_pair(T1[(k & 63) as usize]),
    );
    let [c1, c2, c3, c4] = poly;
    let z2 = z * z;
    let q = z * ((c1 + z * c2) + z2 * (c3 + z * c4));
    let v = dd::fast_two_sum(t.hi, t.lo + t.hi * q);
    Fast {
        e: k >> 12,
        hi: v.hi,
        lo: v.lo,
        err: err_z * z.abs() + err_rel * v.hi,
    }
}

/// Whether `x` is on `exp_m1`'s general path: `|x| >= 2^-53`, and `x` below
/// the overflow threshold if positive or above `-37.43` if negative (NaN
/// is not). One comparison, after a selection by the sign.
#[inline(always)]
const fn exp_m1_general(x: f64) -> bool {
    let ux = x.to_bits();
    let limit = if ux & SIGN == 0 {
        BASE_E.range.overflow
    } else {
        EXP_M1_MINUS_ONE
    };
    (ux & !SIGN).wrapping_sub(EXP_M1_TINY) < limit.wrapping_sub(EXP_M1_TINY)
}

/// `e^x - 1` for `x` off the general path ([`exp_m1_general`]).
#[cold]
#[inline(never)]
const fn exp_m1_special(x: f64) -> f64 {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax < EXP_M1_TINY {
        x
    } else if ax > INF {
        quiet_f64(x)
    } else if ux & SIGN != 0 {
        -1.0
    } else {
        f64::INFINITY
    }
}

/// `q - z ~ e^z - 1 - z` for `z = zh + zl`, a normalized double-double with
/// `|z| < 2^-13.52`: `zl + zh (zh P(zh) + zl)`, `P` the polynomial
/// [`P_EXP_M1`] less its leading term. `zl` enters linearly, through `z` and
/// `z^2 P ~ zh^2 P + zh zl`. The error is under `0.53 * 2^-64 |z|`; see
/// `docs/functions/f64-exp-m1.md`.
#[inline(always)]
const fn exp_m1_tail(zh: f64, zl: f64) -> f64 {
    let [c2, c3, c4, c5] = P_EXP_M1;
    let p = (c2 + zh * c3) + (zh * zh) * (c4 + zh * c5);
    zl + zh * (zh * p + zl)
}

/// `exp_m1`'s fast path for `|x| < 2^-14`: `k = 0`, `z = x` exactly and the
/// table value 1, so `e^x - 1 ~ x + tail`.
#[inline(always)]
const fn exp_m1_small(x: f64) -> Fast {
    Fast {
        e: 0,
        hi: x,
        lo: exp_m1_tail(x, 0.0),
        err: ERR_Z_M1 * x.abs(),
    }
}

/// `exp_m1`'s fast path: `(e^x - 1) 2^-e = (t - 2^-e) + t (e^z - 1)` as a
/// normalized double-double, with a bound of its error.
///
/// 1. `k` and `dx = x - k C_HI` as in [`reduce_base`], both exact, then
///    `z = dx - RN(k C_LO)` exactly, as a double-double by TwoSum.
/// 2. `t = T0[i0] T1[i1]` in double-double, and `q ~ e^z - 1` as `zh` plus
///    [`exp_m1_tail`].
/// 3. `t.hi - 2^-e` by TwoSum, exact (for `e` in `{0, -1}`, where it
///    cancels, a single binary64 value by Sterbenz), and `t.hi zh` exactly
///    by TwoProduct; their sum by TwoSum, then the low parts, smallest
///    first, renormalized by Fast2Sum.
///
/// The error is under `1.5 * 2^-64 |z|`, from the polynomial and its
/// evaluation, plus `|k| 2^-98.1` from the reduction and `2^-101.8` from the
/// tables; see `docs/functions/f64-exp-m1.md`.
#[inline(always)]
const fn exp_m1_value(x: f64) -> Fast {
    let shifted = x * SCALE_E + SHIFT;
    let kd = shifted - SHIFT;
    let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
    let dx = x - kd * LN2_4096_HI;
    let z = dd::two_sum(dx, -(kd * LN2_4096_LO));
    let t = dd::mul(
        Dd::from_pair(T0[((k >> 6) & 63) as usize]),
        Dd::from_pair(T1[(k & 63) as usize]),
    );
    let ql = exp_m1_tail(z.hi, z.lo);
    let e = k >> 12;
    let a = dd::two_sum(t.hi, -unit_below(e));
    let p = dd::two_prod(t.hi, z.hi);
    let h = dd::two_sum(a.hi, p.hi);
    let lo = h.lo + ((a.lo + p.lo) + (t.lo + (t.hi * ql + t.lo * z.hi)));
    let v = dd::fast_two_sum(h.hi, lo);
    Fast {
        e,
        hi: v.hi,
        lo: v.lo,
        err: ERR_Z_M1 * z.hi.abs() + ERR_REL_M1 * v.hi.abs(),
    }
}

/// The result for inputs decided from their bits alone, or `None` for the
/// general path: `|x|` at least `range.one`, and `x` below `range.overflow`
/// and above `-range.underflow`.
#[inline(always)]
const fn special(x: f64, range: &Range) -> Option<f64> {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax >= range.overflow {
        // NaN, overflow, underflow, or a negative x whose result is a
        // subnormal (or a small normal) on the general path.
        if ax > INF {
            return Some(quiet_f64(x));
        }
        if ux & SIGN == 0 {
            return Some(f64::INFINITY);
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

/// For `x` on `2^x`'s general path: `k = round(4096 x)`, ties to even, and
/// `z = x - k/4096`, with `|z| <= 2^-13`.
///
/// Every step is exact. `4096 x` only moves the exponent (`|x| >= 2^-54`).
/// `k` is formed by the shift, as `|4096 x| < 2^23`. `t - k` is a multiple of
/// `ulp(t)` below 1/2 in magnitude: if `|t| < 1/2`, `k = 0` and `t - k = t`;
/// otherwise `ulp(t) >= 2^-53`, so it has at most 52 significant bits.
#[inline(always)]
const fn reduce(x: f64) -> (i64, f64) {
    let t = x * 4096.0;
    let shifted = t + SHIFT;
    let kd = shifted - SHIFT;
    let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
    (k, (t - kd) * (1.0 / 4096.0))
}

/// For `x` on `b^x`'s general path: `k`, the integer nearest
/// `RN(x scale)` (ties to even), within `1/2 + 2^-30` of `4096 x log2(b)`,
/// and `z = x - k (C_HI + C_LO)`, `|z| <= (1/2 + 2^-29) log_b(2)/4096`, with
/// an error under `2^-53 |z| + 2^-77.4` (`e^x`) or `2^-75.9` (`10^x`).
///
/// `|x scale| < 2^22.07`, so `|k| < 2^23` and `k C_HI` is exact (30
/// significant bits). `x - k C_HI` is exact too: both are multiples of
/// `min(ulp(x), 2^-42)`, and their difference lies below
/// `2^-13.5 <= 2^30 * 2^-42` and, when `k != 0`, below `(1 + 2^-28) |x|`,
/// within `2^53 ulp(x)`. Then `k C_LO` and the difference each round once.
#[inline(always)]
const fn reduce_base(x: f64, base: &Base) -> (i64, f64) {
    let shifted = x * base.scale + SHIFT;
    let kd = shifted - SHIFT;
    let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
    let dx = x - kd * base.c_hi;
    (k, dx - kd * base.c_lo)
}

/// The fast path's rounding: `b^x` from [`fast_value`]'s `e`, `v` and
/// error bound (or [`fast_value_hw`]'s), or `None` if the rounding test
/// cannot decide.
///
/// With `e = k >> 12`, `v = 2^(k/4096 - e) b^z` lies in `(1/2, 2)`. The
/// tables give `t = T0[i0] T1[i1]` in double-double within `2^-102.8`, and
/// the polynomial `q ~ b^z - 1`, with `|q| < 2^-13.5`, is evaluated in
/// binary64. Then `v ~ t.hi + (t.lo + t.hi q)`, renormalized; the errors are
/// analysed in `docs/functions/f64-exp2.md` and `f64-exp-exp10.md`.
///
/// The rounding happens on `v`, and the scaling by `2^e` afterwards is exact
/// for every normal result. Where the result may be subnormal (`e <= -1022`),
/// `v 2^(e + 1022)` is rounded on the grid of `2^-52`, the subnormal grid
/// scaled by `2^1022`, by adding 1 to it.
#[inline(always)]
pub(super) const fn round_fast(fast: Fast) -> Option<f64> {
    let e = fast.e;
    if e > -1022 {
        // 2^e from its bits: e <= 1023, or 1024 for x just below the overflow
        // threshold, where v < 1 - 2^-43 and so its rounding below 1.
        let (rounded, scale) = match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(r) => (r, e),
            None => return None,
        };
        if scale > 1023 {
            return Some(rounded * 2.0 * pow2(1023));
        }
        return Some(rounded * pow2(scale));
    }
    subnormal(fast)
}

/// The fast path's rounding for `e <= -1022`: `v 2^e` on the subnormal grid
/// (which continues as the normal grid up to `2^-1021`), or `None`.
///
/// `r = v 2^(e + 1022)`, exact as `e + 1022 >= -54`, lies in `(0, 2)`, and
/// the result is `r 2^-1022` rounded to a multiple of `2^-1074`, that is `r`
/// rounded to a multiple of `2^-52`. For `r >= 1` that is the binary64
/// rounding. For `r < 1`, it is `RN(1 + r) - 1`: `1 + r` is formed exactly as
/// `s.hi + s.lo` and its low part joined to `r.lo` with one more rounding,
/// under `2^-105`, which the error bound absorbs. The test's results are
/// multiples of `2^-52` up to 2, so subtracting 1 and scaling by `2^-1022` is
/// exact. `v` is normalized first, exactly, as that rounding needs.
#[cold]
#[inline(never)]
const fn subnormal(fast: Fast) -> Option<f64> {
    let v = dd::fast_two_sum(fast.hi, fast.lo);
    let scale = pow2(fast.e.wrapping_add(1022));
    let r = v.scale(scale);
    let err = fast.err * scale;
    if r.hi >= 1.0 {
        return match f64_if_unambiguous(r.hi, r.lo, err) {
            Some(rounded) => Some(rounded * pow2(-1022)),
            None => None,
        };
    }
    let s = dd::fast_two_sum(1.0, r.hi);
    // 2^-103 covers the rounding of s.lo + r.lo and the test's own margin.
    match f64_if_unambiguous(s.hi, s.lo + r.lo, err + pow2(-103)) {
        Some(rounded) => Some((rounded - 1.0) * pow2(-1022)),
        None => None,
    }
}

/// `2^-e`, the 1 that `exp_m1` subtracts in units of `2^e`, for `e` in
/// `[-1023, 1022]`. For `e` of 1023 and 1024, near the overflow threshold,
/// it lies below `2^-1022` and far below the result's precision, and
/// `2^-1022` stands in for it, within `2^-1022` absolute.
const fn unit_below(e: i64) -> f64 {
    pow2(if e > 1022 { -1022 } else { e.wrapping_neg() })
}

/// `2^e` for `e` in `[-1022, 1023]`.
pub(super) const fn pow2(e: i64) -> f64 {
    f64::from_bits((e.wrapping_add(1023) as u64) << 52)
}

/// `2^x` where the fast path's rounding test failed, for `x` on the general
/// path: from [`exp2_fixed`] at 126 fractional bits, or at 382 where those
/// cannot decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64) -> f64 {
    let (bits, decided) = exp2_fixed::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if 2^x is within about 2^-118 of a midpoint
    // between two f64 values, relative; the worst cases are far from 2^-370.
    f64::from_bits(exp2_fixed::<6>(x).0)
}

/// `b^x` where the fast path's rounding test failed, for `x` on the general
/// path: from [`base_fixed`] at 126 fractional bits, or at 382 where those
/// cannot decide.
#[cold]
#[inline(never)]
const fn base_accurate(x: f64, base: &Base) -> f64 {
    let (bits, decided) = base_fixed::<2>(x, base);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if b^x is within about 2^-112 of a midpoint
    // between two f64 values, relative; the worst cases are far from 2^-366.
    f64::from_bits(base_fixed::<6>(x, base).0)
}

/// The rounding of a value known to lie in `[V, V + err units] 2^K`: the bits
/// of `V 2^K` rounded to `f64`, and whether every value in the interval
/// rounds the same way.
pub(super) const fn round_interval<const N: usize>(
    value: &[u64; N],
    big_k: i32,
    err: u64,
) -> (u64, bool) {
    let (lo, lo_tie) = fixed::round_f64(value, big_k);
    let (hi, hi_tie) = fixed::round_f64(&fixed::add_units(value, err), big_k);
    (lo, lo == hi && !lo_tie && !hi_tie)
}

/// `2^x` in `N`-limb fixed point, for `x` on the general path: the bits of
/// its rounding to `f64`, and whether every value within the error bound of
/// [`exp2_fixed_value`] rounds the same way.
const fn exp2_fixed<const N: usize>(x: f64) -> (u64, bool) {
    let (value, big_k, err) = exp2_fixed_value::<N>(x);
    round_interval(&value, big_k, err)
}

/// `2^x` in `N`-limb fixed point, for `x` on the general path, as
/// `(V, K, err)`: `2^x` lies between `V 2^K` and `(V + err units) 2^K`.
///
/// `x = K + f` with the integer `K = floor(x)` and `f` in `[0, 1)`, formed
/// exactly: `|x| >= 2^-54` makes `x` a multiple of `2^-106`, inside the
/// `64 N - 2 >= 126` fractional bits. Then `2^x = 2^K 2^f` with `2^f` from
/// [`exp2_frac`], at most [`exp2_frac_err`] units below it. An integer `x`
/// gives `2^K` exactly, with `err = 0`.
const fn exp2_fixed_value<const N: usize>(x: f64) -> ([u64; N], i32, u64) {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let frac_bits = fixed::frac_bits::<N>() as u32;
    let ux = x.to_bits();
    // |x| = m 2^q with the integer m.
    let m = (ux & FRAC) | (1 << 52);
    let q = (((ux >> 52) & 0x7ff) as i64).wrapping_sub(1075);
    let (int, frac) = if q >= 0 {
        // |x| >= 2^52 is not on the general path; an integer |x| < 1075.
        (m << q, 0)
    } else {
        #[allow(clippy::cast_sign_loss, reason = "-q > 0")]
        let down = q.wrapping_neg() as u32;
        if down >= 64 {
            (0, m)
        } else {
            (m >> down, m & ((1_u64 << down).wrapping_sub(1)))
        }
    };
    #[allow(clippy::cast_possible_wrap, reason = "int < 1075")]
    let int = int as i64;
    // The fraction of |x| in fixed point: frac 2^q = frac 2^(q + F) units.
    #[allow(clippy::cast_sign_loss, reason = "q >= -106 >= -F")]
    let up = (q.wrapping_add(frac_bits as i64)) as u32;
    let mut limbs = [0; N];
    limbs[0] = frac;
    let part = fixed::shl(&limbs, up);
    let negative = ux & SIGN != 0;
    if fixed::is_zero(&part) {
        // 2^K exactly, K in [-1074, 1023].
        let k = if negative { int.wrapping_neg() } else { int };
        #[allow(clippy::cast_possible_truncation, reason = "|K| < 1075")]
        return (fixed::one::<N>(), k as i32, 0);
    }
    let (big_k, f) = if negative {
        (
            int.wrapping_neg().wrapping_sub(1),
            fixed::sub(&fixed::one::<N>(), &part),
        )
    } else {
        (int, part)
    };
    #[allow(clippy::cast_possible_truncation, reason = "-1076 < K < 1024")]
    (exp2_frac(&f), big_k as i32, exp2_frac_err::<N>())
}

/// `b^x` in `N`-limb fixed point, for `x` on the general path: the bits of
/// its rounding to `f64`, and whether every value within the error bound of
/// [`base_fixed_value`] rounds the same way.
const fn base_fixed<const N: usize>(x: f64, base: &Base) -> (u64, bool) {
    let (value, big_k, err) = base_fixed_value::<N>(x, base);
    round_interval(&value, big_k, err)
}

/// The bound, in units, of the deficit of [`base_fixed_value`]'s `2^f` that
/// comes from `f`: `f` is at most `2 * 2^11` units short, which costs at most
/// `2^f (2^(4096 u) - 1) < 2 ln 2 * 4096 (1 + 2^-100) < 5679` units.
const BASE_FIXED_ERR: u64 = 5679;

/// `b^x` in `N`-limb fixed point, for `x` on the general path of `b^x`, as
/// `(V, K, err)`: `b^x` lies between `V 2^K` and `(V + err units) 2^K`.
/// Needs `F = 64 N - 2 >= 119`, that is `N >= 2`, or `|x| >= 2` for `N = 1`.
///
/// `b^x = 2^(x log2(b))`. `X = |x| 2^-11` is exact in fixed point, as
/// `|x| >= 2^-56` is a multiple of `2^-108`; `Y = X log2(b)` truncates
/// `log2(b)` and the product, each by under one unit, so `Y` is under
/// `X + 1 < 2` units short of `|x| log2(b) 2^-11 < 0.53`. Then
/// `|x| log2(b) = Y 2^11 = I + f`, the integer `I` from `Y`'s top bits and
/// `f` in `[0, 1)` from the rest, `f` short by under `2 * 2^11` units. For
/// negative `x`, `Y + 2` units, an excess, gives `-(I + f) = -(I + 1) + (1 -
/// f)` with `1 - f` short by at most as much (or `-I` exactly for `f = 0`).
/// So `x log2(b) = K + g` with `g` in `[0, 1)` short by at most `2 * 2^11`
/// units, and `2^g` from [`exp2_frac`], short by [`exp2_frac_err`] more.
const fn base_fixed_value<const N: usize>(x: f64, base: &Base) -> ([u64; N], i32, u64) {
    let frac_bits = fixed::frac_bits::<N>();
    let ux = x.to_bits();
    // |x| = m 2^q, and |x| 2^-11 = m 2^(q - 11 + F) units.
    let m = (ux & FRAC) | (1 << 52);
    #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
    let q = (((ux >> 52) & 0x7ff) as i32).wrapping_sub(1075);
    #[allow(clippy::cast_sign_loss, reason = "q >= 11 - F on the general path")]
    let up = q.wrapping_sub(11).wrapping_add(frac_bits) as u32;
    let mut limbs = [0; N];
    limbs[0] = m;
    let scaled = fixed::shl(&limbs, up);
    let y = fixed::mul(&scaled, &fixed::truncate::<N>(base.log2_b));
    let negative = ux & SIGN != 0;
    let y = if negative { fixed::add_units(&y, 2) } else { y };
    // Y 2^11: the integer part is bits F - 11 and up, bits 51 and up of the
    // top limb, below 1076.
    let top = N.wrapping_sub(1);
    #[allow(clippy::cast_possible_wrap, reason = "below 1076")]
    let int = (y[top] >> 51) as i32;
    let mut f = fixed::shl(&y, 11);
    f[top] &= (1 << 62) - 1;
    let (big_k, g) = if !negative {
        (int, f)
    } else if fixed::is_zero(&f) {
        (int.wrapping_neg(), f)
    } else {
        (
            int.wrapping_neg().wrapping_sub(1),
            fixed::sub(&fixed::one::<N>(), &f),
        )
    };
    (
        exp2_frac(&g),
        big_k,
        exp2_frac_err::<N>().wrapping_add(BASE_FIXED_ERR),
    )
}

/// `e^x` in `N`-limb fixed point, for `x` with `2^-56 <= |x| < 710.5`, as
/// `(V, K, err)`: [`base_fixed_value`] for `b = e`, which the hyperbolic
/// functions share.
pub(super) const fn exp_fixed_value<const N: usize>(x: f64) -> ([u64; N], i32, u64) {
    base_fixed_value::<N>(x, &BASE_E)
}

/// `e^x - 1` where the fast path's rounding test failed, for `x` on the
/// general path: from [`exp_m1_fixed`] at 126 fractional bits, or at 382
/// where those cannot decide.
#[cold]
#[inline(never)]
const fn exp_m1_accurate(x: f64) -> f64 {
    let (bits, decided) = exp_m1_fixed::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if e^x - 1 is within about 2^-111 of a
    // midpoint between two f64 values, relative; the worst cases are far from
    // 2^-366.
    f64::from_bits(exp_m1_fixed::<6>(x).0)
}

/// `e^x - 1` in `N`-limb fixed point, for `x` on the general path: the bits
/// of its rounding to `f64`, and whether every value within the error bound
/// of [`exp_m1_fixed_value`] rounds the same way.
const fn exp_m1_fixed<const N: usize>(x: f64) -> (u64, bool) {
    let (value, big_k, err, negative) = exp_m1_fixed_value::<N>(x);
    let (bits, decided) = round_interval(&value, big_k, err);
    ((negative as u64) << 63 | bits, decided)
}

/// Below it, `1/4`, `|e^x - 1|` comes from its series in [`exp_m1_fixed_value`].
const EXP_M1_SERIES: u64 = 0x3fd0_0000_0000_0000;

/// `e^x - 1` in `N`-limb fixed point, for `x` on the general path, as
/// `(V, K, err, negative)`: `|e^x - 1|` lies between `V 2^K` and
/// `(V + err units) 2^K`, and `negative` is its sign. Needs `F >= 105`, that
/// is `N >= 2`, or `|x| >= 2^-10` for `N = 1`.
///
/// - For `|x| < 1/4`, `|e^x - 1| = |x| E(x)` with `E(x) = sum_n x^n/(n+1)!`,
///   from the terms `T_n` of `|x|^n/(n+1)!`, each truncated twice, so at
///   most `1.72` units short. Their sum is short by at most `F + 2` units
///   (`|x|` positive), or between `F/2 + 4` units short and over (negative,
///   with the odd terms subtracted); see [`exp_m1_series`]. `|x| = M 2^K`
///   with `M` in `[1, 2)` is exact in fixed point, so `V = M E` within
///   `2 (F/2 + 4) + 2 (F + 2) + 1` units, its lower end taken as `V`.
/// - Otherwise `e^x = W 2^J` from [`base_fixed_value`], within its `err`
///   above `W`. For `x > 0`, `J >= 0` and `e^x - 1 = (W - 2^-J) 2^J`, with
///   `2^-J` exact in fixed point or, past `2^-F`, dropped: one unit more of
///   error. For `x < 0`, `J <= -1` and `1 - e^x = 1 - W 2^J`, with `W 2^J`
///   truncated, so within `err + 1` units below.
const fn exp_m1_fixed_value<const N: usize>(x: f64) -> ([u64; N], i32, u64, bool) {
    let ux = x.to_bits();
    let negative = ux & SIGN != 0;
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let f = fixed::frac_bits::<N>() as u64;
    if ux & !SIGN < EXP_M1_SERIES {
        // |x| = m 2^q with the integer m, and q in [-105, -55].
        let m = (ux & FRAC) | (1 << 52);
        #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
        let q = (((ux >> 52) & 0x7ff) as i32).wrapping_sub(1075);
        let mut limbs = [0; N];
        limbs[0] = m;
        #[allow(clippy::cast_sign_loss, reason = "q + F >= 0, as F >= 105")]
        let y = fixed::shl(&limbs, q.wrapping_add(fixed::frac_bits::<N>()) as u32);
        #[allow(clippy::cast_sign_loss, reason = "F >= 52")]
        let big_m = fixed::shl(&limbs, fixed::frac_bits::<N>().wrapping_sub(52) as u32);
        let (sum, short, over) = exp_m1_series(&y, negative, f);
        let v = fixed::mul(&big_m, &sum);
        let low = fixed::sub_units(&v, short.wrapping_mul(2));
        let err = short.wrapping_add(over).wrapping_mul(2).wrapping_add(1);
        return (low, q.wrapping_add(52), err, negative);
    }
    let (w, big_j, err) = base_fixed_value::<N>(x, &BASE_E);
    if !negative {
        #[allow(clippy::cast_sign_loss, reason = "J >= 0 for x > 0")]
        let unit = fixed::shr(&fixed::one::<N>(), big_j as u32);
        let v = fixed::sub_units(&fixed::sub(&w, &unit), 1);
        (v, big_j, err.wrapping_add(1), false)
    } else {
        #[allow(clippy::cast_sign_loss, reason = "J <= -1 for x < 0")]
        let below = fixed::shr(&w, big_j.wrapping_neg() as u32);
        let u = fixed::sub(&fixed::one::<N>(), &below);
        let err = err.wrapping_add(1);
        (fixed::sub_units(&u, err), 0, err, true)
    }
}

/// `E(y) = sum_n y^n/(n+1)!` for `0 < y < 1/4`, or `E(-y)` with the odd
/// terms subtracted if `negative`, as `(S, short, over)`: the exact value
/// lies between `S - short` and `S + over` units.
///
/// Proof. `T_0 = 1` exactly, and `T_n = floor(floor(T_(n-1) y)/(n+1))`, so
/// its deficit `d_n < d_(n-1) y/(n+1) + 1/(n+1) + 1 <= d_(n-1)/8 + 3/2`, hence
/// `d_n < 1.72` units. The loop stops at the first zero term, whose exact
/// value is then under 1.72 units; the omitted tail is under `1.72 * 8/7 <
/// 2` units, of either sign for alternating terms, which fall in magnitude.
/// The terms from `n = 1` are below `4^-n`, so at most `F/2` are nonzero,
/// `F/4 + 1` of each parity. Without the odd terms subtracted, the sum is
/// short by under `1.72 F/2 + 2 < F + 2` units; with them, the even terms'
/// deficits make it short by under `1.72 F/4 + 2 < F/2 + 4`, and the odd
/// ones' over by under `1.72 (F/4 + 1) + 2 < F/2 + 4`. The additions and
/// subtractions are exact, as every partial sum lies in `[0, 2)`.
const fn exp_m1_series<const N: usize>(
    y: &[u64; N],
    negative: bool,
    f: u64,
) -> ([u64; N], u64, u64) {
    let mut even = fixed::one::<N>();
    let mut odd = [0; N];
    let mut term = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        term = fixed::div_small(&fixed::mul(&term, y), n.wrapping_add(1));
        if fixed::is_zero(&term) {
            break;
        }
        if n.is_multiple_of(2) {
            even = fixed::add(&even, &term);
        } else {
            odd = fixed::add(&odd, &term);
        }
        n = n.wrapping_add(1);
    }
    if negative {
        let bound = (f / 2).wrapping_add(4);
        (fixed::sub(&even, &odd), bound, bound)
    } else {
        (fixed::add(&even, &odd), 0, f.wrapping_add(2))
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// The three exponentials, for tests that run on each.
    #[derive(Clone, Copy, Debug)]
    enum Func {
        Exp2,
        Exp,
        Exp10,
    }

    const FUNCS: [Func; 3] = [Func::Exp2, Func::Exp, Func::Exp10];

    impl Func {
        fn run(self, x: f64) -> f64 {
            match self {
                Func::Exp2 => exp2(x),
                Func::Exp => exp(x),
                Func::Exp10 => exp10(x),
            }
        }

        /// The result where it follows from the bits, before the fast path.
        fn special(self, x: f64) -> Option<f64> {
            match self {
                Func::Exp2 => special(x, &RANGE_2),
                Func::Exp => special(x, &BASE_E.range),
                Func::Exp10 => special(x, &BASE_10.range).or(power_of_ten(x, &BASE_10)),
            }
        }

        fn fixed<const N: usize>(self, x: f64) -> (u64, bool) {
            match self {
                Func::Exp2 => exp2_fixed::<N>(x),
                Func::Exp => base_fixed::<N>(x, &BASE_E),
                Func::Exp10 => base_fixed::<N>(x, &BASE_10),
            }
        }

        fn fixed_value(self, x: f64) -> ([u64; 6], i32, u64) {
            match self {
                Func::Exp2 => exp2_fixed_value::<6>(x),
                Func::Exp => base_fixed_value::<6>(x, &BASE_E),
                Func::Exp10 => base_fixed_value::<6>(x, &BASE_10),
            }
        }

        /// The least `|x|` for which one limb holds the input exactly.
        fn one_limb_from(self) -> f64 {
            match self {
                Func::Exp2 => exact_pow2(-10),
                Func::Exp | Func::Exp10 => 2.0,
            }
        }

        /// `log_b(2)`: `x` per unit of `log2(b^x)`.
        fn unit(self) -> f64 {
            match self {
                Func::Exp2 => 1.0,
                Func::Exp => core::f64::consts::LN_2,
                Func::Exp10 => core::f64::consts::LOG10_2,
            }
        }

        /// The fast path's value on each path this target has: the portable
        /// one, and the one with hardware fused multiply-add where it exists.
        /// For `2^x` the reductions must agree; for the others, `z` must lie
        /// in the polynomial's range on both.
        fn fast_values(self, x: f64) -> [Option<Fast>; 2] {
            let base = match self {
                Func::Exp2 => None,
                Func::Exp => Some(&BASE_E),
                Func::Exp10 => Some(&BASE_10),
            };
            let portable = match base {
                None => {
                    let (k, z) = reduce(x);
                    fast_value(k, z, P_FAST, ERR_Z_2, ERR_REL_2)
                }
                Some(base) => {
                    let (k, z) = reduce_base(x, base);
                    assert!(z.abs() <= self.z_max(), "{self:?} {x:e}: z = {z:e}");
                    fast_value(k, z, base.poly, base.err_z, base.err_rel)
                }
            };
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            let hw = Some(match base {
                None => {
                    let (k, z) = reduce(x);
                    let (k_hw, z_hw) = reduce_hw(x);
                    assert_eq!((k_hw, z_hw.to_bits()), (k, z.to_bits()), "{x:e}");
                    fast_value_hw(k, z, P_FAST, ERR_Z_2, ERR_REL_2)
                }
                Some(base) => {
                    let (k, z) = reduce_base_hw(x, base);
                    assert!(z.abs() <= self.z_max(), "{self:?} {x:e}: z = {z:e}");
                    fast_value_hw(k, z, base.poly, base.err_z, base.err_rel)
                }
            });
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
            let hw = None;
            [Some(portable), hw]
        }

        /// The polynomial's range: `(1/2 + 2^-29) log_b(2)/4096`.
        fn z_max(self) -> f64 {
            self.unit() / 8192.0 * (1.0 + exact_pow2(-28))
        }
    }

    #[test]
    fn special_values() {
        for f in FUNCS {
            assert_eq!(f.run(0.0), 1.0, "{f:?}");
            assert_eq!(f.run(-0.0), 1.0, "{f:?}");
            assert_eq!(f.run(f64::INFINITY), f64::INFINITY, "{f:?}");
            assert_eq!(f.run(f64::NEG_INFINITY).to_bits(), 0, "{f:?}");
            assert_eq!(f.run(f64::MAX), f64::INFINITY, "{f:?}");
            assert_eq!(f.run(-f64::MAX).to_bits(), 0, "{f:?}");
            let nan = f64::from_bits(0xfff0_0000_0000_0001);
            assert_eq!(f.run(nan).to_bits(), 0xfff8_0000_0000_0001, "{f:?}");
        }
        assert_eq!(exp2(1024.0), f64::INFINITY);
        assert_eq!(exp2(-1075.0).to_bits(), 0);
        assert_eq!(exp(1.0), core::f64::consts::E);
    }

    /// Integers give exact powers of two, subnormal ones included, on the
    /// fast path and in fixed point; and `10^n` is exact for `n` in `[0, 22]`
    /// and rounds to even at the tie `10^23`.
    #[test]
    fn exact_powers() {
        for n in -1074..=1023 {
            let x = f64::from(n);
            assert_eq!(exp2(x), exact_pow2(n), "2^{n}");
            assert_eq!(f64::from_bits(exp2_fixed::<2>(x).0), exact_pow2(n), "2^{n}");
        }
        for n in 0..24_u32 {
            // u128 to f64 rounds to nearest, ties to even.
            #[allow(clippy::cast_precision_loss, reason = "rounds 10^23")]
            let want = 10_u128.pow(n) as f64;
            assert_eq!(exp10(f64::from(n)), want, "10^{n}");
            assert_eq!(exp10_const(f64::from(n)), want, "10^{n}");
            // From the table, not the general path, which decides
            // 10^23 only by the direction of its truncation.
            if n > 0 {
                assert_eq!(power_of_ten(f64::from(n), &BASE_10), Some(want), "10^{n}");
            }
        }
        assert_eq!(exp10(23.0).to_bits(), 0x44b5_2d02_c7e1_4af6);
        // Not integers in [1, 23]: on the general path.
        let after_3 = f64::from_bits(3.0_f64.to_bits() + 1);
        let before_16 = f64::from_bits(16.0_f64.to_bits() - 1);
        for x in [
            0.0, 0.5, 1.5, after_3, before_16, 23.5, 24.0, 32.0, -1.0, -23.0,
        ] {
            assert_eq!(power_of_ten(x, &BASE_10), None, "{x}");
        }
        assert_eq!(power_of_ten(2.0, &BASE_E), None);
    }

    /// Next to the thresholds: the largest finite result, the results around
    /// the least subnormal and the least normal, and the inputs nearest 0
    /// whose results are not 1.
    #[test]
    fn thresholds() {
        let below_1024 = f64::from_bits(RANGE_2.overflow - 1);
        let r = exp2(below_1024);
        assert!(r.is_finite() && r > f64::MAX * 0.999_999, "{r:e}");
        let above = -f64::from_bits(RANGE_2.underflow - 1); // just above -1075
        assert_eq!(exp2(above).to_bits(), 1);
        // 2^(-1074.5) is closer to 2^-1074 than to 0: 0.707 units.
        assert_eq!(exp2(-1074.5).to_bits(), 1);
        // 2^(-1022 - 2^-43), the next f64 below -1022, is 2^-1022 less
        // 2^9 ln 2 = 354.9 units of 2^-1074.
        let x = -1022.0 - exact_pow2(-43);
        assert_eq!(exp2(x).to_bits(), (1 << 52) - 355);
        assert_eq!(exp2(exact_pow2(-54)), 1.0);
        for (f, base) in [(Func::Exp, &BASE_E), (Func::Exp10, &BASE_10)] {
            let range = &base.range;
            let r = f.run(f64::from_bits(range.overflow - 1));
            assert!(r.is_finite() && r > f64::MAX * 0.999_999, "{f:?} {r:e}");
            assert_eq!(
                f.run(f64::from_bits(range.overflow)),
                f64::INFINITY,
                "{f:?}"
            );
            // The least subnormal, from the input just above the underflow
            // threshold, whose result is above 2^-1075.
            let r = f.run(-f64::from_bits(range.underflow - 1));
            assert_eq!(r.to_bits(), 1, "{f:?}");
            assert_eq!(
                f.run(-f64::from_bits(range.underflow)).to_bits(),
                0,
                "{f:?}"
            );
            // Next to the inputs nearest 0 whose results are 1.
            assert_eq!(f.run(f64::from_bits(range.one - 1)), 1.0, "{f:?}");
            assert_eq!(f.run(-f64::from_bits(range.one - 1)), 1.0, "{f:?}");
            let past = f64::from_bits(range.one + 1);
            assert_eq!(f.run(-past), 1.0 - f64::EPSILON / 2.0, "{f:?}");
        }
        // e^x at the boundary between normal and subnormal results:
        // -1022 ln 2 = -708.3964185322641.
        let r = exp(-708.396_418_532_264);
        assert!((f64::MIN_POSITIVE * 0.999_999..=f64::MIN_POSITIVE * 1.000_001).contains(&r));
    }

    /// A tiny deterministic generator.
    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Wherever the fast path decides, it agrees with the fixed-point path;
    /// and wherever the 126-bit fixed point decides, it agrees with the
    /// 382-bit one.
    ///
    /// No known input is undecided at 126 bits, so the rounding test of the
    /// fixed-point path is also run at one limb (62 fractional bits), where
    /// it often cannot decide: wherever it does, it must agree too.
    #[test]
    fn paths_agree() {
        for f in FUNCS {
            let mut seed = 0x0123_4567_89ab_cdef;
            let count = if cfg!(miri) { 20 } else { 20_000 };
            let mut undecided = 0;
            let (mut decided1, mut undecided1) = (0, 0);
            // log2 of the result in [-1080, 1030] at random, near 0, in the
            // subnormal range, or within 2^-12 of -1022, where the fast
            // path's rounding changes from the normal grid to the subnormal
            // one.
            let unit = f.unit();
            for i in 0..count {
                let r = next(&mut seed);
                let u = (r >> 11) as f64 * exact_pow2(-53);
                let x = match i % 4 {
                    0 => (u * 2110.0 - 1080.0) * unit,
                    1 => f64::from_bits(r >> 2) * if r & 1 == 0 { 1.0 } else { -1.0 },
                    2 => (-1022.0 - u * 53.0) * unit,
                    _ => (-1022.0 + (u - 0.5) * exact_pow2(-11)) * unit,
                };
                if f.special(x).is_some() {
                    continue;
                }
                let (bits6, _) = f.fixed::<6>(x);
                let (bits2, decided2) = f.fixed::<2>(x);
                if decided2 {
                    assert_eq!(bits2, bits6, "{f:?} {x:e}");
                } else {
                    undecided += 1;
                }
                for fast in f.fast_values(x).into_iter().flatten() {
                    if let Some(y) = round_fast(fast) {
                        assert_eq!(y.to_bits(), bits6, "{f:?} {x:e}");
                    }
                }
                if x.abs() >= f.one_limb_from() {
                    let (bits1, decided1_here) = f.fixed::<1>(x);
                    if decided1_here {
                        assert_eq!(bits1, bits6, "{f:?} {x:e}");
                        decided1 += 1;
                    } else {
                        undecided1 += 1;
                    }
                }
            }
            assert!(undecided == 0, "{f:?} {undecided}");
            assert!(
                cfg!(miri) || (decided1 > 0 && undecided1 > 0),
                "{f:?} {decided1} {undecided1}"
            );
        }
    }

    /// The fast path's double-double, on each path, is within the bound it
    /// hands the rounding test, with the test's own margin, measured against
    /// the 382-bit fixed-point value: across every pair of table indices, on
    /// both sides of the reduction's rounding boundaries, near 0, and at
    /// random over the whole range.
    #[test]
    fn fast_path_within_its_bound() {
        let check_value = |f: Func, x: f64, fast: Fast| {
            let Fast {
                e,
                hi: v_hi,
                lo: v_lo,
                err,
            } = fast;
            // b^x 2^-e from the fixed-point value V 2^K, as a double-double.
            let (value, big_k, _) = f.fixed_value(x);
            let exp = big_k - e as i32;
            let hi = f64::from_bits(fixed::round_f64(&value, exp).0);
            let hi_fixed = fixed::from_f64::<6>(hi, exp);
            let (rest, below) = if fixed::less(&value, &hi_fixed) {
                (fixed::sub(&hi_fixed, &value), true)
            } else {
                (fixed::sub(&value, &hi_fixed), false)
            };
            let lo = f64::from_bits(fixed::round_f64(&rest, exp).0);
            let lo = if below { -lo } else { lo };
            // v_hi and hi are within a factor 1 + 2^-12 of each other, so
            // their difference is exact (Sterbenz), and adding v_lo rounds
            // relative to the small result.
            let error = (((v_hi - hi) + v_lo) - lo).abs();
            let margin = exact_pow2(-53) * (v_lo.abs() + err);
            assert!(
                error + margin <= err,
                "{f:?} {x:e}: error {error:e}, bound {err:e}"
            );
        };
        let check = |f: Func, x: f64| {
            if f.special(x).is_some() {
                return;
            }
            for fast in f.fast_values(x).into_iter().flatten() {
                check_value(f, x, fast);
            }
        };
        let (cells, random) = if cfg!(miri) { (509, 4) } else { (1, 20_000) };
        let tiny = exact_pow2(-40);
        for f in FUNCS {
            let unit = f.unit();
            for k in (0..4096).step_by(cells) {
                // Both sides of the boundary between k - 1 and k, at the
                // largest |z|, in two binades of the result.
                let edge = (f64::from(k) - 0.5) / 4096.0;
                for t in [edge, edge + tiny, edge - tiny, f64::from(k) / 4096.0] {
                    check(f, t * unit);
                    check(f, (t - 700.0) * unit);
                }
            }
            for j in 0..64 {
                check(f, exact_pow2(-56 + j));
                check(f, -exact_pow2(-56 + j));
            }
            let mut seed = 0x0bad_cafe_1234_5678;
            for _ in 0..random {
                let r = next(&mut seed);
                check(
                    f,
                    ((r >> 11) as f64 * exact_pow2(-53) * 2100.0 - 1076.0) * unit,
                );
            }
        }
    }
    #[test]
    fn exp_m1_special_values() {
        for run in [exp_m1 as fn(f64) -> f64, exp_m1_const] {
            assert_eq!(run(0.0).to_bits(), 0);
            assert_eq!(run(-0.0).to_bits(), SIGN);
            assert_eq!(run(f64::INFINITY), f64::INFINITY);
            assert_eq!(run(f64::NEG_INFINITY), -1.0);
            let nan = f64::from_bits(0xfff0_0000_0000_0001);
            assert_eq!(run(nan).to_bits(), 0xfff8_0000_0000_0001);
            assert_eq!(run(f64::MAX), f64::INFINITY);
            assert_eq!(run(-f64::MAX), -1.0);
            let overflow = f64::from_bits(BASE_E.range.overflow);
            assert_eq!(run(overflow), f64::INFINITY);
            let r = run(f64::from_bits(BASE_E.range.overflow - 1));
            assert!(r.is_finite() && r > f64::MAX * 0.999_999, "{r:e}");
            // -1 from the threshold down, and the next f64 above -1 just
            // above it.
            let minus_one = -f64::from_bits(EXP_M1_MINUS_ONE);
            assert_eq!(run(minus_one), -1.0);
            let above = -f64::from_bits(EXP_M1_MINUS_ONE - 1);
            assert_eq!(run(above), -1.0 + f64::EPSILON / 2.0);
            // x itself below 2^-53, and not at 2^-53 for a positive x.
            for x in [
                f64::from_bits(1),
                f64::MIN_POSITIVE,
                exact_pow2(-54),
                exact_pow2(-53) * 0.999,
            ] {
                assert_eq!(run(x), x, "{x:e}");
                assert_eq!(run(-x), -x, "{x:e}");
            }
            assert_eq!(run(exact_pow2(-53)), exact_pow2(-53));
            // e - 1 correctly rounded; `E - 1.0` is one ulp below it.
            assert_eq!(run(1.0).to_bits(), 0x3ffb_7e15_1628_aed3);
        }
    }

    /// `exp_m1`'s fast-path value on each path this target has, with the
    /// portable reduction's `z` checked to lie in the polynomial's range.
    fn exp_m1_fast_values(x: f64) -> [Option<Fast>; 2] {
        let small = x.to_bits() & !SIGN < EXP_M1_SMALL;
        let portable = if small {
            exp_m1_small(x)
        } else {
            exp_m1_value(x)
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(if small {
            exp_m1_small_hw(x)
        } else {
            exp_m1_value_hw(x)
        });
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// Inputs for `exp_m1`'s tests: near 0 on the polynomial alone and on
    /// either side of `2^-14`; next to the reduction's cell edges near 0 and
    /// where `e` changes; around the fixed-point path's switch at 1/4; next
    /// to the thresholds; and at random over the general path.
    fn exp_m1_inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        let unit = core::f64::consts::LN_2 / 4096.0;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let u = (r >> 11) as f64 * exact_pow2(-53);
            let sign = if r & 1 == 0 { 1.0 } else { -1.0 };
            let x = match i % 6 {
                0 => sign * exact_pow2(-53 + (r >> 58) as i32 % 54) * (1.0 + u),
                1 => {
                    let k = (r >> 40) as i64 % 8192 - 4096;
                    (k as f64 + 0.5 + (u - 0.5) * exact_pow2(-20)) * unit
                }
                2 => sign * (0.25 + (u - 0.5) * exact_pow2(-20)),
                3 => {
                    let e = (r >> 40) as i64 % 1100 - 60;
                    (e as f64 * 4096.0 + (u - 0.5) * 4.0) * unit
                }
                4 => sign * f64::from_bits(r >> 2),
                _ => -37.43 + u * (709.78 + 37.43),
            };
            if exp_m1_general(x) { x } else { u - 0.5 }
        })
    }

    /// Wherever `exp_m1`'s fast path decides, it agrees with the fixed-point
    /// path; wherever the 126-bit fixed point decides, it agrees with the
    /// 382-bit one; and so does the 62-bit one, where it applies and
    /// decides.
    #[test]
    fn exp_m1_paths_agree() {
        let count = if cfg!(miri) { 24 } else { 60_000 };
        let (mut undecided, mut decided1, mut undecided1) = (0, 0, 0);
        for x in exp_m1_inputs(count, 0x2468_ace0_1357_9bdf) {
            let (bits6, _) = exp_m1_fixed::<6>(x);
            let (bits2, decided2) = exp_m1_fixed::<2>(x);
            if decided2 {
                assert_eq!(bits2, bits6, "{x:e}");
            } else {
                undecided += 1;
            }
            for fast in exp_m1_fast_values(x).into_iter().flatten() {
                if let Some(y) = round_fast(fast) {
                    assert_eq!(y.to_bits(), bits6, "{x:e}");
                }
            }
            let ax = x.abs();
            if (exact_pow2(-10)..0.25).contains(&ax) || ax >= 2.0 {
                let (bits1, decided1_here) = exp_m1_fixed::<1>(x);
                if decided1_here {
                    assert_eq!(bits1, bits6, "{x:e}");
                    decided1 += 1;
                } else {
                    undecided1 += 1;
                }
            }
        }
        assert!(undecided == 0, "{undecided}");
        assert!(
            cfg!(miri) || (decided1 > 0 && undecided1 > 0),
            "{decided1} {undecided1}"
        );
    }

    /// `exp_m1`'s fast-path double-double, on each path, is within the bound
    /// it hands the rounding test, with the test's own margin, measured
    /// against the 382-bit fixed-point value.
    #[test]
    fn exp_m1_fast_path_within_its_bound() {
        let count = if cfg!(miri) { 24 } else { 200_000 };
        for x in exp_m1_inputs(count, 0x0f1e_2d3c_4b5a_6978) {
            let (value, big_k, _, negative) = exp_m1_fixed_value::<6>(x);
            for fast in exp_m1_fast_values(x).into_iter().flatten() {
                let Fast {
                    e,
                    hi: v_hi,
                    lo: v_lo,
                    err,
                } = fast;
                let exp = big_k - e as i32;
                let hi = f64::from_bits(fixed::round_f64(&value, exp).0);
                let hi_fixed = fixed::from_f64::<6>(hi, exp);
                let (rest, below) = if fixed::less(&value, &hi_fixed) {
                    (fixed::sub(&hi_fixed, &value), true)
                } else {
                    (fixed::sub(&value, &hi_fixed), false)
                };
                let lo = f64::from_bits(fixed::round_f64(&rest, exp).0);
                let (hi, lo) = match (negative, below) {
                    (false, false) => (hi, lo),
                    (false, true) => (hi, -lo),
                    (true, false) => (-hi, -lo),
                    (true, true) => (-hi, lo),
                };
                // v_hi and hi are within a factor 1 + 2^-12 of each other,
                // so their difference is exact (Sterbenz).
                let error = (((v_hi - hi) + v_lo) - lo).abs();
                let margin = exact_pow2(-53) * (v_lo.abs() + err);
                assert!(
                    error + margin <= err,
                    "{x:e}: error {error:e}, bound {err:e}"
                );
            }
        }
    }
}
