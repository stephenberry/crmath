//! Logarithms: `log2`, `ln`, `log10` and `ln(1 + x)`.
//!
//! `x = 2^e m`, and two table lookups reduce `m` to `1 + z` with
//! `|z| < 2^-12.68` by factors with few significant bits, so that `z` comes
//! out exactly, as a double-double, even without fused multiply-add (the
//! run-time functions on AArch64 use the hardware's). Then
//! `log_b(x) = E log_b(2) + L1 + L2 + log_b(1 + z)` with a degree-6
//! polynomial whose leading coefficient is 1 or a double-double. They share
//! the reduction and differ in their tables; `ln_1p` reduces `RN(1 + x)` and
//! adds the remainder to `z`. Where the rounding test fails, the accurate
//! path computes the logarithm in fixed point from the exact input. See
//! `docs/functions/f64-log2.md`, `f64-ln-log10.md` and `f64-ln-1p.md`.

use super::tables::log::{
    K10_HI, K10_LO, LN_2_HI, LN_2_LO, LN_T1, LN_T2, LOG10_2_HI, LOG10_2_LO, LOG10_T1, LOG10_T2,
    Q_LN, Q_LOG10,
};
use super::tables::log2::{I2_MIN, K1_HI, K1_LO, Q, SPLIT, T1, T2};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::atanh_series;
use crate::common::fixed_tables::{INV_LN2_FIX, LN_ANCHOR_FIX, LN2_FIX, LOG10_2_FIX};
use crate::common::round::f64_if_unambiguous;
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction bits of a binary64.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// `2^-53`: below it in magnitude, `ln(1 + x)` rounds to `x` itself, as
/// `x - ln(1 + x)` is about `x^2/2`, under a quarter of the spacing of `f64`
/// values next to `x`.
const LN_1P_TINY: u64 = 0x3ca0_0000_0000_0000;

/// `2^-13`: below it in magnitude, `ln_1p` takes `R = 1` and `z = x`
/// exactly, which the polynomial's range covers, without the reduction.
const LN_1P_SMALL: u64 = 0x3f20_0000_0000_0000;

/// The index of `i2 = 0` into the second tables, whose entry is `R2 = 1`
/// with a zero logarithm.
#[allow(clippy::cast_sign_loss, reason = "I2_MIN < 0")]
const I2_ZERO: usize = I2_MIN.wrapping_neg() as usize;

/// The bits of `1.0`.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// `512 R1` for each first index, an integer: `R1` is a multiple of `2^-9`
/// and at most 1.
const R1_SCALED: [u64; 65] = {
    let mut scaled = [0; 65];
    let mut i = 0;
    while i < 65 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "exact"
        )]
        let r = (T1[i].0 * 512.0) as u64;
        scaled[i] = r;
        i = i.wrapping_add(1);
    }
    scaled
};

/// The index into `T2` for `m = 1 + frac 2^-52` and the first index `i1`:
/// `i2 - I2_MIN` with `i2 = round(4096 (m R1 - 1))`, ties up, from the exact
/// product in integer arithmetic. With `M = m 2^52`, `m R1 = M R1_SCALED
/// 2^-61` and `M R1_SCALED < 2^62`. `T2` covers every such `i2`: the ranges
/// in `log_reduction.sollya` hold for any `u` within `2^-53` of `m R1`.
#[inline(always)]
const fn second_index(frac: u64, i1: usize) -> usize {
    let product = (frac | (1 << 52)).wrapping_mul(R1_SCALED[i1]);
    #[allow(clippy::cast_possible_wrap, reason = "below 2^62")]
    let centered = (product as i64).wrapping_sub(1 << 61);
    let i2 = centered.wrapping_add(1 << 48) >> 49;
    #[allow(clippy::cast_sign_loss, reason = "i2 >= I2_MIN")]
    let index = i2.wrapping_sub(I2_MIN) as usize;
    index
}

/// `log2`'s fast-path error bound per unit of `|z|`: `2^-63`, above the
/// `1.8 * 2^-64 |z|` that the polynomial and its evaluation can lose.
const ERR_Z: f64 = f64::from_bits((1023 - 63) << 52);

/// `log2`'s fast-path error bound relative to the result: `2^-79`. It covers
/// the tables' and the summation's `2^-92.5` absolute, which arise only where
/// `E + L1 + L2` is nonzero and the result is then above `2^-12.88`, and the
/// rounding test's own `2^-104` margin.
const ERR_REL: f64 = f64::from_bits((1023 - 79) << 52);

/// [`ERR_REL`] for the hardware path, which leaves its value unnormalized:
/// `2^-78`, above the `2^-92.1` absolute that the tables, the summation and
/// the rounding test's margin on the low part then reach, relative to
/// `2^-12.88`, times `1 + 2^-12` as it is taken on `h.hi`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const ERR_REL_HW: f64 = f64::from_bits((1023 - 78) << 52);

/// `ln`'s fast-path error bound per unit of `|z|`: `2^-63`, above the
/// `1.1 * 2^-64 |z|` that the polynomial and its evaluation can lose.
const ERR_Z_LN: f64 = f64::from_bits((1023 - 63) << 52);

/// `ln`'s fast-path error bound relative to the result: `2^-78`, above the
/// `2^-92.5` absolute of the tables and the summation relative to
/// `|ln(x)| > 2^-13.41`, where they arise, and the test's own margin.
const ERR_REL_LN: f64 = f64::from_bits((1023 - 78) << 52);

/// [`ERR_REL_LN`] for the hardware path: `2^-77`, above `2^-92.1` relative
/// to `2^-13.41`, times `1 + 2^-12`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const ERR_REL_LN_HW: f64 = f64::from_bits((1023 - 77) << 52);

/// `log10`'s fast-path error bound per unit of `|z|`: `2^-64`, above the
/// `0.49 * 2^-64 |z|` that the polynomial and its evaluation can lose.
const ERR_Z_LOG10: f64 = f64::from_bits((1023 - 64) << 52);

/// `log10`'s fast-path error bound relative to the result: `2^-77`, above
/// the `2^-92.5` absolute of the tables and the summation relative to
/// `|log10(x)| > 2^-14.61`, where they arise, and the test's own margin.
const ERR_REL_LOG10: f64 = f64::from_bits((1023 - 77) << 52);

/// [`ERR_REL_LOG10`] for the hardware path: `2^-76`, above `2^-92.1`
/// relative to `2^-14.61`, times `1 + 2^-12`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const ERR_REL_LOG10_HW: f64 = f64::from_bits((1023 - 76) << 52);

/// The fast path's value: `hi + lo ~ log_b(x)`, not necessarily normalized,
/// and `err`, a bound of the error of `hi + lo` plus `2^-53 (|lo| + err)`, as
/// the rounding test ([`f64_if_unambiguous`]) requires.
#[derive(Clone, Copy)]
pub(super) struct Fast {
    pub(super) hi: f64,
    pub(super) lo: f64,
    pub(super) err: f64,
}

/// `x = 2^e (1 + frac 2^-52)` reduced: `E` (`e`, or `e + 1` from [`SPLIT`]
/// on), the table indices `i1` and `i2 - I2_MIN`, and `z = m R1 R2 - 1`
/// exactly, as a normalized double-double. `cbrt` shares it.
#[derive(Clone, Copy)]
pub(super) struct Reduced {
    pub(super) big_e: i64,
    pub(super) i1: usize,
    pub(super) i2: usize,
    pub(super) z: Dd,
}

/// Returns the base-2 logarithm of `x`, correctly rounded.
///
/// Replaces [`f64::log2`](https://doc.rust-lang.org/std/primitive.f64.html#method.log2).
/// [`log2_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | NaN | `x`, quieted |
/// | `±0` | `-inf` |
/// | `x < 0`, including `-inf` | NaN, `0x7ff8_0000_0000_0000` (domain error) |
/// | `+inf` | `+inf` |
/// | `2^k` | `k`, exact (`+0` for `x = 1`) |
///
/// The result is exact only at powers of two: for any other positive `f64`
/// `x`, `log2(x)` is irrational, so no result is exact or halfway between two
/// `f64` values.
///
/// # Method
///
/// `x = 2^e m`, then `log2(x) = E + L1[i1] + L2[i2] + log2(1 + z)`: the first
/// index comes from the top bits of `m`, the second from `m R1[i1]`, and the
/// table factors `R1` and `R2` have few enough significant bits that
/// `z = m R1 R2 - 1` is exact as a double-double, with `|z| < 2^-12.68`. A
/// degree-6 polynomial with a double-double leading coefficient gives
/// `log2(1 + z)`. If the rounding test fails (about one input in 2^10 near
/// `x = 1`, far fewer elsewhere), the logarithm is computed in 126-bit fixed
/// point from the exact input, and in 382-bit fixed point where that cannot
/// decide. On AArch64 the fast path uses the hardware's fused multiply-add;
/// elsewhere, and in [`log2_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn log2(x: f64) -> f64 {
    hw_or_portable!(log2_hw(x), log2_const(x))
}

/// Returns the base-2 logarithm of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`log2`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn log2_const(x: f64) -> f64 {
    let (e, frac) = match decompose(x) {
        Ok(parts) => parts,
        Err(result) => return result,
    };
    let fast = fast(reduce(e, frac));
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => accurate(e, frac),
    }
}

/// Returns the natural logarithm of `x`, correctly rounded.
///
/// Replaces [`f64::ln`](https://doc.rust-lang.org/std/primitive.f64.html#method.ln).
/// [`ln_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// As for [`log2`]: `±0` gives `-inf`, `1` gives `+0`, `+inf` gives `+inf`,
/// `x < 0` (including `-inf`) gives NaN (`0x7ff8_0000_0000_0000`), and a NaN
/// is returned quieted.
///
/// The result is exact only for `x = 1`: `ln(x)` is transcendental for every
/// other `f64` (Lindemann), so it is never exact or halfway.
///
/// # Method
///
/// As for [`log2`]: `ln(x) = E ln(2) + L1 + L2 + ln(1 + z)` with the same
/// reduction, tables of `L ~ -ln(R)`, `ln(2)` split so that `E ln(2)`'s high
/// part is exact, and a polynomial whose leading coefficient is 1. Where the
/// rounding test fails, `ln(x) = ln(2) log2(x)` in fixed point.
#[must_use]
#[inline]
pub fn ln(x: f64) -> f64 {
    hw_or_portable!(ln_hw(x), ln_const(x))
}

/// Returns the natural logarithm of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`ln`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn ln_const(x: f64) -> f64 {
    let (e, frac) = match decompose(x) {
        Ok(parts) => parts,
        Err(result) => return result,
    };
    let fast = fast_ln(reduce(e, frac));
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => scaled_accurate(e, frac, &LN2_FIX),
    }
}

/// Returns the base-10 logarithm of `x`, correctly rounded.
///
/// Replaces [`f64::log10`](https://doc.rust-lang.org/std/primitive.f64.html#method.log10).
/// [`log10_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// As for [`log2`]: `±0` gives `-inf`, `1` gives `+0`, `+inf` gives `+inf`,
/// `x < 0` (including `-inf`) gives NaN (`0x7ff8_0000_0000_0000`), and a NaN
/// is returned quieted.
///
/// The result is exact when `x` is `10^k` for an integer `k` in `[0, 22]`
/// (the powers of ten an `f64` holds exactly). `log10(x)` is irrational for
/// every other `f64`, so it is never exact or halfway.
///
/// # Method
///
/// As for [`log2`]: `log10(x) = E log10(2) + L1 + L2 + log10(1 + z)` with the
/// same reduction, tables of `L ~ -log10(R)` and `log10(2)` split so that
/// `E log10(2)`'s high part is exact. Where the rounding test fails,
/// `log10(x) = log10(2) log2(x)` in fixed point.
#[must_use]
#[inline]
pub fn log10(x: f64) -> f64 {
    hw_or_portable!(log10_hw(x), log10_const(x))
}

/// Returns the base-10 logarithm of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`log10`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn log10_const(x: f64) -> f64 {
    let (e, frac) = match decompose(x) {
        Ok(parts) => parts,
        Err(result) => return result,
    };
    let fast = fast_log10(reduce(e, frac));
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => scaled_accurate(e, frac, &LOG10_2_FIX),
    }
}

/// Returns `ln(1 + x)`, correctly rounded, accurate even when `x` is near
/// zero.
///
/// Replaces [`f64::ln_1p`](https://doc.rust-lang.org/std/primitive.f64.html#method.ln_1p).
/// [`ln_1p_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `-1` | `-inf` |
/// | `+inf` | `+inf` |
/// | `x < -1`, including `-inf` | NaN, `0x7ff8_0000_0000_0000` (domain error) |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-53` | `x` |
///
/// The result is exact only for `x = 0`: `ln(1 + x)` is transcendental for
/// every other `f64` `x` (Lindemann), so never exact or halfway.
///
/// # Method
///
/// `1 + x = t + dt` exactly by TwoSum, `t` reduced as in [`ln`], and
/// `dt / t`, scaled by the same factors, added to `z`, so that
/// `ln(1 + x) = E ln(2) + L1 + L2 + ln(1 + z)` with `ln`'s tables and
/// polynomial. Near `x = 0`, `R = 1` and `z = x` exactly; below `2^-13` in
/// magnitude the reduction is skipped. If the rounding test fails (about one
/// input in 2^10 near zero, far fewer elsewhere), the logarithm of the exact
/// `1 + x` is computed in fixed point. On AArch64 the fast path uses the
/// hardware's fused multiply-add; elsewhere, and in [`ln_1p_const`], only
/// binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn ln_1p(x: f64) -> f64 {
    hw_or_portable!(ln_1p_hw(x), ln_1p_const(x))
}

/// Returns `ln(1 + x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`ln_1p`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn ln_1p_const(x: f64) -> f64 {
    if !ln_1p_general(x) {
        return ln_1p_special(x);
    }
    let r = if x.to_bits() & !SIGN < LN_1P_SMALL {
        ln_1p_small(x)
    } else {
        reduce_1p(x)
    };
    let fast = fast_ln(r);
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => ln_1p_accurate(x),
    }
}

with_hw! {
    /// [`log2_const`] with hardware fused multiply-add in the fast path's
    /// value: the same indices and the same exact `z`, and fewer roundings
    /// after, so the same error bound holds; see `docs/functions/f64-log2.md`.
    #[inline(always)]
    fn log2_hw(x: f64) -> f64 {
        let (e, frac) = match decompose(x) {
            Ok(parts) => parts,
            Err(result) => return result,
        };
        let fast = fast_hw(reduce_hw(e, frac));
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => accurate(e, frac),
        }
    }

    /// [`ln_const`] with hardware fused multiply-add, as [`log2_hw`]; see
    /// `docs/functions/f64-ln-log10.md`.
    #[inline(always)]
    fn ln_hw(x: f64) -> f64 {
        let (e, frac) = match decompose(x) {
            Ok(parts) => parts,
            Err(result) => return result,
        };
        let fast = fast_ln_hw(reduce_hw(e, frac));
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => scaled_accurate(e, frac, &LN2_FIX),
        }
    }

    /// [`log10_const`] with hardware fused multiply-add, as [`log2_hw`]; see
    /// `docs/functions/f64-ln-log10.md`.
    #[inline(always)]
    fn log10_hw(x: f64) -> f64 {
        let (e, frac) = match decompose(x) {
            Ok(parts) => parts,
            Err(result) => return result,
        };
        let fast = fast_log10_hw(reduce_hw(e, frac));
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => scaled_accurate(e, frac, &LOG10_2_FIX),
        }
    }

    /// [`reduce`] with fused multiply-add. `m R = ph + pl` exactly, `ph - 1`
    /// is exact (Sterbenz), and Fast2Sum applies (`ph - 1` is zero or a
    /// multiple of `ulp(ph) > 2 |pl|`), so `z` is the same normalized
    /// double-double.
    #[inline(always)]
    pub(super) fn reduce_hw(e: i64, frac: u64) -> Reduced {
        use crate::common::hw::fma;
        let i1 = ((frac.wrapping_add(1 << 45)) >> 46) as usize;
        let big_e = if i1 >= SPLIT { e.wrapping_add(1) } else { e };
        let m = f64::from_bits(frac | ONE);
        let i2 = second_index(frac, i1);
        let r = T1[i1].0 * T2[i2].0;
        let ph = m * r;
        let z = dd::fast_two_sum(ph - 1.0, fma(m, r, -ph));
        Reduced { big_e, i1, i2, z }
    }

    /// [`fast`] with fused multiply-add. `zh K1_HI` is the same exact
    /// product, and the cross terms round fewer times.
    ///
    /// For a shorter dependent chain, the polynomial's tail is
    /// `c2 zh^2 + zh^3 (...)`, rounding three times as in [`fast`]; the low
    /// parts are summed with the tail last; the value is left unnormalized as
    /// `h.hi + lo`; and the bound's relative term is taken on `h.hi`, within a
    /// factor `1 + 2^-12` of the result, with [`ERR_REL_HW`]. The rounding
    /// test's margin on the low part, `2^-53 |lo| < 2^-66.1 |z| + 2^-94.4`,
    /// joins the error: under `1.6 * 2^-64 |z|` in all, which `ERR_Z` covers,
    /// and `2^-92.1` absolute; see `docs/functions/f64-log2.md`.
    #[inline(always)]
    fn fast_hw(r: Reduced) -> Fast {
        use crate::common::hw::fma;
        let Reduced { big_e, i1, i2, z } = r;
        let (_, l1_hi, l1_lo) = T1[i1];
        let (_, l2_hi, l2_lo) = T2[i2];
        let p_hi = z.hi * K1_HI;
        let p_lo = fma(z.hi, K1_HI, -p_hi);
        let cross = p_lo + fma(z.hi, K1_LO, z.lo * K1_HI);
        let tail = tail_hw(z.hi, Q);
        #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
        let s = (big_e as f64 + l1_hi) + l2_hi;
        let h = dd::fast_two_sum(s, p_hi);
        let lo = (h.lo + (cross + (l1_lo + l2_lo))) + tail;
        Fast {
            hi: h.hi,
            lo,
            err: ERR_Z * z.hi.abs() + ERR_REL_HW * h.hi.abs(),
        }
    }

    /// [`fast_ln`] with fused multiply-add, as [`fast_hw`]: the tail with
    /// fewer roundings, `E LN_2_LO` joined to the tables' low parts in one
    /// rounding, the tail summed last, and the value unnormalized; see
    /// `docs/functions/f64-ln-log10.md`.
    #[inline(always)]
    pub(super) fn fast_ln_hw(r: Reduced) -> Fast {
        use crate::common::hw::fma;
        let Reduced { big_e, i1, i2, z } = r;
        let (l1_hi, l1_lo) = LN_T1[i1];
        let (l2_hi, l2_lo) = LN_T2[i2];
        let tail = tail_hw(z.hi, Q_LN);
        #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
        let big_e = big_e as f64;
        let s = fma(big_e, LN_2_HI, l1_hi) + l2_hi;
        let h = dd::fast_two_sum(s, z.hi);
        let tables = fma(big_e, LN_2_LO, l1_lo + l2_lo);
        let lo = (h.lo + (z.lo + tables)) + tail;
        Fast {
            hi: h.hi,
            lo,
            err: ERR_Z_LN * z.hi.abs() + ERR_REL_LN_HW * h.hi.abs(),
        }
    }

    /// [`fast_log10`] with fused multiply-add, as [`fast_hw`] and
    /// [`fast_ln_hw`]; see `docs/functions/f64-ln-log10.md`.
    #[inline(always)]
    fn fast_log10_hw(r: Reduced) -> Fast {
        use crate::common::hw::fma;
        let Reduced { big_e, i1, i2, z } = r;
        let (l1_hi, l1_lo) = LOG10_T1[i1];
        let (l2_hi, l2_lo) = LOG10_T2[i2];
        let p_hi = z.hi * K10_HI;
        let p_lo = fma(z.hi, K10_HI, -p_hi);
        let cross = p_lo + fma(z.hi, K10_LO, z.lo * K10_HI);
        let tail = tail_hw(z.hi, Q_LOG10);
        #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
        let big_e = big_e as f64;
        let s = fma(big_e, LOG10_2_HI, l1_hi) + l2_hi;
        let h = dd::fast_two_sum(s, p_hi);
        let tables = fma(big_e, LOG10_2_LO, l1_lo + l2_lo);
        let lo = (h.lo + (cross + tables)) + tail;
        Fast {
            hi: h.hi,
            lo,
            err: ERR_Z_LOG10 * z.hi.abs() + ERR_REL_LOG10_HW * h.hi.abs(),
        }
    }

    /// [`ln_1p_const`] with hardware fused multiply-add, as [`ln_hw`], and
    /// the remainder joined to `z` with one rounding fewer; see
    /// `docs/functions/f64-ln-1p.md`.
    #[inline(always)]
    fn ln_1p_hw(x: f64) -> f64 {
        if !ln_1p_general(x) {
            return ln_1p_special(x);
        }
        let r = if x.to_bits() & !SIGN < LN_1P_SMALL {
            ln_1p_small(x)
        } else {
            reduce_1p_hw(x)
        };
        let fast = fast_ln_hw(r);
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => ln_1p_accurate(x),
        }
    }

    /// [`reduce_1p`] with fused multiply-add: [`reduce_hw`]'s `z` for `t`,
    /// the same as [`reduce`]'s, and `zl + d` with `d = dt 2^-e R` in one
    /// rounding instead of two.
    #[inline(always)]
    fn reduce_1p_hw(x: f64) -> Reduced {
        use crate::common::hw::fma;
        let s = dd::two_sum(1.0, x);
        let (e, frac) = parts_1p(s.hi);
        let r = reduce_hw(e, frac);
        let big_r = T1[r.i1].0 * T2[r.i2].0;
        let z = dd::two_sum(r.z.hi, fma(s.lo * unit_below(e), big_r, r.z.lo));
        Reduced { z, ..r }
    }

    /// [`reduce_1p_dd`] with fused multiply-add, as [`reduce_1p_hw`].
    #[inline(always)]
    pub(super) fn reduce_1p_dd_hw(wh: f64, wl: f64) -> Reduced {
        let s = dd::two_sum(1.0, wh);
        let u = dd::fast_two_sum(s.hi, s.lo + wl);
        reduce_dd_hw(u.hi, u.lo, 0)
    }

    /// [`reduce_dd`] with fused multiply-add, as [`reduce_1p_hw`].
    #[inline(always)]
    pub(super) fn reduce_dd_hw(t: f64, dt: f64, extra: i64) -> Reduced {
        use crate::common::hw::fma;
        let (e, frac) = parts_1p(t);
        let r = reduce_hw(e, frac);
        let big_r = T1[r.i1].0 * T2[r.i2].0;
        let z = dd::two_sum(r.z.hi, fma(dt * unit_below(e), big_r, r.z.lo));
        Reduced {
            big_e: r.big_e.wrapping_add(extra),
            z,
            ..r
        }
    }

    /// `c2 zh^2 + ... + c6 zh^6` with fused multiply-add, as
    /// `RN(zh^3 RN(zh^2 RN(c5 + zh c6) + RN(c3 + zh c4)) + RN(c2 zh^2))`.
    #[inline(always)]
    fn tail_hw(zh: f64, q: [f64; 5]) -> f64 {
        use crate::common::hw::fma;
        let [c2, c3, c4, c5, c6] = q;
        let zz = zh * zh;
        let inner = fma(zz, fma(zh, c6, c5), fma(zh, c4, c3));
        fma(zz * zh, inner, c2 * zz)
    }
}

/// For `x`, `x = 2^e (1 + frac 2^-52)` with the integer `e` and the fraction
/// bits `frac`, or the result where `x` is not a positive finite number.
#[inline(always)]
const fn decompose(x: f64) -> Result<(i64, u64), f64> {
    let ux = x.to_bits();
    // Positive normal x: the biased exponent in 1..=2046 and the sign clear.
    if ux.wrapping_sub(1 << 52) < 0x7fe0_0000_0000_0000 {
        #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
        let e = ((ux >> 52) as i64).wrapping_sub(1023);
        return Ok((e, ux & FRAC));
    }
    match special(x) {
        Ok(result) => Err(result),
        Err(parts) => Ok(parts),
    }
}

/// For `x` that is not a positive normal number: the result, or for a
/// positive subnormal `x` its exponent `e` and fraction bits with
/// `x = 2^e (1 + frac 2^-52)`.
#[cold]
#[inline(never)]
const fn special(x: f64) -> Result<f64, (i64, u64)> {
    let ux = x.to_bits();
    if ux << 1 == 0 {
        return Ok(f64::NEG_INFINITY);
    }
    if ux > 0x7ff0_0000_0000_0000 {
        // NaN of either sign, or a negative number.
        return Ok(if x.is_nan() {
            quiet_f64(x)
        } else {
            F64_DOMAIN_NAN
        });
    }
    if ux == 0x7ff0_0000_0000_0000 {
        return Ok(f64::INFINITY);
    }
    // A positive subnormal ux 2^-1074: shift its leading bit to bit 52.
    let shift = ux.leading_zeros().wrapping_sub(11);
    #[allow(clippy::cast_possible_wrap, reason = "shift <= 52")]
    let e = (-1022_i64).wrapping_sub(shift as i64);
    Err((e, (ux << shift) & FRAC))
}

/// The reduction of `x = 2^e (1 + frac 2^-52)`, each step exact:
///
/// 1. `i1 = round(64 (m - 1))` picks `R1 ~ 1/m`, a multiple of `2^-9`.
/// 2. `u = m R1` lies within about `2^-7` of 1, and
///    `i2 = round(4096 (u - 1))`, from the exact product in integer
///    arithmetic ([`second_index`]), picks `R2 ~ 1/u`, a multiple of `2^-14`.
///    `R = R1 R2` has at most 24 significant bits.
/// 3. `m = mh + ml` with `mh` the top 26 bits of `m`, so `mh R` (50 bits) and
///    `ml R` (51 bits) are exact, as is `mh R - 1` (Sterbenz), and
///    `z = (mh R - 1) + ml R` as a normalized double-double by TwoSum,
///    `|z| < 2^-12.68`.
#[inline(always)]
pub(super) const fn reduce(e: i64, frac: u64) -> Reduced {
    let i1 = ((frac.wrapping_add(1 << 45)) >> 46) as usize;
    let big_e = if i1 >= SPLIT { e.wrapping_add(1) } else { e };
    let m = f64::from_bits(frac | ONE);
    let i2 = second_index(frac, i1);
    let r = T1[i1].0 * T2[i2].0;
    let mh = f64::from_bits(frac & !((1 << 27) - 1) | ONE);
    let ml = m - mh;
    let z = dd::two_sum(mh * r - 1.0, ml * r);
    Reduced { big_e, i1, i2, z }
}

/// Whether `x` is on `ln_1p`'s general path: `|x| >= 2^-53`, and `x`
/// finite if positive or above -1 if negative (NaN is not). One comparison,
/// after a selection by the sign.
#[inline(always)]
const fn ln_1p_general(x: f64) -> bool {
    let ux = x.to_bits();
    let limit = if ux & SIGN == 0 { INF } else { ONE };
    (ux & !SIGN).wrapping_sub(LN_1P_TINY) < limit.wrapping_sub(LN_1P_TINY)
}

/// `ln(1 + x)` for `x` off the general path ([`ln_1p_general`]).
#[cold]
#[inline(never)]
const fn ln_1p_special(x: f64) -> f64 {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax < LN_1P_TINY {
        x
    } else if ax > INF {
        quiet_f64(x)
    } else if ux == ONE | SIGN {
        f64::NEG_INFINITY
    } else if ux & SIGN != 0 {
        F64_DOMAIN_NAN
    } else {
        f64::INFINITY
    }
}

/// `ln_1p`'s reduction for `|x| < 2^-13`: `R = 1`, `E = 0` and `z = x`
/// exactly. The reduction of `1 + x` would pick the same factors and the same
/// `z`, except within `2^-53` of `2^-13`, where it rounds `i2` up; `|x|`
/// lies inside the polynomial's range either way.
#[inline(always)]
const fn ln_1p_small(x: f64) -> Reduced {
    Reduced {
        big_e: 0,
        i1: 0,
        i2: I2_ZERO,
        z: Dd::from_f64(x),
    }
}

/// The exponent and fraction bits of a positive normal `t`.
#[inline(always)]
const fn parts_1p(t: f64) -> (i64, u64) {
    let ut = t.to_bits();
    #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
    let e = ((ut >> 52) as i64).wrapping_sub(1023);
    (e, ut & FRAC)
}

/// `2^-e` for `e` in `[-1022, 1022]`, and `2^-1022` for `e = 1023`, where
/// `ln_1p`'s remainder term lies far below the result's precision.
#[inline(always)]
const fn unit_below(e: i64) -> f64 {
    let e = if e > 1022 { 1022 } else { e };
    #[allow(clippy::cast_sign_loss, reason = "1023 - e >= 1")]
    let field = 1023_i64.wrapping_sub(e) as u64;
    f64::from_bits(field << 52)
}

/// `ln_1p`'s reduction for `|x| >= 2^-13` on the general path.
///
/// `1 + x = t + dt` exactly by TwoSum, `t` positive and normal (at least
/// `2^-53`), with `|dt| <= 2^-53 t`. [`reduce`] takes `t = 2^e m` to `E`, the
/// indices and `z = m R - 1`, exactly; the exact `1 + x` adds
/// `d = dt 2^-e R` to `z`. `dt 2^-e` is exact (for `t < 2^1023`; above, `dt`
/// is 0 or 1 and the term `2^-1023`, replaced by `2^-1022`), and its product
/// with `R` and the sum with `zl` round once each: exact where `R` is 1 or
/// 1/2, which covers every `x` within `2^-13` of 0, and elsewhere under
/// `2^-105` absolute, where the result exceeds `2^-13.1`. Then `z = zh + (zl
/// + d)` by TwoSum, normalized, within `2^-52` of the `z` of `t`, inside the
/// polynomial's range (see `log_reduction.sollya`).
#[inline(always)]
const fn reduce_1p(x: f64) -> Reduced {
    let s = dd::two_sum(1.0, x);
    let (e, frac) = parts_1p(s.hi);
    let r = reduce(e, frac);
    let big_r = T1[r.i1].0 * T2[r.i2].0;
    let d = s.lo * unit_below(e) * big_r;
    Reduced {
        z: dd::two_sum(r.z.hi, r.z.lo + d),
        ..r
    }
}

/// The reduction of `1 + w` for a nonnegative double-double `w = wh + wl`,
/// `|wl| <= 2^-53 wh`, for [`fast_ln`]: `ln(1 + w)` as `ln_1p`'s fast path
/// takes it, from [`reduce_dd`].
///
/// `1 + wh = s.hi + s.lo` exactly by TwoSum, then `u = s.hi + (s.lo + wl)` by
/// Fast2Sum, with one rounding, under `2^-105 u.hi`, in `s.lo + wl`. `u` is
/// normalized, `|u.lo| <= 2^-53 u.hi`, as `ln_1p`'s remainder is, so `z`
/// stays inside the polynomial's range. Below `2^-13` the reduction picks
/// `R = 1` (or the next cell within `2^-53` of `2^-13`), and `z` is `w` up to
/// that rounding.
#[inline(always)]
pub(super) const fn reduce_1p_dd(wh: f64, wl: f64) -> Reduced {
    let s = dd::two_sum(1.0, wh);
    let u = dd::fast_two_sum(s.hi, s.lo + wl);
    reduce_dd(u.hi, u.lo, 0)
}

/// The reduction of `2^extra (t + dt)` for a positive normal `t` and
/// `|dt| <= 2^-53 t`, for [`fast_ln`]: `t` reduced by [`reduce`], `E` raised
/// by `extra`, and `dt 2^-e R` added to `z` as in [`reduce_1p`], with the
/// same bounds.
#[inline(always)]
pub(super) const fn reduce_dd(t: f64, dt: f64, extra: i64) -> Reduced {
    let (e, frac) = parts_1p(t);
    let r = reduce(e, frac);
    let big_r = T1[r.i1].0 * T2[r.i2].0;
    let d = dt * unit_below(e) * big_r;
    Reduced {
        big_e: r.big_e.wrapping_add(extra),
        z: dd::two_sum(r.z.hi, r.z.lo + d),
        ..r
    }
}

/// `c2 zh^2 + ... + c6 zh^6` in binary64, about three roundings relative to
/// it.
#[inline(always)]
const fn tail(zh: f64, q: [f64; 5]) -> f64 {
    let [c2, c3, c4, c5, c6] = q;
    let zz = zh * zh;
    zz * (c2 + zh * ((c3 + zh * c4) + zz * (c5 + zh * c6)))
}

/// The fast path for `log2` from [`reduce`]: `log2(x)` as a double-double
/// `v`, and a bound of its error for the rounding test.
///
/// 1. `K1 z` with `K1 = K1_HI + K1_LO ~ 1/ln 2`: `zh K1_HI` exactly by
///    TwoProduct (`K1_HI` has 26 bits), and the small cross terms rounded.
/// 2. `zh^2 Q(zh)` for the rest of the polynomial, in binary64.
/// 3. `S = E + L1.hi + L2.hi`, exact on the grid `2^-42`, then `S + zh K1_HI`
///    by FastTwoSum (`|S| > |zh K1_HI|` whenever `S != 0`), and every low part
///    summed, smallest first, then renormalized.
///
/// The error is under `1.8 * 2^-64 |z|` from the polynomial and the
/// roundings that scale with it, plus `2^-92.5` from the tables and sums
/// where `S != 0`; see `docs/functions/f64-log2.md`. The value is normalized.
#[inline(always)]
const fn fast(r: Reduced) -> Fast {
    let Reduced { big_e, i1, i2, z } = r;
    let (_, l1_hi, l1_lo) = T1[i1];
    let (_, l2_hi, l2_lo) = T2[i2];
    let p = dd::two_prod(z.hi, K1_HI);
    let cross = p.lo + (z.hi * K1_LO + z.lo * K1_HI);
    let tail = tail(z.hi, Q);
    #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
    let s = (big_e as f64 + l1_hi) + l2_hi;
    let h = dd::fast_two_sum(s, p.hi);
    let lo = h.lo + (cross + (tail + (l1_lo + l2_lo)));
    let v = dd::fast_two_sum(h.hi, lo);
    Fast {
        hi: v.hi,
        lo: v.lo,
        err: ERR_Z * z.hi.abs() + ERR_REL * v.hi.abs(),
    }
}

/// The fast path for `ln` from [`reduce`], as [`fast`] with a leading
/// coefficient of 1, so that `zh` itself is the leading term and `zl` the
/// only cross term; and with `E ln(2)` as `E LN_2_HI`, exact (`LN_2_HI` lies
/// on the grid `2^-42`), and `E LN_2_LO`, rounded and summed with the
/// tables' low parts. The error is under `1.1 * 2^-64 |z|`, plus `2^-92.5`
/// where `S != 0`; see `docs/functions/f64-ln-log10.md`. The value is normalized.
#[inline(always)]
pub(super) const fn fast_ln(r: Reduced) -> Fast {
    let Reduced { big_e, i1, i2, z } = r;
    let (l1_hi, l1_lo) = LN_T1[i1];
    let (l2_hi, l2_lo) = LN_T2[i2];
    let tail = tail(z.hi, Q_LN);
    #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
    let big_e = big_e as f64;
    let s = (big_e * LN_2_HI + l1_hi) + l2_hi;
    let h = dd::fast_two_sum(s, z.hi);
    let tables = (l1_lo + l2_lo) + big_e * LN_2_LO;
    let lo = h.lo + (z.lo + (tail + tables));
    let v = dd::fast_two_sum(h.hi, lo);
    Fast {
        hi: v.hi,
        lo: v.lo,
        err: ERR_Z_LN * z.hi.abs() + ERR_REL_LN * v.hi.abs(),
    }
}

/// The fast path for `log10` from [`reduce`], as [`fast`] with
/// `K10 ~ 1/ln(10)` and `E log10(2)` split as in [`fast_ln`]. The error is
/// under `0.49 * 2^-64 |z|`, plus `2^-92.5` where `S != 0`; see
/// `docs/functions/f64-ln-log10.md`. The value is normalized.
#[inline(always)]
const fn fast_log10(r: Reduced) -> Fast {
    let Reduced { big_e, i1, i2, z } = r;
    let (l1_hi, l1_lo) = LOG10_T1[i1];
    let (l2_hi, l2_lo) = LOG10_T2[i2];
    let p = dd::two_prod(z.hi, K10_HI);
    let cross = p.lo + (z.hi * K10_LO + z.lo * K10_HI);
    let tail = tail(z.hi, Q_LOG10);
    #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
    let big_e = big_e as f64;
    let s = (big_e * LOG10_2_HI + l1_hi) + l2_hi;
    let h = dd::fast_two_sum(s, p.hi);
    let tables = (l1_lo + l2_lo) + big_e * LOG10_2_LO;
    let lo = h.lo + (cross + (tail + tables));
    let v = dd::fast_two_sum(h.hi, lo);
    Fast {
        hi: v.hi,
        lo: v.lo,
        err: ERR_Z_LOG10 * z.hi.abs() + ERR_REL_LOG10 * v.hi.abs(),
    }
}

/// `log2(x)` where the fast path's rounding test failed: from [`log2_fixed`]
/// at 126 fractional bits, or at 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(e: i64, frac: u64) -> f64 {
    let (bits, decided) = log2_fixed::<2>(e, frac);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if log2(x) is within about 2^-114 of a
    // midpoint between two f64 values, relative; the worst cases are far from
    // 2^-370.
    f64::from_bits(log2_fixed::<6>(e, frac).0)
}

/// `log_b(x) = c log2(x)`, `c = log_b(2)` (`ln` or `log10`), where the fast
/// path's rounding test failed: from [`scaled_fixed`] at 126 fractional bits,
/// or at 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn scaled_accurate(e: i64, frac: u64, c: &[u64; 6]) -> f64 {
    let (bits, decided) = scaled_fixed::<2>(e, frac, c);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the result is within about 2^-116 of a
    // midpoint between two f64 values, relative; the worst cases are far from
    // 2^-368.
    f64::from_bits(scaled_fixed::<6>(e, frac, c).0)
}

/// The bound of [`log2_fixed`]'s and [`scaled_fixed`]'s error, in units of
/// their value `V`: `F/2 + 16`. The error analysis gives under `0.33 F + 12`
/// for `log2`, and under `0.7 (0.33 F + 12) + 9` for its product with
/// `log_b(2) < 0.7`.
pub(super) const fn log2_fixed_err<const N: usize>() -> u64 {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let f = fixed::frac_bits::<N>() as u64;
    (f / 2).wrapping_add(16)
}

/// The rounding of a value known to lie within [`log2_fixed_err`] units of
/// `±V 2^exp`: the bits of `±V 2^exp` rounded to `f64`, and whether every
/// value within the bound rounds the same way. `V` must exceed the bound.
const fn round_interval<const N: usize>(value: &[u64; N], exp: i32, negative: bool) -> (u64, bool) {
    let err = log2_fixed_err::<N>();
    let (lo, lo_tie) = fixed::round_f64(&fixed::sub_units(value, err), exp);
    let (hi, hi_tie) = fixed::round_f64(&fixed::add_units(value, err), exp);
    let (bits, _) = fixed::round_f64(value, exp);
    let sign = (negative as u64) << 63;
    (bits | sign, lo == hi && !lo_tie && !hi_tie)
}

/// `log2(x)` in `N`-limb fixed point for `x = 2^e (1 + frac 2^-52)`: the
/// bits of its rounding to `f64`, and whether every value within the error
/// bound of [`log2_fixed_value`] rounds the same way.
const fn log2_fixed<const N: usize>(e: i64, frac: u64) -> (u64, bool) {
    if frac == 0 {
        // 2^e exactly; not reached from the fast path, which decides it.
        #[allow(clippy::cast_precision_loss, reason = "|e| <= 1074, exact")]
        return ((e as f64).to_bits(), true);
    }
    let (value, exp, negative) = log2_fixed_value::<N>(e, frac);
    round_interval(&value, exp, negative)
}

/// `c log2(x)` in `N`-limb fixed point for `x = 2^e (1 + frac 2^-52)` and
/// `c = log_b(2) < 1`, `ln(2)` or `log10(2)`: the bits of its rounding to
/// `f64`, and whether every value within the error bound rounds the same
/// way.
///
/// The value is `V c` from [`log2_fixed_value`]'s `V`, with `c` truncated
/// (short by under 2 units) and the product truncated: within
/// `c (F/2 + 16) + 4 * 2 + 1 < F/2 + 16` units of `c |log2(x)|` for
/// `V < 4`, at the same scale. `V c` lies above `0.72 * 0.3 > 0.2`, so the
/// bound stays under `2^-117` relative at 126 bits. `x = 1` gives 0 exactly.
const fn scaled_fixed<const N: usize>(e: i64, frac: u64, c: &[u64; 6]) -> (u64, bool) {
    if e == 0 && frac == 0 {
        return (0, true);
    }
    let (value, exp, negative) = log2_fixed_value::<N>(e, frac);
    let value = fixed::mul(&value, &fixed::truncate::<N>(c));
    round_interval(&value, exp, negative)
}

/// `log2(x)` in `N`-limb fixed point for `x = 2^e (1 + frac 2^-52)` other
/// than 1, as `(V, exp, negative)`: `|log2(x)|` is within [`log2_fixed_err`]
/// units of `V` times `2^exp`, and `negative` is its sign.
///
/// With `m = M 2^-52` and the anchor `a = k/16` nearest `m` (`k` in
/// `16..=32`), `ln(m) = ln(a) + 2 atanh(s)` for the exact rational
/// `s = (m - a)/(m + a)`, `|s| <= 2^-6`, formed by [`fixed::ratio`] from the
/// integers `|M - 2^52 a|` and `M + 2^52 a`; see [`log2_from_ratio`].
pub(super) const fn log2_fixed_value<const N: usize>(e: i64, frac: u64) -> ([u64; N], i32, bool) {
    let big_m = frac | (1 << 52);
    let k = (big_m.wrapping_add(1 << 47)) >> 48;
    let anchor = k << 48;
    let (num, below) = if big_m >= anchor {
        (big_m.wrapping_sub(anchor), false)
    } else {
        (anchor.wrapping_sub(big_m), true)
    };
    let den = big_m.wrapping_add(anchor);
    if near_one(e, k) {
        // 0 < num <= 2^47: s 2^t in [1/2, 2) for t = 54 - (bits of num).
        let t = 54_u32.wrapping_sub(64_u32.wrapping_sub(num.leading_zeros()));
        log2_from_ratio(e, k, below, &fixed::ratio::<N>(num << t, den), t)
    } else {
        log2_from_ratio(e, k, below, &fixed::ratio::<N>(num, den), 0)
    }
}

/// Whether `2^e m` with the anchor `k/16` of `m` lies near 1: `e = 0` with
/// `a = 1`, or `e = -1` with `a = 2`, within `2^-5` of 1 either way.
const fn near_one(e: i64, k: u64) -> bool {
    (e == 0 && k == 16) || (e == -1 && k == 32)
}

/// `log2(2^e m)` in `N`-limb fixed point from the anchor `a = k/16` of `m`
/// and `s = |m - a|/(m + a)` at most one unit short, `below` telling whether
/// `m < a`, as `(V, exp, negative)` for [`log2_fixed_value`]. Near 1
/// ([`near_one`]), `s` is given scaled by `2^t` into `[1/2, 2)`; elsewhere
/// unscaled, with `t = 0`.
///
/// - Near 1 the result is `±2 atanh(s)/ln 2` alone, which may be as small as
///   `2^-53`. The scaling of `s` keeps its relative precision.
/// - Otherwise `|log2(x)| >= 2^-5.5`, and the result is formed as an integer
///   and a fraction, `±(I + F)`, scaled into `[1, 4)`. For `s = 0`, the
///   result is `e` exactly.
const fn log2_from_ratio<const N: usize>(
    e: i64,
    k: u64,
    below: bool,
    s: &[u64; N],
    t: u32,
) -> ([u64; N], i32, bool) {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let frac_bits = fixed::frac_bits::<N>() as u32;
    let inv_ln2 = fixed::truncate::<N>(&INV_LN2_FIX);
    if near_one(e, k) {
        let w = fixed::shr(&fixed::mul(s, s), t.wrapping_mul(2));
        let v = fixed::mul(&fixed::mul(s, &atanh_series(&w)), &inv_ln2);
        // 2 atanh(s)/ln 2 = v 2^(1 - t).
        #[allow(clippy::cast_possible_wrap, reason = "t <= 54")]
        let exp = 1_i32.wrapping_sub(t as i32);
        (v, exp, below)
    } else {
        let atanh = fixed::mul(s, &atanh_series(&fixed::mul(s, s)));
        let twice = fixed::add(&atanh, &atanh);
        let ln_a = fixed::truncate::<N>(&LN_ANCHOR_FIX[(k.wrapping_sub(16)) as usize]);
        // ln(m) in [0, ln 2]: below the anchor only for k > 16.
        let ln_m = if below {
            fixed::sub(&ln_a, &twice)
        } else {
            fixed::add(&ln_a, &twice)
        };
        let lg = fixed::mul(&ln_m, &inv_ln2);
        // log2(x) = e + lg = ±(int + part), with part in [0, 1).
        #[allow(clippy::cast_sign_loss, reason = "the sign is tested")]
        let (int, part, negative) = if e >= 0 {
            (e as u64, lg, false)
        } else {
            (
                e.wrapping_neg().wrapping_sub(1) as u64,
                fixed::sub(&fixed::one::<N>(), &lg),
                true,
            )
        };
        // (int + part) 2^-shift in [0, 4), keeping 2^-F relative precision:
        // shift = (bits of int) - 1, at most 10.
        let shift = if int == 0 {
            0
        } else {
            63_u32.wrapping_sub(int.leading_zeros())
        };
        let mut whole = [0; N];
        whole[0] = int;
        let v = fixed::add(
            &fixed::shr(&part, shift),
            &fixed::shl(&whole, frac_bits.wrapping_sub(shift)),
        );
        #[allow(clippy::cast_possible_wrap, reason = "shift <= 10")]
        (v, shift as i32, negative)
    }
}

/// `ln(1 + x)` where the fast path's rounding test failed, for `x` on the
/// general path: from [`ln_1p_fixed`] at 126 fractional bits, or at 382 where
/// those cannot decide.
#[cold]
#[inline(never)]
const fn ln_1p_accurate(x: f64) -> f64 {
    let (bits, decided) = ln_1p_fixed::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the result is within about 2^-116 of a
    // midpoint between two f64 values, relative; the worst cases are far from
    // 2^-368.
    f64::from_bits(ln_1p_fixed::<6>(x).0)
}

/// `ln(1 + x)` in `N`-limb fixed point, for `x` on the general path: the
/// bits of its rounding to `f64`, and whether every value within the error
/// bound rounds the same way. The value is `V ln(2)` from
/// [`log2_1p_fixed_value`]'s `V`, as in [`scaled_fixed`].
const fn ln_1p_fixed<const N: usize>(x: f64) -> (u64, bool) {
    let (value, exp, negative) = log2_1p_fixed_value::<N>(x);
    let value = fixed::mul(&value, &fixed::truncate::<N>(&LN2_FIX));
    round_interval(&value, exp, negative)
}

/// `log2(1 + x)` in `N`-limb fixed point, for `x` on `ln_1p`'s general path,
/// as `(V, exp, negative)` for [`log2_from_ratio`]. Needs `F >= 105`, that is
/// `N >= 2`, or `|x| >= 2^-10` for `N = 1`.
///
/// `1 + x = 2^E m'` with `m'` in `[1, 2)`, in fixed point: `x = M 2^q` and
/// `(1 + x) 2^-s` with `s = max(0, q + 52)` is `2^-s ± M 2^(q - s)`, whose
/// bits lie at or above `2^(-F)` (`q >= -105` for `|x| < 1`, and
/// `q - s = -52` otherwise), except `2^-s` past `s = F`, which is dropped,
/// one unit short at most. Normalizing it to `[1, 2)` is exact: a shift
/// left, or for `x >= 1` with `1 + x >= 2^(s + 1)`, a shift right by one
/// bit, which drops none, as the lowest bit lies at `2^(-min(52, s))`. Then
/// `s = |m' - a|/(m' + a)` by [`fixed::div`], and `log2_from_ratio`'s method:
/// a unit short in `m'` moves `ln(m')` by under one unit, inside the bound.
const fn log2_1p_fixed_value<const N: usize>(x: f64) -> ([u64; N], i32, bool) {
    let frac_bits = fixed::frac_bits::<N>();
    let ux = x.to_bits();
    let big_m = (ux & FRAC) | (1 << 52);
    #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
    let q = (((ux >> 52) & 0x7ff) as i32).wrapping_sub(1075);
    let s = if q.wrapping_add(52) > 0 {
        q.wrapping_add(52)
    } else {
        0
    };
    let mut limbs = [0; N];
    limbs[0] = big_m;
    #[allow(clippy::cast_sign_loss, reason = "q - s + F >= 0")]
    let x_part = fixed::shl(&limbs, q.wrapping_sub(s).wrapping_add(frac_bits) as u32);
    #[allow(clippy::cast_sign_loss, reason = "s >= 0")]
    let one_part = fixed::shr(&fixed::one::<N>(), s as u32);
    let sum = if ux & SIGN != 0 {
        fixed::sub(&one_part, &x_part)
    } else {
        fixed::add(&one_part, &x_part)
    };
    // 1 + x >= 2^-53, so the sum is nonzero.
    #[allow(clippy::cast_possible_truncation, reason = "below 64 N")]
    let h = match fixed::highest_bit(&sum) {
        Some(h) => h as i32,
        None => frac_bits,
    };
    #[allow(clippy::cast_sign_loss, reason = "the sign is tested")]
    let m = if h > frac_bits {
        fixed::shr(&sum, h.wrapping_sub(frac_bits) as u32)
    } else {
        fixed::shl(&sum, frac_bits.wrapping_sub(h) as u32)
    };
    let big_e = s.wrapping_add(h).wrapping_sub(frac_bits) as i64;
    log2_normalized(&m, big_e)
}

/// `log2(2^E m')` for `m'` in `[1, 2)` in `N`-limb fixed point, as
/// `(V, exp, negative)` for [`log2_from_ratio`]: the anchor `a = k/16`
/// nearest `m'`, `s = |m' - a|/(m' + a)` by [`fixed::div`], and, near 1,
/// `|m' - a|` first scaled into `[2, 4)`. A unit short in `m'` moves
/// `ln(m')` by under one unit.
const fn log2_normalized<const N: usize>(m: &[u64; N], big_e: i64) -> ([u64; N], i32, bool) {
    let frac_bits = fixed::frac_bits::<N>();
    // The anchor k/16 nearest m', from its bits 2^-5 and up (bit 62 of the
    // top limb is the units bit), rounded half up.
    let top = N.wrapping_sub(1);
    let k = ((m[top] >> 57).wrapping_add(1)) >> 1;
    let mut anchor = [0; N];
    anchor[top] = k << 58;
    let below = fixed::less(m, &anchor);
    let num = if below {
        fixed::sub(&anchor, m)
    } else {
        fixed::sub(m, &anchor)
    };
    let den = fixed::add(m, &anchor);
    if near_one(big_e, k) {
        // 0 < num <= 2^-5: num 2^t in [2, 4), and s 2^t in [1/2, 2).
        #[allow(clippy::cast_possible_truncation, reason = "below 64 N")]
        let h_num = match fixed::highest_bit(&num) {
            Some(h) => h as i32,
            None => frac_bits,
        };
        #[allow(clippy::cast_sign_loss, reason = "num <= 2^-5")]
        let t = frac_bits.wrapping_add(1).wrapping_sub(h_num) as u32;
        let ratio = fixed::div(&fixed::shl(&num, t), &den);
        log2_from_ratio(big_e, k, below, &ratio, t)
    } else {
        log2_from_ratio(big_e, k, below, &fixed::div(&num, &den), 0)
    }
}

/// The bound of [`ln_1p_fixed_of`]'s error, in units of its value: that of
/// [`log2_fixed_err`] and 4 more for the roundings of `s` and `m'` here.
pub(super) const fn ln_1p_fixed_of_err<const N: usize>() -> u64 {
    log2_fixed_err::<N>().wrapping_add(4)
}

/// `ln(1 + t)` in `N`-limb fixed point for `t = T 2^tau` with `T` in
/// `[1, 2)`, as `(V, exp)`: within [`ln_1p_fixed_of_err`] units of `V`
/// times `2^exp`, with `V` below 4 and at least `ln(1 + 2^-5) > 2^-5.03`,
/// which it nears for `t` just above `2^-5`, where [`log2_normalized`] takes
/// the branch near 1 unscaled.
///
/// - For `t < 2^-5` (`tau <= -6`), `ln(1 + t) = 2 atanh(s)` with
///   `s = t/(2 + t)`, and `s 2^(1 - tau) = T/(1 + t/2)` lies in `[1/2, 2)`:
///   [`log2_from_ratio`]'s branch near 1, which keeps `t`'s relative precision.
///   `1 + t/2` is truncated, by a unit at most, so `s` lies up to 2 units
///   above or one below its value, moving the result by under 3 units.
/// - Otherwise `1 + t`, truncated, normalized to `2^E m'`, and
///   [`log2_normalized`]: `m'` lies up to 2 units short, moving `ln(m')` by
///   under 2 units.
///
/// Then the product with `ln(2)`, as [`ln_1p_fixed`] takes it.
pub(super) const fn ln_1p_fixed_of<const N: usize>(t: &[u64; N], tau: i32) -> ([u64; N], i32) {
    let (value, exp, _) = if tau <= -6 {
        #[allow(clippy::cast_sign_loss, reason = "tau <= -6")]
        let scale = 1_i32.wrapping_sub(tau) as u32;
        let den = fixed::add(&fixed::one::<N>(), &fixed::shr(t, scale));
        log2_from_ratio(0, 16, false, &fixed::div(t, &den), scale)
    } else {
        // 1 + t at 2^E with E = max(0, tau), below 4.
        #[allow(clippy::cast_sign_loss, reason = "the sign is tested")]
        let (sum, big_e) = if tau <= 0 {
            (
                fixed::add(
                    &fixed::one::<N>(),
                    &fixed::shr(t, tau.wrapping_neg() as u32),
                ),
                0_i64,
            )
        } else {
            (
                fixed::add(t, &fixed::shr(&fixed::one::<N>(), tau as u32)),
                tau as i64,
            )
        };
        let top = N.wrapping_sub(1);
        if sum[top] >> 63 != 0 {
            log2_normalized(&fixed::shr(&sum, 1), big_e.wrapping_add(1))
        } else {
            log2_normalized(&sum, big_e)
        }
    };
    let value = fixed::mul(&value, &fixed::truncate::<N>(&LN2_FIX));
    (value, exp)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// The three logarithms, for tests that run on each.
    #[derive(Clone, Copy, Debug)]
    enum Func {
        Log2,
        Ln,
        Log10,
    }

    const FUNCS: [Func; 3] = [Func::Log2, Func::Ln, Func::Log10];

    impl Func {
        fn run(self, x: f64) -> f64 {
            match self {
                Func::Log2 => log2(x),
                Func::Ln => ln(x),
                Func::Log10 => log10(x),
            }
        }

        fn run_const(self, x: f64) -> f64 {
            match self {
                Func::Log2 => log2_const(x),
                Func::Ln => ln_const(x),
                Func::Log10 => log10_const(x),
            }
        }

        fn fixed<const N: usize>(self, e: i64, frac: u64) -> (u64, bool) {
            match self {
                Func::Log2 => log2_fixed::<N>(e, frac),
                Func::Ln => scaled_fixed::<N>(e, frac, &LN2_FIX),
                Func::Log10 => scaled_fixed::<N>(e, frac, &LOG10_2_FIX),
            }
        }

        /// The 382-bit value, as for [`log2_fixed_value`].
        fn fixed_value(self, e: i64, frac: u64) -> ([u64; 6], i32, bool) {
            let (value, exp, negative) = log2_fixed_value::<6>(e, frac);
            let value = match self {
                Func::Log2 => value,
                Func::Ln => fixed::mul(&value, &LN2_FIX),
                Func::Log10 => fixed::mul(&value, &LOG10_2_FIX),
            };
            (value, exp, negative)
        }

        /// The fast path's value on each path this target has: the portable
        /// one, and the one with hardware fused multiply-add where it exists,
        /// whose reduction must give the same indices and `z`.
        fn fast_values(self, e: i64, frac: u64) -> [Option<Fast>; 2] {
            let r = reduce(e, frac);
            let portable = match self {
                Func::Log2 => fast(r),
                Func::Ln => fast_ln(r),
                Func::Log10 => fast_log10(r),
            };
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            let hw = {
                let h = reduce_hw(e, frac);
                assert_eq!(
                    (h.big_e, h.i1, h.i2, h.z.hi.to_bits(), h.z.lo.to_bits()),
                    (r.big_e, r.i1, r.i2, r.z.hi.to_bits(), r.z.lo.to_bits()),
                    "2^{e} (1 + {frac:#x} 2^-52)"
                );
                Some(match self {
                    Func::Log2 => fast_hw(h),
                    Func::Ln => fast_ln_hw(h),
                    Func::Log10 => fast_log10_hw(h),
                })
            };
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
            let hw = None;
            [Some(portable), hw]
        }
    }

    /// `x`'s exponent and fraction bits, or `None` where the result follows
    /// from `x` alone.
    fn parts(x: f64) -> Option<(i64, u64)> {
        decompose(x).ok()
    }

    #[test]
    fn special_values() {
        for f in FUNCS {
            for run in [Func::run as fn(Func, f64) -> f64, Func::run_const] {
                assert_eq!(run(f, 0.0), f64::NEG_INFINITY, "{f:?}");
                assert_eq!(run(f, -0.0), f64::NEG_INFINITY, "{f:?}");
                assert_eq!(run(f, f64::INFINITY), f64::INFINITY, "{f:?}");
                let domain = F64_DOMAIN_NAN.to_bits();
                assert_eq!(run(f, -1.0).to_bits(), domain, "{f:?}");
                assert_eq!(run(f, f64::NEG_INFINITY).to_bits(), domain, "{f:?}");
                assert_eq!(run(f, -f64::from_bits(1)).to_bits(), domain, "{f:?}");
                let nan = f64::from_bits(0xfff0_0000_0000_0001);
                assert_eq!(run(f, nan).to_bits(), 0xfff8_0000_0000_0001, "{f:?}");
                assert_eq!(run(f, 1.0).to_bits(), 0, "{f:?}");
            }
        }
        assert_eq!(ln(core::f64::consts::E), 1.0);
        assert_eq!(ln(2.0), core::f64::consts::LN_2);
        assert_eq!(ln(10.0), core::f64::consts::LN_10);
        assert_eq!(log10(2.0), core::f64::consts::LOG10_2);
        assert_eq!(log2(10.0), core::f64::consts::LOG2_10);
    }

    /// `log2` of every power of 2 and `log10` of every power of 10 an `f64`
    /// holds, exactly; and `ln` of every power of 2 agrees with the 382-bit
    /// fixed-point value, on the fast path and at 126 bits.
    #[test]
    fn exact_results() {
        for n in -1074..=1023 {
            let x = exact_pow2(n);
            assert_eq!(log2(x), f64::from(n), "log2(2^{n})");
            let (e, frac) = parts(x).unwrap_or_else(|| panic!("2^{n}"));
            let want = Func::Ln.fixed::<6>(e, frac).0;
            assert_eq!(ln(x).to_bits(), want, "ln(2^{n})");
            assert_eq!(Func::Ln.fixed::<2>(e, frac), (want, true), "ln(2^{n})");
        }
        let mut x = 1.0;
        for n in 0..=22 {
            assert_eq!(log10(x), f64::from(n), "log10(1e{n})");
            assert_eq!(log10_const(x), f64::from(n), "log10(1e{n})");
            let (e, frac) = parts(x).unwrap_or_else(|| panic!("1e{n}"));
            assert_eq!(
                Func::Log10.fixed::<2>(e, frac),
                (f64::from(n).to_bits(), true)
            );
            x *= 10.0;
        }
    }

    /// Just above and below 1, where the result is tiny and the fast path
    /// works relative to it.
    #[test]
    fn near_one() {
        let up = 1.0 + f64::EPSILON;
        let down = 1.0 - f64::EPSILON / 2.0;
        // log_b(1 + 2^-52) = 2^-52/ln(b) (1 - 2^-53 + ...).
        for (f, scale) in [
            (Func::Log2, core::f64::consts::LOG2_E),
            (Func::Ln, 1.0),
            (Func::Log10, core::f64::consts::LOG10_E),
        ] {
            let want_up = f64::EPSILON * scale;
            let got = f.run(up);
            assert!((got - want_up).abs() <= want_up * 1e-15, "{f:?} {got:e}");
            let got = f.run(down);
            assert!(got < 0.0 && got > -want_up, "{f:?} {got:e}");
        }
    }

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
            let mut seed = 0x0fed_cba9_8765_4321;
            let count = if cfg!(miri) { 20 } else { 20_000 };
            let mut undecided = 0;
            let (mut decided1, mut undecided1) = (0, 0);
            for i in 0..count {
                let r = next(&mut seed);
                let x = match i % 3 {
                    // Any positive finite value, subnormals included.
                    0 => f64::from_bits(r % 0x7ff0_0000_0000_0000),
                    // Near 1, on either side.
                    1 => f64::from_bits(ONE - (1 << 40) + (r >> 23)),
                    // Near a power of two other than 1.
                    _ => f64::from_bits(((r >> 60) << 56) + ONE - (1 << 20) + (r >> 43)),
                };
                let Some((e, frac)) = parts(x) else {
                    continue;
                };
                if e == 0 && frac == 0 {
                    continue;
                }
                let (bits6, _) = f.fixed::<6>(e, frac);
                let (bits2, decided2) = f.fixed::<2>(e, frac);
                if decided2 {
                    assert_eq!(bits2, bits6, "{f:?} {x:e}");
                } else {
                    undecided += 1;
                }
                for fast in f.fast_values(e, frac).into_iter().flatten() {
                    if let Some(y) = f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
                        assert_eq!(y.to_bits(), bits6, "{f:?} {x:e}");
                    }
                }
                let (bits1, decided1_here) = f.fixed::<1>(e, frac);
                if decided1_here {
                    assert_eq!(bits1, bits6, "{f:?} {x:e}");
                    decided1 += 1;
                } else {
                    undecided1 += 1;
                }
            }
            assert!(undecided == 0, "{f:?} {undecided}");
            assert!(
                cfg!(miri) || (decided1 > 0 && undecided1 > 0),
                "{f:?} {decided1} {undecided1}"
            );
        }
    }

    /// `log_b(x)` for `x = 2^e (1 + frac 2^-52)` as a double-double within
    /// about `2^-106` relative, from the 382-bit fixed-point value.
    fn reference(f: Func, e: i64, frac: u64) -> (f64, f64) {
        let (value, exp, negative) = f.fixed_value(e, frac);
        let hi = f64::from_bits(fixed::round_f64(&value, exp).0);
        let hi_fixed = fixed::from_f64::<6>(hi, exp);
        let (rest, below) = if fixed::less(&value, &hi_fixed) {
            (fixed::sub(&hi_fixed, &value), true)
        } else {
            (fixed::sub(&value, &hi_fixed), false)
        };
        let lo = f64::from_bits(fixed::round_f64(&rest, exp).0);
        let lo = if below { -lo } else { lo };
        if negative { (-hi, -lo) } else { (hi, lo) }
    }

    /// The fast path's double-double, on each path, is within the bound it
    /// hands the rounding test, with the test's own margin, measured against
    /// the fixed-point value: on both sides of every edge between the first
    /// reduction's cells, at several exponents (`x` near 1 among them, and
    /// near 4, where the fixed-point path changes method), next to 1, next to
    /// every product of table factors, and at random.
    #[test]
    fn fast_path_within_its_bound() {
        let check = |e: i64, frac: u64| {
            if e == 0 && frac == 0 {
                return;
            }
            for f in FUNCS {
                if matches!(f, Func::Log2) && frac == 0 {
                    // log2(2^e) = e exactly: the reference needs a nonzero
                    // fraction to round.
                    continue;
                }
                let (hi, lo) = reference(f, e, frac);
                for Fast {
                    hi: v_hi,
                    lo: v_lo,
                    err,
                } in f.fast_values(e, frac).into_iter().flatten()
                {
                    // v_hi and hi are within a factor 1 + 2^-12 of each
                    // other, so their difference is exact (Sterbenz), and
                    // adding v_lo rounds relative to the small result.
                    let error = (((v_hi - hi) + v_lo) - lo).abs();
                    let margin = exact_pow2(-53) * (v_lo.abs() + err);
                    assert!(
                        error + margin <= err,
                        "{f:?} 2^{e} (1 + {frac:#x} 2^-52): error {error:e}, bound {err:e}"
                    );
                }
            }
        };
        let (cells, near_one, random) = if cfg!(miri) {
            (16, 4, 4)
        } else {
            (1, 1000, 20_000)
        };
        for i in (1..=64_u64).step_by(cells) {
            // The edge between cells i - 1 and i of round(64 (m - 1)).
            let edge = (2 * i - 1) << 45;
            for d in [0, 1, 2, 1 << 20, 1 << 40] {
                for e in [0, -1, 1, 2, -2, 9, -300, 1000] {
                    check(e, edge + d);
                    check(e, edge - 1 - d);
                }
            }
        }
        for j in 1..=near_one {
            check(0, j);
            check(0, j << 30);
            check(-1, FRAC + 1 - j);
            check(-1, FRAC + 1 - (j << 30));
        }
        for e in [1, -1, 2, -2, 1023, -1022, -1074] {
            check(e, 0);
        }
        // m next to 1/(R1 R2), where |z| is tiny and the tables' error,
        // relative to the result, dominates; with large e, where it is
        // smallest relative to the result.
        let pairs = if cfg!(miri) { 29 } else { 1 };
        for (r1, _, _) in T1.iter().step_by(pairs) {
            for (r2, _, _) in T2.iter().step_by(pairs) {
                let m = 1.0 / (r1 * r2);
                if (1.0..2.0).contains(&m) {
                    for e in [0, -1, 3, -400, 1000] {
                        let frac = m.to_bits() & FRAC;
                        check(e, frac);
                        check(e, frac + 1);
                        check(e, frac.wrapping_sub(1) & FRAC);
                    }
                }
            }
        }
        let mut seed = 0x5a5a_1234_9876_fedc;
        for _ in 0..random {
            let r = next(&mut seed);
            check((r >> 53) as i64 % 2098 - 1074, r & FRAC);
        }
    }
    #[test]
    fn ln_1p_special_values() {
        for run in [ln_1p as fn(f64) -> f64, ln_1p_const] {
            assert_eq!(run(0.0).to_bits(), 0);
            assert_eq!(run(-0.0).to_bits(), SIGN);
            assert_eq!(run(-1.0), f64::NEG_INFINITY);
            assert_eq!(run(f64::INFINITY), f64::INFINITY);
            let domain = F64_DOMAIN_NAN.to_bits();
            assert_eq!(run(f64::NEG_INFINITY).to_bits(), domain);
            assert_eq!(run(-1.0 - f64::EPSILON).to_bits(), domain);
            assert_eq!(run(-f64::MAX).to_bits(), domain);
            let nan = f64::from_bits(0xfff0_0000_0000_0001);
            assert_eq!(run(nan).to_bits(), 0xfff8_0000_0000_0001);
            // Just above -1, -ln(2^53) = -53 ln(2), correctly rounded.
            let near = Func::Ln.fixed::<6>(-53, 0).0;
            assert_eq!(run(-1.0 + f64::EPSILON / 2.0).to_bits(), near);
            assert_eq!(run(1.0), core::f64::consts::LN_2);
            assert_eq!(run(f64::MAX), ln(f64::MAX));
            // x itself below 2^-53.
            for x in [
                f64::from_bits(1),
                f64::MIN_POSITIVE,
                exact_pow2(-54),
                exact_pow2(-53) * 0.999,
            ] {
                assert_eq!(run(x), x, "{x:e}");
                assert_eq!(run(-x), -x, "{x:e}");
            }
        }
    }

    /// `ln_1p`'s fast-path value on each path this target has.
    fn ln_1p_fast_values(x: f64) -> [Option<Fast>; 2] {
        let small = x.to_bits() & !SIGN < LN_1P_SMALL;
        let portable = fast_ln(if small { ln_1p_small(x) } else { reduce_1p(x) });
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(fast_ln_hw(if small {
            ln_1p_small(x)
        } else {
            reduce_1p_hw(x)
        }));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// Inputs for `ln_1p`'s tests: near 0, on either side of `2^-13`; near
    /// -1; next to `2^n - 1`, where `1 + x` changes binade; with `1 + x`
    /// next to an edge between the first reduction's cells; large; and at
    /// random over the general path.
    fn ln_1p_inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let u = (r >> 11) as f64 * exact_pow2(-53);
            let sign = if r & 1 == 0 { 1.0 } else { -1.0 };
            let x = match i % 7 {
                0 => sign * exact_pow2(-53 + (r >> 58) as i32 % 53) * (1.0 + u),
                1 => sign * exact_pow2(-13) * (1.0 + (u - 0.5) * exact_pow2(-30)),
                2 => -1.0 + exact_pow2(-53 + (r >> 58) as i32 % 53) * (1.0 + u),
                3 => {
                    let n = (r >> 40) as i32 % 1023 + 1;
                    let b = (exact_pow2(n) - 1.0).to_bits();
                    let d = (r >> 20) % 5;
                    f64::from_bits(b.wrapping_add(d).wrapping_sub(2))
                }
                4 => {
                    // 1 + x = 2^e (1 + (2j - 1)/128 + tiny).
                    let j = (r >> 40) % 64 + 1;
                    let e = (r >> 30) as i32 % 40 - 20;
                    let m = 1.0 + (2 * j - 1) as f64 / 128.0 + (u - 0.5) * exact_pow2(-40);
                    exact_pow2(e) * m - 1.0
                }
                5 => f64::from_bits((r >> 1) % 0x7ff0_0000_0000_0000),
                _ => -1.0 + u * 4.0,
            };
            if ln_1p_general(x) { x } else { u - 0.5 }
        })
    }

    /// Wherever `ln_1p`'s fast path decides, it agrees with the fixed-point
    /// path; wherever the 126-bit fixed point decides, it agrees with the
    /// 382-bit one; and so does the 62-bit one, where it applies and
    /// decides.
    #[test]
    fn ln_1p_paths_agree() {
        let count = if cfg!(miri) { 21 } else { 70_000 };
        let (mut undecided, mut decided1, mut undecided1) = (0, 0, 0);
        for x in ln_1p_inputs(count, 0x1357_9bdf_2468_ace0) {
            let (bits6, _) = ln_1p_fixed::<6>(x);
            let (bits2, decided2) = ln_1p_fixed::<2>(x);
            if decided2 {
                assert_eq!(bits2, bits6, "{x:e}");
            } else {
                undecided += 1;
            }
            for fast in ln_1p_fast_values(x).into_iter().flatten() {
                if let Some(y) = f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
                    assert_eq!(y.to_bits(), bits6, "{x:e}");
                }
            }
            if x.abs() >= exact_pow2(-10) {
                let (bits1, decided1_here) = ln_1p_fixed::<1>(x);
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

    /// `ln_1p`'s fast-path double-double, on each path, is within the bound
    /// it hands the rounding test, with the test's own margin, measured
    /// against the 382-bit fixed-point value.
    #[test]
    fn ln_1p_fast_path_within_its_bound() {
        let count = if cfg!(miri) { 21 } else { 200_000 };
        for x in ln_1p_inputs(count, 0x7968_5a4b_3c2d_1e0f) {
            let (value, exp, negative) = log2_1p_fixed_value::<6>(x);
            let value = fixed::mul(&value, &LN2_FIX);
            let hi = f64::from_bits(fixed::round_f64(&value, exp).0);
            let hi_fixed = fixed::from_f64::<6>(hi, exp);
            let (rest, below) = if fixed::less(&value, &hi_fixed) {
                (fixed::sub(&hi_fixed, &value), true)
            } else {
                (fixed::sub(&value, &hi_fixed), false)
            };
            let lo = f64::from_bits(fixed::round_f64(&rest, exp).0);
            let lo = if below { -lo } else { lo };
            let (hi, lo) = if negative { (-hi, -lo) } else { (hi, lo) };
            for Fast {
                hi: v_hi,
                lo: v_lo,
                err,
            } in ln_1p_fast_values(x).into_iter().flatten()
            {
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
