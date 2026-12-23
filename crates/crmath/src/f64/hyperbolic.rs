//! Hyperbolic functions: `sinh`, `cosh` and `tanh`.
//!
//! Both reduce `|x| = k C + z` with `C = ln(2)/4096` and `|z| <= C/2`, as
//! [`exp_m1`](super::exp_m1) does, with `z` a double-double, and use the
//! addition formulas
//!
//! ```text
//! sinh(|x|) = sinh(k C) cosh(z) + cosh(k C) sinh(z)
//! cosh(|x|) = cosh(k C) cosh(z) + sinh(k C) sinh(z)
//! ```
//!
//! with `2 sinh(k C) = 2^(k/4096) - 2^(-k/4096)` and `2 cosh(k C)` likewise,
//! from `exp`'s two tables of `2^(i/64)` and `2^(i/4096)` in double-double,
//! and Taylor polynomials for `sinh(z)` and `cosh(z)`. Where `sinh(z) < 0`
//! the two terms of `sinh` cancel, by at most a factor of 3 (at `k = 1`), and
//! nowhere else. Where the rounding test fails, the accurate path computes
//! `sinh` from its series below `1/4`, and otherwise both functions from `e^|x|`
//! and `e^-|x|` in fixed point. `tanh` is the quotient of the two, on both
//! paths. See `docs/functions/f64-sinh-cosh-tanh.md`.

use super::exp::{SHIFT, exp_fixed_value, pow2, round_interval};
use super::tables::exp::{LN2_4096_HI, LN2_4096_LO, SCALE_E};
use super::tables::exp2::{T0, T1};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction bits of a binary64.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The bits of `2^-26`. Below it in magnitude, `sinh(x)` rounds to `x` and
/// `cosh(x)` to 1: `sinh(x) - x` lies under `2^-54.58 |x|`, less than half
/// the spacing of `f64` values on either side of `x`, and `cosh(x) - 1`
/// under `2^-53`, half the spacing above 1.
const TINY: u64 = 0x3e50_0000_0000_0000;

/// The bits of 710.475860073944 (`0x1.633ce8fb9f87ep+9`), the least `f64`
/// from which `sinh` and `cosh` round to infinity: both are at least
/// `2^1024 (1 - 2^-54)` there, and below `2^1024 (1 - 2^-43.5)` at the `f64`
/// before it.
const OVERFLOW: u64 = 0x4086_33ce_8fb9_f87e;

/// Below it, `1/4`, the accurate path computes `sinh` from its series.
const SERIES: u64 = 0x3fd0_0000_0000_0000;

/// The fast path's error bound relative to `|hi|`: `2^-73`, above the
/// `2^-75.3` of the error analysis for `sinh` and `cosh`, where the
/// reduction's error and the roundings in [`combine`] are the largest
/// shares, and the `2^-74.7` for `tanh`'s quotient. See
/// `docs/functions/f64-sinh-cosh-tanh.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 73) << 52);

/// The bits of `2^-27`. Below it in magnitude, `tanh(x)` rounds to `x`:
/// `x - tanh(x) < x^3/3` lies under `2^-55.58 |x|`, less than half the
/// spacing of `f64` values below `x`, even where `x` is a power of 2.
const TANH_TINY: u64 = 0x3e40_0000_0000_0000;

/// The bits of 19.061547465398498 (`0x1.30fc1931f09cap+4`), the least `f64`
/// from which `tanh` rounds to 1: there `1 - tanh(x)` falls below `2^-54`,
/// half the spacing of `f64` values below 1, and at the `f64` before it
/// lies above.
const TANH_ONE: u64 = 0x4033_0fc1_931f_09ca;

/// `1/24`, `1/6` and `1/120`, the Taylor coefficients of `cosh(z) - 1` and
/// `sinh(z) - z` after `z^2/2` and `z`, rounded to nearest.
const C4: f64 = 1.0 / 24.0;
const S3: f64 = 1.0 / 6.0;
const S5: f64 = 1.0 / 120.0;

/// Returns the hyperbolic sine of `x`, correctly rounded.
///
/// Replaces [`f64::sinh`](https://doc.rust-lang.org/std/primitive.f64.html#method.sinh).
/// [`sinh_const`] is the same function as a `const fn`, with the same result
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
/// | `\|x\| >= 710.475860073944` | `±inf` (overflow) |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// `|x| = k ln(2)/4096 + z` with `|z| <= ln(2)/8192`, and
/// `sinh(|x|) = sinh(k C) cosh(z) + cosh(k C) sinh(z)` with the two
/// exponentials of `k C` from two 64-entry tables in double-double and short
/// polynomials in `z`. If the rounding test fails (about one input in 2^19),
/// `sinh(x)` is computed in 126-bit fixed point from the exact input, and in
/// 382-bit fixed point where that cannot decide. On AArch64 the fast path
/// uses the hardware's fused multiply-add; elsewhere, and in [`sinh_const`],
/// only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn sinh(x: f64) -> f64 {
    hw_or_portable!(hyperbolic_hw::<false>(x), sinh_const(x))
}

/// Returns the hyperbolic sine of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`sinh`], with the same result for every input, on
/// the portable path.
#[must_use]
#[inline]
pub const fn sinh_const(x: f64) -> f64 {
    hyperbolic_portable::<false>(x)
}

/// Returns the hyperbolic cosine of `x`, correctly rounded.
///
/// Replaces [`f64::cosh`](https://doc.rust-lang.org/std/primitive.f64.html#method.cosh).
/// [`cosh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | `±inf` | `+inf` |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-26` | `1` |
/// | `\|x\| >= 710.475860073944` | `+inf` (overflow) |
///
/// The function is even, and exact only at 0.
///
/// # Method
///
/// As [`sinh`], with `cosh(|x|) = cosh(k C) cosh(z) + sinh(k C) sinh(z)`,
/// whose terms never cancel. If the rounding test fails (about one input in
/// 2^19), `cosh(x)` is computed in fixed point from the exact input.
#[must_use]
#[inline]
pub fn cosh(x: f64) -> f64 {
    hw_or_portable!(hyperbolic_hw::<true>(x), cosh_const(x))
}

/// Returns the hyperbolic cosine of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`cosh`], with the same result for every input, on
/// the portable path.
#[must_use]
#[inline]
pub const fn cosh_const(x: f64) -> f64 {
    hyperbolic_portable::<true>(x)
}

/// Returns the hyperbolic tangent of `x`, correctly rounded.
///
/// Replaces [`f64::tanh`](https://doc.rust-lang.org/std/primitive.f64.html#method.tanh).
/// [`tanh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±inf` | `±1` |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-27` | `x` |
/// | `\|x\| >= 19.061547465398498` | `±1` |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// The quotient of [`sinh`]'s and [`cosh`]'s fast values, which share the
/// reduction, the tables and the polynomials in `z`, in double-double. If the
/// rounding test fails (about one input in 2^19), the quotient of the two
/// functions' accurate values is taken in 126-bit fixed point from the exact
/// input, and in 382-bit fixed point where that cannot decide.
#[must_use]
#[inline]
pub fn tanh(x: f64) -> f64 {
    hw_or_portable!(tanh_hw(x), tanh_const(x))
}

/// Returns the hyperbolic tangent of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`tanh`], with the same result for every input, on
/// the portable path.
#[must_use]
#[inline]
pub const fn tanh_const(x: f64) -> f64 {
    tanh_portable(x)
}

/// Whether `|x|` (bits `ax`) needs [`special`]: below [`TINY`], or from
/// [`OVERFLOW`] up (infinities and NaNs among them). One comparison.
#[inline(always)]
const fn is_special(ax: u64) -> bool {
    ax.wrapping_sub(TINY) >= OVERFLOW.wrapping_sub(TINY)
}

/// `cosh(x)` (`COSH`) or `sinh(x)` in binary64 and integer arithmetic.
#[inline(always)]
const fn hyperbolic_portable<const COSH: bool>(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if is_special(ax) {
        return special(x, COSH);
    }
    let (s, e) = value_portable::<COSH>(f64::from_bits(ax));
    finish(s, e, x, COSH)
}

/// Whether `|x|` (bits `ax`) needs [`tanh_special`]: below [`TANH_TINY`],
/// or from [`TANH_ONE`] up (infinities and NaNs among them).
#[inline(always)]
const fn is_tanh_special(ax: u64) -> bool {
    ax.wrapping_sub(TANH_TINY) >= TANH_ONE.wrapping_sub(TANH_TINY)
}

/// `tanh(x)` in binary64 and integer arithmetic.
#[inline(always)]
const fn tanh_portable(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if is_tanh_special(ax) {
        return tanh_special(x);
    }
    tanh_finish(tanh_value(f64::from_bits(ax)), x)
}

/// `tanh(|x|)` for `|x|` on its general path, as an unnormalized
/// double-double: `S/C` for [`combine`]'s `S = A cosh(z) + B sinh(z)` and
/// `C = B cosh(z) + A sinh(z)`, as `2^(e - 1)` cancels. The quotient is
/// `q = RN(S.hi/C.hi)` and `(S - q C)/C`, whose remainder `S.hi - q C.hi`
/// is exact by an exact product and Sterbenz's lemma, with the reciprocal of
/// `C` formed beside the first division. `C.lo` must enter that reciprocal:
/// for small `|x|`, `C = 2 + 2 (cosh(z) - 1)` keeps the second term whole in
/// its low part, up to `2^-33.6 C`.
#[inline(always)]
const fn tanh_value(ax: f64) -> Dd {
    let (a, b, zh, zl, _) = reduced(ax);
    let num = combine(a, b, zh, zl);
    let den = combine(b, a, zh, zl);
    let qh = num.hi / den.hi;
    let rd = 1.0 / (den.hi + den.lo);
    let p = dd::two_prod(qh, den.hi);
    let r = (num.hi - p.hi) - p.lo;
    Dd {
        hi: qh,
        lo: ((r + num.lo) - qh * den.lo) * rd,
    }
}

with_hw! {
    /// [`hyperbolic_portable`] with hardware fused multiply-add in the
    /// reduction, the tables' products, the polynomials and the exact
    /// product; see `docs/functions/f64-sinh-cosh-tanh.md`.
    #[inline(always)]
    fn hyperbolic_hw<const COSH: bool>(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if is_special(ax) {
            return special(x, COSH);
        }
        let (s, e) = value_hw::<COSH>(f64::from_bits(ax));
        finish(s, e, x, COSH)
    }

    /// [`value_portable`] with fused multiply-add. `k` may be one away from
    /// the portable path's where `|x| 4096/ln(2)` lies within `2^-30` of a
    /// half-integer, inside the polynomials' range either way; `z` is the
    /// same double-double up to the product `k C_LO`, which is exact here.
    /// The tables' products are left unnormalized as `p + t_lo`, as in
    /// `exp`.
    #[inline(always)]
    fn value_hw<const COSH: bool>(ax: f64) -> (Dd, i64) {
        let (a, b, zh, zl, e) = reduced_hw(ax);
        let s = if COSH {
            combine_hw(b, a, zh, zl)
        } else {
            combine_hw(a, b, zh, zl)
        };
        (s, e)
    }

    /// [`reduced`] with fused multiply-add.
    #[inline(always)]
    fn reduced_hw(ax: f64) -> (Dd, Dd, f64, f64, i64) {
        use crate::common::hw::fma;
        let shifted = fma(ax, SCALE_E, SHIFT);
        let kd = shifted - SHIFT;
        let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        let dx = fma(-kd, LN2_4096_HI, ax);
        let c_hi = kd * LN2_4096_LO;
        let c_lo = fma(kd, LN2_4096_LO, -c_hi);
        let z = dd::two_sum(dx, -c_hi);
        let zl = z.lo - c_lo;
        let plus = table_hw(k);
        let minus = table_hw(k.wrapping_neg());
        let (e, scale) = exponents(k);
        let minus = Dd {
            hi: minus.hi * scale,
            lo: minus.lo * scale,
        };
        let (a, b) = sum_difference(plus, minus);
        (a, b, z.hi, zl, e)
    }

    /// [`tanh_portable`] with fused multiply-add.
    #[inline(always)]
    fn tanh_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if is_tanh_special(ax) {
            return tanh_special(x);
        }
        tanh_finish(tanh_value_hw(f64::from_bits(ax)), x)
    }

    /// [`tanh_value`] with fused multiply-add, which forms the remainder
    /// `S.hi - q C.hi` exactly in one instruction.
    #[inline(always)]
    fn tanh_value_hw(ax: f64) -> Dd {
        use crate::common::hw::fma;
        let (a, b, zh, zl, _) = reduced_hw(ax);
        let num = combine_hw(a, b, zh, zl);
        let den = combine_hw(b, a, zh, zl);
        let qh = num.hi / den.hi;
        let rd = 1.0 / (den.hi + den.lo);
        let r = fma(-qh, den.hi, num.hi);
        Dd {
            hi: qh,
            lo: fma(-qh, den.lo, r + num.lo) * rd,
        }
    }

    /// `2^(k/4096) 2^-e` for `e = k >> 12`: the tables' product as
    /// `p + t_lo`, `p = RN(T0.hi T1.hi)` and `t_lo` its exact error plus the
    /// cross terms, within the same `7 * 2^-106` as [`dd::mul`].
    #[inline(always)]
    fn table_hw(k: i64) -> Dd {
        use crate::common::hw::fma;
        let (a_hi, a_lo) = T0[((k >> 6) & 63) as usize];
        let (b_hi, b_lo) = T1[(k & 63) as usize];
        let p = a_hi * b_hi;
        Dd {
            hi: p,
            lo: fma(a_hi, b_hi, -p) + fma(a_hi, b_lo, a_lo * b_hi),
        }
    }

    /// [`combine`] with fused multiply-add for the exact product and the
    /// polynomials.
    #[inline(always)]
    fn combine_hw(u: Dd, v: Dd, zh: f64, zl: f64) -> Dd {
        use crate::common::hw::fma;
        let z2 = zh * zh;
        let c = z2 * fma(z2, C4, 0.5);
        let s = fma(zh * z2, fma(z2, S5, S3), zl);
        let p_hi = v.hi * zh;
        let p_lo = fma(v.hi, zh, -p_hi);
        let h = dd::fast_two_sum(u.hi, p_hi);
        let lo = h.lo + (p_lo + fma(u.hi + u.lo, c, fma(v.hi, s, fma(v.lo, zh, u.lo))));
        Dd { hi: h.hi, lo }
    }
}

/// For `|x|` on the general path, `S` and `e` with `cosh(|x|)` (`COSH`) or
/// `sinh(|x|)` close to `S 2^(e - 1)`, `S` an unnormalized double-double:
///
/// 1. `k`, the integer nearest `RN(|x| 4096/ln(2))`, and `dx = |x| - k C_HI`,
///    both exact as in `exp`'s reduction, then `z = dx - RN(k C_LO)` exactly,
///    as a double-double by TwoSum, with `|z.hi| < 2^-13.5`.
/// 2. `2^(k/4096) = 2^e t+` and `2^(-k/4096) = 2^e' t-` from the tables, with
///    `e = k >> 12` and `e' = -k >> 12`, and `t-` scaled by `2^(e' - e)`.
/// 3. `A = t+ - t-` and `B = t+ + t-`, so that `2 sinh(k C) = 2^e A` and
///    `2 cosh(k C) = 2^e B`; then `A cosh(z) + B sinh(z)` for `sinh`, and
///    `B cosh(z) + A sinh(z)` for `cosh`, by [`combine`].
#[inline(always)]
const fn value_portable<const COSH: bool>(ax: f64) -> (Dd, i64) {
    let (a, b, zh, zl, e) = reduced(ax);
    let s = if COSH {
        combine(b, a, zh, zl)
    } else {
        combine(a, b, zh, zl)
    };
    (s, e)
}

/// Steps 1 and 2 of [`value_portable`] and its `A` and `B`, as
/// `(A, B, z.hi, z.lo, e)`.
#[inline(always)]
const fn reduced(ax: f64) -> (Dd, Dd, f64, f64, i64) {
    let shifted = ax * SCALE_E + SHIFT;
    let kd = shifted - SHIFT;
    #[allow(clippy::cast_possible_wrap, reason = "the bits of k + SHIFT")]
    let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
    let dx = ax - kd * LN2_4096_HI;
    let z = dd::two_sum(dx, -(kd * LN2_4096_LO));
    let plus = table(k);
    let minus = table(k.wrapping_neg());
    let (e, scale) = exponents(k);
    let minus = Dd {
        hi: minus.hi * scale,
        lo: minus.lo * scale,
    };
    let (a, b) = sum_difference(plus, minus);
    (a, b, z.hi, z.lo, e)
}

/// `2^(k/4096) 2^-e` for `e = k >> 12`, as `T0[i0] T1[i1]` in double-double
/// with `k = 4096 e + 64 i0 + i1`, within `2^-102.8` relative.
#[inline(always)]
const fn table(k: i64) -> Dd {
    #[allow(clippy::cast_sign_loss, reason = "masked to 0..64")]
    let (i0, i1) = (((k >> 6) & 63) as usize, (k & 63) as usize);
    dd::mul(Dd::from_pair(T0[i0]), Dd::from_pair(T1[i1]))
}

/// `e = k >> 12` and `2^(e' - e)` with `e' = -k >> 12`, the scale of `t-`
/// against `t+`. Below `2^-128` it stands in for any smaller power, as
/// `2^-128 t-` is far below the precision of `t+ >= 1`.
#[inline(always)]
const fn exponents(k: i64) -> (i64, f64) {
    let e = k >> 12;
    let d = (k.wrapping_neg() >> 12).wrapping_sub(e);
    (e, pow2(if d < -128 { -128 } else { d }))
}

/// `A = t+ - t-` and `B = t+ + t-` as unnormalized double-doubles, the high
/// parts by Fast2Sum (`t+.hi >= t-.hi`: equal for `k = 0`, and otherwise
/// `2^(k/4096) > 2^(-k/4096)` by a ratio far above the tables' errors) and
/// the low parts summed with two roundings.
#[inline(always)]
const fn sum_difference(plus: Dd, minus: Dd) -> (Dd, Dd) {
    let a = dd::fast_two_sum(plus.hi, -minus.hi);
    let b = dd::fast_two_sum(plus.hi, minus.hi);
    (
        Dd {
            hi: a.hi,
            lo: a.lo + (plus.lo - minus.lo),
        },
        Dd {
            hi: b.hi,
            lo: b.lo + (plus.lo + minus.lo),
        },
    )
}

/// `u cosh(z) + v sinh(z)` for `z = zh + zl`, `|zh| < 2^-13.5`, as an
/// unnormalized double-double: `u.hi + v.hi zh` by an exact product and a
/// Fast2Sum, then the small
/// terms `u (cosh(zh) - 1)`, `v.hi (sinh(zh) - zh + zl)`, `v.lo zh` and
/// `u.lo` in binary64. `u` may be [`sum_difference`]'s `A`, whose low part
/// reaches `2^-41 |A.hi|`, so its whole value multiplies `cosh(zh) - 1`. Left
/// out: `u zl zh`, `v.hi zl zh^2/2` and `v.lo (sinh(z) - zh)`, each under
/// `2^-90` of `|u| + |v zh|`.
///
/// The Fast2Sum is exact, as `u.hi = 0` or `|u.hi| > |v.hi zh|`. For `cosh`,
/// `u = B > 1` and `|v| = |A| < 2`. For `sinh`, `u = A` and `v = B`: for
/// `k = 0`, `A = 0`; for `k >= 1` and `e = 0`, `A >= 2 sinh(C) > 2C` while
/// `B <= 2 cosh(ln 2) = 2.5` and `|zh| <= (1/2 + 2^-29) C`; for `e >= 1`,
/// `A > 3/4`.
#[inline(always)]
const fn combine(u: Dd, v: Dd, zh: f64, zl: f64) -> Dd {
    let z2 = zh * zh;
    let c = z2 * (0.5 + z2 * C4);
    let s = zh * z2 * (S3 + z2 * S5) + zl;
    let p = dd::two_prod(v.hi, zh);
    let h = dd::fast_two_sum(u.hi, p.hi);
    let lo = h.lo + (p.lo + (u.lo + ((u.hi + u.lo) * c + (v.hi * s + v.lo * zh))));
    Dd { hi: h.hi, lo }
}

/// The result from the fast path's `S` and `e`, `S 2^(e - 1)` with the sign
/// of `x` for `sinh`, if the rounding test passes, and the accurate path's
/// otherwise.
///
/// The results lie between `2^-26` and `2^1024`, normal, so scaling the
/// rounded `S` by `2^(e - 1)` is exact; it adds `e - 1` to the exponent
/// field, as `e` may reach 1025 just below [`OVERFLOW`], where `2^(e - 1)`
/// is not a binary64 number.
#[inline(always)]
const fn finish(s: Dd, e: i64, x: f64, cosh: bool) -> f64 {
    match f64_if_unambiguous(s.hi, s.lo, ERR_REL * s.hi.abs()) {
        Some(rounded) => {
            #[allow(clippy::cast_sign_loss, reason = "two's complement on purpose")]
            let scale = (e.wrapping_sub(1) as u64) << 52;
            let sign = if cosh { 0 } else { x.to_bits() & SIGN };
            f64::from_bits(rounded.to_bits().wrapping_add(scale) | sign)
        }
        None => accurate(x, cosh),
    }
}

/// `tanh(x)` from the fast path's quotient `q`, with the sign of `x`, if the
/// rounding test passes, and the accurate path's otherwise.
#[inline(always)]
const fn tanh_finish(q: Dd, x: f64) -> f64 {
    match f64_if_unambiguous(q.hi, q.lo, ERR_REL * q.hi) {
        Some(rounded) => f64::from_bits(rounded.to_bits() | (x.to_bits() & SIGN)),
        None => tanh_accurate(x),
    }
}

/// `tanh(x)` for `x` off the general path: [`TANH_TINY`], [`TANH_ONE`],
/// infinities and NaNs.
#[cold]
#[inline(never)]
const fn tanh_special(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax > INF {
        quiet_f64(x)
    } else if ax < TANH_TINY {
        x
    } else {
        f64::from_bits(1.0_f64.to_bits() | (x.to_bits() & SIGN))
    }
}

/// `tanh(x)` where the fast path's rounding test failed: from
/// [`tanh_fixed_value`] at 126 fractional bits, or at 382 where those cannot
/// decide.
#[cold]
#[inline(never)]
const fn tanh_accurate(x: f64) -> f64 {
    let (bits, decided) = tanh_fixed_value::<2>(x);
    if decided {
        return f64::from_bits(bits);
    }
    f64::from_bits(tanh_fixed_value::<6>(x).0)
}

/// `tanh(x)` in `N`-limb fixed point, for `x` on its general path: the bits
/// of its rounding to `f64`, and whether every value within the error bound
/// rounds the same way.
const fn tanh_fixed_value<const N: usize>(x: f64) -> (u64, bool) {
    let (value, big_k, err) = tanh_fixed_parts::<N>(x);
    let (bits, decided) = round_interval(&value, big_k, err);
    (bits | (x.to_bits() & SIGN), decided)
}

/// `tanh(|x|)` in `N`-limb fixed point, for `x` on its general path, as
/// `(V, K, err)`: the value lies between `V 2^K` and `(V + err units) 2^K`.
///
/// [`fixed_parts`] gives `sinh(|x|)` within `[N, N + n]` units at `2^K`
/// and `cosh(|x|)` within `[D, D + d]` at `2^K'`, so `tanh(|x|)` lies
/// between `N/(D + d)` and `(N + n)/D` at `2^(K - K')`. [`fixed::div`]
/// truncates, by at most one unit, so `V` is the first quotient and the
/// second, one unit up, closes the interval. Both quotients lie in
/// `[0.24, 1.02)`, as [`fixed::div`] needs: from the exponentials, at the same
/// scale, they are `tanh(|x|) >= tanh(1/4)`, and below 1/4 `M E` in
/// `[1, 2.04)` meets `W + P` in `[2, 2.07)`. As `D >= 1` and `N/D < 1.02`,
/// the interval is under `n + 1.02 d + 2` units wide, far below `2^64`.
const fn tanh_fixed_parts<const N: usize>(x: f64) -> ([u64; N], i32, u64) {
    let (num, num_k, num_err) = fixed_parts::<N>(x, false);
    let (den, den_k, den_err) = fixed_parts::<N>(x, true);
    let low = fixed::div(&num, &fixed::add_units(&den, den_err));
    let high = fixed::add_units(&fixed::div(&fixed::add_units(&num, num_err), &den), 1);
    let width = fixed::sub(&high, &low);
    (low, num_k.wrapping_sub(den_k), width[0])
}

/// `cosh(x)` (`cosh`) or `sinh(x)` for `x` off the general path:
/// [`TINY`], [`OVERFLOW`], infinities and NaNs.
#[cold]
#[inline(never)]
const fn special(x: f64, cosh: bool) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax > INF {
        quiet_f64(x)
    } else if ax < TINY {
        if cosh { 1.0 } else { x }
    } else if cosh {
        f64::INFINITY
    } else {
        f64::from_bits(INF | (x.to_bits() & SIGN))
    }
}

/// `cosh(x)` (`cosh`) or `sinh(x)` where the fast path's rounding test
/// failed: from [`fixed_value`] at 126 fractional bits, or at 382 where
/// those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(x: f64, cosh: bool) -> f64 {
    let (bits, decided) = fixed_value::<2>(x, cosh);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the result is within about 2^-110 of a
    // midpoint between two f64 values, relative; the worst cases are far from
    // 2^-366.
    f64::from_bits(fixed_value::<6>(x, cosh).0)
}

/// `cosh(x)` (`cosh`) or `sinh(x)` in `N`-limb fixed point, for `x` on the
/// general path: the bits of its rounding to `f64`, and whether every value
/// within the error bound rounds the same way.
const fn fixed_value<const N: usize>(x: f64, cosh: bool) -> (u64, bool) {
    let (value, big_k, err) = fixed_parts::<N>(x, cosh);
    let (bits, decided) = round_interval(&value, big_k, err);
    let sign = if cosh { 0 } else { x.to_bits() & SIGN };
    (bits | sign, decided)
}

/// `cosh(|x|)` (`cosh`) or `sinh(|x|)` in `N`-limb fixed point, for `x` on
/// the general path, as `(V, K, err)`: the value lies between `V 2^K` and
/// `(V + err units) 2^K`. Needs `F = 64 N - 2 >= 119`, that is `N >= 2`.
///
/// - `sinh(|x|)` for `|x| < 1/4` from [`sinh_series`].
/// - Otherwise, in [`from_exponentials`], `e^|x| = W 2^J` and `e^-|x| = W' 2^J'` from `exp`'s fixed
///   point, `W` within `err` units above and `W'` within `err'`, with
///   `J >= 0 > J'`. `P = W' 2^(J' - J)`, truncated, lies at most
///   `1 + err'/2` units below the exact `e^-|x| 2^-J` (or `1` unit, the whole
///   of it, once the shift passes the precision). Then
///   `2 cosh(|x|) 2^-J = W + P` within `err + err' + 1` units above, and
///   `2 sinh(|x|) 2^-J = W - P`, within `err' + 1` units below and `err`
///   above.
const fn fixed_parts<const N: usize>(x: f64, cosh: bool) -> ([u64; N], i32, u64) {
    let ax = x.to_bits() & !SIGN;
    if !cosh && ax < SERIES {
        sinh_series::<N>(ax)
    } else {
        from_exponentials::<N>(ax, cosh)
    }
}

/// `cosh(|x|)` (`cosh`) or `sinh(|x|)` from `e^|x|` and `e^-|x|`, for `|x|`
/// with bits `ax` on the general path, as `(V, K, err)`; see
/// [`fixed_parts`].
const fn from_exponentials<const N: usize>(ax: u64, cosh: bool) -> ([u64; N], i32, u64) {
    let (w, big_j, err) = exp_fixed_value::<N>(f64::from_bits(ax));
    let (w2, big_j2, err2) = exp_fixed_value::<N>(-f64::from_bits(ax));
    #[allow(clippy::cast_sign_loss, reason = "J > J'")]
    let p = fixed::shr(&w2, big_j.wrapping_sub(big_j2) as u32);
    let width = err.wrapping_add(err2).wrapping_add(1);
    let v = if cosh {
        fixed::add(&w, &p)
    } else {
        fixed::sub_units(&fixed::sub(&w, &p), err2.wrapping_add(1))
    };
    (v, big_j.wrapping_sub(1), width)
}

/// `sinh(|x|)` for `2^-27 <= |x| < 1/4` in `N`-limb fixed point, as
/// `(V, K, err)`: `|x| = M 2^K` with `M` in `[1, 2)`, and `V = M E` with
/// `E = sum_n x^(2n)/(2n + 1)!`, within `2 (F/3 + 2) + 1` units above `V`.
///
/// Proof. `|x|` and `M` are exact in fixed point: `|x| >= 2^-27` (for
/// `tanh`; `2^-26` for `sinh`) is a multiple of `2^-79`, inside the
/// `F >= 126` fractional bits. `T_0 = 1`, and `T_n = floor(floor(floor(T_(n-1) |x|)
/// |x|)/(2n (2n + 1)))`, so its deficit `d_n` against the exact term is
/// under `(d_(n-1) x^2 + |x| + 1)/(2n (2n + 1)) + 1 <= (d_(n-1)/16 +
/// 5/4)/6 + 1`, hence `d_n < 1.23` units. A term is nonzero only if its exact
/// value reaches one unit, `(x^2)^n/(2n + 1)! < 16^-n`, so for `n < F/4`.
/// The loop stops at the first zero term, whose exact value is under 1.23
/// units, and the terms after it fall by at least 96 each, so the omitted
/// tail is under 1.25 units. The sum, under 1.02, is then short by under
/// `1.23 F/4 + 1.25 < F/3 + 2` units, and `V = M E`, truncated, by under
/// `2 (F/3 + 2) + 1`.
const fn sinh_series<const N: usize>(ax: u64) -> ([u64; N], i32, u64) {
    let frac_bits = fixed::frac_bits::<N>();
    let m = (ax & FRAC) | (1 << 52);
    #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
    let q = ((ax >> 52) as i32).wrapping_sub(1075);
    let mut limbs = [0; N];
    limbs[0] = m;
    #[allow(clippy::cast_sign_loss, reason = "q >= -79 > -F")]
    let a = fixed::shl(&limbs, q.wrapping_add(frac_bits) as u32);
    #[allow(clippy::cast_sign_loss, reason = "F > 52")]
    let big_m = fixed::shl(&limbs, frac_bits.wrapping_sub(52) as u32);
    let mut sum = fixed::one::<N>();
    let mut term = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        let d = n
            .wrapping_mul(2)
            .wrapping_mul(n.wrapping_mul(2).wrapping_add(1));
        term = fixed::div_small(&fixed::mul(&fixed::mul(&term, &a), &a), d);
        if fixed::is_zero(&term) {
            break;
        }
        sum = fixed::add(&sum, &term);
        n = n.wrapping_add(1);
    }
    #[allow(clippy::cast_sign_loss, reason = "F > 0")]
    let f = frac_bits as u64;
    let err = (f / 3).wrapping_add(2).wrapping_mul(2).wrapping_add(1);
    (fixed::mul(&big_m, &sum), q.wrapping_add(52), err)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::super::atan::tests::{distance, next, to_fixed};
    use super::*;
    use crate::common::exact_pow2;

    /// `sinh` and `cosh` at run time and as `const fn`.
    const SINH: [fn(f64) -> f64; 2] = [sinh, sinh_const];
    const COSH: [fn(f64) -> f64; 2] = [cosh, cosh_const];

    fn check(funcs: [fn(f64) -> f64; 2], x: f64, want: f64) {
        for f in funcs {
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
        let nan = f64::from_bits(0x7ff4_0000_0000_0001);
        for x in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY] {
            check(SINH, x, x);
            check(COSH, x, if x.is_finite() { 1.0 } else { f64::INFINITY });
        }
        for f in SINH.into_iter().chain(COSH) {
            let r = f(nan);
            assert!(r.is_nan() && r.to_bits() & (1 << 51) != 0);
        }
        for bits in [1, 0x000f_ffff_ffff_ffff, 0x0010_0000_0000_0000, TINY - 1] {
            let x = f64::from_bits(bits);
            check(SINH, x, x);
            check(SINH, -x, -x);
            check(COSH, x, 1.0);
            check(COSH, -x, 1.0);
        }
        for bits in [OVERFLOW, OVERFLOW + 1, 0x7fef_ffff_ffff_ffff] {
            let x = f64::from_bits(bits);
            check(SINH, x, f64::INFINITY);
            check(SINH, -x, f64::NEG_INFINITY);
            check(COSH, x, f64::INFINITY);
            check(COSH, -x, f64::INFINITY);
        }
    }

    /// MPFR's results (from mpmath at 400 bits) as `[x, sinh(x), cosh(x)]`:
    /// at the thresholds, at both ends of the first cell (`ln(2)/8192`), on
    /// both sides of the series' bound 1/4, at `ln(2)`, at integers, near
    /// overflow, and at some of CORE-MATH's worst cases.
    const KNOWN: [[u64; 3]; 26] = [
        [0x3e50000000000000, 0x3e50000000000000, 0x3ff0000000000001],
        [0x3e4fffffffffffff, 0x3e4fffffffffffff, 0x3ff0000000000000],
        [0x3e50000000000001, 0x3e50000000000001, 0x3ff0000000000001],
        [0x3ee0000000000000, 0x3ee000000000aaab, 0x3ff0000000020000],
        [0x3f162e42fefa39ef, 0x3f162e42ff6be612, 0x3ff0000000f5fdf0],
        [0x3f162e42fefa39f0, 0x3f162e42ff6be613, 0x3ff0000000f5fdf0],
        [0x3f1de8063a30c3a2, 0x3f1de8063b47636c, 0x3ff0000001bf31da],
        [0x3fcfffffffffffff, 0x3fd02accd9d08101, 0x3ff080ab05ca6146],
        [0x3fd0000000000000, 0x3fd02accd9d08102, 0x3ff080ab05ca6146],
        [0x3fe0000000000000, 0x3fe0acd00fe63b97, 0x3ff20ac1862ae8d0],
        [0x3fe62e42fefa39ef, 0x3fe8000000000000, 0x3ff4000000000000],
        [0x3ff0000000000000, 0x3ff2cd9fc44eb982, 0x3ff8b07551d9f550],
        [0x4000000000000000, 0x400d03cf63b6e19f, 0x400e18fa0df2d9bc],
        [0x4024000000000000, 0x40c5829dced69992, 0x40c5829dd053712d],
        [0x4036000000000000, 0x41dab5adb9c43600, 0x41dab5adb9c43600],
        [0x4042800000000000, 0x4334d13fbb1a001a, 0x4334d13fbb1a001a],
        [0x4059000000000000, 0x48e3494a9b171bf5, 0x48e3494a9b171bf5],
        [0x40862e42fefa39ef, 0x7fdfffffffffff2a, 0x7fdfffffffffff2a],
        [0x408633ce8fb9f87d, 0x7feffffffffffd3b, 0x7feffffffffffd3b],
        [0x3f7002ee87ae6797, 0x3f7002f133d0bd22, 0x3ff0000802ef7799],
        [0x3fc00a0a44cc45b0, 0x3fc014cb39ade240, 0x3ff02032fca8743d],
        [0x3ff003c1d82e8bb4, 0x3ff2d36c7d30dedf, 0x3ff8b4e05c82a049],
        [0x3ec0051f2e2330ac, 0x3ec0051f2e233b61, 0x3ff0000000002014],
        [0x3e9007fe00ff6065, 0x3e9007fe00ff6090, 0x3ff0000000000081],
        [0x4084a869881f72ac, 0x7b79ea7540a3d1f9, 0x7b79ea7540a3d1f9],
        [0x3fec13876341b62e, 0x3fefd1d7f1c8170c, 0x3ff69052b1eb80fe],
    ];

    #[test]
    fn known_values() {
        for [x, s, c] in KNOWN {
            let (x, s, c) = (f64::from_bits(x), f64::from_bits(s), f64::from_bits(c));
            check(SINH, x, s);
            check(SINH, -x, -s);
            check(COSH, x, c);
            check(COSH, -x, c);
            if !is_special(x.to_bits()) {
                for (cosh, want) in [(false, s), (true, c)] {
                    let (bits, _) = fixed_value::<2>(x, cosh);
                    let (wide, decided) = fixed_value::<6>(x, cosh);
                    assert_eq!(wide, want.to_bits(), "{x:e} {cosh}");
                    assert!(decided);
                    if fixed_value::<2>(x, cosh).1 {
                        assert_eq!(bits, want.to_bits(), "{x:e} {cosh}");
                    }
                    assert_eq!(accurate(x, cosh), want, "{x:e} {cosh}");
                }
            }
        }
    }

    /// Inputs on the general path, of both signs: log-uniform over its
    /// range, in the first cells, next to every cell's boundary `(j + 1/2) C`,
    /// next to multiples of `ln(2)`, where `e` steps, and near overflow.
    fn inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        let c = core::f64::consts::LN_2 / 4096.0;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let s = next(&mut seed);
            let u = (s >> 11) as f64 * exact_pow2(-53);
            let ax = match i % 5 {
                0 => {
                    let field = 997 + (r % 36);
                    (field << 52) | (s & FRAC)
                }
                1 => (((r % 16) as f64 + u - 0.5) * c).to_bits(),
                2 => {
                    let j = (r >> 8) % (1 << 22);
                    let b = ((j as f64 + 0.5) * c).to_bits();
                    b.wrapping_add((s % 64).wrapping_sub(32))
                }
                3 => {
                    let m = (r >> 8) % 1025;
                    let b = (m as f64 * core::f64::consts::LN_2).to_bits();
                    b.wrapping_add((s % 1024).wrapping_sub(512))
                }
                _ => OVERFLOW - 1 - (r % (1 << 46)),
            };
            let ax = ax.clamp(TINY, OVERFLOW - 1);
            f64::from_bits(ax | (r & SIGN))
        })
    }

    /// The fast path's `(S, e)` for `|x|`, on each path this target has.
    fn fast_values(ax: f64, cosh: bool) -> [Option<(Dd, i64)>; 2] {
        let portable = if cosh {
            value_portable::<true>(ax)
        } else {
            value_portable::<false>(ax)
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(if cosh {
            value_hw::<true>(ax)
        } else {
            value_hw::<false>(ax)
        });
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// The largest ratio, over both functions and every path, of the fast
    /// path's error at `x` to the bound handed to the rounding test, with
    /// the test's own margin, measured against the accurate path's 382-bit
    /// value; it panics past 1.
    fn bound_ratio(x: f64) -> f64 {
        let ax = f64::from_bits(x.to_bits() & !SIGN);
        let mut worst: f64 = 0.0;
        for cosh in [false, true] {
            let (value, big_k, _) = fixed_parts::<6>(ax, cosh);
            for (s, e) in fast_values(ax, cosh).into_iter().flatten() {
                // At the scale 2^K, where the reference's value lies in
                // [1, 4); the ratio to the bound does not change.
                let scale = exact_pow2((e - 1) as i32 - big_k);
                let (hi, lo) = (s.hi * scale, s.lo * scale);
                let err = ERR_REL * hi;
                let error = distance(&to_fixed(hi, lo, 0), &value, 0) + exact_pow2(-382) * 64.0;
                let margin = exact_pow2(-53) * (lo.abs() + err);
                assert!(
                    error + margin <= err,
                    "{x:e}, cosh {cosh}: error {error:e}, bound {err:e}"
                );
                worst = worst.max((error + margin) / err);
            }
        }
        worst
    }

    /// The fast path's values, on each path and for both functions, lie
    /// within the bound handed to the rounding test; the largest ratio of
    /// error to bound stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let worst = inputs(count, 0x0123_4567_89ab_cdef)
            .map(bound_ratio)
            .fold(0.0, f64::max);
        assert!(worst < 0.25, "{worst}");
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for x in inputs(count, 0xfedc_ba98_7654_3210) {
            let ax = f64::from_bits(x.to_bits() & !SIGN);
            for cosh in [false, true] {
                for (s, e) in fast_values(ax, cosh).into_iter().flatten() {
                    if let Some(r) = f64_if_unambiguous(s.hi, s.lo, ERR_REL * s.hi) {
                        decided += 1;
                        let scale = (e - 1) as u64;
                        let mut want = r.to_bits().wrapping_add(scale << 52);
                        if !cosh {
                            want |= x.to_bits() & SIGN;
                        }
                        assert_eq!(fixed_value::<2>(x, cosh), (want, true), "{x:e}");
                        assert_eq!(fixed_value::<6>(x, cosh), (want, true), "{x:e}");
                    }
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }

    /// The accurate path at 126 bits lies within its bound of the value at
    /// 382 bits, in both branches of `sinh` and for `cosh`.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 8 } else { 50_000 };
        for x in inputs(count, 0x5555_aaaa_3333_cccc) {
            for cosh in [false, true] {
                let (narrow, k, err) = fixed_parts::<2>(x, cosh);
                let (wide, wide_k, _) = fixed_parts::<6>(x, cosh);
                assert_eq!(k, wide_k);
                // The 382-bit value, truncated to 126 bits: at most one unit
                // below the exact value.
                let wide = [wide[4], wide[5]];
                assert!(
                    !fixed::less(&fixed::add_units(&wide, 1), &narrow),
                    "{x:e}, cosh {cosh}"
                );
                assert!(
                    !fixed::less(&fixed::add_units(&narrow, err), &wide),
                    "{x:e}, cosh {cosh}"
                );
            }
        }
    }

    /// Below 1/4, `sinh`'s series and its value from the exponentials agree
    /// within their bounds at 382 bits, so neither branch hides an error the
    /// other would show.
    #[test]
    fn series_matches_exponentials() {
        let count = if cfg!(miri) { 4 } else { 5_000 };
        let mut seed = 0x1357_9bdf_0246_8ace;
        for i in 0..count {
            let r = next(&mut seed);
            let field = 1009 + i % 12;
            let ax = (field << 52) | (r & FRAC);
            let (series, k, err) = sinh_series::<6>(ax);
            let (exps, k2, err2) = from_exponentials::<6>(ax, false);
            // The series at the exponentials' scale, `2^(k2 - k)` larger and
            // truncated: its bound shrinks, and one unit joins it.
            let shift = (k2 - k) as u32;
            let series = fixed::shr(&series, shift);
            let x = f64::from_bits(ax);
            let gap = distance(&series, &exps, 0) / exact_pow2(-382);
            let bound = (err >> shift) + 2 + err2;
            assert!(gap <= bound as f64, "{x:e}: {gap}");
        }
    }

    /// The accurate path's widths, relative to its values, stay within the
    /// bounds of the error analysis at 126 and 382 bits: `sinh`'s series
    /// below 1/4 and the exponentials elsewhere. The series is what keeps
    /// small `sinh` values precise, where `W - P` cancels.
    #[test]
    fn accurate_relative_bounds() {
        use core::f64::consts::SQRT_2;
        fn relative<const N: usize>(x: f64, cosh: bool) -> f64 {
            let (value, _, err) = fixed_parts::<N>(x, cosh);
            let value = f64::from_bits(fixed::round_f64(&value, 0).0);
            err as f64 * exact_pow2(-fixed::frac_bits::<N>()) / value
        }
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut seed = 0x2468_ace0_1357_9bdf;
        let small = (0..count).map(|i| {
            let r = next(&mut seed);
            f64::from_bits(((997 + i % 24) << 52) | (r & FRAC))
        });
        for x in inputs(count, 0x3c3c_5a5a_9696_a5a5).chain(small) {
            for cosh in [false, true] {
                // 2^-112.4 and 2^-368.4, 2^-119.5 and 2^-373.9, 2^-111.4 and
                // 2^-367.4, each rounded up.
                let bounds = if cosh {
                    (exact_pow2(-113) * 1.5158, exact_pow2(-369) * 1.5158)
                } else if x.abs() < 0.25 {
                    (exact_pow2(-120) * SQRT_2, exact_pow2(-374) * 1.0718)
                } else {
                    (exact_pow2(-112) * 1.5158, exact_pow2(-368) * 1.5158)
                };
                let narrow = relative::<2>(x, cosh);
                let wide = relative::<6>(x, cosh);
                assert!(narrow <= bounds.0, "{x:e}, cosh {cosh}: {narrow:e}");
                assert!(wide <= bounds.1, "{x:e}, cosh {cosh}: {wide:e}");
            }
        }
    }

    /// The rounding test's bound scales with `S`: just inside it the
    /// accurate path decides, and well clear of it the fast value stands,
    /// scaled by `2^(e - 1)` and signed for `sinh`.
    #[test]
    fn finish_scales_its_bound() {
        for (h, cosh) in [(3.5_f64, false), (2.75, true)] {
            let half_ulp = (f64::from_bits(h.to_bits() + 1) - h) / 2.0;
            let lo = half_ulp - ERR_REL * h / 4.0;
            let r = finish(Dd { hi: h, lo }, 1, 1.0, cosh);
            assert_eq!(r, accurate(1.0, cosh), "{h:e}");
            let r = finish(
                Dd {
                    hi: h,
                    lo: half_ulp / 2.0,
                },
                3,
                -1.0,
                cosh,
            );
            assert_eq!(r, if cosh { 4.0 * h } else { -4.0 * h }, "{h:e}");
        }
    }

    /// `tanh` at run time and as `const fn`.
    const TANH: [fn(f64) -> f64; 2] = [tanh, tanh_const];

    #[test]
    fn tanh_special_values() {
        for x in [0.0, -0.0] {
            check(TANH, x, x);
        }
        check(TANH, f64::INFINITY, 1.0);
        check(TANH, f64::NEG_INFINITY, -1.0);
        for f in TANH {
            let r = f(f64::from_bits(0x7ff4_0000_0000_0001));
            assert!(r.is_nan() && r.to_bits() & (1 << 51) != 0);
        }
        for bits in [
            1,
            0x000f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            TANH_TINY - 1,
        ] {
            let x = f64::from_bits(bits);
            check(TANH, x, x);
            check(TANH, -x, -x);
        }
        for bits in [TANH_ONE, TANH_ONE + 1, OVERFLOW, 0x7fef_ffff_ffff_ffff] {
            let x = f64::from_bits(bits);
            check(TANH, x, 1.0);
            check(TANH, -x, -1.0);
        }
    }

    /// MPFR's results (from mpmath at 400 bits) as `[x, tanh(x)]`: at the
    /// thresholds, at both ends of the first cell, on both sides of 1/4, at
    /// `ln(2)`, at integers, just below the rounding to 1, and at some of
    /// CORE-MATH's worst cases.
    const TANH_KNOWN: [[u64; 2]; 26] = [
        [0x3e40000000000000, 0x3e40000000000000],
        [0x3e3fffffffffffff, 0x3e3fffffffffffff],
        [0x3e40000000000001, 0x3e40000000000001],
        [0x3e47000000000000, 0x3e47000000000000],
        [0x3e50000000000000, 0x3e4fffffffffffff],
        [0x3f162e42fefa39ef, 0x3f162e42fe16e1a8],
        [0x3f162e42fefa39f0, 0x3f162e42fe16e1a9],
        [0x3fcfffffffffffff, 0x3fcf597ea69a1c85],
        [0x3fd0000000000000, 0x3fcf597ea69a1c86],
        [0x3fe0000000000000, 0x3fdd9353d7568af3],
        [0x3fe62e42fefa39ef, 0x3fe3333333333333],
        [0x3ff0000000000000, 0x3fe85efab514f394],
        [0x4000000000000000, 0x3feed9505e1bc3d4],
        [0x4014000000000000, 0x3fefff419668df11],
        [0x4024000000000000, 0x3feffffffdc96f35],
        [0x40330fc1931f09c9, 0x3fefffffffffffff],
        [0x40330fc1931f09c8, 0x3fefffffffffffff],
        [0x4032000000000000, 0x3feffffffffffffc],
        [0x3f35609912969059, 0x3f35609905de26a9],
        [0x3e9cb82dee5a50b0, 0x3e9cb82dee5a4ec2],
        [0x3e92aa981725d2b3, 0x3e92aa981725d22c],
        [0x3e6ec9baf60b9f7b, 0x3e6ec9baf60b9f72],
        [0x3fac743810c122af, 0x3fac6cbaab8f965d],
        [0x3ecde20d60fc3ba1, 0x3ecde20d60fbb0a4],
        [0x3e5250bfe1b08306, 0x3e5250bfe1b08305],
        [0x3feccbe030fc7275, 0x3fe6eb764afc6d0d],
    ];

    #[test]
    fn tanh_known_values() {
        for [x, t] in TANH_KNOWN {
            let (x, t) = (f64::from_bits(x), f64::from_bits(t));
            check(TANH, x, t);
            check(TANH, -x, -t);
            if !is_tanh_special(x.to_bits()) {
                let (wide, decided) = tanh_fixed_value::<6>(x);
                assert_eq!(wide, t.to_bits(), "{x:e}");
                assert!(decided);
                let (bits, decided) = tanh_fixed_value::<2>(x);
                if decided {
                    assert_eq!(bits, t.to_bits(), "{x:e}");
                }
                assert_eq!(tanh_accurate(x), t, "{x:e}");
            }
        }
    }

    /// Inputs on `tanh`'s general path, of both signs, as [`inputs`] gives
    /// for `sinh` and `cosh`: log-uniform over the range, in the first cells,
    /// next to cells' boundaries and to multiples of `ln(2)`, and just below
    /// the rounding to 1.
    fn tanh_inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        let c = core::f64::consts::LN_2 / 4096.0;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let s = next(&mut seed);
            let u = (s >> 11) as f64 * exact_pow2(-53);
            let ax = match i % 5 {
                0 => {
                    let field = 996 + (r % 32);
                    (field << 52) | (s & FRAC)
                }
                1 => (((r % 16) as f64 + u - 0.5) * c).to_bits(),
                2 => {
                    let j = (r >> 8) % 112_640;
                    let b = ((j as f64 + 0.5) * c).to_bits();
                    b.wrapping_add((s % 64).wrapping_sub(32))
                }
                3 => {
                    let m = (r >> 8) % 28;
                    let b = (m as f64 * core::f64::consts::LN_2).to_bits();
                    b.wrapping_add((s % 1024).wrapping_sub(512))
                }
                _ => TANH_ONE - 1 - (r % (1 << 46)),
            };
            let ax = ax.clamp(TANH_TINY, TANH_ONE - 1);
            f64::from_bits(ax | (r & SIGN))
        })
    }

    /// The fast path's quotient for `|x|`, on each path this target has.
    fn tanh_fast_values(ax: f64) -> [Option<Dd>; 2] {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(tanh_value_hw(ax));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(tanh_value(ax)), hw]
    }

    /// The largest ratio, over every path, of the fast quotient's error at
    /// `x` to the bound handed to the rounding test, with the test's own
    /// margin, against the accurate path's 382-bit interval; it panics past
    /// 1.
    fn tanh_bound_ratio(x: f64) -> f64 {
        let ax = f64::from_bits(x.to_bits() & !SIGN);
        let (value, big_k, width) = tanh_fixed_parts::<6>(ax);
        let mut worst: f64 = 0.0;
        for q in tanh_fast_values(ax).into_iter().flatten() {
            let scale = exact_pow2(-big_k);
            let (hi, lo) = (q.hi * scale, q.lo * scale);
            let err = ERR_REL * hi;
            let error =
                distance(&to_fixed(hi, lo, 0), &value, 0) + exact_pow2(-382) * (width + 1) as f64;
            let margin = exact_pow2(-53) * (lo.abs() + err);
            assert!(
                error + margin <= err,
                "{x:e}: error {error:e}, bound {err:e}"
            );
            worst = worst.max((error + margin) / err);
        }
        worst
    }

    /// The fast quotient, on each path, lies within the bound handed to the
    /// rounding test, the largest ratio of error to bound well below 1.
    #[test]
    fn tanh_fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let worst = tanh_inputs(count, 0x0f1e_2d3c_4b5a_6978)
            .map(tanh_bound_ratio)
            .fold(0.0, f64::max);
        assert!(worst < 0.25, "{worst}");
    }

    /// Wherever the fast path decides `tanh`, the accurate path at 126 and
    /// at 382 bits decides too, with the same result.
    #[test]
    fn tanh_accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let (mut decided, mut evaluated) = (0, 0);
        for x in tanh_inputs(count, 0x8796_a5b4_c3d2_e1f0) {
            let ax = f64::from_bits(x.to_bits() & !SIGN);
            for q in tanh_fast_values(ax).into_iter().flatten() {
                evaluated += 1;
                if let Some(r) = f64_if_unambiguous(q.hi, q.lo, ERR_REL * q.hi) {
                    decided += 1;
                    let want = r.to_bits() | (x.to_bits() & SIGN);
                    assert_eq!(tanh_fixed_value::<2>(x), (want, true), "{x:e}");
                    assert_eq!(tanh_fixed_value::<6>(x), (want, true), "{x:e}");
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

    /// `tanh`'s accurate path at 126 bits lies within its bound of the value
    /// at 382 bits, and both widths stay within the error analysis' bounds
    /// relative to the value: `2^-109.4` and `2^-365.3`.
    #[test]
    fn tanh_accurate_bound_covers_error() {
        let count = if cfg!(miri) { 8 } else { 50_000 };
        for x in tanh_inputs(count, 0x6666_9999_cccc_3333) {
            let (narrow, k, err) = tanh_fixed_parts::<2>(x);
            let (wide, wide_k, wide_err) = tanh_fixed_parts::<6>(x);
            assert_eq!(k, wide_k);
            let wide_top = [wide[4], wide[5]];
            assert!(
                !fixed::less(&fixed::add_units(&wide_top, 1), &narrow),
                "{x:e}"
            );
            let wide_high = fixed::add_units(&wide, wide_err);
            let wide_high = [wide_high[4], wide_high[5]];
            assert!(
                !fixed::less(&fixed::add_units(&narrow, err), &wide_high),
                "{x:e}"
            );
            let value = f64::from_bits(fixed::round_f64(&narrow, 0).0);
            let relative = err as f64 * exact_pow2(-126) / value;
            assert!(relative <= exact_pow2(-110) * 1.5052, "{x:e}: {relative:e}");
            let value = f64::from_bits(fixed::round_f64(&wide, 0).0);
            let relative = wide_err as f64 * exact_pow2(-382) / value;
            assert!(relative <= exact_pow2(-366) * 1.6246, "{x:e}: {relative:e}");
        }
    }

    /// The rounding test's bound for `tanh` scales with the quotient: just
    /// inside it the accurate path decides, and well clear of it the fast
    /// value stands, with the sign of `x`, small quotients included.
    #[test]
    fn tanh_finish_scales_its_bound() {
        for h in [0.75_f64, 0.3, 1.5 * exact_pow2(-20)] {
            let half_ulp = (f64::from_bits(h.to_bits() + 1) - h) / 2.0;
            let lo = half_ulp - ERR_REL * h / 4.0;
            assert_eq!(
                tanh_finish(Dd { hi: h, lo }, 1.0),
                tanh_accurate(1.0),
                "{h:e}"
            );
            let q = Dd {
                hi: h,
                lo: half_ulp / 2.0,
            };
            assert_eq!(tanh_finish(q, -1.0), -h, "{h:e}");
        }
    }
}
