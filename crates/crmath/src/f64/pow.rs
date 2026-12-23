//! The power function, `x^y` for `f64` `x` and `y`.
//!
//! `|x|^y = e^t` with `t = y ln|x|`. The fast path computes `ln|x|` as a
//! double-double from [`ln`](super::ln)'s two-level reduction and tables,
//! with a Taylor polynomial whose leading terms are exact, within about
//! `2^-76` relative; forms `t` as `th + tl` with an exact product; and
//! evaluates `e^t` from [`exp`](super::exp)'s tables of `2^(i/4096)` and a
//! Taylor polynomial, again with its leading term exact, followed by the
//! rounding test with a bound of `2^-75 |t| + 2^-76` relative.
//!
//! Where the rounding test fails, exact and halfway results are detected
//! and formed exactly; every other input follows Ziv's strategy, as for
//! [`f32::pow`](crate::f32::pow): `x^y` is computed in integer fixed point
//! from the exact inputs, with a proven error bound and a rounding test of
//! its own, first with 126 fractional bits and, if that test fails, with 382.
//! See `docs/functions/f64-pow.md`.

use super::exp::{Fast, SHIFT, round_fast};
use super::log::{Reduced, log2_fixed_err, log2_fixed_value, reduce};
use super::tables::exp::{LN2_4096_HI, LN2_4096_LO, SCALE_E};
use super::tables::exp2::{T0, T1};
use super::tables::log::{LN_2_HI, LN_2_LO, LN_T1, LN_T2};
use super::trig::round_within;
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::{exp2_frac, exp2_frac_err};
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction field.
const FRAC: u64 = (1 << 52) - 1;

/// The implicit bit of a normal significand.
const IMPLICIT: u64 = 1 << 52;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// The bits of `2^-64`: below it, `|t| < 745 * 2^-64 < 2^-54`, and `x^y`
/// rounds to 1.
const Y_TINY: u64 = 0x3bf0_0000_0000_0000;

/// The bits of `2^64`: from it up, `|t| >= 2^64 |ln(1 - 2^-53)| > 2^11`
/// unless `|x| = 1`, so `x^y` overflows or rounds to zero.
const Y_HUGE: u64 = 0x43f0_0000_0000_0000;

/// Above it, `t` exceeds `709.7899`, past `ln(2^1024 (1 - 2^-54))`, where
/// `x^y` overflows.
const OVERFLOW_T: f64 = 709.79;

/// Below it, `t` lies below `-745.139`, under `ln(2^-1075)`, where `|x^y|`
/// rounds to zero.
const UNDERFLOW_T: f64 = -745.14;

/// The fast path's error bound relative to the result, per unit of `|t|`:
/// `2^-75`, above the `2^-75.8` of the error analysis: the logarithm's
/// `2^-76.2` relative error and the rounding of `tl`.
const ERR_T: f64 = f64::from_bits((1023 - 75) << 52);

/// The rest of the fast path's error bound relative to the result: `2^-76`,
/// above the `2^-77.3` of the exponential and the rounding test's margin.
const ERR_C: f64 = f64::from_bits((1023 - 76) << 52);

/// `1/3` to `1/7`, the Taylor coefficients of `ln(1 + z)` from `z^3` on, with
/// alternating signs.
const LN_TAYLOR: [f64; 5] = [1.0 / 3.0, -0.25, 0.2, -1.0 / 6.0, 1.0 / 7.0];

/// `1/6`, `1/24` and `1/120`, the Taylor coefficients of `e^z` from `z^3` to
/// `z^5`.
const EXP_TAYLOR: [f64; 3] = [1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0];

/// Returns `x^y`, correctly rounded.
///
/// Replaces [`f64::powf`](https://doc.rust-lang.org/std/primitive.f64.html#method.powf):
/// `x.powf(y)` becomes `pow(x, y)`. [`pow_const`] is the same function as a
/// `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | `y` | result |
/// |---|---|---|
/// | any, including NaN | `±0` | 1 |
/// | `+1` | any, including NaN | 1 |
/// | `-1` | `±inf` | 1 |
/// | NaN | not `±0` | `x`, quieted (unless `x = +1`) |
/// | not NaN | NaN | `y`, quieted (unless `x = +1`) |
/// | `\|x\| < 1` | `-inf` | `+inf` |
/// | `\|x\| < 1` | `+inf` | `+0` |
/// | `\|x\| > 1` | `-inf` | `+0` |
/// | `\|x\| > 1` | `+inf` | `+inf` |
/// | `±0` | odd integer, negative | `±inf` |
/// | `±0` | other negative, including `-inf` | `+inf` |
/// | `±0` | odd integer, positive | `±0` |
/// | `±0` | other positive, including `+inf` | `+0` |
/// | `-inf` | odd integer, negative | `-0` |
/// | `-inf` | other negative | `+0` |
/// | `-inf` | odd integer, positive | `-inf` |
/// | `-inf` | other positive | `+inf` |
/// | `+inf` | negative | `+0` |
/// | `+inf` | positive | `+inf` |
/// | finite, negative | finite, not an integer | NaN (domain error, `0x7ff8_0000_0000_0000`) |
///
/// These follow C23 (IEEE 754 leaves `pow(1, NaN)`, `pow(NaN, 0)` and
/// `pow(-1, ±inf)` open). For finite negative `x` and an integer `y`, the
/// result is `|x|^y`, negated for odd `y`. It overflows to infinity from
/// `2^1024 (1 - 2^-54)` and rounds to zero at `2^-1075` and below. It is
/// exact wherever `x^y` is an `f64` value, and where `x^y` is exactly
/// halfway between two, it rounds to even.
///
/// # Method
///
/// `ln|x|` from `ln`'s two 64-entry tables and a degree-7 Taylor polynomial,
/// in double-double; `t = y ln|x|` with an exact product; `e^t` from `exp`'s
/// two 64-entry tables of `2^(i/4096)` and a degree-5 Taylor polynomial;
/// then the rounding test. Where it fails (about one input in 2^13 with
/// `|t|` spread up to 709, and fewer at smaller `|t|`), exact and halfway
/// results are formed exactly, and other inputs go to integer fixed
/// point at 126, then 382 fractional bits, each with a rounding test. On
/// AArch64 the fast path uses the hardware's fused multiply-add; elsewhere,
/// and in [`pow_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    hw_or_portable!(pow_hw(x, y), pow_const(x, y))
}

/// Returns `x^y`, correctly rounded, as a `const fn`.
///
/// The same function as [`pow`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`pow`] runs on targets without fused multiply-add.
#[must_use]
#[inline]
pub const fn pow_const(x: f64, y: f64) -> f64 {
    pow_with!(x, y, dd::two_prod, mul_add)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `x^y` with the exact product `$two_prod` and the multiply-add `$mul_add`,
/// so that both paths spell the same operations in the same order. Both
/// products return the same pair, but a fused `$mul_add` rounds once where
/// the portable one rounds twice, so the paths' values differ before the
/// rounding test; the error analysis covers both.
macro_rules! pow_with {
    ($x:expr, $y:expr, $two_prod:path, $mul_add:path) => {{
        let (x, y): (f64, f64) = ($x, $y);
        let ux = x.to_bits();
        let uy = y.to_bits();
        let ax = ux & !SIGN;
        let ay = uy & !SIGN;
        if ax.wrapping_sub(1) >= INF - 1 || ay.wrapping_sub(1) >= INF - 1 {
            // x or y zero, infinite or NaN.
            special(x, y)
        } else {
            let sign = if ux & SIGN == 0 {
                Some(0)
            } else {
                match parity(ay) {
                    Parity::Odd => Some(SIGN),
                    Parity::Even => Some(0),
                    Parity::NotInteger => None,
                }
            };
            match sign {
                None => F64_DOMAIN_NAN,
                // Not an integer, so x > 0: |t| < 2^-54, and x^y rounds to 1.
                Some(_) if ay < Y_TINY => 1.0,
                // An even integer: |x^y| overflows, rounds to zero, or is 1.
                Some(_) if ay >= Y_HUGE => huge(ax, uy),
                Some(sign) => {
                    let (vh, vl) = ln_with!(reduce_abs(ax), $two_prod, $mul_add);
                    let p: Dd = $two_prod(y, vh);
                    let (th, tl) = (p.hi, $mul_add(y, vl, p.lo));
                    if th > OVERFLOW_T {
                        flip(f64::INFINITY, sign)
                    } else if th < UNDERFLOW_T {
                        flip(0.0, sign)
                    } else {
                        match round_fast(exp_with!(th, tl, $two_prod, $mul_add)) {
                            Some(result) => flip(result, sign),
                            None => flip(accurate(ax, uy), sign),
                        }
                    }
                }
            }
        }
    }};
}

/// `ln|x|` as an unnormalized double-double `(vh, vl)` from the reduction
/// `r` of `|x|` ([`reduce`]): `E ln 2 + L1 + L2 + ln(1 + z)`, within
/// `2^-76.2` relative, with `|vl| < 2^-25.9 |vh|`; see
/// `docs/functions/f64-pow.md`.
///
/// `S = E LN_2_HI + L1.hi + L2.hi` is exact on the grid `2^-42`, and
/// `S + zh` is formed by Fast2Sum, as in `ln`. Then `-zh^2/2`, exact from
/// the exact square, joins by Fast2Sum, and its high part is `vh`, ready
/// before the rest, which gathers in the low part: the low parts of the sums
/// and of `zh^2`, `zl (1 - zh + zh^2)` (the terms of `z - z^2/2 + z^3/3` in
/// `zl`), the tables' low parts and, last, the Taylor tail
/// `zh^3 (1/3 - zh/4 + ... + zh^4/7)`. `$mul_add` is `a b + c`, fused or not.
macro_rules! ln_with {
    ($r:expr, $two_prod:path, $mul_add:path) => {{
        let Reduced { big_e, i1, i2, z } = $r;
        let (zh, zl) = (z.hi, z.lo);
        let (l1_hi, l1_lo) = LN_T1[i1];
        let (l2_hi, l2_lo) = LN_T2[i2];
        #[allow(clippy::cast_precision_loss, reason = "|E| <= 1075, exact")]
        let e = big_e as f64;
        let s = (e * LN_2_HI + l1_hi) + l2_hi;
        let h = dd::fast_two_sum(s, zh);
        let sq: Dd = $two_prod(zh, zh);
        // Fast2Sum: |h.hi| >= zh^2/2, as h.hi = zh where S = 0, and
        // |h.hi| > 2^-13.42 > 2^-26.36 > zh^2/2 elsewhere.
        let w = dd::fast_two_sum(h.hi, -0.5 * sq.hi);
        let [c3, c4, c5, c6, c7] = LN_TAYLOR;
        let inner = $mul_add(
            sq.hi,
            $mul_add(sq.hi, c7, $mul_add(zh, c6, c5)),
            $mul_add(zh, c4, c3),
        );
        let tail = zh * sq.hi * inner;
        let cross = zl * ((1.0 - zh) + sq.hi);
        let tables = (l1_lo + l2_lo) + e * LN_2_LO;
        let rest = -0.5 * sq.lo + (cross + tables);
        let lo = ((h.lo + rest) + w.lo) + tail;
        (w.hi, lo)
    }};
}

/// `e^t` for `t = th + tl` with `th` in `[UNDERFLOW_T, OVERFLOW_T]` and
/// `|tl| < 2^-25.9 |th|`, as [`Fast`] for [`round_fast`]: `e = k >> 12` and
/// `hi + lo ~ e^t 2^-e`, unnormalized, with the error bound
/// `hi (ERR_T |th| + ERR_C)`.
///
/// `k` is the integer nearest `4096 th/ln 2` as `$mul_add` rounds it,
/// `th - k LN2_4096_HI` exact, and
/// `z = (th - k LN2_4096_HI) - k LN2_4096_LO + tl` exact as `zh + zl`, the
/// product exact, with `|z| < 2^-13.34`: `zh` from `dx - c.hi` and `tl` by
/// two TwoSums, and `zl` their low parts and `c.lo`. Then
/// `e^t = 2^(k/4096) e^z` with the table product `T` as `dd::mul` forms it,
/// left unnormalized, and
/// `T e^z ~ T.hi + T.hi zh + T.hi zh^2 P(zh) + (T.lo + T.hi zl) (1 + zh)`,
/// with `T.hi zh` exact and `P = 1/2 + zh/6 + zh^2/24 + zh^3/120`. Each term
/// joins the low part as soon as it is ready, `z.lo` last but for the
/// exact sum's low parts.
macro_rules! exp_with {
    ($th:expr, $tl:expr, $two_prod:path, $mul_add:path) => {{
        let (th, tl): (f64, f64) = ($th, $tl);
        let shifted = $mul_add(th, SCALE_E, SHIFT);
        let kd = shifted - SHIFT;
        #[allow(clippy::cast_possible_wrap, reason = "|k| < 2^23")]
        let k = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i64;
        // Exact, as in exp: k (23 bits) times LN2_4096_HI (29 bits) is, and
        // th lies within 2^-13.5 of it.
        let dx = $mul_add(-kd, LN2_4096_HI, th);
        let c: Dd = $two_prod(kd, LN2_4096_LO);
        // TwoSums: dx - c.hi may cancel to far below tl, and a.hi + tl too.
        let a = dd::two_sum(dx, -c.hi);
        let z = dd::two_sum(a.hi, tl);
        let zh = z.hi;
        // T0[i0] T1[i1] as dd::mul forms it, with the same exact product.
        #[allow(clippy::cast_sign_loss, reason = "masked to 0..64")]
        let (t0, t1) = (T0[((k >> 6) & 63) as usize], T1[(k & 63) as usize]);
        let tp: Dd = $two_prod(t0.0, t1.0);
        // Unnormalized: |t_lo| < 2^-51.4 t_hi.
        let (t_hi, t_lo) = (tp.hi, tp.lo + $mul_add(t0.0, t1.1, t0.1 * t1.0));
        let [c3, c4, c5] = EXP_TAYLOR;
        let zz = zh * zh;
        let poly = $mul_add(zz, $mul_add(zh, c5, c4), $mul_add(zh, c3, 0.5));
        let pz: Dd = $two_prod(t_hi, zh);
        let b = dd::fast_two_sum(t_hi, pz.hi);
        // T zl (1 + zh) and T.lo (1 + zh), with zl = z.lo + (a.lo - c.lo)
        // and z.lo, the later part, joined last.
        let t1z = $mul_add(t_hi, zh, t_hi);
        let early = $mul_add(a.lo - c.lo, t1z, $mul_add(t_lo, zh, t_lo));
        let low = $mul_add(z.lo, t1z, early);
        let lo = (b.lo + pz.lo) + $mul_add(t_hi * zz, poly, low);
        Fast {
            e: k >> 12,
            hi: b.hi,
            lo,
            err: b.hi * (th.abs() * ERR_T + ERR_C),
        }
    }};
}

use {exp_with, ln_with, pow_with};

with_hw! {
    /// [`pow_const`] with fused multiply-add: in the exact products, which
    /// return the same pairs as [`dd::two_prod`], and in `$mul_add`, which
    /// rounds once.
    #[inline(always)]
    fn pow_hw(x: f64, y: f64) -> f64 {
        pow_with!(x, y, two_prod_hw, crate::common::hw::fma)
    }

    /// `a * b = hi + lo` exactly, by fused multiply-add: the same pair as
    /// [`dd::two_prod`] returns, since both are exact and `hi = RN(a b)`.
    #[inline(always)]
    fn two_prod_hw(a: f64, b: f64) -> Dd {
        use crate::common::hw::fma;
        let hi = a * b;
        Dd { hi, lo: fma(a, b, -hi) }
    }
}

/// `a b + c` with two roundings, the portable path's counterpart of a fused
/// multiply-add.
#[inline(always)]
const fn mul_add(a: f64, b: f64, c: f64) -> f64 {
    a * b + c
}

/// The exponent and fraction of a finite nonzero `|x|` with bits `ax`, as
/// [`reduce`] takes them: `|x| = 2^e (1 + frac 2^-52)`, a subnormal
/// normalized.
#[inline(always)]
const fn parts(ax: u64) -> (i64, u64) {
    if ax >= IMPLICIT {
        #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
        let e = ((ax >> 52) as i64).wrapping_sub(1023);
        (e, ax & FRAC)
    } else {
        let shift = ax.leading_zeros().wrapping_sub(11);
        #[allow(clippy::cast_possible_wrap, reason = "shift <= 52")]
        let e = (-1022_i64).wrapping_sub(shift as i64);
        (e, (ax << shift) & FRAC)
    }
}

/// [`reduce`] of a finite nonzero `|x|` with bits `ax`.
#[inline(always)]
const fn reduce_abs(ax: u64) -> Reduced {
    let (e, frac) = parts(ax);
    reduce(e, frac)
}

/// `v` with `sign` (0 or the sign bit) applied.
#[inline(always)]
const fn flip(v: f64, sign: u64) -> f64 {
    f64::from_bits(v.to_bits() ^ sign)
}

/// Whether a finite nonzero `|y|` is an integer, and if so whether it is odd.
enum Parity {
    NotInteger,
    Odd,
    Even,
}

/// The [`Parity`] of a finite nonzero `|y|` with bits `ay`.
#[inline(always)]
const fn parity(ay: u64) -> Parity {
    let field = ay >> 52;
    if field < 1023 {
        // 0 < |y| < 1.
        return Parity::NotInteger;
    }
    if field >= 1076 {
        // |y| >= 2^53, a multiple of 2.
        return Parity::Even;
    }
    // |y| = sig 2^(field - 1075), with 1075 - field fraction bits.
    let fraction_bits = 1075_u64.wrapping_sub(field);
    let sig = (ay & FRAC) | IMPLICIT;
    if sig & ((1_u64 << fraction_bits).wrapping_sub(1)) != 0 {
        Parity::NotInteger
    } else if (sig >> fraction_bits) & 1 != 0 {
        Parity::Odd
    } else {
        Parity::Even
    }
}

/// `|x|^y` for `|y| >= 2^64`, an even integer, and `|x|` finite and nonzero:
/// 1 for `|x| = 1`, and otherwise `+inf` or `+0`, as `|t| > 2^11`.
#[cold]
#[inline(never)]
const fn huge(ax: u64, uy: u64) -> f64 {
    if ax == ONE {
        1.0
    } else if (ax > ONE) == (uy & SIGN == 0) {
        f64::INFINITY
    } else {
        0.0
    }
}

/// `x^y` where `x` or `y` is zero, infinite or NaN.
#[cold]
#[inline(never)]
const fn special(x: f64, y: f64) -> f64 {
    let ux = x.to_bits();
    let uy = y.to_bits();
    let ax = ux & !SIGN;
    let ay = uy & !SIGN;
    if ay == 0 || ux == ONE {
        return 1.0;
    }
    if ax > INF {
        return quiet_f64(x);
    }
    if ay > INF {
        return quiet_f64(y);
    }
    let y_negative = uy & SIGN != 0;
    if ay == INF {
        if ax == ONE {
            return 1.0;
        }
        // |x|^(+inf) is +inf above 1 and +0 below; -inf the reverse.
        return if (ax > ONE) != y_negative {
            f64::INFINITY
        } else {
            0.0
        };
    }
    // x is ±0 or ±inf, and y finite and nonzero: the result is 0 or inf, with
    // x's sign for odd integers y.
    let sign = match parity(ay) {
        Parity::Odd => ux & SIGN,
        _ => 0,
    };
    // 0 and inf are each other's reciprocal.
    let magnitude = if (ax == 0) == y_negative {
        f64::INFINITY
    } else {
        0.0
    };
    flip(magnitude, sign)
}

// ---------------------------------------------------------------------------
// Accurate path
// ---------------------------------------------------------------------------

/// `|x|^y` where the fast path's rounding test failed, for the bits `ax` of a
/// finite nonzero `|x|` and `uy` of a finite `y`, `2^-64 <= |y| < 2^64`, with
/// `|y log2|x|| < 1078` (from `pow`, `y ln|x|` lies in `[-745.15, 709.8]`;
/// from [`powi`](super::powi), `x^n` within a factor of 4 of the range):
/// exactly for exact and halfway results, and otherwise from [`pow_fixed`]
/// at 126 fractional bits, or at 382 where those cannot decide.
#[cold]
#[inline(never)]
pub(super) const fn accurate(ax: u64, uy: u64) -> f64 {
    if let Some(exact) = exact_power(ax, uy) {
        return exact;
    }
    let (bits, decided) = pow_fixed::<2>(ax, uy);
    let bits = if decided {
        bits
    } else {
        // Undecided at this level too only if the result is within about
        // 2^-360 of a midpoint without being one; see the docs.
        pow_fixed::<6>(ax, uy).0
    };
    f64::from_bits(bits)
}

/// `(M, E)` with `a = M 2^E` and `M` odd, for the bits `a` of a positive
/// finite nonzero `f64`.
#[inline(always)]
const fn odd_parts(a: u64) -> (u64, i64) {
    let field = a >> 52;
    let (sig, e) = if field == 0 {
        (a, -1074_i64)
    } else {
        #[allow(clippy::cast_possible_wrap, reason = "field < 2048")]
        let e = (field as i64).wrapping_sub(1075);
        ((a & FRAC) | IMPLICIT, e)
    };
    let zeros = sig.trailing_zeros();
    (sig >> zeros, e.wrapping_add(zeros as i64))
}

/// `n 2^scale` rounded to `f64`, ties to even, for `0 < n < 2^54`: subnormal
/// results on the subnormal grid, `+inf` from `2^1024 (1 - 2^-54)` up.
const fn round_exact(n: u64, scale: i64) -> f64 {
    // n 2^scale = [n, 0] 2^(exp - 126) for exp = scale + 126; far outside
    // the range, a clamped exponent rounds the same way.
    let exp = scale.wrapping_add(126);
    let exp = if exp > 4000 {
        4000
    } else if exp < -4000 {
        -4000
    } else {
        exp
    };
    #[allow(clippy::cast_possible_truncation, reason = "clamped")]
    let (bits, _) = fixed::round_f64(&[n, 0], exp as i32);
    f64::from_bits(bits)
}

/// `base^n` if it is below `2^54`, for odd `base >= 3` and `n >= 1`; else
/// `None`. `n` is at most 34 for any such power (`3^34 > 2^53.8`).
const fn odd_power(base: u64, n: u64) -> Option<u64> {
    if n > 34 {
        return None;
    }
    let mut power: u64 = 1;
    let mut i = 0;
    while i < n {
        // power < 2^54 and base < 2^53: no overflow in 128 bits.
        let next = (power as u128).wrapping_mul(base as u128);
        if next >= 1 << 54 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, reason = "under 2^54")]
        {
            power = next as u64;
        }
        i = i.wrapping_add(1);
    }
    Some(power)
}

/// `|x|^y` correctly rounded, if it is exact or halfway between two `f64`
/// values (or between 0 and the least subnormal, or two subnormals); `None`
/// if it is neither. `ax` and `uy` are as for [`accurate`].
///
/// With `|x| = M 2^E` and `|y| = Y 2^F`, `M` and `Y` odd: if `F >= 0`, `y` is
/// an integer `n`, and `x^n = M^n 2^(E n)` is a power of 2 for `M = 1`, and
/// otherwise has a significand of at most 54 bits only if `n >= 1` and
/// `M^n < 2^54`. If `F < 0`, `x^y` is rational only if `M` is a perfect
/// `2^-F`-th power `N^(2^-F)` and `2^-F` divides `E Y`: then
/// `x^y = N^(±Y) 2^(E y)`, a power of 2 for `N = 1`, and for `N > 1`
/// with at most 54 bits only if `y > 0` and `N^Y < 2^54`, which needs
/// `-F <= 5` (`3^64 > 2^53 > M`). Any other `x^y` is irrational or has a
/// denominator that is not a power of 2.
const fn exact_power(ax: u64, uy: u64) -> Option<f64> {
    let (m, e) = odd_parts(ax);
    let (my, fy) = odd_parts(uy & !SIGN);
    let y_negative = uy & SIGN != 0;
    if fy >= 0 {
        // An integer y = ±my 2^fy. From 2^11 up, x^y is near the range only
        // for M = 1 and E = 0, x = 1, which never comes here, and M^n is far
        // too large for M >= 3.
        if fy > 11 || my >= 1 << 11 {
            return None;
        }
        #[allow(clippy::cast_possible_wrap, reason = "under 2^22")]
        let n = (my << fy) as i64;
        if m == 1 {
            let n = if y_negative { n.wrapping_neg() } else { n };
            return Some(round_exact(1, e.wrapping_mul(n)));
        }
        if y_negative {
            return None;
        }
        #[allow(clippy::cast_sign_loss, reason = "n >= 1")]
        return match odd_power(m, n as u64) {
            Some(power) => Some(round_exact(power, e.wrapping_mul(n))),
            None => None,
        };
    }
    #[allow(clippy::cast_sign_loss, reason = "fy < 0")]
    let f = fy.wrapping_neg() as u64;
    // E y = ±E my 2^-f, an integer only if 2^f divides E my (my odd: E).
    let ey = (e as i128).wrapping_mul(my as i128);
    let ey = if y_negative { ey.wrapping_neg() } else { ey };
    if f >= 127 || ey & ((1_i128 << f).wrapping_sub(1)) != 0 {
        return None;
    }
    // |ey| < 2^64, so the quotient's magnitude is below 2^64 too.
    #[allow(clippy::cast_possible_truncation, reason = "the range is clamped")]
    let scale = clamp_scale(ey >> f);
    if m == 1 {
        return Some(round_exact(1, scale));
    }
    if f > 5 || y_negative {
        return None;
    }
    let mut root = m;
    let mut i = 0;
    while i < f {
        let r = root.isqrt();
        if r.wrapping_mul(r) != root {
            return None;
        }
        root = r;
        i = i.wrapping_add(1);
    }
    match odd_power(root, my) {
        Some(power) => Some(round_exact(power, scale)),
        None => None,
    }
}

/// `s` clamped to `[-2^20, 2^20]`, far outside the range on either side.
const fn clamp_scale(s: i128) -> i64 {
    const LIMIT: i128 = 1 << 20;
    let s = if s > LIMIT {
        LIMIT
    } else if s < -LIMIT {
        -LIMIT
    } else {
        s
    };
    #[allow(clippy::cast_possible_truncation, reason = "clamped")]
    let s = s as i64;
    s
}

/// The limbs of the products in [`pow_fixed_value`]: room for an `N`-limb
/// value times a 53-bit integer, shifted left by up to 10 bits.
const WIDE: usize = fixed::MAX_LIMBS + 2;

/// `w << s` over [`WIDE`] limbs, for `s < 64`.
const fn wide_shl(w: &[u64; WIDE], s: u32) -> [u64; WIDE] {
    let mut out = [0; WIDE];
    let mut i = WIDE;
    while i > 0 {
        i = i.wrapping_sub(1);
        let mut limb = w[i] << s;
        if s > 0 && i > 0 {
            limb |= w[i.wrapping_sub(1)] >> 64_u32.wrapping_sub(s);
        }
        out[i] = limb;
    }
    out
}

/// `w >> s` over [`WIDE`] limbs, truncated, for any `s`.
const fn wide_shr(w: &[u64; WIDE], s: u32) -> [u64; WIDE] {
    let limbs = (s / 64) as usize;
    let bits = s % 64;
    let mut out = [0; WIDE];
    let mut i = 0;
    while i < WIDE {
        let src = i.wrapping_add(limbs);
        if src < WIDE {
            let mut limb = w[src] >> bits;
            let next = src.wrapping_add(1);
            if bits > 0 && next < WIDE {
                limb |= w[next] << 64_u32.wrapping_sub(bits);
            }
            out[i] = limb;
        }
        i = i.wrapping_add(1);
    }
    out
}

/// `|x|^y` in `N`-limb fixed point: the bits of its rounding to `f64`, and
/// whether every value within the error bound of [`pow_fixed_value`] rounds
/// the same way. `ax` and `uy` are as for [`accurate`], with `|x| != 1`.
const fn pow_fixed<const N: usize>(ax: u64, uy: u64) -> (u64, bool) {
    let (value, big_k, err) = pow_fixed_value::<N>(ax, uy);
    round_within(&value, big_k, false, &fixed::add_units(&[0; N], err))
}

/// `|x|^y` in `N`-limb fixed point as `(V, K, err)`: `|x|^y` lies within
/// `err` units of `V 2^K`, with `V` in `[1, 2)`.
///
/// [`log2_fixed_value`] gives `|log2|x|| = L 2^j` with `L` within
/// `F/2 + 16` units of its value and `L > 0.72`, so within
/// `(F/2 + 16)/0.72 < 2 (F/2 + 16)` units per unit of its value. With
/// `|y| = Y 2^q`, `|t| = |y log2|x||` is `L Y 2^(j + q)`, formed exactly from
/// `L` (a multiplication by the 53-bit integer `Y` and a shift, truncated by
/// under one unit where it shifts right), within `2 (F/2 + 16) |t| + 1`
/// units. It splits into an integer and a fraction in `[0, 1)`, so
/// `|x|^y = 2^K 2^f`, and [`exp2_frac`] gives `2^f` in `[1, 2)`, short by at
/// most [`exp2_frac_err`] units. An error of `d` units in `f` moves `2^f` by
/// under `2 ln(2) d < 1.4 d` units, counted as `2 d`, and a margin of 2
/// units is added.
pub(super) const fn pow_fixed_value<const N: usize>(ax: u64, uy: u64) -> ([u64; N], i32, u64) {
    let top = N.wrapping_sub(1);
    let (e, frac) = parts(ax);
    let (lg, j, log_negative) = log2_fixed_value::<N>(e, frac);
    let (my, fy) = odd_parts(uy & !SIGN);
    let t_negative = log_negative != (uy & SIGN != 0);
    // L Y as an integer in units of 2^-F, over N + 1 limbs.
    let (product, carry) = fixed::mul_small(&lg, my);
    let mut wide = [0; WIDE];
    let mut i = 0;
    while i < N {
        wide[i] = product[i];
        i = i.wrapping_add(1);
    }
    wide[N] = carry;
    // Times 2^s, s = j + q: |t| < 1078 and L Y > 0.72 make s <= 10.
    #[allow(clippy::cast_possible_truncation, reason = "a small exponent")]
    let s = (j as i64).wrapping_add(fy) as i32;
    #[allow(clippy::cast_sign_loss, reason = "the sign is tested")]
    let wide = if s >= 0 {
        wide_shl(&wide, s as u32)
    } else {
        wide_shr(&wide, s.wrapping_neg() as u32)
    };
    // |t| = int + part, part in [0, 1) with F fractional bits.
    let int = (wide[N] << 2) | (wide[top] >> 62);
    let mut part = [0; N];
    let mut i = 0;
    while i < N {
        part[i] = wide[i];
        i = i.wrapping_add(1);
    }
    part[top] &= (1 << 62) - 1;
    // The error of |t| in units: 2 (F/2 + 16) (int + 1) + 1, |t| < int + 1.
    let err_t = log2_fixed_err::<N>()
        .wrapping_mul(2)
        .wrapping_mul(int.wrapping_add(1))
        .wrapping_add(1);
    #[allow(clippy::cast_possible_wrap, reason = "int < 1078")]
    let int = int as i64;
    let (big_k, f) = if !t_negative {
        (int, part)
    } else if fixed::is_zero(&part) {
        (int.wrapping_neg(), part)
    } else {
        (
            int.wrapping_neg().wrapping_sub(1),
            fixed::sub(&fixed::one::<N>(), &part),
        )
    };
    let err = err_t
        .wrapping_mul(2)
        .wrapping_add(exp2_frac_err::<N>())
        .wrapping_add(2);
    #[allow(clippy::cast_possible_truncation, reason = "-1079 < K < 1078")]
    (exp2_frac(&f), big_k as i32, err)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2 as p2;
    use crate::common::fixed;

    /// `(x, y, x^y)` as bits, correctly rounded by mpmath at 2000 bits:
    /// square and cube roots, results within a unit of `2^1024` and of the
    /// least subnormal, `x` within a unit of 1 to powers near `2^53`,
    /// negative `x`, overflow and underflow, and CORE-MATH worst cases.
    const KNOWN: [(u64, u64, u64); 30] = [
        (0x4000000000000000, 0x3fe0000000000000, 0x3ff6a09e667f3bcd),
        (0x4008000000000000, 0x3fd5555555555555, 0x3ff7137449123ef6),
        (0x4024000000000000, 0xc008000000000000, 0x3f50624dd2f1a9fc),
        (0x3fb999999999999a, 0x4008000000000000, 0x3f50624dd2f1a9fd),
        (0x3ff0000000000001, 0x4330000000000000, 0x4005bf0a8b145769),
        (0x3fefffffffffffff, 0xc340000000000000, 0x4005bf0a8b14576a),
        (0x4004000000000000, 0x40882e2cce2568ca, 0x7fdd422d2be5dbb6),
        (0x431c4269c893fd34, 0x3fd4000000000000, 0x40ed79ca618b9632),
        (0x3feffffffffffffc, 0x3fdfffffffffffff, 0x3feffffffffffffe),
        (0x3feffffffffffffc, 0xbfdffffffffffffd, 0x3ff0000000000001),
        (0x3feae37ed1670326, 0x3fef967df66a2020, 0x3feaf2f1054bc4b4),
        (0x4000000000000000, 0x408fffffffffffff, 0x7feffffffffffd3a),
        (0x4000000000000000, 0xc090ca0000000000, 0x0000000000000001),
        (0x4000000000000000, 0xc090c800000001b8, 0x0000000000000001),
        (0x4000000000000000, 0xc08ff40000000000, 0x000b504f333f9de6),
        (0xc008000000000000, 0x4044800000000000, 0xc3ffa2a1cf67b5fc),
        (0xbfe0000000000000, 0xc090cc0000000000, 0xfff0000000000000),
        (0x7e37e43c8800759c, 0x3ff07ae147ae147b, 0x7ff0000000000000),
        (0x01a56e1fc2f8f359, 0x3ff11eb851eb851f, 0x00000000000000ca),
        (0x401c000000000000, 0x3fe0000000000000, 0x40052a7fa9d2f8ea),
        (0x3ff6a09e667f3bcd, 0x4000000000000000, 0x4000000000000001),
        (0x3ff8000000000000, 0x4042800000000000, 0x4148feeb4e8ad552),
        (0x4014000000000000, 0xbfd0000000000000, 0x3fe56652116c816c),
        (0x7fefffffffffffff, 0x3ff0000000000001, 0x7ff0000000000000),
        (0x0000000000000001, 0x3fe0000000000000, 0x1e60000000000000),
        (0x0000000000000003, 0x3fefae147ae147ae, 0x00000000000013d3),
        (0x405edd2f1a9fbe77, 0xc01f8f5c28f5c28f, 0x3c8224ec1169f129),
        (0x3feff7ced916872b, 0x41255cc000000000, 0x00c863b98bac5e73),
        (0x3ff000001ad7f29b, 0xc1fa13b860000000, 0x00d14f524d3e7179),
        (0x3ff2000000000000, 0x40b7708000000000, 0x7fa8d8b4b25420fb),
    ];

    /// The portable and run-time functions.
    const BOTH: [fn(f64, f64) -> f64; 2] = [pow, pow_const];

    #[test]
    fn known_values() {
        for (x, y, want) in KNOWN {
            for f in BOTH {
                let got = f(f64::from_bits(x), f64::from_bits(y)).to_bits();
                assert_eq!(
                    got, want,
                    "pow(0x{x:016x}, 0x{y:016x}): got 0x{got:016x}, want 0x{want:016x}"
                );
            }
        }
    }

    #[test]
    fn special_values() {
        let inf = f64::INFINITY;
        let nan = f64::NAN;
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        for f in BOTH {
            let is = |x: f64, y: f64, want: f64| {
                let got = f(x, y).to_bits();
                assert_eq!(got, want.to_bits(), "pow({x:e}, {y:e}): got 0x{got:016x}");
            };
            // y = ±0, x = 1.
            for x in [nan, snan, -inf, -0.0, 0.0, -2.5, 1.0] {
                is(x, 0.0, 1.0);
                is(x, -0.0, 1.0);
            }
            for y in [nan, snan, -inf, inf, -3.0, 0.5] {
                is(1.0, y, 1.0);
            }
            // NaNs, quieted.
            is(snan, 2.0, f64::from_bits(0x7ff8_0000_0000_0001));
            is(2.0, snan, f64::from_bits(0x7ff8_0000_0000_0001));
            is(-1.0, nan, nan);
            is(-inf, nan, nan);
            // Infinite y.
            is(-1.0, inf, 1.0);
            is(-1.0, -inf, 1.0);
            for x in [0.5, -0.5, f64::from_bits(1), 0.0, -0.0] {
                is(x, -inf, inf);
                is(x, inf, 0.0);
            }
            for x in [2.0, -2.0, f64::MAX, -inf, inf] {
                is(x, -inf, 0.0);
                is(x, inf, inf);
            }
            // Zero x.
            is(0.0, -3.0, inf);
            is(-0.0, -3.0, -inf);
            is(-0.0, -2.0, inf);
            is(-0.0, -0.5, inf);
            is(-0.0, -f64::MAX, inf);
            is(-0.0, 3.0, -0.0);
            is(-0.0, 2.0, 0.0);
            is(-0.0, 0.5, 0.0);
            is(0.0, f64::from_bits(1), 0.0);
            // Infinite x.
            is(-inf, -3.0, -0.0);
            is(-inf, -2.0, 0.0);
            is(-inf, -0.5, 0.0);
            is(-inf, 3.0, -inf);
            is(-inf, 2.0, inf);
            is(-inf, 0.5, inf);
            is(inf, -1.0, 0.0);
            is(inf, f64::from_bits(1), inf);
            // Negative x to a finite non-integer.
            for (x, y) in [
                (-2.0, 0.5),
                (-0.5, -2.5),
                (-f64::MAX, f64::from_bits(1)),
                (-1.0, 1.5),
            ] {
                is(x, y, F64_DOMAIN_NAN);
            }
            // Integers at the parity boundary 2^53.
            let odd = 9_007_199_254_740_991.0; // 2^53 - 1
            is(-1.0, odd, -1.0);
            is(-1.0, -odd, -1.0);
            is(-1.0, odd + 1.0, 1.0);
            is(-1.0, 1e300, 1.0);
            // |y| below 2^-64, and from 2^64 up.
            is(2.0, 1e-300, 1.0);
            is(f64::MAX, -1e-20, 1.0);
            is(-2.0, 1e-300, F64_DOMAIN_NAN);
            is(0.5, 18_446_744_073_709_551_616.0, 0.0);
            is(-0.5, -18_446_744_073_709_551_616.0, inf);
            is(-2.0, 1e300, inf);
            is(f64::from_bits(1), -1e300, inf);
            is(f64::from_bits(0x3ff0_0000_0000_0001), 1e20, inf);
            is(f64::from_bits(0x3fef_ffff_ffff_ffff), 1e20, 0.0);
        }
    }

    /// `n 2^e` rounded to `f64`, ties to even, as bits: subnormal results on
    /// the subnormal grid, infinity from `2^1024 (1 - 2^-54)` up. `None`
    /// where the value lies far below the subnormal range.
    fn round_scaled(n: u128, e: i32) -> Option<u64> {
        let bits = 128 - n.leading_zeros() as i32;
        // The unit of the result: of 53 bits, or the subnormal grid.
        let mut unit = (bits - 1 + e - 52).max(-1074);
        let drop = unit - e;
        let mut q = if drop <= 0 {
            n << -drop
        } else if drop < 128 {
            let (q, rem) = (n >> drop, n & ((1 << drop) - 1));
            let half = 1 << (drop - 1);
            if rem > half || (rem == half && q & 1 == 1) {
                q + 1
            } else {
                q
            }
        } else {
            return None;
        };
        if q == 1 << 53 {
            q >>= 1;
            unit += 1;
        }
        // q 2^unit: the biased exponent field is unit + 1075 for q >= 2^52,
        // and the bits are q itself on the subnormal grid.
        Some(if unit + 1075 >= 2047 {
            INF
        } else {
            ((unit + 1074) as u64 * IMPLICIT) + q as u64
        })
    }

    /// `m 2^e` as an `f64`, if it is one.
    fn value(m: u64, e: i32) -> Option<f64> {
        let bits = round_scaled(u128::from(m), e)?;
        let v = f64::from_bits(bits);
        let back = round_scaled(u128::from(m), e);
        // Exact if the value has no bits below its unit.
        let unit = (63 - m.leading_zeros() as i32 + e - 52).max(-1074);
        (bits != INF && back == Some(bits) && (unit <= e || m.trailing_zeros() as i32 >= unit - e))
            .then_some(v)
    }

    /// Checks `pow(±x, y)` against `n 2^e` rounded once, negated for odd
    /// integers `y` and negative `x`.
    fn check(x: f64, y: f64, n: u128, e: i32, odd: bool) {
        let Some(want) = round_scaled(n, e) else {
            return;
        };
        for f in BOTH {
            let got = f(x, y).to_bits();
            assert_eq!(got, want, "pow({x:e}, {y:e}): got 0x{got:016x}");
            let negated = f(-x, y).to_bits();
            if !matches!(parity(y.to_bits() & !SIGN), Parity::NotInteger) {
                let want = if odd { want ^ SIGN } else { want };
                assert_eq!(negated, want, "pow({:e}, {y:e}): got 0x{negated:016x}", -x);
            }
        }
    }

    /// The exponents of `x = M 2^E` in the exact tests: the subnormal range,
    /// around 1, and large.
    const SCALES: [i32; 9] = [-1074, -1060, -540, -60, -5, 0, 3, 90, 400];

    /// Odd `M`, small, and those whose `n`-th powers have 54 bits, so that
    /// `M^n` lies halfway between two `f64` values.
    fn odd_bases(n: u32) -> impl Iterator<Item = u64> {
        let small = (3_u64..200).step_by(2);
        // The least odd M with M^n >= 2^53, by bisection.
        let (mut lo, mut hi) = (1_u64, 1 << 27);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if mid.checked_pow(n).is_some_and(|p| p < 1 << 53) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let ties = (hi | 1..).step_by(2).take(100);
        small.chain(ties)
    }

    /// `round_exact` at the edges of the range and far beyond, where it
    /// clamps the exponent, and `clamp_scale`.
    #[test]
    fn round_exact_far_out() {
        let cases: [(u64, i64, u64); 10] = [
            (1, 0, 0x3ff0_0000_0000_0000),
            (3, -1, 0x3ff8_0000_0000_0000),
            (1, 1023, 0x7fe0_0000_0000_0000),
            (1, 1024, INF),
            (1, 3874, INF),
            (1, 1 << 40, INF),
            (1, -1074, 1),
            (1, -1075, 0),
            (3, -1076, 1),
            (1, -(1 << 40), 0),
        ];
        for (n, scale, want) in cases {
            assert_eq!(round_exact(n, scale).to_bits(), want, "{n} 2^{scale}");
        }
        for scale in [-4200, -4127, -4126, -4125, -3874] {
            assert_eq!(round_exact((1 << 54) - 1, scale).to_bits(), 0, "2^{scale}");
        }
        for scale in [3874, 3875, 4200] {
            assert_eq!(
                round_exact((1 << 54) - 1, scale).to_bits(),
                INF,
                "2^{scale}"
            );
        }
        for (s, want) in [
            (0, 0),
            (-5, -5),
            (1 << 20, 1 << 20),
            ((1 << 20) + 1, 1 << 20),
            (1 << 64, 1 << 20),
            (-(1 << 20), -(1 << 20)),
            (-(1 << 20) - 1, -(1 << 20)),
            (-(1 << 64), -(1 << 20)),
        ] {
            assert_eq!(clamp_scale(s), want, "{s}");
        }
    }

    /// `odd_power` at its limits: `3^34` is the only 34th power of an odd
    /// base below `2^54`, and a tie.
    #[test]
    fn odd_power_limits() {
        assert_eq!(odd_power(3, 34), Some(16_677_181_699_666_569));
        assert_eq!(odd_power(3, 35), None);
        assert_eq!(odd_power(5, 34), None);
        assert_eq!(odd_power(3, 1 << 20), None);
        assert_eq!(odd_power(134_217_727, 2), Some(18_014_398_241_046_529));
        assert_eq!(odd_power(134_217_729, 2), None);
        assert_eq!(odd_power(7, 1), Some(7));
        for e in [-20, 0, 20] {
            let x = 3.0 * p2(e);
            let want = round_exact(16_677_181_699_666_569, 34 * i64::from(e));
            assert_eq!(pow(x, 34.0).to_bits(), want.to_bits(), "{x:e}");
            assert_eq!(pow_const(-x, 34.0).to_bits(), want.to_bits(), "{x:e}");
        }
    }

    /// Integer powers whose results are exact or halfway, of both signs.
    #[test]
    fn exact_integer_powers() {
        let mut ties = 0;
        let n_end = if cfg!(miri) { 3 } else { 35 };
        for n in 2..n_end {
            for m in odd_bases(n) {
                let Some(p) = m.checked_pow(n).filter(|&p| p < 1 << 54) else {
                    continue;
                };
                ties += u32::from(p >= 1 << 53);
                for s in SCALES {
                    let Some(x) = value(m, s) else {
                        continue;
                    };
                    check(x, f64::from(n), u128::from(p), s * n as i32, n % 2 == 1);
                }
            }
        }
        assert!(cfg!(miri) || ties > 300, "{ties}");
    }

    /// Powers of 2 to every exponent that keeps the result exact, and
    /// negative integer powers.
    #[test]
    fn powers_of_two() {
        let step = if cfg!(miri) { 97 } else { 1 };
        for e in (-1074..=1023).step_by(step) {
            let x = value(1, e).unwrap();
            for n in [-3_i32, -2, -1, 1, 2, 3, 7] {
                check(x, f64::from(n), 1, e * n, n % 2 != 0);
            }
            // y = s/e for s with 2^s near the range, where s/e is exact:
            // e y = s exactly.
            if e != 0 {
                for s in (-1080..1030).step_by(31) {
                    let y = f64::from(s) / f64::from(e);
                    let p: Dd = dd::two_prod(y, f64::from(e));
                    if p.hi == f64::from(s)
                        && p.lo == 0.0
                        && let Some(want) = round_scaled(1, s)
                    {
                        for f in BOTH {
                            assert_eq!(f(x, y).to_bits(), want, "pow({x:e}, {y:e})");
                        }
                    }
                }
            }
        }
    }

    /// Roots: `x = N^(2^f) 2^(2^f E)` to `y = Y/2^f` with `Y` odd, exact or
    /// halfway where `N^Y` has at most 54 bits.
    #[test]
    fn exact_roots() {
        let mut ties = 0;
        for f in 1..=5_u32 {
            let k = 1_u32 << f;
            let roots = if cfg!(miri) { 3_u64..9 } else { 3_u64..20_000 };
            for root in roots.step_by(2) {
                let Some(m) = root.checked_pow(k).filter(|&m: &u64| m < 1 << 53) else {
                    break;
                };
                for y_num in (1_u32..64).step_by(2) {
                    let Some(p) = root.checked_pow(y_num).filter(|&p| p < 1 << 54) else {
                        break;
                    };
                    ties += u32::from(p >= 1 << 53);
                    for s in [-40, -1, 0, 2, 9] {
                        let Some(x) = value(m, s * k as i32) else {
                            continue;
                        };
                        let y = f64::from(y_num) / f64::from(k);
                        check(x, y, u128::from(p), s * y_num as i32, false);
                    }
                }
            }
        }
        assert!(cfg!(miri) || ties > 100, "{ties}");
    }

    /// Inexact powers are not taken for exact ones.
    #[test]
    fn inexact_powers() {
        for (x, y) in [
            (3.0, 0.5),
            (2.0, 0.3),
            (9.0, 0.25),
            (3.0, -1.0),
            (5.0, 25.0),
            (0x1_0000_0001_u64 as f64, 2.0),
            (2.0, 1.0 / 3.0),
            (4.0, p2(-60)),
        ] {
            let y_bits: u64 = f64::to_bits(y);
            assert!(
                exact_power(f64::to_bits(x), y_bits).is_none(),
                "{x:e}^{y:e}"
            );
        }
        // 3^-1 is not exact; 2^-1 is.
        assert_eq!(
            exact_power(f64::to_bits(2.0), f64::to_bits(-1.0)),
            Some(0.5)
        );
    }

    /// Random `(x, y)` with `|x|^y` in the range: `x` positive, from all
    /// exponents or within `2^-12` of 1, and `y` uniform among the values
    /// that keep `|t|` below `limit`.
    fn random_pairs(count: u64, limit: f64) -> impl Iterator<Item = (f64, f64)> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state ^ (state >> 29)
        };
        (0..count).filter_map(move |i| {
            let a = next();
            let b = next();
            let x = if i % 4 == 0 {
                // Within 2^-12 of 1, at a distance spread over 32 binades:
                // the reduction's first cell, where |z| reaches 2^-12.68.
                let off = ((a >> 8) & ((1 << 40) - 1)) >> (a >> 59);
                f64::from_bits(if a & 1 == 0 { ONE + off } else { ONE - off })
            } else {
                f64::from_bits(a & 0x7fef_ffff_ffff_ffff)
            };
            let ln = crate::f64::ln(x).abs();
            if x == 1.0 || ln == 0.0 || x == 0.0 {
                return None;
            }
            let u = (b >> 11) as f64 * p2(-52) - 1.0;
            let y = u * limit / ln;
            (y.abs() >= p2(-60)).then_some((x, y))
        })
    }

    /// The fast path's `th` and its result, as [`pow_with`] forms them for
    /// a positive `x`, checking the low parts' bounds on the way.
    macro_rules! fast_parts_with {
        ($x:expr, $y:expr, $two_prod:path, $mul_add:path) => {{
            let (x, y): (f64, f64) = ($x, $y);
            let (vh, vl) = ln_with!(reduce_abs(x.to_bits()), $two_prod, $mul_add);
            let p: Dd = $two_prod(y, vh);
            let (th, tl) = (p.hi, $mul_add(y, vl, p.lo));
            // 1.07 * 2^-26 < 2^-25.9. pow's own inputs give |t| > 2^-118,
            // but the tests also pass subnormal y, where tl underflows.
            assert!(vl.abs() < 1.07 * p2(-26) * vh.abs(), "ln({x:e})");
            let tl_bound = 1.07 * p2(-26) * th.abs();
            assert!(
                th.abs() < p2(-960) || tl.abs() < tl_bound,
                "pow({x:e}, {y:e})"
            );
            (th, exp_with!(th, tl, $two_prod, $mul_add))
        }};
    }

    /// The paths to test: the portable one, and the hardware one where it
    /// runs.
    const PATHS: [bool; 2] = [false, true];

    /// [`fast_parts_with`] on the hardware path if `hw` and it runs here, and
    /// on the portable path otherwise.
    fn fast_parts(x: f64, y: f64, hw: bool) -> (f64, Fast) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        if hw {
            return fast_parts_with!(x, y, two_prod_hw, crate::common::hw::fma);
        }
        let _ = hw;
        fast_parts_with!(x, y, dd::two_prod, mul_add)
    }

    /// The fast path's error relative to the result, measured against 382-bit
    /// fixed point, as a fraction of its bound.
    fn error_ratio(x: f64, y: f64, hw: bool) -> f64 {
        const N: usize = 6;
        let (_, fast) = fast_parts(x, y, hw);
        let (exact, k, _) = pow_fixed_value::<N>(x.to_bits(), y.to_bits());
        // (hi + lo) 2^e against V 2^K, both at the scale 2^K.
        let shift = k - fast.e as i32;
        let hi = fixed::from_f64::<N>(fast.hi, shift);
        let lo = fixed::from_f64::<N>(fast.lo.abs(), shift);
        let approx = if fast.lo >= 0.0 {
            fixed::add(&hi, &lo)
        } else {
            fixed::sub(&hi, &lo)
        };
        let diff = if fixed::less(&approx, &exact) {
            fixed::sub(&exact, &approx)
        } else {
            fixed::sub(&approx, &exact)
        };
        let top = |a: &[u64; N]| {
            a.iter()
                .rev()
                .fold(0.0, |acc, &limb| acc * p2(64) + limb as f64)
        };
        let relative = top(&diff) / top(&exact);
        relative / (fast.err / fast.hi)
    }

    #[test]
    fn fast_path_within_its_bound() {
        for hw in PATHS {
            for limit in [0.5, 40.0, 709.0] {
                let count = if cfg!(miri) { 8 } else { 1 << 13 };
                let mut worst = 0.0_f64;
                for (x, y) in random_pairs(count, limit) {
                    worst = worst.max(error_ratio(x, y, hw));
                }
                assert!(worst < 0.5, "{hw} {limit}: {worst}");
                assert!(cfg!(miri) || worst > 0.01, "{hw} {limit}: {worst}");
            }
        }
    }

    /// The bound handed to the rounding test covers the error analysis':
    /// `2^-75.83 |t| + 2^-77.37` relative on the portable path (less on the
    /// hardware path), under `1.14 * 2^-76 |th| + 0.8 * 2^-77`, with the
    /// test's own margin under `2^-80`. The errors measured above stay far
    /// below the `|t|` term, which allows for the logarithm's worst case.
    #[test]
    fn bound_covers_the_analysis() {
        let count = if cfg!(miri) { 8 } else { 1 << 10 };
        for hw in PATHS {
            for limit in [0.5, 40.0, 709.0] {
                for (x, y) in random_pairs(count, limit) {
                    let (th, fast) = fast_parts(x, y, hw);
                    let analysis = (1.14 * p2(-76) * th.abs() + 0.8 * p2(-77) + p2(-80)) * fast.hi;
                    assert!(fast.err >= analysis, "pow({x:e}, {y:e})");
                }
            }
        }
    }

    /// The fast path decides all but a few random inputs: about one in 2^13
    /// with `|t|` uniform up to 709.
    #[test]
    fn fast_path_decides() {
        let count = if cfg!(miri) { 64 } else { 1 << 16 };
        for hw in PATHS {
            let mut failed = 0;
            for (x, y) in random_pairs(count, 709.0) {
                let (_, fast) = fast_parts(x, y, hw);
                failed += u32::from(round_fast(fast).is_none());
            }
            assert!(
                cfg!(miri) || u64::from(failed) <= count / 1024,
                "{hw} {failed}"
            );
        }
    }

    /// Where the fast path decides, the accurate path agrees with it, and
    /// where the 126-bit level decides, the 382-bit level agrees.
    #[test]
    fn accurate_agrees_with_fast_path() {
        let count = if cfg!(miri) { 8 } else { 1 << 12 };
        for limit in [1.0, 709.0] {
            for (x, y) in random_pairs(count, limit) {
                let (ax, uy) = (x.to_bits(), y.to_bits());
                let narrow = pow_fixed::<2>(ax, uy);
                let wide = pow_fixed::<6>(ax, uy);
                assert!(wide.1, "pow({x:e}, {y:e})");
                if narrow.1 {
                    assert_eq!(narrow.0, wide.0, "pow({x:e}, {y:e})");
                }
                let got = accurate(ax, uy).to_bits();
                for hw in PATHS {
                    if let Some(r) = round_fast(fast_parts(x, y, hw).1) {
                        assert_eq!(got, r.to_bits(), "pow({x:e}, {y:e})");
                        assert_eq!(wide.0, r.to_bits(), "pow({x:e}, {y:e})");
                    }
                }
            }
        }
    }

    /// The accurate path agrees with the fast path where `x` or `y` is
    /// subnormal: exact roots of subnormal `x` among them, and `|t|` far
    /// below the unit for subnormal `y`. `pow` sends neither there, as the
    /// fast path decides them, but `powi` calls the accurate path directly.
    #[test]
    fn accurate_at_subnormal_inputs() {
        let subnormal = [
            1_u64,
            3,
            9,
            0x0001_2345_6789_abcd,
            0x0008_0000_0000_0000,
            0x000f_ffff_ffff_ffff,
        ];
        let mut decided = 0;
        let mut check = |x: f64, y: f64| {
            for hw in PATHS {
                if let Some(r) = round_fast(fast_parts(x, y, hw).1) {
                    let got = accurate(x.to_bits(), y.to_bits());
                    assert_eq!(got.to_bits(), r.to_bits(), "pow({x:e}, {y:e})");
                    decided += 1;
                }
            }
        };
        for &x in &subnormal {
            for y in [0.5, 0.25, 0.125, 0.75, 0.9, 1e-3, -0.5, -0.25, -1e-3] {
                check(f64::from_bits(x), y);
            }
        }
        for &y in &subnormal {
            for x in [2.0, 3.0, 0.5, 1e300, 1e-300, f64::from_bits(1)] {
                check(x, f64::from_bits(y));
                check(x, -f64::from_bits(y));
            }
        }
        assert!(decided > 100, "{decided}");
    }

    /// The accurate path agrees with the fast path on perfect powers to
    /// negative fractional exponents, `N^(2^f)` to `-Y/2^f`: rational
    /// results `N^-Y`, never exact, which the fast path can fail to decide
    /// where `N^Y` is large.
    #[test]
    fn accurate_at_negative_roots() {
        let mut decided = 0;
        for f in 1..=3_u32 {
            for n in (3_u64..if cfg!(miri) { 9 } else { 301 }).step_by(2) {
                let Some(x) = n.checked_pow(1 << f).filter(|&v| v < 1 << 53) else {
                    continue;
                };
                for y_num in [1, 3, 5] {
                    let y = -f64::from(y_num) * p2(-(f as i32));
                    let x = x as f64;
                    for hw in PATHS {
                        if let Some(r) = round_fast(fast_parts(x, y, hw).1) {
                            let got = accurate(x.to_bits(), y.to_bits());
                            assert_eq!(got.to_bits(), r.to_bits(), "pow({x:e}, {y:e})");
                            decided += 1;
                        }
                    }
                }
            }
        }
        assert!(cfg!(miri) || decided > 500, "{decided}");
    }

    /// The run-time and portable functions agree on random inputs of both
    /// signs.
    #[test]
    fn paths_agree() {
        let count = if cfg!(miri) { 16 } else { 1 << 16 };
        for (i, (x, y)) in random_pairs(count, 720.0).enumerate() {
            let (x, y) = if i % 3 == 0 {
                (-x, (y as i64) as f64)
            } else {
                (x, y)
            };
            assert_eq!(
                pow(x, y).to_bits(),
                pow_const(x, y).to_bits(),
                "pow({x:e}, {y:e})"
            );
        }
    }

    #[test]
    fn is_const() {
        const P: f64 = pow_const(2.0, 10.0);
        const R: f64 = pow_const(9.0, 0.5);
        assert_eq!(P, 1024.0);
        assert_eq!(R, 3.0);
    }
}
