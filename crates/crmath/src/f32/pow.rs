//! The power function, `x^y` for `f32` `x` and `y`.
//!
//! `|x|^y = 2^t` with `t = y log2|x|`. The fast path computes `log2|x|` as a
//! double-double with [`log2`](super::log2)'s reduction and tables, within
//! `2^-58.2` relative, forms `t` as an unevaluated sum `th + tl`, and
//! evaluates `2^t` with [`exp2`](super::exp2)'s table and a polynomial, within
//! `2^-48.2` relative in all, followed by the rounding test.
//!
//! The function has 2^64 inputs, so no exhaustive run can show that one
//! accurate path decides every rounding. Where the rounding test fails, exact
//! and halfway results are detected and formed exactly; every other input
//! follows Ziv's strategy, as for [`atan2`](super::atan2): `x^y` is computed
//! in integer fixed point from the exact inputs, with a proven error bound
//! and a rounding test of its own, first with 190 fractional bits and, if
//! that test fails, with 382. See `docs/functions/f32-pow.md`.

use super::exp::{fast, pow2, scaled_table};
use super::tables::log2::{L, R, SPLIT};
use super::tables::pow::{C1_A, C1_B, EXP_P, LOG_Q};
use crate::common::fixed;
use crate::common::fixed_math::{self, atanh_series};
use crate::common::fixed_tables::{INV_LN2_FIX, LN_ANCHOR_FIX};
use crate::common::round::f32_if_tested;
use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
use crate::common::{hw_or_portable, with_hw};

/// Relative error bound of the fast path's `2^t` before the final rounding:
/// under `2^-48.2` (see the docs). The test uses `2^-47`.
const FAST_REL_ERR_LOG2: u32 = 47;

/// The bits of `+inf`.
const INF: u32 = 0x7f80_0000;

/// The bits of `1.0`.
const ONE: u32 = 0x3f80_0000;

/// The sign bit of an `f32`.
const SIGN: u32 = 0x8000_0000;

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns `x^y`, correctly rounded.
///
/// Replaces [`f32::powf`](https://doc.rust-lang.org/std/primitive.f32.html#method.powf):
/// `x.powf(y)` becomes `pow(x, y)`. [`pow_const`] is the same function as a
/// `const fn`, with the same result for every input. For an integer exponent
/// held as an `i32`, [`powi`](super::powi) is correctly rounded too.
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
/// | finite, negative | finite, not an integer | NaN (domain error, `0x7fc0_0000`) |
///
/// These follow C23 (IEEE 754 leaves `pow(1, NaN)`, `pow(NaN, 0)` and
/// `pow(-1, ±inf)` open). For finite negative `x` and an integer `y`, the
/// result is `|x|^y`, negated for odd `y`. It overflows to infinity from
/// `2^128 (1 - 2^-25)` and rounds to zero at `2^-150` and below. It is exact
/// wherever `x^y` is an `f32` value, and where `x^y` is exactly halfway
/// between two, it rounds to even.
///
/// # Method
///
/// `log2|x|` from a 128-entry table and a degree-7 polynomial, in
/// double-double; `t = y log2|x|` as the sum of a high part and a small
/// low one; `2^t` from a 64-entry table and a degree-4 polynomial; then the
/// rounding test. Where it fails, exact and halfway results are formed
/// exactly, and other inputs go to integer fixed point at 190, then 382
/// fractional bits, each with a rounding test. On AArch64 the fast path uses
/// the hardware's fused multiply-add.
#[must_use]
#[inline]
pub fn pow(x: f32, y: f32) -> f32 {
    hw_or_portable!(pow_hw(x, y), pow_portable(x, y))
}

/// Returns `x^y`, correctly rounded, as a `const fn`.
///
/// The same function as [`pow`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`pow`] runs on targets without the hardware instructions [`pow`] can use.
#[must_use]
#[inline]
pub const fn pow_const(x: f32, y: f32) -> f32 {
    pow_portable(x, y)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `x^y` with the polynomial evaluations `$log_lo` and `$exp` and the
/// product `$times`, so that both paths spell the same operations in the
/// same order.
macro_rules! pow_with {
    ($x:expr, $y:expr, $log_lo:path, $times:path, $exp:path) => {{
        let (x, y): (f32, f32) = ($x, $y);
        let ux = x.to_bits();
        let ax = ux & !SIGN;
        let ay = y.to_bits() & !SIGN;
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
                None => F32_DOMAIN_NAN,
                Some(sign) => {
                    let (hi, lo) = log2_with!(ax, $log_lo);
                    let (th, tl) = $times(y, hi, lo);
                    if th >= 129.0 {
                        // t > 128.99: past the overflow boundary.
                        flip(f32::INFINITY, sign)
                    } else if th <= -151.0 {
                        // t < -150.99: below 2^-150, which rounds to 0.
                        flip(0.0, sign)
                    } else {
                        // k = round(64 th), and 2^t = 2^(k/64) 2^z. The sign
                        // goes on the scale 2^(k/64), off the chain of
                        // dependent operations.
                        let (shifted, z) = reduce_t(th, tl);
                        let s = scaled_table(shifted.to_bits());
                        let s = f64::from_bits(s.to_bits() ^ ((sign as u64) << 32));
                        let r = $exp(s, z, &EXP_P);
                        match f32_if_tested::<FAST_REL_ERR_LOG2>(r) {
                            Some(result) => result,
                            None => flip(accurate(ax, y.to_bits()), sign),
                        }
                    }
                }
            }
        }
    }};
}

/// `log2|x|` as an unevaluated sum `(hi, lo)`, for the bits `ax` of a finite
/// nonzero `|x|`, with `$log_lo` evaluating the small part of
/// `log2(1 + z)`.
macro_rules! log2_with {
    ($ax:expr, $log_lo:path) => {{
        let (m, i, big_e) = reduce($ax);
        // Exact: m R[i] has at most 24 + 24 significant bits.
        let z = m * R[i] - 1.0;
        // log2(1 + z) = C1_A z + (C1_B z + z^2 Q(z)), the first term exact
        // (z has at most 40 significant bits, C1_A 13).
        let p_hi = C1_A * z;
        let p_lo = $log_lo(z);
        let (l_hi, l_lo) = L[i];
        // E + L[i].hi + p_hi with the two roundings' errors, by Fast2Sum:
        // |E| >= 1 > |L[i].hi| unless E = 0, and |s| > |p_hi| unless s = 0;
        // a zero first operand makes either sum exact.
        let s = big_e + l_hi;
        let e0 = (big_e - s) + l_hi;
        let sum = s + p_hi;
        let e1 = (s - sum) + p_hi;
        // p_lo, the last term ready, joins by a third Fast2Sum
        // (|p_lo| < |sum| / 2^7), and the errors, all within a few units of
        // hi's last place, gather in lo: |lo| < 3 ulp(hi), which `times`
        // relies on.
        let hi = sum + p_lo;
        (hi, ((sum - hi) + p_lo) + ((e0 + e1) + l_lo))
    }};
}

#[inline(always)]
const fn pow_portable(x: f32, y: f32) -> f32 {
    pow_with!(x, y, log_lo, times, fast)
}

with_hw! {
    /// [`pow_portable`] with the polynomials evaluated with fused
    /// multiply-add.
    #[inline(always)]
    fn pow_hw(x: f32, y: f32) -> f32 {
        use super::exp::fast_hw;
        pow_with!(x, y, log_lo_hw, times_hw, fast_hw)
    }

    /// `t = y (hi + lo)` as `(th, tl)` with `th = RN(y hi)`, whose error the
    /// fused multiply-add gives exactly: `|tl| < 2^-50 |t|`, and `tl` rounds
    /// twice, to within `2^-102 |t|`.
    #[inline(always)]
    fn times_hw(y: f32, hi: f64, lo: f64) -> (f64, f64) {
        use crate::common::hw::fma;
        let y = y as f64;
        let th = y * hi;
        (th, fma(y, hi, -th) + y * lo)
    }

    /// [`log_lo`] with fused multiply-add.
    #[inline(always)]
    fn log_lo_hw(z: f64) -> f64 {
        use crate::common::hw::fma;
        let z2 = z * z;
        let z4 = z2 * z2;
        let high = fma(z2, fma(LOG_Q[5], z, LOG_Q[4]), fma(LOG_Q[3], z, LOG_Q[2]));
        let low = fma(z2, fma(LOG_Q[1], z, LOG_Q[0]), C1_B * z);
        fma(z4, high, low)
    }
}

/// `C1_B z + z^2 (c2 + c3 z + ... + c7 z^5)`, the part of `log2(1 + z)`
/// after `C1_A z`, by Estrin's scheme: `(C1_B z + z^2 (c2 + c3 z)) +
/// z^4 ((c4 + c5 z) + z^2 (c6 + c7 z))`, three levels after `z^2`.
#[inline(always)]
const fn log_lo(z: f64) -> f64 {
    let z2 = z * z;
    let z4 = z2 * z2;
    let high = (LOG_Q[2] + LOG_Q[3] * z) + z2 * (LOG_Q[4] + LOG_Q[5] * z);
    let low = C1_B * z + z2 * (LOG_Q[0] + LOG_Q[1] * z);
    low + z4 * high
}

/// `(m, i, E)` with `|x| = 2^e m`, `m` in `[1, 2)`, `i` the leading 7 fraction
/// bits of `m`, and `E = e`, or `e + 1` for `i >= SPLIT`, as in `log2`: then
/// `log2|x| = E + L[i] + log2(1 + z)` with `z = m R[i] - 1`.
#[inline(always)]
const fn reduce(ax: u32) -> (f64, usize, f64) {
    let (e, frac) = if ax >= 0x0080_0000 {
        #[allow(clippy::cast_possible_wrap, reason = "ax >> 23 < 255")]
        let e = ((ax >> 23) as i32).wrapping_sub(127);
        (e, ax & 0x007f_ffff)
    } else {
        // Subnormal: shift the leading bit to bit 23.
        let shift = ax.leading_zeros().wrapping_sub(8);
        #[allow(clippy::cast_possible_wrap, reason = "shift < 24")]
        let e = (-126_i32).wrapping_sub(shift as i32);
        (e, (ax << shift) & 0x007f_ffff)
    };
    let i = (frac >> 16) as usize;
    let m = f64::from_bits(0x3ff0_0000_0000_0000 | (frac as u64) << 29);
    let big_e = if i >= SPLIT { e.wrapping_add(1) } else { e };
    (m, i, big_e as f64)
}

/// `t = y (hi + lo)` as `(th, tl)`, `th` exact: `hi`'s leading 29 significant
/// bits `hi1` times the 24 of `y` fit in binary64, and the rest,
/// `y (hi2 + lo)`, is under `2^-27.9 |t|` (with `|lo| < 3 ulp(hi)`) and
/// rounds twice, to within `2^-80 |t|`.
#[inline(always)]
const fn times(y: f32, hi: f64, lo: f64) -> (f64, f64) {
    let hi1 = f64::from_bits(hi.to_bits() & !((1_u64 << 24) - 1));
    let hi2 = hi - hi1;
    let y = y as f64;
    (y * hi1, y * (hi2 + lo))
}

/// `1.5 * 2^46`, whose binary64 neighbours are `2^-6` apart. For `|t| < 2^45`,
/// `t + SHIFT_64THS` is `t` rounded to the nearest multiple of 1/64, ties to
/// even, plus `SHIFT_64THS`, and its bits less those of `SHIFT_64THS` are
/// `k = round(64 t)`, as [`scaled_table`] reads them.
const SHIFT_64THS: f64 = 105_553_116_266_496.0;

// As for exp's shifts: no bits of the shift's own in the low 6 bits, or in
// bits 6 to 17, which `scaled_table` moves to the exponent field.
const _: () = {
    let b = SHIFT_64THS.to_bits();
    assert!(SHIFT_64THS == 1.5 * (1_u64 << 46) as f64);
    assert!(b & 63 == 0 && (b >> 6) & 0xfff == 0);
};

/// `k = round(64 th)`, in the low bits of `shifted = th + SHIFT_64THS`, and
/// `z = (th - k/64) + tl`, so that `2^t = 2^(k/64) 2^z` with
/// `|z| <= 1/128 + |tl|`. `k/64` and `th - k/64` are exact.
#[inline(always)]
const fn reduce_t(th: f64, tl: f64) -> (f64, f64) {
    let shifted = th + SHIFT_64THS;
    (shifted, (th - (shifted - SHIFT_64THS)) + tl)
}

/// `v` with `sign` (0 or the sign bit) applied.
#[inline(always)]
const fn flip(v: f32, sign: u32) -> f32 {
    f32::from_bits(v.to_bits() ^ sign)
}

/// Whether a finite nonzero `|y|`, with bits `ay`, is an integer, and if so
/// whether it is odd.
enum Parity {
    NotInteger,
    Odd,
    Even,
}

#[inline(always)]
const fn parity(ay: u32) -> Parity {
    let field = ay >> 23;
    if field < 127 {
        // 0 < |y| < 1.
        return Parity::NotInteger;
    }
    if field >= 151 {
        // |y| >= 2^24, a multiple of 2.
        return Parity::Even;
    }
    // |y| = sig 2^(field - 150), with 150 - field fraction bits.
    let fraction_bits = 150_u32.wrapping_sub(field);
    let sig = (ay & 0x007f_ffff) | 0x0080_0000;
    if sig & ((1_u32 << fraction_bits).wrapping_sub(1)) != 0 {
        Parity::NotInteger
    } else if (sig >> fraction_bits) & 1 != 0 {
        Parity::Odd
    } else {
        Parity::Even
    }
}

/// `x^y` where `x` or `y` is zero, infinite or NaN.
#[cold]
#[inline(never)]
const fn special(x: f32, y: f32) -> f32 {
    let ux = x.to_bits();
    let uy = y.to_bits();
    let ax = ux & !SIGN;
    let ay = uy & !SIGN;
    if ay == 0 || ux == ONE {
        return 1.0;
    }
    if ax > INF {
        return quiet_f32(x);
    }
    if ay > INF {
        return quiet_f32(y);
    }
    let y_negative = uy & SIGN != 0;
    if ay == INF {
        if ax == ONE {
            return 1.0;
        }
        // |x|^(+inf) is +inf above 1 and +0 below; -inf the reverse.
        return if (ax > ONE) != y_negative {
            f32::INFINITY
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
        f32::INFINITY
    } else {
        0.0
    };
    flip(magnitude, sign)
}

// ---------------------------------------------------------------------------
// Accurate path
// ---------------------------------------------------------------------------

/// `|x|^y` where the fast path's rounding test failed, for the bits `ax` of a
/// finite nonzero `|x|` and `uy` of a finite nonzero `y`, with `|y log2|x||`
/// under 151: exactly for exact and halfway results, and otherwise from
/// [`pow_fixed`] at 190 fractional bits, or at 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(ax: u32, uy: u32) -> f32 {
    if let Some(exact) = exact_power(ax, uy) {
        // The exact value has at most 25 significant bits and lies within a
        // factor of about 2 of [2^-150, 2^128]: rounding it once is the
        // answer, ties to even included.
        #[allow(clippy::cast_possible_truncation, reason = "the final rounding")]
        let result = exact as f32;
        return result;
    }
    let (bits, decided) = pow_fixed::<3>(ax, uy);
    let bits = if decided {
        bits
    } else {
        // Undecided at this level too only if the result is within about
        // 2^-340 of a midpoint; see the docs.
        pow_fixed::<6>(ax, uy).0
    };
    f32::from_bits(bits)
}

/// `(M, E)` with `a = M 2^E` and `M` odd, for the bits `a` of a positive finite
/// nonzero `f32`.
#[inline(always)]
const fn odd_parts(a: u32) -> (u32, i32) {
    let field = a >> 23;
    let (sig, e) = if field == 0 {
        (a, -149_i32)
    } else {
        #[allow(clippy::cast_possible_wrap, reason = "field < 256")]
        let e = (field as i32).wrapping_sub(150);
        ((a & 0x007f_ffff) | 0x0080_0000, e)
    };
    let zeros = sig.trailing_zeros();
    #[allow(clippy::cast_possible_wrap, reason = "zeros < 24")]
    let e = e.wrapping_add(zeros as i32);
    (sig >> zeros, e)
}

/// `sqrt(n)` if `n` is a perfect square, else `None`.
const fn exact_sqrt(n: u32) -> Option<u32> {
    // Digit by digit: res is floor(sqrt(n)) and rem = n - res^2 at the end.
    let mut rem = n;
    let mut res: u32 = 0;
    let mut bit: u32 = 1 << 30;
    while bit > rem {
        bit >>= 2;
    }
    while bit != 0 {
        let trial = res.wrapping_add(bit);
        if rem >= trial {
            rem = rem.wrapping_sub(trial);
            res = (res >> 1).wrapping_add(bit);
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    if rem == 0 { Some(res) } else { None }
}

/// Whether `2^scale` is near enough the `f32` range to be a result here; a
/// generous bound, which also keeps every value [`exact_power`] forms a normal
/// binary64.
const fn in_scale(scale: i64) -> bool {
    -400 <= scale && scale <= 400
}

/// `base^n 2^scale` if `base^n < 2^25`, for odd `base >= 3` and `n >= 1`; else
/// `None`. `scale` places the value within binary64's normal range.
const fn odd_power(base: u32, n: i64, scale: i64) -> Option<f64> {
    if n < 1 || !in_scale(scale) {
        return None;
    }
    let mut power: u64 = 1;
    let mut i = 0;
    while i < n {
        power = power.wrapping_mul(base as u64);
        if power >= 1 << 25 {
            return None;
        }
        i = i.wrapping_add(1);
    }
    #[allow(clippy::cast_precision_loss, reason = "under 2^25, exact")]
    Some(power as f64 * pow2(scale))
}

/// `|x|^y` exactly, if it is exact or halfway between two `f32` values; `None`
/// if it is neither.
///
/// With `|x| = M 2^E` and `|y| = Y 2^F`, `M` and `Y` odd: if `F >= 0`, `y` is
/// an integer `n`, and `x^n = M^n 2^(E n)` is a power of 2 for `M = 1`, and
/// otherwise exact or halfway only if `n >= 1` and `M^n < 2^25`. If `F < 0`,
/// `x^y` is rational only if `M` is a perfect `2^-F`-th power `N^(2^-F)` and
/// `2^-F` divides `E Y` (for `M > 1`, `E`): then `x^y = N^(+-Y) 2^(E y)`,
/// exact or halfway for `N = 1`, and for `N > 1` only if `y > 0` and
/// `N^Y < 2^25`, which needs `-F <= 3` (`3^16 > 2^24 > M`).
const fn exact_power(ax: u32, uy: u32) -> Option<f64> {
    let (m, e) = odd_parts(ax);
    let (my, fy) = odd_parts(uy & !SIGN);
    let y_negative = uy & SIGN != 0;
    let my = my as i64;
    let e = e as i64;
    if fy >= 0 {
        // An integer y = ±my 2^fy. From 2^10 up, x^y is near the range only
        // for M = 1 and E = 0, that is x = 1, which never comes here, and
        // M^n is too large for M >= 3.
        if fy > 10 {
            return None;
        }
        let n = my << fy;
        let n = if y_negative { n.wrapping_neg() } else { n };
        if m == 1 {
            let scale = e.wrapping_mul(n);
            return if in_scale(scale) {
                Some(pow2(scale))
            } else {
                None
            };
        }
        return odd_power(m, n, e.wrapping_mul(n));
    }
    let f = fy.wrapping_neg() as u32;
    let ey = e.wrapping_mul(if y_negative { my.wrapping_neg() } else { my });
    if f >= 40 || ey & ((1_i64 << f).wrapping_sub(1)) != 0 {
        // E y is not an integer (E Y < 2^32 in magnitude).
        return None;
    }
    let scale = ey >> f;
    if m == 1 {
        return if in_scale(scale) {
            Some(pow2(scale))
        } else {
            None
        };
    }
    if f > 3 || y_negative {
        return None;
    }
    let mut root = m;
    let mut i = 0;
    while i < f {
        root = match exact_sqrt(root) {
            Some(r) => r,
            None => return None,
        };
        i = i.wrapping_add(1);
    }
    odd_power(root, my, scale)
}

/// The error bound of [`pow_fixed`]'s value, in units of its last place:
/// `FIXED_ERR_PER_Y` per unit of `ceil(|y|)` and [`FIXED_ERR_BASE`] more. The
/// error analysis gives under `19 |y| + 213`.
const FIXED_ERR_PER_Y: u64 = 32;

/// See [`FIXED_ERR_PER_Y`].
const FIXED_ERR_BASE: u64 = 512;

/// `|x|^y` in `N`-limb fixed point, for the bits `ax` of a finite nonzero
/// `|x| != 1` and `uy` of a finite nonzero `y` with `|y log2|x|| < 152`: the
/// bits of its rounding to `f32`, and whether every value within the error
/// bound rounds the same way.
///
/// `|x| = m 2^e` with `m` in `[1, 2)`, and for the anchor `a = k/16` nearest
/// `m`, `ln(m) = ln(a) + 2 atanh(s)` with the exact rational
/// `s = (m - a)/(m + a)`, `|s| <= 2^-6`. Then `|t| = |y| |e + log2(m)|` is
/// split into an integer and a fraction, so `|x|^y = 2^K 2^f` with `f` in
/// `[0, 1)`, and `2^f = e^(j/16) e^g` for `f ln(2) = j/16 + g`.
const fn pow_fixed<const N: usize>(ax: u32, uy: u32) -> (u32, bool) {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let frac_bits = fixed::frac_bits::<N>() as u32;
    let top = N.wrapping_sub(1);
    // |x| = m 2^e with m = mx / 2^23.
    let (mx, e) = {
        let field = ax >> 23;
        if field == 0 {
            let shift = ax.leading_zeros().wrapping_sub(8);
            #[allow(clippy::cast_possible_wrap, reason = "shift < 24")]
            let e = (-126_i32).wrapping_sub(shift as i32);
            (ax << shift, e)
        } else {
            #[allow(clippy::cast_possible_wrap, reason = "field < 256")]
            let e = (field as i32).wrapping_sub(127);
            ((ax & 0x007f_ffff) | 0x0080_0000, e)
        }
    };
    // ln(m) = ln(k/16) + 2 atanh(s), s = (mx - k 2^19)/(mx + k 2^19).
    let k = (mx.wrapping_add(1 << 18)) >> 19;
    let anchor = (k as u64) << 19;
    let mx = mx as u64;
    let (num, below) = if mx >= anchor {
        (mx.wrapping_sub(anchor), false)
    } else {
        (anchor.wrapping_sub(mx), true)
    };
    let s = fixed::ratio::<N>(num, mx.wrapping_add(anchor));
    let atanh = fixed::mul(&s, &atanh_series(&fixed::mul(&s, &s)));
    let twice = fixed::add(&atanh, &atanh);
    let ln_a = fixed::truncate::<N>(&LN_ANCHOR_FIX[k.wrapping_sub(16) as usize]);
    let ln_m = if below {
        fixed::sub(&ln_a, &twice)
    } else {
        fixed::add(&ln_a, &twice)
    };
    let log2_m = fixed::mul(&ln_m, &fixed::truncate::<N>(&INV_LN2_FIX));
    // |log2|x|| = whole + part, with part in [0, 1).
    #[allow(clippy::cast_sign_loss, reason = "the sign is tested")]
    let (whole, part, log_negative) = if e >= 0 {
        (e as u64, log2_m, false)
    } else if fixed::is_zero(&log2_m) {
        (e.wrapping_neg() as u64, log2_m, true)
    } else {
        (
            e.wrapping_neg().wrapping_sub(1) as u64,
            fixed::sub(&fixed::one::<N>(), &log2_m),
            true,
        )
    };
    // |y| = my 2^fy, my odd.
    let (my, fy) = odd_parts(uy & !SIGN);
    let t_negative = log_negative != (uy & SIGN != 0);
    // my (whole + part), exactly, as an integer and a fraction.
    let (product, carry) = fixed::mul_small(&part, my as u64);
    let mut frac = product;
    frac[top] &= (1 << 62) - 1;
    let int = ((carry << 2) | (product[top] >> 62)).wrapping_add(whole.wrapping_mul(my as u64));
    // Times 2^fy: |t| = int + frac. Near the range, |t| < 152, so fy <= 31
    // when it is positive (my 2^fy < 2^31.5).
    let (int, frac) = if fy >= 0 {
        #[allow(clippy::cast_sign_loss, reason = "fy >= 0")]
        let up = if fy > 40 { 40 } else { fy as u32 };
        let carried = fixed::shr(&frac, frac_bits.wrapping_sub(up))[0];
        let mut moved = fixed::shl(&frac, up);
        moved[top] &= (1 << 62) - 1;
        let shifted = if int > u64::MAX >> up {
            u64::MAX
        } else {
            (int << up) | carried
        };
        (shifted, moved)
    } else {
        #[allow(clippy::cast_sign_loss, reason = "fy < 0")]
        let down = fy.wrapping_neg() as u32;
        let (high, low) = if down >= 64 {
            (0, int)
        } else {
            (int >> down, int & ((1_u64 << down).wrapping_sub(1)))
        };
        let mut low_limbs = [0; N];
        low_limbs[0] = low;
        let low_frac = if down <= frac_bits {
            fixed::shl(&low_limbs, frac_bits.wrapping_sub(down))
        } else {
            fixed::shr(&low_limbs, down.wrapping_sub(frac_bits))
        };
        (high, fixed::add(&fixed::shr(&frac, down), &low_frac))
    };
    // |x|^y = 2^big_k 2^f.
    if int > 200 {
        return if t_negative { (0, true) } else { (INF, true) };
    }
    #[allow(clippy::cast_possible_truncation, reason = "int <= 200")]
    let int = int as i32;
    let (big_k, f) = if !t_negative {
        (int, frac)
    } else if fixed::is_zero(&frac) {
        (int.wrapping_neg(), frac)
    } else {
        (
            int.wrapping_neg().wrapping_sub(1),
            fixed::sub(&fixed::one::<N>(), &frac),
        )
    };
    let value = fixed_math::exp2_frac(&f);
    // ceil(|y|), at least 1.
    let y_ceil = if fy >= 0 {
        #[allow(clippy::cast_sign_loss, reason = "fy >= 0")]
        let up = if fy > 32 { 32 } else { fy as u32 };
        (my as u64) << up
    } else {
        #[allow(clippy::cast_sign_loss, reason = "fy < 0")]
        let down = fy.wrapping_neg() as u32;
        (if down >= 32 { 0 } else { (my >> down) as u64 }).wrapping_add(1)
    };
    let err = y_ceil
        .wrapping_mul(FIXED_ERR_PER_Y)
        .wrapping_add(FIXED_ERR_BASE);
    let (lo, lo_tie) = fixed::round_f32(&fixed::sub_units(&value, err), big_k);
    let (hi, hi_tie) = fixed::round_f32(&fixed::add_units(&value, err), big_k);
    let (bits, _) = fixed::round_f32(&value, big_k);
    (bits, lo == hi && !lo_tie && !hi_tie)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// `log2(1 + z) - C1_A z`, the part [`log_lo`] approximates, for the
    /// reduced `z`: `C1_B z + (ln(1 + z) - z) / ln 2` with the series in
    /// binary64, within about 2^-60 `|z|`.
    fn log_lo_reference(z: f64) -> f64 {
        let mut s = 0.0;
        for n in (2..16).rev() {
            let term = 1.0 / f64::from(n);
            s = (if n % 2 == 0 { -term } else { term }) + z * s;
        }
        C1_B * z + core::f64::consts::LOG2_E * (z * z * s)
    }

    /// The `log2(1 + z)` polynomial is within its error analysis's bound,
    /// under 2^-58.1 `|z|` for the evaluation and 2^-60.69 relative for the
    /// approximation, here tested against 2^-57 `|z|` over the whole range of
    /// `z`, whose ends are where the high terms matter most.
    #[test]
    fn log_polynomial_within_its_bound() {
        let step = if cfg!(miri) { 97 } else { 1 };
        for k in (-(1_i32 << 12)..(1 << 13)).step_by(step) {
            let z = f64::from(k) * exact_pow2(-20);
            let want = log_lo_reference(z);
            let bound = exact_pow2(-57) * z.abs();
            let got = log_lo(z);
            assert!((got - want).abs() <= bound, "log_lo({z:e})");
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            assert!((log_lo_hw(z) - want).abs() <= bound, "log_lo_hw({z:e})");
        }
    }

    #[test]
    fn special_values() {
        let nan = f32::from_bits(0x7fa0_0001);
        let inf = f32::INFINITY;
        for f in [pow, pow_const] {
            for x in [nan, 0.0, -0.0, inf, -inf, -2.5, 1.0] {
                assert_eq!(f(x, 0.0), 1.0);
                assert_eq!(f(x, -0.0), 1.0);
            }
            for y in [nan, 0.0, inf, -inf, -2.5, 3.0] {
                assert_eq!(f(1.0, y), 1.0);
            }
            assert_eq!(f(nan, 2.0).to_bits(), 0x7fe0_0001);
            assert_eq!(f(2.0, nan).to_bits(), 0x7fe0_0001);
            assert_eq!(f(-1.0, nan).to_bits(), 0x7fe0_0001);
            assert_eq!(f(-1.0, inf), 1.0);
            assert_eq!(f(-1.0, -inf), 1.0);
            let cases: [(f32, f32, f32); 26] = [
                (0.5, -inf, inf),
                (-0.5, inf, 0.0),
                (2.0, -inf, 0.0),
                (-2.0, inf, inf),
                (0.0, -3.0, inf),
                (-0.0, -3.0, -inf),
                (-0.0, -2.0, inf),
                (-0.0, -0.5, inf),
                (-0.0, -inf, inf),
                (0.0, 3.0, 0.0),
                (-0.0, 3.0, -0.0),
                (-0.0, 2.0, 0.0),
                (-0.0, 0.5, 0.0),
                (-0.0, inf, 0.0),
                (-inf, -3.0, -0.0),
                (-inf, -2.0, 0.0),
                (-inf, -0.5, 0.0),
                (-inf, 3.0, -inf),
                (-inf, 2.0, inf),
                (-inf, 0.5, inf),
                (inf, -0.5, 0.0),
                (inf, 0.5, inf),
                (-1.0, 3.0, -1.0),
                (-1.0, 1e30, 1.0),
                (-2.0, 3.0, -8.0),
                (-2.0, -2.0, 0.25),
            ];
            for (x, y, want) in cases {
                assert_eq!(f(x, y).to_bits(), want.to_bits(), "pow({x}, {y})");
            }
            for (x, y) in [(-2.0, 0.5), (-1.0, 0.5), (-3.0, 1e-30), (-0.1, 8_388_607.5)] {
                assert_eq!(f(x, y).to_bits(), 0x7fc0_0000, "pow({x}, {y})");
            }
        }
    }

    /// `(x, y, x^y)` as bits, correctly rounded from mpmath at 400 bits.
    const KNOWN: [(u32, u32, u32); 16] = [
        // x near 1 with large |y|.
        (0x3f80_d4d3, 0x4628_c164, 0x71ea_7ff3),
        (0x3f80_7bd2, 0x46ae_f742, 0x7c68_4b97),
        (0x3f7f_1747, 0x4680_48d8, 0x1553_d356),
        // pi^e and e^pi.
        (0x4049_0fdb, 0x402d_f854, 0x41b3_ac5b),
        (0x402d_f854, 0x4049_0fdb, 0x41b9_2023),
        (0x4120_0000, 0xc040_0000, 0x3a83_126f),
        (0x3dcc_cccd, 0x4120_0000, 0x2edb_e701),
        // (1 + 2^-23)^(2^23), close to e.
        (0x3f80_0001, 0x4b00_0000, 0x402d_f854),
        (0x3f7f_ffff, 0xcf00_0000, 0x7f80_0000),
        (0x4000_0000, 0xc315_0000, 0x0000_0001),
        (0x4000_0000, 0x42fe_0001, 0x7f00_002c),
        (0x0000_0001, 0x3f00_0000, 0x1a35_04f3),
        (0x7f7f_ffff, 0x3f00_0000, 0x5f7f_ffff),
        (0x7f7f_ffff, 0x3f80_0001, 0x7f80_0000),
        // 0.5^150 = 2^-150, a tie between 0 and the least subnormal.
        (0x3f00_0000, 0x4316_0000, 0x0000_0000),
        (0x3fc0_0000, 0x42fb_0000, 0x642a_66c6),
    ];

    #[test]
    fn known_values() {
        for (x, y, want) in KNOWN {
            for f in [pow, pow_const] {
                let got = f(f32::from_bits(x), f32::from_bits(y)).to_bits();
                assert_eq!(
                    got, want,
                    "pow(0x{x:08x}, 0x{y:08x}): got 0x{got:08x}, want 0x{want:08x}"
                );
            }
        }
    }

    /// For integer `y`, `pow` must agree with `powi`, which is verified on
    /// every pair whose result is in range.
    #[test]
    fn integer_exponents_match_powi() {
        let (spread, near_one) = if cfg!(miri) {
            (5_000, 1_250)
        } else {
            (200_000, 50_000)
        };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..spread {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = f32::from_bits((state >> 32) as u32);
            let n = ((state as u32) % 401) as i32 - 200;
            if !x.is_finite() || x == 0.0 {
                continue;
            }
            for f in [pow, pow_const] {
                let got = f(x, n as f32);
                let want = crate::f32::powi(x, n);
                assert_eq!(got.to_bits(), want.to_bits(), "pow({x:e}, {n})");
            }
        }
        // x near 1, where |y| reaches millions with the result in range and
        // t's low part matters most.
        for _ in 0..near_one {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let k = (state >> 48) as u32 + 1;
            let x = f32::from_bits(if state & 1 == 0 { ONE + k } else { ONE - k });
            let reach = 140.0 / f64::from(x).log2().abs();
            let u = ((state >> 16) as u32) as f64 / 4_294_967_296.0 * 2.0 - 1.0;
            let n = (u * reach) as i32;
            for f in [pow, pow_const] {
                let got = f(x, n as f32);
                // n as f32 may round for |n| > 2^24; compare at that integer.
                let m = (n as f32) as i32;
                let want = crate::f32::powi(x, m);
                assert_eq!(got.to_bits(), want.to_bits(), "pow({x:e}, {m})");
            }
        }
    }

    /// Exact and halfway results of roots: `(N^(2^f))^(Y/2^f) = N^Y`.
    #[test]
    fn exact_roots() {
        for f in 1..=3_u32 {
            for root in (3_u64..64).step_by(2) {
                let m = root.pow(1 << f);
                if m >= 1 << 24 {
                    break;
                }
                for y_num in (1_u64..32).step_by(2) {
                    let Some(power) = root.checked_pow(y_num as u32).filter(|&p| p < 1 << 25)
                    else {
                        break;
                    };
                    for scale in [-40_i32, 0, 16] {
                        let x = m as f64 * exact_pow2(scale << f);
                        if f64::from(x as f32) != x {
                            continue;
                        }
                        let y = y_num as f64 / f64::from(1 << f);
                        let exact = power as f64 * exact_pow2(scale * y_num as i32);
                        for p in [pow, pow_const] {
                            let got = p(x as f32, y as f32);
                            assert_eq!(got.to_bits(), (exact as f32).to_bits(), "pow({x:e}, {y})");
                        }
                    }
                }
            }
        }
        for p in [pow, pow_const] {
            assert_eq!(p(4.0, 0.5), 2.0);
            assert_eq!(p(0.25, -0.5), 2.0);
            // 2^-128 is subnormal.
            let two_m128 = f32::from_bits(0x0020_0000);
            assert_eq!(p(two_m128, 0.125), exact_pow2(-16) as f32);
            assert_eq!(p(exact_pow2(64) as f32, -2.0), two_m128);
            // 2^-150 is a tie between 0 and the least subnormal.
            assert_eq!(p(exact_pow2(-75) as f32, 2.0), 0.0);
            assert_eq!(p(exact_pow2(-100) as f32, 1.5), 0.0);
        }
    }

    /// The fixed-point path, at both precisions, agrees with the fast path
    /// wherever it decides, on pairs spread over every kind of `x` and `y`
    /// with the result near the range.
    #[test]
    fn fixed_path_matches_fast_path() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut checked = 0;
        while checked < if cfg!(miri) { 200 } else { 3000 } {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let ax = (state >> 33) as u32 % 0x7f80_0000;
            if ax == 0 || ax == ONE {
                continue;
            }
            // A y with |y log2 x| up to about 160.
            let lx = f64::from(f32::from_bits(ax)).log2();
            let u = (state as u32) as f64 / 4_294_967_296.0 * 2.0 - 1.0;
            let y = (u * 160.0 / lx) as f32;
            if y == 0.0 || !y.is_finite() {
                continue;
            }
            let want = pow(f32::from_bits(ax), y).to_bits();
            let (bits3, decided3) = pow_fixed::<3>(ax, y.to_bits());
            let (bits6, decided6) = pow_fixed::<6>(ax, y.to_bits());
            assert!(decided3 && decided6, "x = 0x{ax:08x}, y = {y:e}");
            assert_eq!(bits3, want, "x = 0x{ax:08x}, y = {y:e}");
            assert_eq!(bits6, want, "x = 0x{ax:08x}, y = {y:e}");
            checked += 1;
        }
    }

    #[test]
    fn is_const() {
        const P: f32 = pow_const(9.0, 1.5);
        assert_eq!(P, 27.0);
    }
}
