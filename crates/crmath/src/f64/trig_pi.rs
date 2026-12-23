//! The sine, cosine and tangent of `pi x`.
//!
//! `|x|` is reduced modulo 2 exactly, then `512 |x| = k + y` with `k` an
//! integer and `|y| <= 1/2`, both exact, so `pi |x| = k pi/512 + r` with
//! `r = y pi/512` in double-double, within `2^-104` relative. From there the
//! fast paths are those of [`super::trig`] and [`super::tan`], with no
//! reduction error to bound. The exact cases (multiples of `1/2`, and of
//! `1/4` for the tangent) are taken apart, and tiny arguments, whose results
//! may be subnormal, have their own accurate path, scaled. See
//! `docs/functions/f64-sin-pi-cos-pi-tan-pi.md`.

use super::tables::trig::PI_512;
use super::tan;
use super::trig::{
    COS_QUARTER, FRAC, INF, Poly, Reduced, SHIFT, SIGN, SIN_QUARTER, fixed_err, fixed_signed_at,
    round_within, series_with,
};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_tables::PI_FIX;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
use crate::common::{hw_or_portable, with_hw};

/// `2^-960`: below it in magnitude, `sin_pi` and `tan_pi` go straight to
/// the accurate path for tiny arguments, as the exact products of the fast
/// path would leave the normal range.
const FAST_MIN: u64 = 0x03f0_0000_0000_0000;

/// `2^-29`: below it in magnitude, `cos_pi(x)` rounds to 1. `1 - cos(pi x)`
/// is under `(pi x)^2/2 < 2^-55.7`, and the midpoint below 1 is
/// `1 - 2^-54`.
const COS_PI_TINY: u64 = 0x3e20_0000_0000_0000;

/// `2^-24`: below it, the reduced argument of `sin_pi` and `tan_pi` takes
/// the accurate path for tiny arguments, which keeps relative precision.
const SMALL: u64 = 0x3e70_0000_0000_0000;

/// `2^42`: from it on, `|x|` is reduced modulo 2 in integer arithmetic
/// first, so that `512 |x|` stays below `2^51`.
const LARGE: u64 = 0x4290_0000_0000_0000;

/// `2^52`: from it on, every `f64` is an integer.
const INTEGRAL: u64 = 0x4330_0000_0000_0000;

/// Returns `sin(pi x)`, correctly rounded.
///
/// IEEE 754's `sinPi`. [`sin_pi_const`] is the same function as a
/// `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | integer `n > 0` | `+0` |
/// | integer `n < 0` | `-0` |
/// | `n + 1/2` | `(-1)^n` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `sin_pi(-x) = -sin_pi(x)`, and the results above are the only exact
/// ones. Results for tiny `x` near `pi x` may be subnormal.
///
/// # Method
///
/// An exact reduction to `pi |x| = k pi/512 + r` with `|r| <= pi/1024`,
/// then as for [`sin`](super::sin). If the rounding test fails (about one
/// input in 2^11), the value is computed in 126-bit fixed point from the
/// exact reduced argument, and in 382-bit fixed point where that cannot
/// decide; below `2^-24` the fixed point is scaled to the argument. On
/// AArch64 the fast path uses the hardware's fused multiply-add; elsewhere,
/// and in [`sin_pi_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn sin_pi(x: f64) -> f64 {
    hw_or_portable!(sin_pi_hw(x), sin_pi_const(x))
}

/// Returns `sin(pi x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`sin_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn sin_pi_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    let negative = x.is_sign_negative();
    if ax.wrapping_sub(FAST_MIN) >= INTEGRAL - FAST_MIN {
        return sin_pi_rare(x);
    }
    let (xr, y, j) = reduce_exact(ax);
    if y == 0.0 && j & 255 == 0 {
        return sin_exact(j, negative);
    }
    let red = reduced_portable(y, j);
    let fast = Poly::portable(&red).value_portable(j, SIN_QUARTER, &red, negative);
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => accurate(xr, SIN_QUARTER, negative),
    }
}

/// Returns `cos(pi x)`, correctly rounded.
///
/// IEEE 754's `cosPi`. [`cos_pi_const`] is the same function as a
/// `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `1` |
/// | integer `n` | `(-1)^n` |
/// | `n + 1/2` | `+0` |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `cos_pi(-x) = cos_pi(x)`, and the results above are the only exact
/// ones. The result is 1 for `|x| < 2^-29`.
///
/// # Method
///
/// As for [`sin_pi`], a quarter turn on.
#[must_use]
#[inline]
pub fn cos_pi(x: f64) -> f64 {
    hw_or_portable!(cos_pi_hw(x), cos_pi_const(x))
}

/// Returns `cos(pi x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`cos_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn cos_pi_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax.wrapping_sub(COS_PI_TINY) >= INTEGRAL - COS_PI_TINY {
        return cos_pi_rare(x);
    }
    let (xr, y, j) = reduce_exact(ax);
    if y == 0.0 && j & 255 == 0 {
        return cos_exact(j);
    }
    let red = reduced_portable(y, j);
    let fast = Poly::portable(&red).value_portable(j, COS_QUARTER, &red, false);
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => accurate(xr, COS_QUARTER, false),
    }
}

/// Returns `tan(pi x)`, correctly rounded.
///
/// IEEE 754's `tanPi`. [`tan_pi_const`] is the same function as a
/// `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | integer `n > 0` | `+0` if `n` is even, `-0` if odd |
/// | integer `n < 0` | `-0` if `n` is even, `+0` if odd |
/// | `n + 1/4`, `n + 3/4` | `1`, `-1` |
/// | `n + 1/2` | `+inf` if `n` is even, `-inf` if odd |
/// | `±inf` | NaN (domain error) |
/// | NaN | `x`, quieted |
///
/// `tan_pi(-x) = -tan_pi(x)`, and the results above are the only exact
/// ones. Results for tiny `x` near `pi x` may be subnormal.
///
/// # Method
///
/// The reduction of [`sin_pi`], then as for [`tan`](super::tan).
#[must_use]
#[inline]
pub fn tan_pi(x: f64) -> f64 {
    hw_or_portable!(tan_pi_hw(x), tan_pi_const(x))
}

/// Returns `tan(pi x)`, correctly rounded, as a `const fn`.
///
/// The same function as [`tan_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn tan_pi_const(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    let negative = x.is_sign_negative();
    if ax.wrapping_sub(FAST_MIN) >= INTEGRAL - FAST_MIN {
        return tan_pi_rare(x);
    }
    let (xr, y, j) = reduce_exact(ax);
    if y == 0.0 && j & 127 == 0 {
        return tan_exact(j, negative);
    }
    let t = tan::quotient_portable(&reduced_portable(y, j), negative);
    match f64_if_unambiguous(t.hi, t.lo, tan::bound(&t, 0.0)) {
        Some(result) => result,
        None => accurate_tan(xr, negative),
    }
}

with_hw! {
    /// [`sin_pi_const`] with hardware fused multiply-add.
    #[inline(always)]
    fn sin_pi_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        let negative = x.is_sign_negative();
        if ax.wrapping_sub(FAST_MIN) >= INTEGRAL - FAST_MIN {
            return sin_pi_rare(x);
        }
        let (xr, y, j) = reduce_exact(ax);
        if y == 0.0 && j & 255 == 0 {
            return sin_exact(j, negative);
        }
        let red = reduced_hw(y, j);
        let fast = Poly::hw(&red).value_hw(j, SIN_QUARTER, &red, negative);
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => accurate(xr, SIN_QUARTER, negative),
        }
    }

    /// [`cos_pi_const`] with hardware fused multiply-add.
    #[inline(always)]
    fn cos_pi_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        if ax.wrapping_sub(COS_PI_TINY) >= INTEGRAL - COS_PI_TINY {
            return cos_pi_rare(x);
        }
        let (xr, y, j) = reduce_exact(ax);
        if y == 0.0 && j & 255 == 0 {
            return cos_exact(j);
        }
        let red = reduced_hw(y, j);
        let fast = Poly::hw(&red).value_hw(j, COS_QUARTER, &red, false);
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => accurate(xr, COS_QUARTER, false),
        }
    }

    /// [`tan_pi_const`] with hardware fused multiply-add.
    #[inline(always)]
    fn tan_pi_hw(x: f64) -> f64 {
        let ax = x.to_bits() & !SIGN;
        let negative = x.is_sign_negative();
        if ax.wrapping_sub(FAST_MIN) >= INTEGRAL - FAST_MIN {
            return tan_pi_rare(x);
        }
        let (xr, y, j) = reduce_exact(ax);
        if y == 0.0 && j & 127 == 0 {
            return tan_exact(j, negative);
        }
        let t = tan::quotient_hw(&reduced_hw(y, j), negative);
        match f64_if_unambiguous(t.hi, t.lo, tan::bound(&t, 0.0)) {
            Some(result) => result,
            None => accurate_tan(xr, negative),
        }
    }
}

/// `|x|` with bits `ax`, `0 <= |x| < 2^52`, as `xr = |x| mod 2` and
/// `512 xr = k + y`, `k` an integer and `|y| <= 1/2`, with `j = k mod 1024`:
/// all exact.
///
/// From `2^42` up, `xr` keeps the bits of `|x|` below 2 (integer
/// arithmetic); below, `xr = |x|`. Then `t = 512 xr < 1024` is exact,
/// `k = round(t)` comes from the bits of `t + 1.5 * 2^52`, and `y = t - k`
/// is exact: `t` itself for `k = 0`, and by Sterbenz's lemma otherwise, as
/// `k - 1/2 <= t <= k + 1/2`.
#[inline(always)]
const fn reduce_exact(ax: u64) -> (f64, f64, usize) {
    let xr = if ax >= LARGE {
        modulo_two(ax)
    } else {
        f64::from_bits(ax)
    };
    let t = xr * 512.0;
    let shifted = t + SHIFT;
    let k = shifted - SHIFT;
    #[allow(clippy::cast_possible_truncation, reason = "the low bits of k")]
    let j = shifted.to_bits() as usize & 1023;
    (xr, t - k, j)
}

/// `|x| mod 2` for `|x|` with bits `ax`, `2^42 <= |x| < 2^52`: with
/// `|x| = m 2^(e - 52)`, the bits of `m` worth less than 2, exactly.
#[inline(never)]
const fn modulo_two(ax: u64) -> f64 {
    let e = (ax >> 52).wrapping_sub(1023);
    let m = (ax & FRAC) | (1 << 52);
    let below = m & (1_u64 << 53_u64.wrapping_sub(e)).wrapping_sub(1);
    #[allow(clippy::cast_precision_loss, reason = "below 2^11, exact")]
    let kept = below as f64;
    kept * f64::from_bits((e.wrapping_add(1023 - 52)) << 52)
}

/// The reduced argument `r = y pi/512` as a normalized double-double,
/// within `2^-104` relative (the constant's `2^-106`, `y` times its low
/// part, and the sum), with no other error: `y` times the high part is
/// exact (TwoProduct).
#[inline(always)]
const fn reduced_portable(y: f64, j: usize) -> Reduced {
    let pi = Dd::from_pair(PI_512);
    let p = dd::two_prod(y, pi.hi);
    reduced(p, y * pi.lo, j)
}

with_hw! {
    /// [`reduced_portable`] with the exact product from a fused
    /// multiply-add: the same value.
    #[inline(always)]
    fn reduced_hw(y: f64, j: usize) -> Reduced {
        use crate::common::hw::fma;
        let pi = Dd::from_pair(PI_512);
        let hi = y * pi.hi;
        let p = Dd { hi, lo: fma(y, pi.hi, -hi) };
        reduced(p, y * pi.lo, j)
    }
}

/// `p + low` normalized (FastTwoSum: `|low| < 2^-52 |p.hi|`) as the reduced
/// argument at index `j`.
#[inline(always)]
const fn reduced(p: Dd, low: f64, j: usize) -> Reduced {
    let r = dd::fast_two_sum(p.hi, p.lo + low);
    Reduced {
        j,
        rh: r.hi,
        rl: r.lo,
        err: 0.0,
    }
}

/// `sin(pi |x|)` where `|x| mod 2` is `j/512` with `j` a multiple of 256,
/// negated if `negative`: `±0` at the integers, `±1` between.
#[inline(always)]
const fn sin_exact(j: usize, negative: bool) -> f64 {
    let v = match j {
        256 => 1.0,
        768 => -1.0,
        _ => 0.0,
    };
    if negative { -v } else { v }
}

/// `cos(pi |x|)` where `|x| mod 2` is `j/512` with `j` a multiple of 256:
/// `±1` at the integers, `+0` between.
#[inline(always)]
const fn cos_exact(j: usize) -> f64 {
    match j {
        0 => 1.0,
        512 => -1.0,
        _ => 0.0,
    }
}

/// `tan(pi |x|)` where `|x| mod 2` is `j/512` with `j` a multiple of 128,
/// negated if `negative`: `+0` and `-0` at the even and odd integers, `±1` at
/// the odd quarters, and `+inf` and `-inf` at `1/2` and `3/2`.
#[inline(always)]
const fn tan_exact(j: usize, negative: bool) -> f64 {
    let v = match j >> 7 {
        0 => 0.0,
        1 | 5 => 1.0,
        2 => f64::INFINITY,
        4 => -0.0,
        6 => f64::NEG_INFINITY,
        _ => -1.0,
    };
    if negative { -v } else { v }
}

/// Whether `|x|` with bits `ax`, an integer from `2^52` up, is odd: only in
/// `[2^52, 2^53)`, where the last bit of the significand is the units.
#[inline(always)]
const fn odd_integer(ax: u64) -> bool {
    ax >> 52 == 1023 + 52 && ax & 1 == 1
}

/// `sin_pi` for `|x| < 2^-960`, `|x| >= 2^52`, `±inf` and NaN.
#[cold]
#[inline(never)]
const fn sin_pi_rare(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax == 0 {
        x
    } else if ax < FAST_MIN {
        accurate(f64::from_bits(ax), SIN_QUARTER, x.is_sign_negative())
    } else if ax < INF {
        sin_exact(0, x.is_sign_negative())
    } else if ax == INF {
        F64_DOMAIN_NAN
    } else {
        quiet_f64(x)
    }
}

/// `cos_pi` for `|x| < 2^-29`, `|x| >= 2^52`, `±inf` and NaN. A finite `x`
/// gives 1 unless it is an odd integer: below `2^-29` [`odd_integer`] is
/// false, so tiny `x` and even integers share the branch.
#[cold]
#[inline(never)]
const fn cos_pi_rare(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax < INF {
        cos_exact(if odd_integer(ax) { 512 } else { 0 })
    } else if ax == INF {
        F64_DOMAIN_NAN
    } else {
        quiet_f64(x)
    }
}

/// `tan_pi` for `|x| < 2^-960`, `|x| >= 2^52`, `±inf` and NaN.
#[cold]
#[inline(never)]
const fn tan_pi_rare(x: f64) -> f64 {
    let ax = x.to_bits() & !SIGN;
    if ax == 0 {
        x
    } else if ax < FAST_MIN {
        accurate_tan(f64::from_bits(ax), x.is_sign_negative())
    } else if ax < INF {
        tan_exact(if odd_integer(ax) { 512 } else { 0 }, x.is_sign_negative())
    } else if ax == INF {
        F64_DOMAIN_NAN
    } else {
        quiet_f64(x)
    }
}

/// `sin(pi xr)` (`quarter = 0`) or `cos(pi xr)` (`quarter = 1`), negated if
/// `negative`, for the reduced argument `xr` in `(0, 2)` (`[2^-29, 2)` for
/// the cosine), where the fast path's rounding test failed: at 126
/// fractional bits, or at 382 where those cannot decide.
#[cold]
#[inline(never)]
const fn accurate(xr: f64, quarter: usize, negative: bool) -> f64 {
    let (bits, decided) = fixed_value::<2>(xr, quarter, negative);
    if decided {
        return f64::from_bits(bits);
    }
    f64::from_bits(fixed_value::<6>(xr, quarter, negative).0)
}

/// [`accurate`] for `tan(pi xr)`, negated if `negative`, `xr` in `(0, 2)`.
#[cold]
#[inline(never)]
const fn accurate_tan(xr: f64, negative: bool) -> f64 {
    let (bits, decided) = fixed_tan::<2>(xr, negative);
    if decided {
        return f64::from_bits(bits);
    }
    f64::from_bits(fixed_tan::<6>(xr, negative).0)
}

/// The bound [`fixed_err`] as a fixed-point value.
const fn err_units<const N: usize>(units: u64) -> [u64; N] {
    fixed::add_units(&[0; N], units)
}

/// The sine or cosine of `pi xr` in `N`-limb fixed point, as in
/// [`accurate`]: the bits of its rounding to `f64`, and whether every value
/// within [`fixed_err`] units of it rounds the same way. The sine of
/// `xr < 2^-24` comes from [`tiny`], scaled; everything else from
/// [`fixed_signed_at`] at the exact phase ([`phase`]).
const fn fixed_value<const N: usize>(xr: f64, quarter: usize, negative: bool) -> (u64, bool) {
    let err = err_units::<N>(fixed_err::<N>());
    if quarter == SIN_QUARTER && xr.to_bits() < SMALL {
        let t = tiny::<N>(xr);
        return round_within(&t.sin, t.exp, negative, &err);
    }
    let (n, f) = phase::<N>(xr);
    let (value, negative) = fixed_signed_at(n, &f, quarter, negative);
    round_within(&value, 0, negative, &err)
}

/// The tangent of `pi xr` in `N`-limb fixed point, as in [`accurate_tan`]:
/// for `xr < 2^-24` the quotient of [`tiny`]'s sine and cosine, within
/// `(E + pi E)/cos + 1 < 5 E + 2` units, `E` the bound of each; and
/// otherwise [`tan::fixed_quotient_at`] at the exact phase.
const fn fixed_tan<const N: usize>(xr: f64, negative: bool) -> (u64, bool) {
    if xr.to_bits() < SMALL {
        let t = tiny::<N>(xr);
        // sin < pi < 4 cos, as fixed::div requires.
        let q = fixed::div(&t.sin, &t.cos);
        let err = err_units::<N>(fixed_err::<N>().wrapping_mul(5).wrapping_add(2));
        return round_within(&q, t.exp, negative, &err);
    }
    let (n, f) = phase::<N>(xr);
    let q = tan::fixed_quotient_at(n, &f, negative);
    round_within(&q.value, q.exp, q.negative, &q.err)
}

/// `32 xr = n + f` for `2^-29 <= xr < 2`, `n` in `0..64` and `f` in `[0, 1)`
/// in `N`-limb fixed point, exactly: with `xr = m 2^(e - 52)`, the bits of
/// `m` worth less than one, `47 - e <= 76 < F` of them.
const fn phase<const N: usize>(xr: f64) -> (usize, [u64; N]) {
    let bits = xr.to_bits();
    let m = (bits & FRAC) | (1 << 52);
    #[allow(clippy::cast_possible_truncation, reason = "an 11-bit field")]
    let sh = (1023_u32 + 47).wrapping_sub((bits >> 52) as u32);
    let (n, below) = if sh >= 64 {
        (0, m)
    } else {
        (m >> sh, m & (1_u64 << sh).wrapping_sub(1))
    };
    #[allow(clippy::cast_sign_loss, reason = "F > 76 >= sh")]
    let up = (fixed::frac_bits::<N>() as u32).wrapping_sub(sh);
    #[allow(clippy::cast_possible_truncation, reason = "n < 64")]
    (n as usize, fixed::shl(&err_units::<N>(below), up))
}

/// The scaled sine and cosine of a tiny angle `pi xr`, `0 < xr < 2^-24`:
/// `sin(pi xr) = sin 2^exp` and `cos(pi xr) = cos`.
struct Tiny<const N: usize> {
    sin: [u64; N],
    cos: [u64; N],
    exp: i32,
}

/// [`Tiny`] for `0 < xr < 2^-24` in `N`-limb fixed point, each value within
/// [`fixed_err`] units.
///
/// `xr = X 2^-s` with `X` in `[1/2, 1)` (`xr`'s significand, normalized for
/// a subnormal) and `s >= 24`, exactly. With `W = pi X`, from `pi` rounded
/// down (within 2 units), and `w = W (W 2^-2s)`, the series of
/// [`series_with`] give `2^s sin(pi xr) = W - W w/3! + ...` and
/// `cos(pi xr) = 1 - w/2! + ...`. `w < pi^2 2^-48 < 2^-44.7`, so the terms
/// fall by `2^-45.7` at least: the series stop after at most `F/45.7 + 1`
/// terms, each within about 2 units, and the first within about 5 (`w` is
/// within about 4.2 units, times `W/6` or `1/2`).
const fn tiny<const N: usize>(xr: f64) -> Tiny<N> {
    let bits = xr.to_bits();
    let field = bits >> 52;
    // xr = M 2^(E - 52) with M in [2^52, 2^53).
    let (m, e) = if field == 0 {
        let shift = (bits.leading_zeros()).wrapping_sub(11);
        #[allow(clippy::cast_possible_wrap, reason = "shift < 53")]
        (bits << shift, (-1022_i32).wrapping_sub(shift as i32))
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "an 11-bit field"
        )]
        ((bits & FRAC) | (1 << 52), (field as i32).wrapping_sub(1023))
    };
    // X = M 2^-53, and xr = X 2^(e + 1).
    #[allow(clippy::cast_sign_loss, reason = "F > 53")]
    let x = fixed::shl(
        &err_units::<N>(m),
        (fixed::frac_bits::<N>() as u32).wrapping_sub(53),
    );
    let w_big = fixed::mul(&x, &fixed::truncate::<N>(&PI_FIX));
    #[allow(clippy::cast_sign_loss, reason = "s = -(e + 1) >= 24")]
    let s = e.wrapping_add(1).wrapping_neg() as u32;
    let w = fixed::mul(&w_big, &fixed::shr(&w_big, s.saturating_mul(2)));
    let (sin, cos) = series_with(&w_big, &w);
    Tiny {
        sin,
        cos,
        exp: e.wrapping_add(1),
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    type Triple = [fn(f64) -> f64; 3];

    /// `[sin_pi, cos_pi, tan_pi]` at run time and as `const fn`.
    const EACH: [Triple; 2] = [
        [sin_pi, cos_pi, tan_pi],
        [sin_pi_const, cos_pi_const, tan_pi_const],
    ];

    fn check(x: f64, want: [f64; 3]) {
        for fs in EACH {
            for (f, want) in fs.into_iter().zip(want) {
                let got = f(x);
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{x:e}: got {got:e} ({:#x}), want {want:e} ({:#x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
    }

    #[test]
    fn special_values() {
        let inf = f64::INFINITY;
        let nan = f64::from_bits(0xfff0_0000_0000_0001);
        for fs in EACH {
            for f in fs {
                assert_eq!(f(nan).to_bits(), 0xfff8_0000_0000_0001);
                assert_eq!(f(inf).to_bits(), F64_DOMAIN_NAN.to_bits());
                assert_eq!(f(-inf).to_bits(), F64_DOMAIN_NAN.to_bits());
            }
        }
        check(0.0, [0.0, 1.0, 0.0]);
        check(-0.0, [-0.0, 1.0, -0.0]);
        // Integers, even and odd, below and above 2^42 and 2^52.
        let two52 = exact_pow2(52);
        for n in [2.0, 1024.0, exact_pow2(42), two52, 2.0 * two52, f64::MAX] {
            check(n, [0.0, 1.0, 0.0]);
            check(-n, [-0.0, 1.0, -0.0]);
        }
        for n in [
            1.0,
            3.0,
            1023.0,
            exact_pow2(42) + 1.0,
            two52 - 1.0,
            two52 + 1.0,
        ] {
            check(n, [0.0, -1.0, -0.0]);
            check(-n, [-0.0, -1.0, 0.0]);
        }
        // Half-integers n + 1/2, n even and odd.
        for h in [0.5, 2.5, exact_pow2(42) + 0.5, exact_pow2(51) + 0.5] {
            check(h, [1.0, 0.0, inf]);
            check(-h, [-1.0, 0.0, -inf]);
        }
        for h in [1.5, 3.5, exact_pow2(42) + 1.5, exact_pow2(51) + 1.5] {
            check(h, [-1.0, 0.0, -inf]);
            check(-h, [1.0, 0.0, inf]);
        }
        // tan_pi at the quarters.
        for (q, want) in [
            (0.25, 1.0),
            (0.75, -1.0),
            (1.25, 1.0),
            (1.75, -1.0),
            (exact_pow2(42) + 0.75, -1.0),
        ] {
            for fs in EACH {
                assert_eq!(fs[2](q), want, "{q}");
                assert_eq!(fs[2](-q), -want, "{q}");
            }
        }
        // cos_pi rounds to 1 below 2^-29, and at it.
        for x in [
            f64::from_bits(COS_PI_TINY - 1),
            exact_pow2(-29),
            f64::from_bits(1),
        ] {
            for fs in EACH {
                assert_eq!(fs[1](x), 1.0);
                assert_eq!(fs[1](-x), 1.0);
            }
        }
    }

    /// MPFR's results (mpmath at 4000 bits, subnormal results rounded on
    /// their grid): `[x, sin_pi, cos_pi, tan_pi]`, including subnormal and
    /// tiny inputs on either side of `2^-960` and `2^-24`, a tangent near
    /// `2^52` at `1/2 - 2^-54`, and an input reduced modulo 2 from above
    /// `2^42`.
    #[test]
    fn known_values() {
        let cases: [[u64; 4]; 13] = [
            [
                0x3fd0_0000_0000_0000,
                0x3fe6_a09e_667f_3bcd,
                0x3fe6_a09e_667f_3bcd,
                0x3ff0_0000_0000_0000,
            ],
            [
                0x3fd5_5555_5555_5555,
                0x3feb_b67a_e858_4caa,
                0x3fe0_0000_0000_0000,
                0x3ffb_b67a_e858_4ca9,
            ],
            [
                0x3fb9_9999_9999_999a,
                0x3fd3_c6ef_372f_e950,
                0x3fee_6f0e_1344_54ff,
                0x3fd4_cb7b_fb49_61af,
            ],
            [
                0x01a5_6e1f_c2f8_f359,
                0x01c0_d4ca_b14b_6bc0,
                0x3ff0_0000_0000_0000,
                0x01c0_d4ca_b14b_6bc0,
            ],
            [
                0x0000_0000_0000_0001,
                0x0000_0000_0000_0003,
                0x3ff0_0000_0000_0000,
                0x0000_0000_0000_0003,
            ],
            [
                0x0010_0000_0000_0000,
                0x0029_21fb_5444_2d18,
                0x3ff0_0000_0000_0000,
                0x0029_21fb_5444_2d18,
            ],
            [
                0x0005_17cc_1b72_7221,
                0x0010_0000_0000_0001,
                0x3ff0_0000_0000_0000,
                0x0010_0000_0000_0001,
            ],
            [
                0x03ef_ffff_ffff_ffff,
                0x0409_21fb_5444_2d17,
                0x3ff0_0000_0000_0000,
                0x0409_21fb_5444_2d17,
            ],
            [
                0x3e70_0000_0000_0000,
                0x3e89_21fb_5444_2cef,
                0x3fef_ffff_ffff_ff62,
                0x3e89_21fb_5444_2d6b,
            ],
            [
                0x3e6f_ffff_ffff_ffff,
                0x3e89_21fb_5444_2cee,
                0x3fef_ffff_ffff_ff62,
                0x3e89_21fb_5444_2d6a,
            ],
            [
                0x3fdf_ffff_ffff_ffff,
                0x3ff0_0000_0000_0000,
                0x3ca9_21fb_5444_2d18,
                0x4334_5f30_6dc9_c883,
            ],
            [
                0x3fef_ffff_ffff_ffff,
                0x3cb9_21fb_5444_2d18,
                0xbff0_0000_0000_0000,
                0xbcb9_21fb_5444_2d18,
            ],
            [
                0x4290_0000_0000_0201,
                0x3fef_fff6_2162_1d02,
                0xbf69_21f8_becc_a4ba,
                0xc074_5f2c_3d75_0e5e,
            ],
        ];
        for [x, s, c, t] in cases {
            for sign in [0, SIGN] {
                let x = f64::from_bits(x | sign);
                check(x, [s ^ sign, c, t ^ sign].map(f64::from_bits));
                // The accurate paths on their own: at 382 bits they decide,
                // and at 126 bits they agree or defer.
                let ax = x.to_bits() & !SIGN;
                let xr = if ax < FAST_MIN {
                    f64::from_bits(ax)
                } else {
                    reduce_exact(ax).0
                };
                let negative = sign != 0;
                assert_eq!(
                    fixed_value::<6>(xr, SIN_QUARTER, negative),
                    (s ^ sign, true),
                    "{x:e}"
                );
                assert_eq!(fixed_tan::<6>(xr, negative), (t ^ sign, true), "{x:e}");
                let (bits, decided) = fixed_value::<2>(xr, SIN_QUARTER, negative);
                assert!(!decided || bits == s ^ sign, "{x:e}");
                let (bits, decided) = fixed_tan::<2>(xr, negative);
                assert!(!decided || bits == t ^ sign, "{x:e}");
                if xr >= exact_pow2(-29) {
                    assert_eq!(fixed_value::<6>(xr, COS_QUARTER, false), (c, true), "{x:e}");
                    let (bits, decided) = fixed_value::<2>(xr, COS_QUARTER, false);
                    assert!(!decided || bits == c, "{x:e}");
                }
            }
        }
    }

    /// The reduction is exact: `xr` is `|x|` modulo 2, and `n + f = 32 xr`.
    #[test]
    fn reduction_is_exact() {
        let x = exact_pow2(42) + 0.5 + exact_pow2(-10);
        assert_eq!(modulo_two(x.to_bits()), 0.5 + exact_pow2(-10));
        assert_eq!(modulo_two((exact_pow2(52) - 0.5).to_bits()), 1.5);
        // 512 xr = 513.5 = j + y, with y = ±1/2.
        let (xr, y, j) = reduce_exact((exact_pow2(42) + 1.0 + 3.0 / 1024.0).to_bits());
        assert_eq!(
            (xr, y.abs(), j as f64 + y),
            (1.0 + 3.0 / 1024.0, 0.5, 513.5)
        );
        let mut seed = 0x0bad_cafe_dead_beef;
        for _ in 0..10_000 {
            let r = next(&mut seed);
            let xr = f64::from_bits(
                0x3e20_0000_0000_0000 + r % (0x4000_0000_0000_0000 - 0x3e20_0000_0000_0000),
            );
            let (n, f) = phase::<2>(xr);
            let f = f64::from_bits(fixed::round_f64(&f, 0).0);
            assert_eq!(n as f64 + f, 32.0 * xr, "{xr:e}");
        }
    }

    /// Inputs for the tests, positive and negative, from `2^-960` up: random
    /// in `[0, 4)`, next to multiples of `1/512` and of `1/2`, tiny, and
    /// large.
    fn inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let x = match i % 5 {
                0 => (r >> 11) as f64 * exact_pow2(-51),
                1 => {
                    let near = (((r >> 8) % 2048) as f64 / 512.0).to_bits();
                    f64::from_bits(near + (r >> 40) % 64).max(f64::from_bits(FAST_MIN))
                }
                2 => {
                    let near = (((r >> 8) % 64) as f64 / 2.0).to_bits();
                    f64::from_bits(near.saturating_sub((r >> 40) % 64).max(FAST_MIN))
                }
                3 => f64::from_bits(FAST_MIN + r % (0x3f80_0000_0000_0000 - FAST_MIN)),
                _ => f64::from_bits(0x3ff0_0000_0000_0000 + r % (INTEGRAL - 0x3ff0_0000_0000_0000)),
            };
            let x = x.max(f64::from_bits(FAST_MIN));
            if r >> 63 == 0 { x } else { -x }
        })
    }

    /// The fast path's values for `x`, on each path this target has, unless
    /// `x` is an exact case: the sine and cosine as [`Fast`] values, and the
    /// tangent with its bound.
    fn fast_values(x: f64) -> [Option<([super::super::trig::Fast; 2], Dd, f64)>; 2] {
        let ax = x.to_bits() & !SIGN;
        let negative = x.is_sign_negative();
        let (_, y, j) = reduce_exact(ax);
        if y == 0.0 && j & 127 == 0 {
            return [None, None];
        }
        let red = reduced_portable(y, j);
        let poly = Poly::portable(&red);
        let t = tan::quotient_portable(&red, negative);
        let portable = (
            [
                poly.value_portable(j, SIN_QUARTER, &red, negative),
                poly.value_portable(j, COS_QUARTER, &red, false),
            ],
            t,
            tan::bound(&t, 0.0),
        );
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = {
            let red = reduced_hw(y, j);
            let poly = Poly::hw(&red);
            let t = tan::quotient_hw(&red, negative);
            Some((
                [
                    poly.value_hw(j, SIN_QUARTER, &red, negative),
                    poly.value_hw(j, COS_QUARTER, &red, false),
                ],
                t,
                tan::bound(&t, 0.0),
            ))
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// `|hi + lo|` in 382-bit fixed point scaled by `2^-exp`, within one
    /// unit: `lo` may have bits below the grid where the value is close to
    /// a representable one (`sin_pi(1/6)` near 1/2), and is truncated.
    fn to_fixed(hi: f64, lo: f64, exp: i32) -> [u64; 6] {
        let h = fixed::from_f64::<6>(hi.abs(), exp);
        if lo == 0.0 {
            return h;
        }
        let grid = exp - 382;
        let lo_abs = if grid < -1074 {
            lo.abs()
        } else {
            let unit = exact_pow2(grid);
            (lo.abs() / unit).trunc() * unit
        };
        if lo_abs == 0.0 {
            return h;
        }
        let l = fixed::from_f64::<6>(lo_abs, exp);
        if (lo < 0.0) == (hi < 0.0) {
            fixed::add(&h, &l)
        } else {
            fixed::sub(&h, &l)
        }
    }

    /// `|a - b| 2^exp` as an `f64`.
    fn distance(a: &[u64; 6], b: &[u64; 6], exp: i32) -> f64 {
        let diff = if fixed::less(a, b) {
            fixed::sub(b, a)
        } else {
            fixed::sub(a, b)
        };
        f64::from_bits(fixed::round_f64(&diff, exp).0)
    }

    /// The 382-bit reference for `sin(pi x)` (`quarter = 0`), `cos(pi x)`
    /// (1) or `tan(pi x)` (2): magnitude, scale and sign.
    fn reference(x: f64, quarter: usize) -> ([u64; 6], i32, bool) {
        let ax = x.to_bits() & !SIGN;
        let negative = x.is_sign_negative();
        let xr = reduce_exact(ax).0;
        if quarter != COS_QUARTER && xr.to_bits() < SMALL {
            let t = tiny::<6>(xr);
            if quarter == SIN_QUARTER {
                return (t.sin, t.exp, negative);
            }
            return (fixed::div(&t.sin, &t.cos), t.exp, negative);
        }
        let (n, f) = phase::<6>(xr);
        if quarter == 2 {
            let q = tan::fixed_quotient_at(n, &f, negative);
            return (q.value, q.exp, q.negative);
        }
        let (v, neg) = fixed_signed_at(n, &f, quarter, negative && quarter == SIN_QUARTER);
        (v, 0, neg)
    }

    /// The fast path's values, on each path, lie within the bounds they hand
    /// the rounding test, with the test's own margin, measured against the
    /// accurate path's 382-bit values; the largest ratio of error to bound
    /// stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let mut worst: f64 = 0.0;
        for x in inputs(count, 0x0123_4567_89ab_cdef) {
            for (values, t, t_err) in fast_values(x).into_iter().flatten() {
                let cases = [
                    (values[0].hi, values[0].lo, values[0].err, SIN_QUARTER),
                    (values[1].hi, values[1].lo, values[1].err, COS_QUARTER),
                    (t.hi, t.lo, t_err, 2),
                ];
                for (hi, lo, err, which) in cases {
                    let (value, exp, negative) = reference(x, which);
                    if hi != 0.0 {
                        assert_eq!(hi < 0.0, negative, "{x:e} {which}");
                    }
                    // The unit `to_fixed` may truncate.
                    let error = distance(&to_fixed(hi, lo, exp), &value, exp)
                        + if exp - 382 < -1074 {
                            0.0
                        } else {
                            exact_pow2(exp - 382)
                        };
                    let margin = exact_pow2(-53) * (lo.abs() + err);
                    assert!(
                        error * (1.0 + exact_pow2(-40)) + margin <= err,
                        "{x:e} {which}: error {error:e}, bound {err:e}"
                    );
                    worst = worst.max((error + margin) / err);
                }
            }
        }
        assert!(worst < 0.5, "{worst}");
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for x in inputs(count, 0xfedc_ba98_7654_3210) {
            let negative = x.is_sign_negative();
            let xr = reduce_exact(x.to_bits() & !SIGN).0;
            for (values, t, t_err) in fast_values(x).into_iter().flatten() {
                for (fast, quarter, neg) in [
                    (&values[0], SIN_QUARTER, negative),
                    (&values[1], COS_QUARTER, false),
                ] {
                    if quarter == COS_QUARTER && xr < exact_pow2(-29) {
                        continue;
                    }
                    if let Some(y) = f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
                        decided += 1;
                        assert_eq!(
                            fixed_value::<2>(xr, quarter, neg),
                            (y.to_bits(), true),
                            "{x:e}"
                        );
                        assert_eq!(
                            fixed_value::<6>(xr, quarter, neg),
                            (y.to_bits(), true),
                            "{x:e}"
                        );
                    }
                }
                if let Some(y) = f64_if_unambiguous(t.hi, t.lo, t_err) {
                    decided += 1;
                    assert_eq!(fixed_tan::<2>(xr, negative), (y.to_bits(), true), "{x:e}");
                    assert_eq!(fixed_tan::<6>(xr, negative), (y.to_bits(), true), "{x:e}");
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }
}
