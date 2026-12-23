//! The two-argument arctangent, in radians and in half-turns.
//!
//! `atan2(y, x)` reduces to `theta = atan(r)` with `r = u/v`,
//! `u = min(|x|, |y|)` and `v = max(|x|, |y|)`, so `0 < r <= 1`, then to
//! `c ± theta` with `c` one of 0, `pi/2` and `pi` (or 0, `1/2` and 1 in
//! half-turns), and the sign of `y`. Both arguments are first scaled by one
//! power of 2, exactly, so that the larger lies in `[1, 2)`. `theta` comes
//! from [`atan`](super::atan)'s small branch below `2^-7` and from its cells
//! above, with `h = (u - a v)/(v + a u)` formed from `u` and `v` directly, so
//! that its numerator is exact. Where the rounding test fails, the accurate
//! path sums the arctangent series in fixed point from the exact rational
//! `r`, at 126 and then 382 bits; for `x > 0` and `|y/x| < 2^-1021`, where
//! `y/x` may lie exactly halfway between two subnormal numbers, it rounds the
//! quotient exactly instead. See `docs/functions/f64-atan2.md`.

use super::atan::{CELLS, INF, SIGN, cell, correction_portable, fixed_err, sum};
use super::atan_pi::mul_inv_pi_portable;
use super::tables::atan::{ATAN_T, HALF_PI};
use super::trig::round_within;
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::fixed_math::atan_series;
use crate::common::fixed_tables::{ATAN_FIX, HALF_PI_FIX, INV_PI_FIX, PI_FIX};
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// The fraction field.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// The largest difference of exponents of `v` and `u` the fast path takes:
/// up to it, the scaled `u` is at least `2^-958`, and `r > 2^-959`, so every
/// product of the fast path, and of `atan2_pi`'s product by `1/pi`, stays
/// exact or normal. Beyond it, the result is `±pi/2`, `±pi` (or `±1/2`,
/// `±1`) rounded, or, for `x > 0` and `|y| < |x|`, the accurate path's.
const GAP_MAX: u32 = 958;

/// `pi` as a double-double: twice [`HALF_PI`], exactly.
const PI: (f64, f64) = (2.0 * HALF_PI.0, 2.0 * HALF_PI.1);

/// `RN(3 pi/4)`, the result of `atan2(inf, -inf)`.
const THREE_PI_4: f64 = f64::from_bits(0x4002_d97c_7f33_21d2);

/// The fast path's error bound relative to `|hi|`: `2^-65`, above the
/// `2^-65.67` of the error analysis in `docs/functions/f64-atan2.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 65) << 52);

/// Returns the angle of the point `(x, y)` from the positive `x` axis, in
/// radians in `[-pi, pi]`, correctly rounded: the arctangent of `y/x`, in the
/// quadrant of `(x, y)`.
///
/// Replaces [`f64::atan2`](https://doc.rust-lang.org/std/primitive.f64.html#method.atan2):
/// `y.atan2(x)` becomes `atan2(y, x)`. [`atan2_const`] is the same function as
/// a `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `y` | `x` | result |
/// |---|---|---|
/// | `±0` | `+0` or `x > 0` | `±0` |
/// | `±0` | `-0` or `x < 0` | `±pi`, rounded |
/// | `y != 0` | `±0` | `±pi/2`, rounded, with the sign of `y` |
/// | `±inf` | `+inf` | `±pi/4`, rounded |
/// | `±inf` | `-inf` | `±3pi/4`, rounded |
/// | `±inf` | finite | `±pi/2`, rounded |
/// | finite `y != 0` | `+inf` | `±0` |
/// | finite `y != 0` | `-inf` | `±pi`, rounded |
/// | NaN | any | `y`, quieted |
/// | not NaN | NaN | `x`, quieted |
///
/// `atan2(-y, x) = -atan2(y, x)`. The result is exact only when it is 0, and
/// subnormal for `x > 0` and `|y/x|` below about `2^-1022`.
///
/// # Method
///
/// With `u = min(|x|, |y|)` and `v = max(|x|, |y|)`, scaled by one power of
/// 2 so that `v` lies in `[1, 2)`, `atan(u/v)` is `h + h^3 Q(h^2)` for
/// `h = u/v` below `2^-7`, and above, `atan(a) + atan(h)` with
/// `h = (u - a v)/(v + a u)`, `a` the centre of the cell of `u/v` from
/// [`atan`](super::atan)'s table, in double-double; then it is added to or
/// subtracted from 0, `pi/2` or `pi`. If the rounding test fails (about one
/// input in 2^11.5), the arctangent series is summed in 126-bit fixed point
/// from the exact `u/v`, and in 382-bit fixed point where that cannot
/// decide. On AArch64 the fast path uses the hardware's fused multiply-add;
/// elsewhere, and in [`atan2_const`], only binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    hw_or_portable!(atan2_hw::<false>(y, x), atan2_portable::<false>(y, x))
}

/// Returns the angle of the point `(x, y)` from the positive `x` axis, in
/// radians, correctly rounded, as a `const fn`.
///
/// The same function as [`atan2`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn atan2_const(y: f64, x: f64) -> f64 {
    atan2_portable::<false>(y, x)
}

/// Returns the angle of the point `(x, y)` from the positive `x` axis divided
/// by pi, `atan2(y, x)/pi`, in half-turns in `[-1, 1]`, correctly rounded.
///
/// [`atan2_pi_const`] is the same function as a `const fn`, with the same
/// result for every input.
///
/// # Special values
///
/// As for [`atan2`], in half-turns: `±pi` becomes `±1`, `±pi/2` becomes
/// `±1/2`, `±pi/4` becomes `±1/4` and `±3pi/4` becomes `±3/4`, all exact.
///
/// `atan2_pi(-y, x) = -atan2_pi(y, x)`. The result is exact only for `y = 0`,
/// `x = 0` or `|y| = |x|` (`±1/4` and `±3/4`), and subnormal for `x > 0` and
/// `|y/x|` below about `pi 2^-1022`.
///
/// # Method
///
/// As for [`atan2`], with `atan(u/v)` multiplied by `1/pi` as a
/// double-double and added to or subtracted from 0, `1/2` or 1, exactly.
#[must_use]
#[inline]
pub fn atan2_pi(y: f64, x: f64) -> f64 {
    hw_or_portable!(atan2_hw::<true>(y, x), atan2_portable::<true>(y, x))
}

/// Returns the angle of the point `(x, y)` from the positive `x` axis divided
/// by pi, correctly rounded, as a `const fn`.
///
/// The same function as [`atan2_pi`], with the same result for every input;
/// see there for special values and the method.
#[must_use]
#[inline]
pub const fn atan2_pi_const(y: f64, x: f64) -> f64 {
    atan2_portable::<true>(y, x)
}

/// The arguments of `atan2(y, x)`, reduced: `u/v = (small/big) 2^-gap`.
#[derive(Clone, Copy)]
struct Parts {
    /// The significands of `u = min(|x|, |y|)` and `v = max(|x|, |y|)`, in
    /// `[2^52, 2^53)`, normalized for subnormal arguments.
    small: u64,
    big: u64,
    /// The exponent of `v` less that of `u`, at least 0.
    gap: u32,
    /// Whether `|y| > |x|`, so that `u = |x|`.
    swapped: bool,
    x_neg: bool,
    y_neg: bool,
}

/// Whether the bits `u` are those of 0, an infinity or a NaN.
#[inline(always)]
const fn is_special(u: u64) -> bool {
    (u & !SIGN).wrapping_sub(1) >= INF - 1
}

/// The significand of the positive finite nonzero number with bits `a`, in
/// `[2^52, 2^53)`, and its exponent field (as if the exponent range were
/// unbounded below, for a subnormal).
#[inline(always)]
const fn sig_exp(a: u64) -> (u64, i32) {
    if a >> 52 == 0 {
        let lz = a.leading_zeros().wrapping_sub(11);
        #[allow(clippy::cast_possible_wrap, reason = "lz <= 63")]
        (a << lz, 1_i32.wrapping_sub(lz as i32))
    } else {
        #[allow(clippy::cast_possible_truncation, reason = "the exponent field")]
        ((a & FRAC) | (1 << 52), (a >> 52) as i32)
    }
}

/// The [`Parts`] of finite nonzero `y` and `x`, from their bits.
#[inline(always)]
const fn split(uy: u64, ux: u64) -> Parts {
    let (ay, ax) = (uy & !SIGN, ux & !SIGN);
    let swapped = ay > ax;
    let (u, v) = if swapped { (ax, ay) } else { (ay, ax) };
    let (small, eu) = sig_exp(u);
    let (big, ev) = sig_exp(v);
    #[allow(clippy::cast_sign_loss, reason = "v >= u, so ev >= eu")]
    let gap = ev.wrapping_sub(eu) as u32;
    Parts {
        small,
        big,
        gap,
        swapped,
        x_neg: ux >> 63 != 0,
        y_neg: uy >> 63 != 0,
    }
}

/// `u` and `v` scaled by the power of 2 that puts `v` in `[1, 2)`, for
/// `gap <= GAP_MAX`: `u` is then at least `2^-958`, normal.
#[inline(always)]
const fn scaled(p: &Parts) -> (f64, f64) {
    let v = f64::from_bits(ONE | (p.big & FRAC));
    let u = f64::from_bits((1023_u64.wrapping_sub(p.gap as u64) << 52) | (p.small & FRAC));
    (u, v)
}

/// `atan2(y, x)` (`PI_FORM` false) or `atan2_pi(y, x)` in binary64 and
/// integer arithmetic.
#[inline(always)]
const fn atan2_portable<const PI_FORM: bool>(y: f64, x: f64) -> f64 {
    let (uy, ux) = (y.to_bits(), x.to_bits());
    if is_special(uy) || is_special(ux) {
        return special(y, x, PI_FORM);
    }
    let p = split(uy, ux);
    if p.gap > GAP_MAX {
        return far(y, x, &p, PI_FORM);
    }
    let (u, v) = scaled(&p);
    let theta = theta_portable(u, v);
    let theta = if PI_FORM {
        mul_inv_pi_portable(theta)
    } else {
        theta
    };
    finish(octant(theta, &p, PI_FORM), y, x, PI_FORM)
}

with_hw! {
    use super::atan::correction_hw;
    use super::atan_pi::mul_inv_pi_hw;

    /// [`atan2_portable`] with hardware fused multiply-add in the fast path
    /// and in the product by `1/pi`.
    #[inline(always)]
    fn atan2_hw<const PI_FORM: bool>(y: f64, x: f64) -> f64 {
        let (uy, ux) = (y.to_bits(), x.to_bits());
        if is_special(uy) || is_special(ux) {
            return special(y, x, PI_FORM);
        }
        let p = split(uy, ux);
        if p.gap > GAP_MAX {
            return far(y, x, &p, PI_FORM);
        }
        let (u, v) = scaled(&p);
        let theta = theta_hw(u, v);
        let theta = if PI_FORM { mul_inv_pi_hw(theta) } else { theta };
        finish(octant(theta, &p, PI_FORM), y, x, PI_FORM)
    }

    /// [`theta_portable`] with fused multiply-add for the exact products and
    /// remainders, and in the correction. Each step rounds no more than the
    /// portable one, so its bound holds.
    #[inline(always)]
    fn theta_hw(u: f64, v: f64) -> Dd {
        use crate::common::hw::fma;
        let rh = u / v;
        if rh.to_bits() < CELLS {
            let inv = 1.0 / v;
            let tl = fma(-rh, v, u) * inv;
            let z = rh * rh;
            return Dd {
                hi: rh,
                lo: fma(-z, tl, tl) + correction_hw(rh),
            };
        }
        let (i, a) = cell(rh.to_bits());
        let ph = a * v;
        let n = dd::fast_two_sum(u - ph, -fma(a, v, -ph));
        let qh = a * u;
        let d = dd::two_sum(v, qh);
        let dl = d.lo + fma(a, u, -qh);
        let th = n.hi / d.hi;
        let inv = 1.0 / d.hi;
        let tl = fma(-th, dl, fma(-th, d.hi, n.hi) + n.lo) * inv;
        let (bh, bl) = ATAN_T[i];
        sum(bh, bl, th, tl, correction_hw(th))
    }
}

/// `atan(u/v)` for `u` and `v` from [`scaled`], `2^-959 < u/v <= 1`, as an
/// unnormalized double-double within `2^-65.67` of it, relative, with the
/// rounding test's margin.
///
/// With `rh = RN(u/v)`: below `2^-7`, `h = u/v = rh + tl` with the remainder
/// `u - rh v` exact, and `atan(h) = rh + tl (1 - rh^2) + rh^3 Q(rh^2)`; from
/// `2^-7` on, the cell of `rh` gives the anchor `a`, and
/// `h = (u - a v)/(v + a u)`: `a v` by TwoProduct, `u - (a v).hi` exact
/// (Sterbenz's lemma), and the numerator `n` exact as a double-double; `a u`
/// by TwoProduct and `v + (a u).hi` by TwoSum, the low parts added with one
/// rounding; `th = RN(n.hi/dh)` with its remainder exact, and
/// `tl = (n.hi - th dh + n.lo - th dl) RN(1/dh)`. Then
/// `atan(a) + th + tl + th^3 Q(th^2)` as in `atan`.
#[inline(always)]
const fn theta_portable(u: f64, v: f64) -> Dd {
    let rh = u / v;
    if rh.to_bits() < CELLS {
        let inv = 1.0 / v;
        let p = dd::two_prod(rh, v);
        let tl = ((u - p.hi) - p.lo) * inv;
        let z = rh * rh;
        return Dd {
            hi: rh,
            lo: (tl - z * tl) + correction_portable(rh),
        };
    }
    let (i, a) = cell(rh.to_bits());
    let p = dd::two_prod(a, v);
    // u - p.hi is exact, and either 0 or at least half an ulp of p.hi, so at
    // least |p.lo|: FastTwoSum gives the numerator exactly.
    let n = dd::fast_two_sum(u - p.hi, -p.lo);
    let q = dd::two_prod(a, u);
    let d = dd::two_sum(v, q.hi);
    let dl = d.lo + q.lo;
    let th = n.hi / d.hi;
    let inv = 1.0 / d.hi;
    let r = dd::two_prod(th, d.hi);
    let rem = (n.hi - r.hi) - r.lo;
    let tl = ((rem + n.lo) - th * dl) * inv;
    let (bh, bl) = ATAN_T[i];
    sum(bh, bl, th, tl, correction_portable(th))
}

/// `c ± theta` with the sign of `y`, for `theta` from [`theta_portable`] (or
/// divided by `pi`, for the `pi` form): `theta` for `x > 0` and `|y| <= |x|`,
/// `pi/2 - theta` for `x > 0` and `|y| > |x|`, `pi - theta` for `x < 0` and
/// `|y| <= |x|`, and `pi/2 + theta` for `x < 0` and `|y| > |x|` (`1/2` and 1
/// for the `pi` form). A sum is formed by FastTwoSum on the high parts (the
/// constant is the larger: `theta <= pi/4`) and the low parts added to its
/// error.
#[inline(always)]
const fn octant(theta: Dd, p: &Parts, pi: bool) -> Dd {
    let (half, whole) = if pi {
        ((0.5, 0.0), (1.0, 0.0))
    } else {
        (HALF_PI, PI)
    };
    let (base, minus) = match (p.x_neg, p.swapped) {
        (false, false) => return signed(theta, p.y_neg),
        (false, true) => (half, true),
        (true, false) => (whole, true),
        (true, true) => (half, false),
    };
    let (th, tl) = if minus {
        (-theta.hi, -theta.lo)
    } else {
        (theta.hi, theta.lo)
    };
    let s = dd::fast_two_sum(base.0, th);
    signed(
        Dd {
            hi: s.hi,
            lo: (base.1 + tl) + s.lo,
        },
        p.y_neg,
    )
}

/// `v`, negated if `negative`.
#[inline(always)]
const fn signed(v: Dd, negative: bool) -> Dd {
    if negative {
        Dd {
            hi: -v.hi,
            lo: -v.lo,
        }
    } else {
        v
    }
}

/// The fast path's value `v` if its rounding test passes, and the accurate
/// path's result otherwise.
#[inline(always)]
const fn finish(v: Dd, y: f64, x: f64, pi: bool) -> f64 {
    let err = ERR_REL * v.hi.abs();
    match f64_if_unambiguous(v.hi, v.lo, err) {
        Some(result) => result,
        None => accurate(y, x, pi),
    }
}

/// `atan2(y, x)` or `atan2_pi(y, x)` where `y` or `x` is 0, infinite or NaN.
#[cold]
#[inline(never)]
const fn special(y: f64, x: f64, pi: bool) -> f64 {
    let (uy, ux) = (y.to_bits(), x.to_bits());
    let (ay, ax) = (uy & !SIGN, ux & !SIGN);
    if ay > INF {
        return quiet_f64(y);
    }
    if ax > INF {
        return quiet_f64(x);
    }
    let x_neg = ux >> 63 != 0;
    // The magnitude in units of pi/4: 0, 1, 2, 3 or 4.
    let quarters = if ay == 0 || ax == INF && ay != INF {
        // y = ±0, or finite y against an infinite x: 0 or pi.
        if x_neg { 4 } else { 0 }
    } else if ay == INF && ax == INF {
        if x_neg { 3 } else { 1 }
    } else {
        // x = ±0 with y != 0, or y infinite against a finite x.
        2
    };
    let magnitude = match (quarters, pi) {
        (0, _) => 0.0,
        (1, false) => 0.5 * HALF_PI.0,
        (2, false) => HALF_PI.0,
        (3, false) => THREE_PI_4,
        (_, false) => PI.0,
        (1, true) => 0.25,
        (2, true) => 0.5,
        (3, true) => 0.75,
        (_, true) => 1.0,
    };
    if uy >> 63 != 0 { -magnitude } else { magnitude }
}

/// `atan2(y, x)` or `atan2_pi(y, x)` for a difference of exponents beyond
/// [`GAP_MAX`], `u/v < 2^-957`: for `|y| > |x|`, `±pi/2 ∓ u/v` rounds to
/// `±RN(pi/2)` (`±1/2`), which lies `2^-53.86` from `pi/2` and `2^-53` from
/// the midpoints beside it; for `x < 0`, `±(pi - u/v)` rounds to `±RN(pi)`
/// (`±1`) likewise; and for `x > 0` the result is the accurate path's.
#[cold]
#[inline(never)]
const fn far(y: f64, x: f64, p: &Parts, pi: bool) -> f64 {
    let magnitude = match (p.swapped, p.x_neg, pi) {
        (true, _, false) => HALF_PI.0,
        (true, _, true) => 0.5,
        (false, true, false) => PI.0,
        (false, true, true) => 1.0,
        (false, false, _) => return accurate(y, x, pi),
    };
    if p.y_neg { -magnitude } else { magnitude }
}

/// `atan2(y, x)` or `atan2_pi(y, x)` for finite nonzero `y` and `x` where the
/// fast path's rounding test failed or the gap is beyond [`GAP_MAX`]: for
/// `atan2` with `x > 0` and `|y/x| < 2^-1021`, [`tiny_quotient`]; otherwise
/// from [`fixed_value`] at 126 fractional bits, or at 382 where those cannot
/// decide.
#[cold]
#[inline(never)]
const fn accurate(y: f64, x: f64, pi: bool) -> f64 {
    let p = split(y.to_bits(), x.to_bits());
    if !pi && !p.x_neg && !p.swapped && scale_of(&p).1 >= 1021 {
        return tiny_quotient(&p);
    }
    let (bits, decided) = fixed_value::<2>(&p, pi);
    if decided {
        return f64::from_bits(bits);
    }
    // Undecided at 126 bits only if the value is within 2^-115 relative of
    // a midpoint between two f64 values; at 382 bits the bound is under
    // 2^-370 relative.
    f64::from_bits(fixed_value::<6>(&p, pi).0)
}

/// `u/v = X 2^-s` with `X = small/den` in `[1/2, 1)`: `den` and `s`.
#[inline(always)]
const fn scale_of(p: &Parts) -> (u64, i32) {
    #[allow(clippy::cast_possible_wrap, reason = "gap <= 2098")]
    let gap = p.gap as i32;
    if p.small < p.big {
        (p.big, gap)
    } else {
        (p.big.wrapping_mul(2), gap.wrapping_sub(1))
    }
}

/// `atan2(y, x)` for `x > 0` and `u/v = |y/x| < 2^-1021`: `u/v` rounded to
/// the grid of `2^-1074`, a tie toward zero, with the sign of `y`.
///
/// `atan(r)` lies below `r` by under `r^3/3 < 2^-2042 r`. Where `r` is not a
/// midpoint between two neighbouring numbers of the grid, it lies at least
/// `2^-107 r` from one: `|y| - m |x|`, for a midpoint `m`, is a nonzero
/// multiple of the least of the units of `y` and of `m x`, at least
/// `2^-107 |y|`. So `atan(r)` rounds as `r` does; and where `r` is a
/// midpoint, which a quotient below `2^-1021` can be, `atan(r)` lies just
/// below it and rounds toward zero.
const fn tiny_quotient(p: &Parts) -> f64 {
    let (den, s) = scale_of(p);
    // r 2^1074 = (small/den) 2^k with k = 1074 - s <= 53; below 1/2 for k < 0.
    let k = 1074_i32.wrapping_sub(s);
    let magnitude = if k < 0 {
        0
    } else {
        #[allow(clippy::cast_sign_loss, reason = "0 <= k <= 53")]
        let num = (p.small as u128) << (k as u32);
        let den = den as u128;
        let (q, rem) = fixed::div_rem(num, den);
        #[allow(clippy::cast_possible_truncation, reason = "q <= 2^53")]
        let q = q as u64;
        if rem.wrapping_mul(2) > den {
            q.wrapping_add(1)
        } else {
            q
        }
    };
    f64::from_bits(magnitude | ((p.y_neg as u64) << 63))
}

/// `atan2(y, x)` or `atan2_pi(y, x)` in `N`-limb fixed point: the bits of its
/// rounding to `f64`, subnormal results on the subnormal grid, and whether
/// every value within [`fixed_err`] units of it rounds the same way.
const fn fixed_value<const N: usize>(p: &Parts, pi: bool) -> (u64, bool) {
    let (value, exp) = fixed_atan2::<N>(p, pi);
    round_within(
        &value,
        exp,
        p.y_neg,
        &fixed::add_units(&[0; N], fixed_err::<N>()),
    )
}

/// `|atan2(y, x)|`, or `|atan2_pi(y, x)|` if `pi`, as `value 2^exp` in
/// `N`-limb fixed point, within [`fixed_err`] units.
///
/// With `u/v = X 2^-s` ([`scale_of`]):
///
/// - Below `2^-5` (`s >= 5`), scaled: `X` from one truncating division, and
///   `theta 2^s = X S(X^2 2^-2s)` from [`atan_series`], at the scale `2^-s`.
/// - From `2^-5` on (the gap at most 5), `u/v = A/B` with `A = small` and
///   `B = big 2^gap < 2^59`; `k = round(16 A/B)` in `1..=16` from an integer
///   division, and `theta = atan(k/16) + atan(t)` with
///   `t = (16 A - k B)/(16 B + k A)`, an exact ratio of integers below `2^63`,
///   `|t| <= 2^-5`.
///
/// For the `pi` form `theta` is multiplied by `1/pi` truncated. Then the
/// octant's constant: `theta` itself, at its scale, for `x > 0` and
/// `|y| <= |x|`; otherwise `theta` shifted to the scale 1 and subtracted from
/// `pi/2` or `pi`, or added to `pi/2` (`1/2` and 1, exact, for the `pi` form).
const fn fixed_atan2<const N: usize>(p: &Parts, pi: bool) -> ([u64; N], i32) {
    let (den, s) = scale_of(p);
    let (theta, exp) = if s >= 5 {
        let big_x = fixed::ratio::<N>(p.small, den);
        #[allow(clippy::cast_sign_loss, reason = "s >= 5")]
        let w = fixed::shr(&fixed::mul(&big_x, &big_x), (s as u32).wrapping_mul(2));
        (fixed::mul(&big_x, &atan_series(&w)), s.wrapping_neg())
    } else {
        let a = p.small;
        // gap <= 5 here: B < 2^59, 32 A < 2^58.
        let b = p.big << p.gap;
        let k = fixed::div_rem_u64(a.wrapping_mul(32), b).0.wrapping_add(1) >> 1;
        let a16 = a.wrapping_mul(16);
        let c = k.wrapping_mul(b);
        let t_den = b.wrapping_mul(16).wrapping_add(k.wrapping_mul(a));
        let (num, t_negative) = if a16 >= c {
            (a16.wrapping_sub(c), false)
        } else {
            (c.wrapping_sub(a16), true)
        };
        let t = fixed::ratio::<N>(num, t_den);
        let at = fixed::mul(&t, &atan_series(&fixed::mul(&t, &t)));
        // 1 <= k <= 16; the clamp only keeps the index in range for the
        // compiler.
        let k = if k > 16 { 16 } else { k as usize };
        let base = fixed::truncate::<N>(&ATAN_FIX[k]);
        let theta = if t_negative {
            fixed::sub(&base, &at)
        } else {
            fixed::add(&base, &at)
        };
        (theta, 0)
    };
    let theta = if pi {
        fixed::mul(&theta, &fixed::truncate::<N>(&INV_PI_FIX))
    } else {
        theta
    };
    if !p.x_neg && !p.swapped {
        return (theta, exp);
    }
    #[allow(clippy::cast_sign_loss, reason = "exp <= 0")]
    let theta = fixed::shr(&theta, exp.wrapping_neg() as u32);
    let base = match (p.x_neg && !p.swapped, pi) {
        (false, false) => fixed::truncate::<N>(&HALF_PI_FIX),
        (true, false) => fixed::truncate::<N>(&PI_FIX),
        (false, true) => fixed::half::<N>(),
        (true, true) => fixed::one::<N>(),
    };
    let value = if p.x_neg && p.swapped {
        fixed::add(&base, &theta)
    } else {
        fixed::sub(&base, &theta)
    };
    (value, 0)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::super::atan::tests::{distance, next, to_fixed};
    use super::*;
    use crate::common::exact_pow2;

    /// `atan2` at run time and as `const fn`.
    const RADIANS: [fn(f64, f64) -> f64; 2] = [atan2, atan2_const];

    /// `atan2_pi` at run time and as `const fn`.
    const HALF_TURNS: [fn(f64, f64) -> f64; 2] = [atan2_pi, atan2_pi_const];

    fn check(fs: [fn(f64, f64) -> f64; 2], y: f64, x: f64, want: f64) {
        for f in fs {
            let got = f(y, x);
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "({y:e}, {x:e}): got {got:e} ({:#x}), want {want:e} ({:#x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn special_values() {
        let pi = PI.0;
        let half_pi = HALF_PI.0;
        let quarter_pi = 0.5 * HALF_PI.0;
        let inf = f64::INFINITY;
        let nan_y = f64::from_bits(0xfff0_0000_0000_0001);
        let nan_x = f64::from_bits(0x7ff4_0000_0000_0000);
        for f in RADIANS.into_iter().chain(HALF_TURNS) {
            assert_eq!(f(nan_y, nan_x).to_bits(), 0xfff8_0000_0000_0001);
            assert_eq!(f(nan_y, 1.0).to_bits(), 0xfff8_0000_0000_0001);
            assert_eq!(f(0.0, nan_x).to_bits(), 0x7ffc_0000_0000_0000);
            assert_eq!(f(inf, nan_x).to_bits(), 0x7ffc_0000_0000_0000);
        }
        // [y, x, atan2, atan2_pi] for positive y; negative y negates.
        let tiny = f64::from_bits(1);
        for (y, x, radians, half_turns) in [
            (0.0, 0.0, 0.0, 0.0),
            (0.0, tiny, 0.0, 0.0),
            (0.0, inf, 0.0, 0.0),
            (0.0, -0.0, pi, 1.0),
            (0.0, -tiny, pi, 1.0),
            (0.0, -inf, pi, 1.0),
            (tiny, 0.0, half_pi, 0.5),
            (tiny, -0.0, half_pi, 0.5),
            (f64::MAX, 0.0, half_pi, 0.5),
            (inf, 0.0, half_pi, 0.5),
            (inf, -tiny, half_pi, 0.5),
            (inf, f64::MAX, half_pi, 0.5),
            (inf, inf, quarter_pi, 0.25),
            (inf, -inf, THREE_PI_4, 0.75),
            (tiny, inf, 0.0, 0.0),
            (f64::MAX, inf, 0.0, 0.0),
            (tiny, -inf, pi, 1.0),
            (f64::MAX, -inf, pi, 1.0),
        ] {
            check(RADIANS, y, x, radians);
            check(RADIANS, -y, x, -radians);
            check(HALF_TURNS, y, x, half_turns);
            check(HALF_TURNS, -y, x, -half_turns);
        }
    }

    /// MPFR's results (mpmath at 4000 bits) for positive `y` and `x`:
    /// `[y, x, atan2(y, x), atan2(y, -x), atan2_pi(y, x), atan2_pi(y, -x)]`:
    /// `|y| = |x|`, both sides of the cells' threshold `2^-7`, of the scaled
    /// accurate path's `2^-5` and of `GAP_MAX`, the extremes, subnormal
    /// results with exact midpoints among the quotients, and one of
    /// CORE-MATH's worst cases.
    #[test]
    fn known_values() {
        let cases: [[u64; 6]; 29] = [
            [
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3fe921fb54442d18,
                0x4002d97c7f3321d2,
                0x3fd0000000000000,
                0x3fe8000000000000,
            ],
            [
                0x4008000000000000,
                0x4008000000000000,
                0x3fe921fb54442d18,
                0x4002d97c7f3321d2,
                0x3fd0000000000000,
                0x3fe8000000000000,
            ],
            [
                0x3ff0000000000000,
                0x4000000000000000,
                0x3fddac670561bb4f,
                0x40056c6e7397f5ae,
                0x3fc2e4051d9df308,
                0x3feb46feb898833e,
            ],
            [
                0x4000000000000000,
                0x3ff0000000000000,
                0x3ff1b6e192ebbe44,
                0x4000468a8ace4df6,
                0x3fd68dfd7131067c,
                0x3fe4b90147677cc2,
            ],
            [
                0x3ff0000000000000,
                0x3ff0000000000001,
                0x3fe921fb54442d17,
                0x4002d97c7f3321d2,
                0x3fcfffffffffffff,
                0x3fe8000000000000,
            ],
            [
                0x3f80000000000000,
                0x3ff0000000000000,
                0x3f7fffd555bbba97,
                0x400911fb69994f3b,
                0x3f645f15447510ac,
                0x3fefeba0eabb8aef,
            ],
            [
                0x3f7fffffffffffff,
                0x3ff0000000000000,
                0x3f7fffd555bbba96,
                0x400911fb69994f3b,
                0x3f645f15447510ab,
                0x3fefeba0eabb8aef,
            ],
            [
                0x3fa0000000000000,
                0x3ff0000000000000,
                0x3f9ffd55bba97625,
                0x4008e200a8ccda2c,
                0x3f845d7e15904628,
                0x3fefae8a07a9bee7,
            ],
            [
                0x3f9fffffffffffff,
                0x3ff0000000000000,
                0x3f9ffd55bba97624,
                0x4008e200a8ccda2c,
                0x3f845d7e15904627,
                0x3fefae8a07a9bee7,
            ],
            [
                0x418000000000000,
                0x3ff0000000000000,
                0x418000000000000,
                0x400921fb54442d18,
                0x3fe8ec8a4aeacc4,
                0x3ff0000000000000,
            ],
            [
                0x408000000000000,
                0x3ff0000000000000,
                0x408000000000000,
                0x400921fb54442d18,
                0x3ee8ec8a4aeacc4,
                0x3ff0000000000000,
            ],
            [
                0x418000000000000,
                0x3fffffffffffffff,
                0x408000000000001,
                0x400921fb54442d18,
                0x3ee8ec8a4aeacc5,
                0x3ff0000000000000,
            ],
            [
                0x3ff0000000000000,
                0x408000000000000,
                0x3ff921fb54442d18,
                0x3ff921fb54442d18,
                0x3fe0000000000000,
                0x3fe0000000000000,
            ],
            [
                0x1,
                0x1,
                0x3fe921fb54442d18,
                0x4002d97c7f3321d2,
                0x3fd0000000000000,
                0x3fe8000000000000,
            ],
            [
                0x7fefffffffffffff,
                0x7fefffffffffffff,
                0x3fe921fb54442d18,
                0x4002d97c7f3321d2,
                0x3fd0000000000000,
                0x3fe8000000000000,
            ],
            [
                0x7fefffffffffffff,
                0x1,
                0x3ff921fb54442d18,
                0x3ff921fb54442d18,
                0x3fe0000000000000,
                0x3fe0000000000000,
            ],
            [
                0x10000000000000,
                0x3ff8000000000000,
                0xaaaaaaaaaaaab,
                0x400921fb54442d18,
                0x36532bcf6f6c0,
                0x3ff0000000000000,
            ],
            [
                0x10000000000000,
                0x4008000000000000,
                0x5555555555555,
                0x400921fb54442d18,
                0x1b2995e7b7b60,
                0x3ff0000000000000,
            ],
            [
                0x3,
                0x4000000000000000,
                0x1,
                0x400921fb54442d18,
                0x0,
                0x3ff0000000000000,
            ],
            [
                0x1,
                0x4000000000000000,
                0x0,
                0x400921fb54442d18,
                0x0,
                0x3ff0000000000000,
            ],
            [
                0x1,
                0x3fffffffffffffff,
                0x1,
                0x400921fb54442d18,
                0x0,
                0x3ff0000000000000,
            ],
            [
                0x5,
                0x4000000000000000,
                0x2,
                0x400921fb54442d18,
                0x1,
                0x3ff0000000000000,
            ],
            [
                0x28000000000000,
                0x3ff0000000000000,
                0x28000000000000,
                0x400921fb54442d18,
                0xf476452575662,
                0x3ff0000000000000,
            ],
            [
                0x1fffffffffffff,
                0x3ff0000000000000,
                0x1fffffffffffff,
                0x400921fb54442d18,
                0xa2f9836e4e441,
                0x3ff0000000000000,
            ],
            [
                0xfffffffffffff,
                0x3fefffffffffffff,
                0xfffffffffffff,
                0x400921fb54442d18,
                0x517cc1b727221,
                0x3ff0000000000000,
            ],
            [
                0x3fb999999999999a,
                0x3fe6666666666666,
                0x3fc229aec47638dd,
                0x4007ff6067fcc98a,
                0x3fa72028ecef9844,
                0x3fee8dfd7131067c,
            ],
            [
                0x4024000000000000,
                0x4008000000000000,
                0x3ff4782cbabc8157,
                0x3ffdcbc9edcbd8da,
                0x3fda0fff67fb6811,
                0x3fe2f8004c024bf7,
            ],
            [
                0x170000000000000,
                0x3c30000000000000,
                0x530000000000000,
                0x400921fb54442d18,
                0x5145f306dc9c883,
                0x3ff0000000000000,
            ],
            [
                0x4385cb2354f48de7,
                0x4339d6599b6d23af,
                0x3ff88a4cf80cc666,
                0x3ff9b9a9b07b93cb,
                0x3fdf3edfa65b554a,
                0x3fe060902cd2555b,
            ],
        ];
        for [y, x, w, w_neg_x, wp, wp_neg_x] in cases {
            for (y_sign, x_sign) in [(0, 0), (0, SIGN), (SIGN, 0), (SIGN, SIGN)] {
                let (yy, xx) = (f64::from_bits(y | y_sign), f64::from_bits(x | x_sign));
                let (want, want_pi) = if x_sign == 0 {
                    (w, wp)
                } else {
                    (w_neg_x, wp_neg_x)
                };
                let (want, want_pi) = (want | y_sign, want_pi | y_sign);
                check(RADIANS, yy, xx, f64::from_bits(want));
                check(HALF_TURNS, yy, xx, f64::from_bits(want_pi));
                // The accurate path on its own, and in fixed point at 382
                // bits, which decides, and at 126, which agrees or defers;
                // the exact rounding of tiny quotients aside.
                assert_eq!(accurate(yy, xx, false).to_bits(), want, "({yy:e}, {xx:e})");
                assert_eq!(
                    accurate(yy, xx, true).to_bits(),
                    want_pi,
                    "({yy:e}, {xx:e})"
                );
                let p = split(yy.to_bits(), xx.to_bits());
                for (pi, want) in [(false, want), (true, want_pi)] {
                    if !pi && !p.x_neg && !p.swapped && scale_of(&p).1 >= 1021 {
                        continue;
                    }
                    assert_eq!(fixed_value::<6>(&p, pi), (want, true), "({yy:e}, {xx:e})");
                    let (bits, decided) = fixed_value::<2>(&p, pi);
                    assert!(!decided || bits == want, "({yy:e}, {xx:e})");
                }
            }
        }
    }

    /// Quotients `(2j + 1) 2^-1075`, exactly halfway between two subnormal
    /// numbers: `atan2` lies just below, and rounds toward zero; and just
    /// above such a quotient, away.
    #[test]
    fn tiny_quotient_midpoints() {
        let mut seed = 0x0f1e_2d3c_4b5a_6978;
        for i in 0..10_000 {
            let j = next(&mut seed) >> (12 + i % 52);
            let y = f64::from_bits(2 * j + 1);
            check(RADIANS, y, 2.0, f64::from_bits(j));
            check(RADIANS, -y, 2.0, -f64::from_bits(j));
            // x just below 2: the quotient lies above the midpoint.
            let below_two = f64::from_bits(2.0_f64.to_bits() - 1);
            check(RADIANS, y, below_two, f64::from_bits(j + 1));
        }
    }

    /// Pairs for the tests, of every sign: uniform over the bit patterns,
    /// uniform in `[0, 4)`, with the quotient next to a cell boundary, to
    /// `2^-7`, `2^-5` and 1, and with the gap near [`GAP_MAX`].
    fn inputs(count: u64, seed: u64) -> impl Iterator<Item = (f64, f64)> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let s = next(&mut seed);
            let finite = |b: u64| (b % (INF - 1)) + 1;
            let (ay, ax) = match i % 5 {
                0 => (finite(r & !SIGN), finite(s & !SIGN)),
                1 => (
                    ((r >> 11) as f64 * exact_pow2(-51)).to_bits().max(1),
                    ((s >> 11) as f64 * exact_pow2(-51)).to_bits().max(1),
                ),
                2 | 3 => {
                    // x in [1, 2), y = RN(x c) moved by a few ulps, with c a
                    // cell boundary 2^e (1 + m/16) (or 2^-5, or 1) times a
                    // power of 2.
                    let x = f64::from_bits(0x3ff0_0000_0000_0000 | (s >> 12));
                    let c = if i % 5 == 2 {
                        f64::from_bits(CELLS + (((r >> 8) % 113) << 48))
                    } else {
                        [exact_pow2(-7), exact_pow2(-5), 1.0][(r >> 8) as usize % 3]
                    };
                    let d = (r >> 40) % 64;
                    let y = (x * c).to_bits();
                    let y = if r & 1 == 0 { y + d } else { y - d };
                    let e = ((r >> 20) % 1500) << 52;
                    // Both scaled by one power of 2, within range.
                    (
                        y.wrapping_add(e).min(INF - 1),
                        x.to_bits().wrapping_add(e).min(INF - 1),
                    )
                }
                _ => {
                    let x = 0x3ff0_0000_0000_0000 | (s >> 12);
                    let gap = 950 + (r >> 8) % 20;
                    let y = ((1023 - gap) << 52) | (r >> 12);
                    (y, x)
                }
            };
            let (ay, ax) = if r >> 63 == 0 { (ay, ax) } else { (ax, ay) };
            (
                f64::from_bits(ay | ((s >> 1) & SIGN)),
                f64::from_bits(ax | ((s >> 2) & SIGN)),
            )
        })
    }

    /// The fast path's values of `|atan2(y, x)|` (or `|atan2_pi(y, x)|`) for
    /// finite nonzero `y` and `x` with a gap up to [`GAP_MAX`], on each path
    /// this target has.
    fn fast_values(y: f64, x: f64, pi: bool) -> [Option<Dd>; 2] {
        let p = split(y.to_bits() & !SIGN, x.to_bits());
        let (u, v) = scaled(&p);
        let theta = theta_portable(u, v);
        let theta = if pi {
            mul_inv_pi_portable(theta)
        } else {
            theta
        };
        let portable = octant(theta, &p, pi);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = {
            let theta = theta_hw(u, v);
            let theta = if pi { mul_inv_pi_hw(theta) } else { theta };
            Some(octant(theta, &p, pi))
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        [Some(portable), hw]
    }

    /// Whether the fast path takes `(y, x)`.
    fn fast(y: f64, x: f64) -> bool {
        let (uy, ux) = (y.to_bits(), x.to_bits());
        !is_special(uy) && !is_special(ux) && split(uy, ux).gap <= GAP_MAX
    }

    /// The fast path's values, on each path and in both forms, lie within
    /// the bound handed to the rounding test, with the test's own margin,
    /// measured against the accurate path's 382-bit values; the largest
    /// ratio of error to bound stays well below 1.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 200_000 };
        let worst = inputs(count, 0x0123_4567_89ab_cdef)
            .filter(|&(y, x)| fast(y, x))
            .map(|(y, x)| bound_ratio(y, x))
            .fold(0.0, f64::max);
        assert!(worst < 0.4, "{worst}");
    }

    /// The largest ratio, over both forms and every path, of the fast path's
    /// error at `(y, x)` to the bound handed to the rounding test, with the
    /// test's own margin; it panics past 1.
    fn bound_ratio(y: f64, x: f64) -> f64 {
        let mut worst: f64 = 0.0;
        for pi in [false, true] {
            let p = split(y.to_bits() & !SIGN, x.to_bits());
            let (value, exp) = fixed_atan2::<6>(&p, pi);
            // Measured at the scale 1, where the units are binary64 numbers;
            // the ratio to the bound does not change.
            let scale = exact_pow2(-exp);
            for v in fast_values(y, x, pi).into_iter().flatten() {
                let v = Dd {
                    hi: v.hi * scale,
                    lo: v.lo * scale,
                };
                let err = ERR_REL * v.hi;
                // The reference's error, and the unit `to_fixed` may
                // truncate.
                let error = distance(&to_fixed(v.hi, v.lo, 0), &value, 0)
                    + exact_pow2(-382) * (fixed_err::<6>() + 1) as f64;
                let margin = exact_pow2(-53) * (v.lo.abs() + err);
                assert!(
                    error + margin <= err,
                    "({y:e}, {x:e}), pi {pi}: error {error:e}, bound {err:e}"
                );
                worst = worst.max((error + margin) / err);
            }
        }
        worst
    }

    /// Where the numerator `u - a v` needs a low part: `v` within a few
    /// dozen ulps of 2 and `u/v` at the lower edge of a cell, so that
    /// `|u - a v|` just exceeds `2^-4 a` and is odd in units of
    /// `2^-57 a`. Random pairs almost never land there.
    #[test]
    fn fast_path_within_its_bound_at_cell_edges() {
        let mut found = 0;
        for i in 0..113_u64 {
            let start = f64::from_bits(CELLS + (i << 48));
            for k in 1..48_u64 {
                let v = f64::from_bits(2.0_f64.to_bits() - k);
                let u0 = (start * v).to_bits();
                for d in 0..8_u64 {
                    let u = f64::from_bits(u0 - d);
                    if (u / v).to_bits() >> 48 != start.to_bits() >> 48 {
                        continue;
                    }
                    let (_, a) = cell((u / v).to_bits());
                    let p = dd::two_prod(a, v);
                    if dd::fast_two_sum(u - p.hi, -p.lo).lo == 0.0 {
                        continue;
                    }
                    found += 1;
                    for (y, x) in [(u, v), (v, u), (-u, -v)] {
                        assert!(bound_ratio(y, x) < 0.4, "({y:e}, {x:e})");
                    }
                    if cfg!(miri) {
                        return;
                    }
                }
            }
        }
        assert!(found > 100, "{found}");
    }

    /// The rounding test's bound grows with the value: a fast value a
    /// quarter of the bound from a midpoint near `pi` goes to the accurate
    /// path, here that of `(1, 1)`.
    #[test]
    fn finish_scales_its_bound() {
        for (h, pi) in [(PI.0, false), (0.75, true), (1.0e-300, false)] {
            let half_ulp = f64::from_bits(h.to_bits() + 1) - h;
            let half_ulp = half_ulp / 2.0;
            let lo = half_ulp - ERR_REL * h / 4.0;
            let r = finish(Dd { hi: h, lo }, 1.0, 1.0, pi);
            assert_eq!(r, accurate(1.0, 1.0, pi), "{h:e}");
            // Well clear of the midpoint, the fast value stands.
            let r = finish(
                Dd {
                    hi: h,
                    lo: half_ulp / 2.0,
                },
                1.0,
                1.0,
                pi,
            );
            assert_eq!(r, h, "{h:e}");
        }
    }

    /// Wherever the fast path decides, the accurate path at 126 and at 382
    /// bits decides too, with the same result.
    #[test]
    fn accurate_path_agrees() {
        let count = if cfg!(miri) { 8 } else { 20_000 };
        let mut decided = 0;
        for (y, x) in inputs(count, 0xfedc_ba98_7654_3210).filter(|&(y, x)| fast(y, x)) {
            let p = split(y.to_bits(), x.to_bits());
            for pi in [false, true] {
                for v in fast_values(y, x, pi).into_iter().flatten() {
                    let (hi, lo) = if y < 0.0 {
                        (-v.hi, -v.lo)
                    } else {
                        (v.hi, v.lo)
                    };
                    if let Some(r) = f64_if_unambiguous(hi, lo, ERR_REL * v.hi) {
                        decided += 1;
                        let want = (r.to_bits(), true);
                        assert_eq!(fixed_value::<2>(&p, pi), want, "({y:e}, {x:e})");
                        assert_eq!(fixed_value::<6>(&p, pi), want, "({y:e}, {x:e})");
                    }
                }
            }
        }
        assert!(cfg!(miri) || decided > count, "{decided}");
    }

    /// The accurate path at 126 bits lies within its bound of the value at
    /// 382 bits, itself within a small fraction of a 126-bit unit of the
    /// exact value, in every branch and octant and in both forms, at every
    /// gap.
    #[test]
    fn accurate_bound_covers_error() {
        let count = if cfg!(miri) { 8 } else { 50_000 };
        for (y, x) in inputs(count, 0x5555_aaaa_3333_cccc) {
            let p = split(y.to_bits(), x.to_bits());
            for pi in [false, true] {
                let (narrow, exp) = fixed_atan2::<2>(&p, pi);
                let (wide, wide_exp) = fixed_atan2::<6>(&p, pi);
                assert_eq!(exp, wide_exp);
                let wide2 = [wide[4], wide[5]];
                let (lo, hi) = if fixed::less(&narrow, &wide2) {
                    (narrow, wide2)
                } else {
                    (wide2, narrow)
                };
                assert!(
                    !fixed::less(&fixed::add_units(&lo, fixed_err::<2>() - 1), &hi),
                    "({y:e}, {x:e}), pi {pi}"
                );
            }
        }
    }
}
