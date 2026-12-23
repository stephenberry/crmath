//! The Euclidean norm, `sqrt(x^2 + y^2)`.
//!
//! With `a = |x|` and `b = |y|` in binary64, `a^2` and `b^2` are exact (24
//! significant bits squared), their sum takes one rounding and the square root
//! another, so `r = sqrt(a^2 + b^2)` is within `1.5 * 2^-53` relative of
//! `hypot(x, y)`, and the rounding test decides all but a few inputs in 2^27.
//! Unlike the transcendental functions, `hypot` has exact results
//! (`hypot(3, 4) = 5`) and results exactly halfway between two `f32` values,
//! which no rounding test can resolve. Where the test fails, `r` lies within
//! two binary64 units of a midpoint `m`, and the sign of `a^2 + b^2 - m^2`,
//! computed exactly, decides: above, below, or a tie to even. Both inputs below
//! `2^-126` take an integer path instead. See `docs/functions/f32-hypot.md`.

use crate::common::dd;
use crate::common::round::f32_if_unambiguous_normal;
use crate::common::special::quiet_f32;
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// Relative error bound of the fast path's `r`: `1.5 * 2^-53` plus a term of
/// order 2^-107, under 2^-52.
const FAST_REL_ERR_LOG2: u32 = 52;

/// The bits of the least normal `f32`, `2^-126`.
const MIN_NORMAL: u32 = 0x0080_0000;

/// The bits of `+inf`.
const INF: u32 = 0x7f80_0000;

/// The low 29 bits of a binary64 significand: the bits below an `f32`'s.
const BELOW_F32: u64 = (1 << 29) - 1;

/// The low 29 bits of a binary64 midpoint between two `f32` values.
const HALF_F32_ULP: u64 = 1 << 28;

/// `2^128`, where binary64 values stop being `f32`-sized.
const TWO_128: f64 = 3.402_823_669_209_385e38;

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns `sqrt(x^2 + y^2)`, the length of the vector `(x, y)`, correctly
/// rounded, without overflow or underflow in between.
///
/// Replaces [`f32::hypot`](https://doc.rust-lang.org/std/primitive.f32.html#method.hypot):
/// `x.hypot(y)` becomes `hypot(x, y)`. [`hypot_const`] is the same function
/// as a `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | `y` | result |
/// |---|---|---|
/// | `±inf` | any, including NaN | `+inf` |
/// | any, including NaN | `±inf` | `+inf` |
/// | NaN | not `±inf` | `x`, quieted |
/// | finite | NaN | `y`, quieted |
/// | `±0` | `±0` | `+0` |
///
/// An infinite argument wins over a NaN, as C23 specifies. The result is
/// symmetric in `x` and `y` and ignores their signs; `hypot(x, ±0) = |x|`.
/// The result overflows to `+inf` from `2^128 (1 - 2^-25)`, and is exact
/// wherever `sqrt(x^2 + y^2)` is an `f32` value (`hypot(3, 4) = 5`); where it
/// is exactly halfway between two, it rounds to even.
///
/// # Method
///
/// `sqrt(x^2 + y^2)` in binary64, with the squares exact, and the rounding
/// test. Where the test fails, the result is within `2^-50` relative of a
/// midpoint `m` between two `f32` values, and the sign of `x^2 + y^2 - m^2`, computed
/// exactly, decides. When both inputs are below `2^-126`, the result comes
/// from an integer square root instead. On AArch64, x86, x86-64 and
/// WebAssembly with `simd128`, the run-time function uses the hardware square
/// root, which returns the portable square root's bits: every other operation
/// is the same, so the result is the same for every input.
#[must_use]
#[inline]
pub fn hypot(x: f32, y: f32) -> f32 {
    hw_or_portable!(hypot_hw(x, y), hypot_hw(x, y), hypot_portable(x, y))
}

/// Returns `sqrt(x^2 + y^2)`, correctly rounded, as a `const fn`.
///
/// The same function as [`hypot`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`hypot`] runs on targets without a hardware square root.
#[must_use]
#[inline]
pub const fn hypot_const(x: f32, y: f32) -> f32 {
    hypot_portable(x, y)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `hypot(x, y)` with the square root `$sqrt`, so that each path spells the
/// same operations in the same order.
macro_rules! hypot_with {
    ($x:expr, $y:expr, $sqrt:path) => {{
        let (x, y): (f32, f32) = ($x, $y);
        let ax = x.to_bits() & 0x7fff_ffff;
        let ay = y.to_bits() & 0x7fff_ffff;
        let larger = if ax > ay { ax } else { ay };
        // NaN, an infinity, or both below 2^-126.
        if larger.wrapping_sub(MIN_NORMAL) >= INF - MIN_NORMAL {
            rare(x, y)
        } else {
            let a = f32::from_bits(ax) as f64;
            let b = f32::from_bits(ay) as f64;
            // a^2 and b^2 are exact; the sum and the square root round once
            // each. r >= 2^-126, since one input is normal.
            let r = $sqrt(a * a + b * b);
            // From 2^128, the test may pass or fail on bits that no longer
            // describe f32 midpoints. If it passes, `r as f32` is +inf, which
            // is right: the true result is above 2^128 (1 - 2^-52), past the
            // overflow boundary. If it fails, `near_midpoint` returns +inf.
            match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(r) {
                Some(result) => result,
                None => near_midpoint(a, b, r),
            }
        }
    }};
}

#[inline(always)]
const fn hypot_portable(x: f32, y: f32) -> f32 {
    hypot_with!(x, y, sqrt_f64)
}

with_hw! {
    /// [`hypot_portable`] with the hardware square root, which returns the
    /// same bits as [`sqrt_f64`].
    #[inline(always)]
    fn hypot_hw(x: f32, y: f32) -> f32 {
        use crate::common::hw::sqrt;
        hypot_with!(x, y, sqrt)
    }
}

with_sqrt_hw! {
    /// [`hypot_portable`] with the hardware square root, which returns the
    /// same bits as [`sqrt_f64`].
    #[inline(always)]
    fn hypot_hw(x: f32, y: f32) -> f32 {
        use crate::common::hw::sqrt;
        hypot_with!(x, y, sqrt)
    }
}

/// `hypot(x, y)` where an input is NaN or infinite, or both are below
/// `2^-126` in magnitude.
#[cold]
#[inline(never)]
const fn rare(x: f32, y: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    let ay = y.to_bits() & 0x7fff_ffff;
    if ax == INF || ay == INF {
        return f32::INFINITY;
    }
    if ax > INF {
        return quiet_f32(x);
    }
    if ay > INF {
        return quiet_f32(y);
    }
    // Both are subnormal or zero, so their bits are their values in units of
    // 2^-149: X, Y < 2^23. The result is sqrt(X^2 + Y^2) in the same units,
    // under 2^23.5, where the f32 values are exactly the integers in those
    // units (subnormal below 2^23, and in the first normal binade, whose
    // spacing is 2^-149 too, above). So it rounds to the integer nearest
    // sqrt(N), N = X^2 + Y^2: q + 1 where N - q^2 > q for q = isqrt(N),
    // since N is an integer and never equals (q + 1/2)^2 = q^2 + q + 1/4. The
    // integer q is the result's bit pattern.
    let n = (ax as u64)
        .wrapping_mul(ax as u64)
        .wrapping_add((ay as u64).wrapping_mul(ay as u64));
    let q = n.isqrt();
    let rounded = if n.wrapping_sub(q.wrapping_mul(q)) > q {
        q.wrapping_add(1)
    } else {
        q
    };
    #[allow(clippy::cast_possible_truncation, reason = "under 2^24")]
    f32::from_bits(rounded as u32)
}

/// The correctly rounded `sqrt(a^2 + b^2)` where the rounding test on its
/// approximation `r` failed: for `a`, `b` exactly `f32` values in binary64,
/// at least one of them at least `2^-126`, and `r` within `2^-52` relative of
/// the true value.
///
/// Below `2^128`, the test failing means the low 29 bits of `r`'s significand
/// are within 2 of `2^28`, so `r` is within two binary64 units of the midpoint
/// `m` it rounds to by clearing them and setting bit 28, between the `f32`
/// values `lo` (the bits cleared) and the next one up. Then the true value is
/// within `2^-51 + 1.5 * 2^-53 < 2^-50` relative of `m`, and its square
/// `a^2 + b^2` within `2^-49` of `m^2`, so the sign of `a^2 + b^2 - m^2` says where it lies: above `m`,
/// below it, or on it, a tie that rounds to even. Every term is exact: `a^2`,
/// `b^2` and `m^2` (`m` has 25 significant bits) are binary64 numbers, `two_sum`
/// writes `a^2 + b^2 = s + e` exactly, and `s - m^2` is exact by Sterbenz's
/// lemma (`s` and `m^2` are within a factor of 2). The sum of the two exact
/// terms then has the sign of the exact difference, since rounding keeps signs
/// and returns 0 only for an exact 0.
#[cold]
#[inline(never)]
const fn near_midpoint(a: f64, b: f64, r: f64) -> f32 {
    if r >= TWO_128 {
        // The true value is above 2^128 (1 - 2^-52), past the overflow
        // boundary 2^128 (1 - 2^-25).
        return f32::INFINITY;
    }
    let below = r.to_bits() & !BELOW_F32;
    let m = f64::from_bits(below | HALF_F32_ULP);
    // Exact: `below` has the low 29 bits clear, so it is an f32 value.
    #[allow(clippy::cast_possible_truncation, reason = "exactly an f32 value")]
    let lo = f64::from_bits(below) as f32;
    // The next f32 up; above the largest finite one, the bits of +inf, where
    // a value past the boundary m = 2^128 (1 - 2^-25) overflows, and a tie
    // there rounds to the even pattern of +inf.
    let hi = f32::from_bits(lo.to_bits().wrapping_add(1));
    let sum = dd::two_sum(a * a, b * b);
    let diff = (sum.hi - m * m) + sum.lo;
    if diff > 0.0 {
        hi
    } else if diff < 0.0 || lo.to_bits() & 1 == 0 {
        lo
    } else {
        hi
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// `(x, y, hypot(x, y))` as bits, from exact rational arithmetic.
    const KNOWN: [(u32, u32, u32); 18] = [
        // Exact.
        (0x4040_0000, 0x4080_0000, 0x40a0_0000),
        (0xc040_0000, 0xc080_0000, 0x40a0_0000),
        (0x3f80_0000, 0x3f80_0000, 0x3fb5_04f3),
        // A primitive triple's hypotenuse, 16 781 669, odd with 25 bits: a
        // tie, to even below.
        (0x48bd_8460, 0x4b7f_ffdc, 0x4b80_08b2),
        // Three times a triple, 16 790 271: a tie, to even above.
        (0x4924_2590, 0x4b7f_fe64, 0x4b80_1980),
        // (X, Y 2^-12) with Y^2 = 2^24 X + 2^22 + delta, so that
        // hypot^2 = (X + 1/2)^2 + delta 2^-24: just above the midpoint with
        // X even (delta = 1), where a tie would round down, and just below it
        // with X odd (delta = -47), where a tie would round up.
        (0x4b43_fffe, 0x455f_ffff, 0x4b43_ffff),
        (0x4b7e_5445, 0x457f_29c9, 0x4b7e_5445),
        // Overflow, and the largest finite value.
        (0x7f7f_ffff, 0x7f7f_ffff, 0x7f80_0000),
        (0x7f7f_ffff, 0x0000_0000, 0x7f7f_ffff),
        (0x8000_0000, 0x7f7f_ffff, 0x7f7f_ffff),
        // y too small to move the result.
        (0x3f80_0000, 0x3980_0000, 0x3f80_0000),
        // Both subnormal or zero: the integer path.
        (0x0000_0003, 0x0000_0004, 0x0000_0005),
        (0x8000_0005, 0x0000_000c, 0x0000_000d),
        (0x0000_0001, 0x0000_0001, 0x0000_0001),
        (0x007f_ffff, 0x807f_ffff, 0x00b5_04f2),
        (0x0000_0000, 0x8000_0000, 0x0000_0000),
        // One subnormal, one normal.
        (0x0080_0000, 0x0000_0001, 0x0080_0000),
        (0x0080_0000, 0x007f_ffff, 0x00b5_04f2),
    ];

    #[test]
    fn known_values() {
        for (x, y, want) in KNOWN {
            for (x, y) in [(x, y), (y, x)] {
                for f in [hypot, hypot_const] {
                    let got = f(f32::from_bits(x), f32::from_bits(y)).to_bits();
                    assert_eq!(
                        got, want,
                        "hypot(0x{x:08x}, 0x{y:08x}): got 0x{got:08x}, want 0x{want:08x}"
                    );
                }
            }
        }
    }

    #[test]
    fn special_values() {
        let nan = f32::from_bits(0x7fa0_0001);
        for f in [hypot, hypot_const] {
            for v in [nan, 0.0, -1.0, f32::MAX, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(f(f32::INFINITY, v), f32::INFINITY);
                assert_eq!(f(v, f32::NEG_INFINITY), f32::INFINITY);
            }
            assert_eq!(f(nan, 1.0).to_bits(), 0x7fe0_0001);
            assert_eq!(f(-1.0, nan).to_bits(), 0x7fe0_0001);
            assert_eq!(f(f32::from_bits(0xffc0_0002), nan).to_bits(), 0xffc0_0002);
        }
    }

    /// Every Pythagorean triple from Euclid's formula with `m < 64`, times
    /// some odd factors and powers of 2: each result is exact or a
    /// tie, checked against the exact hypotenuse rounded to `f32` once.
    #[test]
    fn small_triples() {
        let mut count = 0_u32;
        for m in (2_u64..64).step_by(if cfg!(miri) { 7 } else { 1 }) {
            for n in 1..m {
                let (a, b, c) = (m * m - n * n, 2 * m * n, m * m + n * n);
                // Small odd factors, and the largest ones, whose hypotenuses
                // have 25 bits: ties.
                let k_max = ((1_u64 << 25) / c - 1) | 1;
                let large = (0..8)
                    .map(|j| k_max.saturating_sub(2 * j))
                    .filter(|&k| k > 15);
                for k in (1..16).step_by(2).chain(large) {
                    if k * c >= 1 << 25 {
                        continue;
                    }
                    for shift in [-149, -140, -126, -100, 0, 60, 102] {
                        let scale = exact_pow2(shift);
                        let (x, y, h) = (
                            (k * a) as f64 * scale,
                            (k * b) as f64 * scale,
                            (k * c) as f64 * scale,
                        );
                        if f64::from(x as f32) != x || f64::from(y as f32) != y {
                            continue;
                        }
                        let want = (h as f32).to_bits();
                        for f in [hypot, hypot_const] {
                            let got = f(x as f32, -(y as f32)).to_bits();
                            assert_eq!(got, want, "hypot({x:e}, {y:e}): got 0x{got:08x}");
                        }
                        count += 1;
                    }
                }
            }
        }
        assert!(cfg!(miri) || count > 10_000, "{count}");
    }

    #[test]
    fn is_const() {
        const H: f32 = hypot_const(3.0, 4.0);
        assert_eq!(H, 5.0);
    }
}
