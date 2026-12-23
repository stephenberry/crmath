//! The square root.
//!
//! The `const` path is an integer square root in 64-bit arithmetic (see
//! `common/sqrt.rs`); the run-time path is the hardware's binary64 square
//! root where the target has one, rounded to `f32`.

use crate::common::sqrt::sqrt_f32;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// Returns the square root of `x`, correctly rounded.
///
/// Replaces [`f32::sqrt`](https://doc.rust-lang.org/std/primitive.f32.html#method.sqrt),
/// which IEEE 754 also requires to be correctly rounded: the two agree on
/// every input but NaN bits. This one is also available without `std`,
/// specifies its NaN results, and has a `const` twin, [`sqrt_const`], with the
/// same result for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `+inf` | `+inf` |
/// | below 0, including `-inf` | NaN |
/// | NaN | `x`, quieted |
///
/// No result overflows or underflows: results lie between `2^-74.5` and
/// `2^64`. The result is exact when `x` is the square of an `f32`, such as
/// `sqrt(2.25) = 1.5`, and never halfway between two `f32` values.
///
/// # Method
///
/// On AArch64, x86, x86-64 and WebAssembly with `simd128`, the hardware's
/// binary64 square root of `x`, rounded to `f32`. Rounding twice gives the
/// correctly rounded result because binary64 has more than `2 * 24 + 2`
/// significant bits (Figueroa, "When is double rounding innocuous?", 1995).
/// NaN results are replaced by those specified above. Elsewhere, and in
/// [`sqrt_const`], an integer square root of the significand, scaled to 48
/// bits, whose remainder decides the rounding.
#[must_use]
#[inline]
pub fn sqrt(x: f32) -> f32 {
    hw_or_portable!(sqrt_hw(x), sqrt_hw(x), sqrt_const(x))
}

/// Returns the square root of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`sqrt`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn sqrt_const(x: f32) -> f32 {
    sqrt_f32(x)
}

// The two conditions are disjoint, so at most one defines `sqrt_hw`.
with_hw! {
    /// The hardware square root, with a NaN result replaced by the one crmath
    /// specifies: the hardware's bits differ between targets.
    #[inline(always)]
    fn sqrt_hw(x: f32) -> f32 {
        use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
        let r = crate::common::hw::sqrt(x as f64) as f32;
        // The instruction's result is the specified one exactly when x is
        // not below 0 (-0 included) and not a NaN. Testing x, not r, keeps
        // the test off the square root's latency.
        if x >= 0.0 {
            r
        } else if x.is_nan() {
            quiet_f32(x)
        } else {
            F32_DOMAIN_NAN
        }
    }
}
with_sqrt_hw! {
    /// The hardware square root, with a NaN result replaced by the one crmath
    /// specifies: the hardware's bits differ between targets.
    #[inline(always)]
    fn sqrt_hw(x: f32) -> f32 {
        use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
        let r = crate::common::hw::sqrt(x as f64) as f32;
        // The instruction's result is the specified one exactly when x is
        // not below 0 (-0 included) and not a NaN. Testing x, not r, keeps
        // the test off the square root's latency.
        if x >= 0.0 {
            r
        } else if x.is_nan() {
            quiet_f32(x)
        } else {
            F32_DOMAIN_NAN
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_values() {
        for f in [sqrt, |x| sqrt_const(x)] {
            assert_eq!(f(0.0).to_bits(), 0);
            assert_eq!(f(-0.0).to_bits(), 0x8000_0000);
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(-1.0).to_bits(), 0x7fc0_0000);
            assert_eq!(f(f32::NEG_INFINITY).to_bits(), 0x7fc0_0000);
            assert_eq!(f(-f32::from_bits(1)).to_bits(), 0x7fc0_0000);
            assert_eq!(f(f32::from_bits(0xff80_0001)).to_bits(), 0xffc0_0001);
            assert_eq!(f(2.25), 1.5);
            assert_eq!(f(f32::MAX), f32::from_bits(0x5f7f_ffff));
        }
    }
}
