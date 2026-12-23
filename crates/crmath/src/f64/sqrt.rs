//! The square root.
//!
//! The `const` path is an integer square root in 128-bit arithmetic (see
//! `common/sqrt.rs`); the run-time path is the hardware's square root where
//! the target has one, which IEEE 754 requires to return the same bits.

use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// Returns the square root of `x`, correctly rounded.
///
/// Replaces [`f64::sqrt`](https://doc.rust-lang.org/std/primitive.f64.html#method.sqrt),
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
/// No result overflows or underflows: results lie between `2^-537` and
/// `2^512`. The result is exact when `x` is the square of an `f64`, such as
/// `sqrt(2.25) = 1.5`, and never halfway between two `f64` values.
///
/// # Method
///
/// On AArch64, x86, x86-64 and WebAssembly with `simd128`, the hardware's
/// square root, with NaN results replaced by those specified above. Elsewhere,
/// and in [`sqrt_const`], an integer square root of the significand, scaled
/// to 106 bits, whose remainder decides the rounding.
#[must_use]
#[inline]
pub fn sqrt(x: f64) -> f64 {
    hw_or_portable!(sqrt_hw(x), sqrt_hw(x), sqrt_const(x))
}

/// Returns the square root of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`sqrt`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn sqrt_const(x: f64) -> f64 {
    sqrt_f64(x)
}

// The two conditions are disjoint, so at most one defines `sqrt_hw`.
with_hw! {
    /// The hardware square root, with a NaN result replaced by the one crmath
    /// specifies: the hardware's bits differ between targets.
    #[inline(always)]
    fn sqrt_hw(x: f64) -> f64 {
        use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
        let r = crate::common::hw::sqrt(x);
        // The instruction's result is the specified one exactly when x is
        // not below 0 (-0 included) and not a NaN. Testing x, not r, keeps
        // the test off the square root's latency.
        if x >= 0.0 {
            r
        } else if x.is_nan() {
            quiet_f64(x)
        } else {
            F64_DOMAIN_NAN
        }
    }
}
with_sqrt_hw! {
    /// The hardware square root, with a NaN result replaced by the one crmath
    /// specifies: the hardware's bits differ between targets.
    #[inline(always)]
    fn sqrt_hw(x: f64) -> f64 {
        use crate::common::special::{F64_DOMAIN_NAN, quiet_f64};
        let r = crate::common::hw::sqrt(x);
        // The instruction's result is the specified one exactly when x is
        // not below 0 (-0 included) and not a NaN. Testing x, not r, keeps
        // the test off the square root's latency.
        if x >= 0.0 {
            r
        } else if x.is_nan() {
            quiet_f64(x)
        } else {
            F64_DOMAIN_NAN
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
            assert_eq!(f(-0.0).to_bits(), 1 << 63);
            assert_eq!(f(f64::INFINITY), f64::INFINITY);
            assert_eq!(f(-1.0).to_bits(), 0x7ff8_0000_0000_0000);
            assert_eq!(f(f64::NEG_INFINITY).to_bits(), 0x7ff8_0000_0000_0000);
            assert_eq!(f(-f64::from_bits(1)).to_bits(), 0x7ff8_0000_0000_0000);
            assert_eq!(
                f(f64::from_bits(0xfff0_0000_0000_0001)).to_bits(),
                0xfff8_0000_0000_0001
            );
            assert_eq!(f(2.25), 1.5);
            assert_eq!(f(f64::from_bits(1)), f64::from_bits(0x1e60_0000_0000_0000));
            assert_eq!(f(f64::MAX), f64::from_bits(0x5fef_ffff_ffff_ffff));
        }
    }
}
