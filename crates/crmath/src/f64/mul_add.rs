//! Fused multiply-add, `x * a + b` with one rounding.
//!
//! The `const` path computes the exact result in 128-bit integer arithmetic
//! and rounds it once (see `common/fma.rs`); the run-time path is the
//! hardware's fused multiply-add where the build enables one, which IEEE 754
//! requires to return the same bits.

use crate::common::fma::fma_f64;
use crate::common::{fma_hw_or_portable, with_fma_hw};

/// Returns `x * a + b`, computed exactly and rounded once: a fused
/// multiply-add.
///
/// Replaces [`f64::mul_add`](https://doc.rust-lang.org/std/primitive.f64.html#method.mul_add):
/// `x.mul_add(a, b)` becomes `mul_add(x, a, b)`. IEEE 754 requires that one
/// to be correctly rounded too, and the two agree on every input but NaN
/// bits, but this one is also available without `std` and on targets
/// without a fused multiply-add instruction, specifies its NaN results, and
/// has a `const` twin, [`mul_add_const`], with the same result for every
/// input. Rust never fuses `x * a + b` written out, which rounds twice.
///
/// # Special values
///
/// | `x`, `a` and `b` | result |
/// |---|---|
/// | any NaN | the first NaN of `x`, `a`, `b`, quieted |
/// | `x * a` is `0 * inf` or `inf * 0` | NaN |
/// | `x * a` is infinite and `b` the opposite infinity | NaN |
/// | `x * a` is infinite otherwise | `x * a` |
/// | `x` and `a` finite, `b` infinite | `b` |
/// | `x * a` and `b` both `-0` | `-0` |
/// | an exact zero otherwise | `+0` |
///
/// An exact zero is `+0` unless both `x * a` and `b` are `-0`, as IEEE 754
/// specifies for rounding to nearest; a nonzero result that underflows to
/// zero keeps its sign.
///
/// # Method
///
/// On AArch64, and on x86 and x86-64 built with the `fma` target feature
/// (such as with `-C target-cpu=x86-64-v3` or `native` on a recent
/// processor), the hardware's fused multiply-add, with NaN results replaced
/// by those specified above. Elsewhere, and in [`mul_add_const`], the
/// product of the significands exactly in 128 bits, aligned with `b`'s (any
/// bits the alignment shifts out kept as a sticky bit), summed, and rounded
/// once to nearest, ties to even. See `docs/functions/mul-add.md`.
#[doc(alias = "fma")]
#[must_use]
#[inline]
pub fn mul_add(x: f64, a: f64, b: f64) -> f64 {
    fma_hw_or_portable!(mul_add_hw(x, a, b), mul_add_const(x, a, b))
}

/// Returns `x * a + b`, computed exactly and rounded once, as a `const fn`.
///
/// The same function as [`mul_add`], with the same result for every input;
/// see there for special values and the method.
#[doc(alias = "fma")]
#[must_use]
#[inline]
pub const fn mul_add_const(x: f64, a: f64, b: f64) -> f64 {
    fma_f64(x, a, b)
}

with_fma_hw! {
    /// The hardware fused multiply-add, with a NaN result replaced by the one
    /// crmath specifies: the hardware's bits differ between targets.
    #[inline(always)]
    fn mul_add_hw(x: f64, a: f64, b: f64) -> f64 {
        let r = crate::common::hw::fma(x, a, b);
        if r.is_nan() {
            crate::common::fma::fma_nan_f64(x, a, b)
        } else {
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_values() {
        let inf = f64::INFINITY;
        for f in [mul_add, |x, a, b| mul_add_const(x, a, b)] {
            assert_eq!(f(0.0, inf, 1.0).to_bits(), 0x7ff8_0000_0000_0000);
            assert_eq!(f(inf, -1.0, inf).to_bits(), 0x7ff8_0000_0000_0000);
            assert_eq!(f(inf, -1.0, 1.0), -inf);
            assert_eq!(f(f64::MAX, f64::MAX, -inf), -inf);
            assert_eq!(f(0.0, -1.0, 0.0).to_bits(), 0);
            assert_eq!(f(0.0, -1.0, -0.0).to_bits(), (-0.0_f64).to_bits());
            // A nonzero result that rounds to zero keeps its sign.
            let tiny = f64::from_bits(1);
            assert_eq!(f(tiny, -tiny, 0.0).to_bits(), (-0.0_f64).to_bits());
            assert_eq!(f(2.0, 3.0, 4.0), 10.0);
            assert_eq!(f(f64::MAX, 2.0, -f64::MAX), f64::MAX);
            // One rounding, not two: (1 + eps)(1 - eps) - 1 = -eps^2.
            let eps = f64::EPSILON;
            assert_eq!(f(1.0 + eps, 1.0 - eps, -1.0), -(eps * eps));
        }
        let nan = f64::from_bits(0x7ff8_0000_0000_0000 | 5);
        assert_eq!(mul_add(0.0, inf, nan).to_bits(), 0x7ff8_0000_0000_0000 | 5);
        assert_eq!(
            mul_add_const(1.0, nan, -nan).to_bits(),
            0x7ff8_0000_0000_0000 | 5
        );
    }
}
