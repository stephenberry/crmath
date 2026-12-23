//! Inverse hyperbolic functions: `asinh`, `acosh` and `atanh`.
//!
//! Each is written as `ln(1 + t)`, halved for `atanh`, with an argument `t`
//! computed without cancellation:
//!
//! ```text
//! asinh(a) = ln(1 + t),     t = a + a^2/(1 + sqrt(1 + a^2))
//! acosh(x) = ln(1 + t),     t = d + sqrt(d (d + 2)),  d = x - 1
//! atanh(a) = ln(1 + t)/2,   t = 2a/(1 - a)
//! ```
//!
//! for `a = |x|`. Every operation in `t` adds positive terms, so `t` keeps a
//! few units of 2^-53 of relative accuracy, and `ln(1 + t)` carries a relative
//! error in `t` to the result at most unchanged. The logarithm is `ln_1p`'s,
//! over a binary64 `t`. See `docs/functions/f32-asinh-acosh-atanh.md`.

use super::inv_trig::flip;
use super::log::{ln_1p_dd, ln_1p_f64_fast};
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::{F32_DOMAIN_NAN, quiet_f32};
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// Relative error bound of every fast path's result before the final
/// rounding: under 2^-48.4 (see the docs). The test uses 2^-47 for margin.
const FAST_REL_ERR_LOG2: u32 = 47;

/// Which function a generic path computes.
const ASINH: u8 = 0;
const ACOSH: u8 = 1;
const ATANH: u8 = 2;

/// The bits of `2^-12`. Below it in magnitude, `asinh(x)` and `atanh(x)`
/// round to `x`: `x - asinh(x)` and `atanh(x) - x` are under `|x|^3/3`, less
/// than `2^-25 |x|`, which is at most half the spacing of `f32` values on
/// either side of `x`.
const TINY: u32 = 0x3980_0000;

/// The bits of 1.
const ONE: u32 = 0x3f80_0000;

/// The bits of `+inf`.
const INF: u32 = 0x7f80_0000;

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns the inverse hyperbolic sine of `x`, correctly rounded.
///
/// Replaces [`f32::asinh`](https://doc.rust-lang.org/std/primitive.f32.html#method.asinh).
/// [`asinh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±inf` | `x` |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-12` | `x` |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// `asinh(|x|) = ln(1 + t)` with `t = |x| + x^2/(1 + sqrt(1 + x^2))` in
/// binary64 and `ln_1p`'s table-driven logarithm. If the rounding test fails,
/// `t` and the logarithm in double-double decide. On AArch64 the run-time
/// function uses the hardware's fused multiply-add and square root; on x86,
/// x86-64 and WebAssembly with `simd128`, its square root, which returns the
/// portable square root's bits. Each path is verified on all 2^32 inputs
/// against MPFR.
#[must_use]
#[inline]
pub fn asinh(x: f32) -> f32 {
    hw_or_portable!(
        inv_hyp_hw::<ASINH>(x),
        inv_hyp_sqrt_hw::<ASINH>(x),
        inv_hyp_portable::<ASINH>(x),
    )
}

/// Returns the inverse hyperbolic sine of `x`, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`asinh`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`asinh`] runs on targets without the hardware instructions [`asinh`] can
/// use.
#[must_use]
#[inline]
pub const fn asinh_const(x: f32) -> f32 {
    inv_hyp_portable::<ASINH>(x)
}

/// Returns the inverse hyperbolic cosine of `x`, correctly rounded.
///
/// Replaces [`f32::acosh`](https://doc.rust-lang.org/std/primitive.f32.html#method.acosh).
/// [`acosh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | 1 | `+0` |
/// | `+inf` | `+inf` |
/// | `x < 1`, including `±0` and `-inf` | NaN (domain error, `0x7fc0_0000`) |
/// | NaN | `x`, quieted |
///
/// The result is exact only at 1.
///
/// # Method
///
/// `acosh(x) = ln(1 + t)` with `t = d + sqrt(d (d + 2))` and `d = x - 1`, as
/// for [`asinh`].
#[must_use]
#[inline]
pub fn acosh(x: f32) -> f32 {
    hw_or_portable!(
        inv_hyp_hw::<ACOSH>(x),
        inv_hyp_sqrt_hw::<ACOSH>(x),
        inv_hyp_portable::<ACOSH>(x),
    )
}

/// Returns the inverse hyperbolic cosine of `x`, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`acosh`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn acosh_const(x: f32) -> f32 {
    inv_hyp_portable::<ACOSH>(x)
}

/// Returns the inverse hyperbolic tangent of `x`, correctly rounded.
///
/// Replaces [`f32::atanh`](https://doc.rust-lang.org/std/primitive.f32.html#method.atanh).
/// [`atanh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±1` | `±inf` |
/// | `\|x\| > 1`, including `±inf` | NaN (domain error, `0x7fc0_0000`) |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-12` | `x` |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// `atanh(|x|) = ln(1 + t)/2` with `t = 2|x|/(1 - |x|)`, as for [`asinh`]. On
/// AArch64 the run-time function uses the hardware's fused multiply-add.
#[must_use]
#[inline]
pub fn atanh(x: f32) -> f32 {
    hw_or_portable!(inv_hyp_hw::<ATANH>(x), inv_hyp_portable::<ATANH>(x))
}

/// Returns the inverse hyperbolic tangent of `x`, correctly rounded, as a
/// `const fn`.
///
/// The same function as [`atanh`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn atanh_const(x: f32) -> f32 {
    inv_hyp_portable::<ATANH>(x)
}

// ---------------------------------------------------------------------------
// Special values
// ---------------------------------------------------------------------------

/// Whether `x`, with bits `ux`, is outside `F`'s general path: `2^-12 <= |x|
/// < inf` for `asinh`, `1 < x < inf` for `acosh`, and `2^-12 <= |x| < 1` for
/// `atanh`.
#[inline(always)]
const fn is_rare<const F: u8>(ux: u32) -> bool {
    let ax = ux & 0x7fff_ffff;
    match F {
        ASINH => ax.wrapping_sub(TINY) >= INF - TINY,
        ACOSH => ux.wrapping_sub(ONE + 1) >= INF - (ONE + 1),
        _ => ax.wrapping_sub(TINY) >= ONE - TINY,
    }
}

/// `F(x)` outside the general path.
#[cold]
#[inline(never)]
const fn rare<const F: u8>(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax > INF {
        return quiet_f32(x);
    }
    match F {
        // Tiny or infinite: x either way.
        ASINH => x,
        ACOSH => {
            if ux == ONE {
                0.0
            } else if ux == INF {
                f32::INFINITY
            } else {
                F32_DOMAIN_NAN
            }
        }
        _ => {
            if ax < TINY {
                x
            } else if ax == ONE {
                flip(f32::INFINITY, ux & 0x8000_0000)
            } else {
                F32_DOMAIN_NAN
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast path
// ---------------------------------------------------------------------------

/// `t` for `F` at `a = |x|` (`x` itself for `acosh`), with the square root
/// `$sqrt`, so that each tier spells the same operations in the same order.
/// Relative error at most `2.75 u` for `asinh`, `4 u` for `acosh` and `u` for
/// `atanh` (`u = 2^-53`); see the docs.
macro_rules! arg_t {
    ($f:expr, $a:expr, $sqrt:path) => {{
        let a: f64 = $a;
        match $f {
            // a^2 is exact (a has 24 significant bits).
            ASINH => {
                let a2 = a * a;
                a + a2 / (1.0 + $sqrt(1.0 + a2))
            }
            // d is exact for x < 2^53.
            ACOSH => {
                let d = a - 1.0;
                d + $sqrt(d * (d + 2.0))
            }
            // 2a and 1 - a are exact.
            _ => (2.0 * a) / (1.0 - a),
        }
    }};
}

/// `|F(x)|` before rounding, from `ln(1 + t)`.
#[inline(always)]
const fn scale<const F: u8>(log: f64) -> f64 {
    if F == ATANH { 0.5 * log } else { log }
}

/// The rounding of a fast path's `|F(x)|`, with `F`'s sign, or the accurate
/// path's where the test cannot decide.
#[inline(always)]
const fn finish<const F: u8>(y: f64, x: f32) -> f32 {
    let sign = if F == ACOSH {
        0
    } else {
        x.to_bits() & 0x8000_0000
    };
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => flip(result, sign),
        None => flip(accurate::<F>(x), sign),
    }
}

/// `|x|` as a binary64, or `x` for `acosh`.
#[inline(always)]
const fn arg<const F: u8>(x: f32) -> f64 {
    if F == ACOSH {
        x as f64
    } else {
        f32::from_bits(x.to_bits() & 0x7fff_ffff) as f64
    }
}

#[inline(always)]
const fn inv_hyp_portable<const F: u8>(x: f32) -> f32 {
    if is_rare::<F>(x.to_bits()) {
        return rare::<F>(x);
    }
    let t = arg_t!(F, arg::<F>(x), sqrt_f64);
    finish::<F>(scale::<F>(ln_1p_f64_fast(t)), x)
}

with_sqrt_hw! {
    /// [`inv_hyp_portable`] with the hardware square root, which returns the
    /// same bits as [`sqrt_f64`]: every other operation is the portable
    /// path's, in the same order, so the result is the same for every input.
    #[inline(always)]
    fn inv_hyp_sqrt_hw<const F: u8>(x: f32) -> f32 {
        use crate::common::hw::sqrt;
        if is_rare::<F>(x.to_bits()) {
            return rare::<F>(x);
        }
        let t = arg_t!(F, arg::<F>(x), sqrt);
        finish::<F>(scale::<F>(ln_1p_f64_fast(t)), x)
    }
}

with_hw! {
    /// [`inv_hyp_portable`] with the hardware square root, which returns the
    /// same `t`, and the logarithm with hardware fused multiply-add, which
    /// has fewer roundings, so the same error bound holds.
    #[inline(always)]
    fn inv_hyp_hw<const F: u8>(x: f32) -> f32 {
        use super::log::ln_1p_f64_fast_hw;
        use crate::common::hw::sqrt;
        if is_rare::<F>(x.to_bits()) {
            return rare::<F>(x);
        }
        let t = arg_t!(F, arg::<F>(x), sqrt);
        finish::<F>(scale::<F>(ln_1p_f64_fast_hw(t)), x)
    }
}

// ---------------------------------------------------------------------------
// Accurate path
// ---------------------------------------------------------------------------

/// `sqrt(v)` for a positive double-double `v`, relative error under 2^-102:
/// one Newton step from the correctly rounded `s = sqrt(v.hi)`. `v.hi - s^2`
/// is exact, as `s^2` is within `2u` of `v.hi` (Sterbenz), and the step's
/// own error is under `(2u)^2/8` relative.
#[inline(always)]
const fn sqrt_dd(v: Dd) -> Dd {
    let s = sqrt_f64(v.hi);
    let sq = dd::two_prod(s, s);
    let r = ((v.hi - sq.hi) - sq.lo) + v.lo;
    dd::fast_two_sum(s, r / (2.0 * s))
}

/// `|F(x)|` on the general path, from `t` and `ln(1 + t)` in double-double,
/// rounded: relative error under 2^-90 before rounding (see the docs).
#[cold]
#[inline(never)]
const fn accurate<const F: u8>(x: f32) -> f32 {
    let a = arg::<F>(x);
    let t = match F {
        ASINH => {
            let a2 = a * a;
            let s = sqrt_dd(dd::two_sum(1.0, a2));
            dd::add_f64(dd::div(Dd::from_f64(a2), dd::add_f64(s, 1.0)), a)
        }
        ACOSH => {
            let d = dd::two_sum(a, -1.0);
            let s = sqrt_dd(dd::mul(d, dd::add_f64(d, 2.0)));
            dd::add(d, s)
        }
        _ => dd::div(Dd::from_f64(2.0 * a), Dd::from_f64(1.0 - a)),
    };
    let log = ln_1p_dd(t);
    f32_nearest(if F == ATANH { log.scale(0.5) } else { log })
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;

    type F = fn(f32) -> f32;

    /// A function's name, whether `x` is outside its general path, and the
    /// function and its accurate path.
    type Check = (&'static str, bool, F, F);

    /// Each run-time function and its `const` twin, by name.
    const PAIRS: [(&str, F, F); 3] = [
        ("asinh", asinh, |x| asinh_const(x)),
        ("acosh", acosh, |x| acosh_const(x)),
        ("atanh", atanh, |x| atanh_const(x)),
    ];

    /// `(name, x, result)` as bits, correctly rounded from mpmath at 300 bits.
    const KNOWN: [(&str, u32, u32); 12] = [
        ("asinh", 0x3f80_0000, 0x3f61_a1b3),
        ("asinh", 0x3980_0000, 0x3980_0000),
        ("asinh", 0x3f00_0000, 0x3ef6_6165),
        ("asinh", 0x7f7f_ffff, 0x42b2_d4fc),
        // The least input above 1: just below 2^-11, rounding to it.
        ("acosh", 0x3f80_0001, 0x3a00_0000),
        ("acosh", 0x4000_0000, 0x3fa8_9214),
        ("acosh", 0x4120_0000, 0x403f_90f7),
        ("acosh", 0x7f7f_ffff, 0x42b2_d4fc),
        ("atanh", 0x3f00_0000, 0x3f0c_9f54),
        // The greatest input below 1.
        ("atanh", 0x3f7f_ffff, 0x410a_a123),
        ("atanh", 0x3980_0000, 0x3980_0000),
        ("atanh", 0x3e80_0000, 0x3e82_c578),
    ];

    #[test]
    fn known_values() {
        for &(name, x, want) in &KNOWN {
            for (n, f, f_const) in PAIRS {
                if n != name {
                    continue;
                }
                for f in [f, f_const] {
                    let got = f(f32::from_bits(x)).to_bits();
                    assert_eq!(
                        got, want,
                        "{name}(0x{x:08x}): got 0x{got:08x}, want 0x{want:08x}"
                    );
                }
            }
        }
    }

    #[test]
    fn special_values() {
        let nan_in = [0x7f80_0001_u32, 0xffa0_0000];
        let nan_out = [0x7fc0_0001_u32, 0xffe0_0000];
        for (name, f, f_const) in PAIRS {
            for f in [f, f_const] {
                for (i, o) in nan_in.iter().zip(nan_out) {
                    assert_eq!(f(f32::from_bits(*i)).to_bits(), o, "{name}");
                }
            }
        }
        for f in [asinh as F, |x| asinh_const(x)] {
            for bits in [0, 1, 0x0080_0000, TINY - 1] {
                let x = f32::from_bits(bits);
                assert_eq!(f(x).to_bits(), bits);
                assert_eq!(f(-x).to_bits(), bits | 0x8000_0000);
            }
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(f32::NEG_INFINITY), f32::NEG_INFINITY);
            assert!(f(f32::MAX).is_finite());
        }
        for f in [acosh as F, |x| acosh_const(x)] {
            assert_eq!(f(1.0).to_bits(), 0);
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            for x in [
                0.0,
                -0.0,
                0.5,
                1.0 - f32::EPSILON / 2.0,
                -1.0,
                f32::NEG_INFINITY,
            ] {
                assert_eq!(f(x).to_bits(), 0x7fc0_0000, "acosh({x:e})");
            }
            assert!(f(1.0 + f32::EPSILON) > 0.0);
            assert!(f(f32::MAX).is_finite());
        }
        for f in [atanh as F, |x| atanh_const(x)] {
            for bits in [0, 1, 0x0080_0000, TINY - 1] {
                let x = f32::from_bits(bits);
                assert_eq!(f(x).to_bits(), bits);
                assert_eq!(f(-x).to_bits(), bits | 0x8000_0000);
            }
            assert_eq!(f(1.0), f32::INFINITY);
            assert_eq!(f(-1.0), f32::NEG_INFINITY);
            for x in [1.0 + f32::EPSILON, 2.0, f32::INFINITY, -f32::INFINITY, -1.5] {
                assert_eq!(f(x).to_bits(), 0x7fc0_0000, "atanh({x:e})");
            }
            assert!(f(1.0 - f32::EPSILON / 2.0).is_finite());
        }
    }

    /// The run-time and `const` functions agree, and the accurate path gives
    /// the fast path's rounding wherever the fast path decides; the full
    /// 2^32 comparison is the digest run.
    #[test]
    fn paths_agree_on_a_sample() {
        let step = if cfg!(miri) { 1_000_003 } else { 4099 };
        for (name, f, f_const) in PAIRS {
            for bits in (0..=u32::MAX).step_by(step) {
                let x = f32::from_bits(bits);
                assert_eq!(f(x).to_bits(), f_const(x).to_bits(), "{name}({x:e})");
            }
        }
        let step = if cfg!(miri) { 10_000_019 } else { 40_009 };
        for bits in (0..0x7f80_0000_u32).step_by(step) {
            let x = f32::from_bits(bits);
            let checks: [Check; 3] = [
                ("asinh", is_rare::<ASINH>(bits), asinh, accurate::<ASINH>),
                ("acosh", is_rare::<ACOSH>(bits), acosh, accurate::<ACOSH>),
                ("atanh", is_rare::<ATANH>(bits), atanh, accurate::<ATANH>),
            ];
            for (name, rare, f, acc) in checks {
                if !rare {
                    assert_eq!(
                        acc(x).to_bits(),
                        f(x).to_bits() & 0x7fff_ffff,
                        "{name}({x:e})"
                    );
                }
            }
        }
    }

    #[test]
    fn is_const() {
        const ASINH_1: f32 = asinh_const(1.0);
        const ACOSH_2: f32 = acosh_const(2.0);
        const ATANH_HALF: f32 = atanh_const(0.5);
        assert_eq!(ASINH_1.to_bits(), asinh(1.0).to_bits());
        assert_eq!(ACOSH_2.to_bits(), acosh(2.0).to_bits());
        assert_eq!(ATANH_HALF.to_bits(), atanh(0.5).to_bits());
    }
}
