//! Hyperbolic functions: `sinh`, `cosh` and `tanh`.
//!
//! All reduce `|x| = k C + z` with `C = ln(2)/64` and `|z| <= C/2`, as
//! [`exp`](super::exp) does, and use the addition formulas
//!
//! ```text
//! sinh(|x|) = sinh(k C) cosh(z) + cosh(k C) sinh(z)
//! cosh(|x|) = cosh(k C) cosh(z) + sinh(k C) sinh(z)
//! ```
//!
//! with `sinh(k C) = (2^(k/64) - 2^(-k/64))/2` and `cosh(k C)` likewise from
//! `exp`'s table of `2^(i/64)` in double-double, and polynomials for
//! `sinh(z)` and `cosh(z)`. `tanh` is their quotient. Where `sinh(z) < 0`
//! the two terms of `sinh` cancel, by at most a factor of 3 (at `k = 1`), and
//! nowhere else. See `docs/functions/f32-sinh-cosh-tanh.md`.

use super::exp::{SHIFT_F64, cody_waite, k_from_bits, pow2};
use super::inv_trig::flip;
use super::tables::exp::REDUCE;
use super::tables::exp2::T;
use super::tables::hyperbolic::{
    COSH_ACC, COSH_ACC_DD, COSH_FAST, SINH_ACC, SINH_ACC_DD, SINH_FAST,
};
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::quiet_f32;
use crate::common::{hw_or_portable, with_hw};

/// Relative error bound of every fast path's result before the final
/// rounding: under 2^-48.6 for `tanh`, the largest (see the docs). The test
/// uses 2^-47 for margin.
const FAST_REL_ERR_LOG2: u32 = 47;

/// Which function a generic path computes.
const SINH: u8 = 0;
const COSH: u8 = 1;
const TANH: u8 = 2;

/// The bits of `2^-12`. Below it in magnitude, `sinh(x)` and `tanh(x)` round
/// to `x` and `cosh(x)` to 1: `sinh(x) - x` and `x - tanh(x)` are under
/// `x^3/3`, less than `2^-25 |x|`, which is at most half the spacing of `f32`
/// values on either side of `x`; and `cosh(x) - 1` is under `2^-25`, half
/// the spacing above 1.
const TINY: u32 = 0x3980_0000;

/// The bits of 89.41599, the least `f32` from which `sinh` and `cosh` round
/// to infinity: both are at least `2^128 (1 - 2^-25)` there, and below
/// `2^128 (1 - 2^-19.6)` at the `f32` before it.
const OVERFLOW: u32 = 0x42b2_d4fd;

/// The bits of 9.010914, the least `f32` from which `tanh` rounds to 1: there
/// `1 - tanh(x)` falls below `2^-25`, half the spacing of `f32` values just
/// below 1.
const TANH_ONE: u32 = 0x4110_2cb4;

/// The bits of `+inf`.
const INF: u32 = 0x7f80_0000;

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns the hyperbolic sine of `x`, correctly rounded.
///
/// Replaces [`f32::sinh`](https://doc.rust-lang.org/std/primitive.f32.html#method.sinh).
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
/// | `\|x\| < 2^-12` | `x` |
/// | `\|x\| >= 89.41599` | `±inf` (overflow) |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// `|x| = k ln(2)/64 + z` with `|z| <= ln(2)/128`, and
/// `sinh(|x|) = sinh(k C) cosh(z) + cosh(k C) sinh(z)` with `sinh(k C)` and
/// `cosh(k C)` from `exp`'s 64-entry table and degree-4 and degree-5
/// polynomials in binary64. If the rounding test fails, the same formula in
/// double-double decides. On AArch64 the fast path uses the hardware's fused
/// multiply-add. Each path is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn sinh(x: f32) -> f32 {
    hw_or_portable!(hyperbolic_hw::<SINH>(x), hyperbolic_portable::<SINH>(x))
}

/// Returns the hyperbolic sine of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`sinh`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`sinh`]
/// runs on targets without the hardware instructions [`sinh`] can use.
#[must_use]
#[inline]
pub const fn sinh_const(x: f32) -> f32 {
    hyperbolic_portable::<SINH>(x)
}

/// Returns the hyperbolic cosine of `x`, correctly rounded.
///
/// Replaces [`f32::cosh`](https://doc.rust-lang.org/std/primitive.f32.html#method.cosh).
/// [`cosh_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | 1 |
/// | `±inf` | `+inf` |
/// | NaN | `x`, quieted |
/// | `\|x\| < 2^-12` | 1 |
/// | `\|x\| >= 89.41599` | `+inf` (overflow) |
///
/// The function is even, and exact only at 0.
///
/// # Method
///
/// As for [`sinh`], with
/// `cosh(|x|) = cosh(k C) cosh(z) + sinh(k C) sinh(z)`.
#[must_use]
#[inline]
pub fn cosh(x: f32) -> f32 {
    hw_or_portable!(hyperbolic_hw::<COSH>(x), hyperbolic_portable::<COSH>(x))
}

/// Returns the hyperbolic cosine of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`cosh`], with the same result for every input; see
/// there for special values and [`sinh`] for the method.
#[must_use]
#[inline]
pub const fn cosh_const(x: f32) -> f32 {
    hyperbolic_portable::<COSH>(x)
}

/// Returns the hyperbolic tangent of `x`, correctly rounded.
///
/// Replaces [`f32::tanh`](https://doc.rust-lang.org/std/primitive.f32.html#method.tanh).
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
/// | `\|x\| < 2^-12` | `x` |
/// | `\|x\| >= 9.010914` | `±1` |
///
/// The function is odd, and exact only at 0.
///
/// # Method
///
/// The quotient of [`sinh`]'s and [`cosh`]'s values, computed together from
/// one reduction, in binary64 and, if the rounding test fails, in
/// double-double.
#[must_use]
#[inline]
pub fn tanh(x: f32) -> f32 {
    hw_or_portable!(hyperbolic_hw::<TANH>(x), hyperbolic_portable::<TANH>(x))
}

/// Returns the hyperbolic tangent of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`tanh`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn tanh_const(x: f32) -> f32 {
    hyperbolic_portable::<TANH>(x)
}

// ---------------------------------------------------------------------------
// Fast path
// ---------------------------------------------------------------------------

/// The least `|x|` bits decided by [`rare`] from above: where `F` overflows
/// (`sinh`, `cosh`) or rounds to 1 (`tanh`). NaN and the infinities lie above.
const fn upper<const F: u8>() -> u32 {
    if F == TANH { TANH_ONE } else { OVERFLOW }
}

/// Whether the bits `ax` of `|x|` are outside the general path,
/// `[2^-12, upper)`.
#[inline(always)]
const fn is_rare<const F: u8>(ax: u32) -> bool {
    ax.wrapping_sub(TINY) >= upper::<F>().wrapping_sub(TINY)
}

/// `F(x)` for `|x|` below `2^-12` or from [`upper`] up, NaN included.
#[cold]
#[inline(never)]
const fn rare<const F: u8>(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax > INF {
        return quiet_f32(x);
    }
    let sign = ux & 0x8000_0000;
    if ax < TINY {
        return if F == COSH { 1.0 } else { x };
    }
    match F {
        SINH => flip(f32::INFINITY, sign),
        COSH => f32::INFINITY,
        _ => flip(1.0, sign),
    }
}

/// `k`, the nearest integer to `RN(a / C)` for `C = ln(2)/64`, and `k` as a
/// binary64, for `a = |x|` on the general path. `a / C < 2^13.02` there, far
/// inside the range where the shift works, and `k` may differ from
/// `round(a / C)` only where `a / C` is within 2^-39 of a half-integer, which
/// widens `|z| <= C/2` by that much; the polynomials cover `C/2 (1 + 2^-20)`.
#[inline(always)]
const fn reduce(a: f64) -> (i64, f64) {
    let shifted = a * REDUCE[0] + SHIFT_F64;
    (
        k_from_bits(shifted.to_bits(), SHIFT_F64.to_bits()),
        shifted - SHIFT_F64,
    )
}

/// `2^(k/64)` in double-double, from the table: exact scaling of a table
/// entry, as `2^-130 < 2^(k/64) < 2^130` on the general path.
#[inline(always)]
const fn two_pow(k: i64) -> Dd {
    Dd::from_pair(T[(k & 63) as usize]).scale(pow2(k >> 6))
}

/// `sinh(k C)` and `cosh(k C)` in binary64, each within `2u` relative
/// (`u = 2^-53`). With `S = 2^(k/64)` and `S' = 2^(-k/64)`,
/// `sinh(k C) = (S - S')/2`, which cancels for small `k`, so the high parts'
/// difference (exact by Sterbenz's lemma where it cancels, for `k <= 32`)
/// takes the low parts' difference with it. `cosh(k C) = (S + S')/2` does
/// not cancel and needs only the high parts.
#[inline(always)]
const fn sinh_cosh_kc(k: i64) -> (f64, f64) {
    let s = two_pow(k);
    let s_neg = two_pow(k.wrapping_neg());
    (
        0.5 * ((s.hi - s_neg.hi) + (s.lo - s_neg.lo)),
        0.5 * (s.hi + s_neg.hi),
    )
}

/// The rounding of a fast path's `|F(x)|` to `F(x)`, or of the accurate
/// path's where the test cannot decide.
#[inline(always)]
const fn finish<const F: u8>(y: f64, x: f32, k: i64) -> f32 {
    let sign = if F == COSH {
        0
    } else {
        x.to_bits() & 0x8000_0000
    };
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => flip(result, sign),
        None => flip(
            accurate::<F>(f32::from_bits(x.to_bits() & 0x7fff_ffff), k),
            sign,
        ),
    }
}

/// `|F(x)|` from `sinh(|x|)` and `cosh(|x|)`.
#[inline(always)]
const fn select<const F: u8>(sinh_a: f64, cosh_a: f64) -> f64 {
    match F {
        SINH => sinh_a,
        COSH => cosh_a,
        _ => sinh_a / cosh_a,
    }
}

#[inline(always)]
const fn hyperbolic_portable<const F: u8>(x: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    if is_rare::<F>(ax) {
        return rare::<F>(x);
    }
    let a = f32::from_bits(ax) as f64;
    let (k, kd) = reduce(a);
    let [_, c_hi, c_mid, _] = REDUCE;
    let z = (a - kd * c_hi) - kd * c_mid;
    let z2 = z * z;
    let sh = z + (z * z2) * (SINH_FAST[0] + SINH_FAST[1] * z2);
    let ch = 1.0 + z2 * (COSH_FAST[0] + COSH_FAST[1] * z2);
    let (m, p) = sinh_cosh_kc(k);
    finish::<F>(select::<F>(m * ch + p * sh, p * ch + m * sh), x, k)
}

with_hw! {
    /// [`hyperbolic_portable`] with hardware fused multiply-add: the same
    /// `k`, `sinh(k C)` and `cosh(k C)`, and `z`, the polynomials and the
    /// sums with fewer roundings, so the same error bound holds.
    #[inline(always)]
    fn hyperbolic_hw<const F: u8>(x: f32) -> f32 {
        use crate::common::hw::fma;
        let ax = x.to_bits() & 0x7fff_ffff;
        if is_rare::<F>(ax) {
            return rare::<F>(x);
        }
        let a = f32::from_bits(ax) as f64;
        let (k, kd) = reduce(a);
        let [_, c_hi, c_mid, _] = REDUCE;
        let z = fma(-kd, c_mid, fma(-kd, c_hi, a));
        let z2 = z * z;
        let sh = fma(z * z2, fma(SINH_FAST[1], z2, SINH_FAST[0]), z);
        let ch = fma(z2, fma(COSH_FAST[1], z2, COSH_FAST[0]), 1.0);
        let (m, p) = sinh_cosh_kc(k);
        finish::<F>(select::<F>(fma(m, ch, p * sh), fma(p, ch, m * sh)), x, k)
    }
}

// ---------------------------------------------------------------------------
// Accurate path
// ---------------------------------------------------------------------------

/// `|F(x)|` for `a = |x|` on the general path, from the addition formulas in
/// double-double, rounded: relative error under 2^-97 before rounding (see
/// the docs).
#[cold]
#[inline(never)]
const fn accurate<const F: u8>(a: f32, k: i64) -> f32 {
    let z = cody_waite(a, k as f64, &REDUCE);
    let zh = z.hi;
    let w = dd::two_prod(zh, zh);
    // sinh(zh) = zh + zh w (s3 + s5 w + s7 w^2 + s9 w^3), by Horner's scheme.
    let mut q = Dd::from_f64(SINH_ACC[1]);
    q = dd::add_f64(dd::mul(q, w), SINH_ACC[0]);
    q = dd::add(dd::mul(q, w), Dd::from_pair(SINH_ACC_DD[1]));
    q = dd::add(dd::mul(q, w), Dd::from_pair(SINH_ACC_DD[0]));
    let sh = dd::add_f64(dd::mul_f64(dd::mul(q, w), zh), zh);
    // cosh(zh) = 1 + w (c2 + c4 w + c6 w^2 + c8 w^3).
    let mut r = Dd::from_f64(COSH_ACC[1]);
    r = dd::add_f64(dd::mul(r, w), COSH_ACC[0]);
    r = dd::add(dd::mul(r, w), Dd::from_pair(COSH_ACC_DD[1]));
    r = dd::add(dd::mul(r, w), Dd::from_pair(COSH_ACC_DD[0]));
    let ch = dd::add_f64(dd::mul(r, w), 1.0);
    // At z = zh + zl: sinh(z) ~ sinh(zh) + zl cosh(zh) and
    // cosh(z) ~ cosh(zh) + zl sinh(zh). |zl| <= 2^-61, so the neglected
    // zl^2 terms are under 2^-122 of cosh(z) and of sinh(z) (|zh| >= 2^-12
    // or zl = 0, when k = 0).
    let sh_z = dd::add_f64(sh, z.lo * ch.hi);
    let ch_z = dd::add_f64(ch, z.lo * sh.hi);
    // sinh(k C) and cosh(k C).
    let s = two_pow(k);
    let s_neg = two_pow(k.wrapping_neg());
    let m = dd::add(
        s,
        Dd {
            hi: -s_neg.hi,
            lo: -s_neg.lo,
        },
    )
    .scale(0.5);
    let p = dd::add(s, s_neg).scale(0.5);
    let sinh_a = dd::add(dd::mul(m, ch_z), dd::mul(p, sh_z));
    let cosh_a = dd::add(dd::mul(p, ch_z), dd::mul(m, sh_z));
    f32_nearest(match F {
        SINH => sinh_a,
        COSH => cosh_a,
        _ => dd::div(sinh_a, cosh_a),
    })
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;

    type F = fn(f32) -> f32;

    /// Each run-time function and its `const` twin, by name.
    const PAIRS: [(&str, F, F); 3] = [
        ("sinh", sinh, |x| sinh_const(x)),
        ("cosh", cosh, |x| cosh_const(x)),
        ("tanh", tanh, |x| tanh_const(x)),
    ];

    /// `(x, sinh, cosh, tanh)` as bits, correctly rounded from mpmath at 300 bits.
    const KNOWN: [(u32, u32, u32, u32); 8] = [
        // 1
        (0x3f80_0000, 0x3f96_6cfe, 0x3fc5_83ab, 0x3f42_f7d6),
        // 2^-12, the least input on the general path
        (0x3980_0000, 0x3980_0000, 0x3f80_0000, 0x3980_0000),
        // ln(2)/64 rounded, k = 1 with z near 0
        (0x3c31_7218, 0x3c31_72fb, 0x3f80_01ec, 0x3c31_7051),
        // ln(2)/128 rounded, at the k = 0 boundary
        (0x3bb1_7218, 0x3bb1_7251, 0x3f80_007b, 0x3bb1_71a6),
        // 0.25
        (0x3e80_0000, 0x3e81_5667, 0x3f84_0558, 0x3e7a_cbf5),
        // 10
        (0x4120_0000, 0x462c_14ee, 0x462c_14ef, 0x3f80_0000),
        // 89, the largest integer below the overflow threshold
        (0x42b2_0000, 0x7f28_e166, 0x7f28_e166, 0x3f80_0000),
        // 9.010913, the last tanh below 1
        (0x4110_2cb3, 0x457f_fff8, 0x457f_fff9, 0x3f7f_ffff),
    ];

    #[test]
    fn known_values() {
        for &(x, s, c, t) in &KNOWN {
            for (name, f, f_const) in PAIRS {
                let want = match name {
                    "sinh" => s,
                    "cosh" => c,
                    _ => t,
                };
                for f in [f, f_const] {
                    for (x, want) in [
                        (x, want),
                        (
                            x ^ 0x8000_0000,
                            want ^ (if name == "cosh" { 0 } else { 0x8000_0000 }),
                        ),
                    ] {
                        let got = f(f32::from_bits(x)).to_bits();
                        assert_eq!(
                            got, want,
                            "{name}(0x{x:08x}): got 0x{got:08x}, want 0x{want:08x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn special_values_and_thresholds() {
        for (name, f, f_const) in PAIRS {
            let odd = name != "cosh";
            for f in [f, f_const] {
                assert_eq!(
                    f(0.0).to_bits(),
                    if odd { 0 } else { 0x3f80_0000 },
                    "{name}"
                );
                assert_eq!(
                    f(-0.0).to_bits(),
                    if odd { 0x8000_0000 } else { 0x3f80_0000 },
                    "{name}"
                );
                assert_eq!(
                    f(f32::from_bits(0x7f80_0001)).to_bits(),
                    0x7fc0_0001,
                    "{name}"
                );
                assert_eq!(
                    f(f32::from_bits(0xffa0_0000)).to_bits(),
                    0xffe0_0000,
                    "{name}"
                );
                // Tiny inputs, subnormal ones included.
                for bits in [1, 0x0080_0000, TINY - 1] {
                    let x = f32::from_bits(bits);
                    let want = if odd { x } else { 1.0 };
                    assert_eq!(f(x), want, "{name}({x:e})");
                    assert_eq!(f(-x), if odd { -x } else { 1.0 }, "{name}(-{x:e})");
                }
            }
        }
        for f in [sinh as F, |x| sinh_const(x)] {
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(f32::NEG_INFINITY), f32::NEG_INFINITY);
            assert!(f(f32::from_bits(OVERFLOW - 1)).is_finite());
            assert_eq!(f(f32::from_bits(OVERFLOW)), f32::INFINITY);
            assert_eq!(f(-f32::from_bits(OVERFLOW)), f32::NEG_INFINITY);
        }
        for f in [cosh as F, |x| cosh_const(x)] {
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(f32::NEG_INFINITY), f32::INFINITY);
            assert!(f(f32::from_bits(OVERFLOW - 1)).is_finite());
            assert_eq!(f(f32::from_bits(OVERFLOW)), f32::INFINITY);
            assert_eq!(f(-f32::from_bits(OVERFLOW)), f32::INFINITY);
        }
        for f in [tanh as F, |x| tanh_const(x)] {
            assert_eq!(f(f32::INFINITY), 1.0);
            assert_eq!(f(f32::NEG_INFINITY), -1.0);
            assert_eq!(f(f32::from_bits(TANH_ONE)), 1.0);
            assert_eq!(f(-f32::from_bits(TANH_ONE)), -1.0);
            assert_eq!(f(f32::MAX), 1.0);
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
        for bits in (TINY..OVERFLOW).step_by(if cfg!(miri) { 10_000_019 } else { 40_009 }) {
            let a = f32::from_bits(bits);
            let (k, _) = reduce(a as f64);
            for (name, f, _) in PAIRS {
                let acc = match name {
                    "sinh" => accurate::<SINH>(a, k),
                    "cosh" => accurate::<COSH>(a, k),
                    _ if bits < TANH_ONE => accurate::<TANH>(a, k),
                    _ => continue,
                };
                assert_eq!(acc.to_bits(), f(a).to_bits(), "{name}({a:e})");
            }
        }
    }

    #[test]
    fn is_const() {
        const SINH_1: f32 = sinh_const(1.0);
        const COSH_1: f32 = cosh_const(1.0);
        const TANH_1: f32 = tanh_const(1.0);
        assert_eq!(SINH_1.to_bits(), 0x3f96_6cfe);
        assert_eq!(COSH_1.to_bits(), 0x3fc5_83ab);
        assert_eq!(TANH_1.to_bits(), 0x3f42_f7d6);
    }
}
