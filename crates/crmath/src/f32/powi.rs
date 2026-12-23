//! Integer powers, `x^n` for an `i32` exponent.
//!
//! `|x| = m 2^e` with `m` in `[1, 2)`, and `x^n = m^n 2^(n e)`. `m^n` comes
//! from binary powering: in binary64 for `|n| <= 32`, within `32 * 2^-53`
//! relative, and otherwise, or where the rounding test fails, in double-double
//! with the exponent kept apart, within `(|n| + 1) 7 2^-106 < 2^-72`.
//! Results that certainly overflow or round to zero leave early.
//!
//! `x^n` is rational, and it is exact or halfway between two `f32` values for
//! some inputs: only when `x` is a power of 2, or when `2 <= n <= 15` and the
//! odd part `M` of `x`'s significand has `M^n < 2^25`. Where the double-double
//! test fails, those inputs are formed exactly and rounded once; any other
//! input is rounded from the double-double, which the exhaustive run over
//! every pair whose result is in range justifies. See
//! `docs/functions/f32-powi.md`.

use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_tested, f32_nearest};
use crate::common::special::quiet_f32;
use crate::common::{hw_or_portable, with_hw};

/// The largest `|n|` for which `m^n` is computed in binary64.
const SMALL_N: u32 = 32;

/// `n e` from which `x^n` overflows for `|n| <= SMALL_N`. With `|x| = m 2^e`
/// and `m` in `[1, 2)`, `T = n log2|x| = n e + n log2(m)` and
/// `0 <= |n log2(m)| < |n| <= 32`, so `T > n e - 32 >= 128`.
const SMALL_OVERFLOW: i32 = 160;

/// `n e` at and below which `x^n` rounds to zero for `|n| <= SMALL_N`:
/// `T < n e + 32 <= -150`, so `|x^n| < 2^-150`, under half the least
/// subnormal.
const SMALL_ZERO: i32 = -182;

/// Relative error bound of the binary64 powering, before the final rounding:
/// at most `32 * 2^-53 + O(2^-106) < 2^-47.9` (see the docs).
const SMALL_REL_ERR_LOG2: u32 = 47;

/// Relative error bound of the double-double powering's high word: its own
/// rounding, `2^-53`, and the powering's `(|n| - 1) 7 2^-106` and the
/// division's `14 2^-106`, under `2^-72`, together under `2^-52.99`.
const DD_REL_ERR_LOG2: u32 = 52;

/// `1/ln(2) - 1`: `0 <= log2(m) - (m - 1) <= C (m - 1)(2 - m)` for `m` in
/// `[1, 2]`, rounded up.
const LOG2_CHORD_GAP: f64 = 0.442_695_040_888_963_5;

/// The bits of `+inf`.
const INF: u32 = 0x7f80_0000;

/// The sign bit of an `f32`.
const SIGN: u32 = 0x8000_0000;

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

/// Returns `x^n`, correctly rounded.
///
/// Replaces [`f32::powi`](https://doc.rust-lang.org/std/primitive.f32.html#method.powi),
/// which multiplies in `f32` and can be off by many units in the last place
/// for large `|n|`: `x.powi(n)` becomes `powi(x, n)`. [`powi_const`] is the
/// same function as a `const fn`, with the same result for every input.
///
/// # Special values
///
/// | `x` | `n` | result |
/// |---|---|---|
/// | any, including NaN | 0 | 1 |
/// | NaN | not 0 | `x`, quieted |
/// | `±0` | odd, positive | `±0` |
/// | `±0` | even, positive | `+0` |
/// | `±0` | odd, negative | `±inf` |
/// | `±0` | even, negative | `+inf` |
/// | `±inf` | odd, positive | `±inf` |
/// | `±inf` | even, positive | `+inf` |
/// | `±inf` | odd, negative | `±0` |
/// | `±inf` | even, negative | `+0` |
///
/// These follow C23's `pown`. Otherwise the result has the sign of `x` for
/// odd `n` and is positive for even `n`, overflows to infinity from
/// `2^128 (1 - 2^-25)` and rounds to zero at `2^-150` and below. It is exact
/// wherever `x^n` is an `f32` value, and where `x^n` is exactly halfway
/// between two, it rounds to even.
///
/// # Method
///
/// Binary powering of `x`'s significand, in binary64 for `|n| <= 32` and in
/// double-double otherwise or where the rounding test fails, with the
/// exponent kept apart, and the rounding test. Exact and halfway results are
/// detected and formed exactly. On AArch64 the run-time function uses the
/// hardware's fused multiply-add in the double-double products, which round
/// less, so the same bounds hold. Each path is verified on every pair whose
/// result neither overflows nor rounds to zero, against an independent
/// reference and MPFR.
#[must_use]
#[inline]
pub fn powi(x: f32, n: i32) -> f32 {
    hw_or_portable!(powi_hw(x, n), powi_portable(x, n))
}

/// Returns `x^n`, correctly rounded, as a `const fn`.
///
/// The same function as [`powi`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`powi`] runs on targets without the hardware instructions [`powi`] can
/// use.
#[must_use]
#[inline]
pub const fn powi_const(x: f32, n: i32) -> f32 {
    powi_portable(x, n)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `x^n` with the double-double powering `$dd`, so that both paths spell
/// the same operations in the same order.
macro_rules! powi_with {
    ($x:expr, $n:expr, $dd:path) => {{
        let (x, n): (f32, i32) = ($x, $n);
        let ux = x.to_bits();
        let ax = ux & !SIGN;
        if ax.wrapping_sub(1) >= INF - 1 {
            // x zero, infinite or NaN. (n = 0 with a finite nonzero x takes
            // the binary64 path below, which gives exactly 1.)
            rare(x, n)
        } else {
            let sign = if n & 1 == 0 { 0 } else { ux & SIGN };
            let (m, e) = split(ax);
            if n.unsigned_abs() <= SMALL_N {
                // |n e| <= 32 * 149, and T = n log2|x| lies strictly within
                // 32 of n e (see `SMALL_OVERFLOW`).
                let ne = n.wrapping_mul(e);
                if ne >= SMALL_OVERFLOW {
                    flip(f32::INFINITY, sign)
                } else if ne <= SMALL_ZERO {
                    flip(0.0, sign)
                } else {
                    // 2^-213 < |y| < 2^191, a normal binary64 number, and the
                    // scaling is exact. The sign goes on the scale, off the
                    // chain of dependent operations.
                    let scale = pow2(ne as i64);
                    let scale = f64::from_bits(scale.to_bits() ^ ((sign as u64) << 32));
                    let y = small_power(m, n) * scale;
                    match f32_if_tested::<SMALL_REL_ERR_LOG2>(y) {
                        Some(result) => result,
                        None => flip($dd(ax, n), sign),
                    }
                }
            } else {
                match range(m, e, n) {
                    Range::Overflow => flip(f32::INFINITY, sign),
                    Range::Zero => flip(0.0, sign),
                    Range::Near => flip($dd(ax, n), sign),
                }
            }
        }
    }};
}

#[inline(always)]
const fn powi_portable(x: f32, n: i32) -> f32 {
    powi_with!(x, n, dd_power_portable)
}

with_hw! {
    /// [`powi_portable`] with the double-double products formed with fused
    /// multiply-add.
    #[inline(always)]
    fn powi_hw(x: f32, n: i32) -> f32 {
        powi_with!(x, n, dd_power_hw)
    }
}

/// `x^n` for `x` zero, infinite or NaN.
#[cold]
#[inline(never)]
const fn rare(x: f32, n: i32) -> f32 {
    if n == 0 {
        return 1.0;
    }
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax > INF {
        return quiet_f32(x);
    }
    let sign = if n & 1 == 0 { 0 } else { ux & SIGN };
    // Zero and infinity are each other's reciprocal.
    let magnitude = if (ax == 0) == (n > 0) {
        0.0
    } else {
        f32::INFINITY
    };
    flip(magnitude, sign)
}

/// `v` with `sign` (0 or the sign bit) applied.
#[inline(always)]
const fn flip(v: f32, sign: u32) -> f32 {
    f32::from_bits(v.to_bits() ^ sign)
}

/// `(m, e)` with `|x| = m 2^e` and `m` in `[1, 2)`, for the bits `ax` of a
/// finite nonzero `|x|`.
#[inline(always)]
const fn split(ax: u32) -> (f64, i32) {
    let biased = (ax >> 23) as i32;
    if biased == 0 {
        // Subnormal: ax is the value in units of 2^-149.
        let top = 31_u32.wrapping_sub(ax.leading_zeros()) as i32;
        let m = ax as f64 * pow2((top as i64).wrapping_neg());
        (m, top.wrapping_sub(149))
    } else {
        let m = f32::from_bits((ax & 0x007f_ffff) | 0x3f80_0000) as f64;
        (m, biased.wrapping_sub(127))
    }
}

/// `2^k` for `-1022 <= k <= 1023`.
#[inline(always)]
const fn pow2(k: i64) -> f64 {
    #[allow(clippy::cast_sign_loss, reason = "1 <= k + 1023 <= 2046")]
    f64::from_bits(((k.wrapping_add(1023)) as u64) << 52)
}

/// Where `x^n` lies, from the exponent `T = n log2|x|` of `|x|^n = 2^T`.
enum Range {
    /// `T >= 128`: `|x^n| >= 2^128` overflows.
    Overflow,
    /// `T <= -150`: `|x^n| <= 2^-150` rounds to zero (`2^-150` itself is a
    /// tie, which goes to the even zero).
    Zero,
    /// Possibly between: `T` is within `n (log2(m) - (m - 1))` and 1 of
    /// `n (e + m - 1)`.
    Near,
}

/// Classifies `x^n` for `|x| = m 2^e`, from `T = n (e + (m - 1) + d)` with
/// `0 <= d <= C (m - 1)(2 - m)` ([`LOG2_CHORD_GAP`]). `e + (m - 1)` is exact
/// (at most 31 significant bits), and the products and sums below round to
/// within `2^-52` relative, under `2^-13` absolute for `|n| <= 2^31`, which
/// the margin of 1 covers.
/// Used for `|n| > SMALL_N`, where the integer bounds on `n e` are too loose.
#[inline(always)]
const fn range(m: f64, e: i32, n: i32) -> Range {
    let n = n as f64;
    let t = n * (e as f64 + (m - 1.0));
    let gap = n * (LOG2_CHORD_GAP * ((m - 1.0) * (2.0 - m)));
    let (low, high) = if gap < 0.0 {
        (t + gap, t)
    } else {
        (t, t + gap)
    };
    if low - 1.0 >= 128.0 {
        Range::Overflow
    } else if high + 1.0 <= -150.0 {
        Range::Zero
    } else {
        Range::Near
    }
}

/// `m^n` in binary64 by binary powering, for `|n| <= 32`: relative error
/// at most `(|n| - 1) 2^-53` before the division for negative `n`, and
/// `|n| 2^-53` after it, plus terms of order `2^-106`.
///
/// Without branches on `n`, whose bits only select factors, so that a varying
/// `n` costs no mispredictions; for a constant `n` the selections fold away.
#[inline(always)]
const fn small_power(m: f64, n: i32) -> f64 {
    /// `v` if bit `bit` of `k` is set, else 1.
    #[inline(always)]
    const fn pick(k: u32, bit: u32, v: f64) -> f64 {
        if k & bit != 0 { v } else { 1.0 }
    }
    let k = n.unsigned_abs();
    let m2 = m * m;
    let m4 = m2 * m2;
    let m8 = m4 * m4;
    let m16 = m8 * m8;
    // Each square joins the product as it becomes ready, so the chain is no
    // longer than the squarings'. Factors of 1 are exact.
    let low =
        (((pick(k, 1, m) * pick(k, 2, m2)) * pick(k, 4, m4)) * pick(k, 8, m8)) * pick(k, 16, m16);
    let acc = if k == 32 { m16 * m16 } else { low };
    if n < 0 { 1.0 / acc } else { acc }
}

// ---------------------------------------------------------------------------
// Double-double powering
// ---------------------------------------------------------------------------

/// `|x|^n` for the bits `ax` of a finite nonzero `|x|` whose result is not
/// known to overflow or round to zero, with the double-double product `$mul`.
macro_rules! dd_power_with {
    ($ax:expr, $n:expr, $mul:path) => {{
        let (ax, n): (u32, i32) = ($ax, $n);
        let (m, e) = split(ax);
        // acc 2^acc_e and base 2^base_e, each with a double-double in
        // [1, 2), give |x|^n 2^-(n e) once the bits of |n| are used.
        let mut acc = Dd::from_f64(1.0);
        let mut acc_e: i64 = 0;
        let mut base = Dd::from_f64(m);
        let mut base_e: i64 = 0;
        let mut k = n.unsigned_abs();
        loop {
            if k & 1 != 0 {
                acc = $mul(acc, base);
                acc_e = acc_e.wrapping_add(base_e);
                (acc, acc_e) = halve_if_large(acc, acc_e);
            }
            k >>= 1;
            if k == 0 {
                break;
            }
            base = $mul(base, base);
            base_e = base_e.wrapping_mul(2);
            (base, base_e) = halve_if_large(base, base_e);
        }
        if n < 0 {
            acc = dd::div(Dd::from_f64(1.0), acc);
            acc_e = acc_e.wrapping_neg();
        }
        finish(
            acc,
            acc_e.wrapping_add((n as i64).wrapping_mul(e as i64)),
            ax,
            n,
        )
    }};
}

#[cold]
#[inline(never)]
const fn dd_power_portable(ax: u32, n: i32) -> f32 {
    dd_power_with!(ax, n, dd::mul)
}

with_hw! {
    /// `a * b` with fused multiply-add, relative error at most `5 * 2^-106`
    /// (Joldes–Muller–Popescu Algorithm 12), under [`dd::mul`]'s `7 * 2^-106`.
    #[inline(always)]
    fn mul_hw(a: Dd, b: Dd) -> Dd {
        use crate::common::hw::fma;
        let hi = a.hi * b.hi;
        let lo = fma(a.hi, b.hi, -hi);
        let cross = fma(a.lo, b.hi, fma(a.hi, b.lo, a.lo * b.lo));
        dd::fast_two_sum(hi, lo + cross)
    }

    #[cold]
    #[inline(never)]
    fn dd_power_hw(ax: u32, n: i32) -> f32 {
        dd_power_with!(ax, n, mul_hw)
    }
}

/// `(v / 2, e + 1)` if `v >= 2`, else `(v, e)`. Products of two values in
/// `[1, 2)` lie in `[1, 4)`, so this keeps every power in `[1, 2)` (a
/// computed high word may fall a unit below 1, which changes nothing).
#[inline(always)]
const fn halve_if_large(v: Dd, e: i64) -> (Dd, i64) {
    if v.hi >= 2.0 {
        (v.scale(0.5), e.wrapping_add(1))
    } else {
        (v, e)
    }
}

/// The correctly rounded `v 2^k`, with `x`'s sign left to the caller, for a
/// double-double `v` in `[1/2, 2)` within `2^-52.9` relative of `|x|^n 2^-k`
/// ([`DD_REL_ERR_LOG2`]).
const fn finish(v: Dd, k: i64, ax: u32, n: i32) -> f32 {
    if k > 129 {
        return f32::INFINITY;
    }
    if k < -152 {
        return 0.0;
    }
    let scale = pow2(k);
    let y = Dd {
        hi: v.hi * scale,
        lo: v.lo * scale,
    };
    if let Some(result) = f32_if_tested::<DD_REL_ERR_LOG2>(y.hi) {
        return result;
    }
    if let Some(exact) = exact_power(ax, n) {
        // The exact value is a binary64 number: rounding it once is the
        // answer, ties to even included.
        #[allow(clippy::cast_possible_truncation, reason = "the final rounding")]
        let result = exact as f32;
        return result;
    }
    // Not exact and not halfway: the double-double's error, under 2^-72,
    // does not cross a midpoint, as the exhaustive run over every pair in
    // range shows.
    f32_nearest(y)
}

/// `|x|^n` exactly, if it is exact or halfway between two `f32` values and
/// near the `f32` range; `None` if it is neither.
///
/// With `|x| = M 2^E` for odd `M`, `|x|^n = M^n 2^(n E)`. For `M = 1` that
/// is a power of 2. For `M >= 3`, a negative `n` gives a fraction that is not
/// dyadic, and for `n >= 2`, `M^n` is odd, so it fits 25 significant bits, as
/// an exact or halfway result needs, only if `M^n < 2^25`, which also bounds
/// `n` by 15 (`3^16 > 2^25`). Called only where the result is within a factor
/// of about 2 of `[2^-150, 2^128]`, so the value is a normal binary64 number.
const fn exact_power(ax: u32, n: i32) -> Option<f64> {
    let biased = (ax >> 23) as i32;
    let significand = if biased == 0 {
        ax
    } else {
        (ax & 0x007f_ffff) | 0x0080_0000
    };
    let zeros = significand.trailing_zeros();
    let odd = (significand >> zeros) as u64;
    // |x| = odd 2^lsb.
    let lsb = ((if biased == 0 { 1 } else { biased }) as i64)
        .wrapping_sub(150)
        .wrapping_add(zeros as i64);
    let scale = (n as i64).wrapping_mul(lsb);
    if odd == 1 {
        return Some(pow2(scale));
    }
    if n < 2 {
        return None;
    }
    let mut power = 1_u64;
    let mut i = 0;
    while i < n {
        power = power.wrapping_mul(odd);
        if power >= 1 << 25 {
            return None;
        }
        i = i.wrapping_add(1);
    }
    #[allow(clippy::cast_precision_loss, reason = "under 2^25, exact")]
    Some(power as f64 * pow2(scale))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// `(x, n, x^n)` as bits, correctly rounded from mpmath at 400 bits or
    /// exact rational arithmetic.
    const KNOWN: [(u32, i32, u32); 25] = [
        (0x4040_0000, 2, 0x4110_0000),
        // 3^15 is exact; 3^16 has 26 bits and rounds.
        (0x4040_0000, 15, 0x4b5a_f26b),
        (0x4040_0000, 16, 0x4c24_35d0),
        (0x3f80_1000, 2, 0x3f80_2002),
        // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24: a tie, to even below.
        (0x3f80_0800, 2, 0x3f80_1000),
        // 259^3 = 17 373 979: a tie, to even above; 257^3, below.
        (0x4381_8000, 3, 0x4b84_8d8e),
        (0x4380_8000, 3, 0x4b81_8180),
        // (3 2^-75)^2 = 4.5 2^-149: a subnormal tie, to even; (2^-75)^2 =
        // 2^-150, a tie between 0 and the least subnormal; (3 2^-76)^2.
        (0x1ac0_0000, 2, 0x0000_0004),
        (0x1a00_0000, 2, 0x0000_0000),
        (0x1a40_0000, 2, 0x0000_0001),
        (0x5f80_0000, 2, 0x7f80_0000),
        (0xbfc0_0000, 3, 0xc058_0000),
        (0xbfc0_0000, -3, 0xbe97_b426),
        (0xbfc0_0000, -4, 0x3e4a_4588),
        // Large exponents near 1.
        (0x3f80_0001, 1 << 29, 0x6da1_2c99),
        (0x3f80_0001, -(1 << 29), 0x114b_4ed6),
        (0x3f7f_ffff, i32::MIN, 0x7f80_0000),
        (0x3f80_0001, i32::MIN, 0x0000_0000),
        (0x3f7f_fff0, 1_000_000, 0x3ec5_48fc),
        (0x4049_0fdb, 7, 0x453c_c4b3),
        (0x4049_0fdb, -7, 0x39ad_96a2),
        (0x3f00_0001, 100, 0x0d80_0064),
        (0x0000_0001, -1, 0x7f80_0000),
        (0x7f7f_ffff, -1, 0x0020_0000),
        (0x4120_0000, -11, 0x2d2f_ebff),
    ];

    #[test]
    fn known_values() {
        for (x, n, want) in KNOWN {
            for f in [powi, powi_const] {
                let got = f(f32::from_bits(x), n).to_bits();
                assert_eq!(
                    got, want,
                    "powi(0x{x:08x}, {n}): got 0x{got:08x}, want 0x{want:08x}"
                );
            }
        }
    }

    #[test]
    fn special_values() {
        let nan = f32::from_bits(0x7fa0_0001);
        for f in [powi, powi_const] {
            for x in [nan, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, -2.5] {
                assert_eq!(f(x, 0), 1.0);
            }
            assert_eq!(f(nan, 3).to_bits(), 0x7fe0_0001);
            let cases: [(f32, i32, f32); 12] = [
                (0.0, 3, 0.0),
                (-0.0, 3, -0.0),
                (-0.0, 2, 0.0),
                (0.0, -3, f32::INFINITY),
                (-0.0, -3, f32::NEG_INFINITY),
                (-0.0, -2, f32::INFINITY),
                (f32::INFINITY, 3, f32::INFINITY),
                (f32::NEG_INFINITY, 3, f32::NEG_INFINITY),
                (f32::NEG_INFINITY, 2, f32::INFINITY),
                (f32::INFINITY, -3, 0.0),
                (f32::NEG_INFINITY, -3, -0.0),
                (f32::NEG_INFINITY, -2, 0.0),
            ];
            for (x, n, want) in cases {
                assert_eq!(f(x, n).to_bits(), want.to_bits(), "powi({x}, {n})");
            }
            assert_eq!(f(1.0, i32::MIN), 1.0);
            assert_eq!(f(-1.0, i32::MAX), -1.0);
            assert_eq!(f(-1.0, i32::MIN), 1.0);
        }
    }

    /// Every power of 2 to every exponent that keeps it near the range,
    /// including the ties at `2^-150`, against the exact value.
    #[test]
    fn powers_of_two() {
        // Under Miri, every sixth exponent, which keeps -149 and -5, so the
        // tie (2^-5)^30 = 2^-150 too.
        for e in (-149..=127_i32).step_by(if cfg!(miri) { 6 } else { 1 }) {
            let x = exact_pow2(e) as f32;
            for n in -300..=300_i32 {
                let t = i64::from(e) * i64::from(n);
                let want = if t >= 128 {
                    f32::INFINITY
                } else if t <= -150 {
                    0.0
                } else {
                    exact_pow2(t as i32) as f32
                };
                for f in [powi, powi_const] {
                    let got = f(x, n);
                    assert_eq!(got.to_bits(), want.to_bits(), "powi(2^{e}, {n})");
                    assert_eq!(
                        f(-x, n).to_bits(),
                        (if n % 2 == 0 { want } else { -want }).to_bits()
                    );
                }
            }
        }
    }

    /// Small odd significands to the exponents that keep `M^n` exact, at
    /// scales from the subnormal range to the top binade, against the exact
    /// value rounded once.
    #[test]
    fn exact_and_halfway() {
        for odd in (3_u64..(1 << 12)).step_by(2) {
            for n in 2..=15_i32 {
                let Some(power) = odd.checked_pow(n as u32).filter(|&p| p < 1 << 25) else {
                    break;
                };
                for lsb in [-149_i32, -100, -75, -60, -30, 0, 10, 20] {
                    let x = odd as f64 * exact_pow2(lsb);
                    if f64::from(x as f32) != x {
                        continue;
                    }
                    if lsb * n < -1000 {
                        continue;
                    }
                    let exact = power as f64 * exact_pow2(lsb * n);
                    let want = exact as f32;
                    for f in [powi, powi_const] {
                        let got = f(x as f32, n);
                        assert_eq!(got.to_bits(), want.to_bits(), "powi({x:e}, {n})");
                    }
                }
            }
        }
    }

    #[test]
    fn is_const() {
        const P: f32 = powi_const(1.5, 3);
        assert_eq!(P, 3.375);
    }
}
