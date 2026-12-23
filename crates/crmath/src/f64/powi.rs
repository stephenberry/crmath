//! Integer powers, `x^n` for an `f64` `x` and an `i32` exponent.
//!
//! `|x| = m 2^e` with `m` in `[1, 2)`, and `x^n = m^n 2^(n e)`. `m^n` comes
//! from binary powering in double-double with the exponent kept apart, within
//! `(|n| + 1) 7 2^-106 < 2^-72` relative, followed by the rounding test of
//! [`exp`](super::exp), which also handles subnormal results and overflow.
//! Results that certainly overflow or round to zero leave early.
//!
//! Where the test fails, `x^n` is exact or halfway between two `f64` values
//! for some inputs (`x` a power of 2, or `2 <= n <= 34` with `M^n < 2^54` for
//! the odd part `M` of `x`'s significand), which are formed exactly, and
//! every other input goes to [`pow`](super::pow)'s fixed-point path, as
//! `pow(x, n)`. See `docs/functions/f64-powi.md`.

use super::exp::{Fast, round_fast};
use super::pow::accurate;
use crate::common::dd::{self, Dd};
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction field.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// `2^-103`, the double-double powering's error bound per factor: each
/// product costs at most `7 * 2^-106` relative, the division `14 * 2^-106`,
/// and `(|n| + 2) 2^-103` covers their sum `(|n| + 1) 7 2^-106` with room for
/// the rounding test's own margin.
const ERR_PER_FACTOR: f64 = f64::from_bits((1023 - 103) << 52);

/// `1/ln(2) - 1`: `0 <= log2(m) - (m - 1) <= C (m - 1)(2 - m)` for `m` in
/// `[1, 2]`, rounded up.
const LOG2_CHORD_GAP: f64 = 0.442_695_040_888_963_5;

/// Returns `x^n`, correctly rounded.
///
/// Replaces [`f64::powi`](https://doc.rust-lang.org/std/primitive.f64.html#method.powi),
/// which multiplies in `f64` and can be off by many units in the last place
/// for large `|n|`: `x.powi(n)` becomes `powi(x, n)`. [`powi_const`] is the
/// same function as a `const fn`, with the same result for every input. For
/// every `n`, `powi(x, n)` equals [`pow`](super::pow)`(x, n as f64)`.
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
/// `2^1024 (1 - 2^-54)` and rounds to zero at `2^-1075` and below. It is
/// exact wherever `x^n` is an `f64` value, and where `x^n` is exactly halfway
/// between two, it rounds to even.
///
/// # Method
///
/// Binary powering of `x`'s significand in double-double, with the exponent
/// kept apart, and the rounding test. Where it fails, exact and halfway
/// results are formed exactly, and other inputs take `pow`'s fixed-point
/// path. On AArch64 the run-time function uses the hardware's fused
/// multiply-add in the double-double products, which round less, so the same
/// bound holds.
#[must_use]
#[inline]
pub fn powi(x: f64, n: i32) -> f64 {
    hw_or_portable!(powi_hw(x, n), powi_const(x, n))
}

/// Returns `x^n`, correctly rounded, as a `const fn`.
///
/// The same function as [`powi`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`powi`] runs on targets without fused multiply-add.
#[must_use]
#[inline]
pub const fn powi_const(x: f64, n: i32) -> f64 {
    powi_with!(x, n, dd::mul)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `x^n` with the double-double product `$mul`, so that both paths spell the
/// same operations in the same order.
macro_rules! powi_with {
    ($x:expr, $n:expr, $mul:path) => {{
        let (x, n): (f64, i32) = ($x, $n);
        let ux = x.to_bits();
        let ax = ux & !SIGN;
        if ax.wrapping_sub(1) >= INF - 1 {
            // x zero, infinite or NaN.
            rare(x, n)
        } else {
            let sign = if n & 1 == 0 { 0 } else { ux & SIGN };
            let (m, e) = split(ax);
            match range(m, e, n) {
                Range::Overflow => flip(f64::INFINITY, sign),
                Range::Zero => flip(0.0, sign),
                Range::Near => flip(power!(ax, m, e, n, $mul), sign),
            }
        }
    }};
}

/// `|x|^n` for the bits `ax` of a finite nonzero `|x| = m 2^e` whose result
/// is not known to overflow or round to zero, with the double-double product
/// `$mul`.
///
/// `acc 2^acc_e` and `base 2^base_e`, each with a double-double in `[1, 2)`,
/// give `m^n` once the bits of `|n|` are used; then `1/acc` for negative `n`.
macro_rules! power {
    ($ax:expr, $m:expr, $e:expr, $n:expr, $mul:path) => {{
        let (ax, m, e, n): (u64, f64, i64, i32) = ($ax, $m, $e, $n);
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
        finish(acc, acc_e.wrapping_add((n as i64).wrapping_mul(e)), ax, n)
    }};
}

use {power, powi_with};

with_hw! {
    /// [`powi_const`] with the double-double products formed with fused
    /// multiply-add.
    #[inline(always)]
    fn powi_hw(x: f64, n: i32) -> f64 {
        powi_with!(x, n, mul_hw)
    }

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
}

/// `x^n` for `x` zero, infinite or NaN.
#[cold]
#[inline(never)]
const fn rare(x: f64, n: i32) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax > INF {
        return quiet_f64(x);
    }
    let sign = if n & 1 == 0 { 0 } else { ux & SIGN };
    // Zero and infinity are each other's reciprocal.
    let magnitude = if (ax == 0) == (n > 0) {
        0.0
    } else {
        f64::INFINITY
    };
    flip(magnitude, sign)
}

/// `v` with `sign` (0 or the sign bit) applied.
#[inline(always)]
const fn flip(v: f64, sign: u64) -> f64 {
    f64::from_bits(v.to_bits() ^ sign)
}

/// `(m, e)` with `|x| = m 2^e` and `m` in `[1, 2)`, for the bits `ax` of a
/// finite nonzero `|x|`, a subnormal normalized.
#[inline(always)]
const fn split(ax: u64) -> (f64, i64) {
    let (e, frac) = if ax >= 1 << 52 {
        #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
        let e = ((ax >> 52) as i64).wrapping_sub(1023);
        (e, ax & FRAC)
    } else {
        let shift = ax.leading_zeros().wrapping_sub(11);
        #[allow(clippy::cast_possible_wrap, reason = "shift <= 52")]
        let e = (-1022_i64).wrapping_sub(shift as i64);
        (e, (ax << shift) & FRAC)
    };
    (f64::from_bits(ONE | frac), e)
}

/// Where `x^n` lies, from the exponent `T = n log2|x|` of `|x|^n = 2^T`.
enum Range {
    /// `T >= 1024`: `|x^n| >= 2^1024` overflows.
    Overflow,
    /// `T <= -1075`: `|x^n| <= 2^-1075` rounds to zero (`2^-1075` itself is
    /// a tie, which goes to the even zero).
    Zero,
    /// Possibly between.
    Near,
}

/// Classifies `x^n` for `|x| = m 2^e`, from `T = n (e + (m - 1) + d)` with
/// `0 <= d <= C (m - 1)(2 - m)` ([`LOG2_CHORD_GAP`]): `T` lies between
/// `n (e + m - 1)` and that plus `n C (m - 1)(2 - m)`. `m - 1` is exact, and
/// the sums and products below round to within `2^-52` relative of values
/// under `2^41.1`, under `2^-10` absolute in all for `|n| <= 2^31`, which the
/// margin of 1 covers.
#[inline(always)]
const fn range(m: f64, e: i64, n: i32) -> Range {
    let n = n as f64;
    #[allow(clippy::cast_precision_loss, reason = "|e| <= 1074, exact")]
    let t = n * (e as f64 + (m - 1.0));
    let gap = n * (LOG2_CHORD_GAP * ((m - 1.0) * (2.0 - m)));
    let (low, high) = if gap < 0.0 {
        (t + gap, t)
    } else {
        (t, t + gap)
    };
    if low - 1.0 >= 1024.0 {
        Range::Overflow
    } else if high + 1.0 <= -1075.0 {
        Range::Zero
    } else {
        Range::Near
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

/// The correctly rounded `|x|^n = v 2^k`, for a double-double `v` in
/// `[1/2, 2)` within `(|n| + 1) 7 2^-106` relative of `|x|^n 2^-k`.
///
/// From `k = 1025` up, `v 2^k >= 2^1024` overflows; below `k = -1076`,
/// `v 2^k < 2^-1075` rounds to zero. Between, [`round_fast`] rounds it,
/// subnormal results included, or reports that it cannot decide, and then
/// `pow`'s exact and fixed-point paths decide, with `y = n` exactly: there
/// `|log2|x^n|| < 1078`, within those paths' range.
const fn finish(v: Dd, k: i64, ax: u64, n: i32) -> f64 {
    if k > 1024 {
        return f64::INFINITY;
    }
    if k < -1076 {
        return 0.0;
    }
    let err = v.hi * relative_bound(n);
    match round_fast(Fast {
        e: k,
        hi: v.hi,
        lo: v.lo,
        err,
    }) {
        Some(result) => result,
        None => accurate(ax, (n as f64).to_bits()),
    }
}

/// The powering's error bound relative to its result, `(|n| + 2) 2^-103`;
/// see [`ERR_PER_FACTOR`].
#[inline(always)]
const fn relative_bound(n: i32) -> f64 {
    ERR_PER_FACTOR * (n.unsigned_abs() as f64 + 2.0)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2 as p2;
    use crate::common::fixed;
    use crate::f64::{pow, pow_const};

    /// `(x, n, x^n)` as bits, correctly rounded by mpmath at 3000 bits: exact
    /// and halfway powers of 3, `x` within a unit of 1 to `|n|` up to `2^31`,
    /// negative `x`, powers of 2 across the range, subnormal results and
    /// ties, overflow, and powers of 10.
    const KNOWN: [(u64, i32, u64); 30] = [
        (0x4008000000000000, 33, 0x4333bfefa65abb83),
        (0x4008000000000000, 34, 0x434d9fe779881944),
        (0x4008000000000000, 35, 0x436637ed9b2612f3),
        (0x3ff0000000000001, 2, 0x3ff0000000000002),
        (0x3ff0000000000001, -1, 0x3feffffffffffffe),
        (0x3ff8000000000000, -3, 0x3fd2f684bda12f68),
        (0xbff8000000000000, -4, 0x3fc948b0fcd6e9e0),
        (0xbff8000000000000, 3, 0xc00b000000000000),
        (0x3ff0000000000001, 1073741824, 0x3ff0000040000080),
        (0x3fefffffffffffff, -2147483648, 0x3ff0000040000080),
        (0x3fefffffffffffff, 2147483647, 0x3fefffff80000101),
        (0x3ff0000000000001, -2147483648, 0x3fefffff00000400),
        (0x4000000000000000, -1074, 0x0000000000000001),
        (0x4000000000000000, -1075, 0x0000000000000000),
        (0x4000000000000000, 1023, 0x7fe0000000000000),
        (0x4000000000000000, 1024, 0x7ff0000000000000),
        (0x1e60000000000000, 2, 0x0000000000000001),
        (0x1e58000000000000, 2, 0x0000000000000001),
        (0x0000000000000001, -1, 0x7ff0000000000000),
        (0x7fefffffffffffff, -1, 0x0004000000000000),
        (0x4024000000000000, -22, 0x3b5e392010175ee6),
        (0x4024000000000000, 23, 0x44b52d02c7e14af6),
        (0x4024000000000000, 308, 0x7fe1ccf385ebc8a0),
        (0x4024000000000000, -323, 0x0000000000000002),
        (0x400921fb54442d18, 7, 0x40a7989621f37f32),
        (0x400921fb54442d18, -7, 0x3f35b2d4873d06a9),
        (0x3fb999999999999a, 3, 0x3f50624dd2f1a9fd),
        (0x3ff6a09e667f3bcd, 2, 0x4000000000000001),
        (0x431c4269c893fd34, 5, 0x4fd1300aa5cf4ebb),
        (0x3ff000001ad7f29b, 1000000, 0x3ff1aec7b1e2b426),
    ];

    /// The portable and run-time functions.
    const BOTH: [fn(f64, i32) -> f64; 2] = [powi, powi_const];

    #[test]
    fn known_values() {
        for (x, n, want) in KNOWN {
            for f in BOTH {
                let got = f(f64::from_bits(x), n).to_bits();
                assert_eq!(
                    got, want,
                    "powi(0x{x:016x}, {n}): got 0x{got:016x}, want 0x{want:016x}"
                );
            }
        }
    }

    /// `range` exits early wherever `T` is beyond the range by more than its
    /// margin, and never where the result may be finite and nonzero.
    #[test]
    fn range_exits() {
        let is = |m: f64, e: i64, n: i32| match range(m, e, n) {
            Range::Overflow => 1,
            Range::Zero => -1,
            Range::Near => 0,
        };
        // Powers of 2: T = n e exactly.
        assert_eq!(is(1.0, 1, 1026), 1);
        assert_eq!(is(1.0, 1, 1024), 0);
        assert_eq!(is(1.0, -1, 1100), -1);
        assert_eq!(is(1.0, -1, -1100), 1);
        assert_eq!(is(1.0, 1, -1077), -1);
        assert_eq!(is(1.0, 1, -1075), 0);
        // 1.5^n: T = 0.585 n, between 0.5 n and 0.611 n.
        assert_eq!(is(1.5, 0, 2060), 1);
        assert_eq!(is(1.5, 0, 1600), 0);
        assert_eq!(is(1.5, 0, -2160), -1);
        assert_eq!(is(1.5, 0, -1700), 0);
        // 0.75^n: T = -0.415 n, between -0.5 n and -0.389 n, where the gap
        // decides.
        assert_eq!(is(1.5, -1, 2770), -1);
        assert_eq!(is(1.5, -1, 2600), 0);
        assert_eq!(is(1.5, -1, -2650), 1);
        assert_eq!(is(1.5, -1, -2400), 0);
        assert_eq!(is(1.5, 0, i32::MAX), 1);
        assert_eq!(is(1.5, 0, i32::MIN), -1);
        // Near 1, even the largest n stays in the range.
        assert_eq!(is(1.0 + p2(-40), 0, i32::MAX), 0);
        assert_eq!(is(1.0 + p2(-40), -1, i32::MAX), -1);
        // range is conservative: 0.75^2700 = 2^-1120.6 comes to finish, which
        // must round it to zero itself, as 0.75^-2700 to infinity.
        assert_eq!(is(1.5, -1, 2700), 0);
        let ax = 0.75_f64.to_bits();
        for (k, n) in [(-1078, 2600), (-1121, 2700), (-1200, 2890), (-4000, 9600)] {
            let v = Dd::from_f64(1.5);
            assert_eq!(finish(v, k, ax, n).to_bits(), 0, "2^{k}");
            assert_eq!(finish(v, -k, ax, -n), f64::INFINITY, "2^{}", -k);
        }
        assert_eq!(powi(0.75, 2700), 0.0);
        assert_eq!(powi(0.75, -2700), f64::INFINITY);
    }

    #[test]
    fn special_values() {
        let inf = f64::INFINITY;
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        for f in BOTH {
            let is = |x: f64, n: i32, want: f64| {
                let got = f(x, n).to_bits();
                assert_eq!(got, want.to_bits(), "powi({x:e}, {n}): got 0x{got:016x}");
            };
            for x in [
                snan,
                f64::NAN,
                -inf,
                -0.0,
                0.0,
                -2.5,
                f64::MAX,
                f64::from_bits(1),
            ] {
                is(x, 0, 1.0);
            }
            is(snan, 3, f64::from_bits(0x7ff8_0000_0000_0001));
            is(0.0, 3, 0.0);
            is(-0.0, 3, -0.0);
            is(-0.0, 2, 0.0);
            is(-0.0, -3, -inf);
            is(-0.0, -2, inf);
            is(0.0, i32::MIN, inf);
            is(-0.0, i32::MAX, -0.0);
            is(inf, 3, inf);
            is(-inf, 3, -inf);
            is(-inf, 2, inf);
            is(-inf, -3, -0.0);
            is(-inf, -2, 0.0);
            is(-inf, i32::MIN, 0.0);
            // Overflow and underflow keep the sign of odd powers.
            is(-2.0, 1025, -inf);
            is(-2.0, -1077, -0.0);
            is(-0.5, i32::MIN, inf);
            is(-1.0, i32::MIN, 1.0);
            is(-1.0, i32::MAX, -1.0);
        }
    }

    /// `powi(x, n)` equals `pow(x, n)`, which is verified on its own, for
    /// pseudo-random `x` of both signs and `n` small, near the range, or any.
    #[test]
    fn matches_pow() {
        let count = if cfg!(miri) { 32 } else { 1 << 16 };
        let mut state = 0x853c_49e6_748f_ea9b_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state ^ (state >> 29)
        };
        for i in 0..count {
            let a = next();
            let b = next();
            let (x, n) = match i % 4 {
                0 => (f64::from_bits(a), (b % 81) as i32 - 40),
                // Near 1, |n| up to 2^31.
                1 => (
                    f64::from_bits((a & SIGN) | (ONE + (a >> 40) - (1 << 23))),
                    b as i32,
                ),
                // n keeping |x^n| near the range.
                2 => {
                    let x = f64::from_bits(a & 0x7fef_ffff_ffff_ffff);
                    let lg = (crate::f64::log2(x)).abs().max(1.0);
                    let n = ((b >> 11) as f64 * p2(-52) - 1.0) * 1100.0 / lg;
                    (x, n as i32)
                }
                _ => (f64::from_bits(a), b as i32),
            };
            let want = pow(x, f64::from(n)).to_bits();
            for f in BOTH {
                let got = f(x, n).to_bits();
                assert!(
                    got == want || (f64::from_bits(got).is_nan() && f64::from_bits(want).is_nan()),
                    "powi({x:e}, {n}): got 0x{got:016x}, pow 0x{want:016x}"
                );
            }
        }
    }

    /// Every power of 2 to every exponent that crosses the range, and the
    /// exact and halfway powers of small odd significands, against `pow`.
    #[test]
    fn exact_and_halfway() {
        let step = if cfg!(miri) { 61 } else { 1 };
        for e in (-1074..=1023).step_by(step) {
            let x = p2(e);
            for n in [-3, -2, -1, 1, 2, 3, 5, 1023 / e.max(1), -1074 / e.min(-1)] {
                let want = pow_const(x, f64::from(n));
                for f in BOTH {
                    assert_eq!(f(x, n).to_bits(), want.to_bits(), "powi(2^{e}, {n})");
                }
            }
        }
        let m_end = if cfg!(miri) { 9 } else { 2001 };
        for m in (3..m_end).step_by(2) {
            for n in 2..=34 {
                if (m as u64)
                    .checked_pow(n as u32)
                    .is_none_or(|p| p >= 1 << 54)
                {
                    break;
                }
                for s in [-1074, -540, -60, 0, 7] {
                    // Exact: m < 2^11 and s >= -1074.
                    let x = f64::from(m) * p2(s);
                    let want = pow_const(x, f64::from(n));
                    for f in BOTH {
                        assert_eq!(f(x, n).to_bits(), want.to_bits(), "powi({x:e}, {n})");
                        assert_eq!(f(-x, n).to_bits(), pow_const(-x, f64::from(n)).to_bits());
                    }
                }
            }
        }
    }

    /// The double-double powering's error relative to the result, measured
    /// against `pow`'s 382-bit fixed point, as a fraction of its bound.
    fn error_ratio(x: f64, n: i32) -> Option<f64> {
        const N: usize = 6;
        let ax = x.to_bits() & !SIGN;
        let (m, e) = split(ax);
        if n == 0 || !matches!(range(m, e, n), Range::Near) {
            return None;
        }
        let (v, k) = parts(m, e, n);
        if !(-1076..=1024).contains(&k) {
            return None;
        }
        let (exact, big_k, _) = crate::f64::pow::pow_fixed_value::<N>(ax, f64::from(n).to_bits());
        let shift = big_k - k as i32;
        let hi = fixed::from_f64::<N>(v.hi, shift);
        let lo = if v.lo == 0.0 {
            [0; N]
        } else {
            fixed::from_f64::<N>(v.lo.abs(), shift)
        };
        let approx = if v.lo >= 0.0 {
            fixed::add(&hi, &lo)
        } else {
            fixed::sub(&hi, &lo)
        };
        let diff = if fixed::less(&approx, &exact) {
            fixed::sub(&exact, &approx)
        } else {
            fixed::sub(&approx, &exact)
        };
        let top = |a: &[u64; N]| {
            a.iter()
                .rev()
                .fold(0.0, |acc, &limb| acc * p2(64) + limb as f64)
        };
        Some(top(&diff) / top(&exact) / relative_bound(n))
    }

    /// The bound handed to the rounding test covers the error analysis',
    /// `(|n| + 1) 7 * 2^-106`, with the test's own margin, `2^-106`, for
    /// every `n`.
    #[test]
    fn bound_covers_the_analysis() {
        let analysis = |n: i32| (f64::from(n.unsigned_abs()) + 1.0) * 7.0 * p2(-106) + p2(-106);
        for n in (-64..=64).chain([1000, -1000, 1 << 20, i32::MAX, i32::MIN]) {
            if n != 0 {
                assert!(relative_bound(n) >= analysis(n), "{n}");
            }
        }
    }

    /// `power!`'s `(v, k)` with the portable product, before `finish`.
    fn parts(m: f64, e: i64, n: i32) -> (Dd, i64) {
        /// Captures `finish`'s arguments instead of rounding.
        const fn finish(v: Dd, k: i64, _ax: u64, _n: i32) -> (Dd, i64) {
            (v, k)
        }
        power!(0_u64, m, e, n, dd::mul)
    }

    #[test]
    fn powering_within_its_bound() {
        let count = if cfg!(miri) { 8 } else { 1 << 13 };
        let mut worst = 0.0_f64;
        let mut state = 0x1234_5678_9abc_def1_u64;
        for i in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let x = f64::from_bits(ONE | (state >> 12));
            let n = if i % 2 == 0 {
                (state % 64) as i32 - 32
            } else {
                // |n| up to 2^31 with x near 1 keeps x^n in range.
                let x_near = f64::from_bits(ONE + (state >> 44));
                let n = (state as i32) >> ((state >> 40) % 24);
                if let Some(r) = error_ratio(x_near, n) {
                    worst = worst.max(r);
                }
                continue;
            };
            if let Some(r) = error_ratio(x, n) {
                worst = worst.max(r);
            }
        }
        assert!(worst < 0.5, "{worst}");
        assert!(cfg!(miri) || worst > 0.01, "{worst}");
    }

    #[test]
    fn is_const() {
        const P: f64 = powi_const(3.0, 34);
        assert_eq!(P, 16_677_181_699_666_568.0);
    }
}
