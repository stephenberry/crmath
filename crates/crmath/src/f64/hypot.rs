//! The Euclidean norm, `sqrt(x^2 + y^2)`.
//!
//! With `u = max(|x|, |y|)` and `v = min(|x|, |y|)`, both are scaled by one
//! power of 2, exactly, so that `u` lies in `[1, 2)`. Below `v < 2^-27 u` the
//! result is `u`; otherwise `S = u^2 + v^2` is formed exactly as a sum of four
//! binary64 numbers, its square root `r` is rounded once and corrected by
//! `(S - r^2)/(2r)`, and the rounding test decides all but about one input in
//! 2^48. Like `f32::hypot`, this function has exact results
//! (`hypot(3, 4) = 5`) and results exactly halfway between two `f64` values,
//! which no rounding test can resolve. Where the test fails, the result is
//! decided exactly: the sign of `u^2 + v^2 - m^2`, for the midpoint `m` next
//! to the approximation, in 128-bit integer arithmetic. Both inputs below
//! `2^-1022` take an integer square root instead. See
//! `docs/functions/f64-hypot.md`.

use crate::common::dd::{self, Dd};
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::sqrt::sqrt_f64;
use crate::common::{hw_or_portable, with_hw, with_sqrt_hw};

/// All bits but the sign.
const ABS: u64 = !(1 << 63);

/// The fraction field.
const FRAC: u64 = (1 << 52) - 1;

/// The implicit bit of a normal significand.
const IMPLICIT: u64 = 1 << 52;

/// The bits of 1.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The bits of the least normal `f64`, `2^-1022`.
const MIN_NORMAL: u64 = 1 << 52;

/// The largest difference of the exponents of `u` and `v` on the main path.
/// From 28 on, `v < 2^-27 u`, so `hypot - u < v^2/(2u) < 2^-55 u`, under a
/// quarter of a unit of `u`: the result is `u`.
const GAP_MAX: u64 = 27;

/// The fast path's error bound relative to `r`, the scaled square root:
/// `2^-102`, above the `11.1 * 2^-106` of the error analysis in
/// `docs/functions/f64-hypot.md`, the rounding test's own margin included.
const ERR_REL: f64 = f64::from_bits((1023 - 102) << 52);

/// Returns `sqrt(x^2 + y^2)`, the length of the vector `(x, y)`, correctly
/// rounded, without overflow or underflow in between.
///
/// Replaces [`f64::hypot`](https://doc.rust-lang.org/std/primitive.f64.html#method.hypot):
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
/// The result overflows to `+inf` from `2^1024 (1 - 2^-54)`, and is exact
/// wherever `sqrt(x^2 + y^2)` is an `f64` value (`hypot(3, 4) = 5`); where it
/// is exactly halfway between two, it rounds to even. It is subnormal only
/// when both inputs are.
///
/// # Method
///
/// With both inputs scaled by one power of 2 so that the larger lies in
/// `[1, 2)`, `x^2 + y^2` exactly as a sum of four binary64 numbers, its
/// square root rounded once and corrected by one Newton step in
/// double-double, and the rounding test. Where the test fails (about one
/// input in 2^48, besides the exact and halfway results), the result is
/// decided exactly, by the sign of `x^2 + y^2 - m^2` for the midpoint `m`
/// next to the approximation, in integer arithmetic. When both inputs are
/// below `2^-1022`, the result comes from an integer square root instead. On
/// AArch64 the products use the hardware's fused multiply-add, and on
/// AArch64, x86, x86-64 and WebAssembly with `simd128`, the square root is
/// the hardware's. Both return the same bits as the portable operations, so
/// every path computes the same values.
#[must_use]
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    hw_or_portable!(hypot_hw(x, y), hypot_sqrt_hw(x, y), hypot_const(x, y))
}

/// Returns `sqrt(x^2 + y^2)`, correctly rounded, as a `const fn`.
///
/// The same function as [`hypot`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64 and
/// integer arithmetic, so it can run in a `const` context, and it is what
/// [`hypot`] runs on targets without a hardware square root.
#[must_use]
#[inline]
pub const fn hypot_const(x: f64, y: f64) -> f64 {
    hypot_with!(x, y, sqrt_f64, dd::two_prod)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `hypot(x, y)` with the square root `$sqrt` and the exact product
/// `$two_prod`, so that each path spells the same operations in the same
/// order. Every choice of the two returns the same bits.
macro_rules! hypot_with {
    ($x:expr, $y:expr, $sqrt:path, $two_prod:path) => {{
        let (x, y): (f64, f64) = ($x, $y);
        let ax = x.to_bits() & ABS;
        let ay = y.to_bits() & ABS;
        let (big, small) = if ax >= ay { (ax, ay) } else { (ay, ax) };
        // NaN, an infinity, or both below 2^-1022.
        if big.wrapping_sub(MIN_NORMAL) >= INF - MIN_NORMAL {
            rare(x, y)
        } else {
            match Scaled::of(big, small) {
                None => f64::from_bits(big),
                Some(s) => {
                    let (hi, lo) = fast!(s.u, s.v, $sqrt, $two_prod);
                    let rounded = match f64_if_unambiguous(hi, lo, hi * ERR_REL) {
                        Some(rounded) => rounded,
                        None => decide(&s, hi, lo),
                    };
                    // Exact, or +inf where the result overflows: the scaled
                    // result lies in [1, 4), and the scale is a normal power
                    // of 2.
                    rounded * s.scale
                }
            }
        }
    }};
}

/// `sqrt(u^2 + v^2)` as `(r, t)`, `r = RN(sqrt(s))` for the leading term `s`
/// of the exact sum and `t` its correction, for the scaled `u` in `[1, 2)`
/// and `v` in `[2^-28 u, u]`: within `11.1 * 2^-106 r` of the true value,
/// with the rounding test's own margin; see `docs/functions/f64-hypot.md`.
///
/// `u^2 = p` and `v^2 = q` exactly as pairs, `p.hi + q.hi = s + e` exactly
/// with `p.hi >= q.hi`, and the low parts summed. `s - r^2` is `s - RN(r^2)`
/// exactly (Sterbenz) less the low part of `r^2`, then the low parts of the
/// sum are added, and the result multiplied by `r RN(0.5/s)`, within `4.01`
/// roundings of `1/(2r)`, which keeps the division off the dependency chain.
macro_rules! fast {
    ($u:expr, $v:expr, $sqrt:path, $two_prod:path) => {{
        let (u, v): (f64, f64) = ($u, $v);
        let p: Dd = $two_prod(u, u);
        let q: Dd = $two_prod(v, v);
        let s = dd::fast_two_sum(p.hi, q.hi);
        let lo = s.lo + (p.lo + q.lo);
        // 0.5/s beside the square root, off the dependency chain: r times it
        // stands for 1/(2r).
        let half_inv = 0.5 / s.hi;
        let r = $sqrt(s.hi);
        let square: Dd = $two_prod(r, r);
        let dz = ((s.hi - square.hi) - square.lo) + lo;
        (r, dz * (r * half_inv))
    }};
}

use {fast, hypot_with};

with_hw! {
    /// [`hypot_const`] with the hardware square root and fused multiply-add,
    /// which return the same bits as [`sqrt_f64`] and [`dd::two_prod`].
    #[inline(always)]
    fn hypot_hw(x: f64, y: f64) -> f64 {
        use crate::common::hw::sqrt;
        hypot_with!(x, y, sqrt, two_prod_hw)
    }

    /// `a * b = hi + lo` exactly, by fused multiply-add: the same pair as
    /// [`dd::two_prod`] returns, since both are exact and `hi = RN(a b)`.
    #[inline(always)]
    fn two_prod_hw(a: f64, b: f64) -> Dd {
        use crate::common::hw::fma;
        let hi = a * b;
        Dd { hi, lo: fma(a, b, -hi) }
    }
}

with_sqrt_hw! {
    /// [`hypot_const`] with the hardware square root, which returns the same
    /// bits as [`sqrt_f64`].
    #[inline(always)]
    fn hypot_sqrt_hw(x: f64, y: f64) -> f64 {
        use crate::common::hw::sqrt;
        hypot_with!(x, y, sqrt, dd::two_prod)
    }
}

/// The inputs of the main path, scaled by `1/scale`, a power of 2.
struct Scaled {
    /// `max(|x|, |y|)` scaled into `[1, 2)`: `big 2^-52`.
    u: f64,
    /// `min(|x|, |y|)` scaled alike: `small 2^(-52 - gap)`, at least
    /// `2^-27`.
    v: f64,
    /// The significand of `u` as an integer in `[2^52, 2^53)`.
    big: u64,
    /// The significand of `v` as an integer in `[2^52, 2^53)`, normalized
    /// if `v` was subnormal.
    small: u64,
    /// The difference of the exponents of `u` and `v`, at most
    /// [`GAP_MAX`].
    gap: u64,
    /// The power of 2 that undoes the scaling: `2^e` for `max(|x|, |y|)` in
    /// `[2^e, 2^(e + 1))`, normal.
    scale: f64,
}

impl Scaled {
    /// The scaled inputs for the bits `big >= small` of `|x|` and `|y|`,
    /// `big` normal and finite, or `None` where the result is `big`'s value:
    /// `small` zero or more than [`GAP_MAX`] binades below.
    #[inline(always)]
    const fn of(big: u64, small: u64) -> Option<Self> {
        if small == 0 {
            return None;
        }
        let field = big >> 52;
        // The exponent field of `small`, below 1 for a subnormal, and its
        // significand, normalized.
        let (small_field, small_sig) = if small >= MIN_NORMAL {
            (small >> 52, (small & FRAC) | IMPLICIT)
        } else {
            let shift = small.leading_zeros().wrapping_sub(11);
            ((1_u64).wrapping_sub(shift as u64), small << shift)
        };
        // Wrapping: small_field may be below 1, as a negative difference.
        let gap = field.wrapping_sub(small_field);
        if gap > GAP_MAX {
            return None;
        }
        Some(Self {
            u: f64::from_bits(ONE | (big & FRAC)),
            v: f64::from_bits(ONE.wrapping_sub(gap << 52) | (small_sig & FRAC)),
            big: (big & FRAC) | IMPLICIT,
            small: small_sig,
            gap,
            scale: f64::from_bits(field << 52),
        })
    }
}

/// `hypot(x, y)` where an input is NaN or infinite, or both are below
/// `2^-1022` in magnitude.
#[cold]
#[inline(never)]
const fn rare(x: f64, y: f64) -> f64 {
    let ax = x.to_bits() & ABS;
    let ay = y.to_bits() & ABS;
    if ax == INF || ay == INF {
        return f64::INFINITY;
    }
    if ax > INF {
        return quiet_f64(x);
    }
    if ay > INF {
        return quiet_f64(y);
    }
    // Both are subnormal or zero, so their bits are their values in units of
    // 2^-1074: X, Y < 2^52. The result is sqrt(X^2 + Y^2) in the same units,
    // under 2^52.5, where the f64 values are exactly the integers in those
    // units (subnormal below 2^52, and in the first normal binade, whose
    // spacing is 2^-1074 too, above). So it rounds to the integer nearest
    // sqrt(N), N = X^2 + Y^2: q + 1 where N - q^2 > q for q = isqrt(N),
    // since N is an integer and never equals (q + 1/2)^2 = q^2 + q + 1/4. The
    // integer q is the result's bit pattern.
    let n = (ax as u128)
        .wrapping_mul(ax as u128)
        .wrapping_add((ay as u128).wrapping_mul(ay as u128));
    let q = n.isqrt();
    let rounded = if n.wrapping_sub(q.wrapping_mul(q)) > q {
        q.wrapping_add(1)
    } else {
        q
    };
    #[allow(clippy::cast_possible_truncation, reason = "under 2^53")]
    f64::from_bits(rounded as u64)
}

/// The correctly rounded scaled result where the rounding test on the fast
/// path's `r + t` failed: within a small fraction of a unit of a midpoint
/// between two `f64` values in `[1, 4)`, an exact result's neighbour or a
/// tie.
///
/// The true value lies between `lo = r` (for `t >= 0`) or the `f64` below
/// `r` (for `t < 0`) and the next `f64` up, `hi`, or within the fast path's
/// error of them, where it rounds to the nearer of the two anyway. With
/// `lo = L 2^(e - 52)`, the midpoint is `m = (2L + 1) 2^(e - 53)`, and the
/// sign of `u^2 + v^2 - m^2` says where the true value lies: above `m`,
/// below it, or on it, a tie that rounds to even. In units of `2^-110`,
/// `u^2 = U^2 2^6`, `m^2 = (2L + 1)^2 2^(2e + 4)` (`e >= -1`) and
/// `v^2 = V^2 2^(6 - 2 gap)`, all integers below `2^115` except `v^2`, whose
/// bits below the unit are kept only as a sticky flag: with the integer part
/// `I` of `u^2 + v^2` and a fraction `f` in `[0, 1)`, `I + f` is above
/// `m^2` if `I > m^2`, or if `I = m^2` and `f > 0`, and below if `I < m^2`.
#[cold]
#[inline(never)]
const fn decide(s: &Scaled, r: f64, t: f64) -> f64 {
    let r_bits = r.to_bits();
    let lo = if t < 0.0 {
        r_bits.wrapping_sub(1)
    } else {
        r_bits
    };
    // e = field - 1023 in [-1, 1], so the shift 2e + 4 is 2 field - 2042, in
    // [2, 6].
    let shift = (lo >> 52).wrapping_mul(2).wrapping_sub(2042);
    let mid = (((lo & FRAC) | IMPLICIT) as u128)
        .wrapping_mul(2)
        .wrapping_add(1);
    let m2 = mid.wrapping_mul(mid) << shift;
    let u2 = (s.big as u128).wrapping_mul(s.big as u128) << 6;
    let v2 = (s.small as u128).wrapping_mul(s.small as u128) << 6;
    let below = s.gap.wrapping_mul(2);
    let sum = u2.wrapping_add(v2 >> below);
    let sticky = v2 & (1_u128 << below).wrapping_sub(1) != 0;
    let up = if sum != m2 {
        sum > m2
    } else {
        // On the midpoint exactly unless bits below the unit remain: a tie,
        // to the even neighbour.
        sticky || lo & 1 == 1
    };
    f64::from_bits(if up { lo.wrapping_add(1) } else { lo })
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2 as p2;
    use crate::common::fixed;

    /// `(x, y, hypot(x, y))` as bits, from exact integer arithmetic.
    const KNOWN: [(u64, u64, u64); 27] = [
        (0x4008000000000000, 0x4010000000000000, 0x4014000000000000),
        (0x3ff0000000000000, 0x3ff0000000000000, 0x3ff6a09e667f3bcd),
        (0x4337fffffffffffd, 0x433ffffffffffffc, 0x4343fffffffffffe),
        (0x4337fffffffffff7, 0x433ffffffffffff4, 0x4343fffffffffff8),
        (0x434611a7b9611a6a, 0x43472c234f72c222, 0x434fffffffffffe6),
        (0x3ff0000000000000, 0x3e40000000000000, 0x3ff0000000000000),
        (0x3ff8000000000000, 0x3e40000000000000, 0x3ff8000000000000),
        (0x3ff0000000000000, 0x3e3fffffffffffff, 0x3ff0000000000000),
        (0x3fffffffffffffff, 0x3e40000000000000, 0x3fffffffffffffff),
        (0x0010000000000000, 0x0000000000000001, 0x0010000000000000),
        (0x0010000000000000, 0x000fffffffffffff, 0x0016a09e667f3bcc),
        (0x000fffffffffffff, 0x000fffffffffffff, 0x0016a09e667f3bcb),
        (0x0000000000000003, 0x0000000000000004, 0x0000000000000005),
        (0x7fefffffffffffff, 0x7fefffffffffffff, 0x7ff0000000000000),
        (0x7fefffffffffffff, 0x0000000000000000, 0x7fefffffffffffff),
        (0x7fefffffffffffff, 0x7e40000000000000, 0x7fefffffffffffff),
        (0x7fefffffffffffff, 0x7e48000000000000, 0x7ff0000000000000),
        (0x7fefffffffffffff, 0x7e50000000000000, 0x7ff0000000000000),
        (0x7fe0000000000000, 0x7fe0000000000000, 0x7fe6a09e667f3bcd),
        (0x000e779e1bd4ad3f, 0x0006d568c1f6fbab, 0x0010000000000000),
        (0x433000001cc784cb, 0x433fdd67bceb35f0, 0x4341d400aba3c4da),
        (0x3d26000000000000, 0x3b82c2fc595456a7, 0x3d26000000000001),
        (0x3f187de29ce10f34, 0x3ff0000002d413cd, 0x3ff0000003ffffff),
        (0x000603e52daf0bfd, 0x800a622d0a9a433b, 0x000bffffb1b06483),
        (0x00019deaac345ffa, 0x00092c8727c389b6, 0x000950b9739b5f85),
        (0x800fffffffffffff, 0x0000000000000001, 0x000fffffffffffff),
        (0x00800014d4b1c6b9, 0x808000105ba9bf40, 0x0086a0b8b2683ffd),
    ];

    /// The portable and run-time functions.
    const BOTH: [fn(f64, f64) -> f64; 2] = [hypot, hypot_const];

    #[test]
    fn known_values() {
        for (x, y, want) in KNOWN {
            for (x, y) in [(x, y), (y, x), (x ^ 1 << 63, y)] {
                for f in BOTH {
                    let got = f(f64::from_bits(x), f64::from_bits(y)).to_bits();
                    assert_eq!(
                        got, want,
                        "hypot(0x{x:016x}, 0x{y:016x}): got 0x{got:016x}, want 0x{want:016x}"
                    );
                }
            }
        }
    }

    #[test]
    fn special_values() {
        let nan = f64::from_bits(0x7ff4_0000_0000_0001);
        for f in BOTH {
            for v in [nan, 0.0, -1.0, f64::MAX, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(f(f64::INFINITY, v), f64::INFINITY);
                assert_eq!(f(v, f64::NEG_INFINITY), f64::INFINITY);
            }
            assert_eq!(f(nan, 1.0).to_bits(), 0x7ffc_0000_0000_0001);
            assert_eq!(f(-1.0, nan).to_bits(), 0x7ffc_0000_0000_0001);
            let neg = f64::from_bits(0xfff8_0000_0000_0002);
            assert_eq!(f(neg, nan).to_bits(), neg.to_bits());
            assert_eq!(f(0.0, -0.0).to_bits(), 0);
            assert_eq!(f(-0.0, -0.0).to_bits(), 0);
            assert_eq!(f(-3.0, 0.0), 3.0);
            assert_eq!(f(f64::MAX, f64::MAX), f64::INFINITY);
            assert_eq!(f(-f64::MAX, 0.0), f64::MAX);
            assert_eq!(f(f64::from_bits(1), -0.0), f64::from_bits(1));
        }
    }

    /// Every Pythagorean triple from Euclid's formula with `m < 64`, times
    /// some odd factors and powers of 2: each result is exact or a tie,
    /// checked against the exact hypotenuse rounded to `f64` once.
    #[test]
    fn small_triples() {
        let m_end = if cfg!(miri) { 8 } else { 64 };
        let mut count = 0_u32;
        for m in 2_u64..m_end {
            for n in 1..m {
                let (a, b, c) = (m * m - n * n, 2 * m * n, m * m + n * n);
                // Small odd factors, and the largest ones, whose hypotenuses
                // have 54 bits: ties where they are odd.
                let k_max = ((1_u128 << 54) / u128::from(c) - 1) as u64 | 1;
                let large = (0..8)
                    .map(|j| k_max.saturating_sub(2 * j))
                    .filter(|&k| k > 15);
                for k in (1..16).step_by(2).chain(large) {
                    let (ka, kb, kc) = (
                        u128::from(k) * u128::from(a),
                        u128::from(k) * u128::from(b),
                        u128::from(k) * u128::from(c),
                    );
                    if ka >= 1 << 53 || kb >= 1 << 53 || kc >= 1 << 54 {
                        continue;
                    }
                    let want = round_integer(kc);
                    for shift in [-1074, -1060, -1022, -1000, 0, 60, 960] {
                        let (Some(x), Some(y), Some(h)) = (
                            scaled(ka, 0, shift),
                            scaled(kb, 0, shift),
                            scaled(want.0, want.1, shift),
                        ) else {
                            continue;
                        };
                        for f in BOTH {
                            let got = f(x, -y).to_bits();
                            assert_eq!(got, h.to_bits(), "hypot({x:e}, {y:e}): got 0x{got:016x}");
                        }
                        count += 1;
                    }
                }
            }
        }
        assert!(cfg!(miri) || count > 10_000, "{count}");
    }

    /// `c` rounded to 53 significant bits, ties to even, as `(C, e)` with
    /// `c ≈ C 2^e`.
    fn round_integer(c: u128) -> (u128, i32) {
        let bits = 128 - c.leading_zeros() as i32;
        if bits <= 53 {
            return (c, 0);
        }
        let drop = (bits - 53) as u32;
        let (q, rem) = (c >> drop, c & ((1 << drop) - 1));
        let half = 1 << (drop - 1);
        let q = if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        };
        if q == 1 << 53 {
            (q >> 1, drop as i32 + 1)
        } else {
            (q, drop as i32)
        }
    }

    /// `v 2^(e + shift)` if it is an `f64` exactly, normal or subnormal.
    fn scaled(v: u128, e: i32, shift: i32) -> Option<f64> {
        let k = e + shift;
        let bits = 128 - v.leading_zeros() as i32;
        let low = v.trailing_zeros() as i32 + k;
        (v != 0 && bits <= 53 && low >= -1074 && bits + k <= 1024).then(|| {
            // Two exact steps, each by a representable power of 2.
            let half = k / 2;
            (v as f64) * p2(half) * p2(k - half)
        })
    }

    /// Random scaled pairs `(u, v)` of the main path, with gaps up to
    /// [`GAP_MAX`].
    fn scaled_inputs(count: u64) -> impl Iterator<Item = Scaled> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        (0..count).filter_map(move |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let a = state;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let b = state;
            let big = ONE | (a & FRAC);
            let gap = (b >> 58) % (GAP_MAX + 1);
            let small = ((1023 - gap) << 52) | (b & FRAC);
            let small = small.min(big);
            Scaled::of(big, small)
        })
    }

    /// `|sqrt(u^2 + v^2) - (r + t)|` relative to `r`, measured in 382-bit
    /// fixed point as `|S - h^2|/(2 h^2)`, with `h = r + t` and `t` cut below
    /// `2^-250`.
    fn relative_error(s: &Scaled, r: f64, t: f64) -> f64 {
        const N: usize = 6;
        // u^2/4 + v^2/4 and (h/2)^2, all in [0, 4).
        let half = |x: f64| fixed::from_f64::<N>(x, 1);
        let sum = fixed::add(
            &fixed::mul(&half(s.u), &half(s.u)),
            &fixed::mul(&half(s.v), &half(s.v)),
        );
        let t = if t.abs() < p2(-250) { 0.0 } else { t };
        let h = if t >= 0.0 {
            fixed::add(&half(r), &half(t))
        } else {
            fixed::sub(&half(r), &half(-t))
        };
        let square = fixed::mul(&h, &h);
        let diff = if fixed::less(&sum, &square) {
            fixed::sub(&square, &sum)
        } else {
            fixed::sub(&sum, &square)
        };
        // diff in units of 2^-380 at the top limb's scale: as an f64,
        // relative to h^2/4, halved.
        let top = |a: &[u64; N]| {
            a.iter()
                .rev()
                .fold(0.0, |acc, &limb| acc * p2(64) + limb as f64)
                * p2(-380)
        };
        top(&diff) / top(&square) / 2.0
    }

    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 1 << 14 };
        let mut worst = 0.0_f64;
        for s in scaled_inputs(count) {
            let (r, t) = fast!(s.u, s.v, sqrt_f64, dd::two_prod);
            let ratio = relative_error(&s, r, t) / ERR_REL;
            worst = worst.max(ratio);
        }
        assert!(worst < 0.5, "{worst}");
        assert!(cfg!(miri) || worst > 0.05, "{worst}");
    }

    /// The fast path decides every random input: the bound is tight enough
    /// that failures, about one in 2^48 at random, never occur here.
    #[test]
    fn fast_path_decides() {
        let total = if cfg!(miri) { 64 } else { 1 << 16 };
        let mut count = 0;
        for s in scaled_inputs(total) {
            let (r, t) = fast!(s.u, s.v, sqrt_f64, dd::two_prod);
            assert!(
                f64_if_unambiguous(r, t, r * ERR_REL).is_some(),
                "u = {:e}, v = {:e}",
                s.u,
                s.v
            );
            count += 1;
        }
        assert!(count > total * 15 / 16, "{count}");
    }

    /// Where the fast path decides, the exact decision agrees with it.
    #[test]
    fn decision_agrees_with_fast_path() {
        let count = if cfg!(miri) { 64 } else { 1 << 14 };
        for s in scaled_inputs(count) {
            let (r, t) = fast!(s.u, s.v, sqrt_f64, dd::two_prod);
            let fast = f64_if_unambiguous(r, t, r * ERR_REL).unwrap();
            assert_eq!(decide(&s, r, t), fast, "u = {:e}, v = {:e}", s.u, s.v);
        }
    }

    #[test]
    fn subnormal_pairs() {
        for f in BOTH {
            assert_eq!(f(f64::from_bits(3), f64::from_bits(4)).to_bits(), 5);
            assert_eq!(f(f64::from_bits(1), f64::from_bits(1)).to_bits(), 1);
            assert_eq!(f(f64::from_bits(1), f64::from_bits(2)).to_bits(), 2);
            let big = FRAC;
            // sqrt(2) (2^52 - 1) = 6369051672525771.15...
            assert_eq!(
                f(f64::from_bits(big), -f64::from_bits(big)).to_bits(),
                6_369_051_672_525_771
            );
        }
    }

    #[test]
    fn is_const() {
        const H: f64 = hypot_const(3.0, 4.0);
        assert_eq!(H, 5.0);
    }
}
