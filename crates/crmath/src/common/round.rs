//! Rounding an approximation to the target format: the rounding test that ends
//! a fast path, and the final rounding of an accurate double-double result.

use super::dd::Dd;

/// `2^103`: half the spacing of `f32` values just below `f32::MAX`.
const F32_MAX_HALF_ULP: f64 = f64::from_bits(0x4660_0000_0000_0000);

/// The exact midpoint of two adjacent `f32` values, as an `f64`.
///
/// The sum of two adjacent `f32` values has at most 26 significant bits, so it
/// and its half are exact in binary64. When one of them is infinite, the
/// "midpoint" is the rounding boundary `±(f32::MAX + 2^103)`, beyond which
/// values round to infinity; when both are, it is that infinity.
const fn f32_midpoint(a: f32, b: f32) -> f64 {
    if a.is_infinite() && b.is_infinite() {
        a as f64
    } else if a.is_infinite() {
        b as f64
            + if a > 0.0 {
                F32_MAX_HALF_ULP
            } else {
                -F32_MAX_HALF_ULP
            }
    } else if b.is_infinite() {
        a as f64
            + if b > 0.0 {
                F32_MAX_HALF_ULP
            } else {
                -F32_MAX_HALF_ULP
            }
    } else {
        (a as f64 + b as f64) * 0.5
    }
}

/// The rounding test: the `f32` nearest to every real within `err` of `y`, or
/// `None` if they do not all round to the same `f32`.
///
/// Requires `|true - y| <= err` for the true value `true` (not a midpoint of
/// two `f32` values), and `y` finite. Rounding `y ± err` to binary64 cannot
/// make the test pass wrongly: the midpoints it compares against are binary64
/// numbers and rounding is monotonic, so `RN(y - err) > m` implies
/// `y - err > m`. The comparisons are strict, so an interval that touches a
/// midpoint fails the test.
///
/// This general form handles every `y`, including subnormal and overflowing
/// results. Where the result is known to be a normal `f32`, the much cheaper
/// [`f32_if_unambiguous_normal`] applies.
#[inline]
pub(crate) const fn f32_if_unambiguous(y: f64, err: f64) -> Option<f32> {
    let r = y as f32;
    let below = f32_midpoint(r.next_down(), r);
    let above = f32_midpoint(r, r.next_up());
    if y - err > below && y + err < above {
        Some(r)
    } else {
        None
    }
}

/// The rounding test on the bits of `y`, for results in the normal `f32`
/// range: the `f32` nearest to every real within relative error
/// `2^-REL_ERR_LOG2` of `y`, or `None` if they do not all round to the same
/// `f32`.
///
/// Requires `2^-126 <= |y| < 2^128`, `|true - y| <= 2^-REL_ERR_LOG2 * |y|`
/// for the true value `true` (never a midpoint of two `f32` values), and
/// `REL_ERR_LOG2` in `28..=52`.
///
/// Proof. Let `2^E <= |y| < 2^(E+1)` and `u = 2^(E-52)`, the binary64 spacing
/// there. Then `|true - y| < 2^-REL_ERR_LOG2 * 2^(E+1) = T u` with
/// `T = 2^(53 - REL_ERR_LOG2)`. In the binade, `f32` values are the multiples
/// of `2^29 u` (also for `E = -126`, and for `E = 127` where the top one is
/// the overflow boundary `2^128`), so the midpoints are where the low 29 bits
/// `L` of `y`'s significand equal `2^28`, and `y` lies `|L - 2^28|` units `u`
/// from the nearest one in its binade. The nearest midpoint in a neighbouring
/// binade is at least `2^27 u` away, more than `T u`. So if
/// `|L - 2^28| > T`, no midpoint lies within `T u` of `y`, the true value
/// rounds like `y`, and `y as f32` is the answer. (Below `2^-126` the
/// subnormal spacing equals the spacing just above, so crossing down into it
/// changes nothing.)
///
/// The test is `(L - (2^28 - T)) mod 2^29 > 2 T`: one subtraction, a mask and
/// a comparison, the same for either sign of `y`.
#[inline(always)]
pub(crate) const fn f32_if_unambiguous_normal<const REL_ERR_LOG2: u32>(y: f64) -> Option<f32> {
    const MASK: u64 = (1 << 29) - 1;
    const HALF: u64 = 1 << 28;
    // Checked at compile time for each instantiation, so the arithmetic below
    // cannot overflow.
    let (lo, width) = const {
        assert!(28 <= REL_ERR_LOG2 && REL_ERR_LOG2 <= 52);
        let t = 1_u64 << (53 - REL_ERR_LOG2);
        (HALF - t, 2 * t)
    };
    if y.to_bits().wrapping_sub(lo) & MASK > width {
        Some(y as f32)
    } else {
        None
    }
}

/// The rounding test for a `y` of either sign within `2^-REL_ERR_LOG2`
/// relative of the true value, with `2^-900 <= |y| <= 2^1000` (so that
/// `|y| 2^-REL_ERR_LOG2` is exact): the bit test in the normal range, and the
/// general test, which handles results that are subnormal, round to zero or
/// overflow, outside it.
#[inline(always)]
pub(crate) const fn f32_if_tested<const REL_ERR_LOG2: u32>(y: f64) -> Option<f32> {
    // 2^-126 and 2^128.
    const LOW: f64 = 1.175_494_350_822_287_5e-38;
    const HIGH: f64 = 3.402_823_669_209_385e38;
    let magnitude = y.abs();
    if LOW <= magnitude && magnitude < HIGH {
        f32_if_unambiguous_normal::<REL_ERR_LOG2>(y)
    } else {
        // 2^-REL_ERR_LOG2, for REL_ERR_LOG2 <= 52 as the normal test requires.
        let rel = f64::from_bits(1023_u64.wrapping_sub(REL_ERR_LOG2 as u64) << 52);
        f32_if_unambiguous(y, magnitude * rel)
    }
}

/// The `f32` nearest to `x.hi + x.lo`, ties to even, for a normalized
/// double-double (`|x.lo| <= ulp(x.hi) / 2`).
///
/// `x.hi as f32` is already the answer unless `x.hi` lies exactly on a
/// midpoint between two `f32` values, where `x.lo` decides. It cannot be
/// otherwise: a midpoint `m != x.hi` has at most 26 significant bits and so is
/// a binary64 number, at least one binary64 spacing from `x.hi`, and `x.lo`
/// spans at most half of that, so `x.hi + x.lo` cannot cross `m`.
pub(crate) const fn f32_nearest(x: Dd) -> f32 {
    let r = x.hi as f32;
    let rd = r as f64;
    if x.lo == 0.0 || x.hi == rd {
        return r;
    }
    let up = x.hi > rd;
    let other = if up { r.next_up() } else { r.next_down() };
    if x.hi != f32_midpoint(r, other) {
        return r;
    }
    // A tie on `hi` alone, which `as` broke to even; `lo` moves the value off
    // the midpoint, toward `other` if it points the same way.
    if (x.lo > 0.0) == up { other } else { r }
}

/// The rounding test for a binary64 result `hi + lo`: `RN(hi + lo)` if every
/// real within `err` of it rounds to the same `f64`, or `None`.
///
/// Requires `hi`, `lo` and `err >= 0` finite, with `hi + lo ± 2 err` far from
/// overflow, and
///
/// `|v - (hi + lo)| + 2^-53 (|lo| + err) <= err`
///
/// for the true value `v`, which must not be a midpoint between two `f64`
/// values. With `|lo|` and `err` at most `2^-52 |hi|`, the second term is at
/// most `2^-104 |hi|`.
///
/// Proof. `lo - err` and `lo + err` are rounded once each, by at most
/// `2^-53 (|lo| + err)`, so the computed `l1 = RN(lo - err)` and
/// `l2 = RN(lo + err)` satisfy `hi + l1 <= v <= hi + l2` as real numbers.
/// Rounding to nearest is monotonic, so `RN(hi + l1) <= RN(v) <= RN(hi + l2)`,
/// and the two outer values are what the additions compute. If they are
/// equal, so is `RN(v)`.
#[inline(always)]
pub(crate) const fn f64_if_unambiguous(hi: f64, lo: f64, err: f64) -> Option<f64> {
    let below = hi + (lo - err);
    let above = hi + (lo + err);
    if below == above { Some(below) } else { None }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;

    use crate::common::exact_pow2 as p2;

    #[test]
    fn neighbours_cross_zero_and_infinity() {
        assert_eq!(0.0_f32.next_up().to_bits(), 1);
        assert_eq!((-0.0_f32).next_up().to_bits(), 1);
        assert_eq!(0.0_f32.next_down().to_bits(), 0x8000_0001);
        assert_eq!((-f32::from_bits(1)).next_up().to_bits(), 0x8000_0000);
        assert_eq!(f32::MAX.next_up(), f32::INFINITY);
        assert_eq!(f32::INFINITY.next_down(), f32::MAX);
        assert_eq!(f32::INFINITY.next_up(), f32::INFINITY);
        assert_eq!(f32::NEG_INFINITY.next_down(), f32::NEG_INFINITY);
        assert_eq!(
            f32_midpoint(f32::MAX, f32::INFINITY),
            f32::MAX as f64 + p2(103)
        );
        assert_eq!(f32_midpoint(0.0, f32::from_bits(1)), p2(-150));
    }

    #[test]
    fn rounding_test_rejects_intervals_touching_a_midpoint() {
        let one_plus = 1.0 + p2(-24); // midpoint of 1 and 1 + 2^-23
        assert_eq!(f32_if_unambiguous(1.0, 1e-12), Some(1.0));
        assert_eq!(f32_if_unambiguous(one_plus - p2(-40), p2(-40)), None);
        assert_eq!(f32_if_unambiguous(one_plus - p2(-40), p2(-41)), Some(1.0));
        assert_eq!(
            f32_if_unambiguous(f32::MAX as f64 * 2.0, 1.0),
            Some(f32::INFINITY)
        );
        assert_eq!(f32_if_unambiguous(p2(-151), p2(-160)), Some(0.0));
        assert_eq!(f32_if_unambiguous(p2(-150), p2(-160)), None);
    }

    #[test]
    fn f64_rounding_test_rejects_intervals_touching_a_midpoint() {
        // 1 + lo with lo just below or above 2^-53, the midpoint of 1 and
        // 1 + 2^-52.
        let below = p2(-53) - p2(-80);
        let above = p2(-53) + p2(-80);
        assert_eq!(f64_if_unambiguous(1.0, below, p2(-81)), Some(1.0));
        // Within 2^-79, the interval contains the midpoint.
        assert_eq!(f64_if_unambiguous(1.0, below, p2(-79)), None);
        assert_eq!(f64_if_unambiguous(1.0, above, p2(-81)), Some(1.0 + p2(-52)));
        assert_eq!(f64_if_unambiguous(1.0, above, p2(-79)), None);
        assert_eq!(
            f64_if_unambiguous(-1.0, -above, p2(-81)),
            Some(-1.0 - p2(-52))
        );
        assert_eq!(f64_if_unambiguous(1.5, p2(-60), p2(-70)), Some(1.5));
        assert_eq!(f64_if_unambiguous(1.5, 0.0, 0.0), Some(1.5));
    }

    #[test]
    fn midpoints_with_infinity_are_symmetric() {
        let edge = f32::MAX as f64 + p2(103);
        assert_eq!(f32_midpoint(f32::INFINITY, f32::MAX), edge);
        assert_eq!(f32_midpoint(-f32::MAX, f32::NEG_INFINITY), -edge);
        assert_eq!(f32_midpoint(f32::NEG_INFINITY, -f32::MAX), -edge);
        assert_eq!(f32_midpoint(f32::INFINITY, f32::INFINITY), f64::INFINITY);
    }

    #[test]
    fn rounding_test_rejects_intervals_touching_the_lower_midpoint() {
        let one_plus = 1.0 + p2(-24); // midpoint of 1 and 1 + 2^-23
        let up = (1.0 + p2(-23)) as f32;
        assert_eq!(f32_if_unambiguous(one_plus + p2(-40), p2(-40)), None);
        assert_eq!(f32_if_unambiguous(one_plus + p2(-40), p2(-41)), Some(up));
        assert_eq!(f32_if_unambiguous(-one_plus - p2(-40), p2(-40)), None);
        assert_eq!(f32_if_unambiguous(-one_plus - p2(-40), p2(-41)), Some(-up));
    }

    /// `f32_if_tested` takes the bit test in the normal range and the general
    /// test outside it, and whatever it returns is the rounding of every value
    /// within the stated relative error.
    #[test]
    fn tested_rounding_by_range() {
        const R: u32 = 47;
        let rel = p2(-(R as i32));
        let expected = |y: f64| {
            let m = y.abs();
            if p2(-126) <= m && m < p2(128) {
                f32_if_unambiguous_normal::<R>(y)
            } else {
                f32_if_unambiguous(y, m * rel)
            }
        };
        let edge = f32::MAX as f64 + p2(103);
        // Midpoints (and exact values) in each range: subnormal, the smallest
        // normal binade, around 1, just below and at the overflow boundary.
        let centres = [
            3.0 * p2(-150),
            5.0 * p2(-151),
            p2(-149),
            (1.0 + p2(-24)) * p2(-126),
            p2(-126),
            1.0 + p2(-24),
            1.0,
            edge - p2(104),
            edge,
            p2(128) * 1.5,
        ];
        let mut accepted = 0;
        for c in centres {
            for ulps in -200_i64..=200 {
                for y in [c, -c] {
                    let y = f64::from_bits(y.to_bits().wrapping_add(ulps as u64));
                    let got = f32_if_tested::<R>(y);
                    assert_eq!(got, expected(y), "{y:e}");
                    if let Some(r) = got {
                        accepted += 1;
                        let e = y.abs() * rel;
                        assert_eq!((y - e) as f32, r, "{y:e}");
                        assert_eq!((y + e) as f32, r, "{y:e}");
                    }
                }
            }
        }
        assert!(accepted > 1000);
        // Inside the subnormal range: accepted well inside a cell, rejected
        // within the error of a midpoint.
        assert_eq!(f32_if_tested::<R>(5.0 * p2(-151)), Some(f32::from_bits(1)));
        assert_eq!(f32_if_tested::<R>(3.0 * p2(-150) + p2(-197)), None);
    }

    #[test]
    fn bit_test_accepts_exactly_beyond_the_threshold() {
        // With 2^-47 relative error the threshold is 2^6 = 64 binary64 ulps.
        let mid = 1.0 + p2(-24);
        let at = |ulps: i64| f64::from_bits(mid.to_bits().wrapping_add(ulps as u64));
        let test = f32_if_unambiguous_normal::<47>;
        assert_eq!(test(mid), None);
        assert_eq!(test(at(64)), None);
        assert_eq!(test(at(-64)), None);
        assert_eq!(test(at(65)), Some(1.0 + p2(-23) as f32));
        assert_eq!(test(at(-65)), Some(1.0));
        assert_eq!(test(-at(65)), Some(-(1.0 + p2(-23)) as f32));
        assert_eq!(test(-at(-64)), None);
        // An exact f32 value, and the overflow boundary.
        assert_eq!(test(3.0), Some(3.0));
        let edge = f32::MAX as f64 + p2(103);
        assert_eq!(test(edge), None);
        assert_eq!(
            test(f64::from_bits(edge.to_bits() + 65)),
            Some(f32::INFINITY)
        );
        assert_eq!(test(f64::from_bits(edge.to_bits() - 65)), Some(f32::MAX));
    }

    #[test]
    fn double_double_ties_are_broken_by_the_low_part() {
        let mid = 1.0 + p2(-24);
        let tiny = p2(-80);
        let up = 1.0 + p2(-23);
        assert_eq!(f32_nearest(Dd { hi: mid, lo: 0.0 }), 1.0);
        assert_eq!(f32_nearest(Dd { hi: mid, lo: tiny }), up as f32);
        assert_eq!(f32_nearest(Dd { hi: mid, lo: -tiny }), 1.0);
        // An odd lower neighbour: the tie goes up, and lo can pull it down.
        let odd = 1.0 + p2(-23);
        let mid_odd = odd + p2(-24);
        assert_eq!(
            f32_nearest(Dd {
                hi: mid_odd,
                lo: 0.0
            }),
            (odd + p2(-24) * 2.0) as f32
        );
        assert_eq!(
            f32_nearest(Dd {
                hi: mid_odd,
                lo: -tiny
            }),
            odd as f32
        );
        // Subnormal and overflow boundaries.
        let half_min = p2(-150);
        assert_eq!(
            f32_nearest(Dd {
                hi: half_min,
                lo: 0.0
            }),
            0.0
        );
        assert_eq!(
            f32_nearest(Dd {
                hi: half_min,
                lo: p2(-220)
            })
            .to_bits(),
            1
        );
        let edge = f32::MAX as f64 + p2(103);
        assert_eq!(f32_nearest(Dd { hi: edge, lo: 0.0 }), f32::INFINITY);
        assert_eq!(
            f32_nearest(Dd {
                hi: edge,
                lo: -1e10
            }),
            f32::MAX
        );
        assert_eq!(
            f32_nearest(Dd {
                hi: -edge,
                lo: 1e10
            }),
            -f32::MAX
        );
    }
}
