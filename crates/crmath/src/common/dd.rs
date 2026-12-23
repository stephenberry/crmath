//! Error-free transformations and double-double arithmetic, built only from
//! IEEE binary64 `+`, `-` and `*`, so the results are the same on every target
//! with or without hardware FMA.
//!
//! A double-double `(hi, lo)` represents `hi + lo` with `|lo| <= ulp(hi) / 2`.
//! The operations below have relative errors of a few units of 2^-104 or less;
//! each states its own bound and the ranges where it holds. They assume no
//! overflow, and no underflow in the error terms: every operand and partial
//! product stays within roughly `[2^-960, 2^960]` in magnitude, or is zero.
//!
//! References: T. J. Dekker, "A floating-point technique for extending the
//! available precision", 1971; D. E. Knuth, TAOCP vol. 2, §4.2.2; and
//! M. Joldes, J.-M. Muller, V. Popescu, "Tight and rigorous error bounds for
//! basic building blocks of double-word arithmetic", 2017.

/// A value `hi + lo` with `|lo| <= ulp(hi) / 2`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dd {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

impl Dd {
    /// The exact value `x`.
    pub(crate) const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    /// A table entry `(hi, lo)`, already normalized by its generator.
    pub(crate) const fn from_pair(pair: (f64, f64)) -> Self {
        Self {
            hi: pair.0,
            lo: pair.1,
        }
    }

    /// `self * 2^k` for an exact power of two `scale = 2^k`. Exact, as long
    /// as neither part leaves the normal range.
    pub(crate) const fn scale(self, scale: f64) -> Self {
        Self {
            hi: self.hi * scale,
            lo: self.lo * scale,
        }
    }
}

/// `s + e = a + b` exactly, with `s = RN(a + b)`, for any finite `a` and `b`
/// (Knuth's TwoSum, 6 operations).
pub(crate) const fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    Dd { hi: s, lo: e }
}

/// `s + e = a + b` exactly, with `s = RN(a + b)`, when `a == 0` or the
/// exponent of `a` is at least that of `b` (Dekker's FastTwoSum).
pub(crate) const fn fast_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let e = b - (s - a);
    Dd { hi: s, lo: e }
}

/// Veltkamp's splitting constant, `2^27 + 1`.
const SPLITTER: f64 = 134_217_729.0;

/// `a = hi + lo` exactly, where `hi` and `lo` each fit in 26 bits (Veltkamp).
/// Requires `|a| < 2^995` so that `SPLITTER * a` cannot overflow.
const fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

/// `p + e = a * b` exactly, with `p = RN(a * b)` (Dekker's TwoProduct, without
/// FMA). Requires `|a|, |b| < 2^995` and, for exactness of `e`, that the
/// exponents of `a` and `b` sum to at least `-1022 + 53`.
pub(crate) const fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    Dd { hi: p, lo: e }
}

/// `a + b`, relative error at most `3 * 2^-106` (accurate double-word sum,
/// Joldes–Muller–Popescu Algorithm 6).
pub(crate) const fn add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.hi, b.hi);
    let t = two_sum(a.lo, b.lo);
    let c = fast_two_sum(s.hi, s.lo + t.hi);
    fast_two_sum(c.hi, c.lo + t.lo)
}

/// `a + b`, relative error at most `2 * 2^-106` (JMP Algorithm 4).
pub(crate) const fn add_f64(a: Dd, b: f64) -> Dd {
    let s = two_sum(a.hi, b);
    fast_two_sum(s.hi, s.lo + a.lo)
}

/// `a * b`, relative error at most `2 * 2^-106` (JMP Algorithm 9, with the
/// low-order product taken by TwoProduct instead of FMA).
pub(crate) const fn mul_f64(a: Dd, b: f64) -> Dd {
    let p = two_prod(a.hi, b);
    fast_two_sum(p.hi, p.lo + a.lo * b)
}

/// `a * b`, relative error at most `7 * 2^-106` (JMP Algorithm 12, with
/// TwoProduct instead of FMA).
pub(crate) const fn mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.hi, b.hi);
    let cross = a.hi * b.lo + a.lo * b.hi;
    fast_two_sum(p.hi, p.lo + cross)
}

/// `a / b`, relative error at most `14 * 2^-106` (JMP Algorithm 17, with
/// [`mul_f64`] for the product `b * th`). Requires `b != 0`.
///
/// With `u = 2^-53` and `q = a / b`: `th = RN(a.hi / b.hi)` is within `3u`
/// of `q`, so `a.hi - r.hi` is exact (Sterbenz) and the residual
/// `rho = a - b th` is at most `3u |a|`. Computing it costs `2u^2 |a|` in the
/// product, `2u^2 |a|` in `a.lo - r.lo` and `3u^2 |a|` in the sum; dividing by
/// `b.hi` instead of `b` costs `3u^2 |q|`, and the last rounding `3u^2 |q|`.
/// `th + tl` is then exact.
pub(crate) const fn div(a: Dd, b: Dd) -> Dd {
    let th = a.hi / b.hi;
    let r = mul_f64(b, th);
    let delta = (a.hi - r.hi) + (a.lo - r.lo);
    fast_two_sum(th, delta / b.hi)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// Iterations per randomized test; Miri runs a small fraction of them.
    const ITERATIONS: usize = if cfg!(miri) { 500 } else { 200_000 };

    /// A tiny deterministic generator, so the tests need no dependency.
    struct Lcg(u64);

    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // A double in [1, 2) with random exponent offset in [-30, 30].
            let mant = self.0 >> 12;
            let exp = ((self.0 >> 4) % 61) as i64 - 30;
            let sign = if self.0 & 1 == 0 { 1.0 } else { -1.0 };
            sign * f64::from_bits(((1023 + exp) as u64) << 52 | mant)
        }
    }

    /// Checks `hi + lo == a op b` exactly by recombining in u128 integer
    /// arithmetic on a common scale. Valid for the moderate exponents used.
    fn exact_value(x: f64) -> (i128, i32) {
        if x == 0.0 {
            return (0, 0);
        }
        let bits = x.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i32 - 1075;
        let m = ((bits & ((1 << 52) - 1)) | (1 << 52)) as i128;
        (if x < 0.0 { -m } else { m }, e)
    }

    /// Whether the exact sums of `lhs` and `rhs` are equal, compared as
    /// integers on the smallest exponent among all the terms.
    fn sums_equal(lhs: &[f64], rhs: &[f64]) -> bool {
        let base = lhs
            .iter()
            .chain(rhs)
            .filter(|t| **t != 0.0)
            .map(|t| exact_value(*t).1)
            .min()
            .unwrap_or(0);
        let sum = |terms: &[f64]| -> i128 {
            terms
                .iter()
                .map(|t| {
                    let (m, e) = exact_value(*t);
                    m << (e - base)
                })
                .sum()
        };
        sum(lhs) == sum(rhs)
    }

    #[test]
    fn two_sum_and_two_prod_are_exact() {
        let mut rng = Lcg(1);
        for _ in 0..ITERATIONS {
            let a = rng.next_f64();
            let b = rng.next_f64();
            let s = two_sum(a, b);
            assert_eq!(s.hi, a + b);
            assert!(sums_equal(&[s.hi, s.lo], &[a, b]), "{a:e} + {b:e}");

            let p = two_prod(a, b);
            assert_eq!(p.hi, a * b);
            // a*b exactly: 106-bit integer product on the summed exponent.
            let (ma, ea) = exact_value(a);
            let (mb, eb) = exact_value(b);
            let base = exact_value(p.lo).1.min(exact_value(p.hi).1).min(ea + eb);
            let scaled = |t: f64| {
                let (m, e) = exact_value(t);
                if t == 0.0 { 0 } else { m << (e - base) }
            };
            let lhs = scaled(p.hi) + scaled(p.lo);
            let rhs = (ma * mb) << (ea + eb - base);
            assert_eq!(lhs, rhs, "{a:e} * {b:e}");
        }
    }

    #[test]
    fn fast_two_sum_is_exact_when_ordered() {
        let mut rng = Lcg(2);
        for _ in 0..ITERATIONS {
            let (a, b) = (rng.next_f64(), rng.next_f64());
            let (a, b) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
            let s = fast_two_sum(a, b);
            assert!(sums_equal(&[s.hi, s.lo], &[a, b]), "{a:e} + {b:e}");
        }
    }

    /// `add` keeps both low parts and the errors of both sums: each sum here
    /// is exact as a double-double.
    #[test]
    fn add_sums_both_low_parts() {
        let p = exact_pow2;
        let a = Dd {
            hi: 1.0,
            lo: p(-60),
        };
        let b = Dd {
            hi: p(-30),
            lo: p(-90),
        };
        for s in [add(a, b), add(b, a)] {
            assert_eq!(s.hi, 1.0 + p(-30));
            assert_eq!(s.lo, p(-60) + p(-90));
        }
        let s = add(
            a,
            Dd {
                hi: -1.0,
                lo: -p(-90),
            },
        );
        assert_eq!((s.hi, s.lo), (p(-60) - p(-90), 0.0));
        // The high parts' error cancels the first low part, leaving the
        // second low part's own rounding error, 2^-140, as the low part.
        let s = add(
            a,
            Dd {
                hi: -p(-60),
                lo: p(-140),
            },
        );
        assert_eq!((s.hi, s.lo), (1.0, p(-140)));
    }

    /// `div` inverts `mul`: `a - (a / b) * b` is within the two operations'
    /// error bounds (and the measuring subtraction's) of zero. A sanity check;
    /// the bound itself is the proof in `div`'s comment.
    #[test]
    fn div_inverts_mul() {
        let mut rng = Lcg(3);
        let dd = |rng: &mut Lcg| {
            let hi = rng.next_f64();
            let lo = hi * rng.next_f64().abs().fract() * f64::EPSILON / 4.0;
            fast_two_sum(hi, lo)
        };
        for _ in 0..ITERATIONS {
            let (a, b) = (dd(&mut rng), dd(&mut rng));
            let q = div(a, b);
            let back = mul(q, b);
            let diff = add(
                a,
                Dd {
                    hi: -back.hi,
                    lo: -back.lo,
                },
            );
            assert!(
                diff.hi.abs() <= a.hi.abs() * exact_pow2(-98),
                "{a:?} / {b:?}"
            );
        }
    }
}
