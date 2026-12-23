//! Digests of the two-argument `f64` functions.
//!
//! 2^128 inputs cannot be hashed, so the digest covers a fixed corpus, the
//! function's [`Corpus`]: its edge pairs, then [`F64_BINARY_RANDOM_ALL`] of its
//! pseudo-random pairs, then the function's hard cases. `crmath-verify` checks
//! the same pairs against MPFR, so every pair a digest covers is verified.

use crate::{FNV_OFFSET, fnv1a, mix};

/// The pairs a two-argument `f64` function's digest covers, which
/// `crmath-verify random` and `edges` check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corpus {
    /// For functions of a ratio or of two lengths, `atan2` and `hypot`:
    /// [`f64_binary_edge_pairs`] and [`f64_binary_random_pair`], with their
    /// exponent gaps spread.
    Binary,
    /// For `pow`: [`f64_pow_edge_pairs`] and [`f64_pow_random_pair`], whose
    /// exponents keep most results near the `f64` range.
    Pow,
    /// For `powi`, called with `y` an integer in the `i32` range:
    /// [`f64_powi_edge_pairs`] and [`f64_powi_random_pair`].
    Powi,
}

impl Corpus {
    /// The pseudo-random pair `i`, as bits.
    pub fn random_pair(self, i: u64) -> (u64, u64) {
        match self {
            Self::Binary => f64_binary_random_pair(i),
            Self::Pow => f64_pow_random_pair(i),
            Self::Powi => f64_powi_random_pair(i),
        }
    }

    /// Every edge pair, as bits.
    pub fn edge_pairs(self) -> Box<dyn Iterator<Item = (u64, u64)>> {
        match self {
            Self::Binary => Box::new(f64_binary_edge_pairs()),
            Self::Pow => Box::new(f64_pow_edge_pairs()),
            Self::Powi => Box::new(f64_powi_edge_pairs()),
        }
    }

    /// The edge pairs of the sampled digest.
    fn sample_edge_pairs(self) -> Box<dyn Iterator<Item = (u64, u64)>> {
        match self {
            Self::Binary => Box::new(f64_binary_sample_edge_pairs()),
            Self::Pow => Box::new(f64_pow_sample_edge_pairs()),
            Self::Powi => Box::new(f64_powi_sample_edge_pairs()),
        }
    }

    /// Whether the function takes the pair `(_, y)`: for [`Corpus::Powi`],
    /// only an integer `y` in the `i32` range, as bits; for the others, any.
    pub fn takes(self, y: u64) -> bool {
        if self != Self::Powi {
            return true;
        }
        let v = f64::from_bits(y);
        v.is_finite() && v.fract() == 0.0 && (-2_147_483_648.0..=2_147_483_647.0).contains(&v)
    }
}

/// A two-argument `f64` function under test, called as `f(y, x)` (`f(x, y)`
/// for `pow`).
pub struct BinaryF64 {
    /// The path a caller writes, such as `f64::atan2`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f64, f64) -> f64,
    /// The function whose lines of `goldens/f64-binary-hard.txt` give its
    /// hardest inputs to round: the function itself, or the one a `const`
    /// twin shares.
    pub hard_cases: &'static str,
    /// The pairs its digest covers.
    pub corpus: Corpus,
}

/// Every two-argument `f64` function in the library, with its `const` twin,
/// which must reproduce the plain function's digest.
pub const BINARY_F64: &[BinaryF64] = &[
    BinaryF64 {
        name: "f64::atan2",
        f: crmath::f64::atan2,
        hard_cases: "f64::atan2",
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::atan2_const",
        f: crmath::f64::atan2_const,
        hard_cases: "f64::atan2",
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::atan2_pi",
        f: crmath::f64::atan2_pi,
        hard_cases: "f64::atan2_pi",
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::atan2_pi_const",
        f: crmath::f64::atan2_pi_const,
        hard_cases: "f64::atan2_pi",
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::hypot",
        f: crmath::f64::hypot,
        hard_cases: "f64::hypot",
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::hypot_const",
        f: crmath::f64::hypot_const,
        hard_cases: "f64::hypot",
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::pow",
        f: crmath::f64::pow,
        hard_cases: "f64::pow",
        corpus: Corpus::Pow,
    },
    BinaryF64 {
        name: "f64::pow_const",
        f: crmath::f64::pow_const,
        hard_cases: "f64::pow",
        corpus: Corpus::Pow,
    },
    BinaryF64 {
        name: "f64::powi",
        f: powi_pair,
        hard_cases: "f64::powi",
        corpus: Corpus::Powi,
    },
    BinaryF64 {
        name: "f64::powi_const",
        f: powi_const_pair,
        hard_cases: "f64::powi",
        corpus: Corpus::Powi,
    },
];

/// `powi(x, n)` for an integer `n` in the `i32` range held as an `f64`, as
/// [`Corpus::Powi`] gives it.
pub fn powi_pair(x: f64, n: f64) -> f64 {
    #[allow(clippy::cast_possible_truncation, reason = "an i32 value, exact")]
    let n = n as i32;
    crmath::f64::powi(x, n)
}

/// [`powi_pair`] for `powi_const`.
pub fn powi_const_pair(x: f64, n: f64) -> f64 {
    #[allow(clippy::cast_possible_truncation, reason = "an i32 value, exact")]
    let n = n as i32;
    crmath::f64::powi_const(x, n)
}

/// The hardest pairs to round of the two-argument `f64` functions, from
/// CORE-MATH's lists of worst cases, ranked with MPFR by
/// `crmath-verify hard-cases`. Embedded, so the digests need no files on
/// targets without them.
const HARD_CASES: &str = include_str!("../../../goldens/f64-binary-hard.txt");

/// The hard cases of `function` (such as `f64::atan2`), as the bits of
/// `(y, x)`.
///
/// # Panics
///
/// If a line of `goldens/f64-binary-hard.txt` is malformed.
pub fn f64_binary_hard_cases(function: &str) -> impl Iterator<Item = (u64, u64)> + '_ {
    HARD_CASES
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(move |line| {
            let mut parts = line.split_whitespace();
            (parts.next() == Some(function)).then(|| {
                let mut bits = || {
                    parts
                        .next()
                        .and_then(|b| u64::from_str_radix(b, 16).ok())
                        .unwrap_or_else(|| panic!("malformed hard case `{line}`"))
                };
                let y = bits();
                (y, bits())
            })
        })
}

/// The exponent fields of [`f64_binary_edge_inputs`]: every 16th, and those
/// around the subnormal range, 1, the largest finite numbers and infinity,
/// and `1023 ± 958`, so that the pairs' exponent differences cross every
/// threshold of `atan2`'s ratio `|y/x|` (`2^-958`, the subnormal range,
/// and its reciprocals).
fn edge_fields() -> impl Iterator<Item = u64> + Clone {
    const NAMED: [u64; 34] = [
        1, 2, 3, 52, 53, 54, 61, 63, 65, 66, 1000, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024,
        1025, 1026, 1027, 1028, 1029, 1030, 1050, 1086, 1980, 1981, 1983, 2044, 2045, 2046, 2047,
    ];
    (0..2048_u64).filter(|f| f % 16 == 0 || NAMED.contains(f))
}

/// The edge inputs of the two-argument `f64` digests, about 1900: for each
/// sign and each field of [`edge_fields`], the significands 0, 1, 2, half
/// and the two largest (`±0`, `±inf` and NaNs among them).
pub fn f64_binary_edge_inputs() -> impl Iterator<Item = u64> + Clone {
    [0_u64, 1 << 63].into_iter().flat_map(|sign| {
        edge_fields().flat_map(move |field| {
            [0, 1, 2, 1 << 51, (1 << 52) - 2, (1 << 52) - 1].map(|m| sign | (field << 52) | m)
        })
    })
}

/// Every pair of [`f64_binary_edge_inputs`], as `(y, x)` with `y` the outer
/// loop, about 3.6 million.
pub fn f64_binary_edge_pairs() -> impl Iterator<Item = (u64, u64)> {
    f64_binary_edge_inputs().flat_map(|y| f64_binary_edge_inputs().map(move |x| (y, x)))
}

/// The pairs of the sampled digest that are not random: every pair of the
/// edge inputs whose exponent field is that of 0, the least normals, 1/2, 1,
/// 2, `2^-958`, the largest finite numbers or infinity.
fn f64_binary_sample_edge_pairs() -> impl Iterator<Item = (u64, u64)> {
    let edges = || {
        f64_binary_edge_inputs().filter(|bits| {
            matches!(
                (bits >> 52) & 0x7ff,
                0 | 1 | 65 | 1022 | 1023 | 1024 | 2046 | 2047
            )
        })
    };
    edges().flat_map(move |y| edges().map(move |x| (y, x)))
}

/// The seed of [`f64_binary_random_pair`].
const F64_BINARY_SEED: u64 = 0x5eed_f642_a7a2_0001;

/// The pseudo-random input pair `i` of the two-argument `f64` functions, as
/// the bit patterns `(y, x)`. `x` is uniform over all bit patterns, and `y`
/// has a random sign and significand and an exponent field `x`'s plus a gap
/// drawn from one of four ranges, clamped to the finite range (so infinities
/// and NaNs come only from `x`, and from the uniform quarter): the whole
/// range, near 1, the anchor range of ratios from about 2^-8 to 2^8, and
/// tiny and huge ratios, the subnormal results of `atan2` among them.
///
/// `crmath-verify random` checks these same pairs against MPFR from index 0,
/// so the digests' random pairs are among the verified ones.
pub fn f64_binary_random_pair(i: u64) -> (u64, u64) {
    let x = mix(i, F64_BINARY_SEED);
    let b = mix(i, F64_BINARY_SEED ^ 0x5555_5555_5555_5555);
    let c = mix(i, F64_BINARY_SEED ^ 0xaaaa_aaaa_aaaa_aaaa);
    let ex = i64::try_from((x >> 52) & 0x7ff).unwrap_or(0);
    let gap = match b % 4 {
        0 => return (c, x),
        // Near 1: the same binade or the next.
        1 => i64::try_from((b >> 8) % 3).unwrap_or(0) - 1,
        // The anchor range, ratios from about 2^-8 to 2^8.
        2 => i64::try_from((b >> 8) % 17).unwrap_or(0) - 8,
        // Tiny and huge ratios.
        _ => {
            let g = i64::try_from((b >> 8) % 1100).unwrap_or(0) + 9;
            if (b >> 40) & 1 == 0 { g } else { -g }
        }
    };
    let ey = u64::try_from((ex + gap).clamp(0, 2046)).unwrap_or(0);
    let y = (c & 0x800f_ffff_ffff_ffff) | (ey << 52);
    (y, x)
}

/// The exponents of [`f64_pow_edge_pairs`], as values: the special values,
/// small integers both odd and even, the halves to thirty-seconds whose roots
/// can be exact, a third, the largest odd integer `2^53 - 1` and the even
/// integers from `2^53` up, the thresholds `2^-64` and `2^64` of `pow`'s tiny
/// and huge exponents with their neighbours, the extremes, exponents whose
/// powers of 2 cross the range, and irrational-looking ones.
const POW_EDGE_EXPONENTS: [f64; 38] = [
    0.0,
    f64::INFINITY,
    f64::NAN,
    1.0,
    2.0,
    3.0,
    4.0,
    15.0,
    16.0,
    0.5,
    1.5,
    0.25,
    0.75,
    0.125,
    0.375,
    0.031_25,
    1.0 / 3.0,
    2.5,
    9_007_199_254_740_991.0,
    9_007_199_254_740_992.0,
    9_007_199_254_740_994.0,
    18_446_744_073_709_549_568.0,
    18_446_744_073_709_551_616.0,
    f64::MAX,
    f64::MIN_POSITIVE,
    f64::from_bits(1),
    f64::from_bits(0x3bf0_0000_0000_0000),
    f64::from_bits(0x3bef_ffff_ffff_ffff),
    1023.0,
    1024.0,
    1074.0,
    1075.0,
    1_000_000.0,
    1e300,
    0.1,
    core::f64::consts::PI,
    1e-300,
    709.78,
];

/// Every [`f64_binary_edge_inputs`] value of `x` against every exponent of
/// [`POW_EDGE_EXPONENTS`] with either sign, as `(x, y)` bits, about 145 000.
pub fn f64_pow_edge_pairs() -> impl Iterator<Item = (u64, u64)> {
    f64_binary_edge_inputs().flat_map(|x| {
        POW_EDGE_EXPONENTS
            .iter()
            .flat_map(move |&y| [(x, y.to_bits()), (x, (-y).to_bits())])
    })
}

/// The pairs of the sampled `pow` digest that are not random: the edge pairs
/// whose `x` has the exponent field of 0, the least normals, 1/2, 1, 2, the
/// largest finite numbers or infinity.
fn f64_pow_sample_edge_pairs() -> impl Iterator<Item = (u64, u64)> {
    f64_pow_edge_pairs()
        .filter(|(x, _)| matches!((x >> 52) & 0x7ff, 0 | 1 | 1022 | 1023 | 1024 | 2046 | 2047))
}

/// The seed of [`f64_pow_random_pair`].
const F64_POW_SEED: u64 = 0x5eed_f642_9077_0001;

/// The fraction field of an `f64`.
const FRAC: u64 = (1 << 52) - 1;

/// A `y` drawn uniformly, by `r`, from those that keep `|x|^y` within about
/// `2^±1100`, as bits: `|y| < 1100/|e + (m - 1)|` for `|x| = m 2^e`, which is
/// within 0.09 of `log2|x|`. Every operation is exact or correctly rounded,
/// so every target draws the same `y`.
fn pow_in_range_exponent(x: u64, r: u64) -> u64 {
    let field = (x >> 52) & 0x7ff;
    #[allow(clippy::cast_precision_loss, reason = "under 2^53, exact")]
    let (e, frac) = if field == 0 {
        (-1023.0, 0.0)
    } else {
        (
            field as f64 - 1023.0,
            (x & FRAC) as f64 / 4_503_599_627_370_496.0,
        )
    };
    let lg = (e + frac).abs();
    let bound = if lg == 0.0 { 1e300 } else { 1100.0 / lg };
    #[allow(clippy::cast_precision_loss, reason = "under 2^53, exact")]
    let u = (r >> 11) as f64 / 4_503_599_627_370_496.0 - 1.0;
    (u * bound).to_bits()
}

/// The pseudo-random input pair `i` of `pow`, as `(x, y)` bits, by quarter:
/// both uniform over all bit patterns; `x` uniform and `y` uniform among the
/// exponents that keep the result within about `2^±1100`; `x` among the
/// 2^20 nearest `f64` values to `±1` on either side with such a `y`, which
/// reaches beyond `2^60`; and `x = ±M 2^E` for an integer `M < 2^12` and
/// `|E| <= 63` with `y = ±n/2^f` for `n <= 64` and `f <= 5`, where exact and
/// halfway results lie.
///
/// `crmath-verify random` checks these same pairs against MPFR from index 0,
/// so the digests' random pairs are among the verified ones.
pub fn f64_pow_random_pair(i: u64) -> (u64, u64) {
    let a = mix(i, F64_POW_SEED);
    let b = mix(i, F64_POW_SEED ^ 0x5555_5555_5555_5555);
    let c = mix(i, F64_POW_SEED ^ 0xaaaa_aaaa_aaaa_aaaa);
    let sign = a & (1 << 63);
    match c % 4 {
        0 => (a, b),
        1 => (a, pow_in_range_exponent(a, b)),
        2 => {
            let k = (c >> 8) % (1 << 20) + 1;
            let one = 0x3ff0_0000_0000_0000_u64;
            let near = if (c >> 40) & 1 == 0 { one + k } else { one - k };
            (near | sign, pow_in_range_exponent(near, b))
        }
        _ => {
            #[allow(clippy::cast_precision_loss, reason = "under 2^12, exact")]
            let m = ((a >> 8) % 4095 + 1) as f64;
            let e = i32::try_from((a >> 20) % 127).unwrap_or(0) - 63;
            let x = m * pow2(e);
            #[allow(clippy::cast_precision_loss, reason = "under 65, exact")]
            let n = (b % 65) as f64;
            let f = i32::try_from((b >> 8) % 6).unwrap_or(0);
            let y = n * pow2(-f);
            let y = if (b >> 16) & 1 == 0 { y } else { -y };
            (x.to_bits() | sign, y.to_bits())
        }
    }
}

/// `2^e` for `-1022 <= e <= 1023`, exactly.
fn pow2(e: i32) -> f64 {
    f64::from_bits(u64::try_from(e + 1023).unwrap_or(0) << 52)
}

/// The exponents of [`f64_powi_edge_pairs`], each with either sign: 0 and 1,
/// small ones, the ends of the exact powers of odd significands (34, 35), the
/// `f64` exponent range for powers of 2 and of values just below 2, large
/// ones, and the `i32` extremes.
const POWI_EDGE_EXPONENTS: [i32; 31] = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    15,
    16,
    31,
    32,
    33,
    34,
    35,
    52,
    53,
    64,
    1022,
    1023,
    1024,
    1025,
    1074,
    1075,
    1076,
    65_536,
    1 << 20,
    1 << 30,
    1_000_000_007,
    i32::MAX,
    i32::MIN,
];

/// Every [`f64_binary_edge_inputs`] value of `x` against every exponent of
/// [`POWI_EDGE_EXPONENTS`] with either sign, as `(x, n)` with `n` as the bits
/// of an `f64`, about 115 000.
pub fn f64_powi_edge_pairs() -> impl Iterator<Item = (u64, u64)> {
    f64_binary_edge_inputs().flat_map(|x| {
        POWI_EDGE_EXPONENTS.iter().flat_map(move |&n| {
            [
                (x, f64::from(n).to_bits()),
                (x, f64::from(n.wrapping_neg()).to_bits()),
            ]
        })
    })
}

/// The pairs of the sampled `powi` digest that are not random: the edge
/// pairs whose `x` has the exponent field of 0, the least normals, 1/2, 1, 2,
/// the largest finite numbers or infinity.
fn f64_powi_sample_edge_pairs() -> impl Iterator<Item = (u64, u64)> {
    f64_powi_edge_pairs()
        .filter(|(x, _)| matches!((x >> 52) & 0x7ff, 0 | 1 | 1022 | 1023 | 1024 | 2046 | 2047))
}

/// The seed of [`f64_powi_random_pair`].
const F64_POWI_SEED: u64 = 0x5eed_f642_9071_0001;

/// The pseudo-random input pair `i` of `powi`, as `(x, n)` bits with `n` an
/// integer `f64`, by quarter: `x` uniform over all bit patterns with any `n`;
/// with `n` from -40 to 40; with `n` drawn from those that keep `|x|^n`
/// within about `2^±1100`; and `x` among the 2^20 nearest `f64` values to `±1`
/// on either side with such an `n`, which reaches the `i32` range.
pub fn f64_powi_random_pair(i: u64) -> (u64, u64) {
    let a = mix(i, F64_POWI_SEED);
    let b = mix(i, F64_POWI_SEED ^ 0x5555_5555_5555_5555);
    let c = mix(i, F64_POWI_SEED ^ 0xaaaa_aaaa_aaaa_aaaa);
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let any = b as u32 as i32;
    let n = match c % 4 {
        0 => any,
        1 => i32::try_from(b % 81).unwrap_or(0) - 40,
        2 => in_range_integer(a, b),
        _ => {
            let k = (c >> 8) % (1 << 20) + 1;
            let one = 0x3ff0_0000_0000_0000_u64;
            let near = if (c >> 40) & 1 == 0 { one + k } else { one - k };
            let x = near | (a & (1 << 63));
            return (x, f64::from(in_range_integer(near, b)).to_bits());
        }
    };
    (a, f64::from(n).to_bits())
}

/// [`pow_in_range_exponent`] truncated to an integer and clamped to the
/// `i32` range.
fn in_range_integer(x: u64, r: u64) -> i32 {
    let y = f64::from_bits(pow_in_range_exponent(x & !(1 << 63), r));
    #[allow(clippy::cast_possible_truncation, reason = "saturating, by design")]
    let n = y as i32;
    n
}

/// How many [`f64_binary_random_pair`]s the full digest covers.
pub const F64_BINARY_RANDOM_ALL: u64 = 1 << 24;

/// How many [`f64_binary_random_pair`]s the sampled digest covers.
pub const F64_BINARY_RANDOM_SAMPLE: u64 = 1 << 14;

/// The digest of a two-argument `f64` function: FNV-1a over the
/// little-endian bytes of its outputs' bit patterns, at the edge pairs, the
/// first random pairs, then the hard cases, of its [`Corpus`]. The full
/// digest takes every edge pair and [`F64_BINARY_RANDOM_ALL`] random pairs,
/// the sampled one the edge pairs of a few binades and
/// [`F64_BINARY_RANDOM_SAMPLE`] random pairs.
pub fn digest_f64_binary(func: &BinaryF64, sample: bool) -> u64 {
    let hash_pair = |hash, (y, x): (u64, u64)| {
        let r = (func.f)(f64::from_bits(y), f64::from_bits(x));
        fnv1a(hash, &r.to_bits().to_le_bytes())
    };
    let corpus = func.corpus;
    let hash = if sample {
        let hash = corpus.sample_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..F64_BINARY_RANDOM_SAMPLE)
            .map(|i| corpus.random_pair(i))
            .fold(hash, hash_pair)
    } else {
        let hash = corpus.edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..F64_BINARY_RANDOM_ALL)
            .map(|i| corpus.random_pair(i))
            .fold(hash, hash_pair)
    };
    f64_binary_hard_cases(func.hard_cases).fold(hash, hash_pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs() {
        let edges = f64_binary_edge_inputs().count();
        assert_eq!(f64_binary_edge_pairs().count(), edges * edges);
        // The generator is shared with `crmath-verify random`; its pairs must
        // not change, or the digests would cover unverified pairs.
        assert_eq!(
            f64_binary_random_pair(0),
            (0x8765_e77f_d6b3_eb7b, 0x0750_90f8_4bb0_bb2d)
        );
        assert_eq!(
            f64_pow_random_pair(0),
            (0xdece_4aa5_2d0f_0443, 0x40ea_52b4_30b1_04b8)
        );
        assert_eq!(
            f64_powi_random_pair(0),
            (0xbfef_ffff_fffd_fa72, 0x41df_ffff_ffc0_0000)
        );
        for i in 0..1 << 12 {
            assert!(Corpus::Powi.takes(f64_powi_random_pair(i).1));
        }
        assert!(f64_powi_edge_pairs().all(|(_, n)| Corpus::Powi.takes(n)));
    }

    #[test]
    fn every_function_has_its_hard_cases() {
        for func in BINARY_F64 {
            let cases: Vec<(u64, u64)> = f64_binary_hard_cases(func.hard_cases).collect();
            assert_eq!(cases.len(), 128, "{}", func.name);
            assert!(cases.is_sorted(), "{}", func.name);
        }
    }
}
