//! Digests of the one-argument `f64` functions.
//!
//! 2^64 inputs cannot be hashed, so the digest covers a fixed corpus: the
//! edges of every binade and the other inputs listed by [`f64_edge_inputs`],
//! then [`F64_RANDOM_ALL`] pseudo-random inputs from [`f64_random_input`],
//! then the function's hard cases. `crmath-verify` checks the same inputs
//! against MPFR, so every input a digest covers is verified.

use crate::{FNV_OFFSET, fnv1a, mix};

/// A one-argument `f64` function under test.
pub struct UnaryF64 {
    /// The path a caller writes, such as `f64::exp2`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f64) -> f64,
    /// The function whose lines of `goldens/f64-unary-hard.txt` give its
    /// hardest inputs to round: the function itself, or the one a `const`
    /// twin shares.
    pub hard_cases: &'static str,
}

/// Every one-argument `f64` function in the library, with its `const` twin,
/// which must reproduce the plain function's digest.
pub const UNARY_F64: &[UnaryF64] = &[
    UnaryF64 {
        name: "f64::exp2",
        f: crmath::f64::exp2,
        hard_cases: "f64::exp2",
    },
    UnaryF64 {
        name: "f64::exp2_const",
        f: crmath::f64::exp2_const,
        hard_cases: "f64::exp2",
    },
    UnaryF64 {
        name: "f64::exp",
        f: crmath::f64::exp,
        hard_cases: "f64::exp",
    },
    UnaryF64 {
        name: "f64::exp_const",
        f: crmath::f64::exp_const,
        hard_cases: "f64::exp",
    },
    UnaryF64 {
        name: "f64::exp10",
        f: crmath::f64::exp10,
        hard_cases: "f64::exp10",
    },
    UnaryF64 {
        name: "f64::exp10_const",
        f: crmath::f64::exp10_const,
        hard_cases: "f64::exp10",
    },
    UnaryF64 {
        name: "f64::exp_m1",
        f: crmath::f64::exp_m1,
        hard_cases: "f64::exp_m1",
    },
    UnaryF64 {
        name: "f64::exp_m1_const",
        f: crmath::f64::exp_m1_const,
        hard_cases: "f64::exp_m1",
    },
    UnaryF64 {
        name: "f64::log2",
        f: crmath::f64::log2,
        hard_cases: "f64::log2",
    },
    UnaryF64 {
        name: "f64::log2_const",
        f: crmath::f64::log2_const,
        hard_cases: "f64::log2",
    },
    UnaryF64 {
        name: "f64::ln",
        f: crmath::f64::ln,
        hard_cases: "f64::ln",
    },
    UnaryF64 {
        name: "f64::ln_const",
        f: crmath::f64::ln_const,
        hard_cases: "f64::ln",
    },
    UnaryF64 {
        name: "f64::log10",
        f: crmath::f64::log10,
        hard_cases: "f64::log10",
    },
    UnaryF64 {
        name: "f64::log10_const",
        f: crmath::f64::log10_const,
        hard_cases: "f64::log10",
    },
    UnaryF64 {
        name: "f64::ln_1p",
        f: crmath::f64::ln_1p,
        hard_cases: "f64::ln_1p",
    },
    UnaryF64 {
        name: "f64::ln_1p_const",
        f: crmath::f64::ln_1p_const,
        hard_cases: "f64::ln_1p",
    },
    UnaryF64 {
        name: "f64::cbrt",
        f: crmath::f64::cbrt,
        hard_cases: "f64::cbrt",
    },
    UnaryF64 {
        name: "f64::cbrt_const",
        f: crmath::f64::cbrt_const,
        hard_cases: "f64::cbrt",
    },
    UnaryF64 {
        name: "f64::sqrt",
        f: crmath::f64::sqrt,
        hard_cases: "f64::sqrt",
    },
    UnaryF64 {
        name: "f64::sqrt_const",
        f: crmath::f64::sqrt_const,
        hard_cases: "f64::sqrt",
    },
    UnaryF64 {
        name: "f64::sin",
        f: crmath::f64::sin,
        hard_cases: "f64::sin",
    },
    UnaryF64 {
        name: "f64::sin_const",
        f: crmath::f64::sin_const,
        hard_cases: "f64::sin",
    },
    UnaryF64 {
        name: "f64::cos",
        f: crmath::f64::cos,
        hard_cases: "f64::cos",
    },
    UnaryF64 {
        name: "f64::cos_const",
        f: crmath::f64::cos_const,
        hard_cases: "f64::cos",
    },
    UnaryF64 {
        name: "f64::sin_cos.0",
        f: |x| crmath::f64::sin_cos(x).0,
        hard_cases: "f64::sin",
    },
    UnaryF64 {
        name: "f64::sin_cos_const.0",
        f: |x| crmath::f64::sin_cos_const(x).0,
        hard_cases: "f64::sin",
    },
    UnaryF64 {
        name: "f64::sin_cos.1",
        f: |x| crmath::f64::sin_cos(x).1,
        hard_cases: "f64::cos",
    },
    UnaryF64 {
        name: "f64::sin_cos_const.1",
        f: |x| crmath::f64::sin_cos_const(x).1,
        hard_cases: "f64::cos",
    },
    UnaryF64 {
        name: "f64::tan",
        f: crmath::f64::tan,
        hard_cases: "f64::tan",
    },
    UnaryF64 {
        name: "f64::tan_const",
        f: crmath::f64::tan_const,
        hard_cases: "f64::tan",
    },
    UnaryF64 {
        name: "f64::sin_pi",
        f: crmath::f64::sin_pi,
        hard_cases: "f64::sin_pi",
    },
    UnaryF64 {
        name: "f64::sin_pi_const",
        f: crmath::f64::sin_pi_const,
        hard_cases: "f64::sin_pi",
    },
    UnaryF64 {
        name: "f64::cos_pi",
        f: crmath::f64::cos_pi,
        hard_cases: "f64::cos_pi",
    },
    UnaryF64 {
        name: "f64::cos_pi_const",
        f: crmath::f64::cos_pi_const,
        hard_cases: "f64::cos_pi",
    },
    UnaryF64 {
        name: "f64::tan_pi",
        f: crmath::f64::tan_pi,
        hard_cases: "f64::tan_pi",
    },
    UnaryF64 {
        name: "f64::tan_pi_const",
        f: crmath::f64::tan_pi_const,
        hard_cases: "f64::tan_pi",
    },
    UnaryF64 {
        name: "f64::atan",
        f: crmath::f64::atan,
        hard_cases: "f64::atan",
    },
    UnaryF64 {
        name: "f64::atan_const",
        f: crmath::f64::atan_const,
        hard_cases: "f64::atan",
    },
    UnaryF64 {
        name: "f64::atan_pi",
        f: crmath::f64::atan_pi,
        hard_cases: "f64::atan_pi",
    },
    UnaryF64 {
        name: "f64::atan_pi_const",
        f: crmath::f64::atan_pi_const,
        hard_cases: "f64::atan_pi",
    },
    UnaryF64 {
        name: "f64::asin",
        f: crmath::f64::asin,
        hard_cases: "f64::asin",
    },
    UnaryF64 {
        name: "f64::asin_const",
        f: crmath::f64::asin_const,
        hard_cases: "f64::asin",
    },
    UnaryF64 {
        name: "f64::acos",
        f: crmath::f64::acos,
        hard_cases: "f64::acos",
    },
    UnaryF64 {
        name: "f64::acos_const",
        f: crmath::f64::acos_const,
        hard_cases: "f64::acos",
    },
    UnaryF64 {
        name: "f64::asin_pi",
        f: crmath::f64::asin_pi,
        hard_cases: "f64::asin_pi",
    },
    UnaryF64 {
        name: "f64::asin_pi_const",
        f: crmath::f64::asin_pi_const,
        hard_cases: "f64::asin_pi",
    },
    UnaryF64 {
        name: "f64::acos_pi",
        f: crmath::f64::acos_pi,
        hard_cases: "f64::acos_pi",
    },
    UnaryF64 {
        name: "f64::acos_pi_const",
        f: crmath::f64::acos_pi_const,
        hard_cases: "f64::acos_pi",
    },
    UnaryF64 {
        name: "f64::sinh",
        f: crmath::f64::sinh,
        hard_cases: "f64::sinh",
    },
    UnaryF64 {
        name: "f64::sinh_const",
        f: crmath::f64::sinh_const,
        hard_cases: "f64::sinh",
    },
    UnaryF64 {
        name: "f64::cosh",
        f: crmath::f64::cosh,
        hard_cases: "f64::cosh",
    },
    UnaryF64 {
        name: "f64::cosh_const",
        f: crmath::f64::cosh_const,
        hard_cases: "f64::cosh",
    },
    UnaryF64 {
        name: "f64::tanh",
        f: crmath::f64::tanh,
        hard_cases: "f64::tanh",
    },
    UnaryF64 {
        name: "f64::tanh_const",
        f: crmath::f64::tanh_const,
        hard_cases: "f64::tanh",
    },
    UnaryF64 {
        name: "f64::asinh",
        f: crmath::f64::asinh,
        hard_cases: "f64::asinh",
    },
    UnaryF64 {
        name: "f64::asinh_const",
        f: crmath::f64::asinh_const,
        hard_cases: "f64::asinh",
    },
    UnaryF64 {
        name: "f64::acosh",
        f: crmath::f64::acosh,
        hard_cases: "f64::acosh",
    },
    UnaryF64 {
        name: "f64::acosh_const",
        f: crmath::f64::acosh_const,
        hard_cases: "f64::acosh",
    },
    UnaryF64 {
        name: "f64::atanh",
        f: crmath::f64::atanh,
        hard_cases: "f64::atanh",
    },
    UnaryF64 {
        name: "f64::atanh_const",
        f: crmath::f64::atanh_const,
        hard_cases: "f64::atanh",
    },
];

/// The hardest inputs to round of the `f64` functions, from CORE-MATH's
/// lists of worst cases, ranked with MPFR by `crmath-verify hard-cases`.
/// Embedded, so the digests need no files on targets without them.
const HARD_CASES: &str = include_str!("../../../goldens/f64-unary-hard.txt");

/// The hard cases of `function` (such as `f64::exp2`), as input bits.
///
/// # Panics
///
/// If a line of `goldens/f64-unary-hard.txt` is malformed.
pub fn f64_hard_cases(function: &str) -> impl Iterator<Item = u64> + '_ {
    HARD_CASES
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(move |line| {
            let mut parts = line.split_whitespace();
            (parts.next() == Some(function)).then(|| {
                parts
                    .next()
                    .and_then(|bits| u64::from_str_radix(bits, 16).ok())
                    .unwrap_or_else(|| panic!("malformed hard case `{line}`"))
            })
        })
}

/// The bits of `2^e` for `e` in `[-1022, 1023]`.
fn pow2_bits(e: i64) -> u64 {
    u64::try_from(e + 1023).map_or(0, |field| field << 52)
}

/// The fixed inputs of every `f64` digest, about 35 000 of them:
///
/// - for each sign and exponent field, the significands 0, 1, 2, half, and
///   the two largest: `±0`, `±inf`, NaNs, the extreme subnormals, every
///   power of 2 and its neighbours;
/// - every integer from -1100 to 1100 and its two neighbours, and the halves
///   between them (the exact cases and thresholds of `exp2`);
/// - 1 and its 1000 nearest neighbours on each side, where the logarithms'
///   results are smallest.
pub fn f64_edge_inputs() -> impl Iterator<Item = u64> {
    let binades = (0..4096_u64).flat_map(|sign_exp| {
        [0, 1, 2, 1 << 51, (1 << 52) - 2, (1 << 52) - 1].map(|m| (sign_exp << 52) | m)
    });
    let integers = (-1100_i32..=1100).flat_map(|n| {
        let x = f64::from(n);
        let b = x.to_bits();
        let half = (f64::from(n) + 0.5).to_bits();
        [b, b.wrapping_add(1), b.wrapping_sub(1), half]
    });
    let one = pow2_bits(0);
    let near_one = (1..=1000_u64).flat_map(move |j| [one + j, one - j]);
    binades.chain(integers).chain(near_one)
}

/// The edge inputs of the sampled digests: those of [`f64_edge_inputs`] in
/// the binades of 0, the least normals, 1/2, 1, 2, 1024, the largest finite
/// numbers and infinity, of both signs, and every integer from -1100 to 1100.
fn f64_sample_edge_inputs() -> impl Iterator<Item = u64> {
    f64_edge_inputs().filter(|bits| {
        let field = (bits >> 52) & 0x7ff;
        matches!(
            field,
            0 | 1 | 1022 | 1023 | 1024 | 1033 | 1034 | 2046 | 2047
        ) || f64::from_bits(*bits).fract() == 0.0
    })
}

/// The seed of [`f64_random_input`].
const F64_SEED: u64 = 0x5eed_f640_1234_abcd;

/// The pseudo-random input `i` of the `f64` digests and of
/// `crmath-verify random`, as bits, in four kinds: uniform over all bit
/// patterns; uniform in `[-1100, 1100]`, the domain of `exp2`; positive with
/// a uniform exponent, the domain of the logarithms; and within `2^-10` of 1,
/// where their results are small.
pub fn f64_random_input(i: u64) -> u64 {
    let a = mix(i, F64_SEED);
    let b = mix(i, F64_SEED ^ 0x3333_3333_3333_3333);
    match b % 4 {
        0 => a,
        1 => {
            // a's top 53 bits as a fraction of 2200, less 1100.
            #[allow(clippy::cast_precision_loss, reason = "53 bits, exact")]
            let unit = (a >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
            (unit * 2200.0 - 1100.0).to_bits()
        }
        2 => a & !(1 << 63),
        _ => {
            let below = b & 4 != 0;
            let offset = a >> 22;
            let one = pow2_bits(0);
            if below {
                one - (offset >> 1)
            } else {
                one + offset
            }
        }
    }
}

/// How many [`f64_random_input`]s the full digest covers.
pub const F64_RANDOM_ALL: u64 = 1 << 24;

/// How many [`f64_random_input`]s the sampled digest covers.
pub const F64_RANDOM_SAMPLE: u64 = 1 << 14;

/// The digest of a one-argument `f64` function: FNV-1a over the
/// little-endian bytes of its outputs' bit patterns, at the edge inputs, the
/// first random inputs, then the hard cases. The full digest takes every
/// [`f64_edge_inputs`] and [`F64_RANDOM_ALL`] random inputs, the sampled one
/// a subset of the edges and [`F64_RANDOM_SAMPLE`] random inputs.
pub fn digest_f64(func: &UnaryF64, sample: bool) -> u64 {
    let hash_input = |hash, bits: u64| {
        let y = (func.f)(f64::from_bits(bits));
        fnv1a(hash, &y.to_bits().to_le_bytes())
    };
    let hash = if sample {
        let hash = f64_sample_edge_inputs().fold(FNV_OFFSET, hash_input);
        (0..F64_RANDOM_SAMPLE)
            .map(f64_random_input)
            .fold(hash, hash_input)
    } else {
        let hash = f64_edge_inputs().fold(FNV_OFFSET, hash_input);
        (0..F64_RANDOM_ALL)
            .map(f64_random_input)
            .fold(hash, hash_input)
    };
    f64_hard_cases(func.hard_cases).fold(hash, hash_input)
}
