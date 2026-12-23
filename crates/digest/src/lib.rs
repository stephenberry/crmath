//! Output digests of crmath's functions.
//!
//! A correctly rounded function has exactly one right answer per input, so a
//! hash of its outputs over a fixed input set must be identical on every
//! target, compiler backend and optimization level. Computing a digest needs
//! only crmath, not MPFR, so it runs anywhere `std` does, including wasm32 and
//! targets under QEMU; the committed values in `goldens/` are the reference.
//!
//! The digest of a one-argument `f32` function covers all 2^32 inputs: it is
//! FNV-1a (64-bit) over the little-endian bytes of the digests of 256 chunks,
//! where chunk `c` holds the inputs whose top byte is `c` in increasing order,
//! and each chunk's digest is FNV-1a over the little-endian bytes of its
//! outputs' bit patterns. Chunks make the work parallel without changing the
//! value.
//!
//! A two-argument function has 2^64 inputs, too many to hash, so its digest
//! covers a fixed corpus of pairs instead; see [`digest_binary`]. So do the
//! `f64` functions; see [`digest_f64`] and [`digest_f64_binary`], and the
//! three-argument `mul_add`; see [`digest_ternary_f32`].

use std::sync::atomic::{AtomicUsize, Ordering};

mod binary_f64;
mod ternary;
mod unary_f64;

pub use binary_f64::{
    BINARY_F64, BinaryF64, Corpus, F64_BINARY_RANDOM_ALL, F64_BINARY_RANDOM_SAMPLE,
    digest_f64_binary, f64_binary_edge_inputs, f64_binary_edge_pairs, f64_binary_hard_cases,
    f64_binary_random_pair, f64_pow_edge_pairs, f64_pow_random_pair, f64_powi_edge_pairs,
    f64_powi_random_pair, powi_const_pair, powi_pair,
};
pub use ternary::{
    TERNARY_F32, TERNARY_F64, TERNARY_RANDOM_ALL, TERNARY_RANDOM_SAMPLE, TernaryF32, TernaryF64,
    Width, digest_ternary_f32, digest_ternary_f64, ternary_edge_triples, ternary_edge_values,
    ternary_random_triple,
};
pub use unary_f64::{
    F64_RANDOM_ALL, F64_RANDOM_SAMPLE, UNARY_F64, UnaryF64, digest_f64, f64_edge_inputs,
    f64_hard_cases, f64_random_input,
};

/// A one-argument `f32` function under test.
pub struct UnaryF32 {
    /// The path a caller writes, such as `f32::exp2`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f32) -> f32,
    /// The function whose lines of `goldens/f32-unary-hard.txt` give the
    /// hardest inputs to round, which the sampled digest includes: the
    /// function itself or the one a `const` twin shares.
    pub hard_cases: &'static str,
}

/// A one-argument `f32` function with two values, under test. Each value has
/// its own digest, and a full sweep computes both in one pass.
pub struct UnaryPairF32 {
    /// The path a caller writes for each value, such as `f32::sin_cos.0`.
    pub names: [&'static str; 2],
    /// The function.
    pub f: fn(f32) -> (f32, f32),
    /// For each value, the function whose hard cases the sampled digest
    /// includes, as in [`UnaryF32::hard_cases`].
    pub hard_cases: [&'static str; 2],
}

/// Every one-argument `f32` function with two values: `sin_cos` and its
/// `const` twin, whose digests must equal those of `sin` and `cos`.
pub const UNARY_PAIR_F32: &[UnaryPairF32] = &[
    UnaryPairF32 {
        names: ["f32::sin_cos.0", "f32::sin_cos.1"],
        f: crmath::f32::sin_cos,
        hard_cases: ["f32::sin", "f32::cos"],
    },
    UnaryPairF32 {
        names: ["f32::sin_cos_const.0", "f32::sin_cos_const.1"],
        f: crmath::f32::sin_cos_const,
        hard_cases: ["f32::sin", "f32::cos"],
    },
];

/// Every one-argument `f32` function in the library.
///
/// Each `_const` twin is listed too: it must reproduce the plain function's
/// digest, which proves the two agree on all 2^32 inputs on the target at hand.
/// `sin_cos` is in [`UNARY_PAIR_F32`].
pub const UNARY_F32: &[UnaryF32] = &[
    UnaryF32 {
        name: "f32::exp2",
        hard_cases: "f32::exp2",
        f: crmath::f32::exp2,
    },
    UnaryF32 {
        name: "f32::exp2_const",
        hard_cases: "f32::exp2",
        f: crmath::f32::exp2_const,
    },
    UnaryF32 {
        name: "f32::exp",
        hard_cases: "f32::exp",
        f: crmath::f32::exp,
    },
    UnaryF32 {
        name: "f32::exp_const",
        hard_cases: "f32::exp",
        f: crmath::f32::exp_const,
    },
    UnaryF32 {
        name: "f32::exp10",
        hard_cases: "f32::exp10",
        f: crmath::f32::exp10,
    },
    UnaryF32 {
        name: "f32::exp10_const",
        hard_cases: "f32::exp10",
        f: crmath::f32::exp10_const,
    },
    UnaryF32 {
        name: "f32::exp_m1",
        hard_cases: "f32::exp_m1",
        f: crmath::f32::exp_m1,
    },
    UnaryF32 {
        name: "f32::exp_m1_const",
        hard_cases: "f32::exp_m1",
        f: crmath::f32::exp_m1_const,
    },
    UnaryF32 {
        name: "f32::log2",
        hard_cases: "f32::log2",
        f: crmath::f32::log2,
    },
    UnaryF32 {
        name: "f32::log2_const",
        hard_cases: "f32::log2",
        f: crmath::f32::log2_const,
    },
    UnaryF32 {
        name: "f32::ln",
        hard_cases: "f32::ln",
        f: crmath::f32::ln,
    },
    UnaryF32 {
        name: "f32::ln_const",
        hard_cases: "f32::ln",
        f: crmath::f32::ln_const,
    },
    UnaryF32 {
        name: "f32::log10",
        hard_cases: "f32::log10",
        f: crmath::f32::log10,
    },
    UnaryF32 {
        name: "f32::log10_const",
        hard_cases: "f32::log10",
        f: crmath::f32::log10_const,
    },
    UnaryF32 {
        name: "f32::ln_1p",
        hard_cases: "f32::ln_1p",
        f: crmath::f32::ln_1p,
    },
    UnaryF32 {
        name: "f32::ln_1p_const",
        hard_cases: "f32::ln_1p",
        f: crmath::f32::ln_1p_const,
    },
    UnaryF32 {
        name: "f32::cbrt",
        hard_cases: "f32::cbrt",
        f: crmath::f32::cbrt,
    },
    UnaryF32 {
        name: "f32::cbrt_const",
        hard_cases: "f32::cbrt",
        f: crmath::f32::cbrt_const,
    },
    UnaryF32 {
        name: "f32::sqrt",
        hard_cases: "f32::sqrt",
        f: crmath::f32::sqrt,
    },
    UnaryF32 {
        name: "f32::sqrt_const",
        hard_cases: "f32::sqrt",
        f: crmath::f32::sqrt_const,
    },
    UnaryF32 {
        name: "f32::sin",
        hard_cases: "f32::sin",
        f: crmath::f32::sin,
    },
    UnaryF32 {
        name: "f32::sin_const",
        hard_cases: "f32::sin",
        f: crmath::f32::sin_const,
    },
    UnaryF32 {
        name: "f32::cos",
        hard_cases: "f32::cos",
        f: crmath::f32::cos,
    },
    UnaryF32 {
        name: "f32::cos_const",
        hard_cases: "f32::cos",
        f: crmath::f32::cos_const,
    },
    UnaryF32 {
        name: "f32::tan",
        hard_cases: "f32::tan",
        f: crmath::f32::tan,
    },
    UnaryF32 {
        name: "f32::tan_const",
        hard_cases: "f32::tan",
        f: crmath::f32::tan_const,
    },
    UnaryF32 {
        name: "f32::sin_pi",
        hard_cases: "f32::sin_pi",
        f: crmath::f32::sin_pi,
    },
    UnaryF32 {
        name: "f32::sin_pi_const",
        hard_cases: "f32::sin_pi",
        f: crmath::f32::sin_pi_const,
    },
    UnaryF32 {
        name: "f32::cos_pi",
        hard_cases: "f32::cos_pi",
        f: crmath::f32::cos_pi,
    },
    UnaryF32 {
        name: "f32::cos_pi_const",
        hard_cases: "f32::cos_pi",
        f: crmath::f32::cos_pi_const,
    },
    UnaryF32 {
        name: "f32::tan_pi",
        hard_cases: "f32::tan_pi",
        f: crmath::f32::tan_pi,
    },
    UnaryF32 {
        name: "f32::tan_pi_const",
        hard_cases: "f32::tan_pi",
        f: crmath::f32::tan_pi_const,
    },
    UnaryF32 {
        name: "f32::asin",
        hard_cases: "f32::asin",
        f: crmath::f32::asin,
    },
    UnaryF32 {
        name: "f32::asin_const",
        hard_cases: "f32::asin",
        f: crmath::f32::asin_const,
    },
    UnaryF32 {
        name: "f32::acos",
        hard_cases: "f32::acos",
        f: crmath::f32::acos,
    },
    UnaryF32 {
        name: "f32::acos_const",
        hard_cases: "f32::acos",
        f: crmath::f32::acos_const,
    },
    UnaryF32 {
        name: "f32::atan",
        hard_cases: "f32::atan",
        f: crmath::f32::atan,
    },
    UnaryF32 {
        name: "f32::atan_const",
        hard_cases: "f32::atan",
        f: crmath::f32::atan_const,
    },
    UnaryF32 {
        name: "f32::asin_pi",
        hard_cases: "f32::asin_pi",
        f: crmath::f32::asin_pi,
    },
    UnaryF32 {
        name: "f32::asin_pi_const",
        hard_cases: "f32::asin_pi",
        f: crmath::f32::asin_pi_const,
    },
    UnaryF32 {
        name: "f32::acos_pi",
        hard_cases: "f32::acos_pi",
        f: crmath::f32::acos_pi,
    },
    UnaryF32 {
        name: "f32::acos_pi_const",
        hard_cases: "f32::acos_pi",
        f: crmath::f32::acos_pi_const,
    },
    UnaryF32 {
        name: "f32::atan_pi",
        hard_cases: "f32::atan_pi",
        f: crmath::f32::atan_pi,
    },
    UnaryF32 {
        name: "f32::atan_pi_const",
        hard_cases: "f32::atan_pi",
        f: crmath::f32::atan_pi_const,
    },
    UnaryF32 {
        name: "f32::sinh",
        hard_cases: "f32::sinh",
        f: crmath::f32::sinh,
    },
    UnaryF32 {
        name: "f32::sinh_const",
        hard_cases: "f32::sinh",
        f: crmath::f32::sinh_const,
    },
    UnaryF32 {
        name: "f32::cosh",
        hard_cases: "f32::cosh",
        f: crmath::f32::cosh,
    },
    UnaryF32 {
        name: "f32::cosh_const",
        hard_cases: "f32::cosh",
        f: crmath::f32::cosh_const,
    },
    UnaryF32 {
        name: "f32::tanh",
        hard_cases: "f32::tanh",
        f: crmath::f32::tanh,
    },
    UnaryF32 {
        name: "f32::tanh_const",
        hard_cases: "f32::tanh",
        f: crmath::f32::tanh_const,
    },
    UnaryF32 {
        name: "f32::asinh",
        hard_cases: "f32::asinh",
        f: crmath::f32::asinh,
    },
    UnaryF32 {
        name: "f32::asinh_const",
        hard_cases: "f32::asinh",
        f: crmath::f32::asinh_const,
    },
    UnaryF32 {
        name: "f32::acosh",
        hard_cases: "f32::acosh",
        f: crmath::f32::acosh,
    },
    UnaryF32 {
        name: "f32::acosh_const",
        hard_cases: "f32::acosh",
        f: crmath::f32::acosh_const,
    },
    UnaryF32 {
        name: "f32::atanh",
        hard_cases: "f32::atanh",
        f: crmath::f32::atanh,
    },
    UnaryF32 {
        name: "f32::atanh_const",
        hard_cases: "f32::atanh",
        f: crmath::f32::atanh_const,
    },
];

pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over `bytes`, continuing from `hash`.
pub fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// How many threads a full run uses: all cores but two, so the machine stays
/// usable, or the number in the environment variable `CRMATH_DIGEST_THREADS`,
/// where `all` means every core (as on a CI runner, which has no one to leave
/// them to).
///
/// # Panics
///
/// If `CRMATH_DIGEST_THREADS` is set to neither `all` nor a positive integer.
#[must_use]
pub fn threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    match std::env::var("CRMATH_DIGEST_THREADS") {
        Err(std::env::VarError::NotPresent) => cores.saturating_sub(2).max(1),
        Ok(value) if value == "all" => cores,
        Ok(value) => match value.parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => panic!("CRMATH_DIGEST_THREADS must be `all` or a positive integer, not `{value}`"),
        },
        Err(err) => panic!("CRMATH_DIGEST_THREADS: {err}"),
    }
}

/// The digest of `f` over all 2^32 inputs, using up to `threads` threads.
/// Falls back to the calling thread alone where threads cannot be spawned.
pub fn digest_all(f: fn(f32) -> f32, threads: usize) -> u64 {
    let [digest] = sweep(|chunk| [chunk_digest(f, chunk)], threads);
    digest
}

/// The digests of the two values of `f` over all 2^32 inputs, in one pass, as
/// [`digest_all`] computes each.
pub fn digest_all_pair(f: fn(f32) -> (f32, f32), threads: usize) -> [u64; 2] {
    sweep(|chunk| chunk_digest_pair(f, chunk), threads)
}

/// Combines the `N` digests that `chunk_digests` gives each of the 256 chunks
/// into `N` digests over all 2^32 inputs, using up to `threads` threads.
fn sweep<const N: usize>(
    chunk_digests: impl Fn(u8) -> [u64; N] + Sync,
    threads: usize,
) -> [u64; N] {
    let next = AtomicUsize::new(0);
    let work = |out: &mut Vec<(usize, [u64; N])>| {
        loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            if c >= 256 {
                break;
            }
            #[allow(clippy::cast_possible_truncation, reason = "c < 256")]
            out.push((c, chunk_digests(c as u8)));
        }
    };
    let results: Vec<(usize, [u64; N])> = std::thread::scope(|scope| {
        let handles: Vec<_> = (1..threads.max(1))
            .filter_map(|_| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        let mut out = Vec::new();
                        work(&mut out);
                        out
                    })
                    .ok()
            })
            .collect();
        let mut mine = Vec::new();
        work(&mut mine);
        for h in handles {
            match h.join() {
                Ok(out) => mine.extend(out),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        mine
    });
    let mut chunks = [[0_u64; N]; 256];
    for (c, d) in results {
        chunks[c] = d;
    }
    core::array::from_fn(|i| {
        chunks
            .iter()
            .fold(FNV_OFFSET, |h, d| fnv1a(h, &d[i].to_le_bytes()))
    })
}

// The two loops below run 2^32 times per function, also in the unoptimized
// builds CI checks, where each closure or iterator adapter in them is a call:
// keep them plain.

/// The digest of chunk `chunk` (inputs `chunk << 24 ..= chunk << 24 | 0xff_ffff`).
fn chunk_digest(f: fn(f32) -> f32, chunk: u8) -> u64 {
    let start = u32::from(chunk) << 24;
    let mut hash = FNV_OFFSET;
    for low in 0..1_u32 << 24 {
        let y = f(f32::from_bits(start | low));
        hash = fnv1a(hash, &y.to_bits().to_le_bytes());
    }
    hash
}

/// The digests of chunk `chunk` for each of the two values of `f`.
fn chunk_digest_pair(f: fn(f32) -> (f32, f32), chunk: u8) -> [u64; 2] {
    let start = u32::from(chunk) << 24;
    let (mut hash_a, mut hash_b) = (FNV_OFFSET, FNV_OFFSET);
    for low in 0..1_u32 << 24 {
        let (a, b) = f(f32::from_bits(start | low));
        hash_a = fnv1a(hash_a, &a.to_bits().to_le_bytes());
        hash_b = fnv1a(hash_b, &b.to_bits().to_le_bytes());
    }
    [hash_a, hash_b]
}

/// The hardest inputs to round of every one-argument `f32` function, found
/// with MPFR by `crmath-verify hard-cases`. Embedded, so the sampled digest
/// needs no files on targets without them.
const HARD_CASES: &str = include_str!("../../../goldens/f32-unary-hard.txt");

/// The hard cases of `function` (such as `f32::exp2`) in increasing order:
/// the inputs whose exact results lie nearest a midpoint between adjacent
/// `f32` values, one per sign and significand, which an implementation sends
/// to its most accurate path unless a special case decides them first.
///
/// # Panics
///
/// If a line of `goldens/f32-unary-hard.txt` is malformed.
pub fn hard_cases(function: &str) -> impl Iterator<Item = u32> + '_ {
    HARD_CASES
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(move |line| {
            let mut parts = line.split_whitespace();
            (parts.next() == Some(function)).then(|| {
                parts
                    .next()
                    .and_then(|bits| u32::from_str_radix(bits, 16).ok())
                    .unwrap_or_else(|| panic!("malformed hard case `{line}`"))
            })
        })
}

/// The inputs at the edges of every binade: for each sign and exponent field,
/// the significands 0, 1 and all ones. They include `±0`, `±inf`, the
/// extreme subnormals and NaNs, and every power of 2 and its neighbours,
/// where most of a function's thresholds lie.
pub fn edge_inputs() -> impl Iterator<Item = u32> {
    (0..512_u32).flat_map(|sign_exp| [0, 1, 0x7f_ffff].map(|m| (sign_exp << 23) | m))
}

/// The digest of `func` over a fixed sample, for quick checks under Miri, slow
/// emulation or slow backends: every 65 537th input (a prime stride, so the
/// sample covers every exponent and many significand patterns), then
/// [`edge_inputs`], then the function's [`hard_cases`]. The edges and the
/// hard cases reach the thresholds and the accurate paths that a stride
/// almost never does.
pub fn digest_sample(func: &UnaryF32) -> u64 {
    sample_digest(func.f, func.hard_cases)
}

/// The sampled digests of the two values of `func`, as [`digest_sample`]
/// computes each, with each value's own hard cases.
pub fn digest_sample_pair(func: &UnaryPairF32) -> [u64; 2] {
    let f = func.f;
    [
        sample_digest(|x| f(x).0, func.hard_cases[0]),
        sample_digest(|x| f(x).1, func.hard_cases[1]),
    ]
}

/// The sampled digest of `f`, including the hard cases of `hard_cases`.
fn sample_digest(f: impl Fn(f32) -> f32, hard_cases_of: &str) -> u64 {
    let stride = (0..=u32::MAX / 65_537).map(|i| i * 65_537);
    stride
        .chain(edge_inputs())
        .chain(hard_cases(hard_cases_of))
        .fold(FNV_OFFSET, |hash, bits| {
            let y = f(f32::from_bits(bits));
            fnv1a(hash, &y.to_bits().to_le_bytes())
        })
}

/// A two-argument `f32` function under test, called as `f(y, x)`.
pub struct BinaryF32 {
    /// The path a caller writes, such as `f32::atan2`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f32, f32) -> f32,
}

/// Every two-argument `f32` function in the library, with each `_const` twin,
/// which must reproduce the plain function's digests.
pub const BINARY_F32: &[BinaryF32] = &[
    BinaryF32 {
        name: "f32::atan2",
        f: crmath::f32::atan2,
    },
    BinaryF32 {
        name: "f32::atan2_const",
        f: crmath::f32::atan2_const,
    },
    BinaryF32 {
        name: "f32::atan2_pi",
        f: crmath::f32::atan2_pi,
    },
    BinaryF32 {
        name: "f32::atan2_pi_const",
        f: crmath::f32::atan2_pi_const,
    },
    BinaryF32 {
        name: "f32::hypot",
        f: crmath::f32::hypot,
    },
    BinaryF32 {
        name: "f32::hypot_const",
        f: crmath::f32::hypot_const,
    },
];

/// The seed of [`binary_random_pair`].
const BINARY_SEED: u64 = 0x0123_4567_89ab_cdef;

/// SplitMix64's output for index `i`: each pair depends only on its index,
/// so any range of pairs can be generated in any order. `crmath-verify`
/// draws its own reproducible inputs with it too.
pub fn mix(i: u64, seed: u64) -> u64 {
    let mut z = i.wrapping_add(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The pseudo-random input pair `i` of the two-argument functions, as the
/// bit patterns `(y, x)`. `x` is uniform over all bit patterns, and `y` has a
/// random sign and significand and an exponent field `x`'s plus a gap drawn
/// from one of four ranges, clamped to the finite range (so infinities and
/// NaNs come only from `x`, and from the uniform quarter): the whole range,
/// near 1, the anchor range of ratios from about 2^-8 to 2^8, and tiny and
/// huge ratios.
///
/// `crmath-verify random` checks these same pairs against MPFR from index 0,
/// so the digests' random pairs are among the verified ones.
pub fn binary_random_pair(i: u64) -> (u32, u32) {
    let a = mix(i, BINARY_SEED);
    let b = mix(i, BINARY_SEED ^ 0x5555_5555_5555_5555);
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let x = a as u32;
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let yr = b as u32;
    let ex = i64::from((x >> 23) & 0xff);
    let gap = match (b >> 32) % 4 {
        0 => return (yr, x),
        // Near 1: the same binade or the next.
        1 => i64::try_from((b >> 34) % 3).unwrap_or(0) - 1,
        // The anchor range, ratios from about 2^-8 to 2^8.
        2 => i64::try_from((b >> 34) % 17).unwrap_or(0) - 8,
        // Tiny and huge ratios.
        _ => {
            let g = i64::try_from((b >> 34) % 60).unwrap_or(0) + 9;
            if (b >> 40) & 1 == 0 { g } else { -g }
        }
    };
    let ey = (ex + gap).clamp(0, 254);
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "0..=254"
    )]
    let y = (yr & 0x807f_ffff) | ((ey as u32) << 23);
    (y, x)
}

/// Every pair of [`edge_inputs`], as `(y, x)` with `y` the outer loop: the
/// special values against each other and against every binade's edges, and
/// every exponent gap between two powers of 2 and their neighbours.
pub fn binary_edge_pairs() -> impl Iterator<Item = (u32, u32)> {
    edge_inputs().flat_map(|y| edge_inputs().map(move |x| (y, x)))
}

/// The pairs of the sampled two-argument digest that are not random: every
/// pair of the binade edges whose exponent field is that of `0`, the least
/// normals, 0.5, 1, 2, the largest finite values or `inf`.
fn binary_sample_edge_pairs() -> impl Iterator<Item = (u32, u32)> {
    let edges = || {
        edge_inputs()
            .filter(|bits| matches!((bits >> 23) & 0xff, 0 | 1 | 126 | 127 | 128 | 254 | 255))
    };
    edges().flat_map(move |y| edges().map(move |x| (y, x)))
}

/// How many of the [`binary_random_pair`]s the full two-argument digest covers.
pub const BINARY_RANDOM_ALL: u64 = 1 << 24;

/// How many of the [`binary_random_pair`]s the sampled two-argument digest covers.
pub const BINARY_RANDOM_SAMPLE: u64 = 1 << 14;

/// The digest of a two-argument function: FNV-1a over the little-endian bytes
/// of its outputs' bit patterns, first at the edge pairs, then at the first
/// random pairs. The full digest (`sample` false) takes every
/// [`binary_edge_pairs`] (about 2.4 million) and [`BINARY_RANDOM_ALL`] random
/// pairs; the sampled one takes the edge pairs of a few binades and
/// [`BINARY_RANDOM_SAMPLE`] random pairs. 2^64 inputs cannot be hashed, so
/// unlike a one-argument digest this one is not exhaustive; every pair it
/// covers is also checked against MPFR by `crmath-verify edges` and `random`.
pub fn digest_binary(func: &BinaryF32, sample: bool) -> u64 {
    let hash_pair = |hash, (y, x): (u32, u32)| {
        let r = (func.f)(f32::from_bits(y), f32::from_bits(x));
        fnv1a(hash, &r.to_bits().to_le_bytes())
    };
    if sample {
        let hash = binary_sample_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..BINARY_RANDOM_SAMPLE)
            .map(binary_random_pair)
            .fold(hash, hash_pair)
    } else {
        let hash = binary_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..BINARY_RANDOM_ALL)
            .map(binary_random_pair)
            .fold(hash, hash_pair)
    }
}

/// A function of an `f32` and an `i32` exponent under test, called as
/// `f(x, n)`.
pub struct PowiF32 {
    /// The path a caller writes, such as `f32::powi`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f32, i32) -> f32,
}

/// Every `(f32, i32)` function in the library, with each `_const` twin, which
/// must reproduce the plain function's digests.
pub const POWI_F32: &[PowiF32] = &[
    PowiF32 {
        name: "f32::powi",
        f: crmath::f32::powi,
    },
    PowiF32 {
        name: "f32::powi_const",
        f: crmath::f32::powi_const,
    },
];

/// The nonnegative exponents of [`powi_edge_pairs`], each taken with both
/// signs: the small ones, those around each power of 2 that changes the
/// powering, the ends of the binary64 path (32) and of the exact cases (15),
/// the exponent range of `f32`, and the extremes.
const POWI_EDGE_EXPONENTS: [i32; 32] = [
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
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    149,
    150,
    151,
    255,
    256,
    1000,
    65_535,
    65_536,
    1 << 24,
    (1 << 30) + 1,
    i32::MAX - 1,
    i32::MAX,
];

/// Every [`edge_inputs`] value against every exponent of
/// [`POWI_EDGE_EXPONENTS`] with either sign, and `i32::MIN`.
pub fn powi_edge_pairs() -> impl Iterator<Item = (u32, i32)> {
    let exponents = POWI_EDGE_EXPONENTS
        .iter()
        .flat_map(|&n| [n, -n])
        .filter(|&n| n != 0)
        .chain([0, i32::MIN]);
    let exponents: Vec<i32> = exponents.collect();
    edge_inputs().flat_map(move |x| exponents.clone().into_iter().map(move |n| (x, n)))
}

/// The pairs of the sampled `powi` digest that are not random: the edge pairs
/// whose exponent field is that of `0`, the least normals, 0.5, 1, 2, the
/// largest finite values or `inf`.
fn powi_sample_edge_pairs() -> impl Iterator<Item = (u32, i32)> {
    powi_edge_pairs()
        .filter(|(x, _)| matches!((x >> 23) & 0xff, 0 | 1 | 126 | 127 | 128 | 254 | 255))
}

/// The seed of [`powi_random_pair`].
const POWI_SEED: u64 = 0x0fed_cba9_8765_4321;

/// An exponent drawn uniformly, by `r`, from those that keep `|x|^n` within
/// about `2^±160`: `|n| < 160 / |e + (m - 1)|` for `|x| = m 2^e`, which is
/// within 0.09 of `log2|x|`. Every operation is correctly rounded, so every
/// target draws the same exponent.
fn powi_in_range_exponent(x: u32, r: u32) -> i32 {
    let ax = x & 0x7fff_ffff;
    let biased = (ax >> 23) & 0xff;
    let (e, frac) = if biased == 0 {
        // Subnormal or zero: |log2| > 126, a few exponents either way.
        (-127.0, 0.0)
    } else {
        (
            f64::from(biased) - 127.0,
            f64::from(ax & 0x007f_ffff) / 8_388_608.0,
        )
    };
    let lg = (e + frac).abs();
    let bound = if lg == 0.0 {
        2_147_483_647.0
    } else {
        (160.0 / lg).min(2_147_483_647.0)
    };
    let u = f64::from(r) / 2_147_483_648.0 - 1.0;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "within the i32 range by the bound"
    )]
    let n = (u * bound) as i32;
    n
}

/// The pseudo-random input pair `i` of `powi`, as `(x bits, n)`. `x` is
/// uniform over all bit patterns, except in the last quarter, and `n` is drawn
/// by quarter: uniform over `i32`; from -40 to 40; uniform among the exponents
/// that keep the result within about `2^±160`; and, for `x` replaced by one of
/// the 2^17 nearest `f32` values to 1 with the same sign, among its in-range
/// exponents, which reach into the millions.
///
/// `crmath-verify random` checks these same pairs against MPFR from index 0,
/// so the digests' random pairs are among the verified ones.
pub fn powi_random_pair(i: u64) -> (u32, i32) {
    let a = mix(i, POWI_SEED);
    let b = mix(i, POWI_SEED ^ 0x5555_5555_5555_5555);
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let x = a as u32;
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let r = b as u32;
    match (b >> 32) % 4 {
        #[allow(clippy::cast_possible_wrap, reason = "any i32")]
        0 => (x, r as i32),
        #[allow(clippy::cast_possible_wrap, reason = "r % 81 < 81")]
        1 => (x, (r % 81) as i32 - 40),
        2 => (x, powi_in_range_exponent(x, r)),
        _ => {
            #[allow(clippy::cast_possible_truncation, reason = "under 2^16")]
            let k = ((b >> 34) % (1 << 16)) as u32 + 1;
            let near = if (b >> 50) & 1 == 0 {
                0x3f80_0000 + k
            } else {
                0x3f80_0000 - k
            };
            let near = near | (x & 0x8000_0000);
            (near, powi_in_range_exponent(near, r))
        }
    }
}

/// How many of the [`powi_random_pair`]s the full `powi` digest covers.
pub const POWI_RANDOM_ALL: u64 = 1 << 24;

/// How many of the [`powi_random_pair`]s the sampled `powi` digest covers.
pub const POWI_RANDOM_SAMPLE: u64 = 1 << 14;

/// The digest of an `(f32, i32)` function, as [`digest_binary`]'s: FNV-1a
/// over its outputs at the edge pairs, then at the first random pairs; all
/// of [`powi_edge_pairs`] and [`POWI_RANDOM_ALL`] random pairs for the full
/// digest, and a few binades' edge pairs and [`POWI_RANDOM_SAMPLE`] random
/// pairs for the sampled one.
pub fn digest_powi(func: &PowiF32, sample: bool) -> u64 {
    let hash_pair = |hash, (x, n): (u32, i32)| {
        let r = (func.f)(f32::from_bits(x), n);
        fnv1a(hash, &r.to_bits().to_le_bytes())
    };
    if sample {
        let hash = powi_sample_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..POWI_RANDOM_SAMPLE)
            .map(powi_random_pair)
            .fold(hash, hash_pair)
    } else {
        let hash = powi_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..POWI_RANDOM_ALL)
            .map(powi_random_pair)
            .fold(hash, hash_pair)
    }
}

/// `pow` and its `const` twin, called as `f(x, y)`, with their own corpus:
/// [`pow_edge_pairs`] and [`pow_random_pair`].
pub const POW_F32: &[BinaryF32] = &[
    BinaryF32 {
        name: "f32::pow",
        f: crmath::f32::pow,
    },
    BinaryF32 {
        name: "f32::pow_const",
        f: crmath::f32::pow_const,
    },
];

/// The exponents of [`pow_edge_pairs`], as bits: the special values, small
/// integers both odd and even, the halves, quarters and eighths whose roots
/// can be exact, the largest odd and smallest even integers above `2^23`,
/// the extremes, and values whose `|x|^y` crosses the `f32` range for `x`
/// near 2 or near 1.
const POW_EDGE_EXPONENTS: [f32; 32] = [
    0.0,
    f32::INFINITY,
    f32::NAN,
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
    1.0 / 3.0,
    2.5,
    8_388_607.0,
    8_388_609.0,
    16_777_216.0,
    f32::MAX,
    f32::MIN_POSITIVE,
    1e-45,
    1e-30,
    127.0,
    128.0,
    149.0,
    150.0,
    1_000_000.0,
    1e30,
    0.1,
    core::f32::consts::PI,
];

/// The `f32` bits of `m 2^e`, if it is an `f32` value (subnormal included).
fn f32_of(m: u64, e: i32) -> Option<u32> {
    let v = m as f64 * 2.0_f64.powi(e);
    #[allow(clippy::cast_possible_truncation, reason = "checked to be exact")]
    let r = v as f32;
    (r != 0.0 && r.is_finite() && f64::from(r) == v).then_some(r.to_bits())
}

/// Every `(x, y, r)` with `r = x^y` exact or halfway between two `f32`
/// values and between about `2^-160` and `2^140`, for positive `x`, as the
/// bits of `x` and `y` and `r` itself, a binary64 number: powers of 2 to every
/// dyadic `y` that keeps `E y` an integer, odd `M` to the integer powers with
/// `M^n < 2^25`, and perfect `2^f`-th powers `N^(2^f)` to `Y/2^f` with
/// `N^Y < 2^25`. `crmath-verify exact` checks these against MPFR, with their
/// neighbours; `cargo test` checks them against `r` rounded once.
pub fn pow_exact_pairs() -> Vec<(u32, u32, f64)> {
    let mut out = Vec::new();
    // x = 2^e: y = s/e for every integer s with e y = s in range, where s/e
    // is an f32 value.
    for e in -149..=127_i32 {
        if e == 0 {
            continue;
        }
        let x = f32_of(1, e).unwrap_or(0);
        for s in -160..=140_i32 {
            let y = f64::from(s) / f64::from(e);
            #[allow(clippy::cast_possible_truncation, reason = "checked to be exact")]
            let yf = y as f32;
            if f64::from(yf) == y && y != 0.0 && y * f64::from(e) == f64::from(s) {
                out.push((x, yf.to_bits(), 2.0_f64.powi(s)));
            }
        }
    }
    // x = M 2^e for odd M >= 3, y = n with 2 <= n and M^n < 2^25.
    for m in (3_u64..1 << 13).step_by(2) {
        for n in 2..=15_u32 {
            let Some(p) = m.checked_pow(n).filter(|&p| p < 1 << 25) else {
                break;
            };
            let bits = 64 - i32::try_from(p.leading_zeros()).unwrap_or(0);
            #[allow(clippy::cast_possible_wrap, reason = "n <= 15")]
            let ni = n as i32;
            for e in -200..=200_i32 {
                // The result p 2^(e n) has its top bit at bits - 1 + e n.
                let top = bits - 1 + e * ni;
                if !(-160..=140).contains(&top) {
                    continue;
                }
                if let Some(x) = f32_of(m, e) {
                    #[allow(clippy::cast_precision_loss, reason = "n <= 15 and p < 2^25")]
                    out.push((x, (n as f32).to_bits(), p as f64 * 2.0_f64.powi(e * ni)));
                }
            }
        }
    }
    // Roots: x = N^(2^f) 2^(2^f e), y = Y/2^f with Y odd, N^Y < 2^25.
    for f in 1..=3_u32 {
        let k = 1_u32 << f;
        for root in (3_u64..1 << 12).step_by(2) {
            let Some(m) = root.checked_pow(k).filter(|&m| m < 1 << 24) else {
                break;
            };
            for y_num in (1_u32..64).step_by(2) {
                let Some(p) = root.checked_pow(y_num).filter(|&p| p < 1 << 25) else {
                    break;
                };
                let bits = 64 - i32::try_from(p.leading_zeros()).unwrap_or(0);
                #[allow(clippy::cast_possible_wrap, reason = "y_num < 64")]
                let yi = y_num as i32;
                for e in -100..=100_i32 {
                    let top = bits - 1 + e * yi;
                    if !(-160..=140).contains(&top) {
                        continue;
                    }
                    #[allow(clippy::cast_possible_wrap, reason = "k <= 8")]
                    let ki = k as i32;
                    if let Some(x) = f32_of(m, e * ki) {
                        #[allow(clippy::cast_precision_loss, reason = "exact")]
                        let y = y_num as f32 / k as f32;
                        #[allow(clippy::cast_precision_loss, reason = "p < 2^25")]
                        out.push((x, y.to_bits(), p as f64 * 2.0_f64.powi(e * yi)));
                    }
                }
            }
        }
    }
    out
}

/// Every [`edge_inputs`] value of `x` against every exponent of
/// [`POW_EDGE_EXPONENTS`] with either sign, as `(x, y)` bits.
pub fn pow_edge_pairs() -> impl Iterator<Item = (u32, u32)> {
    let exponents: Vec<u32> = POW_EDGE_EXPONENTS
        .iter()
        .flat_map(|&y| [y.to_bits(), (-y).to_bits()])
        .collect();
    edge_inputs().flat_map(move |x| exponents.clone().into_iter().map(move |y| (x, y)))
}

/// The pairs of the sampled `pow` digest that are not random: the edge pairs
/// whose `x` has the exponent field of `0`, the least normals, 0.5, 1, 2, the
/// largest finite values or `inf`.
fn pow_sample_edge_pairs() -> impl Iterator<Item = (u32, u32)> {
    pow_edge_pairs()
        .filter(|(x, _)| matches!((x >> 23) & 0xff, 0 | 1 | 126 | 127 | 128 | 254 | 255))
}

/// The seed of [`pow_random_pair`].
const POW_SEED: u64 = 0x7766_5544_3322_1100;

/// A `y` drawn uniformly, by `r`, from those that keep `|x|^y` within about
/// `2^±160`, as `f32` bits: `|y| < 160 / |e + (m - 1)|` for `|x| = m 2^e`,
/// which is within 0.09 of `log2|x|`. Every operation is correctly rounded,
/// so every target draws the same `y`.
fn pow_in_range_exponent(x: u32, r: u32) -> u32 {
    let ax = x & 0x7fff_ffff;
    let biased = (ax >> 23) & 0xff;
    let (e, frac) = if biased == 0 {
        (-127.0, 0.0)
    } else {
        (
            f64::from(biased) - 127.0,
            f64::from(ax & 0x007f_ffff) / 8_388_608.0,
        )
    };
    let lg = (e + frac).abs();
    let bound = if lg == 0.0 { 1e30 } else { 160.0 / lg };
    let u = f64::from(r) / 2_147_483_648.0 - 1.0;
    #[allow(clippy::cast_possible_truncation, reason = "rounding to f32")]
    let y = (u * bound) as f32;
    y.to_bits()
}

/// The pseudo-random input pair `i` of `pow`, as `(x, y)` bits, by quarter:
/// both uniform over all bit patterns; `x` uniform and `y` uniform among the
/// exponents that keep the result within about `2^±160`; `x` among the 2^17
/// nearest `f32` values to `±1` with such a `y`, which reaches into the
/// billions; and `x = ±M 2^E` for a small integer `M` and `|E| < 32` with
/// `y = ±n/2^f` for `n <= 40` and `f <= 3`, where exact and halfway results
/// lie.
///
/// `crmath-verify random` checks these same pairs against MPFR from index 0,
/// so the digests' random pairs are among the verified ones.
pub fn pow_random_pair(i: u64) -> (u32, u32) {
    let a = mix(i, POW_SEED);
    let b = mix(i, POW_SEED ^ 0x5555_5555_5555_5555);
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let x = a as u32;
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    let r = b as u32;
    match (b >> 32) % 4 {
        0 => (x, r),
        1 => (x, pow_in_range_exponent(x, r)),
        2 => {
            #[allow(clippy::cast_possible_truncation, reason = "under 2^16")]
            let k = ((b >> 34) % (1 << 16)) as u32 + 1;
            let near = if (b >> 50) & 1 == 0 {
                0x3f80_0000 + k
            } else {
                0x3f80_0000 - k
            };
            let near = near | (x & 0x8000_0000);
            (near, pow_in_range_exponent(near, r))
        }
        _ => {
            #[allow(clippy::cast_possible_truncation, reason = "under 2^12")]
            let m = ((a >> 32) % 4095) as u32 + 1;
            #[allow(clippy::cast_possible_truncation, reason = "under 64")]
            let e = ((a >> 44) % 63) as i32 - 31;
            #[allow(clippy::cast_precision_loss, reason = "m < 2^12, exact")]
            let xv = m as f32 * pow2_f32(e);
            let xv = if (a >> 50) & 1 == 0 { xv } else { -xv };
            #[allow(clippy::cast_precision_loss, reason = "under 41, exact")]
            let n = (r % 41) as f32;
            let f = (r >> 8) % 4;
            #[allow(clippy::cast_possible_wrap, reason = "f <= 3")]
            let yv = n * pow2_f32(-(f as i32));
            let yv = if (r >> 12) & 1 == 0 { yv } else { -yv };
            (xv.to_bits(), yv.to_bits())
        }
    }
}

/// `2^e` for `-126 <= e <= 127`, exactly.
fn pow2_f32(e: i32) -> f32 {
    #[allow(clippy::cast_sign_loss, reason = "1 <= e + 127 <= 254")]
    f32::from_bits(((e + 127) as u32) << 23)
}

/// How many of the [`pow_random_pair`]s the full `pow` digest covers.
pub const POW_RANDOM_ALL: u64 = 1 << 24;

/// How many of the [`pow_random_pair`]s the sampled `pow` digest covers.
pub const POW_RANDOM_SAMPLE: u64 = 1 << 14;

/// The digest of `pow` or its twin, as [`digest_binary`]'s but over
/// [`pow_edge_pairs`] and [`pow_random_pair`].
pub fn digest_pow(func: &BinaryF32, sample: bool) -> u64 {
    let hash_pair = |hash, (x, y): (u32, u32)| {
        let r = (func.f)(f32::from_bits(x), f32::from_bits(y));
        fnv1a(hash, &r.to_bits().to_le_bytes())
    };
    if sample {
        let hash = pow_sample_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..POW_RANDOM_SAMPLE)
            .map(pow_random_pair)
            .fold(hash, hash_pair)
    } else {
        let hash = pow_edge_pairs().fold(FNV_OFFSET, hash_pair);
        (0..POW_RANDOM_ALL)
            .map(pow_random_pair)
            .fold(hash, hash_pair)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_matches_reference_vectors() {
        assert_eq!(fnv1a(FNV_OFFSET, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(FNV_OFFSET, b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(FNV_OFFSET, b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn every_function_has_its_hard_cases() {
        for func in UNARY_F32 {
            let cases: Vec<u32> = hard_cases(func.hard_cases).collect();
            assert_eq!(cases.len(), 128, "{}", func.name);
            assert!(cases.is_sorted(), "{}", func.name);
        }
    }

    #[test]
    fn binary_pairs() {
        assert_eq!(binary_edge_pairs().count(), 1536 * 1536);
        assert_eq!(binary_sample_edge_pairs().count(), 42 * 42);
        // The generator is shared with `crmath-verify random`; its pairs must
        // not change, or the digests would cover unverified pairs.
        assert_eq!(binary_random_pair(0), (0x4f86_a00b, 0xcffd_f6be));
    }

    #[test]
    fn powi_pairs() {
        assert_eq!(powi_edge_pairs().count(), 1536 * 64);
        assert!((0..4096).any(|i| powi_random_pair(i).1.unsigned_abs() > 1_000_000));
        // Shared with `crmath-verify random`; it must not change, as for the
        // binary pairs.
        assert_eq!(powi_random_pair(0), (0x2ea2_5288, 12));
    }

    #[test]
    fn pow_pairs() {
        assert_eq!(pow_edge_pairs().count(), 1536 * 64);
        // Every kind of pair occurs, including exact results.
        let pairs: Vec<(u32, u32)> = (0..4096).map(pow_random_pair).collect();
        assert!(pairs.iter().any(|&(x, y)| {
            let (x, y) = (f32::from_bits(x), f32::from_bits(y));
            x.abs() > 0.999 && x.abs() < 1.001 && y.abs() > 1e6
        }));
        assert!(pairs.iter().any(|&(x, y)| {
            let r = crmath::f32::pow(f32::from_bits(x), f32::from_bits(y));
            f32::from_bits(y).fract() != 0.0 && r.is_finite() && r != 0.0 && r.fract() == 0.0
        }));
        // Shared with `crmath-verify random`; it must not change.
        assert_eq!(pow_random_pair(0), (0x3da8_3341, 0xc18b_7ce3));
    }
}
