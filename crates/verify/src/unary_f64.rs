//! Checks of the one-argument `f64` functions against MPFR.
//!
//! 2^64 inputs cannot be enumerated, so there are four kinds of run:
//!
//! - `random <count>`: the first `count` of the reproducible pseudo-random
//!   inputs of [`f64_random_input`], which `crmath-digest` hashes a prefix of,
//!   folded into the function's [`Domain`].
//! - `edges`: every input of [`f64_edge_inputs`], which `crmath-digest`
//!   hashes too.
//! - `worst <file>`: every input of a CORE-MATH worst-case list
//!   (`src/binary64/<function>/<function>.wc` in its repository), the inputs
//!   whose results lie nearest a midpoint between two `f64` values. For a
//!   base-2 logarithm, whose hard cases repeat in every binade (`log2(2^k x)`
//!   is `log2(x) + k`), each input is also checked at every exact scaling by
//!   a power of 2, as CORE-MATH's own checks do.
//! - `hard-cases <file>`: ranks the inputs of such a list by the distance of
//!   their results from a midpoint, and writes the nearest of each function
//!   to `goldens/f64-unary-hard.txt`, which `crmath-digest` hashes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

use crmath_digest::{f64_edge_inputs, f64_random_input};
use rug::Float;
use rug::float::Round;
use rug::ops::AssignRound as _;

/// A one-argument `f64` function and its MPFR reference.
pub struct UnaryF64 {
    pub name: &'static str,
    f: fn(f64) -> f64,
    /// Applies the function to `w` in place, rounding to `w`'s precision, and
    /// returns MPFR's ternary value.
    reference: fn(&mut Float) -> std::cmp::Ordering,
    /// Whether the function's worst cases repeat under scaling of the input by
    /// powers of 2, so that a worst-case list gives one per significand.
    scaled_worst: bool,
    /// Where the random run's inputs are drawn.
    domain: Domain,
}

/// Where a function's random run draws its inputs: those of
/// [`f64_random_input`] mostly lie outside a narrow domain such as
/// `asin`'s, so there they are folded into it.
#[derive(Clone, Copy)]
enum Domain {
    /// Every input of [`f64_random_input`] as it is.
    All,
    /// Those of [`f64_random_input`] folded into `[-1, 1]` by [`fold_unit`].
    Unit,
}

/// `x` folded into `[-1, 1]`: NaN and `|x| <= 1` as they are, and beyond
/// them the 52 fraction bits of `x` as a fraction, `frac 2^-52`, with the
/// sign of `x`. Most of [`f64_random_input`]'s inputs beyond 1 become
/// uniform in `(-1, 1)`, and those just above 1 become small.
fn fold_unit(bits: u64) -> u64 {
    const SIGN: u64 = 1 << 63;
    const FRAC: u64 = (1 << 52) - 1;
    let x = f64::from_bits(bits);
    if x.is_nan() || x.abs() <= 1.0 {
        return bits;
    }
    #[allow(clippy::cast_precision_loss, reason = "52 bits, exact")]
    let fraction = (bits & FRAC) as f64 * (1.0 / 4_503_599_627_370_496.0);
    fraction.to_bits() | (bits & SIGN)
}

pub const UNARY_F64: &[UnaryF64] = &[
    UnaryF64 {
        name: "f64::exp2",
        f: crmath::f64::exp2,
        reference: |w| w.exp2_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp2_const",
        f: crmath::f64::exp2_const,
        reference: |w| w.exp2_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp",
        f: crmath::f64::exp,
        reference: |w| w.exp_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp_const",
        f: crmath::f64::exp_const,
        reference: |w| w.exp_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp10",
        f: crmath::f64::exp10,
        reference: |w| w.exp10_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp10_const",
        f: crmath::f64::exp10_const,
        reference: |w| w.exp10_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp_m1",
        f: crmath::f64::exp_m1,
        reference: |w| w.exp_m1_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::exp_m1_const",
        f: crmath::f64::exp_m1_const,
        reference: |w| w.exp_m1_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::log2",
        f: crmath::f64::log2,
        reference: |w| w.log2_round(Round::Nearest),
        scaled_worst: true,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::log2_const",
        f: crmath::f64::log2_const,
        reference: |w| w.log2_round(Round::Nearest),
        scaled_worst: true,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::ln",
        f: crmath::f64::ln,
        reference: |w| w.ln_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::ln_const",
        f: crmath::f64::ln_const,
        reference: |w| w.ln_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::ln_1p",
        f: crmath::f64::ln_1p,
        reference: |w| w.ln_1p_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::ln_1p_const",
        f: crmath::f64::ln_1p_const,
        reference: |w| w.ln_1p_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::log10",
        f: crmath::f64::log10,
        reference: |w| w.log10_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::log10_const",
        f: crmath::f64::log10_const,
        reference: |w| w.log10_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cbrt",
        f: crmath::f64::cbrt,
        reference: |w| w.cbrt_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cbrt_const",
        f: crmath::f64::cbrt_const,
        reference: |w| w.cbrt_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sqrt",
        f: crmath::f64::sqrt,
        reference: |w| w.sqrt_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sqrt_const",
        f: crmath::f64::sqrt_const,
        reference: |w| w.sqrt_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin",
        f: crmath::f64::sin,
        reference: |w| w.sin_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_const",
        f: crmath::f64::sin_const,
        reference: |w| w.sin_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cos",
        f: crmath::f64::cos,
        reference: |w| w.cos_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cos_const",
        f: crmath::f64::cos_const,
        reference: |w| w.cos_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_cos.0",
        f: |x| crmath::f64::sin_cos(x).0,
        reference: |w| w.sin_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_cos_const.0",
        f: |x| crmath::f64::sin_cos_const(x).0,
        reference: |w| w.sin_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_cos.1",
        f: |x| crmath::f64::sin_cos(x).1,
        reference: |w| w.cos_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_cos_const.1",
        f: |x| crmath::f64::sin_cos_const(x).1,
        reference: |w| w.cos_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::tan",
        f: crmath::f64::tan,
        reference: |w| w.tan_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::tan_const",
        f: crmath::f64::tan_const,
        reference: |w| w.tan_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_pi",
        f: crmath::f64::sin_pi,
        reference: |w| w.sin_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sin_pi_const",
        f: crmath::f64::sin_pi_const,
        reference: |w| w.sin_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cos_pi",
        f: crmath::f64::cos_pi,
        reference: |w| w.cos_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cos_pi_const",
        f: crmath::f64::cos_pi_const,
        reference: |w| w.cos_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::tan_pi",
        f: crmath::f64::tan_pi,
        reference: |w| w.tan_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::tan_pi_const",
        f: crmath::f64::tan_pi_const,
        reference: |w| w.tan_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::atan",
        f: crmath::f64::atan,
        reference: |w| w.atan_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::atan_const",
        f: crmath::f64::atan_const,
        reference: |w| w.atan_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::atan_pi",
        f: crmath::f64::atan_pi,
        reference: |w| w.atan_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::atan_pi_const",
        f: crmath::f64::atan_pi_const,
        reference: |w| w.atan_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::asin",
        f: crmath::f64::asin,
        reference: |w| w.asin_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::asin_const",
        f: crmath::f64::asin_const,
        reference: |w| w.asin_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::acos",
        f: crmath::f64::acos,
        reference: |w| w.acos_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::acos_const",
        f: crmath::f64::acos_const,
        reference: |w| w.acos_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::asin_pi",
        f: crmath::f64::asin_pi,
        reference: |w| w.asin_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::asin_pi_const",
        f: crmath::f64::asin_pi_const,
        reference: |w| w.asin_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::acos_pi",
        f: crmath::f64::acos_pi,
        reference: |w| w.acos_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::acos_pi_const",
        f: crmath::f64::acos_pi_const,
        reference: |w| w.acos_pi_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::sinh",
        f: crmath::f64::sinh,
        reference: |w| w.sinh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::sinh_const",
        f: crmath::f64::sinh_const,
        reference: |w| w.sinh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cosh",
        f: crmath::f64::cosh,
        reference: |w| w.cosh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::cosh_const",
        f: crmath::f64::cosh_const,
        reference: |w| w.cosh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::tanh",
        f: crmath::f64::tanh,
        reference: |w| w.tanh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::tanh_const",
        f: crmath::f64::tanh_const,
        reference: |w| w.tanh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::asinh",
        f: crmath::f64::asinh,
        reference: |w| w.asinh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::asinh_const",
        f: crmath::f64::asinh_const,
        reference: |w| w.asinh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::acosh",
        f: crmath::f64::acosh,
        reference: |w| w.acosh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::acosh_const",
        f: crmath::f64::acosh_const,
        reference: |w| w.acosh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::All,
    },
    UnaryF64 {
        name: "f64::atanh",
        f: crmath::f64::atanh,
        reference: |w| w.atanh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
    UnaryF64 {
        name: "f64::atanh_const",
        f: crmath::f64::atanh_const,
        reference: |w| w.atanh_round(Round::Nearest),
        scaled_worst: false,
        domain: Domain::Unit,
    },
];

/// How many mismatches to print per function before only counting them.
const SHOW: usize = 20;

/// How many hard cases to keep per function.
const HARD_CASES: usize = 128;

/// MPFR's correctly rounded result, made IEEE-subnormal with the first
/// rounding's direction, so no double rounding occurs. `w` has 53 bits.
fn reference(func: &UnaryF64, x: f64, w: &mut Float) -> f64 {
    w.assign_round(x, Round::Nearest);
    let dir = (func.reference)(w);
    w.subnormalize_ieee_round(dir, Round::Nearest);
    w.to_f64()
}

/// Equal bits, or both NaN (MPFR does not model NaN bits; the library's unit
/// tests check them).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Checks `func` on `count` inputs, `input(i)` for `i` in `0..count`, on
/// `threads` threads, and prints the outcome.
fn check(
    func: &UnaryF64,
    label: &str,
    count: u64,
    input: &(dyn Fn(u64) -> u64 + Sync),
    threads: usize,
) -> bool {
    const CHUNK: u64 = 1 << 16;
    let started = Instant::now();
    let next = AtomicU64::new(0);
    let mismatches = AtomicU64::new(0);
    let shown: Mutex<Vec<(u64, f64, f64)>> = Mutex::new(Vec::new());
    let done = AtomicUsize::new(0);
    let chunks = count.div_ceil(CHUNK);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(53);
                loop {
                    let chunk = next.fetch_add(1, AtomicOrdering::Relaxed);
                    if chunk >= chunks {
                        break;
                    }
                    for i in chunk * CHUNK..((chunk + 1) * CHUNK).min(count) {
                        let bits = input(i);
                        let x = f64::from_bits(bits);
                        let got = (func.f)(x);
                        let want = reference(func, x, &mut w);
                        if !same(got, want) {
                            mismatches.fetch_add(1, AtomicOrdering::Relaxed);
                            let mut list = shown.lock().unwrap_or_else(|e| e.into_inner());
                            if list.len() < SHOW {
                                list.push((bits, got, want));
                            }
                        }
                    }
                    let n = done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if n.is_multiple_of(2048) {
                        eprintln!(
                            "  {} {label}: {n}/{chunks} chunks, {:.0} s",
                            func.name,
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    let bad = mismatches.load(AtomicOrdering::Relaxed);
    let mut list = shown.into_inner().unwrap_or_else(|e| e.into_inner());
    list.sort_by_key(|m| m.0);
    for (bits, got, want) in &list {
        println!(
            "  x = {:e} (0x{bits:016x}): got {got:e} (0x{:016x}), want {want:e} (0x{:016x})",
            f64::from_bits(*bits),
            got.to_bits(),
            want.to_bits()
        );
    }
    let secs = started.elapsed().as_secs_f64();
    if bad == 0 {
        println!(
            "ok   {} {label}: {count} inputs correctly rounded ({secs:.0} s)",
            func.name
        );
        true
    } else {
        println!(
            "FAIL {} {label}: {bad} of {count} inputs misrounded ({secs:.0} s)",
            func.name
        );
        false
    }
}

/// The first `count` inputs of [`f64_random_input`], folded into each
/// function's [`Domain`].
pub fn random(funcs: &[&UnaryF64], count: u64, threads: usize) -> bool {
    let mut ok = true;
    for func in funcs {
        ok &= match func.domain {
            Domain::All => check(func, "random", count, &f64_random_input, threads),
            Domain::Unit => check(
                func,
                "random",
                count,
                &|i| fold_unit(f64_random_input(i)),
                threads,
            ),
        };
    }
    ok
}

/// Every input of [`f64_edge_inputs`].
pub fn edges(funcs: &[&UnaryF64], threads: usize) -> bool {
    let inputs: Vec<u64> = f64_edge_inputs().collect();
    let count = inputs.len() as u64;
    let input = |i: u64| inputs[usize::try_from(i).unwrap_or(usize::MAX)];
    let mut ok = true;
    for func in funcs {
        ok &= check(func, "edges", count, &input, threads);
    }
    ok
}

/// The binary64 numbers on either side of a C99 hexadecimal floating-point
/// literal's value (such as `-0x1.0ccp+10`; the binary exponent may be left
/// out, as in `0x1`), nearer zero first: the value twice if it is one, and otherwise its
/// truncation and the next number away from zero. `None` if the literal is
/// malformed, or if its value reaches `2^1024`.
pub fn parse_hex_bracket(text: &str) -> Option<(f64, f64)> {
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))?;
    let (digits, exp) = rest.split_once(['p', 'P']).unwrap_or((rest, "0"));
    let mut exp: i64 = exp.parse().ok()?;
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    let mut m: u128 = 0;
    for c in int.chars().chain(frac.chars()) {
        m = m.checked_mul(16)? + u128::from(c.to_digit(16)?);
    }
    exp -= 4 * i64::try_from(frac.len()).ok()?;
    if m == 0 {
        let zero = if negative { -0.0 } else { 0.0 };
        return Some((zero, zero));
    }
    // Reduce m to at most 53 bits and raise exp to at least -1074, noting
    // whether any dropped bit was set.
    let mut inexact = false;
    while m >= 1 << 53 || exp < -1074 {
        inexact |= m & 1 != 0;
        m >>= 1;
        exp += 1;
    }
    let value = |m: u128| -> Option<f64> {
        if 128 - i64::from(m.leading_zeros()) + exp > 1024 {
            return None;
        }
        #[allow(clippy::cast_precision_loss, reason = "m <= 2^53, exact")]
        let mut x = m as f64;
        // Scale in steps of at most 2^1000, which keep the intermediate
        // values normal; the last step is exact as the value is a binary64
        // number.
        let step = |e: i64| f64::from_bits(u64::try_from(e + 1023).unwrap_or(0) << 52);
        let mut left = exp;
        while left != 0 {
            let e = left.clamp(-1000, 1000);
            x *= step(e);
            left -= e;
        }
        Some(if negative { -x } else { x })
    };
    let lo = value(m)?;
    let hi = if inexact { value(m + 1)? } else { lo };
    Some((lo, hi))
}

/// The binary64 numbers a token of a CORE-MATH worst-case list stands for,
/// as bits, nearer zero first: a special value (`0`, `1`, `inf`, `nan`,
/// `snan`, signed or not), a hexadecimal literal, or a decimal number (rounded
/// to nearest, as C's `strtod` reads it). A hexadecimal literal between two
/// binary64 numbers (the lists' threshold values) gives both, which include
/// the one `strtod` would read; any other token gives one number twice.
pub fn parse_token(token: &str) -> Option<(u64, u64)> {
    let (sign, word) = match token.strip_prefix('-') {
        Some(word) => (1 << 63, word),
        None => (0, token.strip_prefix('+').unwrap_or(token)),
    };
    let special = match word {
        "0" => Some(0),
        "1" => Some(1.0_f64.to_bits()),
        "inf" => Some(0x7ff0_0000_0000_0000),
        "nan" => Some(0x7ff8_0000_0000_0000),
        "snan" => Some(0x7ff4_0000_0000_0000),
        _ => None,
    };
    if let Some(bits) = special {
        return Some((sign | bits, sign | bits));
    }
    parse_hex_bracket(token)
        .or_else(|| token.parse::<f64>().ok().map(|x| (x, x)))
        .map(|(lo, hi)| (lo.to_bits(), hi.to_bits()))
}

/// The inputs of a CORE-MATH worst-case list: every line's first token, as
/// [`parse_token`] reads it, both numbers where it gives two; comments are
/// skipped.
fn read_list(path: &Path) -> Result<Vec<u64>, String> {
    let text = std::fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let token = line.split_whitespace().next().unwrap_or("");
        match parse_token(token) {
            Some((lo, hi)) => {
                out.push(lo);
                if hi != lo {
                    out.push(hi);
                }
            }
            None => {
                return Err(format!(
                    "{}:{}: cannot parse `{token}`",
                    path.display(),
                    n + 1
                ));
            }
        }
    }
    Ok(out)
}

/// How many scalings [`scaling`] numbers: one per normal exponent field, and
/// up to 52 subnormal ones.
const SCALINGS: u64 = 2046 + 52;

/// Scaling `j` (in `0..SCALINGS`) of the positive finite nonzero `bits` by a
/// power of 2: the same significand with exponent field `j + 1` for
/// `j < 2046`, and otherwise the subnormal `odd 2^k`, `k = j - 2046`, for its
/// odd part `odd` where that is below `2^52`, else the input itself. Other
/// inputs are returned as they are.
fn scaling(bits: u64, j: u64) -> u64 {
    let x = f64::from_bits(bits);
    if !(x.is_finite() && x > 0.0) {
        return bits;
    }
    let field = bits >> 52;
    let sig = if field == 0 {
        bits
    } else {
        (bits & ((1 << 52) - 1)) | (1 << 52)
    };
    let odd = sig >> sig.trailing_zeros();
    let width = u64::from(64 - odd.leading_zeros());
    if j < 2046 {
        // The odd significand shifted to bit 52, its implicit bit dropped.
        let normal = (odd << (53 - width)) & ((1 << 52) - 1);
        ((j + 1) << 52) | normal
    } else if j - 2046 + width <= 52 {
        odd << (j - 2046)
    } else {
        bits
    }
}

/// Every input of the worst-case list at `path`, and for functions whose
/// worst cases repeat in every binade, every exact scaling of each.
pub fn worst(funcs: &[&UnaryF64], path: &Path, threads: usize) -> bool {
    let list = match read_list(path) {
        Ok(list) => list,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };
    let len = list.len() as u64;
    let at = |i: u64| list[usize::try_from(i).unwrap_or(usize::MAX)];
    let plain = |i: u64| at(i);
    let scaled = |i: u64| scaling(at(i / SCALINGS), i % SCALINGS);
    let mut ok = true;
    for func in funcs {
        ok &= if func.scaled_worst {
            check(func, "worst, scaled", len * SCALINGS, &scaled, threads)
        } else {
            check(func, "worst", len, &plain, threads)
        };
    }
    ok
}

/// The distance of `func(x)` from the nearest midpoint between two adjacent
/// `f64` values, in units in the last place, or `None` past the overflow
/// threshold. `w` has ample precision (several hundred bits).
fn midpoint_distance(func: &UnaryF64, x: f64, w: &mut Float) -> Option<f64> {
    w.assign_round(x, Round::Nearest);
    let _ = (func.reference)(w);
    // w = m 2^exp with 0.5 <= |m| < 1.
    let exp = w.get_exp()?;
    if exp > 1024 {
        return None;
    }
    let ulp_exp = (exp - 53).max(-1074);
    // Scaling by a power of 2, the fractional part, subtracting 1/2 and the
    // absolute value are all exact.
    *w >>= ulp_exp;
    w.abs_mut();
    w.fract_mut();
    *w -= 0.5;
    w.abs_mut();
    Some(w.to_f64())
}

fn hard_cases_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../goldens/f64-unary-hard.txt")
}

/// Ranks the inputs of the worst-case list at `path` for each function, and
/// rewrites its lines of `goldens/f64-unary-hard.txt` with the [`HARD_CASES`]
/// nearest a midpoint, one per sign and significand.
pub fn write_hard_cases(funcs: &[&UnaryF64], path: &Path) -> bool {
    let list = match read_list(path) {
        Ok(list) => list,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };
    let out_path = hard_cases_path();
    let text = std::fs::read_to_string(&out_path).unwrap_or_default();
    let mut lines: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        if let Some(name) = line.split_whitespace().next() {
            lines
                .entry(name.to_owned())
                .or_default()
                .push(line.to_owned());
        }
    }
    let mut w = Float::new(320);
    for func in funcs {
        let mut found: Vec<(u64, f64)> = list
            .iter()
            .filter_map(|&bits| {
                midpoint_distance(func, f64::from_bits(bits), &mut w).map(|d| (bits, d))
            })
            .collect();
        found.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut seen = std::collections::BTreeSet::new();
        found.retain(|c| seen.len() < HARD_CASES && seen.insert(c.0 & !(0x7ff << 52)));
        let nearest = found.first().map_or(f64::NAN, |c| c.1.log2());
        let farthest = found.last().map_or(f64::NAN, |c| c.1.log2());
        println!(
            "{}: {} of {} listed inputs, 2^{nearest:.1} to 2^{farthest:.1} ulp from a midpoint",
            func.name,
            found.len(),
            list.len()
        );
        found.sort_by_key(|c| c.0);
        lines.insert(
            func.name.to_owned(),
            found
                .iter()
                .map(|(bits, d)| format!("{} {bits:016x} {:.1}", func.name, d.log2()))
                .collect(),
        );
    }
    let mut out = String::from(
        "# For each one-argument f64 function, the inputs whose exact results lie\n\
         # nearest a midpoint between adjacent f64 values, one per sign and\n\
         # significand: `<function> <input bits> <log2 of the distance, in units\n\
         # in the last place>`. Chosen with MPFR by `cargo run --release -p\n\
         # crmath-verify -- hard-cases <list> <f64::name>` from CORE-MATH's lists\n\
         # of worst cases (src/binary64/<function>/<function>.wc, MIT license;\n\
         # see THIRD-PARTY-NOTICES.md). crmath-digest adds them to its digests.\n",
    );
    for line in lines.values().flatten() {
        out.push_str(line);
        out.push('\n');
    }
    if let Err(err) = std::fs::write(&out_path, out) {
        eprintln!("cannot write {}: {err}", out_path.display());
        return false;
    }
    println!("wrote {}", out_path.display());
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The literal's value if it is exactly a binary64 number.
    fn parse_hex(text: &str) -> Option<f64> {
        match parse_hex_bracket(text)? {
            (lo, hi) if lo.to_bits() == hi.to_bits() => Some(lo),
            _ => None,
        }
    }

    #[test]
    fn hex_literals() {
        assert_eq!(parse_hex("0x1p+10"), Some(1024.0));
        assert_eq!(parse_hex("-0x1.0ccp+10"), Some(-1075.0));
        assert_eq!(
            parse_hex("0x1.fffffffffffffp+9"),
            Some(1024.0 - 2f64.powi(-43))
        );
        assert_eq!(parse_hex("0x1p-1074"), Some(f64::from_bits(1)));
        assert_eq!(parse_hex("0x1.8p-1074"), None);
        assert_eq!(parse_hex("0x1.0000000000000002p+0"), None);
        assert_eq!(parse_hex("0x0p+0"), Some(0.0));
        assert_eq!(parse_hex("0x1"), Some(1.0));
        assert_eq!(parse_hex("-0x1.8"), Some(-1.5));
        assert_eq!(parse_hex("1.5"), None);
        // Between two binary64 numbers: both, nearer zero first.
        let tiny = f64::from_bits(1);
        assert_eq!(parse_hex_bracket("0x1.8p-1074"), Some((tiny, 2.0 * tiny)));
        assert_eq!(
            parse_hex_bracket("-0x1.8p-1074"),
            Some((-tiny, -2.0 * tiny))
        );
        let above_one = 1.0 + 2f64.powi(-52);
        assert_eq!(
            parse_hex_bracket("0x1.0000000000000002p+0"),
            Some((1.0, above_one))
        );
        assert_eq!(
            parse_hex_bracket("0x1.45f306dc9c882p-1024"),
            Some((
                f64::from_bits(0x0005_17cc_1b72_7220),
                f64::from_bits(0x0005_17cc_1b72_7221)
            ))
        );
        assert_eq!(parse_hex_bracket("0x1.fffffffffffff8p+1023"), None);
    }

    #[test]
    fn scalings_cover_every_binade() {
        let s: Vec<u64> = (0..SCALINGS)
            .map(|j| scaling(1.5_f64.to_bits(), j))
            .collect();
        assert!(s.contains(&1.5_f64.to_bits()));
        assert!(s.contains(&3_u64));
        assert!(s.contains(&(3_u64 << 50)));
        assert!(s.iter().all(|&b| f64::from_bits(b) > 0.0));
        let fields: std::collections::BTreeSet<u64> = s.iter().map(|b| b >> 52).collect();
        assert_eq!(fields.len(), 2047);
    }
}
