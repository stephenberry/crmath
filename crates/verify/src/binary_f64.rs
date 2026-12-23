//! Checks of the two-argument `f64` functions against MPFR.
//!
//! 2^128 inputs cannot be enumerated, so there are four kinds of run, besides
//! the function-specific `triples` and `near` below and `exact` in
//! `pow_f64.rs`:
//!
//! - `random <count>`: the first `count` of the reproducible pseudo-random
//!   pairs of the function's [`Corpus`], which `crmath-digest` hashes a
//!   prefix of.
//! - `edges`: every edge pair of its [`Corpus`], which `crmath-digest`
//!   hashes too.
//! - `worst <file>`: every pair of a CORE-MATH worst-case list
//!   (`src/binary64/<function>/<function>.wc` in its repository, one pair
//!   per line, `y,x` or `x,y` as the function takes them; `powi` takes
//!   `pow`'s, those with an integer `y` in the `i32` range), the inputs
//!   whose results lie nearest a midpoint between two `f64` values.
//! - `hard-cases <file>`: ranks the pairs of such a list by the distance of
//!   their results from a midpoint, and writes the nearest of each function
//!   to `goldens/f64-binary-hard.txt`, which `crmath-digest` hashes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

use crmath_digest::{Corpus, mix, powi_const_pair, powi_pair};
use rug::Float;
use rug::float::Round;
use rug::ops::{AssignRound as _, PowAssignRound as _};

use crate::unary_f64::parse_token;

/// A two-argument `f64` function and its MPFR reference, called as `f(y, x)`
/// (`f(x, y)` for `pow`, and `f(x, n)` for `powi`, with `n` an integer
/// `f64`).
pub struct BinaryF64 {
    pub name: &'static str,
    pub(crate) f: fn(f64, f64) -> f64,
    /// Applies the function to `(w, x)`, leaving the result in `w` rounded to
    /// its precision, and returns MPFR's ternary value.
    reference: fn(&mut Float, &Float) -> std::cmp::Ordering,
    /// The pairs of its `random` and `edges` runs, which its digest covers.
    corpus: Corpus,
}

impl BinaryF64 {
    /// The pairs of its `random` and `edges` runs.
    pub(crate) fn corpus(&self) -> Corpus {
        self.corpus
    }
}

pub const BINARY_F64: &[BinaryF64] = &[
    BinaryF64 {
        name: "f64::atan2",
        f: crmath::f64::atan2,
        reference: |w, x| w.atan2_round(x, Round::Nearest),
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::atan2_const",
        f: crmath::f64::atan2_const,
        reference: |w, x| w.atan2_round(x, Round::Nearest),
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::atan2_pi",
        f: crmath::f64::atan2_pi,
        reference: |w, x| w.atan2_pi_round(x, Round::Nearest),
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::atan2_pi_const",
        f: crmath::f64::atan2_pi_const,
        reference: |w, x| w.atan2_pi_round(x, Round::Nearest),
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::hypot",
        f: crmath::f64::hypot,
        reference: |w, x| w.hypot_round(x, Round::Nearest),
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::hypot_const",
        f: crmath::f64::hypot_const,
        reference: |w, x| w.hypot_round(x, Round::Nearest),
        corpus: Corpus::Binary,
    },
    BinaryF64 {
        name: "f64::pow",
        f: crmath::f64::pow,
        reference: |w, y| w.pow_assign_round(y, Round::Nearest),
        corpus: Corpus::Pow,
    },
    BinaryF64 {
        name: "f64::pow_const",
        f: crmath::f64::pow_const,
        reference: |w, y| w.pow_assign_round(y, Round::Nearest),
        corpus: Corpus::Pow,
    },
    BinaryF64 {
        name: "f64::powi",
        f: powi_pair,
        reference: |w, y| w.pow_assign_round(y, Round::Nearest),
        corpus: Corpus::Powi,
    },
    BinaryF64 {
        name: "f64::powi_const",
        f: powi_const_pair,
        reference: |w, y| w.pow_assign_round(y, Round::Nearest),
        corpus: Corpus::Powi,
    },
];

/// How many mismatches to print per function before only counting them.
const SHOW: usize = 20;

/// How many hard cases to keep per function.
const HARD_CASES: usize = 128;

/// How many of them may lie on a midpoint. CORE-MATH's list for `pow` holds
/// thousands of ties, which would fill every place; the `exact` run checks
/// them, and the places left go to the nearest results off a midpoint.
const HARD_TIES: usize = HARD_CASES / 8;

/// MPFR's correctly rounded result, made IEEE-subnormal with the first
/// rounding's direction, so no double rounding occurs. `w` and `wx` have 53
/// bits.
fn reference(func: &BinaryF64, y: f64, x: f64, w: &mut Float, wx: &mut Float) -> f64 {
    w.assign_round(y, Round::Nearest);
    wx.assign_round(x, Round::Nearest);
    let dir = (func.reference)(w, wx);
    w.subnormalize_ieee_round(dir, Round::Nearest);
    w.to_f64()
}

/// Equal bits, or both NaN (MPFR does not model NaN bits; the library's unit
/// tests check them).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Checks `func` on `count` pairs, `pair(i)` for `i` in `0..count`, on
/// `threads` threads, and prints the outcome.
fn check(
    func: &BinaryF64,
    label: &str,
    count: u64,
    pair: &(dyn Fn(u64) -> (u64, u64) + Sync),
    threads: usize,
) -> bool {
    const CHUNK: u64 = 1 << 16;
    let unit = |chunk: u64, emit: &mut dyn FnMut(u64, u64)| {
        for i in chunk * CHUNK..((chunk + 1) * CHUNK).min(count) {
            let (y, x) = pair(i);
            emit(y, x);
        }
    };
    check_units(func, label, count.div_ceil(CHUNK), &unit, threads)
}

/// A unit of work: `unit(i, emit)` calls `emit(y, x)` for each pair of unit
/// `i`, as bits.
pub(crate) type Unit<'a> = dyn Fn(u64, &mut dyn FnMut(u64, u64)) + Sync + 'a;

/// Checks `func` on every pair `(y, x)` that `unit(i, emit)` emits for `i` in
/// `0..units`, on `threads` threads, and prints the outcome under `label`.
pub(crate) fn check_units(
    func: &BinaryF64,
    label: &str,
    units: u64,
    unit: &Unit,
    threads: usize,
) -> bool {
    let started = Instant::now();
    let next = AtomicU64::new(0);
    let checked = AtomicU64::new(0);
    let mismatches = AtomicU64::new(0);
    let shown: Mutex<Vec<(u64, u64, f64, f64)>> = Mutex::new(Vec::new());
    let done = AtomicU64::new(0);
    let report = (units / 32).max(1);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(53);
                let mut wx = Float::new(53);
                loop {
                    let i = next.fetch_add(1, AtomicOrdering::Relaxed);
                    if i >= units {
                        break;
                    }
                    let mut count = 0_u64;
                    unit(i, &mut |yb, xb| {
                        count += 1;
                        let (y, x) = (f64::from_bits(yb), f64::from_bits(xb));
                        let got = (func.f)(y, x);
                        let want = reference(func, y, x, &mut w, &mut wx);
                        if !same(got, want) {
                            mismatches.fetch_add(1, AtomicOrdering::Relaxed);
                            let mut list = shown.lock().unwrap_or_else(|e| e.into_inner());
                            if list.len() < SHOW {
                                list.push((yb, xb, got, want));
                            }
                        }
                    });
                    checked.fetch_add(count, AtomicOrdering::Relaxed);
                    let n = done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if n.is_multiple_of(report) {
                        eprintln!(
                            "  {} {label}: {n}/{units} units, {:.0} s",
                            func.name,
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    let count = checked.load(AtomicOrdering::Relaxed);
    let bad = mismatches.load(AtomicOrdering::Relaxed);
    let mut list = shown.into_inner().unwrap_or_else(|e| e.into_inner());
    list.sort_by_key(|m| (m.0, m.1));
    for (y, x, got, want) in &list {
        println!(
            "  y = {:e} (0x{y:016x}), x = {:e} (0x{x:016x}): got {got:e} (0x{:016x}), want {want:e} (0x{:016x})",
            f64::from_bits(*y),
            f64::from_bits(*x),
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

/// The first `count` random pairs of each function's [`Corpus`].
pub fn random(funcs: &[&BinaryF64], count: u64, threads: usize) -> bool {
    let mut ok = true;
    for func in funcs {
        let pair = |i| func.corpus.random_pair(i);
        ok &= check(func, "random", count, &pair, threads);
    }
    ok
}

/// Every edge pair of each function's [`Corpus`].
pub fn edges(funcs: &[&BinaryF64], threads: usize) -> bool {
    let mut ok = true;
    for func in funcs {
        let pairs: Vec<(u64, u64)> = func.corpus.edge_pairs().collect();
        let count = pairs.len() as u64;
        let pair = |i: u64| pairs[usize::try_from(i).unwrap_or(usize::MAX)];
        ok &= check(func, "edges", count, &pair, threads);
    }
    ok
}

/// The pairs of a CORE-MATH worst-case list: on each line, the first two
/// comma-separated tokens, as [`parse_token`] reads them (a closing
/// parenthesis or colon after a token, and comments, are skipped). A
/// hexadecimal literal between two binary64 numbers gives both, so a line
/// gives up to four pairs.
fn read_pairs(path: &Path) -> Result<Vec<(u64, u64)>, String> {
    let text = std::fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let token = |t: &str| {
            let t = t.split_whitespace().next().unwrap_or("");
            parse_token(t.trim_end_matches([')', ':']))
        };
        let mut parts = line.split(',');
        let (Some(y), Some(x)) = (parts.next().and_then(token), parts.next().and_then(token))
        else {
            return Err(format!(
                "{}:{}: cannot parse `{line}`",
                path.display(),
                n + 1
            ));
        };
        let mut pairs = [(y.0, x.0), (y.0, x.1), (y.1, x.0), (y.1, x.1)].to_vec();
        pairs.dedup();
        pairs.sort_unstable();
        pairs.dedup();
        out.extend(pairs);
    }
    Ok(out)
}

/// Every pair of the worst-case list at `path` that each function takes
/// (for `powi`, those with an integer `y` in the `i32` range).
pub fn worst(funcs: &[&BinaryF64], path: &Path, threads: usize) -> bool {
    let list = match read_pairs(path) {
        Ok(list) => list,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };
    let mut ok = true;
    for func in funcs {
        let taken: Vec<(u64, u64)> = list
            .iter()
            .copied()
            .filter(|&(_, y)| func.corpus.takes(y))
            .collect();
        let count = taken.len() as u64;
        let pair = |i: u64| taken[usize::try_from(i).unwrap_or(usize::MAX)];
        ok &= check(func, "worst", count, &pair, threads);
    }
    ok
}

/// `v 2^s` as the bits of an `f64`, if it is one exactly, normal or
/// subnormal.
pub(crate) fn exact_f64(v: u128, s: i32) -> Option<u64> {
    if v == 0 {
        return None;
    }
    let bits = 128 - i32::try_from(v.leading_zeros()).unwrap_or(0);
    let low = i32::try_from(v.trailing_zeros()).unwrap_or(0) + s;
    if bits > 53 || low < -1074 || bits + s > 1024 {
        return None;
    }
    // Two exact steps, each by a representable power of 2.
    #[allow(clippy::cast_precision_loss, reason = "v < 2^53, exact")]
    let wide = v as f64;
    let half = s / 2;
    Some((wide * 2.0_f64.powi(half) * 2.0_f64.powi(s - half)).to_bits())
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The exponents that place a hypotenuse `c` in each kind of binade: the
/// subnormal range or just above it (`c 2^-1074`), the least normal binade,
/// around 1, and the greatest finite binade.
fn triple_scales(c: u128) -> [i32; 4] {
    let top = i32::try_from(c.ilog2()).unwrap_or(0);
    [-1074, -1022 - top, -top, 1023 - top]
}

/// The odd factors `k` of a primitive triple with hypotenuse `c` that
/// `triples` checks: the eight smallest, and the eight largest with
/// `k c < 2^54`, whose hypotenuses have 54 bits and are ties.
fn triple_factors(c: u64) -> impl Iterator<Item = u64> {
    let k_max = u64::try_from(((1_u128 << 54) / u128::from(c)).saturating_sub(1)).unwrap_or(0) | 1;
    let small = (1..16).step_by(2).filter(move |&k| k <= k_max);
    let large = (0..8)
        .map(move |j| k_max.saturating_sub(2 * j))
        .filter(|&k| k > 15);
    small.chain(large)
}

/// Emits a multiple `k (a, b, c)` of a primitive triple at the scales of
/// [`triple_scales`] where its legs are `f64` values, in both orders, with
/// alternating signs.
fn emit_triple(a: u64, b: u64, c: u64, k: u64, emit: &mut dyn FnMut(u64, u64)) {
    let (ka, kb, kc) = (
        u128::from(k) * u128::from(a),
        u128::from(k) * u128::from(b),
        u128::from(k) * u128::from(c),
    );
    for s in triple_scales(kc) {
        if let (Some(x), Some(y)) = (exact_f64(ka, s), exact_f64(kb, s)) {
            let sign = u64::from(k % 4 == 1) << 63;
            emit(x | sign, y);
            emit(y, x ^ sign);
        }
    }
}

/// How many units of random primitive triples `triples` checks.
const RANDOM_TRIPLE_UNITS: u64 = 1024;

/// How many random primitive triples each such unit draws.
const TRIPLES_PER_UNIT: u64 = 1024;

/// `triples`, for `hypot`: inputs whose result is exact or halfway between two
/// `f64` values.
///
/// Such inputs are `x = A 2^s`, `y = B 2^s` with integers `A^2 + B^2 = C^2`,
/// a multiple `k (a, b, c)` of a primitive triple, and the result is exact or
/// a tie only if `C` has at most 54 significant bits. Every primitive triple
/// comes once from Euclid's formula, `(m^2 - n^2, 2mn, m^2 + n^2)` with
/// coprime `m > n` of opposite parity. Unlike `f32`'s, the triples cannot all
/// be enumerated: this checks every primitive triple with `m < 2^10`, and
/// 2^20 drawn at random with `m^2 + n^2 < 2^54`, each with the factors of
/// [`triple_factors`] at the scales of [`triple_scales`].
pub fn triples(funcs: &[&BinaryF64], threads: usize) -> bool {
    const M_LIMIT: u64 = 1 << 10;
    let unit = |i: u64, emit: &mut dyn FnMut(u64, u64)| {
        if i < M_LIMIT - 2 {
            let m = i + 2;
            let mut n = if m.is_multiple_of(2) { 1 } else { 2 };
            while n < m {
                if gcd(m, n) == 1 {
                    let (a, b, c) = (m * m - n * n, 2 * m * n, m * m + n * n);
                    for k in triple_factors(c) {
                        emit_triple(a, b, c, k, emit);
                    }
                }
                n += 2;
            }
            return;
        }
        let j = i - (M_LIMIT - 2);
        for t in 0..TRIPLES_PER_UNIT {
            let r = mix(j * TRIPLES_PER_UNIT + t, TRIPLE_SEED);
            // m in [2, 2^26.5), n below it with the other parity, coprime.
            let m = 2 + (r >> 1) % 94_906_264;
            let n_max = (1_u64 << 54).saturating_sub(m * m).isqrt().min(m - 1);
            if n_max == 0 {
                continue;
            }
            let mut n = 1 + (r >> 40) % n_max;
            if (m + n).is_multiple_of(2) {
                n -= 1;
            }
            if n == 0 || gcd(m, n) != 1 {
                continue;
            }
            let (a, b, c) = (m * m - n * n, 2 * m * n, m * m + n * n);
            for k in triple_factors(c) {
                emit_triple(a, b, c, k, emit);
            }
        }
    };
    let mut ok = true;
    for func in funcs {
        ok &= check_units(
            func,
            "triples",
            M_LIMIT - 2 + RANDOM_TRIPLE_UNITS,
            &unit,
            threads,
        );
    }
    ok
}

/// The seed of the random triples of [`triples`].
const TRIPLE_SEED: u64 = 0x7a1b_1e5e_ed00_0001;

/// The seed of the random `Y` of [`near`].
const NEAR_SEED: u64 = 0x7a1b_1e5e_ed00_0002;

/// How many units of [`near`] per gap `g`, and random `Y` per unit.
const NEAR_UNITS_PER_G: u64 = 64;
const NEAR_Y_PER_UNIT: u64 = 1 << 14;

/// `near`, for `hypot`: inputs whose result lies just off a midpoint between
/// two `f64` values, which reach `hypot`'s exact decision.
///
/// For `x = X` and `y = Y 2^-g` with 53-bit integers `X` and `Y`,
/// `hypot^2 = (X + j + 1/2)^2 + d` when
/// `(2j + 1) X = Y^2 4^-g - (j + 1/2)^2 - d`. With `g` from 1 to 27, `d`
/// can be any multiple of `4^-g`, and the result lies `d/(2X + 2j + 1)` from
/// the midpoint above `X + j`. For each `g` and 2^20 random `Y`, `j` is
/// chosen so that `X` falls near `sqrt(2) 2^52`, and the four integers `X`
/// nearest the solution with `d = 0` are checked, in both orders; for small
/// `j`, every one of them is within the fast path's bound of the midpoint.
pub fn near(funcs: &[&BinaryF64], threads: usize) -> bool {
    let unit = |i: u64, emit: &mut dyn FnMut(u64, u64)| {
        let g = u32::try_from(i / NEAR_UNITS_PER_G).unwrap_or(0) + 1;
        let gi = i32::try_from(g).unwrap_or(0);
        for t in 0..NEAR_Y_PER_UNIT {
            let big_y = (1_u64 << 52) | (mix(i * NEAR_Y_PER_UNIT + t, NEAR_SEED) >> 12);
            let Some(y) = exact_f64(u128::from(big_y), -gi) else {
                continue;
            };
            // X = (4 Y^2 - (2j + 1)^2 4^g) / (4 (2j + 1) 4^g), from the
            // equation above with d = 0, multiplied through by 4^(g + 1).
            let four_g = 1_i128 << (2 * g);
            let y2 = i128::from(big_y) * i128::from(big_y);
            #[allow(clippy::cast_precision_loss, reason = "an estimate")]
            let ratio = y2 as f64 / four_g as f64 / 6_369_051_672_525_773.0;
            #[allow(clippy::cast_possible_truncation, reason = "an estimate, below 2^54")]
            let j = (((ratio - 1.0) / 2.0).round().max(0.0)) as i128;
            let odd = 2 * j + 1;
            let x0 = (4 * y2 - odd * odd * four_g).div_euclid(4 * odd * four_g);
            for big_x in x0 - 1..=x0 + 2 {
                if !((1 << 52)..(1 << 53)).contains(&big_x) {
                    continue;
                }
                if let Some(x) = u128::try_from(big_x).ok().and_then(|v| exact_f64(v, 0)) {
                    emit(x, y);
                    emit(y, x);
                }
            }
        }
    };
    let mut ok = true;
    for func in funcs {
        ok &= check_units(func, "near", 27 * NEAR_UNITS_PER_G, &unit, threads);
    }
    ok
}

/// The distance of `func(y, x)` from the nearest midpoint between two
/// adjacent `f64` values, in units in the last place, or `None` for a zero,
/// infinite or NaN result. `w` and `wx` have ample precision (several
/// hundred bits).
fn midpoint_distance(
    func: &BinaryF64,
    y: f64,
    x: f64,
    w: &mut Float,
    wx: &mut Float,
) -> Option<f64> {
    w.assign_round(y, Round::Nearest);
    wx.assign_round(x, Round::Nearest);
    let _ = (func.reference)(w, wx);
    // w = m 2^exp with 0.5 <= |m| < 1.
    let exp = w.get_exp()?;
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
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../goldens/f64-binary-hard.txt")
}

/// The pair `(y, x)` without the scaling of both by one power of 2, which
/// leaves a function of their ratio unchanged (and the result of `hypot`
/// unchanged but for that power): the signs and significands, and the
/// difference of the exponent fields. For `pow` and `powi`, the pair itself.
fn ratio_key(corpus: Corpus, y: u64, x: u64) -> (u64, u64, i64) {
    if corpus != Corpus::Binary {
        return (y, x, 0);
    }
    let field = |b: u64| i64::try_from((b >> 52) & 0x7ff).unwrap_or(0);
    let rest = |b: u64| b & !(0x7ff << 52);
    (rest(y), rest(x), field(y) - field(x))
}

/// Ranks the pairs of the worst-case list at `path` for each function, and
/// rewrites its lines of `goldens/f64-binary-hard.txt` with the
/// [`HARD_CASES`] nearest a midpoint, one per ratio of signs, significands
/// and exponents ([`ratio_key`]).
pub fn write_hard_cases(funcs: &[&BinaryF64], path: &Path) -> bool {
    let list = match read_pairs(path) {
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
    let mut wx = Float::new(320);
    for func in funcs {
        let mut found: Vec<((u64, u64), f64)> = list
            .iter()
            .filter(|&&(_, x)| func.corpus.takes(x))
            .filter_map(|&(y, x)| {
                midpoint_distance(func, f64::from_bits(y), f64::from_bits(x), &mut w, &mut wx)
                    .map(|d| ((y, x), d))
            })
            .collect();
        found.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut seen = BTreeSet::new();
        let mut ties = 0;
        found.retain(|c| {
            if seen.len() >= HARD_CASES || (c.1 == 0.0 && ties >= HARD_TIES) {
                return false;
            }
            let new = seen.insert(ratio_key(func.corpus, c.0.0, c.0.1));
            if new && c.1 == 0.0 {
                ties += 1;
            }
            new
        });
        let nearest = found.first().map_or(f64::NAN, |c| c.1.log2());
        let farthest = found.last().map_or(f64::NAN, |c| c.1.log2());
        println!(
            "{}: {} of {} listed pairs, 2^{nearest:.1} to 2^{farthest:.1} ulp from a midpoint",
            func.name,
            found.len(),
            list.len()
        );
        found.sort_by_key(|c| c.0);
        lines.insert(
            func.name.to_owned(),
            found
                .iter()
                .map(|((y, x), d)| format!("{} {y:016x} {x:016x} {:.1}", func.name, d.log2()))
                .collect(),
        );
    }
    let mut out = String::from(
        "# For each two-argument f64 function, the pairs whose exact results lie\n\
         # nearest a midpoint between adjacent f64 values, one per ratio of signs,\n\
         # significands and exponents (for pow and powi, one per pair): `<function>\n\
         # <y bits> <x bits> <log2 of the distance, in units in the last place>`,\n\
         # with the arguments in the function's order (`x`, then `y`, for pow and\n\
         # powi, whose `y` is an integer). Chosen with\n\
         # MPFR by `cargo run --release -p crmath-verify -- hard-cases <list>\n\
         # <f64::name>` from CORE-MATH's lists of worst cases\n\
         # (src/binary64/<function>/<function>.wc, MIT license; see\n\
         # THIRD-PARTY-NOTICES.md). crmath-digest adds them to its digests. `-inf`\n\
         # marks a result that lies on a midpoint at the 320 bits of the ranking,\n\
         # at most 16 per function: atan2's quotients halfway between two subnormal\n\
         # numbers, and hypot's and pow's ties.\n",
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

    #[test]
    fn list_lines() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("verify-binary-f64-list-test.wc");
        std::fs::write(
            &path,
            "# comment\n\
             0x1.8p+0,-0x1p-1 # 151\n\
             +inf,-0\n\
             -0x8p-972,0x4p-128): Exception\n\
             0x1.8p-1074,1\n",
        )
        .unwrap();
        let pairs = read_pairs(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let b = f64::to_bits;
        assert_eq!(
            pairs,
            [
                (b(1.5), b(-0.5)),
                (0x7ff0_0000_0000_0000, 1 << 63),
                (b(-2f64.powi(-969)), b(2f64.powi(-126))),
                (1, b(1.0)),
                (2, b(1.0)),
            ]
        );
    }
}
