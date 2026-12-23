//! Checks of the two-argument `f32` functions against MPFR.
//!
//! 2^64 inputs cannot be enumerated, so there are three kinds of run:
//!
//! - `random <count>`: the first `count` of the reproducible pseudo-random
//!   pairs of [`binary_random_pair`], with the exponent gap between the
//!   arguments drawn to cover every range of their ratio (the whole range,
//!   near 1, the anchor range, and tiny and huge ratios). `crmath-digest`
//!   hashes a prefix of the same pairs.
//! - `edges`: every pair of binade edges ([`binary_edge_pairs`]), which
//!   `crmath-digest` hashes too.
//! - `slices`: every `x` against each of [`Y_SLICES`], and every `y` against
//!   each of [`X_SLICES`], 2^32 inputs per slice. A function of the ratio
//!   (`atan2`) depends, up to scaling, only on the two significands, so each
//!   slice checks one significand against every other in every binade.
//! - `worst <file>`: every pair of a CORE-MATH worst-case list
//!   (`src/binary32/<function>/<function>.wc` in its repository), in the
//!   order the function takes its arguments.

use std::path::Path;

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

use crmath_digest::{binary_edge_pairs, binary_random_pair};
use rug::Float;
use rug::float::Round;
use rug::ops::AssignRound as _;

/// A two-argument `f32` function and its MPFR reference.
pub struct Binary {
    pub name: &'static str,
    pub f: fn(f32, f32) -> f32,
    /// Applies the function to `(w, x)`, leaving the result in `w` rounded to
    /// its precision, and returns MPFR's ternary value.
    reference: fn(&mut Float, &Float) -> std::cmp::Ordering,
}

pub const BINARY: &[Binary] = &[
    Binary {
        name: "f32::atan2",
        f: crmath::f32::atan2,
        reference: |w, x| w.atan2_round(x, Round::Nearest),
    },
    Binary {
        name: "f32::atan2_const",
        f: crmath::f32::atan2_const,
        reference: |w, x| w.atan2_round(x, Round::Nearest),
    },
    Binary {
        name: "f32::atan2_pi",
        f: crmath::f32::atan2_pi,
        reference: |w, x| w.atan2_pi_round(x, Round::Nearest),
    },
    Binary {
        name: "f32::atan2_pi_const",
        f: crmath::f32::atan2_pi_const,
        reference: |w, x| w.atan2_pi_round(x, Round::Nearest),
    },
    Binary {
        name: "f32::hypot",
        f: crmath::f32::hypot,
        reference: |w, x| w.hypot_round(x, Round::Nearest),
    },
    Binary {
        name: "f32::hypot_const",
        f: crmath::f32::hypot_const,
        reference: |w, x| w.hypot_round(x, Round::Nearest),
    },
];

/// The `y` of each slice checked against every `x`: 1, and `3 2^-149`,
/// which makes many results subnormal and some ratios exact midpoints.
pub const Y_SLICES: [u32; 2] = [0x3f80_0000, 0x0000_0003];

/// The `x` of each slice checked against every `y`: 1, and `-pi` rounded.
pub const X_SLICES: [u32; 2] = [0x3f80_0000, 0xc049_0fdb];

/// The correctly rounded `f32` result of `func` at `(y, x)`, from MPFR.
fn reference_f32(func: &Binary, y: f32, x: f32, w: &mut Float, wx: &mut Float) -> f32 {
    w.assign_round(y, Round::Nearest);
    wx.assign_round(x, Round::Nearest);
    let dir = (func.reference)(w, wx);
    w.subnormalize_ieee_round(dir, Round::Nearest);
    w.to_f32()
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// How many mismatches to print per run before only counting them.
const SHOW: usize = 20;

/// Checks `func` on the pairs `pair(i)` for `i` in `0..count`, in chunks of
/// 2^20 on `threads` threads; prints the outcome under `label`.
fn check(
    func: &Binary,
    label: &str,
    count: u64,
    pair: &(dyn Fn(u64) -> (u32, u32) + Sync),
    threads: usize,
) -> bool {
    const CHUNK: u64 = 1 << 20;
    let unit = |chunk: u64, emit: &mut dyn FnMut(u32, u32)| {
        for i in chunk * CHUNK..((chunk + 1) * CHUNK).min(count) {
            let (y, x) = pair(i);
            emit(y, x);
        }
    };
    check_units(func, label, count.div_ceil(CHUNK), &unit, threads)
}

/// A unit of work: `unit(i, emit)` calls `emit(y, x)` for each pair of unit `i`.
type Unit<'a> = dyn Fn(u64, &mut dyn FnMut(u32, u32)) + Sync + 'a;

/// Checks `func` on every pair `(y, x)` that `unit(i, emit)` emits for `i` in
/// `0..units`, on `threads` threads; prints the outcome under `label`.
fn check_units(func: &Binary, label: &str, units: u64, unit: &Unit, threads: usize) -> bool {
    let started = Instant::now();
    let next = AtomicU64::new(0);
    let checked = AtomicU64::new(0);
    let mismatches = AtomicU64::new(0);
    let shown: Mutex<Vec<(u32, u32, f32, f32)>> = Mutex::new(Vec::new());
    let done = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(24);
                let mut wx = Float::new(24);
                loop {
                    let i = next.fetch_add(1, AtomicOrdering::Relaxed);
                    if i >= units {
                        break;
                    }
                    let mut count = 0_u64;
                    unit(i, &mut |yb, xb| {
                        count += 1;
                        let (y, x) = (f32::from_bits(yb), f32::from_bits(xb));
                        let got = (func.f)(y, x);
                        let want = reference_f32(func, y, x, &mut w, &mut wx);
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
                    if n.is_multiple_of(512) {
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
            "  y = {:e} (0x{y:08x}), x = {:e} (0x{x:08x}): got {got:e} (0x{:08x}), want {want:e} (0x{:08x})",
            f32::from_bits(*y),
            f32::from_bits(*x),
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

/// `random <count>`: `count` random pairs for each function.
pub fn random(funcs: &[&Binary], count: u64, threads: usize) -> bool {
    let pair = |i| binary_random_pair(i);
    let mut ok = true;
    for func in funcs {
        ok &= check(func, "random", count, &pair, threads);
    }
    ok
}

/// `slices`: every `x` against each `y` of [`Y_SLICES`], and every `y`
/// against each `x` of [`X_SLICES`].
pub fn slices(funcs: &[&Binary], threads: usize) -> bool {
    let mut ok = true;
    for func in funcs {
        for &y in &Y_SLICES {
            #[allow(clippy::cast_possible_truncation, reason = "i < 2^32")]
            let pair = move |i: u64| (y, i as u32);
            ok &= check(func, &format!("y = 0x{y:08x}"), 1 << 32, &pair, threads);
        }
        for &x in &X_SLICES {
            #[allow(clippy::cast_possible_truncation, reason = "i < 2^32")]
            let pair = move |i: u64| (i as u32, x);
            ok &= check(func, &format!("x = 0x{x:08x}"), 1 << 32, &pair, threads);
        }
    }
    ok
}

/// `edges`: every pair of binade edges, about 2.4 million per function.
pub fn edges(funcs: &[&Binary], threads: usize) -> bool {
    let pairs: Vec<(u32, u32)> = binary_edge_pairs().collect();
    #[allow(clippy::cast_possible_truncation, reason = "i < pairs.len()")]
    let pair = |i: u64| pairs[i as usize];
    let count = pairs.len() as u64;
    let mut ok = true;
    for func in funcs {
        ok &= check(func, "edges", count, &pair, threads);
    }
    ok
}

/// The pairs of a CORE-MATH `f32` worst-case list: on each line, the first
/// two comma-separated tokens, as [`parse_token`](crate::unary_f64::parse_token)
/// reads them, in the order given; comments are skipped. A token that is not
/// an `f32` value is rounded to the nearest, as CORE-MATH's checks read it
/// with `strtof` (one line of each list has such a token, `0x1.fffffep-127`).
/// The tokens are exact in binary64, so this rounds once. A C `f` suffix is
/// dropped.
pub fn read_f32_pairs(path: &Path) -> Result<Vec<(u32, u32)>, String> {
    let text = std::fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let bad = || format!("{}:{}: cannot parse `{line}`", path.display(), n + 1);
        let token = |t: &str| -> Option<u32> {
            let t = t.trim();
            // A C `f` suffix, after the digits of a hexadecimal exponent or
            // of a decimal number (not in a hexadecimal significand, where
            // `f` is a digit, nor in `inf`).
            let hex = t.contains(['x', 'X']);
            let t = match t.strip_suffix(['f', 'F']) {
                Some(rest)
                    if rest.ends_with(|c: char| c.is_ascii_digit())
                        && (!hex || rest.contains(['p', 'P'])) =>
                {
                    rest
                }
                _ => t,
            };
            let (lo, hi) = crate::unary_f64::parse_token(t)?;
            #[allow(clippy::cast_possible_truncation, reason = "rounds as strtof does")]
            let f = f64::from_bits(lo) as f32;
            (lo == hi).then_some(f.to_bits())
        };
        let mut parts = line.split(',');
        let (Some(a), Some(b)) = (parts.next().and_then(token), parts.next().and_then(token))
        else {
            return Err(bad());
        };
        out.push((a, b));
    }
    Ok(out)
}

/// `worst <file>`: every pair of the worst-case list at `path`, as `(y, x)`.
pub fn worst(funcs: &[&Binary], path: &Path, threads: usize) -> bool {
    let pairs = match read_f32_pairs(path) {
        Ok(pairs) => pairs,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };
    #[allow(clippy::cast_possible_truncation, reason = "i < pairs.len()")]
    let pair = |i: u64| pairs[i as usize];
    let mut ok = true;
    for func in funcs {
        ok &= check(func, "worst", pairs.len() as u64, &pair, threads);
    }
    ok
}

/// The exponents that place a hypotenuse `c` in each kind of binade: the
/// subnormal range or just above it (`c 2^-149`), the least normal binade,
/// around 1, and the greatest finite binade.
fn triple_scales(c: u64) -> [i32; 4] {
    let top = i32::try_from(c.ilog2()).unwrap_or(0);
    [-149, -126 - top, -top, 127 - top]
}

/// `v 2^s` as the bits of an `f32`, if it is one exactly.
fn exact_f32(v: u64, s: i32) -> Option<u32> {
    #[allow(clippy::cast_precision_loss, reason = "v < 2^26, exact")]
    let wide = v as f64 * 2.0_f64.powi(s);
    #[allow(clippy::cast_possible_truncation, reason = "checked to be exact below")]
    let narrow = wide as f32;
    (f64::from(narrow) == wide).then(|| narrow.to_bits())
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `triples`, for `hypot`: every input whose result is exact or halfway
/// between two `f32` values, up to scaling by powers of 2, signs and order.
///
/// Such inputs are `x = A 2^s`, `y = B 2^s` with integers `A^2 + B^2 = C^2`,
/// a multiple `k (a, b, c)` of a primitive triple. The result is exact or a
/// tie only if `C` has at most 25 significant bits, and `C` is odd for
/// primitive `c` and odd `k`, so `k c < 2^25`; even `k` only rescales. Every
/// primitive triple comes once from Euclid's formula, `(m^2 - n^2, 2mn,
/// m^2 + n^2)` with coprime `m > n` of opposite parity. Each multiple whose
/// legs are `f32` values is checked at the scales of [`triple_scales`], in
/// both orders, with alternating signs. One unit per `m`.
pub fn triples(funcs: &[&Binary], threads: usize) -> bool {
    const C_LIMIT: u64 = 1 << 25;
    let m_limit = C_LIMIT.isqrt() + 1;
    let unit = |i: u64, emit: &mut dyn FnMut(u32, u32)| {
        let m = i + 2;
        let mut n = if m.is_multiple_of(2) { 1 } else { 2 };
        while n < m && m * m + n * n < C_LIMIT {
            if gcd(m, n) == 1 {
                let (a, b, c) = (m * m - n * n, 2 * m * n, m * m + n * n);
                let mut k = 1;
                while k * c < C_LIMIT {
                    for s in triple_scales(k * c) {
                        if let (Some(x), Some(y)) = (exact_f32(k * a, s), exact_f32(k * b, s)) {
                            let sign = u32::from(k % 4 == 1) << 31;
                            emit(x | sign, y);
                            emit(y, x ^ sign);
                        }
                    }
                    k += 2;
                }
            }
            n += 2;
        }
    };
    let mut ok = true;
    for func in funcs {
        ok &= check_units(func, "triples", m_limit - 2, &unit, threads);
    }
    ok
}

/// `near`, for `hypot`: inputs whose result lies just off a midpoint between
/// two `f32` values, the only inputs other than ties that reach `hypot`'s exact
/// decision.
///
/// For `x = X` and `y = Y 2^-g` with 24-bit integers `X` and `Y`,
/// `hypot^2 = (X + j + 1/2)^2 + d` when
/// `(2j + 1) X = Y^2 4^-g - (j + 1/2)^2 - d`. If `X` and `y` were in the same
/// binade, `d` would be a multiple of `1/4`, keeping the result at least
/// `2^-27` from the midpoint, too far for the decision; with `g` from 1 to 12,
/// `d` can be any multiple of `4^-g`. For each `g` and every `Y`, `j` is
/// chosen so that `X` falls near the middle of `[2^23, 2^24)`, and the four
/// integers `X` nearest the solution with `d = 0` are checked, in both orders.
/// From `g = 13`, `y^2/(2X) < 1/4`, so the result stays a quarter of a unit
/// from the midpoint above `X`. 128 units per `g`.
pub fn near(funcs: &[&Binary], threads: usize) -> bool {
    const PER_G: u64 = 128;
    const Y_PER_UNIT: u64 = (1 << 23) / PER_G;
    let unit = |i: u64, emit: &mut dyn FnMut(u32, u32)| {
        let g = u32::try_from(i / PER_G).unwrap_or(0) + 1;
        let y_start = (1 << 23) + (i % PER_G) * Y_PER_UNIT;
        for big_y in y_start..y_start + Y_PER_UNIT {
            let Some(y) = exact_f32(big_y, -i32::try_from(g).unwrap_or(0)) else {
                continue;
            };
            // X = (4 Y^2 - (2j + 1)^2 4^g) / (4 (2j + 1) 4^g), from the
            // equation above with d = 0, multiplied through by 4^(g + 1).
            let four_g = 1_i128 << (2 * g);
            let y2 = i128::from(big_y) * i128::from(big_y);
            #[allow(clippy::cast_precision_loss, reason = "an estimate")]
            let ratio = y2 as f64 / four_g as f64 / 11_863_283.2;
            #[allow(clippy::cast_possible_truncation, reason = "an estimate, at most 2^25")]
            let j = (((ratio - 1.0) / 2.0).round().max(0.0)) as i128;
            let odd = 2 * j + 1;
            let x0 = (4 * y2 - odd * odd * four_g).div_euclid(4 * odd * four_g);
            for big_x in x0 - 1..=x0 + 2 {
                if !((1 << 23)..(1 << 24)).contains(&big_x) {
                    continue;
                }
                if let Some(x) = u64::try_from(big_x).ok().and_then(|v| exact_f32(v, 0)) {
                    emit(x, y);
                    emit(y, x);
                }
            }
        }
    };
    let mut ok = true;
    for func in funcs {
        ok &= check_units(func, "near", 12 * PER_G, &unit, threads);
    }
    ok
}
