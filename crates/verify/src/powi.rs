//! Checks of `powi`, `x^n` for an `i32` exponent, against an independent
//! reference and MPFR.
//!
//! - `exhaustive`: every positive finite nonzero `x` against every `n` with
//!   `x^n` between `2^-154` and `2^131`, about 2^36.6 pairs. Every other pair
//!   overflows or rounds to zero by a margin that crmath decides from the
//!   exponents alone (see `docs/functions/f32-powi.md`); `edges` and `random`
//!   check those too, and negative `x`, whose results differ only in sign.
//!   For each `x`, the reference walks `n = 1, 2, ...` and `n = -1, -2, ...`,
//!   multiplying a double-double power by `x`'s significand, or by its
//!   reciprocal, at each step, which bounds its relative error by
//!   `|n| 2^-103`. Where that bound leaves the rounding in doubt, MPFR
//!   decides. The walk stops where the power leaves the range: it moves
//!   monotonically away from 1.
//! - `random <count>`: the first `count` of the reproducible pairs of
//!   [`powi_random_pair`], against MPFR.
//! - `edges`: every pair of [`powi_edge_pairs`], against MPFR.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

use crmath_digest::{powi_edge_pairs, powi_random_pair};
use rug::Float;
use rug::float::Round;
use rug::ops::{AssignRound as _, PowAssignRound as _};

/// A function of an `f32` and an `i32` exponent under test.
pub struct Powi {
    pub name: &'static str,
    pub f: fn(f32, i32) -> f32,
}

pub const POWI: &[Powi] = &[
    Powi {
        name: "f32::powi",
        f: crmath::f32::powi,
    },
    Powi {
        name: "f32::powi_const",
        f: crmath::f32::powi_const,
    },
];

/// The correctly rounded `x^n`, from MPFR.
fn mpfr_powi(x: f32, n: i32, w: &mut Float) -> f32 {
    w.assign_round(x, Round::Nearest);
    let dir = w.pow_assign_round(n, Round::Nearest);
    w.subnormalize_ieee_round(dir, Round::Nearest);
    w.to_f32()
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// How many mismatches to print per run before only counting them.
const SHOW: usize = 20;

/// A mismatch to print: the function's index, `x`'s bits, `n`, and the
/// results.
struct Mismatch {
    func: usize,
    x: u32,
    n: i32,
    got: f32,
    want: f32,
}

/// Mismatches found so far, shared between threads.
struct Tally {
    checked: AtomicU64,
    mpfr: AtomicU64,
    mismatches: Vec<AtomicU64>,
    shown: Mutex<Vec<Mismatch>>,
}

impl Tally {
    fn new(funcs: usize) -> Self {
        Self {
            checked: AtomicU64::new(0),
            mpfr: AtomicU64::new(0),
            mismatches: (0..funcs).map(|_| AtomicU64::new(0)).collect(),
            shown: Mutex::new(Vec::new()),
        }
    }

    /// Compares each function at `(x, n)` with `want`.
    fn check(&self, funcs: &[&Powi], x: f32, n: i32, want: f32) {
        for (i, func) in funcs.iter().enumerate() {
            let got = (func.f)(x, n);
            if !same(got, want) {
                self.mismatches[i].fetch_add(1, AtomicOrdering::Relaxed);
                let mut list = self.shown.lock().unwrap_or_else(|e| e.into_inner());
                if list.len() < SHOW {
                    list.push(Mismatch {
                        func: i,
                        x: x.to_bits(),
                        n,
                        got,
                        want,
                    });
                }
            }
        }
    }

    /// Prints the outcome for each function; true if every result matched.
    fn report(self, funcs: &[&Powi], label: &str, secs: f64) -> bool {
        let count = self.checked.load(AtomicOrdering::Relaxed);
        let mpfr = self.mpfr.load(AtomicOrdering::Relaxed);
        let mut list = self.shown.into_inner().unwrap_or_else(|e| e.into_inner());
        list.sort_by_key(|m| (m.func, m.x, m.n));
        for m in &list {
            println!(
                "  {}: x = {:e} (0x{:08x}), n = {}: got {:e} (0x{:08x}), want {:e} (0x{:08x})",
                funcs[m.func].name,
                f32::from_bits(m.x),
                m.x,
                m.n,
                m.got,
                m.got.to_bits(),
                m.want,
                m.want.to_bits()
            );
        }
        let mut ok = true;
        for (func, bad) in funcs.iter().zip(&self.mismatches) {
            let bad = bad.load(AtomicOrdering::Relaxed);
            if bad == 0 {
                println!(
                    "ok   {} {label}: {count} inputs correctly rounded, {mpfr} decided by MPFR ({secs:.0} s)",
                    func.name
                );
            } else {
                println!(
                    "FAIL {} {label}: {bad} of {count} inputs misrounded ({secs:.0} s)",
                    func.name
                );
                ok = false;
            }
        }
        ok
    }
}

// ---------------------------------------------------------------------------
// The independent reference: double-double arithmetic with fused multiply-add
// ---------------------------------------------------------------------------

/// A value `hi + lo` with `|lo| <= ulp(hi) / 2`.
#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

fn fast_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    Dd {
        hi,
        lo: b - (hi - a),
    }
}

/// `a * b` for a binary64 `b`, relative error at most `2 * 2^-106`
/// (Joldes–Muller–Popescu Algorithm 9).
fn mul_f64(a: Dd, b: f64) -> Dd {
    let hi = a.hi * b;
    let lo = a.hi.mul_add(b, -hi);
    fast_two_sum(hi, a.lo.mul_add(b, lo))
}

/// `a * b`, relative error at most `5 * 2^-106` (Joldes–Muller–Popescu
/// Algorithm 12).
fn mul(a: Dd, b: Dd) -> Dd {
    let hi = a.hi * b.hi;
    let lo = a.hi.mul_add(b.hi, -hi);
    let cross = a.lo.mul_add(b.hi, a.hi.mul_add(b.lo, a.lo * b.lo));
    fast_two_sum(hi, lo + cross)
}

/// `1/m` for `m` in `[1, 2)`, relative error at most `2^-106`: the residual
/// `1 - m q` of `q = RN(1/m)` is exact with fused multiply-add, and the
/// correction `residual / m` rounds once, to within `2^-53` of itself, which is
/// at most `2^-53 q`.
fn recip(m: f64) -> Dd {
    let q = 1.0 / m;
    let residual = (-q).mul_add(m, 1.0);
    fast_two_sum(q, residual / m)
}

/// `2^k` for `-1022 <= k <= 1023`.
fn pow2(k: i64) -> f64 {
    let biased = u64::try_from(k + 1023).unwrap_or(0);
    f64::from_bits(biased << 52)
}

/// The value of the `f32` bit pattern `bits`, reading `+inf`'s as `2^128`, the
/// next value past the largest finite one in its binade's spacing.
fn value(bits: u32) -> f64 {
    if bits == f32::INFINITY.to_bits() {
        pow2(128)
    } else {
        f64::from(f32::from_bits(bits))
    }
}

/// The `f32` nearest to every value within `err` of `v.hi + v.lo`, a positive
/// value below `2^131`, or `None` if they do not all round alike.
fn round_if_clear(v: Dd, err: f64) -> Option<f32> {
    #[allow(clippy::cast_possible_truncation, reason = "the candidate rounding")]
    let r = v.hi as f32;
    let bits = r.to_bits();
    // The midpoints around `r`; from `2^128 (1 - 2^-25)` up, values round to
    // `+inf`.
    let above = if r.is_infinite() {
        f64::INFINITY
    } else {
        (value(bits) + value(bits + 1)) / 2.0
    };
    let below = if bits == 0 {
        f64::NEG_INFINITY
    } else {
        (value(bits) + value(bits - 1)) / 2.0
    };
    // Each difference is computed to within 2^-52 of itself, so a computed
    // margin above 2 err is a true margin above err.
    let up_margin = (above - v.hi) - v.lo;
    let down_margin = (v.hi - below) + v.lo;
    (up_margin > 2.0 * err && down_margin > 2.0 * err).then_some(r)
}

/// `(m, e)` with `x = m 2^e` and `m` in `[1, 2)`, for a positive finite
/// nonzero `x`.
fn split(x: f32) -> (f64, i64) {
    let wide = f64::from(x);
    let bits = wide.to_bits();
    let e = i64::try_from(bits >> 52).unwrap_or(0) - 1023;
    (f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52)), e)
}

/// The powers between `2^-154` and `2^131`: the walk stops beyond them.
const LOW_EXP: i64 = -154;
const HIGH_EXP: i64 = 131;

/// Walks `n = sign, 2 sign, ...` for `x`, checking each pair.
fn walk(funcs: &[&Powi], x: f32, negative: bool, w: &mut Float, tally: &Tally) {
    let (m, e) = split(x);
    let factor = if negative {
        recip(m)
    } else {
        Dd { hi: m, lo: 0.0 }
    };
    // Relative error per step: the product's 5 2^-106 (2 2^-106 for a binary64
    // factor) and the reciprocal's 2^-106, under 2^-103.
    let per_step = pow2(-103);
    let mut power = Dd { hi: 1.0, lo: 0.0 };
    let mut power_e: i64 = 0;
    let mut checked = 0_u64;
    let mut mpfr = 0_u64;
    let mut k: u32 = 1;
    loop {
        power = if negative {
            mul(power, factor)
        } else {
            mul_f64(power, factor.hi)
        };
        if power.hi >= 2.0 {
            power = Dd {
                hi: power.hi / 2.0,
                lo: power.lo / 2.0,
            };
            power_e += 1;
        } else if power.hi < 1.0 {
            power = Dd {
                hi: power.hi * 2.0,
                lo: power.lo * 2.0,
            };
            power_e -= 1;
        }
        let n = if negative {
            0_i32.wrapping_sub_unsigned(k)
        } else {
            i32::try_from(k).unwrap_or(i32::MAX)
        };
        // x^n = power 2^(power_e + n e).
        let scale_e = power_e + i64::from(n) * e;
        if !(LOW_EXP..HIGH_EXP).contains(&scale_e) {
            break;
        }
        let scale = pow2(scale_e);
        let v = Dd {
            hi: power.hi * scale,
            lo: power.lo * scale,
        };
        let err = v.hi * per_step * f64::from(k) * 1.01;
        let want = round_if_clear(v, err).unwrap_or_else(|| {
            mpfr += 1;
            mpfr_powi(x, n, w)
        });
        tally.check(funcs, x, n, want);
        checked += 1;
        if (negative && k == 1 << 31) || (!negative && k == i32::MAX.unsigned_abs()) {
            break;
        }
        k += 1;
    }
    tally.checked.fetch_add(checked, AtomicOrdering::Relaxed);
    tally.mpfr.fetch_add(mpfr, AtomicOrdering::Relaxed);
}

/// The bits of every positive finite nonzero `f32`, grouped into units of
/// work: one `x` each for the 2^18 values nearest 1, whose walks are longest
/// (about 2^30 steps next to 1), scheduled first, then chunks of 2^16.
fn units() -> Vec<(u32, u32)> {
    const NEAR: u32 = 1 << 17;
    const ONE: u32 = 0x3f80_0000;
    let mut near: Vec<(u32, u32)> = (1..=NEAR)
        .flat_map(|k| [(ONE + k, ONE + k + 1), (ONE - k, ONE - k + 1)])
        .collect();
    // Longest first: the walk's length goes as 1 / |log2 x|.
    near.sort_by_key(|&(start, _)| start.abs_diff(ONE));
    let mut far = Vec::new();
    let mut start = 1_u32;
    let end = 0x7f80_0000_u32;
    while start < end {
        let stop = (start + (1 << 16)).min(end);
        far.push((start, stop));
        start = stop;
    }
    // Leave out the near values from the chunks, and x = 1 itself, which is
    // exact for every n and checked by the unit tests.
    let skip = (ONE - NEAR)..=(ONE + NEAR);
    let far = far.into_iter().flat_map(move |(a, b)| {
        let skip = skip.clone();
        let mut pieces = Vec::new();
        if a < *skip.start() {
            pieces.push((a, b.min(*skip.start())));
        }
        if b > *skip.end() + 1 {
            pieces.push((a.max(*skip.end() + 1), b));
        }
        pieces
    });
    near.into_iter().chain(far).collect()
}

/// `exhaustive`: every pair whose result lies between `2^-154` and `2^131`.
pub fn exhaustive(funcs: &[&Powi], threads: usize) -> bool {
    let started = Instant::now();
    let units = units();
    let tally = Tally::new(funcs.len());
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(24);
                loop {
                    let i = next.fetch_add(1, AtomicOrdering::Relaxed);
                    let Some(&(start, stop)) = units.get(i) else {
                        break;
                    };
                    for bits in start..stop {
                        let x = f32::from_bits(bits);
                        walk(funcs, x, false, &mut w, &tally);
                        walk(funcs, x, true, &mut w, &tally);
                    }
                    let n = done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if n.is_multiple_of(4096) {
                        eprintln!(
                            "  exhaustive: {n}/{} units, {} pairs, {:.0} s",
                            units.len(),
                            tally.checked.load(AtomicOrdering::Relaxed),
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    tally.report(funcs, "exhaustive", started.elapsed().as_secs_f64())
}

/// Checks the pairs `pair(i)` for `i` in `0..count` against MPFR.
fn check_against_mpfr(
    funcs: &[&Powi],
    label: &str,
    count: u64,
    pair: &(dyn Fn(u64) -> (u32, i32) + Sync),
    threads: usize,
) -> bool {
    const CHUNK: u64 = 1 << 20;
    let started = Instant::now();
    let tally = Tally::new(funcs.len());
    let next = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(24);
                loop {
                    let chunk = next.fetch_add(1, AtomicOrdering::Relaxed);
                    if chunk * CHUNK >= count {
                        break;
                    }
                    let end = ((chunk + 1) * CHUNK).min(count);
                    for i in chunk * CHUNK..end {
                        let (xb, n) = pair(i);
                        let x = f32::from_bits(xb);
                        let want = mpfr_powi(x, n, &mut w);
                        tally.check(funcs, x, n, want);
                    }
                    tally
                        .checked
                        .fetch_add(end - chunk * CHUNK, AtomicOrdering::Relaxed);
                    tally
                        .mpfr
                        .fetch_add(end - chunk * CHUNK, AtomicOrdering::Relaxed);
                }
            });
        }
    });
    tally.report(funcs, label, started.elapsed().as_secs_f64())
}

/// `random <count>`: the first `count` random pairs.
pub fn random(funcs: &[&Powi], count: u64, threads: usize) -> bool {
    check_against_mpfr(funcs, "random", count, &powi_random_pair, threads)
}

/// `edges`: every edge pair.
pub fn edges(funcs: &[&Powi], threads: usize) -> bool {
    let pairs: Vec<(u32, i32)> = powi_edge_pairs().collect();
    #[allow(clippy::cast_possible_truncation, reason = "i < pairs.len()")]
    let pair = |i: u64| pairs[i as usize];
    check_against_mpfr(funcs, "edges", pairs.len() as u64, &pair, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_matches_mpfr_on_a_few_walks() {
        let funcs: Vec<&Powi> = POWI.iter().collect();
        let tally = Tally::new(funcs.len());
        let mut w = Float::new(24);
        for bits in [
            0x4040_0000,
            0x3f80_1000,
            0x3f00_0001,
            0x0000_0003,
            0x7f7f_ffff,
        ] {
            walk(&funcs, f32::from_bits(bits), false, &mut w, &tally);
            walk(&funcs, f32::from_bits(bits), true, &mut w, &tally);
        }
        assert!(
            tally
                .mismatches
                .iter()
                .all(|m| m.load(AtomicOrdering::Relaxed) == 0)
        );
        let checked = tally.checked.load(AtomicOrdering::Relaxed);
        assert!(checked > 300);
        // The reference decides nearly every pair itself.
        assert!(tally.mpfr.load(AtomicOrdering::Relaxed) * 1000 < checked);
    }
}
