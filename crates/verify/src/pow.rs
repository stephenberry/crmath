//! Checks of `pow`, `x^y` for `f32` `x` and `y`, against MPFR.
//!
//! - `random <count>`: the first `count` of the reproducible pairs of
//!   [`pow_random_pair`].
//! - `edges`: every pair of [`pow_edge_pairs`].
//! - `slices`: exhaustive slices, 2^32 pairs each: every `x` against each `y`
//!   of [`SLICE_Y`], and every `y` against each `x` of [`SLICE_X`].
//! - `exact`: every pair whose result is exact or halfway between two `f32`
//!   values and near the `f32` range, with both signs of `x`, and with `x` and
//!   `y` each also moved one unit either way, the pairs just off them.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

use crmath_digest::{pow_edge_pairs, pow_exact_pairs, pow_random_pair};
use rug::Float;
use rug::float::Round;
use rug::ops::{AssignRound as _, PowAssignRound as _};

/// A function of two `f32`s under test, called as `f(x, y)`.
pub struct Pow {
    pub name: &'static str,
    pub f: fn(f32, f32) -> f32,
}

pub const POW: &[Pow] = &[
    Pow {
        name: "f32::pow",
        f: crmath::f32::pow,
    },
    Pow {
        name: "f32::pow_const",
        f: crmath::f32::pow_const,
    },
];

/// The `y` of each slice over every `x`: square roots and their odd powers,
/// a cube root's neighbourhood, an irrational exponent, a small and a large
/// one, and negative ones.
const SLICE_Y: [f32; 6] = [0.5, 1.5, -0.5, 1.0 / 3.0, core::f32::consts::PI, -2.5e-3];

/// The `x` of each slice over every `y`: 2 (results exact at every integer and
/// many dyadic `y`), 10, `RN(0.1)`, and the `f32` value just above 1, whose
/// powers stay in range for `|y|` up to about `2^30`.
const SLICE_X: [f32; 4] = [2.0, 10.0, 0.1, 1.000_000_1];

/// MPFR's correctly rounded `x^y`, made IEEE-subnormal.
fn mpfr_pow(x: f32, y: f32, w: &mut Float, wy: &mut Float) -> f32 {
    w.assign_round(x, Round::Nearest);
    wy.assign_round(y, Round::Nearest);
    let dir = w.pow_assign_round(&*wy, Round::Nearest);
    w.subnormalize_ieee_round(dir, Round::Nearest);
    w.to_f32()
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// How many mismatches to print per run before only counting them.
const SHOW: usize = 20;

/// A mismatch to print: the function's index, the inputs' bits and the
/// results.
struct Mismatch {
    func: usize,
    x: u32,
    y: u32,
    got: f32,
    want: f32,
}

/// Mismatches found so far, shared between threads.
struct Tally {
    checked: AtomicU64,
    mismatches: Vec<AtomicU64>,
    shown: Mutex<Vec<Mismatch>>,
}

impl Tally {
    fn new(funcs: usize) -> Self {
        Self {
            checked: AtomicU64::new(0),
            mismatches: (0..funcs).map(|_| AtomicU64::new(0)).collect(),
            shown: Mutex::new(Vec::new()),
        }
    }

    /// Checks every function at `(x, y)` against MPFR.
    fn check(&self, funcs: &[&Pow], xb: u32, yb: u32, w: &mut Float, wy: &mut Float) {
        let (x, y) = (f32::from_bits(xb), f32::from_bits(yb));
        let want = mpfr_pow(x, y, w, wy);
        for (i, func) in funcs.iter().enumerate() {
            let got = (func.f)(x, y);
            if !same(got, want) {
                self.mismatches[i].fetch_add(1, AtomicOrdering::Relaxed);
                let mut list = self.shown.lock().unwrap_or_else(|e| e.into_inner());
                if list.len() < SHOW {
                    list.push(Mismatch {
                        func: i,
                        x: xb,
                        y: yb,
                        got,
                        want,
                    });
                }
            }
        }
    }

    /// Prints the outcome for each function; true if every result matched.
    fn report(self, funcs: &[&Pow], label: &str, secs: f64) -> bool {
        let count = self.checked.load(AtomicOrdering::Relaxed);
        let mut list = self.shown.into_inner().unwrap_or_else(|e| e.into_inner());
        list.sort_by_key(|m| (m.func, m.x, m.y));
        for m in &list {
            println!(
                "  {}: x = {:e} (0x{:08x}), y = {:e} (0x{:08x}): got {:e} (0x{:08x}), want {:e} (0x{:08x})",
                funcs[m.func].name,
                f32::from_bits(m.x),
                m.x,
                f32::from_bits(m.y),
                m.y,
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
                    "ok   {} {label}: {count} inputs correctly rounded ({secs:.0} s)",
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

/// Checks the pairs `pair(i)` for `i` in `0..count`, in chunks spread over
/// `threads`.
fn check_pairs(
    funcs: &[&Pow],
    label: &str,
    count: u64,
    pair: &(dyn Fn(u64) -> (u32, u32) + Sync),
    threads: usize,
) -> bool {
    const CHUNK: u64 = 1 << 16;
    let started = Instant::now();
    let tally = Tally::new(funcs.len());
    let next = AtomicU64::new(0);
    let done = AtomicUsize::new(0);
    let chunks = count.div_ceil(CHUNK);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(24);
                let mut wy = Float::new(24);
                loop {
                    let chunk = next.fetch_add(1, AtomicOrdering::Relaxed);
                    if chunk >= chunks {
                        break;
                    }
                    let end = ((chunk + 1) * CHUNK).min(count);
                    for i in chunk * CHUNK..end {
                        let (x, y) = pair(i);
                        tally.check(funcs, x, y, &mut w, &mut wy);
                    }
                    tally
                        .checked
                        .fetch_add(end - chunk * CHUNK, AtomicOrdering::Relaxed);
                    let n = done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if n.is_multiple_of(8192) {
                        eprintln!(
                            "  {label}: {n}/{chunks} chunks, {:.0} s",
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });
    tally.report(funcs, label, started.elapsed().as_secs_f64())
}

/// `random <count>`: the first `count` random pairs.
pub fn random(funcs: &[&Pow], count: u64, threads: usize) -> bool {
    check_pairs(funcs, "random", count, &pow_random_pair, threads)
}

/// `worst <file>`: every pair of the worst-case list at `path`, as `(x, y)`.
pub fn worst(funcs: &[&Pow], path: &std::path::Path, threads: usize) -> bool {
    let pairs = match crate::binary::read_f32_pairs(path) {
        Ok(pairs) => pairs,
        Err(err) => {
            eprintln!("{err}");
            return false;
        }
    };
    #[allow(clippy::cast_possible_truncation, reason = "i < pairs.len()")]
    let pair = |i: u64| pairs[i as usize];
    check_pairs(funcs, "worst", pairs.len() as u64, &pair, threads)
}

/// `edges`: every edge pair.
pub fn edges(funcs: &[&Pow], threads: usize) -> bool {
    let pairs: Vec<(u32, u32)> = pow_edge_pairs().collect();
    #[allow(clippy::cast_possible_truncation, reason = "i < pairs.len()")]
    let pair = |i: u64| pairs[i as usize];
    check_pairs(funcs, "edges", pairs.len() as u64, &pair, threads)
}

/// `slices`: every `x` against each `y` of [`SLICE_Y`], and every `y` against
/// each `x` of [`SLICE_X`].
pub fn slices(funcs: &[&Pow], threads: usize) -> bool {
    let mut ok = true;
    for y in SLICE_Y {
        let yb = y.to_bits();
        #[allow(clippy::cast_possible_truncation, reason = "i < 2^32")]
        let pair = move |i: u64| (i as u32, yb);
        ok &= check_pairs(funcs, &format!("x, y = {y:e}"), 1 << 32, &pair, threads);
    }
    for x in SLICE_X {
        let xb = x.to_bits();
        #[allow(clippy::cast_possible_truncation, reason = "i < 2^32")]
        let pair = move |i: u64| (xb, i as u32);
        ok &= check_pairs(funcs, &format!("x = {x:e}, y"), 1 << 32, &pair, threads);
    }
    ok
}

/// `exact`: every exact and halfway pair, with both signs of `x`, and its
/// neighbours one unit away in `x`, `y` or both.
pub fn exact(funcs: &[&Pow], threads: usize) -> bool {
    let base: Vec<(u32, u32)> = pow_exact_pairs()
        .into_iter()
        .map(|(x, y, _)| (x, y))
        .collect();
    let mut pairs = Vec::with_capacity(base.len() * 18);
    for &(x, y) in &base {
        for dx in [0_i32, -1, 1] {
            for dy in [0_i32, -1, 1] {
                let xn = x.wrapping_add_signed(dx);
                let yn = y.wrapping_add_signed(dy);
                pairs.push((xn, yn));
                pairs.push((xn | 0x8000_0000, yn));
            }
        }
    }
    println!(
        "exact: {} exact or halfway pairs, {} with neighbours and signs",
        base.len(),
        pairs.len()
    );
    #[allow(clippy::cast_possible_truncation, reason = "i < pairs.len()")]
    let pair = |i: u64| pairs[i as usize];
    check_pairs(funcs, "exact", pairs.len() as u64, &pair, threads)
}
