//! Checks of the three-argument functions, `mul_add`, against MPFR.
//!
//! 2^96 or 2^192 inputs cannot be enumerated, so there are two kinds of run:
//!
//! - `random <count>`: the first `count` of the reproducible pseudo-random
//!   triples of [`ternary_random_triple`], which `crmath-digest` hashes a
//!   prefix of. They are built to reach exact cancellation, ties decided by
//!   an addend far below the product, every alignment of the addend, and
//!   overflow and underflow.
//! - `edges`: every triple of [`ternary_edge_triples`], which
//!   `crmath-digest` hashes too.
//!
//! The reference is MPFR's `mpfr_fma`, which rounds `a * b + c` once to the
//! target precision, made IEEE-subnormal with the first rounding's direction.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

use crmath_digest::{Width, ternary_edge_triples, ternary_random_triple};
use rug::Float;
use rug::float::Round;
use rug::ops::AssignRound as _;

/// A three-argument function, called as `f(a, b, c)` for `a * b + c`.
#[derive(Clone, Copy)]
enum Function {
    F32(fn(f32, f32, f32) -> f32),
    F64(fn(f64, f64, f64) -> f64),
}

/// A three-argument function under test.
pub struct Ternary {
    pub name: &'static str,
    f: Function,
}

pub const TERNARY: &[Ternary] = &[
    Ternary {
        name: "f32::mul_add",
        f: Function::F32(crmath::f32::mul_add),
    },
    Ternary {
        name: "f32::mul_add_const",
        f: Function::F32(crmath::f32::mul_add_const),
    },
    Ternary {
        name: "f64::mul_add",
        f: Function::F64(crmath::f64::mul_add),
    },
    Ternary {
        name: "f64::mul_add_const",
        f: Function::F64(crmath::f64::mul_add_const),
    },
];

/// How many mismatches to print per function before only counting them.
const SHOW: usize = 20;

/// A misrounded input, as bits: `(a, b, c)`, the result and MPFR's.
type Mismatch = ((u64, u64, u64), u64, u64);

/// The `f32` whose bits are the low 32 of `bits`.
fn f32_of(bits: u64) -> f32 {
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    f32::from_bits(bits as u32)
}

impl Ternary {
    fn width(&self) -> Width {
        match self.f {
            Function::F32(_) => Width::F32,
            Function::F64(_) => Width::F64,
        }
    }

    /// The function's result and MPFR's at the triple of bits `(a, b, c)`, as
    /// bits. `w` holds the target precision; `wb` and `wc` at least as much.
    fn results(
        &self,
        (a, b, c): (u64, u64, u64),
        w: &mut Float,
        wb: &mut Float,
        wc: &mut Float,
    ) -> (u64, u64, bool) {
        match self.f {
            Function::F32(f) => {
                let (a, b, c) = (f32_of(a), f32_of(b), f32_of(c));
                let got = f(a, b, c);
                w.assign_round(a, Round::Nearest);
                wb.assign_round(b, Round::Nearest);
                wc.assign_round(c, Round::Nearest);
                let dir = w.mul_add_round(wb, wc, Round::Nearest);
                w.subnormalize_ieee_round(dir, Round::Nearest);
                let want = w.to_f32();
                let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                (u64::from(got.to_bits()), u64::from(want.to_bits()), same)
            }
            Function::F64(f) => {
                let (a, b, c) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
                let got = f(a, b, c);
                w.assign_round(a, Round::Nearest);
                wb.assign_round(b, Round::Nearest);
                wc.assign_round(c, Round::Nearest);
                let dir = w.mul_add_round(wb, wc, Round::Nearest);
                w.subnormalize_ieee_round(dir, Round::Nearest);
                let want = w.to_f64();
                let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                (got.to_bits(), want.to_bits(), same)
            }
        }
    }
}

/// Checks `func` on `count` triples, `triple(i)` for `i` in `0..count`, on
/// `threads` threads, and prints the outcome under `label`. A NaN matches any
/// NaN: MPFR does not model NaN bits, so the library's unit tests check them.
fn check(
    func: &Ternary,
    label: &str,
    count: u64,
    triple: &(dyn Fn(u64) -> (u64, u64, u64) + Sync),
    threads: usize,
) -> bool {
    const CHUNK: u64 = 1 << 16;
    let started = Instant::now();
    let precision = match func.width() {
        Width::F32 => 24,
        Width::F64 => 53,
    };
    let units = count.div_ceil(CHUNK);
    let report = (units / 32).max(1);
    let next = AtomicU64::new(0);
    let done = AtomicU64::new(0);
    let mismatches = AtomicU64::new(0);
    let shown: Mutex<Vec<Mismatch>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(precision);
                let mut wb = Float::new(precision);
                let mut wc = Float::new(precision);
                loop {
                    let unit = next.fetch_add(1, AtomicOrdering::Relaxed);
                    if unit >= units {
                        break;
                    }
                    for i in unit * CHUNK..((unit + 1) * CHUNK).min(count) {
                        let t = triple(i);
                        let (got, want, same) = func.results(t, &mut w, &mut wb, &mut wc);
                        if !same {
                            mismatches.fetch_add(1, AtomicOrdering::Relaxed);
                            let mut list = shown.lock().unwrap_or_else(|e| e.into_inner());
                            if list.len() < SHOW {
                                list.push((t, got, want));
                            }
                        }
                    }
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
    let bad = mismatches.load(AtomicOrdering::Relaxed);
    let mut list = shown.into_inner().unwrap_or_else(|e| e.into_inner());
    list.sort_unstable();
    let show = |bits: u64| match func.width() {
        Width::F32 => format!("{:e} (0x{bits:08x})", f32_of(bits)),
        Width::F64 => format!("{:e} (0x{bits:016x})", f64::from_bits(bits)),
    };
    for ((a, b, c), got, want) in &list {
        println!(
            "  a = {}, b = {}, c = {}: got {}, want {}",
            show(*a),
            show(*b),
            show(*c),
            show(*got),
            show(*want)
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

/// The first `count` random triples of each function's format.
pub fn random(funcs: &[&Ternary], count: u64, threads: usize) -> bool {
    let mut ok = true;
    for func in funcs {
        let width = func.width();
        ok &= check(
            func,
            "random",
            count,
            &|i| ternary_random_triple(width, i),
            threads,
        );
    }
    ok
}

/// Every triple of the edge values of each function's format.
pub fn edges(funcs: &[&Ternary], threads: usize) -> bool {
    let mut ok = true;
    for func in funcs {
        let triples: Vec<(u64, u64, u64)> = ternary_edge_triples(func.width()).collect();
        let triple = |i: u64| triples[usize::try_from(i).unwrap_or(usize::MAX)];
        ok &= check(func, "edges", triples.len() as u64, &triple, threads);
    }
    ok
}
