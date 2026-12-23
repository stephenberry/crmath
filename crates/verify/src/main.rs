//! Verifies crmath against MPFR.
//!
//! ```text
//! crmath-verify exhaustive f32::exp2 [f32::log2 ...]   # all 2^32 inputs
//! crmath-verify exhaustive all
//! crmath-verify hard-cases f32::exp2 [f32::log2 ...]   # rewrite their lines in goldens/f32-unary-hard.txt
//! crmath-verify hard-cases all
//! crmath-verify random 1000000000 f32::atan2 [...|all2]  # random pairs, two-argument functions
//! crmath-verify slices f32::atan2 [...|all2]             # exhaustive slices; see `binary.rs`
//! crmath-verify edges f32::atan2 [...|all2]              # every pair of binade edges
//! crmath-verify worst <list.wc> f32::atan2|f32::pow [...] # a CORE-MATH worst-case list
//! crmath-verify pow-search <ymin> <ymax> [bits]           # hard pairs of f32::pow, |y| <= 2^-14
//! crmath-verify atan2-search f32::atan2|f32::atan2_pi <zmin> <zmax> [bits]  # every hard pair near those results
//! crmath-verify triples f32::hypot [...]                 # every exact and halfway result
//! crmath-verify near f32::hypot [...]                    # results just off a midpoint
//! crmath-verify exhaustive f32::powi [f32::powi_const]   # every in-range pair; see `powi.rs`
//! crmath-verify random 1000000000 f32::powi [...]        # random pairs, `powi`
//! crmath-verify edges f32::powi [...]                    # edge pairs, `powi`
//! crmath-verify random 1000000000 f32::pow [...]         # random pairs, `pow`
//! crmath-verify edges|slices|exact f32::pow [...]        # see `pow.rs`
//! crmath-verify random 100000000 f64::exp2 [...]         # random inputs, `f64` functions
//! crmath-verify edges f64::exp2 [...]                    # binade edges and other fixed inputs
//! crmath-verify worst <list.wc> f64::exp2 [...]          # a CORE-MATH worst-case list
//! crmath-verify hard-cases <list.wc> f64::exp2           # rank it into goldens/f64-unary-hard.txt
//! crmath-verify random|edges|worst|hard-cases ... f64::atan2  # the same for `f64` pairs; see `binary_f64.rs`
//! crmath-verify triples|near f64::hypot [...]            # exact, halfway and near-midpoint results, sampled
//! crmath-verify exact f64::pow|f64::powi [...]           # exact and halfway results, sampled; see `pow_f64.rs`
//! crmath-verify random 1000000000 f64::mul_add [...]     # random triples, `mul_add`; see `ternary.rs`
//! crmath-verify edges f32::mul_add [...]                 # every triple of edge values, `mul_add`
//! ```
//!
//! Runs on all cores but two, so the machine stays usable meanwhile.
//!
//! `hard-cases` finds, for each function, the [`HARD_CASES`] inputs whose
//! exact results lie nearest a midpoint between adjacent `f32` values, one per
//! sign and significand: the inputs that are hardest to round, which an
//! implementation sends to its most accurate path unless a special case
//! decides them first. `crmath-digest` adds them to its sampled digests, so a
//! sampled check exercises those paths too. `all` there means every function
//! that is not a `const` twin or a value of `sin_cos`, which share the
//! references of the others.
//!
//! For each input the reference is MPFR's correctly rounded result at the
//! target precision, made IEEE-subnormal with `mpfr_subnormalize` (which uses
//! the first rounding's direction, so no double rounding occurs). Outputs must
//! match bit for bit, except that a NaN matches any NaN: NaN bits are part of
//! the contract but MPFR does not model them, so the library's unit tests
//! check them instead.
//!
//! Run in release mode. An exhaustive run is a proof of correct rounding for
//! that function on every target, since crmath uses one code path built only
//! from operations IEEE 754 defines exactly.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

use rug::Float;
use rug::float::Round;
use rug::ops::AssignRound as _;

mod atan2_search;
mod binary;
mod binary_f64;
mod pow;
mod pow_f64;
mod pow_search;
mod powi;
mod ternary;
mod unary_f64;

/// A one-argument `f32` function and its MPFR reference.
struct Unary {
    name: &'static str,
    f: fn(f32) -> f32,
    /// Applies the function to `w` in place, rounding to `w`'s precision, and
    /// returns the ternary value MPFR reports for that rounding.
    reference: fn(&mut Float) -> std::cmp::Ordering,
}

const UNARY: &[Unary] = &[
    Unary {
        name: "f32::exp2",
        f: crmath::f32::exp2,
        reference: |w| w.exp2_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp2_const",
        f: crmath::f32::exp2_const,
        reference: |w| w.exp2_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp",
        f: crmath::f32::exp,
        reference: |w| w.exp_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp_const",
        f: crmath::f32::exp_const,
        reference: |w| w.exp_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp10",
        f: crmath::f32::exp10,
        reference: |w| w.exp10_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp10_const",
        f: crmath::f32::exp10_const,
        reference: |w| w.exp10_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp_m1",
        f: crmath::f32::exp_m1,
        reference: |w| w.exp_m1_round(Round::Nearest),
    },
    Unary {
        name: "f32::exp_m1_const",
        f: crmath::f32::exp_m1_const,
        reference: |w| w.exp_m1_round(Round::Nearest),
    },
    Unary {
        name: "f32::log2",
        f: crmath::f32::log2,
        reference: |w| w.log2_round(Round::Nearest),
    },
    Unary {
        name: "f32::log2_const",
        f: crmath::f32::log2_const,
        reference: |w| w.log2_round(Round::Nearest),
    },
    Unary {
        name: "f32::ln",
        f: crmath::f32::ln,
        reference: |w| w.ln_round(Round::Nearest),
    },
    Unary {
        name: "f32::ln_const",
        f: crmath::f32::ln_const,
        reference: |w| w.ln_round(Round::Nearest),
    },
    Unary {
        name: "f32::log10",
        f: crmath::f32::log10,
        reference: |w| w.log10_round(Round::Nearest),
    },
    Unary {
        name: "f32::log10_const",
        f: crmath::f32::log10_const,
        reference: |w| w.log10_round(Round::Nearest),
    },
    Unary {
        name: "f32::ln_1p",
        f: crmath::f32::ln_1p,
        reference: |w| w.ln_1p_round(Round::Nearest),
    },
    Unary {
        name: "f32::ln_1p_const",
        f: crmath::f32::ln_1p_const,
        reference: |w| w.ln_1p_round(Round::Nearest),
    },
    Unary {
        name: "f32::cbrt",
        f: crmath::f32::cbrt,
        reference: |w| w.cbrt_round(Round::Nearest),
    },
    Unary {
        name: "f32::cbrt_const",
        f: crmath::f32::cbrt_const,
        reference: |w| w.cbrt_round(Round::Nearest),
    },
    Unary {
        name: "f32::sqrt",
        f: crmath::f32::sqrt,
        reference: |w| w.sqrt_round(Round::Nearest),
    },
    Unary {
        name: "f32::sqrt_const",
        f: crmath::f32::sqrt_const,
        reference: |w| w.sqrt_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin",
        f: crmath::f32::sin,
        reference: |w| w.sin_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_const",
        f: crmath::f32::sin_const,
        reference: |w| w.sin_round(Round::Nearest),
    },
    Unary {
        name: "f32::cos",
        f: crmath::f32::cos,
        reference: |w| w.cos_round(Round::Nearest),
    },
    Unary {
        name: "f32::cos_const",
        f: crmath::f32::cos_const,
        reference: |w| w.cos_round(Round::Nearest),
    },
    Unary {
        name: "f32::tan",
        f: crmath::f32::tan,
        reference: |w| w.tan_round(Round::Nearest),
    },
    Unary {
        name: "f32::tan_const",
        f: crmath::f32::tan_const,
        reference: |w| w.tan_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_pi",
        f: crmath::f32::sin_pi,
        reference: |w| w.sin_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_pi_const",
        f: crmath::f32::sin_pi_const,
        reference: |w| w.sin_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::cos_pi",
        f: crmath::f32::cos_pi,
        reference: |w| w.cos_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::cos_pi_const",
        f: crmath::f32::cos_pi_const,
        reference: |w| w.cos_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::tan_pi",
        f: crmath::f32::tan_pi,
        reference: |w| w.tan_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::tan_pi_const",
        f: crmath::f32::tan_pi_const,
        reference: |w| w.tan_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::asin",
        f: crmath::f32::asin,
        reference: |w| w.asin_round(Round::Nearest),
    },
    Unary {
        name: "f32::asin_const",
        f: crmath::f32::asin_const,
        reference: |w| w.asin_round(Round::Nearest),
    },
    Unary {
        name: "f32::acos",
        f: crmath::f32::acos,
        reference: |w| w.acos_round(Round::Nearest),
    },
    Unary {
        name: "f32::acos_const",
        f: crmath::f32::acos_const,
        reference: |w| w.acos_round(Round::Nearest),
    },
    Unary {
        name: "f32::atan",
        f: crmath::f32::atan,
        reference: |w| w.atan_round(Round::Nearest),
    },
    Unary {
        name: "f32::atan_const",
        f: crmath::f32::atan_const,
        reference: |w| w.atan_round(Round::Nearest),
    },
    Unary {
        name: "f32::asin_pi",
        f: crmath::f32::asin_pi,
        reference: |w| w.asin_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::asin_pi_const",
        f: crmath::f32::asin_pi_const,
        reference: |w| w.asin_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::acos_pi",
        f: crmath::f32::acos_pi,
        reference: |w| w.acos_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::acos_pi_const",
        f: crmath::f32::acos_pi_const,
        reference: |w| w.acos_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::atan_pi",
        f: crmath::f32::atan_pi,
        reference: |w| w.atan_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::atan_pi_const",
        f: crmath::f32::atan_pi_const,
        reference: |w| w.atan_pi_round(Round::Nearest),
    },
    Unary {
        name: "f32::sinh",
        f: crmath::f32::sinh,
        reference: |w| w.sinh_round(Round::Nearest),
    },
    Unary {
        name: "f32::sinh_const",
        f: crmath::f32::sinh_const,
        reference: |w| w.sinh_round(Round::Nearest),
    },
    Unary {
        name: "f32::cosh",
        f: crmath::f32::cosh,
        reference: |w| w.cosh_round(Round::Nearest),
    },
    Unary {
        name: "f32::cosh_const",
        f: crmath::f32::cosh_const,
        reference: |w| w.cosh_round(Round::Nearest),
    },
    Unary {
        name: "f32::tanh",
        f: crmath::f32::tanh,
        reference: |w| w.tanh_round(Round::Nearest),
    },
    Unary {
        name: "f32::tanh_const",
        f: crmath::f32::tanh_const,
        reference: |w| w.tanh_round(Round::Nearest),
    },
    Unary {
        name: "f32::asinh",
        f: crmath::f32::asinh,
        reference: |w| w.asinh_round(Round::Nearest),
    },
    Unary {
        name: "f32::asinh_const",
        f: crmath::f32::asinh_const,
        reference: |w| w.asinh_round(Round::Nearest),
    },
    Unary {
        name: "f32::acosh",
        f: crmath::f32::acosh,
        reference: |w| w.acosh_round(Round::Nearest),
    },
    Unary {
        name: "f32::acosh_const",
        f: crmath::f32::acosh_const,
        reference: |w| w.acosh_round(Round::Nearest),
    },
    Unary {
        name: "f32::atanh",
        f: crmath::f32::atanh,
        reference: |w| w.atanh_round(Round::Nearest),
    },
    Unary {
        name: "f32::atanh_const",
        f: crmath::f32::atanh_const,
        reference: |w| w.atanh_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_cos.0",
        f: |x| crmath::f32::sin_cos(x).0,
        reference: |w| w.sin_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_cos_const.0",
        f: |x| crmath::f32::sin_cos_const(x).0,
        reference: |w| w.sin_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_cos.1",
        f: |x| crmath::f32::sin_cos(x).1,
        reference: |w| w.cos_round(Round::Nearest),
    },
    Unary {
        name: "f32::sin_cos_const.1",
        f: |x| crmath::f32::sin_cos_const(x).1,
        reference: |w| w.cos_round(Round::Nearest),
    },
];

/// The correctly rounded `f32` result of `func` at `x`, from MPFR.
fn reference_f32(func: &Unary, x: f32, w: &mut Float) -> f32 {
    w.assign_round(x, Round::Nearest);
    let dir = (func.reference)(w);
    w.subnormalize_ieee_round(dir, Round::Nearest);
    w.to_f32()
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// How many mismatches to print per function before only counting them.
const SHOW: usize = 20;

fn exhaustive(func: &Unary, threads: usize) -> bool {
    let started = Instant::now();
    let next_chunk = AtomicUsize::new(0);
    let mismatches = AtomicU64::new(0);
    let shown: Mutex<Vec<(u32, f32, f32)>> = Mutex::new(Vec::new());
    let done = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(24);
                loop {
                    let chunk = next_chunk.fetch_add(1, AtomicOrdering::Relaxed);
                    if chunk >= 4096 {
                        break;
                    }
                    let start = (chunk as u32) << 20;
                    for low in 0..1_u32 << 20 {
                        let bits = start | low;
                        let x = f32::from_bits(bits);
                        let got = (func.f)(x);
                        let want = reference_f32(func, x, &mut w);
                        if !same(got, want) {
                            mismatches.fetch_add(1, AtomicOrdering::Relaxed);
                            let mut list = shown.lock().unwrap_or_else(|e| e.into_inner());
                            if list.len() < SHOW {
                                list.push((bits, got, want));
                            }
                        }
                    }
                    let n = done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if n.is_multiple_of(512) {
                        eprintln!(
                            "  {}: {n}/4096 chunks, {:.0} s",
                            func.name,
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            });
        }
    });

    let count = mismatches.load(AtomicOrdering::Relaxed);
    let mut list = shown.into_inner().unwrap_or_else(|e| e.into_inner());
    list.sort_by_key(|m| m.0);
    for (bits, got, want) in &list {
        println!(
            "  x = {:e} (0x{bits:08x}): got {got:e} (0x{:08x}), want {want:e} (0x{:08x})",
            f32::from_bits(*bits),
            got.to_bits(),
            want.to_bits()
        );
    }
    let secs = started.elapsed().as_secs_f64();
    if count == 0 {
        println!(
            "ok   {}: all 2^32 inputs correctly rounded ({secs:.0} s)",
            func.name
        );
        true
    } else {
        println!(
            "FAIL {}: {count} of 2^32 inputs misrounded ({secs:.0} s)",
            func.name
        );
        false
    }
}

/// How many hard cases to keep per function.
const HARD_CASES: usize = 128;

/// Results nearer a midpoint than this, in units in the last place, are
/// collected before the nearest [`HARD_CASES`] are kept. Over 2^32 inputs it
/// leaves about 2^17 candidates per function, far more than are kept.
const HARD_CANDIDATE: f64 = 1.0 / 65536.0;

/// The distance from `func`'s exact result at `x` to the nearest midpoint
/// between adjacent `f32` values, in units of the `f32` spacing there
/// (subnormal spacing below 2^-126), or `None` where the result is zero,
/// infinite, NaN or at least 2^128.
///
/// `w`'s precision bounds the error: 96 bits put the computed result within
/// 2^-72 units of the exact one, far below the distances that are kept.
fn midpoint_distance(func: &Unary, x: f32, w: &mut Float) -> Option<f64> {
    w.assign_round(x, Round::Nearest);
    let _ = (func.reference)(w);
    // w = m 2^exp with 0.5 <= |m| < 1.
    let exp = w.get_exp()?;
    if exp > 128 {
        return None;
    }
    let ulp_exp = (exp - 24).max(-149);
    // Scaling by a power of 2, the fractional part, subtracting 1/2 and the
    // absolute value are all exact.
    *w >>= ulp_exp;
    w.abs_mut();
    w.fract_mut();
    *w -= 0.5;
    w.abs_mut();
    Some(w.to_f64())
}

/// The [`HARD_CASES`] inputs of `func` whose results lie nearest a midpoint,
/// at most one per sign and significand, with their distances, in increasing
/// order of input bits.
///
/// One per significand, because scaling symmetries repeat a hard significand
/// across binades (`cbrt(8 x) = 2 cbrt(x)`, and `x/pi` for the `pi` forms'
/// tiny inputs) and would otherwise fill the list with a few significands.
fn hard_cases(func: &Unary, threads: usize) -> Vec<(u32, f64)> {
    let started = Instant::now();
    let next_chunk = AtomicUsize::new(0);
    let found: Mutex<Vec<(u32, f64)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(96);
                let mut mine = Vec::new();
                loop {
                    let chunk = next_chunk.fetch_add(1, AtomicOrdering::Relaxed);
                    if chunk >= 4096 {
                        break;
                    }
                    let start = (chunk as u32) << 20;
                    for low in 0..1_u32 << 20 {
                        let bits = start | low;
                        let x = f32::from_bits(bits);
                        if let Some(d) = midpoint_distance(func, x, &mut w)
                            && d < HARD_CANDIDATE
                        {
                            mine.push((bits, d));
                        }
                    }
                }
                found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
            });
        }
    });
    let mut found = found.into_inner().unwrap_or_else(|e| e.into_inner());
    let candidates = found.len();
    found.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let mut seen = std::collections::BTreeSet::new();
    found.retain(|c| seen.len() < HARD_CASES && seen.insert(c.0 & 0x807f_ffff));
    let nearest = found.first().map_or(f64::NAN, |c| c.1.log2());
    let farthest = found.last().map_or(f64::NAN, |c| c.1.log2());
    println!(
        "{}: {} of {candidates} candidates, 2^{nearest:.1} to 2^{farthest:.1} ulp from a midpoint ({:.0} s)",
        func.name,
        found.len(),
        started.elapsed().as_secs_f64()
    );
    found.sort_by_key(|c| c.0);
    found
}

fn hard_cases_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../goldens/f32-unary-hard.txt")
}

/// Finds the hard cases of each selected function and rewrites its lines of
/// `goldens/f32-unary-hard.txt`, keeping the other functions' lines.
fn write_hard_cases(selected: &[&Unary], threads: usize) -> ExitCode {
    let path = hard_cases_path();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let mut lines: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let Some(name) = line.split_whitespace().next() else {
            continue;
        };
        lines
            .entry(name.to_owned())
            .or_default()
            .push(line.to_owned());
    }
    for func in selected {
        let cases = hard_cases(func, threads);
        lines.insert(
            func.name.to_owned(),
            cases
                .iter()
                .map(|(bits, d)| format!("{} {bits:08x} {:.1}", func.name, d.log2()))
                .collect(),
        );
    }
    let mut out = String::from(
        "# For each one-argument f32 function, the inputs whose exact results lie\n\
         # nearest a midpoint between adjacent f32 values, one per sign and\n\
         # significand: `<function> <input bits>\n\
         # <log2 of the distance, in units in the last place>`. Found with MPFR by\n\
         # `cargo run --release -p crmath-verify -- hard-cases <f32::name ...|all>`;\n\
         # crmath-digest adds them to its sampled digests.\n",
    );
    for line in lines.values().flatten() {
        out.push_str(line);
        out.push('\n');
    }
    if let Err(err) = std::fs::write(&path, out) {
        eprintln!("cannot write {}: {err}", path.display());
        return ExitCode::FAILURE;
    }
    println!("wrote {}", path.display());
    ExitCode::SUCCESS
}

/// Leave two cores free, so the machine stays usable during a run that
/// takes minutes per function.
fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get().saturating_sub(2))
        .max(1)
}

/// `random <count> <names|all2>`, `slices <names|all2>`, `edges <names|all2>`,
/// and for `hypot`, `triples <names>` and `near <names>`.
fn main_binary(command: &str, args: &[String]) -> ExitCode {
    let (count, list, names) = match f32_pair_args(command, args) {
        Some(parsed) => parsed,
        None => {
            eprintln!(
                "usage: crmath-verify <random <count>|worst <list>|...> <f32::name ...|all2>"
            );
            return ExitCode::from(2);
        }
    };
    let mut funcs = Vec::new();
    for n in names {
        if n == "all2" {
            funcs.extend(binary::BINARY.iter());
        } else if let Some(f) = binary::BINARY.iter().find(|b| b.name == n) {
            funcs.push(f);
        } else {
            eprintln!("unknown two-argument function `{n}`");
            return ExitCode::from(2);
        }
    }
    let ok = match (command, list) {
        ("worst", Some(path)) => binary::worst(&funcs, &path, threads()),
        ("random", _) => binary::random(&funcs, count, threads()),
        ("slices", _) => binary::slices(&funcs, threads()),
        ("triples", _) => binary::triples(&funcs, threads()),
        ("near", _) => binary::near(&funcs, threads()),
        _ => binary::edges(&funcs, threads()),
    };
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `exhaustive <names>`, `random <count> <names>` and `edges <names>` for
/// `powi`, whose second argument is an `i32`.
fn main_powi(command: &str, args: &[String]) -> ExitCode {
    let (count, names) = if command == "random" {
        match args.split_first().map(|(c, rest)| (c.parse::<u64>(), rest)) {
            Some((Ok(count), rest)) => (count, rest),
            _ => {
                eprintln!("usage: crmath-verify random <count> <f32::powi ...>");
                return ExitCode::from(2);
            }
        }
    } else {
        (0, args)
    };
    let mut funcs = Vec::new();
    for n in names {
        match powi::POWI.iter().find(|p| p.name == n) {
            Some(p) => funcs.push(p),
            None => {
                eprintln!("`{n}` is not a `powi` function; check them separately");
                return ExitCode::from(2);
            }
        }
    }
    let ok = match command {
        "exhaustive" => powi::exhaustive(&funcs, threads()),
        "random" => powi::random(&funcs, count, threads()),
        "edges" => powi::edges(&funcs, threads()),
        _ => {
            eprintln!("`{command}` does not apply to `powi`");
            return ExitCode::from(2);
        }
    };
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// The count of `random <count>` or the list of `worst <list>`, and the
/// names after them, for the two-argument `f32` functions.
fn f32_pair_args<'a>(
    command: &str,
    args: &'a [String],
) -> Option<(u64, Option<PathBuf>, &'a [String])> {
    match command {
        "random" => match args.split_first() {
            Some((c, rest)) => Some((c.parse().ok()?, None, rest)),
            None => None,
        },
        "worst" => args
            .split_first()
            .map(|(path, rest)| (0, Some(PathBuf::from(path)), rest)),
        _ => Some((0, None, args)),
    }
}

/// `random <count> <names>`, `edges`, `slices`, `exact` and `worst <list>`
/// for `pow`.
fn main_pow(command: &str, args: &[String]) -> ExitCode {
    let (count, list, names) = match f32_pair_args(command, args) {
        Some(parsed) => parsed,
        None => {
            eprintln!("usage: crmath-verify <random <count>|worst <list>|...> <f32::pow ...>");
            return ExitCode::from(2);
        }
    };
    let mut funcs = Vec::new();
    for n in names {
        match pow::POW.iter().find(|p| p.name == n) {
            Some(p) => funcs.push(p),
            None => {
                eprintln!("`{n}` is not a `pow` function; check them separately");
                return ExitCode::from(2);
            }
        }
    }
    let ok = match (command, list) {
        ("worst", Some(path)) => pow::worst(&funcs, &path, threads()),
        ("random", _) => pow::random(&funcs, count, threads()),
        ("edges", _) => pow::edges(&funcs, threads()),
        ("slices", _) => pow::slices(&funcs, threads()),
        ("exact", _) => pow::exact(&funcs, threads()),
        _ => {
            eprintln!("`{command}` does not apply to `pow`");
            return ExitCode::from(2);
        }
    };
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `random <count> <names>`, `edges <names>`, `worst <list> <names>` and
/// `hard-cases <list> <names>` for the `f64` functions; see `unary_f64.rs`.
fn main_f64(command: &str, args: &[String]) -> ExitCode {
    let usage = || {
        eprintln!(
            "usage: crmath-verify <random <count>|edges|worst <list>|hard-cases <list>|triples|near|exact> <f64::name ...>"
        );
        ExitCode::from(2)
    };
    let (count, list, names) = match command {
        "random" => match args.split_first().map(|(c, rest)| (c.parse::<u64>(), rest)) {
            Some((Ok(count), rest)) => (count, None, rest),
            _ => return usage(),
        },
        "worst" | "hard-cases" => match args.split_first() {
            Some((path, rest)) => (0, Some(PathBuf::from(path)), rest),
            None => return usage(),
        },
        "edges" | "triples" | "near" | "exact" => (0, None, args),
        _ => return usage(),
    };
    if names
        .iter()
        .any(|n| binary_f64::BINARY_F64.iter().any(|f| f.name == n))
    {
        return main_binary_f64(command, count, list, names);
    }
    let mut funcs = Vec::new();
    for n in names {
        match unary_f64::UNARY_F64.iter().find(|f| f.name == n) {
            Some(f) => funcs.push(f),
            None => {
                eprintln!("unknown f64 function `{n}`");
                return ExitCode::from(2);
            }
        }
    }
    let ok = match (command, list) {
        ("random", _) => unary_f64::random(&funcs, count, threads()),
        ("worst", Some(path)) => unary_f64::worst(&funcs, &path, threads()),
        ("hard-cases", Some(path)) => unary_f64::write_hard_cases(&funcs, &path),
        _ => unary_f64::edges(&funcs, threads()),
    };
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// [`main_f64`] for the two-argument `f64` functions; see `binary_f64.rs`.
fn main_binary_f64(command: &str, count: u64, list: Option<PathBuf>, names: &[String]) -> ExitCode {
    let mut funcs = Vec::new();
    for n in names {
        match binary_f64::BINARY_F64.iter().find(|f| f.name == n) {
            Some(f) => funcs.push(f),
            None => {
                eprintln!("unknown two-argument f64 function `{n}`");
                return ExitCode::from(2);
            }
        }
    }
    let ok = match (command, list) {
        ("random", _) => binary_f64::random(&funcs, count, threads()),
        ("worst", Some(path)) => binary_f64::worst(&funcs, &path, threads()),
        ("hard-cases", Some(path)) => binary_f64::write_hard_cases(&funcs, &path),
        ("triples", _) => binary_f64::triples(&funcs, threads()),
        ("near", _) => binary_f64::near(&funcs, threads()),
        ("exact", _) => pow_f64::exact(&funcs, threads()),
        _ => binary_f64::edges(&funcs, threads()),
    };
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `pow-search <ymin> <ymax> [bits]`; see `pow_search.rs`.
fn main_pow_search(args: &[String]) -> ExitCode {
    let parse = |t: &String| crate::unary_f64::parse_token(t).map(|(lo, _)| f64::from_bits(lo));
    let (Some(ymin), Some(ymax)) = (args.first().and_then(parse), args.get(1).and_then(parse))
    else {
        eprintln!("usage: crmath-verify pow-search <ymin> <ymax> [bits]");
        return ExitCode::from(2);
    };
    let bits = args.get(2).and_then(|b| b.parse().ok()).unwrap_or(44);
    #[allow(clippy::cast_possible_truncation, reason = "f32 values")]
    let ok = pow_search::search(ymin as f32, ymax as f32, bits, threads());
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `atan2-search <name> <zmin> <zmax> [bits]`; see `atan2_search.rs`.
fn main_atan2_search(args: &[String]) -> ExitCode {
    let parse = |t: &String| crate::unary_f64::parse_token(t).map(|(lo, _)| f64::from_bits(lo));
    let (Some(name), Some(zmin), Some(zmax)) = (
        args.first(),
        args.get(1).and_then(parse),
        args.get(2).and_then(parse),
    ) else {
        eprintln!(
            "usage: crmath-verify atan2-search f32::atan2|f32::atan2_pi <zmin> <zmax> [bits]"
        );
        return ExitCode::from(2);
    };
    let bits = args.get(3).and_then(|b| b.parse().ok()).unwrap_or(44);
    #[allow(clippy::cast_possible_truncation, reason = "f32 values")]
    let ok = atan2_search::search(name, zmin as f32, zmax as f32, bits, threads());
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `random <count> <names>` and `edges <names>` for `mul_add`; see
/// `ternary.rs`.
fn main_ternary(command: &str, args: &[String]) -> ExitCode {
    let (count, names) = match command {
        "random" => match args.split_first().map(|(c, rest)| (c.parse::<u64>(), rest)) {
            Some((Ok(count), rest)) => (count, rest),
            _ => {
                eprintln!("usage: crmath-verify random <count> <f32::mul_add ...>");
                return ExitCode::from(2);
            }
        },
        "edges" => (0, args),
        _ => {
            eprintln!("`{command}` does not apply to `mul_add`");
            return ExitCode::from(2);
        }
    };
    let mut funcs = Vec::new();
    for n in names {
        match ternary::TERNARY.iter().find(|t| t.name == n) {
            Some(t) => funcs.push(t),
            None => {
                eprintln!("`{n}` is not a `mul_add` function; check it separately");
                return ExitCode::from(2);
            }
        }
    }
    let ok = if command == "random" {
        ternary::random(&funcs, count, threads())
    } else {
        ternary::edges(&funcs, threads())
    };
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, names)) = args.split_first() else {
        eprintln!(
            "usage: crmath-verify <exhaustive|hard-cases|random|slices|edges|triples|near|exact> ..."
        );
        return ExitCode::from(2);
    };
    if command == "pow-search" {
        return main_pow_search(names);
    }
    if command == "atan2-search" {
        return main_atan2_search(names);
    }
    if names
        .iter()
        .any(|n| ternary::TERNARY.iter().any(|t| t.name == n))
    {
        return main_ternary(command, names);
    }
    if names.iter().any(|n| n.starts_with("f64::")) {
        return main_f64(command, names);
    }
    if names.iter().any(|n| powi::POWI.iter().any(|p| p.name == n)) {
        return main_powi(command, names);
    }
    if names.iter().any(|n| pow::POW.iter().any(|p| p.name == n)) {
        return main_pow(command, names);
    }
    if matches!(
        command.as_str(),
        "random" | "slices" | "edges" | "triples" | "near" | "worst"
    ) {
        return main_binary(command, names);
    }
    let hard = match command.as_str() {
        "exhaustive" => false,
        "hard-cases" => true,
        _ => {
            eprintln!("unknown command `{command}`");
            return ExitCode::from(2);
        }
    };
    let selected: Vec<&Unary> = if names.iter().any(|n| n == "all") {
        UNARY
            .iter()
            .filter(|u| !hard || !(u.name.ends_with("_const") || u.name.contains('.')))
            .collect()
    } else {
        let mut out = Vec::new();
        for n in names {
            match UNARY.iter().find(|u| u.name == n) {
                Some(u) => out.push(u),
                None => {
                    eprintln!("unknown function `{n}`");
                    return ExitCode::from(2);
                }
            }
        }
        out
    };
    let threads = threads();
    if hard {
        return write_hard_cases(&selected, threads);
    }
    let mut ok = true;
    for func in selected {
        ok &= exhaustive(func, threads);
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
