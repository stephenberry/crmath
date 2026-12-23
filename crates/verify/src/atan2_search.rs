//! A complete search for the pairs whose `f32::atan2` or `f32::atan2_pi`
//! result lies near a midpoint between two `f32` values.
//!
//! `atan2-search <f32::atan2|f32::atan2_pi> <zmin> <zmax> [bits]` takes every
//! midpoint `z` between consecutive `f32` values from `zmin` up to `zmax`
//! (both `f32` values, `0 <= zmin < zmax <= RN(pi)`, or `<= 1` for the `pi`
//! form), and finds every pair `(y, x)` of finite nonzero `f32` values whose
//! result lies within the radius below of `z`. It prints, as CORE-MATH's lists
//! do, `y,x # k` for each one whose result has at least `bits` identical bits
//! after the round bit (default 44), and a summary. The ratios equal to a
//! midpoint (`atan2` at subnormal results, where `atan(z)` lies below `z` by
//! about `z^3/3`) are only counted.
//!
//! **Why continued fractions find them all.** By symmetry (`y` negated) only
//! `y > 0` matters, where the result is `atan(r)` for `x > 0` and
//! `pi - atan(r)` for `x < 0`, with `r = y/|x|` (both over `pi` for the `pi`
//! form). For `z` below `pi/2` (`1/2`) only the first can come within the
//! radius, which is below the distance from `z` to `pi/2`, and above it only
//! the second. Either lies near `z` only if `r` lies near `T = |tan z|`
//! (`|tan(pi z)|`). Write `T = A 2^s` with `A` in `[1, 2)`. Every ratio of two
//! `f32` values is `r = (P/Q) 2^s` with integers `0 < P < 2^25` and
//! `0 < Q < 2^24`: with `y = Y 2^a` and `|x| = X 2^b` for integers
//! `Y, X < 2^24`, move the power of 2 into the numerator if `r/2^s` needs it
//! (`P = Y 2^j < 2^25` as `P/X < 2`), or else into the denominator
//! (`Q = X 2^j <= Y < 2^24` as `Y/Q >= 1`). If `|r/T - 1| < 2^-50`, then
//! `|A - P/Q| < 2^-49`, and `A' = A + O(2^-126)`, the value whose continued
//! fraction the search expands, has `|A' - P/Q| < 1/(2 Q^2)`; by Legendre's
//! theorem `P/Q` in lowest terms, `p/q`, is a convergent of `A'`, with
//! `p <= P` and `q <= Q`. So the convergents of `A'` with `q < 2^24` and
//! `p < 2^25` include every ratio within `2^-50` of `T` relative, and so every
//! result within `2^-51.01 sin(2z)` of `z` (`2^-51.01 sin(2 pi z)/pi`), as
//! `d(tan t)/tan t = 2 dt/sin(2t)`.
//!
//! A convergent whose numerator's odd part reaches `2^24` is no ratio of
//! `f32` values and is skipped. For the others, a cheap estimate of the
//! result's distance from `z` passes those that may lie within twice the
//! target, and MPFR measures those exactly at 192 bits: counts are exact up to
//! about 165, and capped at 160.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use rug::Float;
use rug::float::{Constant, Round};

/// The working precision.
const PREC: u32 = 192;

/// The largest count reported.
const CAP: u32 = 160;

/// The two functions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Atan2,
    Atan2Pi,
}

/// What the search found over some midpoints.
struct Tally {
    /// `(y bits, x bits, count)` of each reported pair.
    found: Vec<(u32, u32, u32)>,
    /// The largest count among measured pairs whose ratio is not a midpoint
    /// exactly, and its pair.
    max_bits: u32,
    max_pair: (u32, u32),
    /// The ratios equal to a midpoint exactly (`atan2` at subnormal results).
    exact: u64,
    /// The least completeness radius over the midpoints, as `log2` of the
    /// radius over the unit in the last place at `z`.
    min_radius_log2: f64,
    /// The pairs measured with MPFR.
    measured: u64,
}

impl Tally {
    fn new() -> Self {
        Self {
            found: Vec::new(),
            max_bits: 0,
            max_pair: (0, 0),
            exact: 0,
            min_radius_log2: f64::INFINITY,
            measured: 0,
        }
    }
}

/// `2^e` for `e` in the normal binary64 range, exactly.
fn p2(e: i32) -> f64 {
    f64::from_bits(u64::try_from(1023 + e).unwrap_or(0) << 52)
}

/// `(y, x)` bits of a pair of `f32` values with ratio `(p/q) 2^s`, `x`
/// negative if `upper`, if there is one (the odd part of `p` below `2^24`).
fn representative(p: u64, q: u64, s: i32, upper: bool) -> Option<(u32, u32)> {
    let (tp, tq) = (p.trailing_zeros(), q.trailing_zeros());
    let (po, qo) = (p >> tp, q >> tq);
    if po >= 1 << 24 || qo >= 1 << 24 {
        return None;
    }
    // r = po/qo 2^e; y = po 2^(e + c) and |x| = qo 2^c, with c the least
    // shift that puts y's last bit at or above 2^-149.
    let e = s + i32::try_from(tp).ok()? - i32::try_from(tq).ok()?;
    let c = (-149 - e).max(0);
    #[allow(clippy::cast_precision_loss, reason = "below 2^24")]
    let (y, x) = (po as f64 * p2(e + c), qo as f64 * p2(c));
    #[allow(clippy::cast_possible_truncation, reason = "f32 values exactly")]
    let (yf, xf) = (y as f32, x as f32);
    if !(f64::from(yf) == y && f64::from(xf) == x && yf.is_finite() && xf.is_finite()) {
        return None;
    }
    let xf = if upper { -xf } else { xf };
    Some((yf.to_bits(), xf.to_bits()))
}

/// The count of identical bits after the round bit of `theta` against the
/// midpoint `z` with unit `unit`: the largest `k` with
/// `|theta - z| < 2^-(k + 1) unit`, at most [`CAP`].
fn bits_from(theta: &Float, z: &Float, unit: f64) -> u32 {
    let d = Float::with_val(PREC, theta - z).abs() / unit;
    if d.is_zero() {
        return CAP;
    }
    let e = d.get_exp().unwrap_or(0);
    u32::try_from((-e - 1).clamp(0, i32::try_from(CAP).unwrap_or(0))).unwrap_or(0)
}

/// The fixed state of one midpoint.
struct Midpoint<'a> {
    form: Form,
    z: Float,
    unit: f64,
    upper: bool,
    s: i32,
    pi: &'a Float,
}

/// Searches the midpoint between the `f32` values with bits `b` and `b + 1`.
fn search_z(form: Form, b: u32, bits: u32, pi: &Float, tally: &mut Tally) {
    let (lo, hi) = (f32::from_bits(b), f32::from_bits(b + 1));
    let mut z = Float::with_val(PREC, lo);
    z += hi;
    z /= 2;
    // The spacing at the midpoint: that of the binade above at an edge.
    let unit = f64::from(hi) - f64::from(lo);
    let (angle, upper) = match form {
        Form::Atan2 => {
            let upper = z > Float::with_val(PREC, pi / 2);
            (z.clone(), upper)
        }
        Form::Atan2Pi => (Float::with_val(PREC, &z * pi), z > 0.5),
    };
    let t = Float::with_val(PREC, angle.tan_ref()).abs();
    // d(result) = scale d(T)/T to first order: scale = sin(2 angle)/2 (over pi
    // for the pi form), from T as |sin 2t| = 2T/(1 + T^2).
    let tf = t.to_f64();
    let mut scale = tf / (1.0 + tf * tf);
    if form == Form::Atan2Pi {
        scale /= core::f64::consts::PI;
    }
    let radius = scale * p2(-50) * (1.0 - p2(-7));
    tally.min_radius_log2 = tally.min_radius_log2.min((radius / unit).log2());
    // A = T 2^-s in [1, 2), and N = floor(A 2^126).
    let s = t.get_exp().unwrap_or(0) - 1;
    let mut a = t;
    a >>= s;
    let af = a.to_f64();
    // Three chunks of 42 bits: rounding a chunk below 2^43 down to binary64
    // keeps its floor.
    let mut v = a.clone();
    let mut n = 0_u128;
    for _ in 0..3 {
        v <<= 42;
        let c = v.to_f64_round(Round::Down).floor();
        v -= c;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "below 2^43"
        )]
        let c = c as u128;
        n = (n << 42) | c;
    }
    let mid = Midpoint {
        form,
        z,
        unit,
        upper,
        s,
        pi,
    };
    // A pair can count `bits` only within 2^-(bits + 1) units; pass twice
    // that.
    let target = p2(-i32::try_from(bits).unwrap_or(64)) * unit;
    // Convergents p/q of N/2^126 by Euclid's algorithm.
    let (mut num, mut den) = (n, 1_u128 << 126);
    let (mut p0, mut q0) = (1_u128, 0_u128);
    let (mut p1, mut q1) = (0_u128, 1_u128);
    while den != 0 {
        let quot = num / den;
        let (Some(p), Some(q)) = (
            quot.checked_mul(p0).and_then(|v| v.checked_add(p1)),
            quot.checked_mul(q0).and_then(|v| v.checked_add(q1)),
        ) else {
            break;
        };
        if p >= 1 << 25 || q >= 1 << 24 {
            break;
        }
        (p1, q1, p0, q0) = (p0, q0, p, q);
        (num, den) = (den, num % den);
        let (p, q) = (u64::try_from(p).unwrap_or(0), u64::try_from(q).unwrap_or(0));
        // |p/q - A|/A, then the distance estimate.
        let diff = Float::with_val(PREC, &a * q) - p;
        #[allow(clippy::cast_precision_loss, reason = "below 2^24")]
        let rel = diff.to_f64().abs() / (q as f64 * af);
        if rel * scale > target {
            continue;
        }
        measure(&mid, p, q, bits, tally);
    }
}

/// Measures the result of the ratio `(p/q) 2^s` against the midpoint.
fn measure(mid: &Midpoint<'_>, p: u64, q: u64, bits: u32, tally: &mut Tally) {
    let Some((yb, xb)) = representative(p, q, mid.s, mid.upper) else {
        return;
    };
    tally.measured += 1;
    let mut r = Float::with_val(PREC, p);
    r /= q;
    r <<= mid.s;
    let mut theta = Float::with_val(PREC, r.atan_ref());
    if mid.upper {
        theta = Float::with_val(PREC, mid.pi - &theta);
    }
    if mid.form == Form::Atan2Pi {
        theta /= mid.pi;
    }
    let k = bits_from(&theta, &mid.z, mid.unit);
    if mid.form == Form::Atan2 && !mid.upper && r == mid.z {
        // Listed apart: atan(z) lies below z by about z^3/3.
        tally.exact += 1;
        return;
    }
    if k > tally.max_bits {
        tally.max_bits = k;
        tally.max_pair = (yb, xb);
    }
    if k >= bits {
        tally.found.push((yb, xb, k));
    }
}

/// `atan2-search <name> <zmin> <zmax> [bits]`.
pub fn search(name: &str, zmin: f32, zmax: f32, bits: u32, threads: usize) -> bool {
    let (form, top) = match name {
        "f32::atan2" => (Form::Atan2, core::f32::consts::PI),
        "f32::atan2_pi" => (Form::Atan2Pi, 1.0),
        _ => {
            eprintln!("atan2-search: f32::atan2 or f32::atan2_pi");
            return false;
        }
    };
    if !(zmin >= 0.0 && zmin < zmax && zmax <= top) {
        eprintln!("atan2-search: need 0 <= zmin < zmax <= {top:e}");
        return false;
    }
    // The midpoints between b and b + 1, from zmin's bits while b + 1 is at
    // most zmax's.
    let (first, last) = (zmin.to_bits(), zmax.to_bits());
    let total = u64::from(last - first);
    let started = Instant::now();
    let next = AtomicU32::new(first);
    let done = AtomicU64::new(0);
    let tallies: Mutex<Vec<Tally>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let pi = Float::with_val(PREC, Constant::Pi);
                let mut tally = Tally::new();
                loop {
                    let b = next.fetch_add(1, Ordering::Relaxed);
                    if b >= last {
                        break;
                    }
                    search_z(form, b, bits, &pi, &mut tally);
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if d.is_multiple_of(1 << 26) {
                        eprintln!(
                            "  {d}/{total} midpoints, {:.0} s",
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
                tallies
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(tally);
            });
        }
    });
    let mut all = Tally::new();
    for t in tallies.into_inner().unwrap_or_else(|e| e.into_inner()) {
        all.found.extend(t.found);
        if t.max_bits > all.max_bits {
            (all.max_bits, all.max_pair) = (t.max_bits, t.max_pair);
        }
        all.exact += t.exact;
        all.measured += t.measured;
        all.min_radius_log2 = all.min_radius_log2.min(t.min_radius_log2);
    }
    all.found.sort_unstable();
    println!("# crmath-verify atan2-search {name} {zmin:e} {zmax:e} {bits}: y,x # bits");
    for (y, x, k) in &all.found {
        println!(
            "{},{} # {k}",
            crate::pow_search::hex32(*y),
            crate::pow_search::hex32(*x)
        );
    }
    let at = if all.measured == all.exact {
        String::from("none")
    } else {
        format!(
            "{},{}",
            crate::pow_search::hex32(all.max_pair.0),
            crate::pow_search::hex32(all.max_pair.1)
        )
    };
    println!(
        "# midpoints={total} measured={} found={} exact_ratios={} max_bits={} at {at} \
         min_radius=2^{:.2} ulp ({:.0} s)",
        all.measured,
        all.found.len(),
        all.exact,
        all.max_bits,
        all.min_radius_log2,
        started.elapsed().as_secs_f64()
    );
    true
}
