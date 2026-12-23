//! A search for the hardest-to-round pairs of `f32::pow` at small `|y|`.
//!
//! `pow-search <ymin> <ymax> [bits]` prints every pair `(x, y)` with `x > 0`
//! and `y` in `[ymin, ymax)` (both of one sign, `|y| <= 2^-14`) whose result
//! `x^y` lies within `2^-(bits + 1)` units in the last place of a midpoint
//! between two `f32` values: at least `bits` identical bits after the round
//! bit, in the notation of CORE-MATH's lists (default 44). Negative `x` give
//! NaN here, as no such `y` is an integer.
//!
//! The search runs over the pairs `(y, m)` of an `f32` `y` and a midpoint `m`
//! instead of over `(x, y)`. For such `y`, `x^y = e^(y ln x)` lies within
//! `e^(103.28 |y|) - 1 < 2^-7.3` of 1 for every `x` from `2^-149` to the
//! largest `f32`, so a few thousand midpoints per `y` suffice: below 1,
//! `m = 1 - (2k + 1) 2^-25`, and above, `m = 1 + (2k + 1) 2^-24`. Each has
//! one real preimage `x* = m^(1/y) = e^(ln(1 + u)/y)`, `u = m - 1`, and an
//! `f32` `x` can give a result that near `m` only if it lies near `x*`:
//! `ln(x^y/m) = y ln(x/x*)`, so `|x^y - m| < T m` needs
//! `|x/x* - 1| < 1.01 T/|y|`, far below the spacing of the `f32` values, and
//! then `x` is the `f32` value nearest `x*`.
//!
//! **Stage 1** forms `x*` in binary64 from `crmath::f64::ln_1p`, a division
//! and `crmath::f64::exp`, each correctly rounded: `A = ln(1 + u)/y` within
//! `2^-51.99 |A|`, with `|A| = |ln x*| <= 103.3` wherever `x*` lies in the
//! `f32` range, so within `2^-45.3`, and `x*` within `2^-45.2` relative. The
//! filter allows `2^-44` relative for this, besides twice `T/|y|`, and keeps
//! every `x` it cannot rule out.
//!
//! **Stage 2** computes `x^y` for each kept pair with MPFR at 192 bits and
//! counts its identical bits after the round bit exactly, as CORE-MATH's
//! `worst.c` does, keeping those near a midpoint.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use rug::Float;
use rug::float::Round;
use rug::ops::{AssignRound as _, Pow as _};

/// The precision of stage 2's `x^y`, far above the `25 + 64` bits a count up
/// to 64 needs.
const PREC: u32 = 192;

/// Stage 1's allowance for the error of `x*`, relative: `2^-44`, above the
/// `2^-45.2` of three correctly rounded operations.
const STAGE1_ERR: f64 = 5.684_341_886_080_802e-14; // 2^-44

/// The largest `|y|` the search accepts, so that every result lies in
/// `[0.5, 2)` and its midpoints are the two families above.
const Y_LIMIT: f32 = 6.103_515_6e-5; // 2^-14

/// `2^e` for `e` in the normal binary64 range, exactly.
fn p2(e: i32) -> f64 {
    let bits = u64::try_from(1023 + e).unwrap_or(0) << 52;
    f64::from_bits(bits)
}

/// The number of identical bits after the round bit of `x^y` where they
/// continue a midpoint (round bit 1 then zeros, or 0 then ones), at most 64,
/// and 0 elsewhere.
///
/// With `x^y` in `[1/2, 2)` scaled to units in the last place, let `d` be the
/// distance of its fraction from `1/2`. `k` such bits mean `d < 2^-(k + 1)`;
/// with `d` in `[2^(e - 1), 2^e)`, the largest such `k` is `-e - 1`. At 192
/// bits the computed `d` is within `2^-160` of its value, which moves no
/// count up to 64 unless `d` lies that close to a power of 2, and then by
/// one.
fn midpoint_bits(x: f32, y: f32, w: &mut Float) -> u32 {
    let base = Float::with_val(PREC, x);
    w.assign_round(base.pow(&Float::with_val(PREC, y)), Round::Nearest);
    let scale = if *w < 1 { 24 } else { 23 };
    let mut v = w.clone();
    v <<= scale;
    let frac = v.clone() - v.floor();
    let d = (frac - 0.5_f64).abs();
    if d == 0 {
        return 64;
    }
    let e = d.get_exp().unwrap_or(0);
    u32::try_from((-e - 1).clamp(0, 64)).unwrap_or(0)
}

/// Every hard pair for one `y`: stage 1 over the midpoints, then stage 2.
/// Returns the number of midpoints checked.
fn search_y(y: f32, bits: u32, w: &mut Float, found: &mut Vec<(u32, u32, u32)>) -> u64 {
    let yd = f64::from(y);
    // ln of the least and greatest positive f32, below and above.
    let (ln_lo, ln_hi) = (-103.28, 88.73);
    let (a, b) = if yd > 0.0 {
        (yd * ln_lo, yd * ln_hi)
    } else {
        (yd * ln_hi, yd * ln_lo)
    };
    // The results' range, widened by a few units.
    let r_lo = a.exp() - p2(-22);
    let r_hi = b.exp() + p2(-22);
    let mut checked = 0;
    let mut check = |u: f64, unit: f64, checked: &mut u64| {
        *checked += 1;
        // T relative to m for `bits` identical bits, doubled for slack.
        let m = 1.0 + u;
        let t = unit * p2(-i32::try_from(bits).unwrap_or(64) - 1) / m;
        let x_star = crmath::f64::exp(crmath::f64::ln_1p(u) / yd);
        if !(x_star >= p2(-150) && x_star < f64::from(f32::MAX) * (1.0 + p2(-23))) {
            return;
        }
        // Position on the f32 grid: units of the spacing at x*.
        let grid_exp = if x_star < p2(-126) {
            -149
        } else {
            let e = i32::try_from((x_star.to_bits() >> 52) & 0x7ff).unwrap_or(0) - 1023;
            e - 23
        };
        let pos = x_star * p2(-grid_exp);
        let n = pos.round();
        let tol = pos * (STAGE1_ERR + 2.0 * t / yd.abs());
        if (pos - n).abs() > tol + 0.5 * f64::EPSILON * pos {
            return;
        }
        let x = n * p2(grid_exp);
        if !(x > 0.0 && x <= f64::from(f32::MAX)) {
            return;
        }
        #[allow(clippy::cast_possible_truncation, reason = "an f32 value exactly")]
        let xf = x as f32;
        let k = midpoint_bits(xf, y, w);
        if k >= bits {
            found.push((xf.to_bits(), y.to_bits(), k));
        }
    };
    // Midpoints below 1: 1 - (2k + 1) 2^-25 down to r_lo.
    let mut k = 0_u64;
    loop {
        #[allow(clippy::cast_precision_loss, reason = "k < 2^20")]
        let u = -((2 * k + 1) as f64) * p2(-25);
        if 1.0 + u < r_lo {
            break;
        }
        check(u, p2(-24), &mut checked);
        k += 1;
    }
    // Midpoints above 1: 1 + (2k + 1) 2^-24 up to r_hi.
    let mut k = 0_u64;
    loop {
        #[allow(clippy::cast_precision_loss, reason = "k < 2^20")]
        let u = ((2 * k + 1) as f64) * p2(-24);
        if 1.0 + u > r_hi {
            break;
        }
        check(u, p2(-23), &mut checked);
        k += 1;
    }
    checked
}

/// `pow-search <ymin> <ymax> [bits]`: prints the hard pairs as CORE-MATH's
/// lists do, `x,y # bits`, sorted by `y` then `x`, and a summary.
pub fn search(ymin: f32, ymax: f32, bits: u32, threads: usize) -> bool {
    if !(ymin < ymax && (ymin > 0.0 || ymax <= 0.0)) || ymin.abs().max(ymax.abs()) > Y_LIMIT {
        eprintln!("pow-search: need ymin < ymax of one sign, |y| <= 2^-14");
        return false;
    }
    // The y values as bits, in increasing magnitude order of their bits.
    let (first, last) = if ymin > 0.0 {
        (ymin.to_bits(), ymax.to_bits())
    } else {
        // Negative: bits increase with magnitude; ymax is excluded.
        (ymax.to_bits() + 1, ymin.to_bits() + 1)
    };
    let started = Instant::now();
    let next = AtomicU32::new(first);
    let checked = AtomicU64::new(0);
    let done = AtomicU64::new(0);
    let total = u64::from(last - first);
    let found: Mutex<Vec<(u32, u32, u32)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut w = Float::new(PREC);
                let mut local = Vec::new();
                loop {
                    let yb = next.fetch_add(1, Ordering::Relaxed);
                    if yb >= last {
                        break;
                    }
                    let y = f32::from_bits(yb);
                    let n = search_y(y, bits, &mut w, &mut local);
                    checked.fetch_add(n, Ordering::Relaxed);
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if d.is_multiple_of(1 << 20) {
                        eprintln!("  {d}/{total} y, {:.0} s", started.elapsed().as_secs_f64());
                    }
                }
                found
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(local);
            });
        }
    });
    let mut found = found.into_inner().unwrap_or_else(|e| e.into_inner());
    found.sort_unstable_by_key(|&(x, y, _)| (y, x));
    println!("# crmath-verify pow-search {ymin:e} {ymax:e} {bits}: hard pairs x,y # bits");
    for (x, y, k) in &found {
        println!("{},{} # {k}", hex32(*x), hex32(*y));
    }
    println!(
        "# y values={total} midpoints checked={} found={} ({:.0} s)",
        checked.load(Ordering::Relaxed),
        found.len(),
        started.elapsed().as_secs_f64()
    );
    true
}

/// An `f32` value as C's `%a` prints it: `0x1.8p+0`, `-0x1.4p-3`,
/// subnormals normalized.
pub fn hex32(bits: u32) -> String {
    let v = f64::from(f32::from_bits(bits));
    let sign = if v < 0.0 { "-" } else { "" };
    let a = v.abs();
    let raw = a.to_bits();
    let e = i64::try_from(raw >> 52).unwrap_or(0) - 1023;
    let mut frac = raw & ((1 << 52) - 1);
    // Six hex digits hold the 23 bits of an f32 fraction (and normalized
    // subnormals' up to 22).
    frac >>= 28;
    let mut digits = format!("{frac:06x}");
    while digits.ends_with('0') {
        digits.pop();
    }
    if digits.is_empty() {
        format!("{sign}0x1p{e:+}")
    } else {
        format!("{sign}0x1.{digits}p{e:+}")
    }
}
