//! The `exact` run of `f64::pow` and `f64::powi`: inputs whose results are exact or halfway
//! between two `f64` values, near the `f64` range, and the inputs just off
//! them, against MPFR.
//!
//! `x^y` is exact or a tie only for these (see `docs/functions/f64-pow.md`):
//! a power of 2 to a `y` that makes the exponent an integer; an odd `M 2^E`
//! to an integer `n >= 2` with `M^n < 2^54`; and a perfect `2^f`-th power
//! `N^(2^f) 2^(2^f E)` to `Y/2^f` with `Y` odd, `f <= 5` and `N^Y < 2^54`.
//! Unlike `f32`'s, these cannot all be enumerated: [`bases`] lists every
//! power of 2 and every `M` or `N` below a limit, and draws the rest at
//! random, each at the exponents [`scales`] chooses. Every pair is checked
//! with `x` and `y` each also moved one unit either way, and with `-x` for
//! an integer `y`.

use crmath_digest::{Corpus, mix};

use crate::binary_f64::{BinaryF64, check_units, exact_f64};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The seed of the random bases.
const EXACT_SEED: u64 = 0x5eed_f642_9077_e7ac;

/// How many random bases each random family draws.
const RANDOM_BASES: u64 = 1 << 16;

/// A pair whose result is exact or halfway: `x = base 2^(s k)`, `y`, and the
/// result `p 2^(s m)`, before [`scales`] chooses `s`.
#[derive(Clone, Copy)]
struct Family {
    /// The significand of `x` (odd, or 1).
    base: u64,
    /// `x`'s exponent per unit of `s`.
    k: i64,
    /// The bits of `y`.
    y: u64,
    /// The significant bits of the result's significand `p`.
    p_bits: i64,
    /// The result's exponent per unit of `s`.
    m: i64,
}

/// The positions of the result's top bit that [`scales`] aims at: below the
/// least subnormal, the subnormal range and the least normal binade, around
/// 1, and the greatest finite binade and beyond.
const TOPS: [i64; 9] = [-1076, -1075, -1060, -1023, -1022, -1, 0, 1022, 1023];

/// The exponents `s` that place the top bit of `p 2^(s m)` at or just above
/// each of [`TOPS`]; for a power of 2, whose `y` was chosen for its exponent,
/// `s = 1` alone.
fn scales(family: &Family) -> Vec<i64> {
    if family.base == 1 {
        return vec![1];
    }
    let mut out: Vec<i64> = TOPS
        .iter()
        .flat_map(|&t| {
            let s = (t - (family.p_bits - 1)).div_euclid(family.m);
            [s, s + 1]
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn bits_of(v: u64) -> i64 {
    i64::from(64 - v.leading_zeros())
}

/// `y` as bits, for a value that is exact in binary64.
fn y_bits(num: i64, den_log2: u32) -> u64 {
    #[allow(clippy::cast_precision_loss, reason = "|num| < 2^53, exact")]
    let y = num as f64 / f64::from(1_u32 << den_log2);
    y.to_bits()
}

/// Every family: powers of 2 with every exact `y = s/e`, integer powers of
/// odd `M`, and roots of perfect powers, odd `N`.
fn bases() -> Vec<Family> {
    let mut out = Vec::new();
    // x = 2^e, y = t/e for every integer t with 2^t near the range where t/e
    // is a binary64 value: s = 1, so x = 2^e and the result 2^t.
    for e in -1074..=1023_i64 {
        if e == 0 {
            continue;
        }
        for t in -1080..=1030_i64 {
            #[allow(clippy::cast_precision_loss, reason = "small integers, exact")]
            let (tf, ef) = (t as f64, e as f64);
            let y = tf / ef;
            if y != 0.0 && y.mul_add(ef, -tf) == 0.0 {
                // k = e and m = t with s = 1: x = 2^e, result 2^t.
                out.push(Family {
                    base: 1,
                    k: e,
                    y: y.to_bits(),
                    p_bits: 1,
                    m: t,
                });
            }
        }
    }
    // Odd M to integer powers n with M^n < 2^54: every M for n >= 3; for
    // n = 2, every M below 2^14 and random ones above, half of them among the
    // ties, M^2 >= 2^53.
    let push_power = |m: u64, n: u32, out: &mut Vec<Family>| {
        if let Some(p) = m.checked_pow(n).filter(|&p| p < 1 << 54) {
            out.push(Family {
                base: m,
                k: 1,
                y: f64::from(n).to_bits(),
                p_bits: bits_of(p),
                m: i64::from(n),
            });
        }
    };
    for m in (3..1 << 14).step_by(2) {
        push_power(m, 2, &mut out);
    }
    for i in 0..RANDOM_BASES {
        let r = mix(i, EXACT_SEED);
        // [2^14, 2^26.5) and [2^26.5, 2^27): 94 906 266 = ceil(2^26.5).
        let m = if i % 2 == 0 {
            (1 << 14) + r % (94_906_266 - (1 << 14))
        } else {
            94_906_266 + r % ((1 << 27) - 94_906_266)
        };
        push_power(m | 1, 2, &mut out);
    }
    for n in 3..=34_u32 {
        let mut m = 3_u64;
        while m.checked_pow(n).is_some_and(|p| p < 1 << 54) {
            push_power(m, n, &mut out);
            m += 2;
        }
    }
    // Roots: x = N^(2^f) 2^(2^f s), y = Y/2^f with Y odd, N^Y < 2^54. Every
    // N with N^(2^f) < 2^53 and N^3 < 2^54 (so Y up to 3 and beyond), and
    // for f = 1, random N above, with Y = 1.
    let push_root = |root: u64, f: u32, y_num: u64, out: &mut Vec<Family>| {
        let k = 1_u32 << f;
        let Some(x_sig) = root.checked_pow(k).filter(|&v| v < 1 << 53) else {
            return false;
        };
        let Some(p) = u32::try_from(y_num)
            .ok()
            .and_then(|y| root.checked_pow(y))
            .filter(|&p| p < 1 << 54)
        else {
            return false;
        };
        out.push(Family {
            base: x_sig,
            k: i64::from(k),
            y: y_bits(i64::try_from(y_num).unwrap_or(0), f),
            p_bits: bits_of(p),
            m: i64::try_from(y_num).unwrap_or(0),
        });
        true
    };
    for f in 1..=5_u32 {
        let mut root = 3_u64;
        loop {
            let mut any = false;
            let mut y_num = 1;
            while push_root(root, f, y_num, &mut out) {
                any = true;
                y_num += 2;
            }
            if !any || root >= 1 << 18 {
                break;
            }
            root += 2;
        }
    }
    for i in 0..RANDOM_BASES {
        let r = mix(i, EXACT_SEED ^ 0x5555_5555_5555_5555);
        // N in [2^18, 2^26.5), N^2 < 2^53.
        let root = ((1 << 18) + r % (94_906_265 - (1 << 18))) | 1;
        push_root(root, 1, 1, &mut out);
    }
    out
}

/// Emits `(x, y)`, with `x` moved one unit either way, `y` too unless
/// `integer_only` (for `powi`, which takes only integers), and `(-x, y)` for
/// an integer `y`.
fn emit_around(x: u64, y: u64, integer_only: bool, emit: &mut dyn FnMut(u64, u64)) {
    emit(x, y);
    emit(x.wrapping_add(1), y);
    emit(x.wrapping_sub(1), y);
    if !integer_only {
        emit(x, y.wrapping_add(1));
        emit(x, y.wrapping_sub(1));
    }
    let yv = f64::from_bits(y);
    if yv.fract() == 0.0 {
        emit(x | SIGN, y);
    }
}

/// How many families each unit of work takes.
const FAMILIES_PER_UNIT: usize = 1 << 12;

/// `exact`: every family of [`bases`] that the function takes (for `powi`,
/// those with an integer `y`) at the exponents of [`scales`] where `x` is an
/// `f64` value, with the pairs around them.
pub fn exact(funcs: &[&BinaryF64], threads: usize) -> bool {
    let all = bases();
    let mut ok = true;
    for func in funcs {
        let corpus = func.corpus();
        let integer_only = corpus == Corpus::Powi;
        let families: Vec<Family> = all.iter().copied().filter(|f| corpus.takes(f.y)).collect();
        let units = families.len().div_ceil(FAMILIES_PER_UNIT) as u64;
        let unit = |i: u64, emit: &mut dyn FnMut(u64, u64)| {
            let start = usize::try_from(i).unwrap_or(usize::MAX) * FAMILIES_PER_UNIT;
            for family in families.iter().skip(start).take(FAMILIES_PER_UNIT) {
                for s in scales(family) {
                    let Some(e) = s.checked_mul(family.k).and_then(|e| i32::try_from(e).ok())
                    else {
                        continue;
                    };
                    if let Some(x) = exact_f64(u128::from(family.base), e) {
                        emit_around(x, family.y, integer_only, emit);
                    }
                }
            }
        };
        ok &= check_units(func, "exact", units, &unit, threads);
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each family's pairs are exact or ties: `x^y = p 2^(s m)` with `p`
    /// below 2^54, checked in integers.
    #[test]
    fn families_are_exact() {
        let families = bases();
        assert!(families.len() > 300_000, "{}", families.len());
        let ties = families.iter().filter(|f| f.p_bits == 54).count();
        assert!(ties > 50_000, "{ties}");
        for family in families.iter().step_by(97) {
            let y = f64::from_bits(family.y);
            if family.base == 1 {
                // 2^(k y) = 2^m.
                #[allow(clippy::cast_precision_loss, reason = "small, exact")]
                let ky = y * family.k as f64;
                #[allow(clippy::cast_precision_loss, reason = "small, exact")]
                let mf = family.m as f64;
                assert_eq!(ky, mf);
            } else {
                // base = N^k' for x's k' = k, y = m/k: x^y = N^m exactly.
                #[allow(clippy::cast_precision_loss, reason = "small, exact")]
                let ratio = family.m as f64 / family.k as f64;
                assert_eq!(y, ratio);
            }
        }
    }
}
