//! The cube root.
//!
//! `|x| = 2^(3q + r) m` with `r` in `0..3` and `m` in `[1, 2)`, and the
//! logarithms' two-level reduction takes `m` to `1 + z` exactly, with
//! `|z| < 2^-12.68`, by factors `R1` and `R2` with few significant bits:
//! `cbrt(|x|) = 2^q 2^(r/3) R1^(-1/3) R2^(-1/3) (1 + z)^(1/3)`, with the
//! factors tabulated in double-double and a degree-4 polynomial. Where the
//! rounding test fails, the rounding is decided exactly, by comparing `|x|`
//! with the cubes of the midpoints next to the candidate in integer
//! arithmetic. See `docs/functions/f64-cbrt.md`.

use super::log::{Reduced, reduce};
use super::tables::cbrt::{CBRT_T1, CBRT_T2, P_CBRT};
use crate::common::dd::{self, Dd};
use crate::common::fixed;
use crate::common::round::f64_if_unambiguous;
use crate::common::special::quiet_f64;
use crate::common::{hw_or_portable, with_hw};

/// The sign bit.
const SIGN: u64 = 1 << 63;

/// The fraction bits of a binary64.
const FRAC: u64 = (1 << 52) - 1;

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The fast path's error bound relative to `|hi|`, the scaled table value:
/// `2^-63`, above the `0.80 * 2^-64` that the polynomial, its evaluation and
/// the products can lose on either path, with the rounding test's own
/// margin. See `docs/functions/f64-cbrt.md`.
const ERR_REL: f64 = f64::from_bits((1023 - 63) << 52);

/// Returns the cube root of `x`, correctly rounded.
///
/// Replaces [`f64::cbrt`](https://doc.rust-lang.org/std/primitive.f64.html#method.cbrt).
/// [`cbrt_const`] is the same function as a `const fn`, with the same result
/// for every input.
///
/// # Special values
///
/// | `x` | result |
/// |---|---|
/// | `±0` | `x` |
/// | `±inf` | `x` |
/// | NaN | `x`, quieted |
///
/// `cbrt(-x) = -cbrt(x)`. No result overflows or underflows: results lie
/// between `2^-358` and `2^341.4` in magnitude. The result is exact when `x`
/// is the cube of an `f64` (which has at most 18 significant bits), such as
/// `cbrt(27) = 3` or `cbrt(2^-1074) = 2^-358`, and never halfway: a midpoint
/// between two `f64` values has 54 significant bits, and its cube has too
/// many to be an `f64`.
///
/// # Method
///
/// `|x| = 2^(3q + r) m` with `r` in `0..3`, and the two-level reduction of
/// [`ln`](crate::f64::ln) takes `m` to `1 + z` exactly, `|z| < 2^-12.68`, by
/// factors `R1` and `R2` with few significant bits. Then
/// `cbrt(|x|) = 2^q 2^(r/3) R1^(-1/3) R2^(-1/3) (1 + z)^(1/3)`, with the
/// factors tabulated in double-double and a degree-4 polynomial in binary64.
/// If the rounding test fails (about one input in 2^9), the result is decided
/// exactly, by comparing `|x|` with the cubes of the midpoints on either side
/// of the candidate in integer arithmetic. On AArch64 the fast path uses the
/// hardware's fused multiply-add; elsewhere, and in [`cbrt_const`], only
/// binary64 and integer arithmetic.
#[must_use]
#[inline]
pub fn cbrt(x: f64) -> f64 {
    hw_or_portable!(cbrt_hw(x), cbrt_const(x))
}

/// Returns the cube root of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`cbrt`], with the same result for every input; see
/// there for special values and the method.
#[must_use]
#[inline]
pub const fn cbrt_const(x: f64) -> f64 {
    let p = match parts(x) {
        Ok(p) => p,
        Err(result) => return result,
    };
    let fast = fast_value(&p, reduce(p.e, p.frac));
    match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
        Some(result) => result,
        None => cbrt_exact(x, fast.hi + fast.lo),
    }
}

with_hw! {
    /// [`cbrt_const`] with hardware fused multiply-add in the reduction, the
    /// tables' product and the polynomial; see `docs/functions/f64-cbrt.md`.
    #[inline(always)]
    fn cbrt_hw(x: f64) -> f64 {
        let p = match parts(x) {
            Ok(p) => p,
            Err(result) => return result,
        };
        let fast = fast_value_hw(&p, super::log::reduce_hw(p.e, p.frac));
        match f64_if_unambiguous(fast.hi, fast.lo, fast.err) {
            Some(result) => result,
            None => cbrt_exact(x, fast.hi + fast.lo),
        }
    }

    /// [`fast_value`] with fused multiply-add: the tables' product as an
    /// unnormalized pair `t + t_lo`, and the polynomial and the sum with
    /// fewer roundings.
    #[inline(always)]
    fn fast_value_hw(p: &Parts, r: Reduced) -> Fast {
        use crate::common::hw::fma;
        let (a_hi, a_lo) = CBRT_T1[p.row.wrapping_add(r.i1)];
        let (b_hi, b_lo) = CBRT_T2[r.i2];
        let t = a_hi * b_hi;
        let t_lo = fma(a_hi, b_hi, -t) + fma(a_hi, b_lo, a_lo * b_hi);
        let hi = t * p.scale;
        let [c1, c2, c3, c4] = P_CBRT;
        let (zh, zl) = (r.z.hi, r.z.lo);
        let q = fma(zh, fma(zh * zh, fma(zh, c4, c3), fma(zh, c2, c1)), zl * c1);
        Fast {
            hi,
            lo: fma(hi, q, t_lo * p.scale),
            err: ERR_REL * hi.abs(),
        }
    }
}

/// A nonzero finite `x = ±2^e (1 + frac 2^-52)`, with `e = 3q + r`.
struct Parts {
    /// The exponent `e`, subnormal inputs normalized.
    e: i64,
    /// The fraction bits of the normalized significand.
    frac: u64,
    /// `65 r`, the first index of row `r` of [`CBRT_T1`].
    row: usize,
    /// `±2^q`, with the sign of `x`.
    scale: f64,
}

/// The fast path's result, `hi + lo`, unnormalized, and the bound on its
/// error for the rounding test.
struct Fast {
    hi: f64,
    lo: f64,
    err: f64,
}

/// The [`Parts`] of `x`, or the result for `±0`, `±inf` and NaN.
#[inline(always)]
const fn parts(x: f64) -> Result<Parts, f64> {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    // Normal x here; zeros, subnormals, infinities and NaNs on a cold path.
    if ax.wrapping_sub(1 << 52) >= INF.wrapping_sub(1 << 52) {
        return parts_rare(x);
    }
    #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
    let e = ((ax >> 52) as i64).wrapping_sub(1023);
    Ok(parts_of(e, ax & FRAC, ux & SIGN))
}

/// [`parts`] for every `x` that is not a normal number.
#[cold]
#[inline(never)]
const fn parts_rare(x: f64) -> Result<Parts, f64> {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    if ax == 0 || ax >= INF {
        return Err(if ax > INF { quiet_f64(x) } else { x });
    }
    // A subnormal |x| = ax 2^-1074: its leading bit shifted to bit 52.
    let shift = ax.leading_zeros().wrapping_sub(11);
    #[allow(clippy::cast_possible_wrap, reason = "shift <= 52")]
    let e = (-1022_i64).wrapping_sub(shift as i64);
    Ok(parts_of(e, (ax << shift) & FRAC, ux & SIGN))
}

/// The [`Parts`] of `±2^e (1 + frac 2^-52)`, the sign bit given as `sign`.
#[inline(always)]
const fn parts_of(e: i64, frac: u64, sign: u64) -> Parts {
    // e = 3q + r with 0 <= r < 3. n = e + 1077 lies in [3, 2100] (e is in
    // [-1074, 1023]), and for n < 2^15, (n 21846) >> 16 = floor(n / 3), as
    // 21846 / 2^16 exceeds 1/3 by 2/(3 2^16). 1077 = 3 * 359, so
    // q = floor(n / 3) - 359 and r = n - 3 floor(n / 3).
    #[allow(clippy::cast_sign_loss, reason = "n >= 3")]
    let n = e.wrapping_add(1077) as u64;
    let n3 = n.wrapping_mul(21846) >> 16;
    let r = n.wrapping_sub(n3.wrapping_mul(3));
    // 2^q with q in [-358, 341]: the biased exponent n3 - 359 + 1023.
    let scale = f64::from_bits((n3.wrapping_add(664) << 52) | sign);
    #[allow(clippy::cast_possible_truncation, reason = "r < 3")]
    let row = (r as usize).wrapping_mul(65);
    Parts {
        e,
        frac,
        row,
        scale,
    }
}

/// `(1 + z)^(1/3) - 1` for `z = zh + zl`, a normalized double-double with
/// `|z| < 2^-12.68`: `zh P(zh) + zl c1`, with `P` the polynomial [`P_CBRT`]
/// less its constant term, `zl` entering through the linear term alone.
#[inline(always)]
const fn tail(z: Dd) -> f64 {
    let [c1, c2, c3, c4] = P_CBRT;
    let zh = z.hi;
    let p = (c1 + zh * c2) + (zh * zh) * (c3 + zh * c4);
    zh * p + z.lo * c1
}

/// The fast path: `t = 2^(r/3) R1^(-1/3) R2^(-1/3)` from the tables in
/// double-double, scaled exactly by `±2^q`, and
/// `cbrt(x) ~ hi + lo = t.hi + (t.lo + t.hi tail(z))`, with the bound
/// `2^-63 |hi|`.
#[inline(always)]
const fn fast_value(p: &Parts, r: Reduced) -> Fast {
    let t = dd::mul(
        Dd::from_pair(CBRT_T1[p.row.wrapping_add(r.i1)]),
        Dd::from_pair(CBRT_T2[r.i2]),
    );
    let hi = t.hi * p.scale;
    Fast {
        hi,
        lo: t.lo * p.scale + hi * tail(r.z),
        err: ERR_REL * hi.abs(),
    }
}

/// The cube root of `x`, correctly rounded, given `y0` within one ulp of it
/// (`RN(hi + lo)` from the fast path, whose error is far below half an ulp),
/// for a nonzero finite `x`.
///
/// The result is `y0` or one of its neighbours. With `|y0| = Y 2^k`, `Y` in
/// `[2^52, 2^53)`, the midpoints next to it are `(2Y + 1) 2^(k - 1)` above,
/// and below `(2Y - 1) 2^(k - 1)`, or `(4Y - 1) 2^(k - 2)` where `Y = 2^52`
/// and the spacing halves. `|x|` is compared with their cubes exactly, in
/// integer arithmetic ([`cube_below`]). It never equals one: the cube of an
/// odd integer is odd, and `|x| 2^s` with `s >= 1` even.
#[cold]
#[inline(never)]
const fn cbrt_exact(x: f64, y0: f64) -> f64 {
    let ux = x.to_bits();
    let ax = ux & !SIGN;
    // |x| = m 2^ex with the integer m in [2^52, 2^53).
    let (m, ex) = if ax >= 1 << 52 {
        #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
        let ex = ((ax >> 52) as i64).wrapping_sub(1075);
        ((ax & FRAC) | (1 << 52), ex)
    } else {
        let shift = ax.leading_zeros().wrapping_sub(11);
        #[allow(clippy::cast_possible_wrap, reason = "shift <= 52")]
        let ex = (-1074_i64).wrapping_sub(shift as i64);
        (ax << shift, ex)
    };
    // y0 is normal: every cube root lies in [2^-358, 2^342).
    let ay = y0.to_bits() & !SIGN;
    let big_y = (ay & FRAC) | (1 << 52);
    #[allow(clippy::cast_possible_wrap, reason = "the exponent field")]
    let k = ((ay >> 52) as i64).wrapping_sub(1075);
    let bits = if cube_below(
        big_y.wrapping_mul(2).wrapping_add(1),
        k.wrapping_sub(1),
        m,
        ex,
    ) {
        ay.wrapping_add(1)
    } else {
        let (a, j) = if big_y == 1 << 52 {
            (big_y.wrapping_mul(4).wrapping_sub(1), k.wrapping_sub(2))
        } else {
            (big_y.wrapping_mul(2).wrapping_sub(1), k.wrapping_sub(1))
        };
        if cube_below(a, j, m, ex) {
            ay
        } else {
            ay.wrapping_sub(1)
        }
    };
    f64::from_bits(bits | (ux & SIGN))
}

/// Whether `(a 2^j)^3 < m 2^ex`, for a midpoint `a 2^j` within a factor
/// `1 + 2^-51` of `cbrt(m 2^ex)`, `a` in `[2^53 - 1, 2^54 + 1]` and `m` in
/// `[2^52, 2^53)`.
///
/// Then `2^s = 2^(ex - 3j)` is within a factor `1 + 2^-49.4` of `a^3/m`,
/// so `s` lies in `[106, 110]`: `a^3 < 2^162` and `m 2^s < 2^163` both fit
/// in three limbs, and are compared exactly.
#[inline(always)]
const fn cube_below(a: u64, j: i64, m: u64, ex: i64) -> bool {
    // a^2 < 2^110, as two limbs; a^3 = a^2 a, as three.
    let a2 = (a as u128).wrapping_mul(a as u128);
    #[allow(clippy::cast_possible_truncation, reason = "the low limb")]
    let low = ((a2 as u64) as u128).wrapping_mul(a as u128);
    let high = (a2 >> 64).wrapping_mul(a as u128);
    #[allow(clippy::cast_possible_truncation, reason = "the low limb")]
    let middle = (low >> 64).wrapping_add((high as u64) as u128);
    #[allow(clippy::cast_possible_truncation, reason = "limbs of a^3 < 2^163")]
    let cube = [
        low as u64,
        middle as u64,
        ((middle >> 64).wrapping_add(high >> 64)) as u64,
    ];
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "s in [106, 110]"
    )]
    let s = ex.wrapping_sub(j.wrapping_mul(3)) as u32;
    fixed::less(&cube, &fixed::shl(&[m, 0, 0], s))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn special_values() {
        for run in [cbrt as fn(f64) -> f64, cbrt_const] {
            assert_eq!(run(0.0).to_bits(), 0);
            assert_eq!(run(-0.0).to_bits(), SIGN);
            assert_eq!(run(f64::INFINITY), f64::INFINITY);
            assert_eq!(run(f64::NEG_INFINITY), f64::NEG_INFINITY);
            let nan = f64::from_bits(0xfff0_0000_0000_0001);
            assert_eq!(run(nan).to_bits(), 0xfff8_0000_0000_0001);
            assert_eq!(run(f64::from_bits(1)), exact_pow2(-358));
            assert_eq!(run(-f64::from_bits(1)), -exact_pow2(-358));
            assert_eq!(run(8.0), 2.0);
            assert_eq!(run(-27.0), -3.0);
            assert_eq!(run(0.125), 0.5);
            assert_eq!(run(2.0), 1.259_921_049_894_873_2);
        }
    }

    /// Every integer cube that is an `f64`, `n^3` for `n` up to 208 063,
    /// scaled by powers `2^(3j)`, subnormal ones among them, of both signs.
    #[test]
    fn exact_cubes() {
        let step = if cfg!(miri) { 9_973 } else { 1 };
        for n in (1..=208_063_u64).step_by(step) {
            let cube = (n * n * n) as f64;
            for j in [-358, -300, -1, 0, 1, 100, 341] {
                let x = cube * exact_pow2(3 * j);
                let want = n as f64 * exact_pow2(j);
                // Below 2^-1022, the product is exact only if the cube's
                // lowest set bit lands at or above 2^-1074.
                let lowest = (n * n * n).trailing_zeros() as i32 + 3 * j;
                if x.is_infinite() || (x < f64::MIN_POSITIVE && lowest < -1074) {
                    continue;
                }
                for run in [cbrt as fn(f64) -> f64, cbrt_const] {
                    assert_eq!(run(x), want, "{n}^3 2^{}", 3 * j);
                    assert_eq!(run(-x), -want, "-{n}^3 2^{}", 3 * j);
                }
            }
        }
    }

    /// The fast path's value on each path this target has.
    fn fast_values(x: f64) -> Option<[Option<Fast>; 2]> {
        let p = parts(x).ok()?;
        let portable = fast_value(&p, reduce(p.e, p.frac));
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let hw = Some(fast_value_hw(&p, super::super::log::reduce_hw(p.e, p.frac)));
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let hw = None;
        Some([Some(portable), hw])
    }

    /// Inputs for the tests: any finite bits, subnormals among them; next to
    /// the first reduction's cell edges and next to 1, for each residue of the
    /// exponent; and next to exact cubes.
    fn inputs(count: u64, seed: u64) -> impl Iterator<Item = f64> {
        let mut seed = seed;
        (0..count).map(move |i| {
            let r = next(&mut seed);
            let e = (r >> 54) as i32 % 9 - 4;
            match i % 4 {
                0 => f64::from_bits((r % 0x7ff0_0000_0000_0000) | (r & SIGN)),
                1 => {
                    let cell = (2 * ((r >> 20) % 64) + 1) << 45;
                    let d = (r >> 40) % 64;
                    let frac = if r & 2 == 0 { cell + d } else { cell - 1 - d };
                    f64::from_bits(frac | 0x3ff0_0000_0000_0000) * exact_pow2(e)
                }
                2 => {
                    let d = (r >> 30) % 4096;
                    let one = if r & 2 == 0 {
                        0x3ff0_0000_0000_0000 + d
                    } else {
                        0x3ff0_0000_0000_0000 - d
                    };
                    f64::from_bits(one) * exact_pow2(e)
                }
                _ => {
                    let n = (r >> 40) % 208_063 + 1;
                    let cube = ((n * n * n) as f64).to_bits();
                    let d = (r >> 20) % 7;
                    f64::from_bits(cube + d - 3) * exact_pow2(3 * e)
                }
            }
        })
    }

    /// `|x|^(1/3) 2^-(q + 1)`, from `v` within `2^-60` relative of it, in
    /// 382-bit fixed point, by one Newton step, within about `2^-118`, with
    /// `q` from `x`'s [`Parts`].
    fn newton(x: f64, v: [u64; 6], q: i32) -> [u64; 6] {
        let target = fixed::from_f64::<6>(x.abs(), 3 * q + 3);
        let cube = fixed::mul(&fixed::mul(&v, &v), &v);
        let square = fixed::mul(&v, &v);
        let den = fixed::add(&fixed::add(&square, &square), &square);
        if fixed::less(&cube, &target) {
            fixed::add(&v, &fixed::div(&fixed::sub(&target, &cube), &den))
        } else {
            fixed::sub(&v, &fixed::div(&fixed::sub(&cube, &target), &den))
        }
    }

    /// The fast path's value, on each path, is within the bound it hands the
    /// rounding test, with the test's own margin, measured against a Newton
    /// step from it in 382-bit fixed point.
    #[test]
    fn fast_path_within_its_bound() {
        let count = if cfg!(miri) { 16 } else { 100_000 };
        for x in inputs(count, 0x0123_4567_89ab_cdef) {
            let Some(values) = fast_values(x) else {
                continue;
            };
            let p = parts(x).unwrap_or_else(|_| panic!("{x:e}"));
            let q = p.scale.abs().to_bits() as i64 >> 52;
            let q = (q - 1023) as i32;
            for Fast { hi, lo, err } in values.into_iter().flatten() {
                let hi_fixed = fixed::from_f64::<6>(hi.abs(), q + 1);
                let lo_fixed = if lo == 0.0 {
                    [0; 6]
                } else {
                    fixed::from_f64::<6>(lo.abs(), q + 1)
                };
                let v = if (lo < 0.0) == (hi < 0.0) {
                    fixed::add(&hi_fixed, &lo_fixed)
                } else {
                    fixed::sub(&hi_fixed, &lo_fixed)
                };
                let reference = newton(x, v, q);
                let diff = if fixed::less(&v, &reference) {
                    fixed::sub(&reference, &v)
                } else {
                    fixed::sub(&v, &reference)
                };
                let error = f64::from_bits(fixed::round_f64(&diff, q + 1).0);
                let margin = exact_pow2(-53) * (lo.abs() + err);
                assert!(
                    error * (1.0 + exact_pow2(-40)) + margin <= err,
                    "{x:e}: error {error:e}, bound {err:e}"
                );
            }
        }
    }

    /// The exact decision gives the fast path's result wherever the fast path
    /// decides, from that result or either neighbour of it as the candidate.
    #[test]
    fn exact_decision_agrees() {
        let count = if cfg!(miri) { 16 } else { 100_000 };
        let (mut decided, mut evaluated) = (0, 0);
        for x in inputs(count, 0xfedc_ba98_7654_3210) {
            let Some(values) = fast_values(x) else {
                continue;
            };
            for Fast { hi, lo, err } in values.into_iter().flatten() {
                evaluated += 1;
                let Some(y) = f64_if_unambiguous(hi, lo, err) else {
                    continue;
                };
                decided += 1;
                let up = f64::from_bits(y.to_bits() + 1);
                let down = f64::from_bits(y.to_bits() - 1);
                for candidate in [y, up, down] {
                    assert_eq!(
                        cbrt_exact(x, candidate).to_bits(),
                        y.to_bits(),
                        "{x:e} {candidate:e}"
                    );
                }
            }
        }
        // Each path that the target has (the hardware one on AArch64 only)
        // gives a value; nearly all must be decided.
        assert!(
            cfg!(miri) || decided * 10 > evaluated * 9,
            "{decided} of {evaluated}"
        );
    }
}
