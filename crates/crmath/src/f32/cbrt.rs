//! The cube root.
//!
//! `|x| = 2^(3q + r) * m` with `r` in `0..3` and `m` in `[1, 2)`. The leading
//! 7 fraction bits of `m` select `R ~ 1/m` from the logarithms' 128-entry
//! table, so that `z = m * R - 1` is exact and small, and
//! `cbrt(|x|) = 2^q * 2^(r/3) * R^(-1/3) * (1 + z)^(1/3)`.

use super::tables::cbrt::{CI, CR, P_ACC, P_ACC_DD, P_FAST};
use super::tables::log2::R;
use crate::common::dd::{self, Dd};
use crate::common::round::{f32_if_unambiguous_normal, f32_nearest};
use crate::common::special::quiet_f32;
use crate::common::{hw_or_portable, with_hw};

/// Relative error bound of the fast path's `cbrt(x)` before the final
/// rounding: under 2^-50.5 (see `docs/functions/f32-cbrt.md`). The test uses
/// 2^-47.
const FAST_REL_ERR_LOG2: u32 = 47;

/// The bits of `CR[r].hi`, as integers, so that the scaling by `2^q` and the
/// sign can be added to them.
const CR_BITS: [u64; 3] = [CR[0].0.to_bits(), CR[1].0.to_bits(), CR[2].0.to_bits()];

/// Returns the cube root of `x`, correctly rounded.
///
/// Replaces [`f32::cbrt`](https://doc.rust-lang.org/std/primitive.f32.html#method.cbrt).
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
/// `cbrt(-x) = -cbrt(x)`. The result is exact when `x` is the cube of an
/// `f32` (which has at most 8 significant bits), such as `cbrt(27) = 3` or
/// `cbrt(2^-147) = 2^-49`, and never halfway: a midpoint between two `f32`
/// values has 25 significant bits, and its cube has too many to be an `f32`.
///
/// # Method
///
/// `|x| = 2^(3q + r) * m` with `r` in `0..3`, the leading 7 fraction bits of
/// `m` select `R ~ 1/m` from a 128-entry table, and `z = m * R - 1` is exact,
/// with `|z| <= 2^-7`. Then `cbrt(|x|) = 2^q * 2^(r/3) * R^(-1/3) * (1 + z)^(1/3)`
/// with tabulated `2^(r/3)` and `R^(-1/3)` and a degree-5 polynomial in
/// binary64. If the rounding test fails, a degree-10 polynomial and the tables
/// in double-double decide. On AArch64 the fast path uses the hardware's fused
/// multiply-add. Each path is verified on all 2^32 inputs against MPFR.
#[must_use]
#[inline]
pub fn cbrt(x: f32) -> f32 {
    hw_or_portable!(cbrt_hw(x), cbrt_portable(x))
}

/// Returns the cube root of `x`, correctly rounded, as a `const fn`.
///
/// The same function as [`cbrt`], with the same result for every input; see
/// there for special values and the method. This one uses only binary64
/// arithmetic, so it can run in a `const` context, and it is what [`cbrt`]
/// runs on targets without the hardware instructions [`cbrt`] can use.
#[must_use]
#[inline]
pub const fn cbrt_const(x: f32) -> f32 {
    cbrt_portable(x)
}

/// `cbrt` with binary64 arithmetic only.
#[inline(always)]
const fn cbrt_portable(x: f32) -> f32 {
    let p = match reduce(x) {
        Ok(parts) => parts,
        Err(result) => return result,
    };
    // Exact: m * R[i] has at most 49 significant bits and lies within 2^-7
    // of 1, so the subtraction is exact too (Sterbenz).
    let z = p.m * R[p.i] - 1.0;
    let s = p.s();
    // s (1 + z p(z)) with p(z) = c1 + ... + c5 z^4, as
    // (s + (s z)(c1 + c2 z)) + (s z z^2)(c3 + c4 z + c5 z^2): every term is
    // ready three operations after z, and s and the low terms are summed
    // while z^2 is computed.
    let c = &P_FAST;
    let z2 = z * z;
    let sz = s * z;
    let lo = s + sz * (c[0] + c[1] * z);
    let hi = (c[2] + c[3] * z) + z2 * c[4];
    finish(lo + (sz * z2) * hi, x)
}

with_hw! {
    /// `cbrt` with hardware fused multiply-add: the same exact `z` and `s`,
    /// and the evaluation with fewer roundings, so the same error bound holds.
    #[inline(always)]
    fn cbrt_hw(x: f32) -> f32 {
        use crate::common::hw::fma;
        let p = match reduce(x) {
            Ok(parts) => parts,
            Err(result) => return result,
        };
        let z = fma(p.m, R[p.i], -1.0); // exact, as in `cbrt_portable`
        let s = p.s();
        let c = &P_FAST;
        let z2 = z * z;
        let sz = s * z;
        let lo = fma(sz, fma(c[1], z, c[0]), s);
        let hi = fma(z2, c[4], fma(c[3], z, c[2]));
        finish(fma(sz * z2, hi, lo), x)
    }
}

/// The pieces of a nonzero finite `x = ±2^(3q + r) * m`.
struct Parts {
    /// The significand `m` of `|x|`, in `[1, 2)`.
    m: f64,
    /// The table index: the leading 7 fraction bits of `m`.
    i: usize,
    /// `r`, in `0..3`.
    r: usize,
    /// `q << 52` (mod 2^64), to add to the bits of a normal binary64 to scale
    /// it by `2^q`.
    scale_bits: u64,
    /// The sign bit of `x`, in binary64's position.
    sign_bit: u64,
}

impl Parts {
    /// `±2^q * CR[r].hi * CI[i].hi`, with the sign of `x`: the cube root of
    /// `x / (1 + z)`, to within three roundings. `|q| <= 50`, so `2^q CR[r]`
    /// stays far inside the normal range, and adding `q << 52` to its bits
    /// multiplies it by `2^q` exactly.
    #[inline(always)]
    const fn s(&self) -> f64 {
        let cr = CR_BITS[self.r].wrapping_add(self.scale_bits) | self.sign_bit;
        CI[self.i].0 * f64::from_bits(cr)
    }
}

/// Reduces `x`, or returns the result for special values.
#[inline(always)]
const fn reduce(x: f32) -> Result<Parts, f32> {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    // Normal inputs here; zeros, subnormals, infinities and NaNs on a cold
    // path.
    if ax.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
        return reduce_rare(x);
    }
    Ok(parts(
        ((ax >> 23) as i32).wrapping_sub(127),
        ax & 0x007f_ffff,
        ux,
    ))
}

/// [`reduce`] for every `x` that is not a normal number.
#[cold]
#[inline(never)]
const fn reduce_rare(x: f32) -> Result<Parts, f32> {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax == 0 || ax >= 0x7f80_0000 {
        return Err(if ax > 0x7f80_0000 { quiet_f32(x) } else { x });
    }
    if ax >= 0x0080_0000 {
        // Normal; reached only from the accurate path.
        return Ok(parts(
            ((ax >> 23) as i32).wrapping_sub(127),
            ax & 0x007f_ffff,
            ux,
        ));
    }
    // A subnormal x: |x| = 2^e * (1 + frac / 2^23), with the leading bit
    // shifted to bit 23.
    let shift = ax.leading_zeros().wrapping_sub(8);
    Ok(parts(
        (-126_i32).wrapping_sub(shift as i32),
        (ax << shift) & 0x007f_ffff,
        ux,
    ))
}

/// The [`Parts`] of `x = ±2^e * (1 + frac / 2^23)`, whose bits are `ux`.
#[inline(always)]
const fn parts(e: i32, frac: u32, ux: u32) -> Parts {
    // e = 3q + r with 0 <= r < 3. n = e + 153 lies in [4, 280] for every
    // f32 (e >= -149), and for n < 2^15, (n * 21846) >> 16 = floor(n / 3), as
    // 21846 / 2^16 exceeds 1/3 by 2/(3 * 2^16). 153 is a multiple of 3, so
    // q = floor(n / 3) - 51 and r = n - 3 floor(n / 3).
    let n = e.wrapping_add(153) as u32;
    let n3 = n.wrapping_mul(21846) >> 16;
    Parts {
        m: f64::from_bits(0x3ff0_0000_0000_0000 | (frac as u64) << 29),
        i: (frac >> 16) as usize,
        r: n.wrapping_sub(n3.wrapping_mul(3)) as usize,
        scale_bits: ((n3 as i64).wrapping_sub(51) as u64) << 52,
        sign_bit: ((ux >> 31) as u64) << 63,
    }
}

/// The rounding test on the fast path's `y`, falling back to the accurate
/// path when it cannot decide. Every result here is a normal `f32`: the
/// least, `cbrt(2^-149)`, is above `2^-50`.
#[inline(always)]
const fn finish(y: f64, x: f32) -> f32 {
    match f32_if_unambiguous_normal::<FAST_REL_ERR_LOG2>(y) {
        Some(result) => result,
        None => accurate(x),
    }
}

/// `±2^q * CR[r] * CI[i] * (1 + z)^(1/3)` in double-double, then rounded:
/// relative error under 2^-96 before rounding (polynomial 2^-97.67, plus
/// double-double arithmetic). The scaling is exact.
#[cold]
#[inline(never)]
const fn accurate(x: f32) -> f32 {
    let p = match reduce_rare(x) {
        Ok(parts) => parts,
        Err(result) => return result,
    };
    let z = p.m * R[p.i] - 1.0; // exact, as on the fast path

    // 1 + c1 z + ... + c10 z^10, by Horner's scheme.
    let mut q = Dd::from_f64(P_ACC[6]);
    let mut k: usize = 6;
    while k > 0 {
        k = k.wrapping_sub(1);
        q = dd::add_f64(dd::mul_f64(q, z), P_ACC[k]);
    }
    let mut k: usize = 3;
    while k > 0 {
        k = k.wrapping_sub(1);
        q = dd::add(dd::mul_f64(q, z), Dd::from_pair(P_ACC_DD[k]));
    }
    q = dd::add_f64(dd::mul_f64(q, z), 1.0);

    let c = dd::mul(Dd::from_pair(CR[p.r]), Dd::from_pair(CI[p.i]));
    let scale = f64::from_bits(1.0_f64.to_bits().wrapping_add(p.scale_bits) | p.sign_bit);
    f32_nearest(dd::mul(c, q).scale(scale))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::{cbrt, cbrt_const};

    type F = fn(f32) -> f32;

    const BOTH: [F; 2] = [cbrt, |x| cbrt_const(x)];

    /// The run-time and `const` functions agree; the full 2^32 comparison is
    /// the digest run.
    #[test]
    fn both_paths_agree_on_a_sample() {
        let step = if cfg!(miri) { 1_000_003 } else { 4099 };
        for bits in (0..=u32::MAX).step_by(step) {
            let x = f32::from_bits(bits);
            assert_eq!(cbrt(x).to_bits(), cbrt_const(x).to_bits(), "cbrt({x:e})");
        }
    }

    #[test]
    fn special_values() {
        for f in BOTH {
            assert_eq!(f(0.0).to_bits(), 0);
            assert_eq!(f(-0.0).to_bits(), 0x8000_0000);
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(f32::NEG_INFINITY), f32::NEG_INFINITY);
            assert_eq!(f(f32::from_bits(0x7f80_0001)).to_bits(), 0x7fc0_0001);
            assert_eq!(f(f32::from_bits(0xffc0_1234)).to_bits(), 0xffc0_1234);
        }
    }

    #[test]
    fn exact_results() {
        for f in BOTH {
            // Every integer whose cube is an f32.
            for k in 1..=255_i32 {
                let y = k as f32;
                assert_eq!(f((k * k * k) as f32), y, "cbrt({k}^3)");
                assert_eq!(f(-(k * k * k) as f32), -y, "cbrt(-{k}^3)");
            }
            // Powers of two 2^(3j), subnormal inputs included.
            for j in -49..=42 {
                let x = f32::from_bits(if 3 * j >= -126 {
                    ((3 * j + 127) as u32) << 23
                } else {
                    1 << (3 * j + 149)
                });
                let y = f32::from_bits(((j + 127) as u32) << 23);
                assert_eq!(f(x), y, "cbrt(2^{})", 3 * j);
                assert_eq!(f(-x), -y, "cbrt(-2^{})", 3 * j);
            }
        }
    }

    #[test]
    fn is_const() {
        const THREE: f32 = cbrt_const(27.0);
        const MINUS_HALF: f32 = cbrt_const(-0.125);
        assert_eq!(THREE, 3.0);
        assert_eq!(MINUS_HALF, -0.5);
    }
}
