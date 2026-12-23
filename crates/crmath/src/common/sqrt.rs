//! Correctly rounded square roots in integer arithmetic.
//!
//! `f32::sqrt` and `f64::sqrt` live in `std`, not `core`, so a `no_std` crate
//! cannot call them on stable Rust. These give the same bits as the hardware
//! square root (IEEE 754 requires it to be correctly rounded), so switching to
//! `core`'s once it is stable changes no result. That equivalence is checked
//! exhaustively for `f32` and on a large sample for `f64` (see the tests).
//!
//! Method: write a positive finite `x` as `m * 2^s` with an integer `m` and an
//! even `s`, scaled so that `q = isqrt(m)` has exactly the target precision.
//! Then `sqrt(x) = sqrt(m) * 2^(s/2)` lies in `[q, q + 1)` units of
//! `2^(s/2)`, and it rounds up exactly when `sqrt(m) > q + 1/2`, that is when
//! `m - q^2 > q` (`m` is an integer, so `m` never equals `(q + 1/2)^2`, and no
//! tie occurs).

use super::special::{F32_DOMAIN_NAN, F64_DOMAIN_NAN, quiet_f32, quiet_f64};

/// The correctly rounded square root of `x`.
pub(crate) const fn sqrt_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    if bits.wrapping_sub(1) >= 0x7f7f_ffff {
        // +0, negative (including -0 and -inf), +inf, or NaN.
        return if x.is_nan() {
            quiet_f32(x)
        } else if bits & 0x7fff_ffff == 0 || bits == 0x7f80_0000 {
            x
        } else {
            F32_DOMAIN_NAN
        };
    }
    // x = m * 2^s with m in [2^23, 2^24).
    let biased = (bits >> 23) as i32;
    let (m, s) = if biased == 0 {
        let frac = bits & 0x007f_ffff;
        let shift = frac.leading_zeros().wrapping_sub(8);
        (frac << shift, (-149_i32).wrapping_sub(shift as i32))
    } else {
        ((bits & 0x007f_ffff) | 0x0080_0000, biased.wrapping_sub(150))
    };
    // Shift so that M = m * 2^k lies in [2^46, 2^48) with s - k even.
    let k = if s & 1 == 0 { 24 } else { 23 };
    let big = (m as u64) << k;
    let mut q = big.isqrt();
    if big.wrapping_sub(q.wrapping_mul(q)) > q {
        q = q.wrapping_add(1);
    }
    // sqrt(x) = q * 2^h with q in [2^23, 2^24]; q = 2^24 carries into the
    // exponent field, which is what the addition below does.
    let h = s.wrapping_sub(k) / 2;
    let biased_exp = h.wrapping_add(23 + 127 - 1) as u32;
    f32::from_bits((biased_exp << 23).wrapping_add(q as u32))
}

/// The correctly rounded square root of `x`.
pub(crate) const fn sqrt_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    if bits.wrapping_sub(1) >= 0x7fef_ffff_ffff_ffff {
        return if x.is_nan() {
            quiet_f64(x)
        } else if bits & 0x7fff_ffff_ffff_ffff == 0 || bits == 0x7ff0_0000_0000_0000 {
            x
        } else {
            F64_DOMAIN_NAN
        };
    }
    // x = m * 2^s with m in [2^52, 2^53).
    let biased = (bits >> 52) as i32;
    let (m, s) = if biased == 0 {
        let frac = bits & 0x000f_ffff_ffff_ffff;
        let shift = frac.leading_zeros().wrapping_sub(11);
        (frac << shift, (-1074_i32).wrapping_sub(shift as i32))
    } else {
        (
            (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000,
            biased.wrapping_sub(1075),
        )
    };
    // Shift so that M = m * 2^k lies in [2^104, 2^106) with s - k even.
    let k = if s & 1 == 0 { 52 } else { 53 };
    let big = (m as u128) << k;
    let mut q = big.isqrt();
    if big.wrapping_sub(q.wrapping_mul(q)) > q {
        q = q.wrapping_add(1);
    }
    let h = s.wrapping_sub(k) / 2;
    let biased_exp = h.wrapping_add(52 + 1023 - 1) as u64;
    f64::from_bits((biased_exp << 52).wrapping_add(q as u64))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    fn check_f32(x: f32) {
        let want = std::primitive::f32::sqrt(x);
        let got = sqrt_f32(x);
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "sqrt({x:e}) = {got:e}, want {want:e}"
        );
    }

    fn check_f64(x: f64) {
        let want = x.sqrt();
        let got = sqrt_f64(x);
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "sqrt({x:e}) = {got:e}, want {want:e}"
        );
    }

    #[test]
    fn special_values() {
        assert_eq!(sqrt_f32(0.0).to_bits(), 0);
        assert_eq!(sqrt_f32(-0.0).to_bits(), 0x8000_0000);
        assert_eq!(sqrt_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(sqrt_f32(-1.0).to_bits(), 0x7fc0_0000);
        assert_eq!(sqrt_f32(f32::NEG_INFINITY).to_bits(), 0x7fc0_0000);
        assert_eq!(sqrt_f32(f32::from_bits(0xff80_0001)).to_bits(), 0xffc0_0001);
        assert_eq!(sqrt_f64(-0.0).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(sqrt_f64(-1.0).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(
            sqrt_f64(f64::from_bits(0x7ff0_0000_0000_0001)).to_bits(),
            0x7ff8_0000_0000_0001
        );
    }

    /// Every positive `f32` with a sampled set of mantissas across all
    /// exponents. The full 2^32 sweep is `exhaustive_f32` below.
    #[test]
    fn f32_sampled() {
        let (stride, edge) = if cfg!(miri) {
            (999_983, 64)
        } else {
            (997, 4096)
        };
        for bits in (0..0x7f80_0000_u32).step_by(stride) {
            check_f32(f32::from_bits(bits));
        }
        for bits in 0..edge {
            check_f32(f32::from_bits(bits));
            check_f32(f32::from_bits(0x7f7f_ffff - bits));
        }
    }

    #[test]
    fn f64_sampled() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let count = if cfg!(miri) { 300 } else { 2_000_000 };
        for i in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            check_f64(f64::from_bits(state >> 1));
            check_f64(f64::from_bits(i));
            check_f64(f64::from_bits(0x7fef_ffff_ffff_ffff - i));
            // Perfect squares and their neighbours.
            let sq = ((i | 1) as f64) * ((i | 1) as f64);
            check_f64(sq);
            check_f64(f64::from_bits(sq.to_bits() + 1));
            check_f64(f64::from_bits(sq.to_bits() - 1));
        }
    }

    /// All 2^32 inputs against the hardware square root. Run with
    /// `cargo test --release -p crmath -- --ignored`.
    #[test]
    #[ignore = "exhaustive; run in release mode"]
    fn exhaustive_f32() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = (1_u64 << 32) / threads as u64 + 1;
        let handles: Vec<_> = (0..threads as u64)
            .map(|t| {
                std::thread::spawn(move || {
                    let start = t * chunk;
                    let end = ((t + 1) * chunk).min(1 << 32);
                    for bits in start..end {
                        check_f32(f32::from_bits(bits as u32));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
