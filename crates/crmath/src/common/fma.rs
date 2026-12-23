//! Correctly rounded fused multiply-add, `a * b + c` with one rounding, in
//! integer arithmetic.
//!
//! `f32::mul_add` and `f64::mul_add` live in `std`, not `core`, and are not
//! `const` before Rust 1.94, so a `no_std` crate cannot call them. These give
//! the bits IEEE 754 requires of `fusedMultiplyAdd`, which is what a hardware
//! fused multiply-add returns too (NaN payloads aside, which crmath specifies).
//!
//! # Method
//!
//! Write the finite, nonzero operands as integers scaled by powers of 2:
//! `a = ma 2^ea`, `b = mb 2^eb`, `c = mc 2^ec`, with `ma`, `mb` and `mc`
//! below `2^53`. The product `P = ma mb` is exact in 128 bits (below
//! `2^106`). `P` and `mc` are each shifted left so that their top bit is bit
//! 125, and the one with the smaller exponent is shifted right by the
//! difference `d` to align it with the other. Then they are added or
//! subtracted, which cannot overflow 128 bits, and the sum is rounded once.
//!
//! The alignment is exact unless `d` exceeds the zero bits below the smaller
//! operand: at least 20 for `P`, which has at most 106 significant bits, and
//! 73 for `mc`. When it is not exact, any 1 shifted out sets bit 0 (a
//! "sticky" bit). The other operand is even, so the computed sum is then odd,
//! and the exact sum lies strictly between its two even neighbours: the two
//! round alike to any precision with at least two bits fewer than the sum has
//! (round to odd). That holds here: when `d > 20`, the
//! smaller operand is under `2^-20` times the larger, so the sum has at least
//! 124 bits and is rounded to 53 or 24. Cancellation of more than one leading
//! bit needs `d <= 1`, where the alignment is exact, so an exact zero is
//! detected exactly.

use super::special::{F32_DOMAIN_NAN, F64_DOMAIN_NAN, quiet_f32, quiet_f64};

/// All bits but the sign.
const ABS: u64 = !(1 << 63);

/// The bits of `+inf`.
const INF: u64 = 0x7ff0_0000_0000_0000;

/// The fraction field.
const FRAC: u64 = (1 << 52) - 1;

/// The position of the top bit of both operands after normalization.
const TOP: u32 = 125;

/// A binary floating-point format, as the final rounding needs it.
struct Format {
    /// Significand bits, the implicit bit included.
    precision: u32,
    /// The exponent of the least subnormal number.
    min_exp: i32,
    /// The largest exponent `E` of a finite number in `[2^E, 2^(E+1))`.
    max_exp: i32,
}

const BINARY64: Format = Format {
    precision: 53,
    min_exp: -1074,
    max_exp: 1023,
};

const BINARY32: Format = Format {
    precision: 24,
    min_exp: -149,
    max_exp: 127,
};

/// The NaN that `a * b + c` returns when its result is a NaN: the first NaN
/// operand, quieted, or the domain-error NaN if none is.
pub(crate) const fn fma_nan_f64(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() {
        quiet_f64(a)
    } else if b.is_nan() {
        quiet_f64(b)
    } else if c.is_nan() {
        quiet_f64(c)
    } else {
        F64_DOMAIN_NAN
    }
}

/// As [`fma_nan_f64`], for `f32`.
pub(crate) const fn fma_nan_f32(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() {
        quiet_f32(a)
    } else if b.is_nan() {
        quiet_f32(b)
    } else if c.is_nan() {
        quiet_f32(c)
    } else {
        F32_DOMAIN_NAN
    }
}

/// `a * b + c` with a single rounding.
pub(crate) const fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return fma_nan_f64(a, b, c);
    }
    match exact_or_special(a, b, c) {
        Sum::Special(r) => r,
        Sum::DomainError => F64_DOMAIN_NAN,
        Sum::Finite {
            negative,
            magnitude,
            exp,
        } => f64::from_bits(round(magnitude, exp, &BINARY64) | sign_bit(negative)),
    }
}

/// `a * b + c` with a single rounding.
pub(crate) const fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return fma_nan_f32(a, b, c);
    }
    // Every f32 is exactly an f64, and no special case below creates a value.
    match exact_or_special(a as f64, b as f64, c as f64) {
        Sum::Special(r) => r as f32,
        Sum::DomainError => F32_DOMAIN_NAN,
        Sum::Finite {
            negative,
            magnitude,
            exp,
        } => f32::from_bits(
            (round(magnitude, exp, &BINARY32) as u32) | ((sign_bit(negative) >> 32) as u32),
        ),
    }
}

/// `a * b + c` for non-NaN operands, before the final rounding.
enum Sum {
    /// The result, exactly one of the operands or a signed zero or infinity.
    Special(f64),
    /// `0 * inf`, or infinities of opposite signs added.
    DomainError,
    /// The exact result is `±(magnitude + t) 2^exp`, nonzero, with
    /// `0 <= t < 1` and `t = 0` whenever `magnitude` is even.
    Finite {
        negative: bool,
        magnitude: u128,
        exp: i32,
    },
}

const fn sign_bit(negative: bool) -> u64 {
    if negative { 1 << 63 } else { 0 }
}

/// The significand and exponent of a finite, nonzero `x`: `|x| = m 2^e`.
const fn decompose(x: f64) -> (u64, i32) {
    let bits = x.to_bits() & ABS;
    let biased = (bits >> 52) as i32;
    if biased == 0 {
        (bits, -1074)
    } else {
        ((bits & FRAC) | (1 << 52), biased.wrapping_sub(1075))
    }
}

/// `m` shifted right by `d`, with a 1 in bit 0 if any 1 was shifted out.
const fn shift_right_sticky(m: u128, d: u32) -> u128 {
    if d == 0 {
        m
    } else if d >= 128 {
        (m != 0) as u128
    } else {
        let lost = m & ((1_u128 << d).wrapping_sub(1));
        (m >> d) | (lost != 0) as u128
    }
}

/// The special cases of `a * b + c`, or its exact value.
const fn exact_or_special(a: f64, b: f64, c: f64) -> Sum {
    let product_negative = a.is_sign_negative() != b.is_sign_negative();
    if a.is_infinite() || b.is_infinite() {
        if a == 0.0 || b == 0.0 {
            return Sum::DomainError;
        }
        if c.is_infinite() && c.is_sign_negative() != product_negative {
            return Sum::DomainError;
        }
        return Sum::Special(if product_negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    // a * b is finite, as a real number.
    if c.is_infinite() {
        return Sum::Special(c);
    }
    if a == 0.0 || b == 0.0 {
        // An exact zero plus c. Zeros of opposite signs sum to +0.
        return Sum::Special(if c != 0.0 || c.is_sign_negative() == product_negative {
            c
        } else {
            0.0
        });
    }

    let (ma, ea) = decompose(a);
    let (mb, eb) = decompose(b);
    let p = (ma as u128).wrapping_mul(mb as u128);
    let shift = p.leading_zeros().wrapping_sub(128 - 1 - TOP);
    let p = p << shift;
    let ep = ea.wrapping_add(eb).wrapping_sub(shift as i32);
    if c == 0.0 {
        return Sum::Finite {
            negative: product_negative,
            magnitude: p,
            exp: ep,
        };
    }
    let (mc, ec) = decompose(c);
    let mc = mc as u128;
    let shift = mc.leading_zeros().wrapping_sub(128 - 1 - TOP);
    let mc = mc << shift;
    let ec = ec.wrapping_sub(shift as i32);
    let c_negative = c.is_sign_negative();

    // (big, big_negative, exp) has the larger exponent.
    let (big, big_negative, small, small_negative, exp, d) = if ep >= ec {
        (p, product_negative, mc, c_negative, ep, ep.wrapping_sub(ec))
    } else {
        (mc, c_negative, p, product_negative, ec, ec.wrapping_sub(ep))
    };
    let small = shift_right_sticky(small, d as u32);
    let (negative, magnitude) = if big_negative == small_negative {
        // Both below 2^126, so the sum is below 2^127.
        (big_negative, big.wrapping_add(small))
    } else if big >= small {
        (big_negative, big.wrapping_sub(small))
    } else {
        (small_negative, small.wrapping_sub(big))
    };
    if magnitude == 0 {
        // Exact cancellation; round to nearest gives +0.
        return Sum::Special(0.0);
    }
    Sum::Finite {
        negative,
        magnitude,
        exp,
    }
}

/// The bits of `magnitude 2^exp` rounded to nearest, ties to even, in
/// `format`, without the sign. `magnitude` is nonzero, and when the rounding
/// discards bits it has at least two more than it keeps beyond the sticky bit
/// (see the module documentation).
const fn round(magnitude: u128, exp: i32, format: &Format) -> u64 {
    let top = 127_i32.wrapping_sub(magnitude.leading_zeros() as i32);
    let unbiased = top.wrapping_add(exp);
    let inf = if format.precision == 53 {
        INF
    } else {
        0x7f80_0000
    };
    if unbiased > format.max_exp {
        return inf;
    }
    let keep = format.precision as i32;
    // The exponent of the result's last bit: precision bits below the top,
    // but not below the least subnormal.
    let mut last = unbiased.wrapping_sub(keep.wrapping_sub(1));
    if last < format.min_exp {
        last = format.min_exp;
    }
    let shift = last.wrapping_sub(exp);
    let q = if shift <= 0 {
        // Exact: fewer significant bits than the format holds.
        (magnitude << shift.unsigned_abs()) as u64
    } else if shift >= 128 {
        // Below half the least subnormal: rounds to zero.
        return 0;
    } else {
        let shift = shift as u32;
        let q = magnitude >> shift;
        let rest = magnitude & ((1_u128 << shift).wrapping_sub(1));
        let half = 1_u128 << shift.wrapping_sub(1);
        let up = rest > half || (rest == half && q & 1 == 1);
        q.wrapping_add(up as u128) as u64
    };
    // A significand of 2^precision after rounding up carries into the
    // exponent field, and a subnormal one has no implicit bit: adding q to
    // the field below the leading bit's handles both, and an overflow to
    // infinity.
    let field = last.wrapping_sub(format.min_exp) as u64;
    let bits = (field << keep.wrapping_sub(1)).wrapping_add(q);
    if bits > inf { inf } else { bits }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    extern crate std;
    use super::*;

    /// Whether `got` matches std's `want`. Without a fused multiply-add
    /// instruction std calls the C library's `fma`, and musl's returns `+0`
    /// for a nonzero result that rounds to `-0`, such as
    /// `fma(2^-1074, -2^-1074, 0)`: there the sign of a zero is not compared,
    /// and the `mul_add` tests check it against fixed values instead.
    fn agrees(got_bits: u64, want_bits: u64, nan: bool, zero: bool) -> bool {
        got_bits == want_bits || nan || (cfg!(target_env = "musl") && zero)
    }

    fn check_f64(a: f64, b: f64, c: f64) {
        let want = a.mul_add(b, c);
        let got = fma_f64(a, b, c);
        assert!(
            agrees(
                got.to_bits(),
                want.to_bits(),
                got.is_nan() && want.is_nan(),
                got == 0.0 && want == 0.0
            ),
            "fma({a:e}, {b:e}, {c:e}) = {got:e}, want {want:e}"
        );
    }

    fn check_f32(a: f32, b: f32, c: f32) {
        let want = a.mul_add(b, c);
        let got = fma_f32(a, b, c);
        assert!(
            agrees(
                u64::from(got.to_bits()),
                u64::from(want.to_bits()),
                got.is_nan() && want.is_nan(),
                got == 0.0 && want == 0.0
            ),
            "fma({a:e}, {b:e}, {c:e}) = {got:e}, want {want:e}"
        );
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let x = self.0;
            (x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (x >> 32)
        }

        /// An f64 with a random sign and significand and an exponent field
        /// within `spread` of `center`, clamped to the finite range.
        fn f64_near(&mut self, center: i64, spread: i64) -> f64 {
            let r = self.next();
            let field = (center + (r >> 40) as i64 % (2 * spread + 1) - spread).clamp(0, 0x7fe);
            f64::from_bits((r & (1 << 63)) | ((field as u64) << 52) | (r & FRAC))
        }
    }

    #[test]
    fn special_values() {
        let inf = f64::INFINITY;
        let nan = |bits: u64| f64::from_bits(bits);
        // The first NaN in argument order, quieted.
        let n1 = nan(0x7ff0_0000_0000_0001);
        let n2 = nan(0xfff8_0000_0000_0002);
        assert_eq!(fma_f64(n1, n2, 1.0).to_bits(), 0x7ff8_0000_0000_0001);
        assert_eq!(fma_f64(1.0, n2, n1).to_bits(), 0xfff8_0000_0000_0002);
        assert_eq!(fma_f64(0.0, inf, n1).to_bits(), 0x7ff8_0000_0000_0001);
        // Invalid operations.
        assert_eq!(fma_f64(0.0, inf, 1.0).to_bits(), F64_DOMAIN_NAN.to_bits());
        assert_eq!(fma_f64(-inf, 0.0, 1.0).to_bits(), F64_DOMAIN_NAN.to_bits());
        assert_eq!(fma_f64(inf, 2.0, -inf).to_bits(), F64_DOMAIN_NAN.to_bits());
        assert_eq!(fma_f64(-inf, -2.0, inf), inf);
        assert_eq!(fma_f64(f64::MAX, f64::MAX, -inf), -inf);
        // Signed zeros.
        assert_eq!(fma_f64(0.0, -1.0, 0.0).to_bits(), 0);
        assert_eq!(fma_f64(0.0, -1.0, -0.0).to_bits(), 1 << 63);
        assert_eq!(fma_f64(-0.0, -1.0, -0.0).to_bits(), 0);
        assert_eq!(fma_f64(1.0, 1.0, -1.0).to_bits(), 0);
        assert_eq!(fma_f64(-1e-300, 1e-300, 0.0).to_bits(), 1 << 63);
        assert_eq!(fma_f64(-1e-300, 1e-300, -0.0).to_bits(), 1 << 63);
        // Overflow, and an overflowing product brought back.
        assert_eq!(fma_f64(f64::MAX, 2.0, 0.0), inf);
        assert_eq!(fma_f64(f64::MAX, 2.0, -f64::MAX), f64::MAX);
        assert_eq!(fma_f32(f32::MAX, 2.0, -f32::MAX), f32::MAX);
        assert_eq!(
            fma_f32(0.0, f32::INFINITY, 1.0).to_bits(),
            F32_DOMAIN_NAN.to_bits()
        );
        assert_eq!(
            fma_f32(f32::from_bits(0xff80_0001), 1.0, 1.0).to_bits(),
            0xffc0_0001
        );
    }

    /// Products and sums at and around the boundaries of the format: the
    /// least subnormal, the least normal, `MAX`, exact halves and ties.
    #[test]
    fn boundaries() {
        let tiny = f64::from_bits(1);
        let min = f64::MIN_POSITIVE;
        let values = [
            0.0,
            -0.0,
            tiny,
            -tiny,
            2.0 * tiny,
            min,
            -min,
            min - tiny,
            0.5,
            1.0,
            -1.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
            3.0,
            f64::MAX,
            -f64::MAX,
            f64::MAX / 2.0,
            f64::EPSILON,
            f64::EPSILON / 2.0,
            1e-160,
            1e160,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for a in values {
            for b in values {
                for c in values {
                    check_f64(a, b, c);
                    check_f32(a as f32, b as f32, c as f32);
                }
            }
        }
    }

    /// Products exactly halfway between two values of the format, plus an
    /// addend far below them, which only the sticky bit sees: it decides
    /// between rounding to even and rounding away. Random operands almost
    /// never produce such a product; `3 m`, for an odd `m` of full
    /// precision, often does.
    #[test]
    fn ties_broken_by_a_tiny_addend() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let count = if cfg!(miri) { 500 } else { 200_000 };
        for _ in 0..count {
            let r = rng.next();
            let small = [3.0, 5.0, 7.0, 9.0, 11.0][(r % 5) as usize];
            let exp = (r >> 8) % 1500;
            let b = f64::from_bits(((0x3ff + exp) % 0x7fe) << 52 | (rng.next() & FRAC) | 1);
            let b32 = f32::from_bits(
                (((0x7f + exp) % 0xfe) << 23) as u32 | (rng.next() as u32 & 0x7f_ffff) | 1,
            );
            let tiny = f64::from_bits(rng.next() & FRAC);
            let tiny32 = f32::from_bits(rng.next() as u32 & 0x7f_ffff);
            for c in [tiny, -tiny, 0.0, -0.0] {
                check_f64(small, b, c);
                check_f64(-small, b, c);
            }
            for c in [tiny32, -tiny32, 0.0, -0.0] {
                check_f32(small as f32, b32, c);
                check_f32(-small as f32, b32, c);
            }
        }
    }

    /// Random operands with exponents chosen so that the product and the
    /// addend overlap, cancel, or underflow together.
    #[test]
    fn random_f64() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let count = if cfg!(miri) { 2_000 } else { 4_000_000 };
        for i in 0..count {
            // Product exponent field ea + eb - 1023, c within a few binades of
            // it (mostly), across the whole range including subnormals.
            let center = (rng.next() % 0x7ff) as i64;
            let a = rng.f64_near(center, 600);
            let ea = ((a.to_bits() >> 52) & 0x7ff) as i64;
            let eb_center = center - ea + 1023;
            let b = rng.f64_near(eb_center, 2);
            let c = match i % 4 {
                0 => rng.f64_near(center, 2),
                1 => rng.f64_near(center, 60),
                2 => -(a * b), // cancellation, possibly exact
                _ => f64::from_bits(rng.next()),
            };
            check_f64(a, b, c);
            check_f64(a, b, -c);
            // Nudge c by an ulp: near-total cancellation.
            check_f64(a, b, f64::from_bits(c.to_bits() ^ 1));
        }
    }

    #[test]
    fn random_f32() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let count = if cfg!(miri) { 2_000 } else { 4_000_000 };
        for i in 0..count {
            let r = rng.next();
            let a = f32::from_bits(r as u32);
            let center = ((r >> 32) % 0xff) as i64;
            let ea = ((a.to_bits() >> 23) & 0xff) as i64;
            let field_b = (center - ea + 127 + (r >> 60) as i64 % 3 - 1).clamp(0, 0xfe) as u32;
            let b = f32::from_bits(
                ((r >> 40) as u32 & 0x8000_0000) | (field_b << 23) | ((r >> 8) as u32 & 0x7f_ffff),
            );
            let c = match i % 3 {
                0 => {
                    let field = (center + (r >> 56) as i64 % 9 - 4).clamp(0, 0xfe) as u32;
                    f32::from_bits(((rng.next() as u32) & 0x807f_ffff) | (field << 23))
                }
                1 => -(a * b),
                _ => f32::from_bits(rng.next() as u32),
            };
            check_f32(a, b, c);
            check_f32(a, b, f32::from_bits(c.to_bits() ^ 1));
        }
    }
}
