//! Digests of the three-argument functions: `mul_add` for `f32` and `f64`.
//!
//! 2^96 or 2^192 inputs cannot be hashed, so the digest covers a fixed corpus:
//! every triple of the [`ternary_edge_values`], then pseudo-random triples
//! from [`ternary_random_triple`], which are built to reach the cases a fused
//! multiply-add must get right and uniform triples almost never do. The
//! hardest of those are exact cancellation, products exactly halfway between
//! two values of the format next to an addend far below them, and results
//! that overflow or underflow. `crmath-verify` checks the same triples
//! against MPFR, so every triple a digest covers is verified.

use crate::{FNV_OFFSET, fnv1a, mix};

/// The floating-point format of a corpus. Values are bit patterns in a
/// `u64`, those of `f32` in its low 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    F32,
    F64,
}

impl Width {
    /// Fraction bits, without the implicit bit.
    const fn frac_bits(self) -> u32 {
        match self {
            Self::F32 => 23,
            Self::F64 => 52,
        }
    }

    /// Significand bits, with the implicit bit.
    const fn precision(self) -> i64 {
        self.frac_bits() as i64 + 1
    }

    /// The exponent bias.
    const fn bias(self) -> i64 {
        match self {
            Self::F32 => 127,
            Self::F64 => 1023,
        }
    }

    /// The exponent field of infinities and NaNs.
    const fn inf_field(self) -> i64 {
        2 * self.bias() + 1
    }

    const fn sign(self) -> u64 {
        match self {
            Self::F32 => 1 << 31,
            Self::F64 => 1 << 63,
        }
    }

    const fn frac_mask(self) -> u64 {
        (1 << self.frac_bits()) - 1
    }

    /// The bits of a value with a given sign, exponent field (clamped to the
    /// finite range) and fraction.
    fn compose(self, negative: bool, field: i64, frac: u64) -> u64 {
        let field = u64::try_from(field.clamp(0, self.inf_field() - 1)).unwrap_or(0);
        let sign = if negative { self.sign() } else { 0 };
        sign | (field << self.frac_bits()) | (frac & self.frac_mask())
    }

    /// The exponent field of `bits`.
    fn field(self, bits: u64) -> i64 {
        i64::try_from((bits & !self.sign()) >> self.frac_bits()).unwrap_or(0)
    }

    /// `-(a * b)` in the format, rounded once, as bits.
    fn negated_product(self, a: u64, b: u64) -> u64 {
        match self {
            Self::F32 => {
                let (a, b) = (f32_of(a), f32_of(b));
                u64::from((-(a * b)).to_bits())
            }
            Self::F64 => (-(f64::from_bits(a) * f64::from_bits(b))).to_bits(),
        }
    }
}

/// The `f32` whose bits are the low 32 of `bits`.
fn f32_of(bits: u64) -> f32 {
    #[allow(clippy::cast_possible_truncation, reason = "the low 32 bits")]
    f32::from_bits(bits as u32)
}

/// The values whose every triple the full digest covers, 20 of each sign:
/// zero, the two least subnormals and the largest, the two least normals,
/// 1/2, the number below 1, 1, the number above it, 3/2, 2 and 3, the powers
/// of 2 whose squares are the least subnormal's neighbourhood and just
/// overflow, the largest finite value and its half, infinity, and a quiet and
/// a signaling NaN.
pub fn ternary_edge_values(width: Width) -> Vec<u64> {
    let p = width.precision();
    let bias = width.bias();
    let ones = width.frac_mask();
    let top = width.inf_field() - 1;
    let positive = [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, ones),
        (1, 0),
        (1, 1),
        (bias - 1, 0),
        (bias - 1, ones),
        (bias, 0),
        (bias, 1),
        (bias, 1 << (width.frac_bits() - 1)),
        (bias + 1, 0),
        (bias + 1, 1 << (width.frac_bits() - 1)),
        // 2^-537 for f64 and 2^-75 for f32: their square is half the least
        // subnormal.
        (bias - (bias - 1 + p) / 2, 0),
        // 2^512 and 2^64: their square just overflows.
        (bias + (bias + 1) / 2, 0),
        (top, ones),
        (top - 1, ones),
        (width.inf_field(), 0),
        (width.inf_field(), 1 << (width.frac_bits() - 1)),
        (width.inf_field(), 1),
    ];
    let field_of = |field: i64| u64::try_from(field).unwrap_or(0) << width.frac_bits();
    let values: Vec<u64> = positive
        .iter()
        .map(|&(field, frac)| field_of(field) | frac)
        .collect();
    values
        .iter()
        .copied()
        .chain(values.iter().map(|&v| v | width.sign()))
        .collect()
}

/// Every triple of the [`ternary_edge_values`], `a` outermost: 64 000.
pub fn ternary_edge_triples(width: Width) -> impl Iterator<Item = (u64, u64, u64)> {
    let values = ternary_edge_values(width);
    let n = values.len();
    (0..n * n * n).map(move |i| (values[i / (n * n)], values[i / n % n], values[i % n]))
}

/// The triples of the sampled digest that are not random: every triple of
/// zero, the least subnormal, the least normal, 1, the number above 1, 3, the
/// largest finite value, infinity and a quiet NaN, of both signs: 5832.
fn ternary_sample_edge_triples(width: Width) -> impl Iterator<Item = (u64, u64, u64)> {
    const KEEP: [usize; 9] = [0, 1, 4, 8, 9, 12, 15, 17, 18];
    let all = ternary_edge_values(width);
    let half = all.len() / 2;
    let values: Vec<u64> = KEEP
        .iter()
        .map(|&k| all[k])
        .chain(KEEP.iter().map(|&k| all[k + half]))
        .collect();
    let n = values.len();
    (0..n * n * n).map(move |i| (values[i / (n * n)], values[i / n % n], values[i % n]))
}

/// The seed of [`ternary_random_triple`] for each width.
const fn seed(width: Width) -> u64 {
    match width {
        Width::F32 => 0x5eed_f323_fa00_0001,
        Width::F64 => 0x5eed_f643_fa00_0001,
    }
}

/// `r` reduced to `lo..=hi`.
fn in_range(r: u64, lo: i64, hi: i64) -> i64 {
    let span = u64::try_from(hi - lo + 1).unwrap_or(1);
    lo + i64::try_from(r % span).unwrap_or(0)
}

/// The pseudo-random triple `i` of a format, as the bits `(a, b, c)` of
/// `a * b + c`. `a` has a random sign and fraction and an exponent field
/// that is subnormal one time in 16; `b`'s exponent is chosen to put the
/// product's at a target, and `c` relative to the product, in eight kinds:
///
/// 0. all three uniform over every bit pattern, NaNs and infinities included;
/// 1. `c` within 2 binades of the product: overlap and partial cancellation;
/// 2. `c` within `2p + 8` binades, `p` the precision: every alignment, with
///    bits shifted out of the narrower operand;
/// 3. `c` between `2p + 8` and `4p` binades away, either side;
/// 4. `c` the negated product rounded to the format and then moved by up to
///    2 units in the last place: (near-)exact cancellation;
/// 5. `a` an odd number below 16 times a power of 2, `b` with an odd
///    significand, and `c` a zero or a number far below the product. When
///    the odd number is 3 (half the time) `b`'s significand is below
///    `2^(p+1)/3`, so that the product is exactly halfway between two values
///    of the format and `c` decides the tie; otherwise it lies a few bits
///    off a midpoint;
/// 6. products near the least subnormal, and below it, with `c` as in 2;
/// 7. products near the overflow threshold, and above it, with `c` as in 2.
///
/// `crmath-verify random` checks these same triples against MPFR from index
/// 0, so the digests' random triples are among the verified ones.
pub fn ternary_random_triple(width: Width, i: u64) -> (u64, u64, u64) {
    let s = seed(width);
    let r = [
        mix(i, s),
        mix(i, s ^ 0x1111_1111_1111_1111),
        mix(i, s ^ 0x2222_2222_2222_2222),
        mix(i, s ^ 0x3333_3333_3333_3333),
    ];
    let mask = if width == Width::F32 {
        0xffff_ffff
    } else {
        u64::MAX
    };
    let kind = r[3] % 8;
    if kind == 0 {
        return (r[0] & mask, r[1] & mask, r[2] & mask);
    }
    let p = width.precision();
    let top = width.inf_field() - 1;
    let bias = width.bias();
    let bit = |k: u32| r[3] >> k & 1 == 1;

    // Kind 5: half the time 3, else an odd number from 3 to 15.
    let odd = if bit(12) { 3 } else { 3 + 2 * (r[0] % 7) };
    let a = if kind == 5 {
        // The odd number times a power of 2: its fraction is the odd
        // number's bits below the leading one, at the top.
        let lead = 63 - odd.leading_zeros();
        let frac = (odd & !(1 << lead)) << (width.frac_bits() - lead);
        width.compose(bit(8), in_range(r[0] >> 8, 1, top), frac)
    } else {
        let field = if r[0] >> 60 == 0 {
            0
        } else {
            in_range(r[0] >> 8, 1, top)
        };
        width.compose(bit(8), field, r[0] >> 3)
    };
    // The product's exponent field, roughly, to aim at.
    let target = match kind {
        6 => in_range(r[1] >> 3, -(p + 3), p + 3),
        7 => in_range(r[1] >> 3, top - 3, top + 3),
        _ => in_range(r[1] >> 3, 1, top),
    };
    let b_frac = if kind == 5 && odd == 3 {
        // An odd significand m below 2^(p+1)/3, so that 3m has exactly p + 1
        // bits, the last one set: a tie.
        let low = 1_u64 << (p - 1);
        let span = (1_u64 << (p + 1)) / 3 - low;
        (low + r[1] % span) | 1
    } else if kind == 5 {
        r[1] | 1
    } else {
        r[1] >> 7
    };
    let b = width.compose(bit(9), target - width.field(a) + bias, b_frac);

    let near =
        |lo: i64, hi: i64| width.compose(bit(10), target + in_range(r[2] >> 1, lo, hi), r[2] >> 11);
    let c = match kind {
        1 => near(-2, 2),
        2 | 6 | 7 => near(-(2 * p + 8), 2 * p + 8),
        3 => {
            let gap = in_range(r[2] >> 1, 2 * p + 8, 4 * p);
            if bit(11) {
                width.compose(bit(10), target + gap, r[2] >> 11)
            } else {
                width.compose(bit(10), target - gap, r[2] >> 11)
            }
        }
        4 => {
            let c = width.negated_product(a, b);
            let nudge = r[2] % 5;
            (c + nudge).wrapping_sub(2) & mask
        }
        _ => {
            // Kind 5: a zero one time in 4, else far below the product.
            if r[2].is_multiple_of(4) {
                if bit(10) { width.sign() } else { 0 }
            } else {
                near(-(4 * p), -(p + 2))
            }
        }
    };
    (a & mask, b & mask, c & mask)
}

/// How many [`ternary_random_triple`]s the full digest covers.
pub const TERNARY_RANDOM_ALL: u64 = 1 << 24;

/// How many [`ternary_random_triple`]s the sampled digest covers.
pub const TERNARY_RANDOM_SAMPLE: u64 = 1 << 14;

/// The triples of a digest: every edge triple and [`TERNARY_RANDOM_ALL`]
/// random ones, or, sampled, the sampled edge triples and
/// [`TERNARY_RANDOM_SAMPLE`] random ones.
fn triples(width: Width, sample: bool) -> Box<dyn Iterator<Item = (u64, u64, u64)>> {
    if sample {
        Box::new(
            ternary_sample_edge_triples(width)
                .chain((0..TERNARY_RANDOM_SAMPLE).map(move |i| ternary_random_triple(width, i))),
        )
    } else {
        Box::new(
            ternary_edge_triples(width)
                .chain((0..TERNARY_RANDOM_ALL).map(move |i| ternary_random_triple(width, i))),
        )
    }
}

/// A three-argument `f32` function under test, called as `f(a, b, c)`.
pub struct TernaryF32 {
    /// The path a caller writes, such as `f32::mul_add`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f32, f32, f32) -> f32,
}

/// A three-argument `f64` function under test, called as `f(a, b, c)`.
pub struct TernaryF64 {
    /// The path a caller writes, such as `f64::mul_add`.
    pub name: &'static str,
    /// The function.
    pub f: fn(f64, f64, f64) -> f64,
}

/// Every three-argument `f32` function, with its `const` twin, which must
/// reproduce the plain function's digests.
pub const TERNARY_F32: &[TernaryF32] = &[
    TernaryF32 {
        name: "f32::mul_add",
        f: crmath::f32::mul_add,
    },
    TernaryF32 {
        name: "f32::mul_add_const",
        f: crmath::f32::mul_add_const,
    },
];

/// Every three-argument `f64` function, with its `const` twin, which must
/// reproduce the plain function's digests.
pub const TERNARY_F64: &[TernaryF64] = &[
    TernaryF64 {
        name: "f64::mul_add",
        f: crmath::f64::mul_add,
    },
    TernaryF64 {
        name: "f64::mul_add_const",
        f: crmath::f64::mul_add_const,
    },
];

/// The digest of a three-argument `f32` function: FNV-1a over the
/// little-endian bytes of its outputs' bit patterns, at the edge triples, then
/// the first random triples.
pub fn digest_ternary_f32(func: &TernaryF32, sample: bool) -> u64 {
    triples(Width::F32, sample).fold(FNV_OFFSET, |hash, (a, b, c)| {
        let r = (func.f)(f32_of(a), f32_of(b), f32_of(c));
        fnv1a(hash, &r.to_bits().to_le_bytes())
    })
}

/// The digest of a three-argument `f64` function, as [`digest_ternary_f32`].
pub fn digest_ternary_f64(func: &TernaryF64, sample: bool) -> u64 {
    triples(Width::F64, sample).fold(FNV_OFFSET, |hash, (a, b, c)| {
        let r = (func.f)(f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
        fnv1a(hash, &r.to_bits().to_le_bytes())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Whether two paths agree on a triple of bits.
    type Same = dyn Fn((u64, u64, u64)) -> bool + Sync;

    /// The run-time path and the portable `const` twin of each `mul_add` agree
    /// on every edge triple and the first 2^32 random triples, the triples
    /// `crmath-verify random 4294967296` checks against MPFR. The twin is
    /// integer arithmetic, the same on every target, so on a target whose
    /// run-time path is a hardware instruction (x86-64 built with `fma`,
    /// say), this extends that verification to the instruction without MPFR.
    /// Run with `cargo test --release -p crmath-digest -- --ignored`.
    #[test]
    #[ignore = "2^32 triples per function; run in release mode"]
    fn run_time_and_const_mul_add_agree() {
        const COUNT: u64 = 1 << 32;
        const CHUNK: u64 = 1 << 20;
        let threads = crate::threads();
        let f32_same = |(a, b, c): (u64, u64, u64)| {
            let (a, b, c) = (f32_of(a), f32_of(b), f32_of(c));
            crmath::f32::mul_add(a, b, c).to_bits() == crmath::f32::mul_add_const(a, b, c).to_bits()
        };
        let f64_same = |(a, b, c): (u64, u64, u64)| {
            let (a, b, c) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
            crmath::f64::mul_add(a, b, c).to_bits() == crmath::f64::mul_add_const(a, b, c).to_bits()
        };
        let checks: [(Width, &Same); 2] = [(Width::F32, &f32_same), (Width::F64, &f64_same)];
        for (width, same) in checks {
            assert!(ternary_edge_triples(width).all(same), "{width:?} edges");
            let next = AtomicU64::new(0);
            let bad = AtomicU64::new(u64::MAX);
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        loop {
                            let chunk = next.fetch_add(1, Ordering::Relaxed);
                            if chunk >= COUNT / CHUNK {
                                break;
                            }
                            for i in chunk * CHUNK..(chunk + 1) * CHUNK {
                                if !same(ternary_random_triple(width, i)) {
                                    bad.fetch_min(i, Ordering::Relaxed);
                                }
                            }
                        }
                    });
                }
            });
            let bad = bad.load(Ordering::Relaxed);
            assert_eq!(
                bad,
                u64::MAX,
                "{width:?}: first disagreement at random triple {bad}"
            );
        }
    }

    #[test]
    fn edge_values() {
        let f64s = ternary_edge_values(Width::F64);
        assert_eq!(f64s.len(), 40);
        assert_eq!(f64::from_bits(f64s[13]), 2.0_f64.powi(-537));
        assert_eq!(f64::from_bits(f64s[14]), 2.0_f64.powi(512));
        assert_eq!(f64::from_bits(f64s[15]), f64::MAX);
        assert!(f64::from_bits(f64s[19]).is_nan());
        assert_eq!(f64::from_bits(f64s[20 + 8]), -1.0);
        let f32s = ternary_edge_values(Width::F32);
        assert_eq!(f32_of(f32s[10]), 1.5);
        assert_eq!(f32_of(f32s[13]), 2.0_f32.powi(-75));
        assert_eq!(f32_of(f32s[14]), 2.0_f32.powi(64));
        assert_eq!(f32_of(f32s[16]), f32::MAX / 2.0);
        assert_eq!(ternary_edge_triples(Width::F32).count(), 64_000);
        assert_eq!(ternary_sample_edge_triples(Width::F32).count(), 5832);
    }

    /// The random triples reach the hard cases often: products exactly
    /// halfway between two `f64` values with an addend far below them, and
    /// (near-)exact cancellation.
    #[test]
    fn random_kinds() {
        let mut ties = 0;
        let mut cancelled = 0;
        for i in 0..80_000 {
            let (a, b, c) = ternary_random_triple(Width::F64, i);
            let (a, b, c) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
            let product = a * b;
            if !product.is_normal() || !product.is_finite() {
                continue;
            }
            // The rounding error of the product, exactly.
            let error = a.mul_add(b, -product).abs();
            let half_ulp = (f64::from_bits(product.abs().to_bits() + 1) - product.abs()) / 2.0;
            if error == half_ulp && c.abs() < half_ulp {
                ties += 1;
            }
            if a.mul_add(b, c).abs() <= product.abs() * f64::EPSILON {
                cancelled += 1;
            }
        }
        assert!(ties > 4000, "{ties} ties");
        assert!(cancelled > 4000, "{cancelled} cancellations");
    }
}
