//! Unsigned fixed-point arithmetic in integers, for accurate paths that need
//! more precision than double-double.
//!
//! A value `a: [u64; N]` is the integer `a[0] + a[1] 2^64 + ...` (limbs least
//! significant first, as numbers, not bytes) scaled by `2^-F`, with
//! `F = 64 N - 2` fractional bits: values lie in `[0, 4)`. One unit is
//! `2^-F`. `N` is at most [`MAX_LIMBS`].
//!
//! Every operation rounds toward zero, so each result is at most one unit
//! below the exact value, as each function states. Only integer arithmetic is
//! used, so the results are the same on every target and in `const`
//! evaluation.

/// The largest number of limbs: 384 bits, 382 of them fractional.
pub(crate) const MAX_LIMBS: usize = 6;

/// The number of fractional bits of an `N`-limb value, `64 N - 2`.
pub(crate) const fn frac_bits<const N: usize>() -> i32 {
    const { assert!(N >= 1 && N <= MAX_LIMBS) };
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "N <= 6"
    )]
    let n = N as i32;
    n.wrapping_mul(64).wrapping_sub(2)
}

/// 1, exactly.
pub(crate) const fn one<const N: usize>() -> [u64; N] {
    let mut out = [0; N];
    out[N.wrapping_sub(1)] = 1 << 62;
    out
}

/// 1/2, exactly.
pub(crate) const fn half<const N: usize>() -> [u64; N] {
    let mut out = [0; N];
    out[N.wrapping_sub(1)] = 1 << 61;
    out
}

/// A [`MAX_LIMBS`]-limb constant truncated to `N` limbs: its top `N` limbs,
/// at most one unit below it.
pub(crate) const fn truncate<const N: usize>(c: &[u64; MAX_LIMBS]) -> [u64; N] {
    let mut out = [0; N];
    let skip = MAX_LIMBS.wrapping_sub(N);
    let mut i = 0;
    while i < N {
        out[i] = c[skip.wrapping_add(i)];
        i = i.wrapping_add(1);
    }
    out
}

/// Whether `a` is zero.
pub(crate) const fn is_zero<const N: usize>(a: &[u64; N]) -> bool {
    let mut i = 0;
    while i < N {
        if a[i] != 0 {
            return false;
        }
        i = i.wrapping_add(1);
    }
    true
}

/// `a + b`, exact when the sum is below 4.
pub(crate) const fn add<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut out = [0; N];
    let mut carry = false;
    let mut i = 0;
    while i < N {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(carry as u64);
        out[i] = s;
        carry = c1 | c2;
        i = i.wrapping_add(1);
    }
    out
}

/// `a - b`, exact when `a >= b`.
pub(crate) const fn sub<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut out = [0; N];
    let mut borrow = false;
    let mut i = 0;
    while i < N {
        let (d, b1) = a[i].overflowing_sub(b[i]);
        let (d, b2) = d.overflowing_sub(borrow as u64);
        out[i] = d;
        borrow = b1 | b2;
        i = i.wrapping_add(1);
    }
    out
}

/// `a + d` units, exact when the sum is below 4.
pub(crate) const fn add_units<const N: usize>(a: &[u64; N], d: u64) -> [u64; N] {
    let mut b = [0; N];
    b[0] = d;
    add(a, &b)
}

/// `a - d` units, or 0 if `a` is smaller.
pub(crate) const fn sub_units<const N: usize>(a: &[u64; N], d: u64) -> [u64; N] {
    let mut b = [0; N];
    b[0] = d;
    if less(a, &b) { [0; N] } else { sub(a, &b) }
}

/// Whether `a < b`.
pub(crate) const fn less<const N: usize>(a: &[u64; N], b: &[u64; N]) -> bool {
    let mut i = N;
    while i > 0 {
        i = i.wrapping_sub(1);
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// `a * b`, at most one unit below the exact product when it is below 4.
pub(crate) const fn mul<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    // The full product, 2N limbs, in a scratch array of the largest size.
    let mut p = [0_u64; 2 * MAX_LIMBS];
    let mut i = 0;
    while i < N {
        let mut carry: u64 = 0;
        let mut j = 0;
        while j < N {
            let k = i.wrapping_add(j);
            // At most (2^64 - 1)^2 + 2 (2^64 - 1) = 2^128 - 1: no overflow.
            let t = (a[i] as u128)
                .wrapping_mul(b[j] as u128)
                .wrapping_add(p[k] as u128)
                .wrapping_add(carry as u128);
            #[allow(clippy::cast_possible_truncation, reason = "the low limb")]
            let low = t as u64;
            p[k] = low;
            carry = (t >> 64) as u64;
            j = j.wrapping_add(1);
        }
        p[i.wrapping_add(N)] = carry;
        i = i.wrapping_add(1);
    }
    // The product has 2F fractional bits; keep the top ones: limbs N - 1 to
    // 2N - 1, shifted right by 62.
    let mut out = [0; N];
    let base = N.wrapping_sub(1);
    let mut i = 0;
    while i < N {
        let lo = p[base.wrapping_add(i)];
        let hi = p[base.wrapping_add(i).wrapping_add(1)];
        out[i] = (lo >> 62) | (hi << 2);
        i = i.wrapping_add(1);
    }
    out
}

/// `(n / d, n % d)` for `d >= 1`. Every caller passes a positive `d`; a zero
/// would give `(0, 0)` rather than a panic.
pub(crate) const fn div_rem(n: u128, d: u128) -> (u128, u128) {
    match (n.checked_div(d), n.checked_rem(d)) {
        (Some(q), Some(r)) => (q, r),
        _ => (0, 0),
    }
}

/// `a / d` for an integer `d >= 1`, at most one unit below the exact
/// quotient. A divisor below 2^32 lets the division run on 32-bit halves of
/// the limbs with 64-bit hardware division, rather than through the far
/// slower 128-bit division routine.
pub(crate) const fn div_small<const N: usize>(a: &[u64; N], d: u32) -> [u64; N] {
    let d = d as u64;
    let mut out = [0; N];
    // The remainder is below d < 2^32, so each partial dividend fits in 64 bits.
    let mut rem: u64 = 0;
    let mut i = N;
    while i > 0 {
        i = i.wrapping_sub(1);
        let hi = (rem << 32) | (a[i] >> 32);
        let (q_hi, r) = div_rem_u64(hi, d);
        let lo = (r << 32) | (a[i] & 0xffff_ffff);
        let (q_lo, r) = div_rem_u64(lo, d);
        // q_hi, q_lo < 2^32, as each partial dividend is below d 2^32.
        out[i] = (q_hi << 32) | q_lo;
        rem = r;
    }
    out
}

/// `n / d` and `n % d`, or `(0, 0)` for `d = 0`.
pub(crate) const fn div_rem_u64(n: u64, d: u64) -> (u64, u64) {
    match (n.checked_div(d), n.checked_rem(d)) {
        (Some(q), Some(r)) => (q, r),
        _ => (0, 0),
    }
}

/// `num / den` for integers with `den >= 1` and `num < 4 den`, at most one
/// unit below the exact quotient.
pub(crate) const fn ratio<const N: usize>(num: u64, den: u64) -> [u64; N] {
    let den = den as u128;
    let (int, mut rem) = div_rem(num as u128, den);
    #[allow(clippy::cast_possible_truncation, reason = "num < 4 den, so int < 4")]
    let int = int as u64;
    // The fraction to 64 N bits, then shifted down two to make room for the
    // integer part.
    let mut frac = [0; N];
    let mut i = N;
    while i > 0 {
        i = i.wrapping_sub(1);
        let (q, r) = div_rem(rem << 64, den);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "rem < den, so the quotient < 2^64"
        )]
        let q = q as u64;
        frac[i] = q;
        rem = r;
    }
    let mut out = shr(&frac, 2);
    let top = N.wrapping_sub(1);
    out[top] |= int << 62;
    out
}

/// `a / b` for nonzero `b` and `a < 4 b`, at most one unit below the exact
/// quotient, by binary long division.
///
/// With `A` and `B` the integers behind `a` and `b`, the result is
/// `floor(A 2^F / B)`: its integer part `floor(A / B) < 4` by repeated
/// subtraction, then one fraction bit per step, doubling the remainder
/// `R < B` and subtracting `B` where `2R >= B`. `2R` can exceed `N` limbs by
/// one bit; it is then above `B`, and the subtraction modulo `2^(64 N)`
/// gives `2R - B < B`, the true remainder. [`ratio`] is far faster where the
/// operands fit in one limb.
pub(crate) const fn div<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut rem = *a;
    let mut int: u64 = 0;
    // At most three subtractions, as a < 4 b; the bound keeps a zero b from
    // looping.
    while int < 3 && !less(&rem, b) {
        rem = sub(&rem, b);
        int = int.wrapping_add(1);
    }
    let top = N.wrapping_sub(1);
    let mut out = [0; N];
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let mut bit = frac_bits::<N>() as usize;
    while bit > 0 {
        bit = bit.wrapping_sub(1);
        let carry = rem[top] >> 63;
        rem = shl(&rem, 1);
        if carry != 0 || !less(&rem, b) {
            rem = sub(&rem, b);
            out[bit / 64] |= 1 << (bit % 64);
        }
    }
    out[top] |= int << 62;
    out
}

/// `a / 2^s`, at most one unit below the exact value (0 once `s` reaches
/// `64 N`).
pub(crate) const fn shr<const N: usize>(a: &[u64; N], s: u32) -> [u64; N] {
    let mut out = [0; N];
    let limbs = (s / 64) as usize;
    let bits = s % 64;
    let mut i = 0;
    while i < N {
        let src = i.wrapping_add(limbs);
        if src < N {
            let lo = a[src] >> bits;
            let next = src.wrapping_add(1);
            let hi = if bits == 0 || next >= N {
                0
            } else {
                a[next] << (64_u32.wrapping_sub(bits))
            };
            out[i] = lo | hi;
        }
        i = i.wrapping_add(1);
    }
    out
}

/// `a * 2^s` with the bits shifted past the top limb dropped, exact when
/// none are set (0 once `s` reaches `64 N`).
pub(crate) const fn shl<const N: usize>(a: &[u64; N], s: u32) -> [u64; N] {
    let mut out = [0; N];
    let limbs = (s / 64) as usize;
    let bits = s % 64;
    let mut i = limbs;
    while i < N {
        let src = i.wrapping_sub(limbs);
        let hi = a[src] << bits;
        let lo = if bits == 0 || src == 0 {
            0
        } else {
            a[src.wrapping_sub(1)] >> (64_u32.wrapping_sub(bits))
        };
        out[i] = hi | lo;
        i = i.wrapping_add(1);
    }
    out
}

/// `a * m` for an integer `m`, exactly, as the `N` low limbs of the product
/// and the limb above them: the product's value is
/// `(carry 2^(64 N) + limbs) 2^-F`.
pub(crate) const fn mul_small<const N: usize>(a: &[u64; N], m: u64) -> ([u64; N], u64) {
    let mut out = [0; N];
    let mut carry: u64 = 0;
    let mut i = 0;
    while i < N {
        // At most (2^64 - 1)^2 + (2^64 - 1) < 2^128: no overflow.
        let t = (a[i] as u128)
            .wrapping_mul(m as u128)
            .wrapping_add(carry as u128);
        #[allow(clippy::cast_possible_truncation, reason = "the low limb")]
        let low = t as u64;
        out[i] = low;
        carry = (t >> 64) as u64;
        i = i.wrapping_add(1);
    }
    (out, carry)
}

/// Bit `pos` of `a` (0 is the least significant), 0 outside the limbs.
const fn bit<const N: usize>(a: &[u64; N], pos: i64) -> u64 {
    if pos < 0 {
        return 0;
    }
    #[allow(clippy::cast_sign_loss, reason = "pos >= 0")]
    let pos = pos as u64;
    let limb = (pos / 64) as usize;
    if limb >= N {
        return 0;
    }
    (a[limb] >> (pos % 64)) & 1
}

/// Whether any bit of `a` below position `pos` is set.
const fn any_below<const N: usize>(a: &[u64; N], pos: i64) -> bool {
    if pos <= 0 {
        return false;
    }
    #[allow(clippy::cast_sign_loss, reason = "pos > 0")]
    let pos = pos as u64;
    let full = (pos / 64) as usize;
    let mut i = 0;
    while i < N && i < full {
        if a[i] != 0 {
            return true;
        }
        i = i.wrapping_add(1);
    }
    if full < N {
        let rest = pos % 64;
        if rest > 0 && a[full] << (64_u64.wrapping_sub(rest)) != 0 {
            return true;
        }
    }
    false
}

/// The position of the highest set bit of `a`, or `None` if `a` is 0.
pub(crate) const fn highest_bit<const N: usize>(a: &[u64; N]) -> Option<i64> {
    let mut i = N;
    while i > 0 {
        i = i.wrapping_sub(1);
        if a[i] != 0 {
            let below = 63_i64.wrapping_sub(a[i].leading_zeros() as i64);
            return Some((i as i64).wrapping_mul(64).wrapping_add(below));
        }
    }
    None
}

/// The `f32` bits nearest the value `a 2^exp`, ties to even, with subnormal
/// results rounded on the subnormal grid; and whether that value is exactly
/// halfway between two `f32` values. Values from `2^128` up give infinity.
pub(crate) const fn round_f32<const N: usize>(a: &[u64; N], exp: i32) -> (u32, bool) {
    let (bits, tie) = round_binary(a, exp, &BINARY32);
    #[allow(clippy::cast_possible_truncation, reason = "binary32 bits")]
    let bits = bits as u32;
    (bits, tie)
}

/// The `f64` bits nearest the value `a 2^exp`, ties to even, with subnormal
/// results rounded on the subnormal grid; and whether that value is exactly
/// halfway between two `f64` values. Values from `2^1024` up give infinity.
pub(crate) const fn round_f64<const N: usize>(a: &[u64; N], exp: i32) -> (u64, bool) {
    round_binary(a, exp, &BINARY64)
}

/// An IEEE binary interchange format, for [`round_binary`].
struct Format {
    /// Significand bits, the implicit one included.
    precision: i64,
    /// The exponent of the least normal number.
    emin: i64,
    /// The exponent of the largest finite numbers.
    emax: i64,
}

const BINARY32: Format = Format {
    precision: 24,
    emin: -126,
    emax: 127,
};

const BINARY64: Format = Format {
    precision: 53,
    emin: -1022,
    emax: 1023,
};

/// The bits of the number of format `fmt` nearest the value `a 2^exp` (the
/// integer `a` times `2^(exp - F)`), ties to even, with subnormal results
/// rounded on the subnormal grid; and whether that value is exactly halfway
/// between two numbers of the format. Values from `2^(emax + 1)` up give
/// infinity.
const fn round_binary<const N: usize>(a: &[u64; N], exp: i32, fmt: &Format) -> (u64, bool) {
    let Some(h) = highest_bit(a) else {
        return (0, false);
    };
    let p = fmt.precision;
    #[allow(clippy::cast_sign_loss, reason = "the format's exponent range")]
    let infinity = (fmt.emax.wrapping_mul(2).wrapping_add(1) as u64) << p.wrapping_sub(1);
    // Bit i of `a` has weight 2^(i + shift).
    let shift = (exp as i64).wrapping_sub(frac_bits::<N>() as i64);
    let e = h.wrapping_add(shift);
    if e > fmt.emax {
        return (infinity, false);
    }
    // The lowest kept bit: `p` significant bits, or the subnormal grid's place
    // 2^(emin - p + 1).
    let lsb = if e >= fmt.emin {
        h.wrapping_sub(p.wrapping_sub(1))
    } else {
        fmt.emin.wrapping_sub(p.wrapping_sub(1)).wrapping_sub(shift)
    };
    // The bits of `a` from `lsb` to `h`, at most `p <= 53` of them; none if
    // the value is below half the least subnormal. Bits below position 0 are
    // zero, and then all of `a` lies in its lowest limb (`h < p`).
    #[allow(clippy::cast_sign_loss, reason = "lsb >= 0 or -lsb > 0 where used")]
    let m = if lsb > h {
        0
    } else if lsb >= 0 {
        shr(a, lsb as u32)[0]
    } else {
        a[0] << (lsb.wrapping_neg() as u32)
    };
    let round = bit(a, lsb.wrapping_sub(1)) != 0;
    let sticky = any_below(a, lsb.wrapping_sub(1));
    let bits = if e >= fmt.emin {
        // m has p bits; adding it to the biased exponent minus one sets the
        // exponent field and the significand at once.
        #[allow(clippy::cast_sign_loss, reason = "emin <= e <= emax")]
        let biased = (e.wrapping_add(fmt.emax).wrapping_sub(1)) as u64;
        (biased << p.wrapping_sub(1)).wrapping_add(m)
    } else {
        m
    };
    let up = round && (sticky || m & 1 != 0);
    (bits.wrapping_add(up as u64), round && !sticky)
}

/// `x 2^-exp` in `N`-limb fixed point, exactly, for finite `x >= 0` whose
/// bits all lie at or above `2^(exp - F)` and whose value `x 2^-exp` is below
/// 4: the inverse of [`round_f64`] on the values it returns. For tests that
/// measure a binary64 computation against a fixed-point one.
///
/// # Panics
///
/// If `x` has bits below `2^(exp - F)`.
#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
pub(crate) fn from_f64<const N: usize>(x: f64, exp: i32) -> [u64; N] {
    let bits = x.to_bits();
    let field = (bits >> 52) & 0x7ff;
    let frac = bits & ((1 << 52) - 1);
    // x = m 2^q with the integer m.
    let (m, q) = if field == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), field as i32 - 1075)
    };
    let mut limbs = [0; N];
    limbs[0] = m;
    let shift = q - exp + frac_bits::<N>();
    if shift >= 0 {
        shl(&limbs, shift as u32)
    } else {
        let down = (-shift) as u32;
        assert!(down < 64 && m & ((1 << down) - 1) == 0, "{x:e} 2^{exp}");
        shr(&limbs, down)
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;
    use crate::common::exact_pow2;

    /// `|a - b|` in units, saturated to `u64::MAX` beyond the lowest limb.
    fn diff<const N: usize>(a: &[u64; N], b: &[u64; N]) -> u64 {
        let d = if less(a, b) { sub(b, a) } else { sub(a, b) };
        if d[1..].iter().any(|&l| l != 0) {
            u64::MAX
        } else {
            d[0]
        }
    }

    extern crate std;
    use std::vec;
    use std::vec::Vec;

    /// `a * b` for integers given as limbs, least significant first.
    fn wide_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0_u64; a.len() + b.len()];
        for (i, &x) in a.iter().enumerate() {
            let mut carry = 0_u128;
            for (j, &y) in b.iter().enumerate() {
                let t = u128::from(x) * u128::from(y) + u128::from(out[i + j]) + carry;
                out[i + j] = t as u64;
                carry = t >> 64;
            }
            out[i + b.len()] = carry as u64;
        }
        out
    }

    /// `a 2^s` for an integer given as limbs.
    fn wide_shl(a: &[u64], s: usize) -> Vec<u64> {
        let mut out = vec![0_u64; a.len() + s / 64 + 1];
        for (i, &x) in a.iter().enumerate() {
            let k = i + s / 64;
            out[k] |= x << (s % 64);
            if !s.is_multiple_of(64) {
                out[k + 1] |= x >> (64 - s % 64);
            }
        }
        out
    }

    /// Compares integers given as limbs of any lengths.
    fn wide_cmp(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
        let len = a.len().max(b.len());
        for i in (0..len).rev() {
            let (x, y) = (
                a.get(i).copied().unwrap_or(0),
                b.get(i).copied().unwrap_or(0),
            );
            if x != y {
                return x.cmp(&y);
            }
        }
        core::cmp::Ordering::Equal
    }

    /// [`div`] matches [`ratio`] where the operands fit in a limb, at any
    /// common scaling, and its definition `q B <= A 2^F < (q + 1) B` on
    /// random multi-limb operands, quotients from 0 to almost 4 included.
    #[test]
    fn long_division() {
        fn check<const N: usize>(count: u64) {
            let mut seed = 0x1357_9bdf_2468_ace0_u64;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let f = frac_bits::<N>() as usize;
            for i in 0..count {
                // Small operands, against ratio.
                let den = next() >> (1 + i % 60) | 1;
                let num = (next() % 4).wrapping_mul(den).wrapping_add(next() % den);
                let (num, den) = if num / den < 4 && num >= den / 4 {
                    (num, den)
                } else {
                    (den / 2, den)
                };
                let mut a = [0; N];
                a[0] = num;
                let mut b = [0; N];
                b[0] = den;
                assert_eq!(div(&a, &b), ratio::<N>(num, den), "{num} / {den}");
                let up = (i % 64) as u32;
                if (num | den).leading_zeros() >= up {
                    assert_eq!(
                        div(&shl(&a, up), &shl(&b, up)),
                        ratio::<N>(num, den),
                        "{num} / {den}"
                    );
                }
                // Random operands of every size.
                let mut b = [0; N];
                for limb in &mut b {
                    *limb = next();
                }
                b[N - 1] >>= (i % 64) as u32;
                b[0] |= 1;
                let mut a = [0; N];
                for limb in &mut a {
                    *limb = next();
                }
                // a = (b times a fraction below 4), as a < 4 b requires.
                let a = mul(&b, &shr(&a, (i % 3) as u32));
                let q = div(&a, &b);
                let lhs = wide_mul(&q, &b);
                let rhs = wide_shl(&a, f);
                assert_ne!(
                    wide_cmp(&lhs, &rhs),
                    core::cmp::Ordering::Greater,
                    "{a:x?} / {b:x?}"
                );
                let next_q = wide_mul(&add_units(&q, 1), &b);
                if q != [u64::MAX; N] {
                    assert_eq!(
                        wide_cmp(&rhs, &next_q),
                        core::cmp::Ordering::Less,
                        "{a:x?} / {b:x?}"
                    );
                }
            }
        }
        let count = if cfg!(miri) { 20 } else { 20_000 };
        check::<1>(count);
        check::<2>(count);
        check::<6>(count / 10);
    }

    #[test]
    fn ratio_and_division() {
        fn check<const N: usize>() {
            let third = ratio::<N>(1, 3);
            assert!(diff(&mul(&third, &ratio(3, 1)), &one()) <= 4);
            assert_eq!(div_small(&ratio::<N>(3, 1), 3), one());
            assert_eq!(ratio::<N>(1, 2), half());
            assert_eq!(
                ratio::<N>(7, 2),
                add(&add(&one(), &one()), &add(&one(), &half()))
            );
            assert!(diff(&div_small(&one::<N>(), 3), &third) <= 1);
        }
        check::<1>();
        check::<2>();
        check::<6>();
    }

    #[test]
    fn small_division_matches_wide_division() {
        // Schoolbook long division with 128-bit steps, the reference.
        fn wide<const N: usize>(a: &[u64; N], d: u32) -> [u64; N] {
            let d = u128::from(d);
            let mut out = [0; N];
            let mut rem: u128 = 0;
            for i in (0..N).rev() {
                let n = (rem << 64) | u128::from(a[i]);
                out[i] = u64::try_from(n / d).unwrap();
                rem = n % d;
            }
            out
        }
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let count = if cfg!(miri) { 50 } else { 100_000 };
        for i in 0..count {
            let a: [u64; 6] = core::array::from_fn(|_| next());
            let d = match i % 4 {
                0 => u32::try_from(next() % 200).unwrap() + 1,
                1 => u32::MAX - u32::try_from(next() % 3).unwrap(),
                _ => u32::try_from(next() >> 32).unwrap().max(1),
            };
            assert_eq!(div_small(&a, d), wide(&a, d), "{a:x?} / {d}");
            let a3 = truncate::<3>(&a);
            assert_eq!(div_small(&a3, d), wide(&a3, d), "{a3:x?} / {d}");
        }
        assert_eq!(
            div_small(&[u64::MAX; 6], u32::MAX),
            wide(&[u64::MAX; 6], u32::MAX)
        );
        assert_eq!(div_small(&[u64::MAX; 2], 1), [u64::MAX; 2]);
    }

    #[test]
    fn left_shifts_and_small_products() {
        let a: [u64; 3] = [
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0x0000_ffff_0000_ffff,
        ];
        for s in [0, 1, 13, 63, 64, 65, 100, 127, 128, 150] {
            // Shifting left then right restores every bit that stayed inside.
            let back = shr(&shl(&a, s), s);
            let kept = shr(&shl(&[u64::MAX; 3], s), s);
            for i in 0..3 {
                assert_eq!(back[i], a[i] & kept[i], "s = {s}");
            }
        }
        assert_eq!(shl(&a, 192), [0; 3]);
        let (p, carry) = mul_small(&a, 1_000_003);
        // Check against u128 arithmetic limb by limb.
        let mut c: u128 = 0;
        for i in 0..3 {
            let t = u128::from(a[i]) * 1_000_003 + c;
            assert_eq!(p[i], t as u64);
            c = t >> 64;
        }
        assert_eq!(u128::from(carry), c);
    }

    #[test]
    fn bit_queries() {
        let a: [u64; 3] = [1 | 1 << 63, 0, 1 << 5];
        assert_eq!(bit(&a, 0), 1);
        assert_eq!(bit(&a, 1), 0);
        assert_eq!(bit(&a, 63), 1);
        assert_eq!(bit(&a, 133), 1);
        assert_eq!(bit(&a, -1), 0);
        assert_eq!(bit(&a, 192), 0);
        // Whether any bit below a position is set, at every position, against
        // the bit-by-bit definition.
        for a in [a, [0, 1 << 7, 0], [0, 0, 1], [0; 3], [u64::MAX; 3]] {
            for pos in -2..=300 {
                let want = (0..pos).any(|p| bit(&a, p) != 0);
                assert_eq!(any_below(&a, pos), want, "{a:x?} below {pos}");
            }
        }
    }

    #[test]
    fn shifts() {
        let a = [u64::MAX; 3];
        assert_eq!(shr(&a, 0), a);
        assert_eq!(shr(&a, 64), [u64::MAX, u64::MAX, 0]);
        assert_eq!(shr(&a, 70), [u64::MAX, u64::MAX >> 6, 0]);
        assert_eq!(shr(&a, 192), [0; 3]);
        assert_eq!(shr(&a, 1000), [0; 3]);
    }

    #[test]
    fn rounding_matches_f64() {
        // Values exactly representable in f64 round the same way as the
        // f64-to-f32 conversion, which is correctly rounded.
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        for _ in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // A 53-bit significand in [1, 2) placed anywhere from 2^-170 to 2^0.
            let sig = (seed >> 11) | (1 << 52);
            let e = -((seed % 171) as i32);
            let x = sig as f64 * exact_pow2(e - 52);
            // As a 3-limb value: sig at the top, scaled by exp.
            let mut a = [0_u64; 3];
            a[2] = sig << 10; // bit 62 (weight 1) = sig's top bit: the value sig 2^-52, in [1, 2)
            let (bits, tie) = round_f32(&a, e);
            assert_eq!(bits, (x as f32).to_bits(), "{x:e}");
            let tail = sig & ((1 << 29) - 1);
            let is_tie = if x >= f64::from(f32::MIN_POSITIVE) {
                tail == 1 << 28
            } else {
                false
            };
            if x >= f64::from(f32::MIN_POSITIVE) {
                assert_eq!(tie, is_tie, "{x:e}");
            }
        }
    }

    #[test]
    fn f64_rounding_matches_integer_conversion() {
        // A 64-bit integer converted to f64 is correctly rounded, so the
        // integer placed in the limbs at any scale must round the same way,
        // in the normal range and, scaled down, on the subnormal grid.
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in 0..if cfg!(miri) { 2_000 } else { 20_000 } {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let n = match i % 4 {
                0 => seed,
                1 => seed >> (seed % 60),
                // Halfway and near-halfway patterns.
                2 => (seed | (1 << 63)) & !((1 << 10) - 1) | (1 << 10),
                _ => (seed | (1 << 63)) & !((1 << 11) - 1) | (1 << 10),
            };
            if n == 0 {
                continue;
            }
            // n in the middle limb of a 3-limb value, scaled by 2^(exp - F)
            // with F = 190, is n 2^(64 + exp - 190); in the lowest limb, where
            // a small n has fewer bits than a binary64 significand,
            // n 2^(exp - 190).
            for (a, offset) in [([0, n, 0], 126), ([n, 0, 0], 190)] {
                for exp in [126, 0, -500, -1000, -1040, -1100, -1137] {
                    let (bits, _) = round_f64(&a, exp);
                    let scale = exp - offset;
                    let want = scaled_nearest(n, scale);
                    assert_eq!(bits, want.to_bits(), "{n:#x} 2^{scale}");
                }
            }
        }
        assert_eq!(round_f64(&one::<2>(), 0), (1.0_f64.to_bits(), false));
        assert_eq!(
            round_f64(&one::<2>(), 1024),
            (f64::INFINITY.to_bits(), false)
        );
        assert_eq!(round_f64(&one::<2>(), -1075), (0, true));
        assert_eq!(round_f64(&add(&one::<2>(), &half()), -1074), (2, true));
        assert_eq!(
            round_f64(&sub_units(&one::<2>(), 1), -1022),
            (0x0010_0000_0000_0000, false)
        );
        assert_eq!(
            round_f64(&sub_units(&one::<2>(), 1), 1024),
            (f64::INFINITY.to_bits(), false)
        );
    }

    /// `n 2^scale` correctly rounded to binary64, subnormals included, from
    /// the correctly rounded conversion `n as f64` and exact scaling where
    /// the result is normal, and by integer rounding on the subnormal grid.
    fn scaled_nearest(n: u64, scale: i32) -> f64 {
        let lead = 63 - n.leading_zeros() as i32;
        if lead + scale >= -1022 {
            let x = n as f64;
            // Scale in two exact steps (each factor a normal power of two).
            let half = scale / 2;
            x * exact_pow2(half) * exact_pow2(scale - half)
        } else {
            // Units of 2^-1074: n 2^(scale + 1074), rounded to an integer.
            let down = -(scale + 1074);
            if down >= 64 {
                return 0.0;
            }
            let (q, r) = if down <= 0 {
                (n << -down, 0)
            } else {
                (n >> down, n & ((1 << down) - 1))
            };
            let half = if down > 0 { 1_u64 << (down - 1) } else { 0 };
            let q = if down > 0 && (r > half || (r == half && q & 1 == 1)) {
                q + 1
            } else {
                q
            };
            f64::from_bits(q)
        }
    }

    #[test]
    fn rounding_edges() {
        // Exactly halfway between the two smallest subnormals' neighbours:
        // 2^-150 rounds to 0 (even), 3 2^-150 to 2 2^-149.
        let one3 = one::<3>();
        assert_eq!(round_f32(&one3, -150), (0, true));
        assert_eq!(round_f32(&add(&one3, &half()), -149), (2, true));
        assert_eq!(round_f32(&one3, 0), (0x3f80_0000, false));
        assert_eq!(round_f32(&[0_u64; 3], 0), (0, false));
        assert_eq!(round_f32(&one3, 128), (0x7f80_0000, false));
        // Just under 2^-126 with all bits set rounds up to it.
        let below = sub_units(&one3, 1);
        assert_eq!(round_f32(&below, -126), (0x0080_0000, false));
    }
}
