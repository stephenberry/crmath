//! Elementary functions in fixed point (see [`fixed`](super::fixed)), for
//! the accurate paths: the series of `e^g`, `atanh`, `atan` and `asin`, `2^f`
//! for a fraction `f`, and the square root. Each operation rounds toward
//! zero, so every value but the square root's is at most the exact value,
//! and each function states how far below it can be (the square root, how
//! far on either side), in units of `2^-F` (`F = 64 N - 2`).

use super::fixed;
use super::fixed_tables::{EXP_ANCHOR_FIX, LN2_FIX};
use super::sqrt::sqrt_f64;

/// `e^g = sum_n g^n/n!` for `0 <= g < 1/16`, at most `0.55 F + 2.4` units
/// below the exact value.
///
/// Proof. Each term `T_n = floor(floor(T_(n-1) g) / n)` truncates twice, so
/// its deficit `d_n` against `g^n/n!` satisfies
/// `d_n < d_(n-1) g / n + 2 <= d_(n-1)/16 + 2`, hence `d_n < 2.2` units. The
/// loop stops at the first zero term, whose exact value is then under 2.2
/// units, and since each term is under 1/16 of the one before, the omitted
/// tail is under 2.4 units. The terms are below `2^-4n`, so at most `F/4` are
/// nonzero, and the sum is short by under `2.2 F/4 + 2.4` units. The
/// additions are exact.
pub(crate) const fn exp_series<const N: usize>(g: &[u64; N]) -> [u64; N] {
    let mut sum = fixed::one::<N>();
    let mut term = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        term = fixed::div_small(&fixed::mul(&term, g), n);
        if fixed::is_zero(&term) {
            break;
        }
        sum = fixed::add(&sum, &term);
        n = n.wrapping_add(1);
    }
    sum
}

/// `S(w) = sum_n w^n/(2n + 1)` for `0 <= w <= 2^-12`, so that
/// `atanh(s) = s S(s^2)`; at most `0.112 F + 0.4` units below the exact
/// value.
///
/// Proof. The powers `P_n = floor(P_(n-1) w)` fall short of `w^n` by under
/// `1 + 2^-12` units each, and each term `floor(P_n / (2n + 1))` by under
/// `(1 + 2^-12)/3 + 1 < 1.34` units. The loop stops at the first zero power,
/// whose exact value is then under `1 + 2^-12` units, so the omitted tail is
/// under 0.4 units. The powers are below `2^-12n`, so at most `F/12` terms
/// are nonzero: under `1.34 F/12 + 0.4` units in all. The additions are
/// exact.
pub(crate) const fn atanh_series<const N: usize>(w: &[u64; N]) -> [u64; N] {
    let mut sum = fixed::one::<N>();
    let mut power = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        power = fixed::mul(&power, w);
        if fixed::is_zero(&power) {
            break;
        }
        let term = fixed::div_small(&power, n.wrapping_mul(2).wrapping_add(1));
        sum = fixed::add(&sum, &term);
        n = n.wrapping_add(1);
    }
    sum
}

/// `S(w) = sum_n (-1)^n w^n/(2n + 1)` for `0 <= w <= 2^-10 (1 + 2^-20)`, so
/// that `atan(t) = t S(t^2)`; within [`atan_series_err`] units of the exact
/// value, above or below. `S` changes by under a third of a unit per unit of
/// change in `w`, so an error of `d` units in `w` adds under `d/3`.
///
/// Proof. The powers `P_n = floor(P_(n-1) w)` fall short of `w^n` by under
/// `1/(1 - w) < 1.001` units each, and each term `floor(P_n / (2n + 1))` by
/// under `1.001/3 + 1 < 1.34` units. Terms of even `n` are added and terms of
/// odd `n` subtracted, so each pushes the sum one way. The loop stops at the
/// first zero power, whose exact value is then under 1.001 units, so the
/// omitted tail, alternating and decreasing, is under 0.34 units. The powers
/// are below `2^-9.99 n`, so at most `F/10` terms are nonzero, at most
/// `F/20 + 1` of each parity: under `1.34 (F/20 + 1) + 0.34 < 0.067 F + 1.7`
/// units either way. The additions are exact, and the subtractions too, as
/// the sum stays above `1 - w/3`.
pub(crate) const fn atan_series<const N: usize>(w: &[u64; N]) -> [u64; N] {
    let mut sum = fixed::one::<N>();
    let mut power = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        power = fixed::mul(&power, w);
        if fixed::is_zero(&power) {
            break;
        }
        let term = fixed::div_small(&power, n.wrapping_mul(2).wrapping_add(1));
        sum = if n % 2 == 1 {
            fixed::sub(&sum, &term)
        } else {
            fixed::add(&sum, &term)
        };
        n = n.wrapping_add(1);
    }
    sum
}

/// The bound of [`atan_series`]'s error, in units: `F/14 + 2`, above the
/// `0.067 F + 1.7` of its analysis.
pub(crate) const fn atan_series_err<const N: usize>() -> u64 {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let f = fixed::frac_bits::<N>() as u64;
    (f / 14).wrapping_add(2)
}

/// `S(w) = sum_n a_n w^n/(2n + 1)` with `a_n = (2n)!/(4^n n!^2)`, for
/// `0 <= w <= 1/400`, so that `asin(v) = v S(v^2)`; at most
/// [`asin_series_err`] units below the exact value. `S` changes by under 0.17
/// units per unit of change in `w`, so an error of `d` units in `w` adds
/// under `0.17 d`.
///
/// Proof. The scaled powers `P_n = a_n w^n`, from
/// `P_n = floor(floor(P_(n-1) w) (2n - 1)/(2n))` (the product by `2n - 1`
/// is exact), fall short by `d_n < d_(n-1) w + 2`, so by under
/// `2/(1 - w) < 2.005` units, and each term `floor(P_n/(2n + 1))` by under
/// `2.005/3 + 1 < 1.67`. A computed power is at most the exact one, and
/// `P_n <= 400^-n < 2^-8.64 n`, so at most `F/8.64` are nonzero; the loop
/// stops at the first zero one, whose exact value is then under 2.005 units,
/// and the omitted tail, each term under `w` times the one before, is under
/// `2.005/3/(1 - w) < 0.68` units. In all under `1.67 F/8.64 + 0.68`, that
/// is `0.194 F + 0.68`, units below. The additions are exact.
pub(crate) const fn asin_series<const N: usize>(w: &[u64; N]) -> [u64; N] {
    let mut sum = fixed::one::<N>();
    let mut power = fixed::one::<N>();
    let mut n: u32 = 1;
    loop {
        let (scaled, _) = fixed::mul_small(
            &fixed::mul(&power, w),
            n.wrapping_mul(2).wrapping_sub(1) as u64,
        );
        power = fixed::div_small(&scaled, n.wrapping_mul(2));
        if fixed::is_zero(&power) {
            break;
        }
        let term = fixed::div_small(&power, n.wrapping_mul(2).wrapping_add(1));
        sum = fixed::add(&sum, &term);
        n = n.wrapping_add(1);
    }
    sum
}

/// The bound of [`asin_series`]'s deficit, in units: `F/5 + 1`, above the
/// `0.194 F + 0.68` of its analysis.
pub(crate) const fn asin_series_err<const N: usize>() -> u64 {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let f = fixed::frac_bits::<N>() as u64;
    (f / 5).wrapping_add(1)
}

/// `sqrt(m)` for `1/4 <= m < 1`, in `[1/2, 1)`, within [`SQRT_ERR`] units,
/// above or below.
///
/// Newton's iteration for `y = 1/sqrt(m)`, `y <- y (3 - m y^2)/2`, needs no
/// division: from `y = (1 + e)/sqrt(m)` it gives
/// `(1 - 3 e^2/2 - e^3/2)/sqrt(m)`. The start, `1/sqrt` of `m`'s top limb in
/// binary64, is within `2^-51.6` relative (the conversion, the square root
/// and the division each round once, `2^-53`, and the square root halves the
/// first), and each step at least doubles the bits to `2b - 1`, so steps run
/// until the bits exceed `F + 8`: two at 126 bits, three at 382, and the
/// iteration's own error ends far below a unit. In each step, with
/// `y <= 2 (1 + 2^-50)`, `m y` falls short by under 1 unit, `m y^2` by under
/// `y + 1 < 3`, `(3 - m y^2)/2` lies within 1.5 above and 1 below, and the
/// new `y` within `1.5 y + 1 < 4.01` units. The last product `m y` adds
/// `4.01 m + 1 < 5.01`.
pub(crate) const fn sqrt<const N: usize>(m: &[u64; N]) -> [u64; N] {
    let top = N.wrapping_sub(1);
    // The top limb holds m 2^62; as a binary64 value, within 2^-53 relative.
    #[allow(clippy::cast_precision_loss, reason = "rounded once, as analysed")]
    let approx = m[top] as f64 * (1.0 / 4_611_686_018_427_387_904.0);
    let y0 = 1.0 / sqrt_f64(approx);
    // y0 in (1, 2] has at most 53 significant bits: y0 2^52 is an integer.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "y0 2^52 is an integer in (2^52, 2^53]"
    )]
    let start = (y0 * 4_503_599_627_370_496.0) as u64;
    let mut low = [0; N];
    low[0] = start;
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 52")]
    let mut y = fixed::shl(&low, (fixed::frac_bits::<N>() as u32).wrapping_sub(52));
    let mut three = [0; N];
    three[top] = 3 << 62;
    let mut bits: i32 = 51;
    while bits < fixed::frac_bits::<N>().wrapping_add(8) {
        let my = fixed::mul(m, &y);
        let half_step = fixed::shr(&fixed::sub(&three, &fixed::mul(&my, &y)), 1);
        y = fixed::mul(&y, &half_step);
        bits = bits.wrapping_mul(2).wrapping_sub(1);
    }
    fixed::mul(m, &y)
}

/// The bound of [`sqrt`]'s error, in units: 6, above the `5.01` of its
/// analysis.
pub(crate) const SQRT_ERR: u64 = 6;

/// `2^f` for `0 <= f < 1`, in `[1, 2)`, at most [`exp2_frac_err`] units below
/// the exact value.
///
/// `2^f = e^(f ln 2) = e^(j/16) e^g` with `j = floor(16 f ln 2)` (at most 11)
/// and `0 <= g < 1/16`, from the anchors `e^(j/16)` and [`exp_series`].
pub(crate) const fn exp2_frac<const N: usize>(f: &[u64; N]) -> [u64; N] {
    let top = N.wrapping_sub(1);
    let h = fixed::mul(f, &fixed::truncate::<N>(&LN2_FIX));
    // h < ln 2 < 1: bit 62 of the top limb is the units bit, so bits 58..62
    // are the sixteenths.
    let j = ((h[top] >> 58) & 15) as usize;
    let mut g = h;
    g[top] &= (1 << 58) - 1;
    fixed::mul(&fixed::truncate::<N>(&EXP_ANCHOR_FIX[j]), &exp_series(&g))
}

/// The bound of [`exp2_frac`]'s deficit, in units: `5F/4 + 16`.
///
/// Proof. `ln 2` truncated to `N` limbs is short by under 2 units, so
/// `h = floor(f ln2')` falls short of `f ln 2` by under 3, which costs
/// `e^(j/16) (e^(3u) - 1) e^g < 6.6` units at most (`e^(11/16) < 2`,
/// `e^g < 1.07`). [`exp_series`] is short by under `0.55 F + 2.4` units,
/// times `e^(j/16) < 2`; the anchor by under 2 units, times `e^g`; and the
/// last product truncates by under 1. In all, under `1.1 F + 15` units.
pub(crate) const fn exp2_frac_err<const N: usize>() -> u64 {
    #[allow(clippy::cast_sign_loss, reason = "F = 64 N - 2 > 0")]
    let f = fixed::frac_bits::<N>() as u64;
    f.wrapping_add(f / 4).wrapping_add(16)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    use super::*;

    /// `|a - b|` in units, saturated beyond the lowest limb.
    fn diff<const N: usize>(a: &[u64; N], b: &[u64; N]) -> u64 {
        let d = if fixed::less(a, b) {
            fixed::sub(b, a)
        } else {
            fixed::sub(a, b)
        };
        if d[1..].iter().any(|&l| l != 0) {
            u64::MAX
        } else {
            d[0]
        }
    }

    /// `exp2_frac` at 2 limbs is within its bound below the 6-limb value,
    /// whose error is far below a 2-limb unit, across `[0, 1)` and at both
    /// ends.
    #[test]
    fn exp2_frac_within_its_bound() {
        let step = if cfg!(miri) { 1 << 56 } else { 1 << 47 };
        let mut low: u64 = 0;
        for top in (0..1_u64 << 62).step_by(step) {
            low = low.wrapping_add(0x5555_5555_5555_5555);
            let f2 = [low, top];
            let wide = exp2_frac::<6>(&[0, 0, 0, 0, low, top]);
            let wide2 = [wide[4], wide[5]];
            let narrow = exp2_frac::<2>(&f2);
            // wide2 is within a unit below 2^f, and narrow at most 2^f.
            assert!(
                !fixed::less(&fixed::add_units(&wide2, 1), &narrow),
                "{f2:x?}"
            );
            assert!(diff(&narrow, &wide2) <= exp2_frac_err::<2>() + 1, "{f2:x?}");
        }
        // 2^0 = 1 exactly, and 2^(1 - 2^-126) just below 2.
        assert!(diff(&exp2_frac::<2>(&[0, 0]), &fixed::one()) <= exp2_frac_err::<2>());
        let below_two = exp2_frac::<2>(&[u64::MAX, (1 << 62) - 1]);
        let two = fixed::add(&fixed::one::<2>(), &fixed::one());
        assert!(diff(&below_two, &two) <= exp2_frac_err::<2>());
    }

    /// `atan_series` at 2 limbs lies within its bound of the 6-limb value,
    /// whose own error is far below a 2-limb unit, for `w` up to the top of
    /// its range, with every low bit set and at random; and the largest
    /// error seen exceeds 2 units, so the bound is not idle.
    #[test]
    fn atan_series_within_its_bound() {
        let top = (1_u64 << 52) + (1 << 32);
        let mut worst = 0;
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let count = if cfg!(miri) { 64 } else { 100_000 };
        for i in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (low, high) = match i % 3 {
                0 => (u64::MAX, top - i),
                1 => (seed, seed % top),
                _ => (seed | 0xffff_0000_0000_0000, top - (seed % 1024)),
            };
            let wide = atan_series::<6>(&[0, 0, 0, 0, low, high]);
            let narrow = atan_series::<2>(&[low, high]);
            let d = diff(&narrow, &[wide[4], wide[5]]);
            assert!(d < atan_series_err::<2>(), "{low:x} {high:x}: {d}");
            worst = worst.max(d);
        }
        assert!(cfg!(miri) || worst > 2, "{worst}");
    }

    /// `asin_series` at 2 limbs lies within its bound below the 6-limb
    /// value, whose own error is far below a 2-limb unit, for `w` up to the
    /// top of its range and at random; and the largest deficit seen exceeds
    /// a third of the bound, so the bound is not idle.
    #[test]
    fn asin_series_within_its_bound() {
        // 1/400 in the top limb, 2^62/400.
        let top = (1_u64 << 62) / 400;
        let mut worst = 0;
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let count = if cfg!(miri) { 64 } else { 100_000 };
        for i in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (low, high) = match i % 3 {
                0 => (u64::MAX, top - i),
                1 => (seed, seed % top),
                _ => (seed | 0xffff_0000_0000_0000, top - (seed % 1024)),
            };
            let wide = asin_series::<6>(&[0, 0, 0, 0, low, high]);
            let wide2 = [wide[4], wide[5]];
            let narrow = asin_series::<2>(&[low, high]);
            assert!(
                !fixed::less(&fixed::add_units(&wide2, 1), &narrow),
                "{low:x} {high:x}"
            );
            let d = diff(&narrow, &wide2);
            assert!(d < asin_series_err::<2>(), "{low:x} {high:x}: {d}");
            worst = worst.max(d);
        }
        assert!(cfg!(miri) || 3 * worst > asin_series_err::<2>(), "{worst}");
    }

    /// `sqrt` at 2 and 6 limbs: its square lies within the bound's effect of
    /// `m`, `(sqrt(m) + d)^2 = m + 2 d sqrt(m) + d^2`, across `[1/4, 1)`,
    /// at both ends, with every low bit set and at random; and the 2-limb
    /// value lies within its bound of the 6-limb one.
    #[test]
    fn sqrt_within_its_bound() {
        let quarter = 1_u64 << 60;
        let one = 1_u64 << 62;
        let mut seed: u64 = 0x0f1e_2d3c_4b5a_6978;
        let count = if cfg!(miri) { 32 } else { 50_000 };
        for i in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (low, high) = match i % 4 {
                0 => (seed, quarter + seed % (one - quarter)),
                1 => (u64::MAX, one - 1 - i % 1024),
                2 => (i, quarter + i % 1024),
                _ => (
                    seed | 0xffff_ffff_0000_0000,
                    quarter + (seed >> 4) % (one - quarter),
                ),
            };
            let m2 = [low, high];
            let m6 = [0, 0, 0, 0, low, high];
            let c2 = sqrt::<2>(&m2);
            let c6 = sqrt::<6>(&m6);
            // c6^2 within 2 * 6 + 1 units of m at 382 bits.
            let sq6 = fixed::mul(&c6, &c6);
            assert!(diff(&sq6, &m6) <= 2 * SQRT_ERR + 2, "{m2:x?}");
            let d = diff(&c2, &[c6[4], c6[5]]);
            assert!(d <= SQRT_ERR, "{m2:x?}: {d}");
        }
    }
}
