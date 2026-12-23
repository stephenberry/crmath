# `crmath::f64::atan`, with `const` twin

The arctangent of an `f64`, in radians in `[-pi/2, pi/2]`, correctly rounded to nearest, ties to even. It replaces Rust's `f64::atan`.

Source: [`crates/crmath/src/f64/atan.rs`](../../crates/crmath/src/f64/atan.rs), with the series of the accurate path in [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs).

## Special values

| `x` | `atan` |
|---|---|
| NaN | `x`, quieted |
| `±inf` | `±RN(pi/2)` |
| `±0` | `x` |
| `\|x\| < 2^-27` | `x` |
| `\|x\| >= 2^53` | `±RN(pi/2)` |

The fourth row: `x - atan(x)` is positive and under `|x|^3/3 < 2^-55.58 |x|`, while the midpoint between `x` and its neighbour toward zero lies at least `2^-54 |x|` away. The last: `pi/2 - atan(|x|)` is under `1/|x| <= 2^-53`, `RN(pi/2)` lies `2^-53.86` below `pi/2`, and the midpoints on either side of it lie `2^-53` from it, so every value in `(pi/2 - 2^-53, pi/2)` rounds to it. (It does from about `2^52.37` on; the general path covers the rest.)

`atan` is odd and exact only at `x = 0` (Lindemann–Weierstrass: `tan` of a nonzero algebraic number is transcendental). No result is subnormal.

## Method

1. **Branches**, on `|x|`:
   - **Cells**, `2^-7 <= |x| < 2^9`: the anchor `a` is `|x|` with its exponent and four leading fraction bits kept and the fifth set, the centre of the cell of `|x|`, one of 256. `atan(|x|) = atan(a) + atan(h)` with `h = (|x| - a)/(1 + |x| a)`, and `atan(a)` from a table as a double-double. Over every cell, `|h| <= 2^-6.022`.
   - **Small**, `2^-27 <= |x| < 2^-7`: `h = |x|`.
   - **Large**, `2^9 <= |x| < 2^53`: `atan(|x|) = pi/2 - atan(h)` with `h = 1/|x| <= 2^-9`, and `pi/2` as a double-double.
2. **`h` as a double-double `th + tl`**, in the cells: `n = |x| - a` is exact (one binade, at most `2^-5 a` apart). `|x| a` by TwoProduct, `1 + |x| a = dh + dl` by TwoSum, the two low parts added with one rounding. `th = RN(n/dh)` and, alongside it, `inv = RN(1/dh)`; `n - th dh` is exact, the remainder of a correctly rounded division (TwoProduct and Sterbenz's lemma), and `tl = (n - th dh - th dl) inv`. In the large branch, `th = RN(1/|x|)`, `1 - th |x|` likewise exact, and `tl = (1 - th |x|) th`.
3. **Polynomial.** `atan(h) = h + h^3 Q*(h^2)`, and `Q(z) = q0 + q1 z + q2 z^2 + q3 z^3` approximates `Q*` on `[0, 2^-12]` within `2^-55.58` (Sollya's `fpminimax` and `supnorm`), evaluated at `th` as `corr = (th z) ((q0 + q1 z) + (q2 + q3 z) z^2)`, `z = th^2`.
4. **Sum.** `atan(a) = bh + bl` and `th` by FastTwoSum (`|bh| >= |th|`), and every small term in the low part: `hi = s.hi`, `lo = ((bl + tl) + s.lo) + corr`; in the small branch `hi = |x|`, `lo = corr`. The sign of `x` is applied to both.
5. **Rounding test** (`f64_if_unambiguous`) on `hi + lo` with the bound `2^-65 |hi|`.
6. Where it fails, about one input in 2^11.4 (in every branch), the **accurate path** (below).

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add for `|x| a` and its low part, the remainder `n - th dh` and `tl` (`fma(-th, dl, fma(-th, dh, n))`), `1 - th |x|`, and the polynomial (`fma(fma(q3, z, q2), z^2, fma(q1, z, q0))`). Each rounds no more than the portable path's operations it replaces, so the same bound holds. The `const` twin, and the run-time function on every other target, uses the portable path. Both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53` and `R = atan(|x|)`:

- **Correction.** `z = RN(th^2)` and `th z` each round once. In `Q`, `q0 + q1 z` rounds once at about `|Q| >= 0.333` (the rounding of `q1 z` is under `2^-69` absolute), the terms in `z^2` are below `2^-26`, and the final sum rounds once: within `2 u (1 + 2^-10)` of `Q(z)`, and `Q(z)` within `2^-12 u` of `Q(th^2)`. With the last product, `corr` lies within `5 u (1 + 2^-9) = 2^-50.68` of `th^3 Q(th^2)`, relative.
- **Small branch.** `h = |x|` exactly, `z < 2^-14` and `|corr| < 2^-15.58 |x|`: the evaluation costs `2^-66.26 |x|`, the approximation `2^-55.58 z |x| < 2^-69.58 |x|`, and the rounding test's margin `2^-53 (|lo| + err)` adds `2^-68.58 |x|`. In all `2^-65.88 |x|`, and `|x| = hi`.
- **Cells.** `1 + |x| a` is within `2^-105` relative (`dl` rounds once, and `|dl| <= 2 u dh`), so `n/d = th + (n - th dh - th dl)/dh` to within `4 u^2 |h|`, and `tl` computes the second term (under `3 u |th|`) within `4.1 u` of it: `th + tl` lies within `2^-101.5 |h|` of `h`, and `|tl| <= 1.5 u |th|`, so `th` within `2^-51.4 |h|`. Over the cells `|h| <= 2^-6.022`, so `z <= 2^-12.04`, `|corr| <= 2^-13.62 |h|`, and the terms are, relative to `|h|`:
  - the correction's evaluation, `2^-50.68 * 2^-13.62 = 2^-64.30`;
  - its use of `th` for `h`, whose derivative `h^2/(1 + h^2)` is under `2^-12.04`: `2^-51.4 * 2^-12.04 = 2^-63.44`;
  - the approximation, `2^-55.58 * 2^-12.04 = 2^-67.62`;
  - the sum's last rounding and the rounding test's margin, each `u |corr| = 2^-66.62`, the other roundings of the low part below `2^-104 R`;

  `2^-62.57 |h|` in all. Over the cells, `|h| <= 2^-5.00006 R` (at worst at `|x| = 2^-7`), and the table's `atan(a)` is within `u^2 R`: `2^-67.57 R`, and `|hi| >= R (1 - 2^-18)`.
- **Large branch.** `th + tl` is within `2^-104 |h|` of `h = 1/|x|`, `|tl| <= u |th|`, and `z <= 2^-18`: the same terms give `2^-69.06 |h|`, and `|h| <= 2^-9.64 R`: `2^-78.7 R`.

The bound `2^-65 |hi|` covers all three with room for its own computation (exact: a power of 2 times `hi`). The small branch's bound holds below `2^-27` too, where `atan` does not use it and [`atan_pi`](f64-atan-pi.md) does, down to `2^-960`: the correction only shrinks, and its underflow costs under `2^-115 |x|`.

The largest measured errors, against the accurate path's value in 382-bit fixed point, without the margin, are `2^-67.19` (small branch), `2^-69.94` (cells) and `2^-80.31` (large branch), relative. The unit tests measure each path on 200 000 inputs (random over the bit patterns and in `[0, 4)`, next to cell boundaries and the branches' thresholds, and large), with the margin: the largest ratio of error to bound is under 0.6.

### Accurate path

In `N`-limb fixed point, `F = 64 N - 2` fractional bits, one unit `2^-F`, first with `N = 2` (126 bits) and, where that cannot decide, `N = 6` (382 bits). Every operation rounds toward zero, by under one unit. With `|x| = A 2^-s`, `A` the 53-bit significand:

- **The series** `S(w) = sum_n (-1)^n w^n/(2n + 1)` for `0 <= w <= 2^-10 (1 + 2^-20)`, so that `atan(t) = t S(t^2)`, lies within `0.067 F + 1.7` units of its exact value: the powers fall short by under 1.001 units each, the terms by under 1.34, with alternating signs; at most `F/10` terms are nonzero, `F/20 + 1` of each parity, and the omitted tail is under 0.34 units. An error of `d` units in `w` adds under `d/3`. The code uses `F/14 + 2`.
- **Below `2^-5`**, scaled: `|x| = X 2^-s'` with `X = A 2^-53` in `[1/2, 1)` exact and `s' >= 5` (up to 1073 for the subnormal inputs of [`atan_pi`](f64-atan-pi.md), which shares this path; `w` is then 0). `w = X^2 2^-2s'` is short by under 1.001 units, and `atan(|x|) 2^s' = X S(w)` lies within the series' bound plus `0.34 + 1` units at the scale `2^-s'`.
- **Up to 1**: `k = round(16 |x|)`, ties up, from the integer `floor(32 |x|)`, in `1..=16`, and `atan(|x|) = atan(k/16) + atan(t)` with `t = (16 |x| - k)/(16 + k |x|) = (16 A - k 2^s)/(16 2^s + k A)`, a ratio of integers below `2^62` (`s <= 57`), `|t| <= 2^-5`, in one truncating division. `t S(t^2)` is within `1 + 1/32 (S's error + 0.36) + 1` units, `atan(k/16)` from the table of 17 within 2 units, and the sum or the difference is exact and positive (`atan(1/16) > 2^-4`).
- **Above 1**: `k = round(16/|x|)` from `RN(16/|x|)`, so `|16/|x| - k| <= 1/2 + 2^-49`, and `atan(|x|) = pi/2 - atan(k/16) - atan(t)` with `t = (16 2^s - k A)/(16 A + k 2^s)`, `|t| <= 2^-5 (1 + 2^-48)`; for `|x| > 32`, `k = 0` and `t = 1/|x|`. `pi/2` costs 2 units more.

In each branch the value is within the series' bound plus 6.1 units, under the bound `F/14 + 9` units the code uses: 18 units at 126 bits, 36 at 382.

**Decision.** Decided if the value and the value plus and minus the bound round to the same `f64` with no tie. Every value is at least `atan(2^-5) > 2^-5.002`, or at least `1/2` at its scale below `2^-5`, so at 126 bits the bound is under `2^-116.8` relative, and the first level decides every value farther than `2^-63.8` ulp from a midpoint; at 382 bits it is under `2^-371.8`. The hardest case in CORE-MATH's list lies `2^-64.2` ulp from a midpoint, beyond the first level, which the second decides.

## Verification

The function has 2^64 inputs, so no exhaustive run covers it. The runs below check it against MPFR (`crmath-verify`, 53-bit precision, `mpfr_atan`), each path on its own.

- Every input of CORE-MATH's list of worst cases for `atan`, 83 878 (`crmath-verify worst <atan.wc> f64::atan f64::atan_const`). No mismatch.
- 2^32 pseudo-random inputs for `atan` and `atan_const` (`crmath-verify random <count> ...`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `atan_const` has the digest of `atan`.
- `const` evaluation of `atan_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values and the thresholds at `2^-27` and `2^53`; MPFR's results on both sides of every threshold and branch (`2^-27`, `2^-7`, `2^-5`, 1, `2^9`, `2^53`), at `1.25 * 2^52`, below the threshold of `RN(pi/2)`, and at three of CORE-MATH's worst cases, for both entry points and for the accurate path at both precisions; that every anchor lies at the centre of its cell and the table's `atan(a)` within `2^-105` of the accurate path's value; that the fast path's error, on each path, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; that the accurate path's rational argument is exact and within `2^-5 (1 + 2^-48)`; that the series at 126 bits lies within its bound of the 382-bit one, with `w` at the top of its range; that the 126-bit value lies within its bound of the 382-bit one; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
