# `crmath::f64::tan`, with `const` twin

The tangent of an `f64` angle in radians, correctly rounded to nearest, ties to even. It replaces Rust's `f64::tan`.

Source: [`crates/crmath/src/f64/tan.rs`](../../crates/crmath/src/f64/tan.rs), which shares the reduction, tables and polynomials of [`sin` and `cos`](f64-sin-cos.md) ([`trig.rs`](../../crates/crmath/src/f64/trig.rs)).

## Special values

| `x` | `tan` |
|---|---|
| NaN | `x`, quieted |
| `±inf` | NaN, `0x7ff8_0000_0000_0000` (domain error) |
| `±0` | `x` |
| `\|x\| < 2^-27` | `x` |

The last row: `tan(x) - x` is positive and under `|x|^3/3 (1 + x^2) < 2^-55.58 |x|` for `|x| < 2^-27`, while the midpoint between `x` and its neighbour away from zero lies more than `2^-54 |x|` away.

`tan` is odd and exact only at `x = 0` (Lindemann–Weierstrass, as for the sine). No result overflows or is subnormal: no `f64` lies closer to a multiple of `pi/2` than `2^-60.89` (J.-M. Muller, *Elementary Functions*, chapter 11), so `|sin(x)|` and `|cos(x)|` are both at least `2^-60.89` for `|x| >= 2^-27`, and `|tan(x)|` lies between `2^-60.89` and `2^60.89`.

## Method

1. **Reduction**, as for `sin` and `cos`: `|x| = k pi/512 + r` with `|r| <= (pi/1024)(1 + 2^-20)`, Cody–Waite below `2^20` and Payne–Hanek above, `r = rh + rl` within `E = k 2^-112.99` (`2^-134.77` above `2^20`).
2. **Sine and cosine** of the reduced angle (the sine negated for negative `x`) from the table of `sin(pi i/512)` and the polynomials, sharing one evaluation of `sin(r)` and `cos(r)`: the same values that `sin` and `cos` round, `s` and `c`, as unnormalized pairs `hi + lo`. Each is normalized by FastTwoSum, exactly.
3. **Quotient.** `th = RN(s.hi/c.hi)` and, alongside it, `inv = RN(1/c.hi)`. `s/c = th + (s - th c)/c`, and `s.hi - th c.hi` is exact: it is the remainder of a correctly rounded division, so representable, and is computed by TwoProduct and Sterbenz's lemma (one fused multiply-add on the hardware path). The correction `((s.hi - th c.hi) + s.lo - th c.lo) inv` is `tl`. Computing `1/c.hi` beside `th` rather than dividing by `c.hi` after it takes a division off the chain.
4. **Rounding test** (`f64_if_unambiguous`) on `th + tl` with the bound `2^-65 |th| + E' (1 + th^2)`, `E'` the reduction's stated bound (`k 2^-112` or `2^-134`).
5. Where it fails, about one input in 2^11.4 for `x` in `[-10, 10)`, the **accurate path** (below).

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add in the polynomials and sums, as `sin` and `cos` do, and in the quotient: `s.hi - th c.hi` in one instruction, and `fma(-th, c.lo, rem + s.lo)`. The `const` twin, and the run-time function on every other target, uses the portable path. Both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`, `t = tan` of the angle the reduction computed (`k pi/512 + rh + rl`), and `S`, `C` its sine and cosine:

- **Sine and cosine.** The analysis of `sin` and `cos` bounds each of `s` and `c` within `2^-66.11` relative of `S` and `C`, before their rounding test's margin, on either path.
- **Quotient.** `s/c` is within `(2^-66.11 + 2^-66.11)(1 + 2^-65)` relative of `S/C`, below `2^-65.11`. The computed quotient: `rem + s.lo` rounds once (`2 u^2 |s|`), `th c.lo` once (`u^2 |s|`) and the difference once (`3 u^2 |s|`), or with one fused multiply-add for both (`5 u^2 |s|` in all); divided by `|c|`, at most `6 u^2 |t|`. The numerator is below `3 u |s|`, so `inv`, the product and using `c.hi` for `c` cost `3 u` of `3 u |t|`, `9 u^2 |t|`. In all `th + tl` is within `16 u^2 |s/c| = 2^-102 |s/c|` of `s/c`.
- **Rounding test margin.** `2^-53 (|tl| + err)`, with `|tl| <= 3 u |t|` (`th` is within `u` of `s.hi/c.hi`, which is within `2 u` of `s/c`): below `2^-104.4 |t|`, and `2^-53` of the reduction's term.

So `th + tl` is within `2^-65.11 (1 + 2^-36) |t|` of `t` with the margin, covered by `2^-65 |th|` with about 8% to spare for `|th|` against `|t|` and the roundings in forming the bound.

- **Reduction.** The computed angle is within `E <= 2^-85.64` of `x`'s (below `2^20`, `k < 2^27.35`; above, `2^-134.77`), and the tangent's derivative is `1 + tan^2`. Between the two angles `|cos|` stays within a factor `1 - 2^-24.75` of `|cos(x)| >= 2^-60.89`, so the tangent moves by under `E (1 + t^2)(1 + 2^-23.7)`. The bound's `E'` is at least `1.7 E` (`2^-112` per unit of `k` against `2^-112.99`, `2^-134` against `2^-134.77`), which covers that factor, `th^2` for `t^2`, and the bound's roundings.

The largest measured error, against the accurate path's value in 382-bit fixed point, is 0.17 of the bound, over 200 000 inputs on each path (random, below `pi/1024`, next to multiples of `pi/512` and of `pi/2`, next to `2^20`, and large).

### Accurate path

In `N`-limb fixed point, `F = 64 N - 2` fractional bits, one unit `2^-F`, with `N = 2` (126 bits) and, where that cannot decide, `N = 6` (382 bits). Every operation rounds toward zero, by under one unit.

1. **Reduction and anchors**, as for `sin` and `cos`: `|x| = (n + f) pi/32` modulo `2 pi`, the quadrant `Q = n >> 4`, `j = n mod 16`, and `phi = (j + f) pi/32` in `[0, pi/2)`. `tan(|x|)` is `tan(phi)` for even `Q` and `-1/tan(phi)` for odd `Q`, negated once more for negative `x`.
2. With `t = f pi/32` and the anchors `S_j = sin(pi j/32)`, `sin(phi) = S_j cos(t) + S_(16 - j) sin(t)` and `cos(phi) = S_(16 - j) cos(t) - S_j sin(t)`, from one evaluation of the Taylor series of `sin(t)` and `cos(t)`. The cosine's difference has the same terms as a sum, so the error analysis of `sin` and `cos` bounds both values within `0.40 F + 9` units, under `E = F/2 + 24`. Both are at least `2^-60.89`, far above `E` units at either precision.
3. **Scaling.** The numerator (`sin(phi)` for even `Q`, `cos(phi)` for odd `Q`) and the denominator are each shifted left by `s` bits, at most 60, into `[1/2, 1)` (or right by one bit, where a value reached 1, truncating under one unit), within `e = E 2^max(s, 0)` units.
4. **Division** by binary long division, truncating once: `q = num/den` lies in `[1/2, 2)`, and moves from the exact quotient by under `(e_num + q e_den)/den + 1 <= 2 e_num + 4.01 e_den + 1` units, as `den >= 1/2`. The bound is `2 e_num + 5 e_den + 2` units, and the tangent is `±q 2^(s_den - s_num)`.
5. **Decision.** Decided if `q` and `q` minus and plus the bound, scaled, round to the same `f64` with no tie.

At 126 bits, for `|tan(x)|` between `1/2` and 2 (both shifts at most 1), the bound is `14 E + 2` units, under `2^-114.7` relative, so the first level decides every value farther than about `2^-61.7` ulp from a midpoint; near a zero or a pole the shifts make it coarser, and the second level decides. The hardest case in CORE-MATH's list lies `2^-79.5` ulp from a midpoint, at `x` near `2^-22`, where the numerator's shift is about 22 bits. At 382 bits the bound is under `2^-309` relative, for any shifts (at most 60).

## Verification

The function has 2^64 inputs, so no exhaustive run covers it. The runs below check it against MPFR (`crmath-verify`, 53-bit precision), each path on its own.

- Every input of CORE-MATH's list of worst cases for `tan`, 1 098 260 (`crmath-verify worst <tan.wc> f64::tan f64::tan_const`), and of its lists for `sin`, `cos` and `sincos`, 1 975 927, 1 107 744 and 81 551 more inputs, many of them near a zero or a pole. No mismatch.
- 81 241 inputs nearest to multiples `k pi/2` and `k pi/512`, and their neighbours, for 40 random `k` in every third binade up to `2^1020`, and the input nearest a multiple of `pi/2` of all. No mismatch.
- 2^32 pseudo-random inputs for `tan` and `tan_const` (`crmath-verify random <count> ...`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`). No mismatch.
- Output digests over the edges, 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `tan_const` has the digest of `tan`.
- `const` evaluation of `tan_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values and the threshold at `2^-27`; MPFR's results at 1, `RN(pi)`, `RN(pi/2)`, `10^22`, `f64::MAX`, the `f64` nearest a multiple of `pi/2`, and either side of `2^20`, for both entry points and for the accurate path at both precisions; that the fast path's error, on each path, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; that the 126-bit quotient lies within its bound of the 382-bit one, near the zeros and poles too; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
