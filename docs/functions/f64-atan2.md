# `crmath::f64::atan2` and `atan2_pi`, with `const` twins

The two-argument arctangent of `f64` values: the angle of the point `(x, y)` from the positive `x` axis, in radians in `[-pi, pi]`, and in half-turns in `[-1, 1]` (`atan2(y, x)/pi`, C23's `atan2pi`), each correctly rounded to nearest, ties to even. `atan2` replaces Rust's `f64::atan2`; the standard library has no equivalent of `atan2_pi`.

Source: [`crates/crmath/src/f64/atan2.rs`](../../crates/crmath/src/f64/atan2.rs), built on the cells, table, correction polynomial and fixed-point series of [`atan`](f64-atan.md) in [`atan.rs`](../../crates/crmath/src/f64/atan.rs), and the product by `1/pi` of [`atan_pi`](f64-atan-pi.md).

## Special values

| `y` | `x` | `atan2` | `atan2_pi` |
|---|---|---|---|
| NaN | any | `y`, quieted | `y`, quieted |
| not NaN | NaN | `x`, quieted | `x`, quieted |
| `±0` | `+0` or `x > 0` | `±0` | `±0` |
| `±0` | `-0` or `x < 0` | `±RN(pi)` | `±1` |
| `y != 0` | `±0` | `±RN(pi/2)`, with the sign of `y` | `±1/2` |
| `±inf` | `+inf` | `±RN(pi/4)` | `±1/4` |
| `±inf` | `-inf` | `±RN(3pi/4)` | `±3/4` |
| `±inf` | finite | `±RN(pi/2)` | `±1/2` |
| finite `y != 0` | `+inf` | `±0` | `±0` |
| finite `y != 0` | `-inf` | `±RN(pi)` | `±1` |

Both functions are odd in `y`. They take every special case on one cold branch, tested on the bits: `y` or `x` zero, infinite or NaN.

Where the exponents of `|y|` and `|x|` differ by more than 958 (`GAP_MAX`), so that `r = min(|x|, |y|)/max(|x|, |y|) < 2^-957`: for `|y| > |x|` the result is `±RN(pi/2)` (`±1/2`), as `pi/2 - r` lies within `2^-957` of `pi/2`, `RN(pi/2)` lies `2^-53.86` from `pi/2` and the midpoints beside it `2^-53` from it; for `x < 0` and `|y| < |x|`, `±RN(pi)` (`±1`) likewise; and for `x > 0` the accurate path's result, `±atan(r)` (or `±atan(r)/pi`), tiny and possibly subnormal.

Exact results: `atan2` only at 0 (Lindemann–Weierstrass: `atan` of a nonzero rational is transcendental), and `atan2_pi` at 0, `±1/4`, `±1/2`, `±3/4` and `±1` alone (Niven's theorem for the tangent). So no result is exactly halfway between two `f64` values. The quotient `y/x` can be one, between two subnormal numbers: `3 2^-1074 / 2` lies halfway between the two least subnormals, and `atan2` lies just below it; the accurate path rounds such quotients exactly (below). A normal quotient cannot be a midpoint: `y = m x` with `m`'s odd 54-bit significand `M` would make `y`'s odd significand a multiple of `M`, wider than 53 bits.

## Method

1. **Reduction.** With `u = min(|x|, |y|)` and `v = max(|x|, |y|)`, `theta = atan(u/v)` in `[0, pi/4]`, and the result is `sign(y) (c ± theta)`: `theta` for `x > 0` and `|y| <= |x|`, `pi/2 - theta` for `x > 0` and `|y| > |x|`, `pi - theta` for `x < 0` and `|y| <= |x|`, `pi/2 + theta` for `x < 0` and `|y| > |x|`. For `atan2_pi`, `theta/pi` takes its place and `c` is 0, 1/2 or 1.
2. **Scaling.** Both are multiplied by the power of 2 that puts `v` in `[1, 2)`, by building their bits from the significands and the difference of exponents (subnormal arguments normalized first): exact, and with a difference of at most 958, `u >= 2^-958` stays normal.
3. **`theta` as a double-double**, with `rh = RN(u/v)`:
   - **Small**, `rh < 2^-7`: `u/v = rh + tau` with `u - rh v` exact (the remainder of a correctly rounded division: TwoProduct and Sterbenz's lemma), `tl = (u - rh v) RN(1/v)`, and `theta = rh + (tl - z tl) + corr(rh)`, `z = RN(rh^2)`, with [`atan`](f64-atan.md#method)'s correction `corr(h) ~ h^3 Q*(h^2)`; `tl (1 - z)` stands for `tau/(1 + rh^2)`.
   - **Cells**, `rh >= 2^-7`: the cell of `rh` from `atan`'s table gives the anchor `a`, and `theta = atan(a) + atan(h)` with `h = (u - a v)/(v + a u)`, `|h| <= 2^-6.02`. `a v` by TwoProduct; `u - (a v).hi` is exact (Sterbenz's lemma), and either 0 or at least half an ulp of `(a v).hi`, so FastTwoSum with `-(a v).lo` gives the numerator `n` exactly as a double-double. `a u` by TwoProduct and `v + (a u).hi` by TwoSum, `dl` the two low parts added with one rounding. `th = RN(n.hi/dh)`, its remainder exact, and `tl = ((n.hi - th dh) + n.lo - th dl) RN(1/dh)`. Then `atan`'s sum: `atan(a) + th` by FastTwoSum and every small term, `corr(th)` among them, in the low part.
4. **`atan2_pi`**: `theta` times `1/pi` as a double-double, as in [`atan_pi`](f64-atan-pi.md#method).
5. **Octant**: `c ± theta` by FastTwoSum on the high parts (`c` is the larger: `theta <= pi/4`) and the low parts added to its error; `c` is `pi/2` or `pi` as a double-double, or 1/2 or 1, exact. Then the sign of `y`.
6. **Rounding test** (`f64_if_unambiguous`) on `hi + lo` with the bound `2^-65 |hi|`.
7. Where it fails, about one input in 2^11.5 (2^11.53 for `atan2`, 2^11.43 for `atan2_pi`, over pairs uniform in `[-2, 2]^2`), and for `x > 0`, `|y| < |x|` beyond the gap of 958, the **accurate path** (below).

## Hardware path

The run-time functions on AArch64 use the hardware's fused multiply-add for the low parts of `a v` and `a u`, the remainders, `tl` (`fma(-th, dl, fma(-th, dh, n.hi) + n.lo)` in the cells, `fma(-rh, v, u)` in the small branch), `z tl`, `atan`'s correction polynomial, and `atan_pi`'s product by `1/pi`. Each rounds no more than the portable path's operations it replaces, so the same bound holds. The `const` twins, and the run-time functions on every other target, use the portable path. All are correct roundings wherever the test passes, and each is verified on its own.

## Error analysis

### Fast path

With `u = 2^-53` and `R = atan(u/v)`:

- **Small branch.** `tau`, the quotient's rounding error, is under `u rh`; `tl` lies within `2u (1 + u) |tau| < 2^-105 rh` of it. `atan(rh + tau) = atan(rh) + tau/(1 + rh^2) + O(tau^2)`, and `tl (1 - z)` leaves out `tau (rh^4 - ...)`, under `2^-81 rh`; `z tl` and the difference round by under `2^-106 rh`. `atan(rh) = rh + rh^3 Q*(rh^2)` exactly, so as in `atan`'s small branch the correction's evaluation costs `2^-66.26 rh` and its approximation `2^-69.58 rh` (`z < 2^-14`). The low part `(tl - z tl) + corr`, under `2^-15.58 rh`, rounds by under `2^-68.58 rh`, and the rounding test's margin `u (|lo| + err)` adds as much. In all `2^-65.67 rh`, with `hi = rh`. Below `2^-511` the squares underflow, and the correction with them, which costs under `2^-1073`, under `2^-115 rh` as `rh > 2^-959`.
- **Cells.** `v + a u` is within `2^-105` relative (`dl` rounds once, `|dl| <= 2u dh`). `n.hi - th dh` is exact, under `u |th| dh`; `n.lo` is under `u |n.hi|`; `th dl` under `2u |th| dh`: the second term of `n/d = th + (n.hi - th dh + n.lo - th dl)/dh` is under `4u |th|`, and its five roundings (the two sums, the product `th dl`, `RN(1/dh)` and the last product) cost under `16 u^2 |th|`. With the denominator's `4 u^2 |h|`, `th + tl` lies within `20 u^2 = 2^-101.68 |h|` of `h`, and `th` within `2^-51 |h|`. Relative to `|h|`, as in [`atan`'s analysis](f64-atan.md#fast-path): the correction's evaluation `2^-64.30`; its use of `th` for `h`, `2^-51 * 2^-12.04 = 2^-63.04`; the approximation `2^-67.62`; the sum's last rounding and the margin, `2^-66.62` each; `2^-62.34 |h|` in all. Over the cells `|h| <= 2^-5 R (1 + 2^-50)` (at worst at `rh = 2^-7`, where `u/v` may lie just below the cell, by under `2^-53` relative), and the table's `atan(a)` is within `u^2 R`: `2^-67.34 R`.
- **`atan2_pi`**: the product by `1/pi` adds `2^-103.35` relative ([`atan_pi`'s analysis](f64-atan-pi.md#fast-path)).
- **Octant.** `c ± theta` magnifies `theta`'s error by `theta/|c ± theta|`: under 1 for `pi/2 - theta` (`theta <= pi/4`), under `1/3` for `pi - theta` and `pi/2 + theta`, and likewise for `1/2 - q`, `1 - q` and `1/2 + q` (`q <= 1/4`). The constants `pi/2` and `pi` are within `u^2` relative, 1/2 and 1 exact, the FastTwoSum exact, and the two roundings of the low part, under `2^-51 |hi|`, cost under `2^-103 |hi|`. In these octants `theta`'s own low part is not the result's, so its share of the margin drops out, and the result's margin, `u (|lo| + err)`, is under `2^-104 |hi|`.

The largest bound is the small branch's, `2^-65.67 |hi|`, for `theta` and `theta/pi` taken as they are (`x > 0`, `|y| <= |x|`). The bound `2^-65 |hi|` covers every case, with room for its own computation: a power of 2 times `hi`, exact, or for `hi` below about `2^-958`, a subnormal bound rounded by under `2^-1075`, which the room absorbs.

The unit tests measure each path, for both functions, on 200 000 pairs (uniform over the bit patterns and in `[0, 4)^2`, with quotients next to every cell boundary, to `2^-7`, `2^-5` and 1, and with gaps of 950 to 969) against the accurate path's 382-bit value, with the margin: the largest ratio of error to bound is 0.25.

### Accurate path

In `N`-limb fixed point, `F = 64 N - 2` fractional bits, one unit `2^-F`, first with `N = 2` (126 bits) and, where that cannot decide, `N = 6` (382 bits), from the exact quotient `u/v = X 2^-s`, `X = small/den` in `[1/2, 1)` from the two 53-bit significands (`den` the larger, doubled where the smaller is not smaller) and `s` from the difference of exponents:

- **Below `2^-5`** (`s >= 5`), scaled: `X` from one truncating division, within a unit; `w = X^2 2^-2s` short by under 1.001 units, and `theta 2^s = X S(w)`, with `atan`'s series `S`, lies within the series' bound plus `0.34 + 2` units at the scale `2^-s`. `s` reaches 2098, where `w` is 0.
- **From `2^-5` on**, as in [`atan`'s accurate path](f64-atan.md#accurate-path) up to 1: `u/v = A/B` with `A` the smaller significand and `B = big 2^gap < 2^59` (the gap is at most 5 here), `k = round(16 A/B)` in `1..=16` from an integer division, and `theta = atan(k/16) ± atan(t)` with `t = (16 A - k B)/(16 B + k A)`, an exact ratio of integers below `2^63`, `|t| <= 2^-5`: within the series' bound over 32, plus about 4 units.
- **`atan2_pi`**: `theta` times `1/pi` truncated: an error of `E` units becomes `E/pi + 3`.
- **Octant**: `theta` shifted to the scale 1 (one unit, and the scaled branch's error divided by `2^s >= 32`) and subtracted from or added to `pi/2` or `pi` (within 2 units) or 1/2 or 1 (exact).

In each case the value is within the series' bound plus 6.1 units, as for `atan`, under `atan`'s bound `F/14 + 9` units, which the code uses: 18 units at 126 bits, 36 at 382.

**Tiny quotients.** For `atan2` with `x > 0`, `|y| < |x|` and `u/v < 2^-1021` (`s >= 1021`), the result is `u/v` rounded to the grid of `2^-1074` by one integer division, a tie rounded toward zero. `atan(r)` lies below `r` by under `r^3/3 < 2^-2042 r`. Where `r` is not a midpoint `m` of the grid, it lies at least about `2^-108 r` from one: `|y| - m |x|` is a nonzero multiple of the least of the units of `y` and of `m x`, at least that fraction of `|y|`. So `atan(r)` rounds as `r` does; and where `r` is a midpoint, `atan(r)` lies just below it and rounds toward zero. `atan2_pi`'s tiny results, `atan(r)/pi`, are never midpoints, and go through the fixed-point path, which works on the subnormal grid.

**Decision.** Decided if the value and the value plus and minus the bound round to the same `f64` with no tie, with subnormal results rounded on the subnormal grid. Every value is at least `atan(2^-5)/pi > 2^-6.66` at the scale 1, or at least `1/(2 pi)` at its own scale below `2^-5`, so at 126 bits the bound is under `2^-115.2` relative, and the first level decides every value farther than `2^-62.2` ulp from a midpoint; at 382 bits it is under `2^-370.1` relative, `2^-317.1` ulp. The hardest cases in CORE-MATH's lists, other than the exact subnormal midpoints of `atan2`, lie `2^-152.6` (`atan2`) and `2^-92.7` (`atan2_pi`) ulp from a midpoint, beyond the first level and well within the second. They occur where `u/v` lies within about `2^-106` of a midpoint and `atan(r) - r`, about `r^3/3`, nearly cancels that distance.

## Verification

The functions have 2^128 inputs each, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision, `mpfr_atan2` and `mpfr_atan2pi`), each path on its own.

- Every pair of CORE-MATH's lists of worst cases, 29 270 for `atan2` and 208 004 for `atan2pi`, with exact subnormal midpoints and other subnormal results among them (`crmath-verify worst <atan2.wc> f64::atan2 f64::atan2_const`, and likewise for `atan2_pi`). No mismatch.
- 2^32 pseudo-random pairs for each of the four entry points (`crmath-verify random <count> ...`): `x` uniform over the bit patterns, and `y` uniform too, or with `x`'s exponent plus a gap near 0, from -8 to 8, or from 9 to 1108 in either direction. No mismatch.
- About 3.7 million edge pairs (`crmath-verify edges ...`): every pair of 1932 values, for both signs and every 16th exponent field and those near 0, 1, the largest numbers and `1023 ± 958`, the significands 0, 1, 2, half and the two largest (every special value among them), so the pairs' exponent differences cross every threshold. No mismatch.
- Output digests over the edges, 2^24 random pairs and the 128 hardest listed pairs of each (`goldens/f64-binary-hard.txt`): `goldens/f64-binary.txt`. Each `const` twin has the digest of its run-time function.
- `const` evaluation of `atan2_const` and `atan2_pi_const` on 8192 sampled pairs, a quarter of them with tiny or huge quotients, matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values; MPFR's results (from mpmath) in all four quadrants at `|y| = |x|`, on both sides of `2^-7`, `2^-5` and the gap of 958, at the extremes, at subnormal results and quotients halfway between two subnormal numbers, and at one of CORE-MATH's worst cases, for both functions, both entry points, the accurate path and the fixed-point values at both precisions; 10 000 quotients exactly halfway between two subnormal numbers, and next to them; that the fast path's error, on each path and for both functions, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value, also at pairs with `v` just below 2 and `u/v` at a cell's lower edge, where the numerator `u - a v` needs a low part; that the rounding test's bound scales with the value; that the 126-bit value lies within its bound of the 382-bit one, in every branch and octant and at every gap; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
