# `crmath::f32::atan2` and `atan2_pi`, with `const` twins

The two-argument arctangent: the angle of the point `(x, y)` from the positive `x` axis, in radians in `[-pi, pi]`, and in half-turns in `[-1, 1]` (`atan2(y, x)/pi`, IEEE 754's `atan2Pi`), each correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/atan2.rs`](../../crates/crmath/src/f32/atan2.rs), with the fixed-point arithmetic in [`crates/crmath/src/common/fixed.rs`](../../crates/crmath/src/common/fixed.rs). It shares its anchor table and fast-path polynomial with [`atan`](f32-atan.md). Tables: [`tools/gen/sollya/invtrigf.sollya`](../../tools/gen/sollya/invtrigf.sollya).

## Special values

| `y` | `x` | `atan2` | `atan2_pi` |
|---|---|---|---|
| NaN | any | `y`, quieted | `y`, quieted |
| not NaN | NaN | `x`, quieted | `x`, quieted |
| `±0` | `+0` or `x > 0` | `±0` | `±0` |
| `±0` | `-0` or `x < 0` | `±pi`, rounded | `±1` |
| `y != 0` | `±0` | `±pi/2`, rounded, with the sign of `y` | `±1/2` |
| `±inf` | `+inf` | `±pi/4`, rounded | `±1/4` |
| `±inf` | `-inf` | `±3pi/4`, rounded | `±3/4` |
| `±inf` | finite | `±pi/2`, rounded | `±1/2` |
| finite `y != 0` | `+inf` | `±0` | `±0` |
| finite `y != 0` | `-inf` | `±pi`, rounded | `±1` |

Both functions are odd in `y`. They take every special case on one cold branch, tested on the bits: `y` or `x` zero, infinite or NaN.

Exact results: `atan2` only at 0, since `atan` of a nonzero rational is transcendental (Lindemann–Weierstrass). `atan2_pi` is exact at 0, `±1/4`, `±1/2`, `±3/4` and `±1`, where `y` or `x` is 0 or infinite or `|y| = |x|`, and nowhere else: `atan(r)/pi` is rational only for `r` in `{0, ±1}` (Niven's theorem for the tangent). So no result is exactly halfway between two `f32` values. The ratio `y/x` can be one: `3 2^-149 / 2 = 1.5 2^-149` lies halfway between the two least subnormals, and `atan2` lies just below it. Those cases take the accurate path's second level (below).

## Method

1. **Reduction.** With `u = min(|x|, |y|)` and `v = max(|x|, |y|)`, `theta = atan(u/v)` in `[0, pi/4]`, and the result is `sign(y) (c0 ± theta)`: `theta` for `|y| <= |x|` and `x > 0`, `pi - theta` for `|y| <= |x|` and `x < 0`, and `pi/2 ∓ theta` for `|y| > |x|`. For `atan2_pi`, `c0` is 0, 1/2 or 1 and `theta` is scaled by `RN(1/pi)`.
2. **Anchor.** [`atan`](f32-atan.md)'s table, indexed by the bits of `RN(u/v)` in `f32`. Every cell up to 1 has a side-0 anchor `a = k/16`, `k` in `0..=16` (a unit test checks), so `|t| < 2^-4.99999991` for `t = (u - a v)/(a u + v) = (16 u - k v)/(k u + 16 v)`.
3. **Exact numerator and denominator.** For `k >= 1`, `u/v >= 2^-5 (1 - 2^-24)`, so the exponents of `u` and `v` differ by at most 6, and `16 u - k v` and `k u + 16 v` are integers below 2^35 times a common power of 2: exact in binary64. For `k = 0` they are `u` and `v`. So `t` has a single rounding, the division's, as in `atan`.
4. **Fast path.** `theta ~ (RN(atan(a)) + t) + (t z) q(z)` with `atan`'s degree-3 polynomial `q` in `z = t^2`, then `c0 + m theta` with `m = ±1` (radians) or `±RN(1/pi)`. The rounding test (`f32_if_unambiguous_normal`) uses ε = 2^-47 relative. A result below `2^-126` in magnitude may be subnormal in `f32`, which the test does not handle, so it goes to the accurate path.
5. **Accurate path** (cold), in unsigned integer fixed point with `N` 64-bit limbs and `64 N - 2` fractional bits:
   - For `k >= 1`: `t` from the exact integers `16 u - k v` and `k u + 16 v` (one truncation), `atan(t) = t S(t^2)` with `S(w) = sum_n (-1)^n w^n/(2n + 1)` summed until the terms vanish, and `theta = atan(k/16) ± atan(t)` from a table of `atan(k/16)` to 382 bits.
   - For `k = 0`, relative to the scale of `u/v`, so that tiny ratios keep their precision: `u/v = rho 2^-d` with `rho = U/V` in `(1/2, 2)` from the normalized significands and `d >= 4`, and `theta = rho S(rho^2 2^-2d) 2^-d`.
   - The `pi` form multiplies by `1/pi` to 382 bits, and `c0` (`pi/2` or `pi` to 382 bits, or 1/2 or 1) is added to `theta` shifted to the same scale.
   - **Rounding test**: the value minus and plus 256 units must round to the same `f32` with neither a tie, which also handles subnormal results and underflow to 0.
   - **Ziv's strategy**: the first level has `N = 3` (190 fractional bits). If its test fails, the second has `N = 6` (382 bits) and returns its nearest value.

Only integer arithmetic is used after the reduction, so the accurate path is identical on every target and in `const` evaluation. Small divisors (the series' `2n + 1`) divide 32-bit halves of each limb with 64-bit division.

## Hardware path

On AArch64, the run-time functions run the fast path with the hardware's fused multiply-add. The numerator and denominator of `t` are exact either way, so `t` is the same; the polynomial, the sums and `c0 + m theta` have fewer roundings, so every bound below holds for it too. The accurate path is the same. The `const` twins and every other target run the portable path. Both paths are verified separately.

## Error analysis

### Fast path

With `u = 2^-53`, `R` the exact result and `theta` as in step 1, [`atan`'s analysis](f32-atan.md#error-analysis) bounds the error of the computed `theta` by 7.02 u relative, over every cell up to 1, including `t`'s rounding (`K = 1` for `k = 0`, where `t = u/v`). `RN(pi)` and `RN(pi)/2` are within `u` relative; `RN(1/pi)` and the product with it add `2 u` of `theta/pi`.

| Case | `R` | Bound, relative to `R` |
|---|---|---|
| `theta` | | 7.02 u |
| `theta/pi` | | 8.6 u (as `atan_pi`) |
| `pi/2 - theta` (`R >= pi/4`, so `theta <= R`) | radians | `2 u` (`c0`) + 7.02 u + `u` (the sum) = 10.02 u |
| `1/2 - theta/pi` (`R >= 1/4`) | half-turns | 9.02 u + `u` = 10.02 u |
| `pi/2 + theta`, `1/2 + theta/pi` | | smaller than the two above |
| `pi - theta` (`R >= 3 pi/4`, so `theta <= R/3`) | radians | `4/3 u` + 2.34 u + `u` = 4.68 u |
| `1 - theta/pi` (`R >= 3/4`) | half-turns | 3.01 u + `u` = 4.01 u |
| **Fast path total** | | **under 10.1 u = 2^-49.66**; the test uses ε = 2^-47 = 64 u |

### Accurate path

In units of the last fractional place (`2^-190` or `2^-382`; for `k = 0`, of the scale `2^-d`). Each fixed-point operation truncates, so it is at most one unit below the exact value; a product also carries its inputs' errors times the other factor.

| Quantity | Bound, units |
|---|---|
| `t` (`k >= 1`) or `rho` (`k = 0`) | 1 |
| `w = t^2`, or `rho^2 2^-2d` shifted | 1.07, or 1.02 (`2 rho` times 1 unit, over `2^2d >= 2^8`, and the shift) |
| `S(w)`: the series with `w` exact, at most 82 units (a truncation per power and per division, over at most 38 terms), plus one unit per unit of `w` | 83.1 |
| `atan(t) = t S`, `\|t\| < 2^-5`, and `theta = atan(k/16) ± atan(t)` with the table's 1 unit | 5.6 (`k >= 1`) |
| `theta = rho S`, `rho < 2` | **168.2** (`k = 0`) |
| times `1/pi` to 1 unit, `theta <= 2` | 56.6 (`k = 0`), 3.8 (`k >= 1`) |
| `c0 ± theta`: `theta` shifted to the scale of `c0` (`d >= 4`) and `c0` to 1 unit | 12.5 (`k = 0`), 6.6 (`k >= 1`) |
| **Total** | **under 170**; the test uses 256 |

So a decided rounding at either level is the correct rounding. For `k = 0` the bound is relative to `theta`'s scale, under `2 * 170` units of `theta` itself: at the second level, `2^-373.6` relative. A result stays undecided at the second level only if it lies that close to a midpoint between two `f32` values. The midpoint ratios above come that close structurally, and the second level decides them: `atan(r)` lies `r^3/3` below `r`, at least `2^-300` relative for `r >= 2^-149`. The `pi` form has no exact midpoint ratios.

No other input comes close. A [complete continued-fraction search](../worst-cases.md#atan2-and-atan2_pi-complete) finds every pair whose result lies within about `2^-53` units in the last place of a midpoint, far beyond the first level's error (at most about `2^-153` units): apart from the exact midpoint ratios, the largest count of identical bits after the round bit is 64 for `atan2` and 52 for `atan2_pi`. So the first level decides every other input, and crmath matches MPFR on every pair the search found.

## How often each path runs

From the ignored test `path_frequencies` (2^26 pseudo-random pairs of each kind, portable path):

| Pairs | Special | Result below 2^-126 (accurate path directly) | Fast path decides | First level decides | Second level |
|---|---|---|---|---|---|
| Uniform bit patterns, `atan2` | 0.78% | 6.35% | 92.87% | 6 pairs | none |
| Uniform bit patterns, `atan2_pi` | 0.78% | 6.51% | 92.71% | 4 pairs | none |
| Exponents within 8, `atan2` | 0.39% | none | 99.61% | 13 pairs | none |
| Exponents within 8, `atan2_pi` | 0.39% | none | 99.61% | 9 pairs | none |

The fast path fails about once per 5 to 10 million ordinary inputs. Results below `2^-126` (ratios `|y/x|` below about `2^-126`, which underflow) always take the first level.

## Verification

2^64 inputs cannot be enumerated. With the error analysis, the worst-case search makes this a proof; the runs after it check each path against MPFR.

- Every pair whose result lies within about `2^-53` units of a midpoint, found by continued fractions over every midpoint (`crmath-verify atan2-search`; [worst cases](../worst-cases.md#atan2-and-atan2_pi-complete)): 302 pairs with at least 44 identical bits after the round bit for `atan2`, 549 for `atan2_pi`, checked against MPFR for each path (`crmath-verify worst`). No mismatch. 712 s and 635 s for the searches.

- 4 billion pseudo-random pairs against MPFR for each path (`crmath-verify random 4000000000 all2`), with the exponent gap drawn to cover every range of the ratio: uniform, near 1, the anchor range (about 2^-8 to 2^8), and tiny and huge ratios. No mismatch. 5504 s for the four paths on 8 cores of a 10-core Apple M1 Max.
- Exhaustive slices against MPFR for each path (`crmath-verify slices all2`), 2^32 pairs each: every `x` against `y = 1` and against `y = 3 2^-149` (many subnormal results and midpoint ratios), and every `y` against `x = 1` and against `x = -RN(pi)`. By scale invariance, each slice checks one significand against every other in every binade. No mismatch. 13 801 s for the four paths (the `pi` forms take about three times as long, in MPFR).
- Every pair of binade edges against MPFR for each path (`crmath-verify edges all2`): each sign and exponent field with significands 0, 1 and all ones, 2 359 296 pairs, which include every special value and every exponent gap between powers of 2. No mismatch, in 9 s.
- Output digests over a fixed corpus, the binade-edge pairs and the first 2^24 random pairs, all among the pairs verified above: `goldens/f32-binary.txt`. Matched on aarch64 at opt-level 3 and 0, with Cranelift, on wasm32 with and without `simd128` under wasmtime, and on x86_64. Each `const` twin has the same digest as its run-time function.
- `const` evaluation of each `const` twin on 8192 sampled pairs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, mpmath's results at ten pairs (including subnormal and midpoint-ratio results), the exact `atan2_pi` results, the anchor range, the fixed-point constants against each other, that both levels agree with every fast-path decision on a sample, and that the second level decides the midpoint ratios the first cannot.

## Exception table

None.
