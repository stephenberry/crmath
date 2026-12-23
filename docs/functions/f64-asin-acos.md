# `crmath::f64::asin` and `acos`, with `const` twins

The arcsine and arccosine of an `f64`, in radians in `[-pi/2, pi/2]` and `[0, pi]`, correctly rounded to nearest, ties to even. They replace Rust's `f64::asin` and `f64::acos`.

Source: [`crates/crmath/src/f64/asin.rs`](../../crates/crmath/src/f64/asin.rs), with the series and the square root of the accurate path in [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs).

## Special values

| `x` | `asin` | `acos` |
|---|---|---|
| NaN | `x`, quieted | `x`, quieted |
| `\|x\| > 1`, `±inf` | NaN (domain error) | NaN (domain error) |
| `±0` | `x` | `RN(pi/2)` |
| `\|x\| < 2^-26` | `x` | |
| `\|x\| < 2^-55` | | `RN(pi/2)` |
| `1` | `RN(pi/2)` | `+0` |
| `-1` | `-RN(pi/2)` | `RN(pi)` |

For `|x| < 2^-26`, `asin(x) - x` has the sign of `x` and is under `|x|^3/6 < 2^-54.58 |x|`, while the midpoint between `x` and its neighbour away from zero lies at least `2^-54 |x|` away, so `asin(x)` rounds to `x`, subnormal inputs included. For `|x| < 2^-55`, `acos(x) = pi/2 - asin(x)` lies within `2^-55 (1 + 2^-100)` of `pi/2`, which is `2^-53.86` above `RN(pi/2)`: the value lies between `2^-55.1` and `2^-53.32` above it, inside the midpoint `2^-53` above, so it rounds to `RN(pi/2)`.

`asin` is odd and exact only at `x = 0`, and `acos` only at `x = 1`: for algebraic `x` other than those, the results are transcendental (Lindemann–Weierstrass), so no result is a midpoint between two `f64` values. `asin`'s results are subnormal only for subnormal `x`, which returns `x`; `acos`'s are at least `acos(1 - 2^-53) > 2^-26`.

## Method

`F(t) = asin(sqrt t)/sqrt t` on `[0, 1/4]`, smooth and between 1 and `pi/3`, serves both halves of the domain:

- **Small**, `2^-55 <= |x| <= 1/2` (`2^-26` for `asin`): `asin(|x|) = |x| F(x^2)`.
- **Large**, `1/2 < |x| < 1`: `asin(|x|) = pi/2 - 2 asin(y)` with `y = sqrt(t)`, `t = (1 - |x|)/2`, so `asin(|x|) = pi/2 - 2 y F(t)`.

With `P = |x| F(x^2)` or `P = 2 y F(t)`, the results are:

| | `|x| <= 1/2` | `|x| > 1/2` |
|---|---|---|
| `asin(x)` | `±P` | `±(pi/2 - P)` |
| `acos(x)`, `x >= 0` | `pi/2 - P` | `P` |
| `acos(x)`, `x < 0` | `pi/2 + P` | `pi - P` |

1. **`t` as a double-double `th + tl`.** In the small branch, `x^2` by TwoProduct, exact, `|tl| <= 2^-53 th`. In the large branch, `1 - |x|` is exact (Sterbenz's lemma) and so is its halving (from `2^-53` up), `tl = 0`; `yh = RN(sqrt t)`, and `t - yh^2` is exact (the remainder of a correctly rounded square root, from TwoProduct and Sterbenz's lemma), so `y = yh + yl` with `yl = (t - yh^2)/(2 yh)` within `2^-105.4 y`.
2. **Table.** `j = round(128 th)`, ties up, from 0 to 32, and `dh = th - j/128`, exact, `|dh| <= 2^-8`. Row `j` of `ASIN_T` holds `F(j/128)` and `c1` as double-doubles and `c2` to `c7`: `F(j/128 + d) ~ F_j + d (c1 + d Q(d))` with `Q = c2 + c3 d + ... + c7 d^5`, within `2^-73.43` over `|d| <= 2^-8 (1 + 2^-50)` in every row (Sollya's `fpminimax` and `supnorm`), with `|c1| <= 2^-2.21` and `|Q| <= 2^-3`.
3. **`F(t)`** as an unnormalized double-double: `dh c1.hi` by TwoProduct and `F_j.hi` added by FastTwoSum; every small term in the low part, `F_j.lo`, the product's error, `dh c1.lo + tl c1.hi`, the sum's error, and `d^2 Q(d)` at `d = RN(dh + tl)`, `Q` by Estrin's scheme.
4. **`P`**: `|x| F.hi` or `yh F.hi` by TwoProduct, the other products in the low part; doubled exactly in the large branch.
5. **Combination** as in the table: `pi/2` and `pi` as double-doubles, the sum by FastTwoSum on the high parts (the constant is the larger: `P <= pi/6` in the small branch, `P < pi/3` in the large one) and the low parts added to its error. The sign of `x` is applied for `asin`.
6. **Rounding test** (`f64_if_unambiguous`) on `hi + lo` with the bound `2^-66 |hi|`.
7. Where it fails, about one input in 2^12.5 (2^12.55 and 2^12.56 in `asin`'s branches, 2^12.32 and 2^12.59 in `acos`'s, over inputs uniform in `(-1, 1)`), the **accurate path** (below).

## Hardware paths

The run-time functions on AArch64 use the hardware's fused multiply-add for the exact products (`x^2`, `dh c1.hi`, `|x| F.hi`, `yh F.hi`), the remainder `t - yh^2`, `Q` (`fma(fma(fma(c7, d, c6), z, fma(c5, d, c4)), z, fma(c3, d, c2))`, `z = d^2`), `d^2 Q(d)` added to the sum's error, and two terms of each low part, and the hardware's square root for `yh`. Each rounds no more than the portable path's operations it replaces, so the same bound holds. On x86 and x86-64, and on WebAssembly with `simd128`, the run-time functions use only the hardware's square root, which returns the same bits as the portable one, so they give the portable path's result for every input. The `const` twins, and the run-time functions on every other target, use the portable path. All are correct roundings wherever the test passes, and each is verified on its own.

## Error analysis

### Fast path

With `u = 2^-53`, absolute errors in `F` are relative ones, as `F >= 1`:

- **Approximation**: `2^-73.43`.
- **`d` for `t - j/128`**, small branch only: `d = RN(dh + tl)` is within `2^-62` of `dh + tl`, which `F_j + (dh + tl) c1` uses exactly; `d^2 Q(d)` at the rounded `d` costs `|F'(xi) - c1| |d - (dh + tl)|`, with `F'' <= 0.2496` on `[0, 1/4]`: under `2^-10 * 2^-62 = 2^-72`.
- **`d^2 Q(d)`**: `|Q| < 2^-3`, so its three sums round by under `2^-57` each, its products of size under `2^-11` far less, and with `z <= 2^-16 (1 + 2^-49)` that costs `2^-71.4`; `z = RN(d^2)` costs `2^-72`, and the product `z Q` (under `2^-19`) `2^-73`.
- **Low part**: under `2^-18.9`, so each of its three roundings at that size is under `2^-72`, the others far smaller.

`F(t)` lies within `2^-69.1` of its value in the small branch (`2^-69.3` in the large one). The products for `P` add `2^-72` (the small branch's low part, under `2^-18.8 P`) or `2 * 2^-72 + 2^-105.4` (`y`'s error and the large branch's low part): `P` lies within `2^-68.93` of its value in both.

The combination magnifies `P`'s error by `P/|result|`: by under 1 for `±P` and for `acos` in the large branch with `x >= 0`, by under `1/2` for `pi/2 - P`, `pi/2 + P` (`acos` in the small branch) and for `pi - P`, and by under 2 for `asin`'s `pi/2 - P` in the large branch (`P < pi/3`, the result above `pi/6`). The constants are within `2^-105` relative, and the final low sum rounds by under `2^-71.8` of the result. With the rounding test's margin, `u (|lo| + err)`, under `2^-70.8 |hi|` as `|lo| < 2^-17.8 |hi|`, the bounds are `2^-68.58` (`asin`, small branch), `2^-67.60` (`asin`, large), `2^-69.30` (`acos`, small, and large for `x < 0`) and `2^-68.58` (`acos`, large, `x >= 0`), relative. The bound `2^-66 |hi|` covers each, with room for its own computation (exact: a power of 2 times `hi`). The small branch's bound holds below `2^-55` too, where `asin` and `acos` do not use it and [`asin_pi`](f64-asin-acos-pi.md) does, down to `2^-960`: below `2^-484` the TwoProduct for `x^2` underflows, which moves `F` by under `2^-1072`.

The unit tests measure each path, for both functions, on 200 000 inputs (uniform over the bit patterns from `2^-26`, between `2^-55` and `2^-26`, uniform in `[0, 1)`, next to `1/2`, to the accurate path's splits and to 1, both signs) against the accurate path's 382-bit value, with the margin: the largest ratio of error to bound is 0.096.

### Accurate path

In `N`-limb fixed point, `F = 64 N - 2` fractional bits, one unit `2^-F`, first with `N = 2` (126 bits) and, where that cannot decide, `N = 6` (382 bits). Every operation rounds toward zero, by under one unit, and the constants (`pi`, `sin(j pi/32)`) are rounded down. With `|x| = A 2^-s`, `A` the 53-bit significand:

- **The series** `S(w) = sum_n a_n w^n/(2n + 1)`, `a_n = (2n)!/(4^n n!^2)`, for `0 <= w <= 1/400`, so that `asin(v) = v S(v^2)`, lies under `0.194 F + 0.68` units below its exact value: the scaled powers `a_n w^n`, from the exact ratio `(2n - 1)/(2n)`, fall short by under 2.005 units, the terms by under 1.67, at most `F/8.64` are nonzero, and the omitted tail is under 0.68 units. An error of `d` units in `w` adds under `0.17 d`. The code uses `F/5 + 1`.
- **The square root** `C = sqrt(M)` for `M` in `[1/4, 1)`, by Newton's iteration on `1/sqrt(M)` from a binary64 start, without division: within 5.01 units, above or below. The code uses 6.
- **Anchor.** `j` is the number of the 16 values `RN(sin((j - 1/2) pi/32))` at most `|x|`, so `asin(|x|) = j pi/32 + σ s` with `s <= pi/64 + 2^-48.7` and `|sin s| < 0.0491`.
- **`j = 0`**, `|x| < 0.0491`, scaled: `|x| = X 2^-s'` with `X = A 2^-53` in `[1/2, 1)` and `s' >= 4` (up to 1073 for the subnormal inputs of [`asin_pi`](f64-asin-acos-pi.md), which shares this path; `w` is then 0). `w = X^2 2^-2s'` is short by under 1.004 units, and `asin(|x|) 2^s' = X S(w)` lies within the series' deficit plus `0.17 + 1` units below, at the scale `2^-s'`.
- **Otherwise**, `c = sqrt(1 - x^2) = sqrt(D) 2^-s` with the integer `D = 2^2s - A^2 < 2^114` (`s <= 57` from the first split on), exact. `D = M 2^2e` with `M` in `[1/4, 1)`, exact, and `c = C 2^-k`, `k = s - e`.
  - **`j = 16`**, `|x| >= RN(sin(15.5 pi/32))`: `asin(|x|) = pi/2 - asin(c)`, with `c < 0.0491` so `k >= 4`, and `asin(c) 2^k = C S(C^2 2^-2k)`. `w` lies within 1.06 units, so the value lies within the series' deficit plus `0.18 + 6.003 + 1` units, at the scale `2^-k`.
  - **`1 <= j <= 15`**: `v = |x| cos(j pi/32) - c sin(j pi/32)`, the sine of `asin(|x|) - j pi/32`, from `|x|` exact and `c` within `6 * 2^-k + 1` units at the scale 1, so `|v| < 0.0491` lies within `7 sin(j pi/32) + 2 < 8.97` units, `σ` its sign. `s = |v| S(v^2)`: `w` within 1.89 units, and the series' error weighs `|v| < 0.0491`, so `s` lies within `0.0491 (0.194 F + 1) + 8.98 + 1` units.
- **Result** `m pi/32 ± s`: `m = j` and `+σ` for `asin`; `m = 16 - j` and `-σ` for the `acos` of a positive `x`; `m = 16 + j` and `+σ` for a negative one. Where `m = 0` (`asin` with `j = 0`, `acos` of a positive `x` with `j = 16`), the result is `s` at its own scale. Otherwise `m pi/32` is within 2 units below and `s` is shifted to the scale 1, one unit more.

The largest error is that of `acos` near 1, `s` itself at its own scale: the series' deficit plus `SQRT_ERR + 1.9` units, that is `0.194 F + 7.9`. Every other branch's is smaller: `0.194 F + 1.85` for `asin` with `j = 0`, and `0.0095 F + 13` for the rotations. The code uses `F/5 + 16`: 41 units at 126 bits, 92 at 382.

**Decision.** Decided if the value and the value plus and minus the bound round to the same `f64` with no tie. Every value is at least `pi/64 > 2^-4.35` at the scale 1, or at least `1/2` at its own scale, so at 126 bits the bound is under `2^-116.3` relative, and the first level decides every value farther than `2^-63.3` ulp from a midpoint; at 382 bits it is under `2^-371.5`. The hardest cases in CORE-MATH's lists lie `2^-58.6` (`asin`) and `2^-58.7` (`acos`) ulp from a midpoint, so the first level decides every listed input, and the second is a safeguard.

## Verification

The functions have 2^64 inputs each, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision, `mpfr_asin` and `mpfr_acos`), each path on its own.

- Every input of CORE-MATH's lists of worst cases, 249 134 for `asin` and 264 099 for `acos` (`crmath-verify worst <asin.wc> f64::asin f64::asin_const`, and likewise for `acos`). No mismatch.
- 2^32 pseudo-random inputs for each of the four entry points (`crmath-verify random <count> ...`): `crmath-verify`'s `f64` inputs (uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1) folded into `[-1, 1]`: those beyond it keep their sign and become their 52 fraction bits as a fraction, mostly uniform in `(-1, 1)`. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, `1/2` among them, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, 2^24 random inputs and the 128 hardest listed cases of each (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the digest of its run-time function.
- `const` evaluation of `asin_const` and `acos_const` on 8192 sampled inputs, folded into `[-1, 1]` in the same way, matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values; MPFR's results on both sides of the thresholds `2^-26`, `2^-55` and `1/2`, at the first, middle and last of the accurate path's splits, next to 1 and at a subnormal input, for both signs, both entry points and the accurate path at both precisions; that the fast path's error, on each path and for both functions, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; that the 126-bit value lies within its bound of the 382-bit one; that each split selects the anchor it should; that the series and the square root at 126 bits lie within their bounds of the 382-bit ones; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
