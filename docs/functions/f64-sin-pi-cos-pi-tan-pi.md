# `crmath::f64::sin_pi`, `cos_pi` and `tan_pi`, with `const` twins

`sin(pi x)`, `cos(pi x)` and `tan(pi x)` for an `f64` `x`, each correctly rounded to nearest, ties to even. These are IEEE 754's `sinPi`, `cosPi` and `tanPi`: exact at the integers and half-integers where the radian functions cannot be, and with an exact argument reduction for every input. Rust's `std` has no equivalent.

Source: [`crates/crmath/src/f64/trig_pi.rs`](../../crates/crmath/src/f64/trig_pi.rs), which shares the tables, polynomials and accurate paths of [`sin` and `cos`](f64-sin-cos.md) ([`trig.rs`](../../crates/crmath/src/f64/trig.rs)) and of [`tan`](f64-tan.md) ([`tan.rs`](../../crates/crmath/src/f64/tan.rs)).

## Special values

| `x` | `sin_pi` | `cos_pi` | `tan_pi` |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | `x`, quieted |
| `±inf` | NaN, `0x7ff8_0000_0000_0000` (domain error) | the same | the same |
| `±0` | `x` | `1` | `x` |
| integer `n > 0` | `+0` | `(-1)^n` | `+0` if `n` is even, `-0` if odd |
| integer `n < 0` | `-0` | `(-1)^n` | `-0` if `n` is even, `+0` if odd |
| `n + 1/2` | `(-1)^n` | `+0` | `+inf` if `n` is even, `-inf` if odd |
| `n + 1/4`, `n + 3/4` | | | `1`, `-1` |
| `\|x\| >= 2^52` (integers) | `±0`, the sign of `x` | `(-1)^n` | as for an integer `n` |
| `0 < \|x\| < 2^-29` | | `1` | |

The signs of zeros and infinities follow IEEE 754-2019 §9.2.1, and MPFR's `mpfr_sinpi`, `mpfr_cospi` and `mpfr_tanpi` agree. `sin_pi` and `tan_pi` are odd and `cos_pi` is even. The last row: `1 - cos(pi x)` is under `(pi x)^2/2 < 2^-55.7`, while the midpoint below 1 is `1 - 2^-54`.

Exact results: only those in the table. An `f64` is a dyadic rational, and by Niven's theorem `sin(pi x)` is rational only when it is 0, `±1/2` or `±1`, the value `±1/2` needing `x` with a factor of 3 in its denominator; likewise `tan(pi x)` is rational only when it is 0 or `±1`. Every other result is irrational, so none is halfway between two `f64` values.

No result overflows. Outside the exact cases, an `x` with `|x| >= 2^-24` lies at least `2^-54` from every multiple of `1/2` (the spacing of the `f64` values just below `1/2`), so `|sin(pi x)|` and `|cos(pi x)|` are at least `2^-52.4`, and `|tan(pi x)|` at most `2^52.4` (at `x = 1/2 - 2^-54`). Below `2^-24`, `sin(pi x)` and `tan(pi x)` are close to `pi x`. `sin_pi` and `tan_pi` round to subnormal results for `|x|` below about `2^-1023.65`.

## Method

1. **Reduction**, exact. From `2^52` up every `f64` is an integer, and the result follows from its parity. From `2^42` up, `xr = |x| mod 2` keeps the bits of the significand worth less than 2, in integer arithmetic; below, `xr = |x|`. Then `t = 512 xr < 1024` is exact, `k = round(t)` comes from the bits of `t + 1.5 * 2^52`, and `y = t - k` in `[-1/2, 1/2]` is exact (Sterbenz's lemma), so `pi |x| = k pi/512 + y pi/512` modulo `2 pi`, with nothing lost. `j = k mod 1024`.
2. **Exact cases.** `y = 0` with `j` a multiple of 256 (`x` a multiple of `1/2`), or of 128 for `tan_pi` (a multiple of `1/4`), returns the table above.
3. **Reduced argument.** `r = y pi/512`: `y` times the high part of the double-double `pi/512` exactly (TwoProduct), `y` times its low part rounded, and the two low parts summed and normalized by FastTwoSum. `r = rh + rl` is within `2^-104 |r|` of `y pi/512` (the constant's `2^-106`, the product's rounding and the sum's), and `|r| <= pi/1024`.
4. **Fast path**, as for [`sin` and `cos`](f64-sin-cos.md) from the table of `sin(pi i/512)` and the polynomials in `r`, and for `tan_pi` the quotient of [`tan`](f64-tan.md), with no reduction error to bound: the rounding test (`f64_if_unambiguous`) takes `2^-65 |hi|` for the sine and cosine and `2^-65 |th|` for the tangent.
5. Where it fails, about one input in 2^11.3 (`sin_pi`, `cos_pi`) or 2^11.5 (`tan_pi`) for `x` in `[-4, 4)`, the **accurate path** (below).

`|x|` below `2^-960` goes straight to the accurate path for tiny arguments: there the fast path's exact products would leave the normal range.

## Hardware path

The run-time functions on AArch64 use the hardware's fused multiply-add, as `sin`, `cos` and `tan` do, and form `y` times the high part of `pi/512` exactly with one; the `const` twins, and the run-time functions on every other target, use the portable path. The reduced argument is the same on both. Both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

The analysis of `sin` and `cos` bounds their values within `2^-65.94 R` with the rounding test's margin, `R` the exact value for the reduced argument, and allows for a relative error of `2^-102.9` in `r`, against the `2^-104` here; with no other reduction error, its bound `2^-65 |hi|` holds as it stands. Likewise the analysis of `tan` bounds its quotient within `2^-65.11 (1 + 2^-36) |t|` with the margin, which `2^-65 |th|` covers. The reduction's term of both bounds is zero.

The largest measured error, against the accurate path's value in 382-bit fixed point, is 0.098 of the bound, over 200 000 inputs on each path for each function (random in `[0, 4)`, next to multiples of `1/512` and of `1/2`, from `2^-960` to `2^-1`, and from 1 to `2^52`, of both signs).

### Accurate path

In `N`-limb fixed point, `F = 64 N - 2` fractional bits, one unit `2^-F`, first with `N = 2` (126 bits) and, where that cannot decide, `N = 6` (382 bits). Every operation rounds toward zero, by under one unit.

**General case** (`xr >= 2^-24`, or `2^-29` for `cos_pi`). `32 xr = n + f` exactly, with `n` in `0..64` and `f` in `[0, 1)`: `xr`'s significand has at most 76 bits worth less than `1/32`, and `F >= 126`. From there the accurate paths of `sin`, `cos` and `tan` run unchanged, without the reduction's error: within `0.40 F + 8` units for the sine and cosine, under the bound `F/2 + 24`, and the scaled division of `tan` with its own bound. Every value is at least `2^-52.4`, so the tangent's shifts stay below 60.

**Tiny arguments** (`xr < 2^-24`, for `sin_pi` and `tan_pi`). `xr = X 2^-s` with `X` in `[1/2, 1)` (normalized for a subnormal) and `s >= 24`, exactly. `W = pi X` from `pi` truncated, within 2 units, and `w = W (W 2^-2s)`, within about 4.2 units. The series of `sin` and `cos` with `w` in place of the square of the angle give `2^s sin(pi xr) = W - W w/3! + ...` and `cos(pi xr) = 1 - w/2! + ...`: as `w < pi^2 2^-48 < 2^-44.7`, the terms fall by `2^-45.7` at least, the series stop after at most `F/45.7 + 1` terms, each within about 2 units and the first within about 5. Both values lie within `F/2 + 24` units, and the sine is rounded at the scale `2^-s`, onto the subnormal grid where the result is subnormal. The tangent is the quotient of the two, within `(E + pi E)/cos + 1 < 5 E + 2` units for `E = F/2 + 24`, as the quotient is below `pi` and the cosine above `1 - 2^-45.7`.

**Decision.** Decided if the value and the value plus and minus the bound round to the same `f64`, with no tie. At 126 bits, for values in `[1/2, 1)` (or scaled into `[pi/2, pi)` on the tiny path), the first level decides every value farther than about `2^-66` ulp from a midpoint; near the zeros and poles, where the value is as small as `2^-52.4`, it is coarser, and the second level decides. The hardest cases of CORE-MATH's lists lie `2^-57.2` ulp (`sin_pi`), `2^-58.6` ulp (`cos_pi`) and `2^-57.4` ulp (`tan_pi`) from one. At 382 bits the bound is under `2^-300` relative, far below any hard case.

## Verification

The functions have 2^64 inputs, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision, `mpfr_sinpi`, `mpfr_cospi` and `mpfr_tanpi`), each path on its own.

- Every input of CORE-MATH's lists of worst cases: 74 279 for `sinpi`, 51 564 for `cospi` and 98 559 for `tanpi` (`crmath-verify worst <sinpi.wc> f64::sin_pi f64::sin_pi_const`), and both neighbours of each listed value that is not itself an `f64`. No mismatch.
- 2^32 pseudo-random inputs for each entry point (`crmath-verify random <count> ...`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, 2^24 random inputs and the 128 hardest listed cases of each function (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the digest of its function.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values (both signs of every integer and half-integer class, the quarters for `tan_pi`, parity from `2^52` up, and the threshold of `cos_pi` at `2^-29`); MPFR's results at `1/4`, `RN(1/3)`, `0.1`, `10^-300`, the least subnormal, `2^-1022`, the input whose `sin_pi` is the least normal value plus one ulp, just below `2^-960`, at and just below `2^-24`, `1/2 - 2^-54` (`tan_pi` near `2^52.4`), `1 - 2^-53`, and `2^42 + 1/2 + 2^-10`, for every entry point and for the accurate path at both precisions; that the reduction modulo 2 and the phase `n + f` are exact; that the fast path's error, on the portable path and on AArch64 the hardware path, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
