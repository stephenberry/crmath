# `crmath::f64::sin`, `cos` and `sin_cos`, with `const` twins

The sine and cosine of an `f64` angle in radians, each correctly rounded to nearest, ties to even. `sin_cos` returns both. They replace Rust's `f64::sin`, `f64::cos` and `f64::sin_cos`.

Source: [`crates/crmath/src/f64/trig.rs`](../../crates/crmath/src/f64/trig.rs), with the tables, constants and polynomials of [`tables/trig.rs`](../../crates/crmath/src/f64/tables/trig.rs) (from [`tools/gen/sollya/trig.sollya`](../../tools/gen/sollya/trig.sollya)).

## Special values

| `x` | `sin` | `cos` |
|---|---|---|
| NaN | `x`, quieted | `x`, quieted |
| `±inf` | NaN, `0x7ff8_0000_0000_0000` (domain error) | the same |
| `±0` | `x` | `1` |
| `\|x\| < 2^-26` | `x` | `1` below `2^-27` |

The last row: `x - sin(x)` is under `|x|^3/6 < 2^-54.58 |x|` for `|x| < 2^-26`, while the midpoint between `x` and its neighbour toward zero lies at least `2^-54 |x|` away (exactly that far when `|x|` is a power of 2); and `1 - cos(x)` is under `x^2/2 < 2^-55`, while the midpoint below 1 is `1 - 2^-54`.

`sin` is odd and `cos` is even. Both are exact only at `x = 0`: the sine and cosine of a nonzero algebraic number are transcendental (Lindemann–Weierstrass), and every `f64` is rational, so no other result is exact or halfway between two `f64` values. No result overflows, and none is subnormal: `|sin(x)|` is either `|x|` rounded (for small `x`) or, near a multiple of `pi`, at least the distance of `x` from it, and no `f64` lies closer to a multiple of `pi/2` than `2^-60.89` (at `6381956970095103 2^797`, whose cosine is about `-2^-60.89`; J.-M. Muller, *Elementary Functions*, chapter 11).

## `sin_cos`

`sin_cos(x)` is exactly `(sin(x), cos(x))` for every `x`. It computes the reduction and the polynomials in the reduced argument once and then runs the same code as `sin` and `cos` for each value, rounding test and accurate path included, so the results cannot differ. The digests confirm it: `f64::sin_cos.0` and `.1` have the digests of `f64::sin` and `f64::cos`, on both paths.

## Method

1. **Reduction**, `|x| < 2^20` (Cody–Waite). `u = 512 |x|/pi`, `k = round(RN(|x| RN(512/pi)))` from the bits of the sum with `1.5 * 2^52`, below `2^27.35`, and `r = ((|x| - k P1) - k P2) - k P3` with `P1 + P2 + P3 = pi/512` to within `2^-117.04` and `P1`, `P2` of 25 significant bits. `k P1` and `k P2` are exact; `|x| - k P1` is exact (see below); the subtraction of `k P2` is kept exact as a pair by TwoSum, and only `k P3` and its subtraction round, so `r = rh + rl` is within `k 2^-112.99` of `|x| - k pi/512`. For `k = 0`, `r = |x|` exactly. `RN(|x| RN(512/pi))` lies within `2^-52` relative of `u`, so `|u - k| <= 1/2 + 2^-24.6`.
2. **Reduction**, `|x| >= 2^20` (Payne–Hanek). `|x| = m 2^(e - 52)` with `m` the 53-bit integer significand, so `|x|/(2 pi) = m 2^p/pi` with `p = e - 53`. The bits of `1/pi` above `2^-p` contribute integers to that product, which do not matter modulo 1; the 192 bits from `2^-(p + 1)` down (three 64-bit words of a 25-word table of `1/pi`) give `v = frac(|x|/(2 pi))` as the low 192 bits of an integer product, short by under `m 2^-192 < 2^-139`. The top 10 bits of `v`, rounded by the bit below, are `k mod 1024`, and the 128 bits below them, read as signed, are `d = 1024 v - k` in `[-1/2, 1/2)`, within `2^-128 + 2^-129`. Then `r = d pi/512` as a double-double (`d` converted within `2^-106` relative, the product with `pi/512` within `7 * 2^-106`), within `2^-134.77` absolute and `2^-102.9` relative.
3. With `j = k mod 1024`, the quadrant `q = j >> 8` and `i = j mod 256`, and `T[i] = sin(pi i/512)` from a 257-entry table in double-double (`T[0] = 0` and `T[256] = 1` exact):
   `sin(pi i/512 + r) = T[i] cos(r) + T[256 - i] sin(r)` and `cos(pi i/512 + r) = T[256 - i] cos(r) - T[i] sin(r)`, and the sine of the full angle is the first for `q` even, the second for `q` odd, negated for `q >= 2`. The cosine is the sine a quarter turn on, at `j + 256`. Either way the value is `A cos(r) + B sin(r)` with table entries `A` and `B` (one possibly negated), then a sign, and for the sine of a negative `x` one more.
4. **Polynomials**, binary64: `sin(r) ~ r + r ps(r^2)` with `ps(z) = s3 z + s5 z^2 + s7 z^3`, within `2^-76.56` relative, and `cos(r) ~ 1 + pc(r^2)` with `pc(z) = c2 z + c4 z^2 + c6 z^3`, within `2^-87.72`, on `|r| <= pi/1024 (1 + 2^-20)` (Sollya `supnorm`). They are evaluated at `rh`, with the first-order effect of `rl` added apart: `rl` itself in the sine, and `-rh rl` in the cosine.
5. **Sum.** `B rh` exactly (TwoProduct) and `A.hi + RN(B rh)` exactly (FastTwoSum: `|A| >= sin(pi/512) > 2^-8` exceeds `|B rh| < 2^-8` unless `A = 0`), the high part `hi`. The rest goes to `lo`: the two terms of order `r^2`, `A.hi (pc - rh rl)` and `B.hi rh ps`, summed together and then added to the small terms (the errors of the exact operations, `A.lo`, and `B.hi rl + B.lo rh`).
6. **Rounding test** (`f64_if_unambiguous`) with the bound `2^-65 |hi| + E`, `E` the reduction's bound: `k 2^-112` below `2^20` (zero for `k = 0`) and `2^-134` above.
7. Where it fails, about one input in 2^11.4 for `x` in `[-10, 10)`, the **accurate path** (below).

`|x| - k P1` is exact: with `2^e <= |x| < 2^(e + 1)`, `|x|` is a multiple of `2^(e - 52)`. For `k = 1`, `|x| >= (pi/1024)(1 - 2^-23) > 2^-9`, `P1` is a multiple of `2^-32`, and the difference is below `2^-8 <= 2^(e + 1)`. For `k >= 2`, `k P1 >= 0.79 |x| >= 2^(e - 1)` is a multiple of `2^(e - 53)`, and the difference is at most `|x|/3 + k |P2 + P3| < 2^e`. Either way it fits in 53 bits.

## Hardware path

The run-time functions on AArch64 use the hardware's fused multiply-add; the `const` twins, and the run-time functions on every other target, use the portable path above. The reduction is the same (its operations are exact or round once either way). The polynomials are evaluated with fused multiply-adds (`ps` and `pc` round three times each, as before), `B rh`'s error term comes from one fused multiply-add, the cosine's correction `pc - rh rl` rounds once, and `lo = RN(A.hi cpart + RN(B.hi (rh ps) + small))` with two. The rounding test and the bound are the same.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`, `rho = (pi/1024)(1 + 2^-20) < 2^-8.34` the bound on `|r|`, `R = |A cos(r) + B sin(r)|` the exact value for the reduced argument, and `M = |A| + |B r|`:

- **Cancellation.** `M <= 3.001 R`. For the sine's form with `i >= 1`, `R >= sin(pi i/512 - rho)` and `M <= sin(pi i/512) + rho`, at most 3 times it, at `i = 1` and `r = -rho`; for `i = 0`, `A = 0` and `R = |sin(r)|`. The cosine's form is the same reflected (`pi/2 - pi i/512`, `-r`).
- **Polynomials.** `2^-76.56 |B r|` and `2^-87.72 |A|`.
- **The terms in `B`.** `z = RN(rh^2)`, the inner sum near `s3` and the product with `z` round once each, `ps` within `3.01 u` relative, `|ps| <= rho^2/6 < 2^-19.28`; `rh ps` and `B.hi (rh ps)` add one rounding each, `B.lo rh ps` is dropped (`u`), and so is the effect of `rl` on the cubic term, `rl rh^2/2 <= u |r| 2^-17.7`: under `8.99 u 2^-19.28 |B r|`.
- **The terms in `A`.** `pc` within `3.01 u` relative, `|pc| <= rho^2/2 < 2^-17.7`; `pc - rh rl` and the product with `A.hi` round once each, and `A.lo (cos(r) - 1)` is dropped: under `6.02 u 2^-17.7 |A|`.
- **The sums.** Adding the two terms of order `r^2` and then the small terms rounds twice, under `2 u (2^-17.7 |A| + 2^-19.28 |B r|)`. The small terms are below `4 u M`, so their own roundings and the dropped `B.lo rl` cost `u^2 M`. The table entries are within `2^-106` relative, and the large reduction's relative error, `2^-102.9`, reaches the value as at most `2^-102.9 M`.

In all, under `8.02 u 2^-17.7 |A| + 10.99 u 2^-19.28 |B r| <= 2^-67.70 M <= 2^-66.11 R`, plus the reduction's error, which reaches the value unchanged as `|dR/dr| <= 1`. The rounding test's own margin, `2^-53 (|lo| + err)` with `|lo| < 2^-17.7 M`, adds `2^-69.11 R`, for a total under `2^-65.94 R`. `|hi|` is within a factor `1 + 2^-15.9` of `R`, so `2^-65 |hi|` covers it, with `E` covering the reduction (`k 2^-112.99` and `2^-134.77`).

### Fast path, hardware

The same terms with fewer roundings: the terms in `A` lose the separate rounding of `rh rl`'s subtraction from the product, the product with `A.hi` and the first sum (`6 u 2^-17.7 |A|` with the final rounding), and those in `B` the product with `B.hi` and the first sum, so the portable path's bound holds.

The largest measured error, against the accurate path's value in 382-bit fixed point, is 0.17 of the bound, over 200 000 inputs on each path (random, below `pi/1024`, next to multiples of `pi/512` and of `pi/2`, next to `2^20`, and large).

### Accurate path

In `N`-limb fixed point, `F = 64 N - 2` fractional bits, one unit `2^-F`, first with `N = 2` (126 bits) and, where that cannot decide, `N = 6` (382 bits). Every operation rounds toward zero, by under one unit.

1. **Reduction.** The window of 512 bits of `1/pi` from bit `p + 1`, times `m`, gives `v = frac(|x|/(2 pi))` short by under `2^-459`. `64 v = n + f` with `n` in `0..64`, `f` in `[0, 1)` truncated to `F` bits: `|x| = (n + f) pi/32` modulo `2 pi`, short by under `1 + 2^-450` units of `f`. (Where the truncation crosses a multiple of `pi/32`, `n` is one less and `f` near 1: the same angle, and every formula below is continuous across it.)
2. With the quarter turns added (one for the cosine), the quadrant `Q = (n >> 4) + quarter` and `j = n mod 16`, the value is `sin(phi)` for even `Q` and `cos(phi)` for odd `Q`, with `phi = (j + f) pi/32` in `[0, pi/2)`, negated for `Q mod 4 >= 2` and for the sine of a negative `x`. `sin(phi) = S_j cos(t) + S_(16 - j) sin(t)` with `t = f pi/32` and `S_j = sin(pi j/32)` (17 anchors); `cos(phi) = sin(pi/2 - phi)`, the same with `15 - j` and `1 - f`. Every term is nonnegative, so nothing cancels.
3. `t = f RD(pi/32)`, within `2.11` units of its exact value (the constant's truncation, the product's, and `f`'s, times `pi/32`). `sin(t)` and `cos(t)` by their Taylor series, `0 <= t <= pi/32`, each term from the one before (`t^2/((2n)(2n + 1))` or `t^2/((2n - 1)(2n))` times it, a product and an integer division), positive and negative terms summed apart. Each term falls short of its exact value at the computed `t` by under 1.2 units for the sine and 2.02 for the cosine, as the ratios are below `2^-9.28` and `2^-7.7`; the series stop at the first zero term, after at most `F/9.28` and `F/7.7` nonzero terms, and the omitted tails are under 1.21 and 2.04 units.
4. The anchors are truncated (`1.01` units each), and the two products and the sum add 2 more.

In all, `|V - |value|| < 2.11 + 1.2 F/9.28 + 1.21 + 2.02 F/7.7 + 2.04 + 3.12 < 0.40 F + 9` units, which the bound `F/2 + 24` covers. The value is decided if `V` and `V ± (F/2 + 24)` units round to the same `f64`, with no tie. At 126 bits the bound is `2^-119.6`, so the first level decides every value farther than about `2^-66.6` ulp from a midpoint (for values in `[1/2, 1)`; relatively more for smaller ones); the hardest cases of CORE-MATH's lists lie `2^-62.2` ulp (sine) and `2^-63.1` ulp (cosine) from one. At 382 bits, with `|value| >= 2^-62`, the bound is under `2^-310` relative, far below any hard case.

## Verification

The functions have 2^64 inputs, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision), each path on its own, and `sin_cos` too.

- Every input of CORE-MATH's lists of worst cases: 1 975 927 for the sine, 1 107 744 for the cosine (`crmath-verify worst <sin.wc> f64::sin f64::sin_const f64::sin_cos.0 f64::sin_cos_const.0`, and the same for the cosine with `.1`), and the 81 551 of its list for `sincos`, against both functions. No mismatch.
- 81 241 inputs nearest to multiples `k pi/2` and `k pi/512`, and their neighbours, for 40 random `k` in every third binade up to `2^1020`, the reduction's hardest region, and the input nearest a multiple of `pi/2` of all. No mismatch.
- 2^24 pseudo-random inputs, the digest's, for every entry point, and 2^32 for `sin`, `sin_const`, `cos` and `cos_const` (`crmath-verify random <count> ...`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases of each function (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin, and each value of `sin_cos`, has the digest of its function.
- `const` evaluation of `sin_const`, `cos_const` and `sin_cos_const` on 8192 sampled inputs matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values and the thresholds at `2^-26` and `2^-27`; MPFR's results at 1, `RN(pi)`, `RN(pi/2)`, `10^22`, `f64::MAX`, the `f64` nearest a multiple of `pi/2`, and either side of `2^20`, for every entry point and for the accurate path at both precisions; that the fast path's error, on the portable path and on AArch64 the hardware path, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
