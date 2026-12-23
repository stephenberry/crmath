# `crmath::f64::asin_pi` and `acos_pi`, with `const` twins

The arcsine and arccosine of an `f64` divided by pi, `asin(x)/pi` and `acos(x)/pi`, in half-turns in `[-1/2, 1/2]` and `[0, 1]`, correctly rounded to nearest, ties to even. C23 and IEEE 754-2019 call them `asinpi` and `acospi`; Rust's standard library has no equivalent.

Source: [`crates/crmath/src/f64/asin_pi.rs`](../../crates/crmath/src/f64/asin_pi.rs), built on the fast and accurate paths of [`asin` and `acos`](f64-asin-acos.md) in [`asin.rs`](../../crates/crmath/src/f64/asin.rs) and the product by `1/pi` of [`atan_pi`](f64-atan-pi.md).

## Special values

| `x` | `asin_pi` | `acos_pi` |
|---|---|---|
| NaN | `x`, quieted | `x`, quieted |
| `\|x\| > 1`, `±inf` | NaN (domain error) | NaN (domain error) |
| `±0` | `x` | `1/2` |
| `\|x\| < 2^-54` | | `1/2` |
| `1` | `1/2` | `+0` |
| `-1` | `-1/2` | `1` |

For `|x| < 2^-54`, `acos_pi(x) = 1/2 - asin(x)/pi` lies within `2^-54 (1 + 2^-100)/pi < 2^-55.6` of `1/2`, inside the midpoints `2^-55` below it and `2^-54` above, so it rounds to `1/2`.

`asin_pi` is odd and exact only at `x = 0` and `x = ±1`, and `acos_pi` only at `x = 0` and `x = ±1`: by Niven's theorem, `sin(r pi)` for rational `r` is rational only at 0, `±1/2` and `±1`, so for every other `f64` (all rational) the results are irrational, and at `±1/2` they are `±1/6`, `1/3` and `2/3`, not dyadic. So no result is a midpoint between two `f64` values. `asin_pi`'s results are subnormal for `|x|` below about `2^-1020.35` (`pi 2^-1022`), and `asin_pi(±2^-1074)` is `±0`, as `2^-1074/pi` lies below half the least subnormal. `acos_pi`'s results are at least `acos_pi(1 - 2^-53) > 2^-27.7`.

## Method

1. **Branches**, on `|x|`:
   - **Fast path**, `2^-960 <= |x| < 1` for `asin_pi`, `2^-54 <= |x| < 1` for `acos_pi`: `asin`'s fast path gives `P = |x| F(x^2)` for `|x| <= 1/2`, or `P = 2 y F(y^2)` with `y = sqrt((1 - |x|)/2)` above, as an unnormalized double-double. Its small branch holds down to `2^-960`: below `2^-484` the TwoProduct for `x^2` underflows, which moves `F` by under `2^-1072`, and from `2^-960` the products with `|x|` stay exact or normal.
   - **Tiny** `asin_pi`, `0 < |x| < 2^-960`: the accurate path alone, as the fast path's exact products would leave the normal range.
   - **Rare**: the constants above.
2. **Product by `1/pi`**, as in [`atan_pi`](f64-atan-pi.md#method): `P` normalized by FastTwoSum, exactly, then `q = P/pi` as an unnormalized double-double with `|q.lo| < 2^-51.8 |q.hi|`.
3. **Combination** with the exact constants `1/2` and 1 in place of `asin`'s double-doubles `pi/2` and `pi`:

   | | `|x| <= 1/2` | `|x| > 1/2` |
   |---|---|---|
   | `asin_pi(x)` | `±q` | `±(1/2 - q)` |
   | `acos_pi(x)`, `x >= 0` | `1/2 - q` | `q` |
   | `acos_pi(x)`, `x < 0` | `1/2 + q` | `1 - q` |

   Each sum by FastTwoSum on the high parts (the constant is the larger: `q <= 1/6` in the small branch and `q < 1/3` in the large one) and the low part added to its error.
4. **Rounding test** (`f64_if_unambiguous`) on `hi + lo` with the bound `2^-67 |hi|`.
5. Where it fails, about one input in 2^13.4 (2^13.44 and 2^13.29 in `asin_pi`'s branches, 2^13.44 and 2^13.43 in `acos_pi`'s, over inputs uniform in `(-1, 1)`), the **accurate path** (below).

## Hardware paths

The run-time functions use `asin`'s hardware paths and, on AArch64, `atan_pi`'s product by `1/pi` with fused multiply-add. Each fused operation rounds no more than the portable path's operations it replaces, so the same bound holds. On x86 and x86-64, and on WebAssembly with `simd128`, only the hardware's square root is used, which returns the same bits as the portable one, so the run-time functions give the portable path's result for every input. The `const` twins, and the run-time functions on every other target, use the portable path. All are correct roundings wherever the test passes, and each is verified on its own.

## Error analysis

### Fast path

- **`P`** lies within `2^-68.93` of its value, relative, in both branches ([`asin`'s analysis](f64-asin-acos.md#fast-path)); below `2^-55`, the underflow of `x^2`'s low part adds under `2^-1072`.
- **Product**, `q = P/pi` within `2^-103.35` more ([`atan_pi`'s analysis](f64-atan-pi.md#fast-path)), with `|q.lo| < 2^-51.8 |q.hi|`.
- **Combination**, which magnifies `q`'s error by `q/|result|`, as for `asin`: by under 1 for `±q` and for `acos_pi` in the large branch with `x >= 0`, by under `1/2` for `1/2 ∓ q` (`acos_pi` in the small branch) and `1 - q`, and by under 2 for `asin_pi`'s `1/2 - q` (`q < 1/3`, the result above `1/6`). The constants are exact, the FastTwoSum is exact, and the low sum `q.lo + s.lo`, under `2^-50.5 |hi|`, rounds by under `2^-103.5 |hi|`.
- **Rounding test's margin**, `u (|lo| + err)` with `u = 2^-53`: under `2^-103.4 |hi|`.

The bounds are `2^-68.93` (`asin_pi`, small branch), `2^-67.93` (`asin_pi`, large), `2^-69.93` (`acos_pi`, small, and large for `x < 0`) and `2^-68.93` (`acos_pi`, large, `x >= 0`), relative. The bound `2^-67 |hi|` covers each, with room for its own computation (exact: a power of 2 times `hi`).

The unit tests measure each path, for both functions, on 240 000 inputs (those of `asin`'s tests, from `2^-55`, and from `2^-960` up to `2^-55`) against the accurate path's 382-bit value, with the margin: the largest ratio of error to bound is 0.14.

### Accurate path

`asin`'s fixed-point parts ([its accurate path](f64-asin-acos.md#accurate-path), with `N = 2` limbs, 126 fractional bits, then `N = 6`, 382): `asin(|x|) = j pi/32 + σ s`, and the result `m pi/32 ± s`, here formed as `m/32 ± s/pi`. `m/32` is exact. For `j = 0` the scaled branch takes every input down to the least subnormal: `|x| = X 2^-s'` with `X` in `[1/2, 1)` and `s'` up to 1073 (a subnormal significand is normalized first), and `w = X^2 2^-2s'` is then 0 once `2s'` reaches the width.

With `E = F/5 + 16` units, `asin`'s bound (41 at 126 bits, 92 at 382), `s` lies within `E - 3` units, `asin`'s allowance for the multiple of `pi/32` and the shift taken off. `s/pi` is `s` times `1/pi` truncated to `N` limbs: its error is `(E - 3)/pi`, plus under 2 units for the truncated `1/pi` against `s < 2`, plus 1 for its own truncation, plus 1 for the shift to the scale 1 where `m >= 1`: `(E - 3)/pi + 4 <= E`. The code uses `E`.

**Decision.** Decided if the value and the value plus and minus the bound round to the same `f64` with no tie, with subnormal results rounded on the subnormal grid. Every value is at least `1/64` at the scale 1, or at least `1/(2 pi)` at its own scale, so at 126 bits the bound is under `2^-62.6` ulp of the value, and the first level decides every value farther than that from a midpoint; at 382 bits it is under `2^-317.4` ulp. The hardest cases in CORE-MATH's lists lie `2^-59.5` (`asin_pi`) and `2^-62.1` (`acos_pi`) ulp from a midpoint; the latter's value lies just below `1/2`, where the first level's bound is `2^-66.6` ulp, so the first level decides every listed input, and the second is a safeguard. A subnormal result's ulp is coarser than its relative precision, which only widens the margin.

## Verification

The functions have 2^64 inputs each, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision, `mpfr_asinpi` and `mpfr_acospi`), each path on its own.

- Every input of CORE-MATH's lists of worst cases, 58 412 for `asinpi` and 82 380 for `acospi`, subnormal results among them (`crmath-verify worst <asinpi.wc> f64::asin_pi f64::asin_pi_const`, and likewise for `acos_pi`). No mismatch.
- 2^32 pseudo-random inputs for each of the four entry points (`crmath-verify random <count> ...`), folded into `[-1, 1]` as for [`asin`](f64-asin-acos.md#verification). No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, `1/2` among them, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, 2^24 random inputs and the 128 hardest listed cases of each (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the digest of its run-time function.
- `const` evaluation of `asin_pi_const` and `acos_pi_const` on 8192 sampled inputs, folded into `[-1, 1]`, matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values; MPFR's results on both sides of the thresholds `2^-54`, `2^-960` and `1/2`, at the first, middle and last of the accurate path's splits, next to 1, at subnormal results and the boundary of the normal range, and at the three hardest of CORE-MATH's worst cases, for both signs, both entry points and the accurate path at both precisions; that the fast path's error, on each path and for both functions, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; that the 126-bit value lies within its bound of the 382-bit one, divided by `pi` or not, down to the least subnormal; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
