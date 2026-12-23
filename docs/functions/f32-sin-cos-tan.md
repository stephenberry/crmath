# `crmath::f32::sin`, `cos`, `tan` and `sin_cos`, with `const` twins

The sine, cosine and tangent of an angle in radians, each correctly rounded to nearest, ties to even. `sin_cos` returns both the sine and the cosine.

Source: [`crates/crmath/src/f32/trig.rs`](../../crates/crmath/src/f32/trig.rs), shared with the [`pi` forms](f32-sin-pi-cos-pi-tan-pi.md). Tables: [`tools/gen/sollya/trigf.sollya`](../../tools/gen/sollya/trigf.sollya).

## Special values

| `x` | `sin` | `cos` | `tan` |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | `x`, quieted |
| `±inf` | NaN, `0x7fc0_0000` (domain error) | the same | the same |
| `±0` | `x` | `1` | `x` |
| `\|x\| < 2^-12` | `x` | `1` | `x` |

The last row: `x - sin(x)` is about `x^3 / 6`, under a quarter of the spacing of `f32` values just below `|x|` when `|x| < 2^-11.2`; `1 - cos(x)` is under `x^2 / 2 <= 2^-25`, half the spacing just below 1; and `tan(x) - x` is about `x^3 / 3`, under half the spacing above `|x|` for `|x| < 2^-12`.

`sin` and `tan` are odd and `cos` is even. Exact results: only at `x = 0`, since the sine, cosine and tangent of a nonzero algebraic number are transcendental (Lindemann–Weierstrass), and every `f32` is rational. For the same reason no result is halfway between two `f32` values.

Every result on the general path is a normal `f32`: the reduction below never leaves less than `2^-29.86` of a step of `pi/32`, so `|sin(x)|` and `|cos(x)|` are at least `2^-33.2` and `|tan(x)|` lies between `2^-33.2` and `2^30`. No result overflows.

## `sin_cos`

`sin_cos(x)` is exactly `(sin(x), cos(x))` for every `x`. It computes the reduction and the polynomials in the reduced argument once and then runs the same code as `sin` and `cos` for each value, rounding test and accurate path included, so the results cannot differ. The digests confirm it on all 2^32 inputs on every target: `f32::sin_cos.0` and `.1` have the digests of `f32::sin` and `f32::cos`.

## Method

1. **Reduction**, `|x| < 2^16` (Cody–Waite). `u = 32 x / pi`, `k = round(u)` from the bits of `RN(x RN(32/pi)) + 1.5 * 2^52`, `j = k mod 64`, and `d = ((x C1 - k) + x C2) + x C3` with `32/pi = C1 + C2 + C3` to 2^-114.45, `C1` and `C2` of 29 bits. `x C1` and `x C2` are exact, and so is `x C1 - k`: for `k = 0` trivially, and otherwise `|x| >= 2^-5`, so `x C1` and `k` are multiples of `2^(e - 48) >= 2^-53` (with `x = m 2^(e - 23)`) and their difference is below 1. The two additions cost 2^-53 of `d` each, and `x C3` and the split's own error under `2^-93` absolute, under 2^-63 of `|d| >= 2^-29.86` (see below). Then `t = d RN(pi/32)`.
2. **Reduction**, `|x| >= 2^16` (Payne–Hanek). `|x| = m 2^(e - 23)` with `m` the 24-bit integer significand, and `u = 32 |x| / pi`. The bits of `1/pi` above `2^-(e - 23)` contribute only multiples of 64 to `u`, so the 128 bits from there down (a window into a table of `1/pi` in 64-bit words) give `frac(|x| / (2 pi)) ~ (m W mod 2^128) / 2^128`: one 24-by-128-bit integer product. Its top 6 bits, rounded, are `j = round(u) mod 64`, and the 122 bits below, read as a signed fraction, are `d = u - round(u)` with `|d| <= 1/2`. The bits of `1/pi` beyond the window add less than `m` units of `2^-128` to the fraction, under `2^-98` in `u`.
   `t = d pi/32`, from the two 64-bit words of `d` converted to binary64 and scaled by `RN(pi)/32 2^-64` and `2^-128`. An exhaustive scan of all `f32` at least `pi/64` finds `|d| >= 2^-29.86` (at `x = 4.8307368e27`, `0x6d79be45`), so `|d| >= 2^98` units, and the low word, below `2^-34` of `t`, costs nothing.
   For `x < 0`, `j` and `t` are negated. Both reductions are exactly odd in `x`, and so is the rest of the fast path (the table has `S[64 - i] = -S[i]` exactly), so `sin` and `tan` need no sign applied to its result.
3. `sin(x) = sin(pi j/32 + t) = S[j] cos(t) + S[j + 16] sin(t)`, with `S[i] = sin(pi i/32)` from a 64-entry table (`S[0]`, `S[16]`, `S[32]` and `S[48]` exact). `cos` uses index `j + 16`, which turns the same sum into `cos(pi j/32 + t)`.
4. **Fast path**, binary64: `sin(t) ~ t + t z ps(z)` and `cos(t) ~ 1 + z pc(z)` with `z = t^2` and degree-2 polynomials `ps` and `pc` (degree 7 and 6 in `t`), and `y = (S + C t) + ((C t z) ps + (S z) pc)` with `S` and `C` the high words of the two table entries. `tan` divides the two sums.
5. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`.
6. **Accurate path** (cold), for every `|x|`, with the sign applied after: the product with a 192-bit window of `1/pi`, `d` to 128 bits and `t` in double-double, degree-13 and degree-12 polynomials for `sin(t)` and `cos(t)` in double-double, the table entries in double-double, and for `tan` a double-double division. The result is rounded with the low word breaking ties.

## Hardware path

On AArch64, `sin`, `cos`, `tan` and `sin_cos` run the same algorithm with the hardware's fused multiply-add: `k` from the exact product `x RN(32/pi)`, the same exact `x C1 - k`, `t` with fewer roundings, and the polynomials and the sum with fewer roundings, so every bound below holds for it too. The `const` twins and every other target run the portable path. Both paths are verified separately.

## Error analysis

With `R` the true result `sin(pi j/32 + t)` (or the cosine, at `j + 16`): when `S` and `C t` have opposite signs the sum cancels, but by little: `|S| + |C t| <= 3 R`, the worst case at `j = 1`, `t = -pi/64`. For `j = 0` or 32, `S = 0` and `R = |sin(t)|`, so nothing cancels. Also `|t| <= 1.0004 R`, so a relative error in `t` reaches the result at most unchanged.

| Quantity | Bound, relative to `R` | Source |
|---|---|---|
| `t`, Cody–Waite: the two additions, `x C3` and the split, `RN(pi/32)` (2^-54.6), the product | under 3.4 × 2^-53 | |
| `t`, Payne–Hanek: the high word's conversion, its product with the scale, `RN(pi)` (2^-54.6), the sum, the window | under 3.4 × 2^-53 | |
| `S` and `C`, rounded to binary64 | 2^-53 (`\|S\| + \|C t\|`), under 3 × 2^-53 | |
| Polynomials: `sin(t)` 2^-60.02, `cos(t)` 2^-56.86 | under 3 × 2^-56.86 | Sollya `supnorm` (rigorous) |
| `C t`, `S + C t` and the final addition | under 3.1 × 2^-53 | |
| The terms in `z`, below 2^-8 of `R` | under 0.02 × 2^-53 | |
| **Fast path total**, `sin` and `cos` | **under 2^-49.6** | the test uses ε = 2^-47 |
| **Fast path total**, `tan` | **under 2^-48.5** | two quotients' errors and the division |
| Accurate `t`: the window, `d` to 128 bits (2^-98.1 of `d`), 106 bits kept, the product with `pi/32` | under 2^-98 | |
| Accurate polynomials: `sin(t)` 2^-113.98, `cos(t)` 2^-110.09 | | Sollya `supnorm` |
| Double-double evaluation and table entries, times the cancellation factor 3 | under 2^-98.4 | operation bounds in `common/dd.rs` |
| **Accurate path total**, `sin` and `cos` | **under 2^-96** | |
| **Accurate path total**, `tan` | **under 2^-95** | the division adds `14 * 2^-106` |

As for the other functions, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::sin f32::sin_const f32::cos f32::cos_const f32::tan f32::tan_const`): no mismatch. 6153 s for the six paths on 8 cores of a 10-core Apple M1 Max shared with another heavy job (about 3700 s on the idle machine), most of it in MPFR's own reduction of large arguments.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime.
- Each run-time function has the same digest over all 2^32 inputs as its `const` twin, on AArch64 where the paths differ, and `sin_cos`'s two values have the digests of `sin` and `cos`, on both paths.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check special values, the threshold at `2^-12`, and MPFR's results at `f32::MAX`, at the input closest to a multiple of `pi/32`, and at `RN(pi)` and `RN(pi/2)`.

## Exception table

None.
