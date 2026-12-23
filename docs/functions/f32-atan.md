# `crmath::f32::atan` and `atan_pi`, with `const` twins

The arctangent in radians, and in half-turns (`atan(x)/pi`, IEEE 754's `atanPi`), each correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/inv_trig.rs`](../../crates/crmath/src/f32/inv_trig.rs), shared with [`asin` and `acos`](f32-asin-acos.md). Tables: [`tools/gen/sollya/invtrigf.sollya`](../../tools/gen/sollya/invtrigf.sollya).

## Special values

| `x` | `atan` | `atan_pi` |
|---|---|---|
| NaN | `x`, quieted | `x`, quieted |
| `±inf` | `±pi/2`, rounded | `±1/2` |
| `±0` | `x` | `x` |
| `±1` | | `±1/4` |
| `\|x\| < 2^-12` | `x` | |
| `0 < \|x\| < 2^-124` | | `x/pi`, rounded |

The `|x| < 2^-12` row: `x - atan(x) < |x|^3/3`, under half the spacing of `f32` values below `|x|` there (a quarter of the spacing above when `|x|` is a power of 2). The last row: `atan(x)/pi` is within `x^2/3` of `x/pi`, relative, and no `x/pi` lies close enough to a midpoint for that to matter (see `tiny_over_pi` in the source).

Both functions are odd. `atan(x)` rounds to `±pi/2` rounded (`0x3fc9_0fdb`, above `pi/2`) from `|x| >= 62919776` (`2^25.91`), where `1/|x|` falls under the distance from `pi/2` down to the midpoint below that `f32`; `atan_pi(x)` rounds to `±1/2` from `|x| >= 21361416` (`2^24.35`).

Exact results: `atan` only at 0 (Lindemann–Weierstrass, as for [`asin`](f32-asin-acos.md)). `atan(x)/pi` is rational only where `tan(pi r) = x` for a rational `r`, which by Niven's theorem for the tangent means `x` is 0 or `±1`: the results 0 and `±1/4` are exact, and `±1/2` at the infinities. No other result is halfway between two `f32` values.

Every result on the general path is a normal `f32`: `|atan(x)| >= atan(2^-12)`, and the `pi` form's is at least `atan(2^-124)/pi > 2^-126`.

## Method

1. **Anchor.** A table of 353 bytes, indexed by the exponent and the leading 5 significand bits of `|x|` (one cell per 1/32 of each binade from `2^-6` to `2^5`, cell 0 also below, and one cell for everything from `2^5` up), gives an anchor `a`: `k/16` (side 0) or `16/k` (side 1, infinity for `k = 0`), with `k` in `0..=16`, chosen for each cell to minimize `|t|` below. Its sign is `x`'s.
2. `atan(x) = atan(a) + atan(t)` with `t = (x - a)/(1 + a x)`, computed as `t = (p x - q)/(q x + p)` with `(p, q) = (1, a)` on side 0 and `(1/a, 1)` on side 1. Over every cell, `|t| <= 0.03205...`, under 2^-4.963.
3. **Exact numerator and denominator.** Side 0 serves only `|x| < 2` and side 1 only `|x| >= 1/2` (`k >= 1` only below `2^5`). On side 0 with `k >= 1`, `|x| >= 2^-5`, so `x` is a multiple of `2^-28`, `a x` of `2^-32`, and `x - a` and `1 + a x` are multiples of `2^-32` below 3: at most 34 bits. On side 1 with `k >= 1`, `x` is a multiple of `2^-24`, `x/16` of `2^-28`, and `(k/16) x - 1` and `x + k/16` are below 33: at most 34 bits. With `k = 0` they are `x` and 1, or -1 and `x`. So `t` has a single rounding, the division's.
4. `atan(t) ~ t + t z q(z)` with `z = t^2` and a degree-3 polynomial `q` (degree 9 in `t`), and `y = (RN(atan(a)) + t) + (t z) q`. For `atan_pi`, `y RN(1/pi)`.
5. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`.
6. **Accurate path** (cold), for `|x|`, with the sign applied after: `y0` from the portable fast path, then one Newton step on `f(y) = sin(y) - |x| cos(y)`, `y1 = y0 - f(y0)/f'(y0)` with `f' = cos(y) + |x| sin(y)`, the sine and cosine of `y0` in double-double from the [trigonometric functions' kernel](f32-sin-cos-tan.md), and `|x| cos(y0)` and the difference in double-double. For `atan_pi`, the product with `1/pi` in double-double. The result is rounded with the low word breaking ties.

## Hardware path

On AArch64, the run-time functions run the same algorithm with the hardware's fused multiply-add. The products in `t` are exact either way, so `t` is the same; the polynomial and the final sum have fewer roundings, so every bound below holds for it too. The `const` twins and every other target run the portable path. Both paths are verified separately.

## Error analysis

With `u = 2^-53`, `R = atan(x) = atan(a) + T`, `T = atan(t)` for the exact `t`, and the cancellation factor `K = (|atan(a)| + |T|)/|R|`, under 2.997 over every cell (the worst at `|x| = 2^-5` with `a = 1/16`; `K = 1` wherever `t >= 0`, and on side 1 `K < 1.06`). `|t| <= 1.00035 |T|`.

| Quantity | Bound, relative to `R` | Source |
|---|---|---|
| `RN(atan(a))`, and `t`'s rounding | `u (\|atan(a)\| + 1.00035 \|T\|)/R <= 1.0004 K u` | |
| `RN(atan(a)) + t` | `1.0004 K u` | |
| The terms in `z`, below `0.00035 \|t\|`: their roundings and the polynomial's 2^-61.91 of `T` | under 0.02 u | Sollya `supnorm` (rigorous) |
| The final sum | u | |
| **Fast path total**, `atan` | **under 7.02 u = 2^-50.19** | the test uses ε = 2^-47 = 64 u |
| **Fast path total**, `atan_pi` | **under 8.6 u = 2^-49.9** | the product with `RN(1/pi)` adds 1.56 u |
| Accurate `y0`: as the fast path | under 2^-50 | |
| Newton step: `f(y0)/f'(y0)` is exactly `tan(y0 - R)`, so what remains is `(y0 - R)^3/3` | under 2^-150 | |
| `f(y0)`'s error over `f'(y0)`: `sin(y0)` and `cos(y0)` to 2^-97.9 relative and 2^-104.2 absolute (none for `j = 0`) give at most `2^-97.9 sin(y0 + R) + 2^-103.7` absolute, and `f' >= 0.99/cos(R)` | under 2^-96.6 | [`sin` error analysis](f32-sin-cos-tan.md#error-analysis) |
| The correction's own roundings (`f` to binary64, `f'`, the division: `3 u` of a correction under 2^-50 `R`) | under 2^-101 | |
| **Accurate path total**, `atan` | **under 2^-96** | |
| **Accurate path total**, `atan_pi` | **under 2^-95.9** | the product with `1/pi` adds `8 * 2^-106` |

The second accurate-path row is why the step suits every `x`, even where `cos(y0)` is tiny: the error of `|x| cos(y0)` is divided by `f'`, which grows with `|x|` in the same way.

As for the other functions, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::atan f32::atan_const f32::atan_pi f32::atan_pi_const`): no mismatch. 1238 s for the four paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3, with Cranelift, and on wasm32 under wasmtime, and at opt-level 0 on the sampled digests.
- Each run-time function has the same digest over all 2^32 inputs as its `const` twin, on AArch64 where the paths differ.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check special values, the thresholds at `2^-12` and `2^-124`, subnormal results of `atan_pi`, the anchor table's range, and MPFR's results at `1/2`, just above it, `1 - 2^-24`, `1/4`, `RN(1/sqrt(2))` and `2^23 + 1`.

## Exception table

None.
