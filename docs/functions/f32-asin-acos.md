# `crmath::f32::asin`, `acos`, `asin_pi` and `acos_pi`, with `const` twins

The arcsine and arccosine in radians, and in half-turns (`asin(x)/pi` and `acos(x)/pi`, IEEE 754's `asinPi` and `acosPi`), each correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/inv_trig.rs`](../../crates/crmath/src/f32/inv_trig.rs), shared with [`atan`](f32-atan.md). Tables: [`tools/gen/sollya/invtrigf.sollya`](../../tools/gen/sollya/invtrigf.sollya).

## Special values

| `x` | `asin` | `acos` | `asin_pi` | `acos_pi` |
|---|---|---|---|---|
| NaN | `x`, quieted | the same | the same | the same |
| `\|x\| > 1`, `±inf` | NaN, `0x7fc0_0000` (domain error) | the same | the same | the same |
| `±0` | `x` | `pi/2`, rounded | `x` | `1/2` |
| `1` | `pi/2`, rounded | `+0` | `1/2` | `+0` |
| `-1` | `-pi/2`, rounded | `pi`, rounded | `-1/2` | `1` |
| `\|x\| < 2^-12` | `x` | | | |
| `0 < \|x\| < 2^-124` | | | `x/pi`, rounded | |

The `|x| < 2^-12` row: `asin(x) - x < |x|^3/6 (1 + 2^-20)`, under half the spacing of `f32` values above `|x|` there. The last row: `asin(x)/pi` is within `x^2/6` of `x/pi`, relative, and no `x/pi` lies close enough to a midpoint for that to matter (see `tiny_over_pi` in the source).

`asin` and `asin_pi` are odd; `acos(-x) = pi - acos(x)` and `acos_pi(-x) = 1 - acos_pi(x)`.

Exact results: `asin` only at 0 and `acos` only at 1, since the sine and cosine of a nonzero algebraic number are transcendental (Lindemann–Weierstrass). `asin(x)/pi` is rational only where `sin(pi r) = x` for a rational `r`, which by Niven's theorem means `x` is 0, `±1/2` or `±1`: the results 0 and `±1/2` are exact, and `±1/6` is not a dyadic rational, so it is neither exact nor a midpoint. Likewise `acos_pi` is exact only at 0, 1 and -1 (`1/2`, 0 and 1), `1/3` and `2/3` at `±1/2` being neither. No other result is halfway between two `f32` values.

Every result on the general path is a normal `f32`: `|asin(x)| >= 2^-12`, `acos(x) >= acos(1 - 2^-24) > 2^-11.5`, and the `pi` forms' results are at least `2^-124/pi > 2^-126`.

## Method

1. **Reduction** to `asin(a)` with `0 <= |a| <= 1/2`. For `|x| <= 1/2`, `a = x` and `z = RN(x^2)`. For `|x| > 1/2`, `z = (1 - |x|)/2`, exact (Sterbenz's lemma, then a halving), and `a = RN(sqrt(z))`, by the hardware square root where the run-time functions have one (AArch64, x86, x86-64, and WebAssembly with `simd128`) and otherwise by the crate's integer square root, which returns the same correctly rounded value. Then `asin(|x|) = pi/2 - 2 asin(a)` and `acos(|x|) = 2 asin(a)`.
2. `asin(a) ~ a w` with `w = 1 + z p(z)` and a degree-10 polynomial `p` (degree 23 in `a`), by Estrin's scheme. For `|x| > 1/2`, `z` is exactly `a^2` for the exact square root, so the rounding of `a` is a common factor and costs only its own 2^-53.
3. The result is `y = c0 + (m a) w`, with:

   | | `|x| <= 1/2` | `x > 1/2` | `x < -1/2` |
   |---|---|---|---|
   | `asin` | `0`, `1` | `pi/2`, `-2` | `-pi/2`, `2` |
   | `acos` | `pi/2`, `-1` | `0`, `2` | `pi`, `-2` |

   The constants are `RN(pi)/2` and `RN(pi)`. The `pi` forms use `c0/pi`, exact (`0`, `±1/2`, `1`), and `m RN(1/pi)`.
4. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`.
5. **Accurate path** (cold). `a` in double-double (for `|x| > 1/2`, `RN(sqrt(z))` corrected by `(z - hi^2)/(2 hi)` with `hi^2` exact), and `y0 ~ asin(a)` recomputed by the portable fast path. One Newton step `y1 = y0 - (sin(y0) - a)/cos(y0)`, with the sine and cosine of `y0` in double-double from the [trigonometric functions' kernel](f32-sin-cos-tan.md) (`j = round(32 y0/pi)`, `t = y0 - j pi/32`). Then `c0 + m y1` in double-double, multiplied by `1/pi` in double-double for the `pi` forms, and rounded with the low word breaking ties.

## Hardware path

On AArch64, the run-time functions run the same algorithm with the hardware's fused multiply-add and square root. Both reductions are computed and one selected, so the range of `|x|` costs no branch. The square root is correctly rounded on both paths, so `a` is the same, and the polynomial and the final sum have fewer roundings, so every bound below holds for it too. Both paths are verified separately.

On x86 and x86-64 (SSE2 `sqrtsd`), and on WebAssembly with `simd128` (`f64x2.sqrt`), the run-time functions run the portable path with the hardware square root in place of the integer one. Every other operation is the portable path's, in the same order, and the square roots agree bit for bit, so the results are the portable path's for every input; the integer square root alone costs about as much as the rest of the fast path. The `const` twins and every other target run the portable path.

## Error analysis

With `u = 2^-53`, `R` the true result and `A = asin(a)` for the exact `a`:

| Quantity | Bound | Source |
|---|---|---|
| Polynomial, relative to `A` | 2^-51.92 (2.11 u) | Sollya `supnorm` (rigorous) |
| `w`: `z`'s rounding (`\|x\| <= 1/2`), `p` and `z p` (both scaled by `z p <= 0.048`), and `1 + z p` | under 1.3 u | |
| `a`'s rounding (`\|x\| > 1/2`) | u | |
| `m RN(1/pi)` and its product with `a` (`pi` forms) | 1.56 u | `RN(1/pi)` is within 0.56 u |
| The product `(m a) w` (fused on AArch64) | u | |
| `m A` in all | under 6.97 u relative | |
| `c0` rounded (radians): `RN(pi)/2` and `RN(pi)` | 0.53 u of `R`, 1.05 u for `asin` at `\|x\| > 1/2` | `R >= pi/6` there |
| Cancellation in `c0 + m A` | `\|m A\| <= 2 R` | `asin` at `\|x\|` just above `1/2`: `2 A = pi/3`, `R = pi/6` |
| The final sum | u | |
| **Fast path total** | **under 15 u = 2^-49.09** (`asin_pi` for `\|x\| > 1/2`; `asin` 12.9 u; `acos` and `acos_pi` under 7 u) | the test uses ε = 2^-47 = 64 u |
| Accurate `y0`: as the fast path | under 2^-50 relative to `A` | |
| Newton step: what remains, `tan(A) e^2/2` for `y0`'s error `e` | under 2^-99.7 relative | `A <= pi/6` |
| `sin(y0)`, `cos(y0)`: kernel 2^-98.4, reduction 2^-104.2 absolute (none for `j = 0`, and `sin(y0) > 0.049` otherwise) | under 2^-97.9 relative | [`sin` error analysis](f32-sin-cos-tan.md#error-analysis) |
| The correction: its numerator's error over `cos(y0) >= 0.866`, and its roundings (`r` to binary64, `cos(y0)`, the division: `3 u` of a correction under 2^-48 `A`) | under 2^-97.3 relative to `A` | |
| `a` in double-double | 2^-104 | |
| `c0 + m y1`, with `\|m A\| <= 2 R`, and `1/pi` | under 2^-95.5 | operation bounds in `common/dd.rs` |
| **Accurate path total** | **under 2^-95** | |

As for the other functions, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::asin f32::asin_const f32::acos f32::acos_const f32::asin_pi f32::asin_pi_const f32::acos_pi f32::acos_pi_const`): no mismatch. 1988 s for the eight paths on 8 cores of a 10-core Apple M1 Max (`asin` 95 s, `acos_pi_const` the longest at 577 s).
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3, with Cranelift, and on wasm32 under wasmtime, and at opt-level 0 on the sampled digests.
- Each run-time function has the same digest over all 2^32 inputs as its `const` twin, on AArch64 where the paths differ, and on x86-64 (under Rosetta) and on wasm32 with `simd128` (under wasmtime) where only the square root differs. The unit tests compare the hardware square root with the integer one on a sample of binary64 values.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check special values, the thresholds at `2^-12` and `2^-124`, subnormal results of the `pi` forms, and MPFR's results at `1/2`, just above it, `1 - 2^-24`, `1/4` and `RN(1/sqrt(2))` (where `asin_pi` and `acos_pi` round to `1/4`).

## Exception table

None.
