# `crmath::f32::ln` and `log10`, with `ln_const` and `log10_const`

The natural and base-10 logarithms, correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/log.rs`](../../crates/crmath/src/f32/log.rs), shared with [`log2`](f32-log2.md). Tables: [`tools/gen/sollya/lnf.sollya`](../../tools/gen/sollya/lnf.sollya), [`tools/gen/sollya/log10f.sollya`](../../tools/gen/sollya/log10f.sollya), and the reduction table `R` from [`logtab.sollya`](../../tools/gen/sollya/logtab.sollya), shared with `log2`.

## Special values

| `x` | Result |
|---|---|
| NaN | `x`, quieted |
| `±0` | `-inf` |
| `x < 0`, including `-inf` and `-subnormal` | NaN, `0x7fc0_0000` (domain error) |
| `+inf` | `+inf` |
| `1` | `+0` |

Exact results: `ln` only at `x = 1`, since `ln(x)` is transcendental for every other `f32`. `log10` at `x = 10^k` for `k` in `0..=10`, the powers of ten an `f32` holds exactly; `log10(x)` is irrational for every other positive `f32`. The exact cases need no special handling: `x = 1` gives `y = +0` exactly, and an exact nonzero result is as far from a midpoint as a value can be, so the rounding test passes and returns it. No result overflows or underflows: `|ln(x)| <= 103.3`, and for `x != 1`, `|log_b(x)| >= -log_b(1 - 2^-24)`, at least `2.5e-8` for `log10`.

## Method

The same as [`log2`](f32-log2.md), with base-`b` tables:

1. `x = 2^e * m`, `i` from the leading 7 bits of the fraction, `z = m * R[i] - 1` exact, with `z` in `[-2^-8, 2^-7]`. Subnormal inputs are normalized on a cold path, with the special values.
2. `log_b(x) = E log_b(2) + L[i] + log_b(1 + z)`. For `i >= 53`, `E = e + 1` and `L[i] = -log_b(R[i]) - log_b(2)`; otherwise `E = e` and `L[i] = -log_b(R[i])`. So `|L[i]| <= log_b(2)/2`, and inputs near 1 on either side have `L = 0` and compute `log_b(1 + z)` directly.
3. **Fast path**, binary64: `y = (E log_b(2) + L[i].hi) + z p(z)` with `z p(z)` of degree 6, evaluated by Estrin's scheme.
4. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`.
5. **Accurate path** (cold): `z p(z)` of degree 11 with double-double leading coefficients, `L[i]` and `log_b(2)` in double-double, sums in double-double, rounded with the low word breaking ties.

## Hardware path

On AArch64, `ln` and `log10` run the same algorithm with the hardware's fused multiply-add. The reduced argument is the same exact value, and the polynomial is evaluated with fewer roundings, so every bound below holds for them too. `ln_const`, `log10_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

| Quantity | Bound | Source |
|---|---|---|
| Fast polynomial, relative to `log_b(1 + z)` | 2^-52.13 (`ln`), 2^-52.09 (`log10`) | Sollya `supnorm` (rigorous) |
| `E log_b(2) + L[i].hi` | four roundings: `log_b(2)`, the product, `L[i]`, the sum | each 2^-53 of the term it touches |
| Estrin evaluation, final addition | a few × 2^-53 of the terms they touch | |
| Cancellation | each rounding costs at most six units of 2^-53 of the result | `\|log_b(1 + z)\| < \|L[i]\|/2` when `L[i] != 0`; `E log_b(2) + L[i]` has the sign of `E` and magnitude at least `log_b(2)/2` |
| **Fast path total**, relative to the result | **under 2^-49** | the test uses ε = 2^-47 |
| Accurate polynomial, relative | 2^-94.01 (`ln`), 2^-95.13 (`log10`) | Sollya `supnorm` |
| **Accurate path total**, relative | **under 2^-92** | |

As for `log2`, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::ln f32::ln_const f32::log10 f32::log10_const`): no mismatch. 515 s for `ln` and `ln_const`, 1327 s for `log10` and `log10_const`, on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime (for both paths: `ln` 78 s at opt-level 0, 56 s with Cranelift, 49 s single-threaded on wasm32; `log10` 71 s, 54 s and 48 s).
- Each run-time function has the same digest over all 2^32 inputs as its `const` twin, on AArch64 where the paths differ.
- `const` evaluation of each `_const` function on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`).

## Exception table

None.
