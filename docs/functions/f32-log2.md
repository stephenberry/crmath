# `crmath::f32::log2` and `log2_const`

The base-2 logarithm, correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/log.rs`](../../crates/crmath/src/f32/log.rs), shared with [`ln` and `log10`](f32-ln-log10.md). Tables: [`tools/gen/sollya/log2f.sollya`](../../tools/gen/sollya/log2f.sollya), with the reduction in [`logtab.sollya`](../../tools/gen/sollya/logtab.sollya).

## Special values

| `x` | Result |
|---|---|
| NaN | `x`, quieted |
| `±0` | `-inf` |
| `x < 0`, including `-inf` and `-subnormal` | NaN, `0x7fc0_0000` (domain error) |
| `+inf` | `+inf` |
| `2^k` | `k`, exact (`+0` for `x = 1`) |

Exact results: only at powers of two. For any other positive `f32` `x`, `log2(x)` is irrational, so no result is exact or halfway between two `f32` values. No result overflows or underflows: `|log2(x)| <= 149`, and for `x != 1`, `|log2(x)| >= -log2(1 - 2^-24) ≈ 8.6e-8`.

## Method

1. Write `x = 2^e * m` with `m = 1 + frac/2^23` in `[1, 2)`. Subnormal inputs are normalized on a cold path, with the special values, so the fast path takes `e` and `frac` straight from the bits. Powers of two need no special case: `z = 0` and `L[0] = 0`, so `y = E` exactly (`+0` for `x = 1`), which the rounding test passes as it stands.
2. The leading 7 bits of `frac` give `i`. `R[i] ≈ 1/m` lies on a 2^-24 grid, so `m * R[i]` has at most 49 significant bits and `z = m * R[i] - 1` is exact, with `z` in `[-2^-8, 2^-7]`.
3. `log2(x) = E + L[i] + log2(1 + z)`. For `i >= 53` (`m` above about `sqrt(2)`), `E = e + 1` and `L[i] = -log2(R[i]) - 1`; otherwise `E = e` and `L[i] = -log2(R[i])`. This keeps `|L[i]| <= 1/2`, and makes `R[0] = 1` and `R[127] = 1/2` give `L = 0`, so inputs near 1 (on either side) compute `log2(1 + z)` directly, with no cancellation.
4. **Fast path**, binary64: `y = (E + L[i].hi) + z p(z)` with `p` of degree 5 (`z p(z)` of degree 6), evaluated by Estrin's scheme. `E + L[i].hi` is ready long before the polynomial, so it is added last.
5. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`. Every result is a normal `f32`, or exactly `+0` for `x = 1`.
6. **Accurate path** (cold): `z p(z)` of degree 11 with double-double leading coefficients, `L[i]` in double-double, sums in double-double, rounded with the low word breaking ties.

## Hardware path

On AArch64, `log2` runs the same algorithm with the hardware's fused multiply-add. The reduced argument is the same exact value, and the polynomial is evaluated with fewer roundings, so every bound below holds for it too. `log2_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

| Quantity | Bound | Source |
|---|---|---|
| Fast polynomial, relative to `log2(1 + z)` | 2^-52.05 | Sollya `supnorm` (rigorous) |
| `L[i].hi`, relative to `L[i]` | 2^-53 | correctly rounded by Sollya |
| Estrin evaluation, `E + L[i].hi`, final addition | a few × 2^-53 of the terms they touch | `E + L[i].hi` is exact when `E = 0` |
| Cancellation | at most a factor of 2 | `\|log2(1 + z)\| < \|L[i]\|/2` when `L[i] != 0`; `E + L[i]` has the sign of `E` and magnitude at least 1/2 |
| **Fast path total**, relative to the result | **under 2^-49** | the test uses ε = 2^-47 |
| Accurate polynomial, relative | 2^-93.89 | Sollya `supnorm` |
| **Accurate path total**, relative | **under 2^-92** | |

As for `exp2`, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::log2 f32::log2_const`): no mismatch. 881 s on a 10-core Apple M1 Max.
- Output digest over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime (103 s at opt-level 0, 58 s with Cranelift, 49 s single-threaded on wasm32, for both paths).
- `log2` and `log2_const` have the same digest over all 2^32 inputs, on AArch64 where the paths differ.
- `const` evaluation of `log2_const` on 8192 sampled inputs matches `log2` at run time (`tests/const_eval.rs`).

## Exception table

None.
