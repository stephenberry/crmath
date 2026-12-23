# `crmath::f32::cbrt` and `cbrt_const`

The cube root, correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/cbrt.rs`](../../crates/crmath/src/f32/cbrt.rs). Tables: [`tools/gen/sollya/cbrtf.sollya`](../../tools/gen/sollya/cbrtf.sollya), and the reduction table `R` from [`logtab.sollya`](../../tools/gen/sollya/logtab.sollya), shared with the logarithms.

## Special values

| `x` | Result |
|---|---|
| NaN | `x`, quieted |
| `±0` | `x` |
| `±inf` | `x` |

`cbrt(-x) = -cbrt(x)` for every `x`. No result overflows or underflows: results lie between `2^-49.7` and `2^42.7` in magnitude.

Exact results: `x = y^3` for an `f32` `y`, which needs at most 8 significant bits for its cube to fit in 24 (for example `cbrt(27) = 3`, `cbrt(-0.125) = -0.5`, `cbrt(2^-147) = 2^-49`). The exact cases need no special handling: an exact `f32` value is as far from a midpoint as a value can be, so the rounding test passes and returns it. No result is halfway: a midpoint between two `f32` values has 25 significant bits, so its cube has at least 73 and is not an `f32`.

## Method

1. `|x| = 2^e * m` with `m` in `[1, 2)` (subnormal inputs normalized on a cold path with the special values), and `e = 3q + r` with `r` in `0..3`, found without division: `n = e + 153` lies in `[4, 280]`, and `(n * 21846) >> 16 = floor(n/3)` for `n < 2^15`.
2. The reduction of the logarithms: `i` from the leading 7 fraction bits of `m`, and `z = m R[i] - 1` exact, with `z` in `[-2^-8, 2^-7]`.
3. `cbrt(|x|) = 2^q * 2^(r/3) * R[i]^(-1/3) * (1 + z)^(1/3)`. `s = CI[i].hi * (CR[r].hi * ±2^q)`, where the sign and `2^q` are added to the bits of `CR[r].hi` (`|q| <= 50`, so this is exact).
4. **Fast path**, binary64: `y = (s + (s z)(c1 + c2 z)) + (s z z^2)(c3 + c4 z + c5 z^2)`, the degree-5 polynomial for `(1 + z)^(1/3)` times `s`, grouped so that every term is ready three operations after `z`.
5. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`. Every result is a normal `f32`.
6. **Accurate path** (cold): the degree-10 polynomial in double-double, times `CR[r] * CI[i]` in double-double, scaled by `±2^q`, rounded with the low word breaking ties.

## Hardware path

On AArch64, `cbrt` runs the same algorithm with the hardware's fused multiply-add: the same exact `z` and the same `s`, and the polynomial with fewer roundings, so every bound below holds for it too. `cbrt_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

Nothing cancels: every term of `y` has the sign of `s`, and the polynomial's terms after the first are below `2^-8.5` of it.

| Quantity | Bound, relative to the result | Source |
|---|---|---|
| Fast polynomial, relative to `(1 + z)^(1/3)` | 2^-54.6 | Sollya `supnorm` (rigorous) |
| `s`: `CI[i].hi`, `CR[r].hi`, their product | three roundings, 3 × 2^-53 | |
| `s + (s z)(c1 + c2 z)`, the final addition | 2^-53 each | |
| Roundings inside the terms in `z` | under 2^-60 | terms below 2^-8.5 of `s` |
| **Fast path total** | **under 2^-50.5** | the test uses ε = 2^-47 |
| Accurate polynomial, relative | 2^-97.67 | Sollya `supnorm` |
| Tables and double-double arithmetic | under 2^-100 | operation bounds in `common/dd.rs` |
| **Accurate path total** | **under 2^-96** | |

The accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::cbrt f32::cbrt_const`): no mismatch. 590 s for both paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime.
- `cbrt` has the same digest over all 2^32 inputs as `cbrt_const`, on AArch64 where the paths differ.
- `const` evaluation of `cbrt_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check every exact cube of an integer up to 255 and every power of two `2^(3j)`, subnormal inputs included.

## Exception table

None.
