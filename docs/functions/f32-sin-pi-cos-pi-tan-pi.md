# `crmath::f32::sin_pi`, `cos_pi` and `tan_pi`, with `const` twins

`sin(pi x)`, `cos(pi x)` and `tan(pi x)`, each correctly rounded to nearest, ties to even. These are IEEE 754's `sinPi`, `cosPi` and `tanPi`: exact at the integers and half-integers where the radian functions cannot be, and with an exact argument reduction for every input.

Source: [`crates/crmath/src/f32/trig.rs`](../../crates/crmath/src/f32/trig.rs), shared with the [radian functions](f32-sin-cos-tan.md). Tables: [`tools/gen/sollya/trigf.sollya`](../../tools/gen/sollya/trigf.sollya).

## Special values

| `x` | `sin_pi` | `cos_pi` | `tan_pi` |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | `x`, quieted |
| `±inf` | NaN, `0x7fc0_0000` (domain error) | the same | the same |
| `±0` | `x` | `1` | `x` |
| integer `n > 0` | `+0` | `(-1)^n` | `+0` if `n` is even, `-0` if odd |
| integer `n < 0` | `-0` | `(-1)^n` | `-0` if `n` is even, `+0` if odd |
| `n + 1/2` | `(-1)^n` | `+0` | `+inf` if `n` is even, `-inf` if odd |
| `n + 1/4`, `n + 3/4` | | | `1`, `-1` |
| `\|x\| >= 2^24` (even integers) | `±0`, the sign of `x` | `1` | `±0`, the sign of `x` |

The signs of zeros and infinities follow IEEE 754-2019 §9.2.1, and MPFR's `mpfr_sinpi`, `mpfr_cospi` and `mpfr_tanpi` agree. `sin_pi` and `tan_pi` are odd and `cos_pi` is even.

Exact results: only those in the table. A binary floating-point `x` is a dyadic rational, and by Niven's theorem `sin(pi x)` is rational only when it is 0, `±1/2` or `±1`, the value `±1/2` needing `x` with a factor of 3 in its denominator; likewise `tan(pi x)` is rational only when it is 0 or `±1`. Every other result is irrational, so none is halfway between two `f32` values.

Every result on the general path is a normal `f32`: outside the exact cases, `x` lies at least `min(|x|, ulp(x)) >= 2^-32` from every multiple of `1/2`, so `|sin(pi x)|` and `|cos(pi x)|` are at least `2^-30.4`, and `|tan(pi x)|` lies between `2^-30.4` and `2^23.4` (at `x = 1/2 - 2^-25`). Subnormal results come only from the tiny path below.

## Method

1. **Tiny** `|x| < 2^-32` (cold path): `cos_pi` is 1, and `sin(pi x)` and `tan(pi x)` are within `2^-61` of `pi x`, relative, so they are rounded as `pi x`: the product with `pi` in double-double, exact to `2^-105` including for subnormal results, then rounded with the low word breaking ties. The exhaustive run confirms that no `pi x` lies close enough to a midpoint for the difference to matter.
2. **Reduction**, exact: `v = 32 x` in binary64 (`|x| < 2^24`, so `|v| < 2^29` with 24 significant bits), `k = round(v)` from the bits of `v + 1.5 * 2^52`, and `r = v - k`, so `|r| <= 1/2`. `j = k mod 64`. Like the radian reduction it is exactly odd in `x`, so the fast path's result needs no sign applied.
3. If `r = 0` and `j` is a multiple of 16 (8 for `tan_pi`), the result is one of the exact values above, taken at `|x|` with the sign applied after.
4. Otherwise, as for [`sin`](f32-sin-cos-tan.md), with `t = r pi/32`: `sin(pi x) = S[j] cos(t) + S[j + 16] sin(t)`, `cos_pi` at index `j + 16`, `tan_pi` the quotient. The fast path takes `t = r RN(pi/32)`, the accurate path `r (pi/32)` in double-double.
5. The rounding test and the accurate path as for `sin`.

## Hardware path

On AArch64, the run-time functions run the same algorithm with the hardware's fused multiply-add in the polynomials and the sum, so every bound below holds for it too. The `const` twins and every other target run the portable path. Both paths are verified separately.

## Error analysis

As for [`sin`](f32-sin-cos-tan.md#error-analysis), except for the reduced argument, which here is exact before the product with `pi/32`.

| Quantity | Bound, relative to the result |
|---|---|
| `t = r RN(pi/32)`: `RN(pi)` (2^-54.6) and the product | under 1.33 × 2^-53 |
| Table values, polynomials and evaluation, as for `sin` | under 6.5 × 2^-53 |
| **Fast path total**, `sin_pi` and `cos_pi` | **under 2^-50** |
| **Fast path total**, `tan_pi` | **under 2^-48.9** |
| **Accurate path total** | **under 2^-97** (`tan_pi`: 2^-96) |

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::sin_pi f32::sin_pi_const f32::cos_pi f32::cos_pi_const f32::tan_pi f32::tan_pi_const`): no mismatch. 2771 s for the six paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime.
- Each run-time function has the same digest over all 2^32 inputs as its `const` twin, on AArch64 where the paths differ.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check every exact case above with its sign, including at `2^24 - 1`, `2^23 - 1/2` and `-f32::MAX`, and the tiny path down to `2^-149`.

## Exception table

None.
