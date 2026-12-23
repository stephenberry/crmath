# `crmath::f32::exp2` and `exp2_const`

`2^x`, correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/exp.rs`](../../crates/crmath/src/f32/exp.rs), shared with [`exp` and `exp10`](f32-exp-exp10.md). Tables: [`tools/gen/sollya/exp2f.sollya`](../../tools/gen/sollya/exp2f.sollya).

## Special values and thresholds

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `+inf`, or `x >= 128` | `+inf` | `2^128` exceeds `f32::MAX`. The largest `x` below 128 is `128 - 2^-17`, and `2^(128 - 2^-17) ≈ 2^128 (1 - 5.3e-6)` is below the overflow boundary `2^128 (1 - 2^-25)`, so it is finite. |
| `-inf`, or `x <= -150` | `+0` | `2^-150` is exactly half the least subnormal and rounds to the even `0`; smaller values round down. |
| `\|x\| < 2^-25` | `1` | `\|2^x - 1\| < 2^-25 ln 2`, inside `(1 - 2^-25, 1 + 2^-24)`, the values that round to `1`. Covers `±0`. |

Exact results: `2^x` for integer `x` in `[-149, 127]`. For every other `f32`, `x` is a non-integer rational and `2^x` is irrational, so no result is exact or halfway between two `f32` values; the only halfway case, `2^-150`, is filtered above.

## Method

1. `k = round(64 x)` in `f32`: adding `1.5 * 2^17`, whose neighbours are `2^-6` apart, rounds `x` to a multiple of 1/64 and leaves `k` in the low bits. `z = x - k/64` is exact and `|z| <= 1/128`. No conversion or multiplication stands between `x` and the table index.
2. `2^x = 2^(k >> 6) * 2^((k & 63)/64) * 2^z`, with `2^(i/64)` from a 64-entry table. `s = T[i] * 2^e` is formed by adding `e` to the exponent field of `T[i]`'s bits, which is exact.
3. **Fast path**, binary64: `y = s + (s z) r(z)`, where `p(z) = 1 + z r(z)` has degree 4 and `r` is evaluated by Estrin's scheme. Forming `s z` alongside `z^2` and folding `s` into the last addition keeps the multiplication by `s` off the dependent chain. Every intermediate value stays far inside the binary64 normal range, so each rounding commutes with the scaling by `2^e`.
4. **Rounding test**: accept `RN32(y)` if no `f32` midpoint lies within `εy` of `y`. For normal results (`y >= 2^-126`) this is a check of the low 29 significand bits of `y` against the midpoint pattern (`f32_if_unambiguous_normal`); subnormal results use the general test (`f32_if_unambiguous`).
5. **Accurate path** (cold): a degree-8 polynomial in `z` with double-double leading coefficients, table in double-double, product in double-double, rounded with the low word breaking ties (`f32_nearest`).

The scaling by `2^e` happens in binary64, where it is exact for every `e` in `[-150, 128]`, so subnormal and overflowing `f32` results come from a single rounding.

## Hardware path

On AArch64, `exp2` runs the same algorithm with the hardware's fused multiply-add. The reduced argument and `s` are the same exact values, and the polynomial is evaluated with fewer roundings, so every bound below holds for it too. `exp2_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

| Quantity | Bound | Source |
|---|---|---|
| Fast polynomial, relative | 2^-48.54 | Sollya `supnorm` (rigorous) |
| Table `T[i].0`, relative | 2^-53 | correctly rounded by Sollya |
| Final addition | 2^-53 | the only rounding at full weight |
| Evaluation of `(s z) r(z)` | under 2^-59 | a few roundings in a term below 2^-7.4 of `s` (`\|z\| <= 1/128`, `\|r\| < 0.70`) |
| **Fast path total**, relative | **under 2^-48.3** | the test uses ε = 2^-47 |
| Accurate polynomial, relative | 2^-94.02 | Sollya `supnorm` |
| Double-double arithmetic | under 2^-100 | operation bounds in `common/dd.rs` |
| **Accurate path total**, relative | **under 2^-93** | |

With ε = 2^-47, the fast path rejects about one input in 2^22.

The accurate path does not carry its own rounding test: its result is rounded directly. That is sound for `f32` because the exhaustive run below checks every input, including every one that reaches the accurate path, against MPFR.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::exp2 f32::exp2_const`): no mismatch. 448 s on a 10-core Apple M1 Max.
- Output digest over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime (37 s at opt-level 0, 19 s with Cranelift, 67 s single-threaded on wasm32, for both paths).
- `exp2` and `exp2_const` have the same digest over all 2^32 inputs, on AArch64 where the paths differ.
- `const` evaluation of `exp2_const` on 8192 sampled inputs matches `exp2` at run time (`tests/const_eval.rs`).

## Exception table

None.
