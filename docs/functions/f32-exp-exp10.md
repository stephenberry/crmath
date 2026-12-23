# `crmath::f32::exp` and `exp10`, with `exp_const` and `exp10_const`

`e^x` and `10^x`, correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/exp.rs`](../../crates/crmath/src/f32/exp.rs), shared with [`exp2`](f32-exp2.md). Tables: [`tools/gen/sollya/expf.sollya`](../../tools/gen/sollya/expf.sollya), [`tools/gen/sollya/exp10f.sollya`](../../tools/gen/sollya/exp10f.sollya), and the table of `2^(i/64)` from [`exp2f.sollya`](../../tools/gen/sollya/exp2f.sollya).

## Special values and thresholds

The thresholds were found with 80-digit decimal arithmetic and are checked by the exhaustive runs below.

| `x` | `exp` | `exp10` | Reason |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | Contract. |
| `+inf`, or `x >=` threshold | `+inf` from `88.72284` (`0x42b1_7218`) | `+inf` from `38.53184` (`0x421a_209b`) | The least `f32` above `log_b(2^128 (1 - 2^-25))`, where the result passes the overflow boundary. |
| `-inf`, or `x <=` threshold | `+0` from `-103.97208` (`0xc2cf_f1b5`) | `+0` from `-45.154503` (`0xc234_9e36`) | The least `f32` magnitude above `150 log_b(2)`: the result is below `2^-150`, half the least subnormal. It cannot equal `2^-150`, since `150 log_b(2)` is irrational. |
| `\|x\|` below | `2^-25` gives `1` | `2^-27` gives `1` | `\|b^x - 1\|` stays inside `(-2^-25, 2^-24)`, the values that round to `1`. Covers `±0`. |

Exact results: `exp` only at `x = 0`, since `e^x` is transcendental for every other `f32`. `exp10` at the integers `0..=10`; for an integer `x >= 11`, `10^x = 2^x 5^x` needs more than 25 significant bits, so it is neither exact nor halfway, a negative integer gives a non-dyadic rational, and every other `f32` gives an irrational result. The exact cases need no special handling: an exact `f32` value is as far from a midpoint as a value can be, so the rounding test passes and returns it.

## Method

With `C = log_b(2)/64` (`ln(2)/64` for `exp`, `log10(2)/64` for `exp10`):

1. `k`, the nearest integer to `RN(x/C)`, by adding `1.5 * 2^52` to the product, which leaves `k` in the low bits. On the general path `|x/C| < 2^14`.
2. **Cody–Waite reduction**: `z = x - k C` with `C = C_HI + C_MID + C_LO`, where `C_HI` has 39 significant bits. `k C_HI` is exact, and so is `x - k C_HI`: both are multiples of `ulp(C_HI)` (when `k != 0`, `|x| > C/4`) and the difference is below `C`. The fast path subtracts `k C_MID` with one rounding (FMA) or two, an error under 2^-60. `|z| <= C/2`, widened by 2^-39 relative where `RN(x/C)` crosses a half-integer; the polynomials cover `C/2 (1 + 2^-20)`.
3. `b^x = 2^(k >> 6) * 2^((k & 63)/64) * b^z`, with `2^(i/64)` from `exp2`'s 64-entry table. `s = T[i] * 2^e` is formed by adding `e` to the exponent field of `T[i]`'s bits, taken straight from the bits of the shifted sum.
4. **Fast path**, binary64: `y = s + (s z) r(z)` with `1 + z r(z)` of degree 4, exactly as in `exp2`.
5. **Rounding test**: as in `exp2`, a check of the low 29 bits of `y` for normal results, and the general test on a cold path for subnormal ones.
6. **Accurate path** (cold): `z` in double-double (`k C_MID` exactly, by `two_prod`, plus `k C_LO`), then `b^z = b^zh * b^zl ≈ q(zh) (1 + zl ln b)` with `q` the degree-8 polynomial in double-double and `|zl| <= 2^-61`, the table in double-double, rounded with the low word breaking ties (`f32_nearest`).

## Hardware path

On AArch64, `exp` and `exp10` run the same algorithm with the hardware's fused multiply-add: the same `k` and `s`, `z` with one rounding instead of two, and the polynomial with fewer roundings, so every bound below holds for them too. `exp_const`, `exp10_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

| Quantity | Bound | Source |
|---|---|---|
| Fast polynomial, relative | 2^-48.54 (both bases) | Sollya `supnorm` (rigorous) |
| Table `T[i].0`, relative | 2^-53 | correctly rounded by Sollya |
| Reduced argument `z`, absolute | under 2^-60 | one or two roundings of terms below 2^-7 |
| Its effect on `b^z`, relative | under 2^-58 | `ln(b) \|Δz\|` |
| Final addition | 2^-53 | the only rounding at full weight |
| Evaluation of `(s z) r(z)` | under 2^-59 | a few roundings in a term below 2^-7.4 of `s` |
| **Fast path total**, relative | **under 2^-48.3** | the test uses ε = 2^-47 |
| Accurate polynomial, relative | 2^-93.86 (`exp`), 2^-93.85 (`exp10`) | Sollya `supnorm` |
| `C_HI + C_MID + C_LO` against `C` | 2^-156 relative | Sollya |
| Double-double arithmetic, and `(zl ln b)^2/2` | under 2^-100 | operation bounds in `common/dd.rs` |
| **Accurate path total**, relative | **under 2^-93** | |

The accurate path's result is rounded without a further test, which the exhaustive run below justifies, as for `exp2`.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::exp f32::exp_const f32::exp10 f32::exp10_const`): no mismatch. On a 10-core Apple M1 Max: 254 s for `exp` and `exp_const` on all cores, 1284 s for `exp10` and `exp10_const` on 8 cores (MPFR's `exp10` is the slow part).
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime (for both paths: `exp` 40 s at opt-level 0, 24 s with Cranelift, 51 s single-threaded on wasm32; `exp10` 52 s, 27 s and 49 s).
- Each run-time function has the same digest over all 2^32 inputs as its `const` twin, on AArch64 where the paths differ.
- `const` evaluation of each `_const` function on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`).

## Exception table

None.
