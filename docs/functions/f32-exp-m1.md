# `crmath::f32::exp_m1` and `exp_m1_const`

`e^x - 1`, correctly rounded to nearest, ties to even, with full relative accuracy near `x = 0`.

Source: [`crates/crmath/src/f32/exp.rs`](../../crates/crmath/src/f32/exp.rs), shared with [`exp`](f32-exp-exp10.md). Tables: [`tools/gen/sollya/expm1f.sollya`](../../tools/gen/sollya/expm1f.sollya), `exp`'s reduction constants from [`expf.sollya`](../../tools/gen/sollya/expf.sollya), and the table of `2^(i/64)` from [`exp2f.sollya`](../../tools/gen/sollya/exp2f.sollya).

## Special values and thresholds

The thresholds were found with Sollya at 300-bit precision and are checked by the exhaustive runs below.

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `+inf`, or `x >= 88.72284` (`0x42b1_7218`) | `+inf` | `exp`'s threshold: it is also the least `f32` above `ln(2^128 (1 - 2^-25) + 1)`. |
| `-inf`, or `x <= -17.32868` (`0xc18a_a123`) | `-1` | The least `f32` magnitude above `25 ln 2`: `e^x` is below `2^-25`, half the spacing of `f32` values just above `-1`. It cannot equal `2^-25`, since `25 ln 2` is irrational. |
| `\|x\| < 2^-25`, including `±0` and subnormals | `x` | `e^x - 1 - x` is about `x^2 / 2`, under `2^-26 \|x\|`: less than half the spacing of `f32` values next to `x`, and less than a quarter of it, the spacing just below a power of two, which a negative `x` moves toward. |

Exact results: only at `x = 0`, since `e^x - 1` is transcendental for every other `f32`. Every result on the general path is a normal `f32` between `-1` and `2^128`, at least `2^-25.1` in magnitude.

## Method

1. `k`, the nearest integer to `RN(64 x / ln 2)`, and the Cody–Waite reduction `z = x - k ln(2)/64` exactly as in [`exp`](f32-exp-exp10.md), with `|z| <= ln(2)/128`. For `k = 0`, `z = x` exactly.
2. `e^x - 1 = (s - 1) + s (e^z - 1)` with `s = 2^(k >> 6) * 2^((k & 63)/64)`, from `exp2`'s table in double-double. `s` (high word) is formed by adding `k >> 6` to the exponent field of the table value, and `s - 1 = RN((T[i].hi 2^e - 1) + T[i].lo 2^e)`. For `s` in `[1/2, 2]`, where the subtraction cancels, `T[i].hi 2^e - 1` is exact (Sterbenz) and the low word keeps `s - 1` accurate to `2^-53` of itself. Without it, `s`'s own rounding would cost up to about `2^7.6` times more relative to the result.
3. **Fast path**, binary64: `y = (w + (s - 1)) + (w z) r(z)` with `w = s z` and `z + z^2 r(z)` the degree-5 polynomial for `e^z - 1`, evaluated by Estrin's scheme. `w + (s - 1)` is summed while `r(z)` is computed, so `y` is three operations after `z`, as in `exp`.
4. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`.
5. **Accurate path** (cold): `z` in double-double, `e^z - 1 ~ q + (1 + q) zl` with `q` the degree-9 polynomial at `zh` in double-double, and `(s - 1) + s (e^z - 1)` with `s` in double-double, rounded with the low word breaking ties.

## Hardware path

On AArch64, `exp_m1` runs the same algorithm with the hardware's fused multiply-add: the same `k`, `s` and `s - 1`, `z` with one rounding instead of two, and the polynomial with fewer roundings, so every bound below holds for it too. `exp_m1_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

The two terms cancel by at most a factor of about two: when `k != 0`, `|x| >= ln(2)/128 (1 - 2^-20)`, and `|s - 1|` and `|s (e^z - 1)|` are each at most `2.006 |e^x - 1|` (the worst case is `k = 1` at `x = ln(2)/128`, where `s - 1 = e^(2a) - 1` against `e^a - 1`, a ratio of `e^a + 1`). When `k = 0`, `s - 1 = 0` and the result is the polynomial's.

| Quantity | Bound, relative to the result | Source |
|---|---|---|
| Fast polynomial, relative to `e^z - 1` | 2^-51.13, so 2^-50.13 of the result | Sollya `supnorm` (rigorous) |
| `s - 1` | one or two roundings: 2^-52 | table in double-double to 2^-106 |
| `s`'s high word in `w = s z` | 2^-52 | 2^-53 of a term at most twice the result |
| Rounding of `w` | 2^-52 | |
| Reduced argument `z`, absolute | under 2^-60, so under 2^-52.4 | `s / \|result\|` is at most about 2^7.6, at `k = 1` |
| `w + (s - 1)`, the final operation | 2^-53 each | |
| Evaluation of `(w z) r(z)` | under 2^-59 | a term below 2^-8.5 of `w` |
| **Fast path total** | **under 2^-48.8** | the test uses ε = 2^-47 |
| Accurate polynomial, relative to `e^z - 1` | 2^-97.35 | Sollya `supnorm` |
| Double-double arithmetic, `zl`, `(zl)^2/2` | under 2^-100 | operation bounds in `common/dd.rs`; `zl = 0` when `k = 0` |
| **Accurate path total** | **under 2^-95** | |

As for `exp`, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::exp_m1 f32::exp_m1_const`): no mismatch. 480 s for both paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime.
- `exp_m1` has the same digest over all 2^32 inputs as `exp_m1_const`, on AArch64 where the paths differ.
- `const` evaluation of `exp_m1_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`).

## Exception table

None.
