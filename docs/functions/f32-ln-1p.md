# `crmath::f32::ln_1p` and `ln_1p_const`

`ln(1 + x)`, correctly rounded to nearest, ties to even, with full relative accuracy near `x = 0`.

Source: [`crates/crmath/src/f32/log.rs`](../../crates/crmath/src/f32/log.rs), shared with [`ln`](f32-ln-log10.md). Tables: [`tools/gen/sollya/ln1pf.sollya`](../../tools/gen/sollya/ln1pf.sollya) for the polynomials, and `ln`'s `L` and `ln(2)` from [`lnf.sollya`](../../tools/gen/sollya/lnf.sollya) with the reduction table `R` from [`logtab.sollya`](../../tools/gen/sollya/logtab.sollya).

## Special values

| `x` | Result |
|---|---|
| NaN | `x`, quieted |
| `-1` | `-inf` |
| `x < -1`, including `-inf` | NaN, `0x7fc0_0000` (domain error) |
| `+inf` | `+inf` |
| `\|x\| < 2^-25`, including `±0` and subnormals | `x` |

The last row holds because `x - ln(1 + x)` is about `x^2 / 2`, under `2^-26 |x|`: less than half the spacing of `f32` values next to `x`, and less than a quarter of it, the spacing just below a power of two, which a positive `x` moves toward.

Exact results: only at `x = 0`, since `ln(1 + x)` is transcendental for every other `f32`. No result overflows: `ln(1 + f32::MAX)` is about 88.72. Every result on the general path is a normal `f32`, at least `2^-25.1` in magnitude.

## Method

1. `u = 1 + x` in binary64. On the general path (`2^-25 <= |x|`, `x > -1`) it is exact for `x < 2^53`: below 1 in magnitude `x` is a multiple of `2^-48`, and from 1 to `2^53` it is a multiple of `2^-23` and then an integer. Beyond, `u = x` and the remainder `u_lo = 1` is left to the accurate path.
2. `u = 2^e * m` and the reduction of [`ln`](f32-ln-log10.md): `i` from the leading 7 fraction bits of `m`, `z = m R[i] - 1`, and `ln(u) = E ln(2) + L[i] + ln(1 + z)`. Near `x = 0` the entry is `R[0] = 1` (for `0 < x < 2^-7`) or `R[127] = 1/2` (for `-2^-8 <= x < 0`, with `E = 0`), so `z = x` exactly and `L[i] = 0`: nothing cancels.
3. `z` is exact for `x < 2^24`, though `m` can have up to 49 significant bits: the hardware path forms it with one fused multiply-add, the portable path as `(m_hi R[i] - 1) + m_lo R[i]` with `m_hi` the leading 24 bits of `m`. Both products and the difference are exact there, because wherever `m` has more than 31 bits, `R[i]` is 1 or `1/2`. The exact `z` is a binary64 number, so the last rounding returns it. Above `2^24` (results above 16), `z` carries an error under `2^-53 |z| + 2^-76`.
4. **Fast path**, binary64: `y = (E ln(2) + L[i].hi) + z p(z)`, with `ln`'s evaluation and a degree-6 polynomial covering the range `z` reaches here. `m` can come within `2^-52` of the top of its subinterval, not just `2^-23`, so the range is slightly wider than `ln`'s.
5. **Rounding test** on the bits of `y` (`f32_if_unambiguous_normal`), with ε = 2^-47 relative to `|y|`.
6. **Accurate path** (cold): `z = zh + zl` exactly as a double-double from `m_hi R[i] - 1` and `two_prod(m_lo, R[i])`, `ln`'s accurate evaluation at `zh` with this function's degree-11 polynomial, and the correction `zl / (1 + zh) + u_lo / u` added in binary64. Each correction term is `ln(1 + t)` approximated by `t`, an error of `t^2 / 2`. `zl` is nonzero only above `2^24` and `u_lo` only above `2^53`, where the result exceeds 16 and `t <= 2^-53`, so the error is under 2^-110 relative.

## Hardware path

On AArch64, `ln_1p` runs the same algorithm with the hardware's fused multiply-add: `z` with one rounding (exact wherever the portable path's is), and the polynomial with fewer roundings, so every bound below holds for it too. `ln_1p_const` and every other target run the portable path. Both paths are verified separately.

## Error analysis

| Quantity | Bound | Source |
|---|---|---|
| Fast polynomial, relative to `ln(1 + z)` | 2^-52.13 | Sollya `supnorm` (rigorous) |
| Roundings in the offset, the evaluation and the final addition, with the bounded cancellation of `ln` | under 2^-49 relative to the result | [`ln`'s analysis](f32-ln-log10.md) |
| `z`, for `x >= 2^24` | under 2^-60 absolute, against a result above 16 | |
| `u_lo / u`, left out of the fast path for `x >= 2^53` | under 2^-53 absolute, against a result above 36 | |
| **Fast path total**, relative to the result | **under 2^-48.9** | the test uses ε = 2^-47 |
| Accurate polynomial, relative | 2^-94.01 | Sollya `supnorm` |
| **Accurate path total**, relative | **under 2^-92** | |

As for `ln`, the accurate path's result is rounded without a further test, which the exhaustive run justifies.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::ln_1p f32::ln_1p_const`): no mismatch. 821 s for both paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64 at opt-level 3 and 0, with Cranelift, and on wasm32 under wasmtime.
- `ln_1p` has the same digest over all 2^32 inputs as `ln_1p_const`, on AArch64 where the paths differ.
- `const` evaluation of `ln_1p_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`).

## Exception table

None.
