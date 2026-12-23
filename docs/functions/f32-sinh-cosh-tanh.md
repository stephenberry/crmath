# `crmath::f32::sinh`, `cosh` and `tanh`, with `const` twins

The hyperbolic sine, cosine and tangent, each correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/hyperbolic.rs`](../../crates/crmath/src/f32/hyperbolic.rs), with `exp`'s reduction from [`exp.rs`](../../crates/crmath/src/f32/exp.rs). Tables: [`tools/gen/sollya/hyperbolicf.sollya`](../../tools/gen/sollya/hyperbolicf.sollya), `exp`'s reduction constants from [`expf.sollya`](../../tools/gen/sollya/expf.sollya), and the table of `2^(i/64)` from [`exp2f.sollya`](../../tools/gen/sollya/exp2f.sollya).

## Special values and thresholds

The thresholds were found with mpmath at 300-bit precision and are checked by the exhaustive runs below.

| `x` | `sinh` | `cosh` | `tanh` |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | `x`, quieted |
| `±inf` | `x` | `+inf` | `±1` |
| `\|x\| < 2^-12`, including `±0` and subnormals | `x` | 1 | `x` |
| `\|x\| >= 9.010914` (`0x4110_2cb4`) | | | `±1` |
| `\|x\| >= 89.41599` (`0x42b2_d4fd`) | `±inf` | `+inf` | |

Below `2^-12`, `sinh(x) - x` and `x - tanh(x)` are under `|x|^3/3`, less than `2^-25 |x|`, at most half the spacing of `f32` values on either side of `x` (including just below a power of 2, where the spacing halves); and `cosh(x) - 1` is under `2^-25`, half the spacing above 1. From 9.010914, `1 - tanh(x)` falls below `2^-25`, half the spacing just below 1. From 89.41599 both `sinh(x)` and `cosh(x)` are at least `2^128 (1 - 2^-25)`, the overflow boundary; at the `f32` before it they are below `2^128 (1 - 2^-19.6)`.

`sinh` and `tanh` are odd and `cosh` is even. Exact results: only at `x = 0`. For any other `f32` `x`, `e^x` is transcendental (Lindemann–Weierstrass), and so are `sinh(x)`, `cosh(x)` and `tanh(x) = (e^(2x) - 1)/(e^(2x) + 1)`, so no result is exact or halfway between two `f32` values. Every result on the general path is a normal `f32`, at least `2^-12` in magnitude.

## Method

1. **Reduction**, as in [`exp`](f32-exp-exp10.md): for `a = |x|`, `k` is the nearest integer to `RN(64 a / ln 2)`, and `z = a - k C` with `C = ln(2)/64` in Cody–Waite form, `|z| <= C/2`. For `k = 0`, `z = a` exactly. `k <= 8256` on the general path.
2. **Addition formulas.** `sinh(a) = sinh(k C) cosh(z) + cosh(k C) sinh(z)` and `cosh(a) = cosh(k C) cosh(z) + sinh(k C) sinh(z)`, with `sinh(k C) = (S - S')/2` and `cosh(k C) = (S + S')/2` for `S = 2^(k/64)` and `S' = 2^(-k/64)`, each a table entry of `2^(i/64)` in double-double scaled by a power of 2. `tanh(a)` is their quotient. For `k <= 32`, where `S - S'` cancels, `S.hi - S'.hi` is exact (Sterbenz), so the difference of the low words keeps `sinh(k C)` accurate to `2u` of itself (`u = 2^-53`); `cosh(k C)` uses the high words only.
3. **Fast path**, binary64: `sinh(z) ~ z + z^3 (s3 + s5 z^2)` and `cosh(z) ~ 1 + z^2 (c2 + c4 z^2)`, then the two formulas, and for `tanh` one division.
4. **Rounding test** on the bits of the result (`f32_if_unambiguous_normal`), with ε = 2^-47 relative.
5. **Accurate path** (cold): `z` in double-double, the polynomials to degree 9 and 8 at `zh` in double-double with `zl` applied to first order, `sinh(k C)` and `cosh(k C)` in double-double, the formulas in double-double, and for `tanh` a double-double division, rounded with the low word breaking ties.

Where `sinh(z) < 0`, the two terms of `sinh(a)` have opposite signs. The cancellation factor `K = (sinh(k C) cosh(z) + cosh(k C) |sinh(z)|)/sinh(a)` is largest at `k = 1` and `z = -C/2`, where it is `sinh(3C/2)/sinh(C/2) = 3 + 4 sinh^2(C/2) < 3.00003`, and falls toward 1 as `k` grows. For `cosh` the terms never cancel by more than `K < 1.011`.

## Hardware path

On AArch64, the run-time functions run the same algorithm with the hardware's fused multiply-add: the same `k`, `sinh(k C)` and `cosh(k C)`, and `z`, the polynomials and the sums with fewer roundings, so every bound below holds for them too. The `const` twins and every other target run the portable path. Both paths are verified separately.

## Error analysis

### Fast path

With `u = 2^-53`, relative to each exact value:

| Quantity | Bound | Source |
|---|---|---|
| `sinh(z)`: the polynomial, its small term's roundings (`z^2 (s3 + s5 z^2) < 2^-17.6`), and the last addition | 1.003 u | Sollya `supnorm`: 2^-62.13 |
| `cosh(z)`: likewise (`z^2 (c2 + c4 z^2) < 2^-16.1`) | 1.006 u | Sollya `supnorm`: 2^-59.32 |
| `sinh(k C)`, `cosh(k C)`: the table's high words (`u` each), the low words' difference (`2^-52 coth(k C) u`, `coth(C) < 93`), and the roundings | 2 u each | |
| Each product term of `sinh(a)` or `cosh(a)`, with its rounding | 4.006 u | |
| `z`'s own error, under 2^-60 absolute, moves `sinh(a)` by `coth(a)` times that relative (`a >= C/2` when `k >= 1`, and `z` is exact when `k = 0`), and `cosh(a)` by `tanh(a)` times it | 1.44 u and 0.01 u | [`exp`'s reduction](f32-exp-exp10.md) |
| **`sinh` total**: `4.006 K u` with `K < 3.00003`, the final addition and `z` | **under 14.5 u = 2^-49.14** | |
| **`cosh` total**: `4.006 K u` with `K < 1.011`, the final addition and `z` | **under 5.1 u** | |
| **`tanh` total**: the quotient of the two, and the division | **under 20.6 u = 2^-48.6** | the test uses ε = 2^-47 = 64 u |

### Accurate path

The polynomials are within 2^-109.3 (`sinh`) and 2^-105.84 (`cosh`) relative, and each double-double operation within a few units of 2^-106. `sinh(k C)` loses to cancellation in `S - S'` at most `coth(C) < 2^6.6` times the table's 2^-106, and the two terms of `sinh(a)` cancel by at most a factor of 3 more. In all, under 2^-97 relative before the final rounding. As for the other functions, the accurate path's result is rounded without a further test, which the exhaustive runs justify.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::sinh f32::sinh_const f32::cosh f32::cosh_const f32::tanh f32::tanh_const`): no mismatch. 1246 s for the six paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64, on wasm32 under wasmtime and on x86_64, and at opt-level 0, with Cranelift and on wasm32 with `simd128` on the sampled digests, which include each function's 128 hardest inputs to round. Each `const` twin has the same digest as its run-time function.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check special values, the thresholds at `2^-12`, 9.010914 and 89.41599, mpmath's results at eight inputs (including `k = 1` with `z` near 0 and the `k = 0` boundary), and that the accurate path gives the fast path's rounding on a sample.

## Exception table

None.
