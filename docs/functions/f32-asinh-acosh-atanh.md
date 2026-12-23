# `crmath::f32::asinh`, `acosh` and `atanh`, with `const` twins

The inverse hyperbolic sine, cosine and tangent, each correctly rounded to nearest, ties to even.

Source: [`crates/crmath/src/f32/inv_hyperbolic.rs`](../../crates/crmath/src/f32/inv_hyperbolic.rs), with the logarithm kernels `ln_1p_f64_fast` and `ln_1p_dd` in [`log.rs`](../../crates/crmath/src/f32/log.rs). Tables: [`ln_1p`](f32-ln-1p.md)'s, from [`ln1pf.sollya`](../../tools/gen/sollya/ln1pf.sollya), [`lnf.sollya`](../../tools/gen/sollya/lnf.sollya) and [`logtab.sollya`](../../tools/gen/sollya/logtab.sollya). No new tables.

## Special values and thresholds

| `x` | `asinh` | `acosh` | `atanh` |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | `x`, quieted |
| `+inf` | `+inf` | `+inf` | NaN, `0x7fc0_0000` (domain error) |
| `-inf` | `-inf` | NaN (domain error) | NaN (domain error) |
| `\|x\| < 2^-12`, including `±0` and subnormals | `x` | NaN (domain error) | `x` |
| `x = 1` | | `+0` | `+inf` |
| `x = -1` | | NaN (domain error) | `-inf` |
| `x < 1` | | NaN (domain error) | |
| `\|x\| > 1` | | | NaN (domain error) |

Below `2^-12`, `x - asinh(x)` and `atanh(x) - x` are under `|x|^3/3`, less than `2^-25 |x|`, at most half the spacing of `f32` values on either side of `x` (including just below a power of 2, where the spacing halves).

`asinh` and `atanh` are odd. Exact results: only `asinh(0)`, `atanh(0)` and `acosh(1)`. If `F(x) = y` with `y` a nonzero `f32`, then `e^y` is a root of `e^(2y) - 2x e^y - 1 = 0` (`asinh`), `e^(2y) - 2x e^y + 1 = 0` (`acosh`) or `(1 - x) e^(2y) - (1 + x) = 0` (`atanh`), so it is algebraic, which Lindemann–Weierstrass rules out for algebraic `y != 0`. The same argument covers the midpoints between `f32` values, which are rational, so no result is exact or halfway. No result overflows: the largest is `asinh(f32::MAX) = acosh(f32::MAX)`, about 89.42, and `atanh` stays below 8.67 short of 1. Every result on the general path is a normal `f32`, at least about `2^-12` in magnitude (`acosh` of the least `f32` above 1 is just below `2^-11`).

## Method

Each function is `ln(1 + t)`, halved for `atanh`, for `a = |x|` (`x` itself for `acosh`):

```text
asinh(a) = ln(1 + t),     t = a + a^2/(1 + sqrt(1 + a^2))
acosh(x) = ln(1 + t),     t = d + sqrt(d (d + 2)),  d = x - 1
atanh(a) = ln(1 + t)/2,   t = 2a/(1 - a)
```

These follow from `asinh(a) = ln(a + sqrt(1 + a^2))`, `acosh(x) = ln(x + sqrt(x^2 - 1))` and `atanh(a) = ln((1 + a)/(1 - a))/2`, rewritten so that every operation in `t` adds positive terms or divides: no step cancels, and near 0 (or near 1 for `acosh`) `t` keeps full relative accuracy where `1 + t` would not.

1. **`t`** in binary64. `a^2`, `d = x - 1`, `d + 2`, `2a` and `1 - a` are exact: `a` has 24 significant bits, `x - 1` is a difference of `f32` values within a factor of 2 for `x <= 2` and exact up to `2^53` beyond, and `1 - a` is exact for `1/2 <= a < 1` (Sterbenz) and, below, a multiple of `2^-36` under 1. `t` ranges over `[2^-13, 2^130)`.
2. **The logarithm** (`ln_1p_f64_fast`): `1 + t = u + u_lo` exactly with `two_sum`, and `ln(1 + t) = ln(u) + u_lo/u` to within `(u_lo/u)^2/2 <= 2^-107`. `u` is reduced as in [`ln`](f32-ln-log10.md): `u = 2^e m`, `i` from the leading 7 fraction bits of `m`, `z = m R[i] - 1`, and `ln(u) = E ln(2) + L[i] + ln(1 + z)`, evaluated with `ln_1p`'s fast polynomial. `m` can have all 53 significant bits here, so the portable path's `z = (m_hi R[i] - 1) + m_lo R[i]` takes one rounding in the final sum (`m_hi R[i] - 1` is exact and `m_lo R[i]` is under `2^-22`); for `i = 0`, `R[0] = 1` and `z = m - 1` is exact. The correction `u_lo/u` joins the offset `E ln(2) + L[i].hi`, off the critical path.
3. **Rounding test** on the bits of the result (`f32_if_unambiguous_normal`), with ε = 2^-47 relative.
4. **Accurate path** (cold): `t` in double-double (the square root by one Newton step from the correctly rounded `sqrt(t.hi)`, the quotients with `dd::div`), then `ln_1p_dd`: `1 + t = u + u_lo` to within 2^-105 relative, `z = zh + zl` exactly from `m_hi R[i] - 1` and `two_prod(m_lo, R[i])`, `ln`'s accurate evaluation at `zh` with `ln_1p`'s degree-11 polynomial, and the correction `zl/(1 + zh) + u_lo/u` in binary64, rounded with the low word breaking ties.

A relative error `δ` in `t` moves `ln(1 + t)` by `t/((1 + t) ln(1 + t)) δ`, at most `δ`, since `t/(1 + t) <= ln(1 + t)` for `t > 0`. So the error of `t` passes to the result at most unchanged, and is largest relative to the result where `t` is small.

## Hardware path

The square root in `t` is correctly rounded on every path, so `t` has the same bits everywhere. On AArch64, the run-time functions use the hardware square root and the logarithm with the hardware's fused multiply-add: `z` with one rounding, and the polynomial with fewer roundings, so every bound below holds for them too. On x86, x86-64 and WebAssembly with `simd128`, `asinh` and `acosh` use the hardware square root, which returns the portable square root's bits, with every other operation the portable path's in the same order: the same result for every input. The `const` twins and every other target run the portable path. Each path is verified separately.

## Error analysis

### Fast path

With `u = 2^-53`, relative to each exact value:

| Quantity | Bound | Source |
|---|---|---|
| `ln_1p`'s fast path for an exact `1 + t`: the polynomial and the roundings of the offset, evaluation and final addition | 2^-48.9 = 17.2 u | [`ln_1p`'s analysis](f32-ln-1p.md) |
| `z`'s rounding, at most `u \|z\|` where `m` has more than 24 significant bits (never for `i = 0`), through the polynomial (`d ln(1 + z)/dz < 1.01`): `\|z\| < 0.4962 ln(u)` for every `i >= 1`, from the table `R` | 0.51 u | |
| `u_lo/u`: its division, and the rounding of its sum with the offset `E ln(2) + L[i].hi`, which is at most 1.5 times the result | under 1 u | |
| **The kernel for an exact `t`** | **under 18.8 u = 2^-48.76** | |
| `t` for `asinh`: `1 + a^2` (`u`), the square root (half its argument's error, plus `u/2`), `1 + sqrt` (`u`), the quotient (`u`), whose share of `t` is at most 1/2, and the final sum (`u`) | 2.75 u | |
| `t` for `acosh`: `d` (exact below `2^53`, else `u`), `d + 2` and `d (d + 2)` (`u` each), the square root (half its argument's error, plus `u/2`), and the final sum (`u`) | 4 u | |
| `t` for `atanh`: the quotient | u | |
| **Totals**: the kernel plus `t`'s error; halving for `atanh` is exact | **under 22.8 u = 2^-48.49** | the test uses ε = 2^-47 = 64 u |

### Accurate path

`t` in double-double is within a few units of 2^-104 relative: the Newton step's square root within 2^-102, each `dd` operation within 3·2^-106, and no cancellation. `ln_1p_dd` is within 2^-91 for an exact `t`, from `ln_1p`'s accurate path (under 2^-92) and the correction `zl/(1 + zh) + u_lo/u`, which approximates `ln(1 + zl/(1 + zh)) + ln(1 + u_lo/u)` to within the squares of its terms. In all, under 2^-90 relative before the final rounding. As for the other functions, the accurate path's result is rounded without a further test, which the exhaustive runs justify.

## Verification

- All 2^32 inputs against MPFR, for each path (`crmath-verify exhaustive f32::asinh f32::asinh_const f32::acosh f32::acosh_const f32::atanh f32::atanh_const`): no mismatch. 1318 s for the six paths on 8 cores of a 10-core Apple M1 Max.
- Output digests over all 2^32 inputs: `goldens/f32-unary.txt`. Matched locally on aarch64, on wasm32 under wasmtime and on x86_64, and at opt-level 0, with Cranelift and on wasm32 with `simd128` on the sampled digests, which include each function's 128 hardest inputs to round. Each `const` twin has the same digest as its run-time function.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check special values, mpmath's results at twelve inputs (including the `2^-12` threshold, the least `f32` above 1 for `acosh`, the greatest below 1 for `atanh`, and `f32::MAX`), and that the accurate path gives the fast path's rounding on a sample.

## Exception table

None.
