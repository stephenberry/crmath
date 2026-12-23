# `crmath::f64::ln_1p` and `ln_1p_const`

`ln(1 + x)` for `f64` `x`, correctly rounded to nearest, ties to even, accurate even when `x` is near zero. It replaces Rust's `f64::ln_1p`.

Source: [`crates/crmath/src/f64/log.rs`](../../crates/crmath/src/f64/log.rs), shared with [`ln`](f64-ln-log10.md) and [`log2`](f64-log2.md), with `ln`'s tables and polynomial in [`tables/log.rs`](../../crates/crmath/src/f64/tables/log.rs) (from [`tools/gen/sollya/log.sollya`](../../tools/gen/sollya/log.sollya) and [`log_reduction.sollya`](../../tools/gen/sollya/log_reduction.sollya)), and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs).

## Special values

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `±0` | `x` | Exact. |
| `\|x\| < 2^-53` | `x` | `ln(1 + x) - x` is about `-x^2/2`, under a quarter of the spacing of `f64` values next to `x`. |
| `-1` | `-inf` | IEEE 754 (divide-by-zero). |
| `x < -1`, `-inf` included | NaN, `0x7ff8_0000_0000_0000` | Domain error. |
| `+inf` | `+inf` | |

`ln(1 + x)` is exact only for `x = 0`: for any other algebraic `x` it is transcendental (Lindemann), so never exact or halfway between two `f64` values. No input overflows: `ln(1 + f64::MAX)` is about 709.8.

## Method

1. **Special values** from the bits of `x`, as above, with one comparison after a selection by the sign.
2. **Below `2^-13`** in magnitude, `1 + x` would select `R = 1` (except within `2^-53` of `2^-13`, where it selects the next cell, with `|z|` inside the range either way), so the reduction is skipped: `E = 0`, `R = 1` and `z = x` exactly.
3. **Reduction of `1 + x`.** `1 + x = t + dt` exactly by TwoSum: `t` is positive and normal (at least `2^-53`, as `x >= -1 + 2^-53`), and `|dt| <= 2^-53 t`. `t = 2^e m` is reduced as in `ln`, exactly, to `E`, the indices `i1`, `i2`, `R = R1 R2` and `z_t = m R - 1`. The exact `1 + x` adds `d = dt 2^-e R` to `z`: `dt 2^-e` is exact (for `e = 1023`, `dt` is 0 or 1, and `2^-1022` stands for `2^-1023`, far below the result's precision), and the product with `R` and the sum with `z_t.lo` round once each. Then `z = z_t.hi + (z_t.lo + d)` by TwoSum. Where `R` is 1 or 1/2, which covers every `x` within `2^-13` of 0 on this path, both roundings are exact.
4. **Range.** `z` lies within `2^-52` of `z_t`, whose cell bounds `log_reduction.sollya` computes. `ln`'s polynomial `Q_LN` is fitted on the union of those cells widened by `2^-52` (the range `I1P`); the fit is bit-identical to the one on `ln`'s own range, `|z| < 2^-12.68`, within `2^-82.41` relative.
5. **Logarithm.** `ln(1 + x) = E ln(2) + L1 + L2 + ln(1 + z)`, as for `ln`: the same tables, polynomial, sum and rounding test, with the bound `2^-63 |zh| + 2^-78 |v.hi|`.
6. Where the test fails, about one input in 2^10 near `x = 0` and far fewer elsewhere, the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add; `ln_1p_const`, and the run-time function on every other target, use the portable path above. The hardware path forms the same reduction of `t` (as `ln`'s hardware path does), joins the remainder as `z_t.lo + RN(dt 2^-e) R` with one fused multiply-add instead of a product and a sum, and continues as `ln`'s hardware path, with its bound `2^-63 |zh| + 2^-77 |h.hi|`.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`. The fast path is `ln`'s, applied to a `z` that is exact up to the rounding of `d`, so `ln`'s analysis carries over with one term added.

- **`ln`'s terms.** Under `1.1 * 2^-64 |z|` from the polynomial, dropping `zl` from `z^2 Q`, evaluating `z^2 Q(zh)` and summing the low parts; and, where `S = E C_HI + L1.hi + L2.hi != 0`, the tables' and the sums' absolute errors, under `2^-79.1` relative, and `E`'s, under `2^-94` relative. See [`ln`](f64-ln-log10.md#error-analysis). They hold for `|z|` on `I1P`, whose bounds differ from `ln`'s range by under `2^-52`.
- **The remainder.** `|d| <= 2^-53 (1 + z) < 2^-52.99`, so `RN(dt 2^-e R)` rounds by under `2^-106` and its sum with `z_t.lo` (`|z_t.lo + d| < 2^-52`) by under `2^-105`: `z` is within `2^-104.4` of `1 + x` reduced, which moves `ln(1 + z)` by under `2^-104.4`. Where `R` is 1 or 1/2 this is 0. Elsewhere `x` lies at least `2^-13` from 0 and `|ln(1 + x)| > 2^-13.1`, so it is under `2^-91.3` relative.

In all, under `1.1 * 2^-64 |z|` and `2^-79` relative, which `2^-63 |zh|` and `2^-78 |v.hi|` cover with the test's own margin of `2^-104` relative. Where `S = 0`, `x` is within the reach of `z` of 0 and the error is relative to `|z|`, so the result keeps its full relative precision down to `|x| = 2^-53`.

The largest measured error, against the 382-bit value, is 0.28 of the bound.

### Fast path, hardware

`ln`'s hardware analysis, under `1.1 * 2^-64 |z|` and `2^-78.7` relative, with the remainder joined in one rounding instead of two: under `2^-105` in `z`. The bound `2^-63 |zh| + 2^-77 |h.hi|` covers it.

### Fixed-point path

Where the test fails, `ln(1 + x) = ln(2) log2(1 + x)` is computed from the exact `1 + x` in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`):

1. **`1 + x` exactly.** `x = M 2^q` with the integer `M`, and `(1 + x) 2^-s` with `s = max(0, q + 52)` is `2^-s ± M 2^(q - s)`: every bit lies at or above `2^-F` (`q >= -105` for `|x| < 1`, and `q - s = -52` otherwise), except `2^-s` once `s > F` (`x > 2^74`), which is dropped, one unit short at most.
2. **Normalization** to `2^E m'` with `m'` in `[1, 2)`, exact: a shift left, or, for `1 + x >= 2^(s + 1)`, a shift right by one bit, which drops none, as the lowest bit lies at `2^-min(52, s)`.
3. **Anchor.** `a = k/16`, `k = round(16 m')` from the top bits, and `s = |m' - a|/(m' + a)` by binary long division (`fixed::div`), at most one unit short. Near 1 (`E = 0` with `a = 1`, or `E = -1` with `a = 2`), `|m' - a|` is first scaled by `2^t` into `[2, 4)`, `t <= 54`, so `s 2^t` keeps `F` bits of relative precision down to `|x| = 2^-53`.
4. **`log2(1 + x)`** as for [`log2`](f64-log2.md), from `ln(m') = ln(a) ± 2 atanh(s)` (or `±2 atanh(s)` alone near 1), within `F/2 + 16` units of `|log2(1 + x)|` at its scale; the one unit dropped in step 1 moves `ln(m')` by under one unit, inside that bound.
5. **Scaling** by `ln(2)` truncated, as for `ln`: within `F/2 + 16` units, and the rounding to `f64` of both ends of the interval decides the result where they round the same way and neither is a tie.

As for `ln`, the value is above `0.2` at its scale, so the bound is under `2^-117.5` relative at 126 bits and `2^-372` at 382.

This is Ziv's strategy, as for `ln`: every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-372` relative of a midpoint without being one. The hardest inputs of CORE-MATH's list of worst cases lie `2^-100.8` ulp from a midpoint (`0x3cd8000000000003` and `0xbcd7fffffffffffd`, near `±1.5 * 2^-50`, where the terms `x^2/2` and `x^3/3` of the series almost cancel against the grid), about `2^-153` relative: inside the 126-bit bound, and decided at 382 bits.

## Verification

The function has 2^64 inputs, so no exhaustive run covers them. The runs below check it against MPFR (`crmath-verify`, 53-bit precision), each path on its own.

- Every input of CORE-MATH's list of worst cases, 347 771 (`crmath-verify worst <log1p.wc> f64::ln_1p f64::ln_1p_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::ln_1p f64::ln_1p_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges f64::ln_1p f64::ln_1p_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the neighbours of -1); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `ln_1p_const` has the same digest as `ln_1p`.
- `const` evaluation of `ln_1p_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values and the neighbours of -1, that both fast paths and the 126-bit and 62-bit fixed-point paths agree with the 382-bit path wherever they decide, and that the fast path's error, on the portable path and on AArch64 the hardware path, measured against the 382-bit value, lies within the bound it hands the rounding test: near 0 on either side of `2^-13`, near -1, next to `2^n - 1` where `1 + x` changes binade, where `1 + x` lies next to an edge between the first reduction's cells, for large `x`, and at random.

## Exception table

None.
