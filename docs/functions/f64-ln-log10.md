# `crmath::f64::ln`, `log10` and their `const` twins

The natural and base-10 logarithms of an `f64`, correctly rounded to nearest, ties to even. They replace Rust's `f64::ln` and `f64::log10`.

Source: [`crates/crmath/src/f64/log.rs`](../../crates/crmath/src/f64/log.rs), shared with [`log2`](f64-log2.md), with the tables and polynomials of [`tables/log.rs`](../../crates/crmath/src/f64/tables/log.rs) (from [`tools/gen/sollya/log.sollya`](../../tools/gen/sollya/log.sollya), which shares the reduction of [`log_reduction.sollya`](../../tools/gen/sollya/log_reduction.sollya) with `log2`), and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs).

## Special values

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `±0` | `-inf` | IEEE 754 (divide-by-zero). |
| `x < 0`, `-inf` included | NaN, `0x7ff8_0000_0000_0000` | Domain error. |
| `+inf` | `+inf` | |
| `1` | `+0`, exact | |

`ln(x)` is exact only for `x = 1`: for any other algebraic `x` it is transcendental (Lindemann). `log10(x)` is exact for `x = 10^k`, `k` in `[0, 22]`, the powers of ten an `f64` holds, and irrational for every other `f64`. So no other result is exact or halfway between two `f64` values; the exact ones are decided by the fast path, as their bound is far smaller than their distance to a midpoint. Subnormal inputs are normalized first.

## Method

As for [`log2`](f64-log2.md), with `b = e` or 10:

1. **Reduction**, shared with `log2` and exact: `x = 2^E m R1^-1 R2^-1 (1 + z)` with the same indices, `R1` and `R2`, and `z = m R - 1` as a normalized double-double, `|z| < 2^-12.68`.
2. **Tables**: `L1 ~ -log_b(R1)` (less `log_b(2)` from `log2`'s split on) and `L2 ~ -log_b(R2)`, each as `L.hi` on the grid `2^-42` and the remainder `L.lo` rounded to nearest. `log_b(2) = C_HI + C_LO` with `C_HI` on the grid `2^-42`, so `E C_HI` is exact for `|E| <= 1075`, and `C_LO` within `2^-102.01` (`ln`) or `2^-101.47` (`log10`) of the remainder.
3. **`log_b(1 + z) ~ K z + z^2 Q(z)`**, `Q` of degree 4.
   - For `ln`, `K = 1`: `zh` is the leading term itself, and `zl` the only cross term, exact.
   - For `log10`, `K = K10_HI + K10_LO ~ 1/ln(10)` (within `2^-81.38` relative), with `K10_HI` of 26 significant bits, so `zh K10_HI` is exact by TwoProduct, and the cross terms `zh K10_LO + zl K10_HI` are rounded, as for `log2`.
   - `z^2 Q(z)` uses `zh` alone, in binary64.
4. **Sum.** `S = E C_HI + L1.hi + L2.hi` is exact, on the grid `2^-42`. `S + zh K_HI` by Fast2Sum, then the low parts, `E C_LO + L1.lo + L2.lo` among them, are summed smallest first, and the result renormalized by Fast2Sum.
5. **Rounding test** (`f64_if_unambiguous`) with the bound `2^-63 |zh| + 2^-78 |v.hi|` for `ln` and `2^-64 |zh| + 2^-77 |v.hi|` for `log10`.
6. Where it fails, about one input in 2^10 near `x = 1` and far fewer elsewhere, the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

The run-time functions on AArch64 use the hardware's fused multiply-add; `ln_const`, `log10_const`, and the run-time functions on every other target, use the portable path above. As for `log2`, the hardware path:

- forms the same `z` and, for `log10`, the same exact `zh K10_HI`, and the cross terms with one rounding fewer;
- forms `S` as `RN(E C_HI + L1.hi) + L2.hi`, exact as before, and `E C_LO + (L1.lo + L2.lo)` with one fused multiply-add;
- evaluates the tail as `RN(zh^3 RN(zh^2 RN(c5 + zh c6) + RN(c3 + zh c4)) + RN(c2 zh^2))`;
- sums the low parts with the tail last, and applies the rounding test to `h.hi + lo` directly, unnormalized, with the bound `2^-63 |zh| + 2^-77 |h.hi|` for `ln` and `2^-64 |zh| + 2^-76 |h.hi|` for `log10`.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`, in units of `|z|`, and of `2^-64 |z|` in the totals.

**`ln`** (`|ln(1 + z)| > 0.9997 |z|`):

- **Polynomial.** Within `2^-82.41` relative of `ln(1 + z)` (Sollya `supnorm`): under `2^-82.4 |z|`.
- **Dropping `zl` from `z^2 Q`.** `|zl| <= u |zh|`, which moves `c2 z^2` (`c2 = -1/2`) by under `u |z|^2 < 2^-65.68 |z|`: `0.31`.
- **Evaluating `z^2 Q(zh)`.** `|z^2 Q| < 2^-13.68 |z|`, with about three roundings relative to it: under `2^-65.1 |z|`, `0.47`.
- **Cross term.** `zl` is exact.
- **Summing the low parts.** Two roundings on sums under `2^-13.68 |z|` where `S = 0`: `0.31`.

In all, under `1.1 * 2^-64 |z|`, which `2^-63 |zh|` covers.

**`log10`** (`|log10(1 + z)| > 0.434 |z|`):

- **Polynomial.** Within `2^-70.2` relative of `log10(1 + z)`, with `K` fixed: under `2^-71.4 |z|`, `0.006`.
- **Dropping `zl`.** `c2 = -1/(2 ln 10)`: under `0.434 u |z|^2 < 2^-66.88 |z|`, `0.14`.
- **Evaluating `z^2 Q(zh)`.** `|z^2 Q| < 2^-14.88 |z|`, three roundings: under `2^-66.3 |z|`, `0.2`.
- **Cross terms.** `p.lo`, `zh K10_LO` and `zl K10_HI` are under `2^-26 |z|`, so their roundings are under `2^-79 |z|`.
- **Summing the low parts.** Two roundings on sums under `2^-14.8 |z|`: `0.14`.

In all, under `0.49 * 2^-64 |z|`, which `2^-64 |zh|` covers.

**Where `S != 0`**, the low parts add absolute errors. With `E = 0`, these are the tables' low parts, each within `2^-96` of its value, and roundings of sums below `1.5 * 2^-42`: under `2^-92.5`, as for `log2`. There `|log2(x)| > 2^-12.88`, so `|ln(x)| > 2^-13.41` and `|log10(x)| > 2^-14.61`, and this is under `2^-79.1` and `2^-77.9` relative. With `E != 0`, `|x 2^-E|` lies in about `[0.707, 1.414)`, so `|log_b(x)| > 0.5 |E| log_b(2)`, and the terms that grow with `E`, the split's error and the rounding of `E C_LO` (`|C_LO| < 2^-43.4`), stay under `2^-94` relative. The bounds' `2^-78 |v.hi|` and `2^-77 |v.hi|` cover these with the test's own margin of `2^-104` relative. Where `S = 0`, `x` is within the reach of `z` of 1 and the error is relative to `|z|`, so the result keeps its full relative precision down to `log_b(1 + 2^-52)`.

### Fast path, hardware

`z`, and for `log10` `zh K10_HI`, are the same as on the portable path. Each fused multiply-add rounds once where the portable path rounds twice, the second time by at least as much, so the terms above hold, with the sum's two roundings replaced by one with the tail last, and the rounding test's margin on the unnormalized low part added: `2^-53 |lo|` with `|lo|` under `2^-13.68 |z|` (`ln`) or `2^-14.8 |z|` (`log10`) plus `1.5 * 2^-42`. In all, under `1.1 * 2^-64 |z|` for `ln` and `0.5 * 2^-64 |z|` for `log10`, which `2^-63 |zh|` and `2^-64 |zh|` cover. Where `S != 0`, the absolute part reaches `2^-92.1`, as for `log2`, under `2^-78.7` and `2^-77.5` relative; `h.hi` is within a factor `1 + 2^-12` of the result, and the bounds' `2^-77 |h.hi|` and `2^-76 |h.hi|` cover it.

### Fixed-point path

Where the test fails, `log_b(x) = log_b(2) log2(x)` is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`): `log2(x)` as for [`log2`](f64-log2.md), as `V 2^exp` within `F/2 + 16` units, then `V c` with `c = ln(2)` or `log10(2)` truncated (under 2 units short, from `tools/gen/sollya/fixed.sollya`) and the product truncated. As `V < 4` and `c < 0.7`, `V c` is within `0.7 (F/2 + 16) + 4 * 2 + 1 < F/2 + 16` units of `c |log2(x)|` at the same scale, and the rounding test uses that bound on both sides. `x = 1` gives 0 exactly.

`V > 0.72` and `c > 0.3`, so `V c > 0.2`, and the bound is under `2^-117.5` relative at 126 bits and `2^-372` at 382.

This is Ziv's strategy, as for `log2`: every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-372` relative of a midpoint without being one. The hardest inputs of CORE-MATH's lists of worst cases lie `2^-62.0` ulp from a midpoint for `ln` (`0x6dbfd15daa6ce332`), about `2^-114.5` relative, decided at 126 bits, and `2^-69.8` ulp for `log10` (`0x5ace12d66744ff81`), about `2^-122` relative, inside the 126-bit bound and decided at 382 bits.

## Verification

Each function has 2^64 inputs, so no exhaustive run covers them. The runs below check both functions against MPFR (`crmath-verify`, 53-bit precision), each path on its own.

- Every input of CORE-MATH's lists of worst cases: 134 960 for `ln` and 65 528 for `log10` (`crmath-verify worst <log.wc> f64::ln f64::ln_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::ln f64::ln_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges f64::ln f64::ln_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100 and its neighbours (for `log10`, the exact results up to `10^3`); and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases of each function (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the same digest as its run-time function.
- `const` evaluation of `ln_const` and `log10_const` on 8192 sampled inputs matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values, every exact power of 10 for `log10`, `ln` of every power of 2 against the 382-bit value, the neighbours of 1, that both fast paths and the 126-bit and 62-bit fixed-point paths agree with the 382-bit path wherever they decide, and that the fast path's error, on the portable path and on AArch64 the hardware path, measured against the 382-bit value, lies within the bound it hands the rounding test, at every table cell's edges, next to every product of table factors, near 1 and 4, and at random. The largest measured error is 0.28 of the bound for `ln` and 0.25 for `log10`.

## Exception table

None.
