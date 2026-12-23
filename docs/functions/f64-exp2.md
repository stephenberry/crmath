# `crmath::f64::exp2` and `exp2_const`

`2^x` for `f64` `x`, correctly rounded to nearest, ties to even. It replaces Rust's `f64::exp2`.

Source: [`crates/crmath/src/f64/exp.rs`](../../crates/crmath/src/f64/exp.rs), with its tables and polynomial ([`tables/exp2.rs`](../../crates/crmath/src/f64/tables/exp2.rs), from [`tools/gen/sollya/exp2.sollya`](../../tools/gen/sollya/exp2.sollya)) and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs). The structure of the fast path follows CORE-MATH's `exp2` by Alexei Sibidanov; see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md).

## Special values and thresholds

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `+inf`, or `x >= 1024` | `+inf` | `2^1024` exceeds `f64::MAX`. The largest `x` below 1024 is `1024 - 2^-42`, and `2^(1024 - 2^-42) = 2^1024 (1 - 2^-42.5)` is below the overflow boundary `2^1024 (1 - 2^-54)`, so it is finite. |
| `-inf`, or `x <= -1075` | `+0` | `2^-1075` is half the least subnormal, a tie that rounds to even, `+0`; below it, the result rounds down to `+0`. |
| `\|x\| < 2^-54`, `±0` included | `1` | `\|2^x - 1\| < 2^-54 ln 2 (1 + 2^-54)`, inside `(1 - 2^-54, 1 + 2^-53)`, the values that round to 1. |

The result is exact when `x` is an integer in `[-1074, 1023]`. Every other finite `x` is `p/q` in lowest terms with `q > 1` (a power of 2), and `2^(p/q)` is irrational, so no other result is exact or halfway between two `f64` values. In `(-1075, -1022)` the results are subnormal, and are rounded on the subnormal grid directly.

## Method

1. **Special values and thresholds** from the bits of `x`, as above.
2. **Reduction**, exact: `k = round(4096 x)` by adding `1.5 * 2^52` to `4096 x` (`|4096 x| < 2^23`), and `z = (4096 x - k)/4096`, `|z| <= 2^-13`. `4096 x - k` is exact: a multiple of `ulp(4096 x)` below 1/2 in magnitude, so at most 52 significant bits.
3. **Tables**: with `e = k >> 12`, `i0 = (k >> 6) & 63` and `i1 = k & 63`, `t = T0[i0] T1[i1] ~ 2^(i0/64 + i1/4096)`, in `[1, 2)`, from two 64-entry tables of double-doubles multiplied in double-double.
4. **Polynomial**: `q = z ((c1 + z c2) + z^2 (c3 + z c4)) ~ 2^z - 1`, in binary64, `|q| < 2^-13.5`, and `v = t.hi + (t.lo + t.hi q)` by Fast2Sum, a double-double near `2^(x - e)`, in `(1/2, 2)`.
5. **Rounding test** (`f64_if_unambiguous`) on `v` with the bound `2^-50 |z| + 2^-69 v.hi`, then scaling by `2^e`, exact for every normal result (for `e = 1024`, by `2 * 2^1023`). For `e <= -1022`, where the result may be subnormal, `r = v 2^(e + 1022)` is formed exactly and rounded on the grid `2^-52`: directly for `r >= 1`, and as `RN(1 + r) - 1` below, with `1 + r` exact as a double-double.
6. Where the test fails, about one input in 2^11, the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add, which rounds `a b + c` once; `exp2_const`, and the run-time function on every other target, use the portable path above. The hardware path:

- reduces with `RN(4096 x + 1.5 * 2^52)` and `RN(x - k/4096)` in one instruction each, which give the same `k` and `z` as the portable steps, since those values are exact or round once the same way;
- multiplies the tables as `p = RN(T0.hi T1.hi)` and `t_lo = (T0.hi T1.hi - p) + RN(T0.hi T1.lo + RN(T0.lo T1.hi))`, the first term exact by fused multiply-add, and leaves `p + t_lo` unnormalized;
- evaluates `q = z RN(z^2 RN(c3 + z c4) + RN(c1 + z c2))` with fused multiply-adds;
- forms the value as `hi = p` and `lo = RN(p q + t_lo)`, unnormalized, and applies the rounding test to it directly, with the relative term of the bound taken on `p`. The rounding for subnormal results normalizes `hi + lo` first, exactly, by Fast2Sum.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`:

- **Tables.** Each entry is within `2^-106` relative of its value (the low part is rounded to nearest), and the double-double product adds at most `7 * 2^-106` (`dd::mul`): `t` is within `9 * 2^-106 < 2^-102.8` relative of `2^(k/4096 - e)`.
- **Polynomial.** `1 + q(z)` is within `2^-69.77` relative of `2^z` on `[-2^-13, 2^-13]` (Sollya `supnorm`).
- **Evaluation.** In `c1 + z c2`, `|z c2| < 2^-15`, and the `z^2` term is under `2^-30`, so the bracket `f ~ q/z`, at most `0.6932`, carries two roundings of about `0.6932 u` each and negligible others: under `1.387 u`. Multiplying by `z` adds `0.6933 u |z|`, so `q` is within `2.08 u |z|`. Times `t.hi < 2`, that is `4.16 u |z|`; the product `t.hi q` rounds by under `1.387 u |z|`, and adding `t.lo` (`|t.lo| <= 2^-53`) by under `1.387 u |z| + 2^-106`. Fast2Sum is exact (`t.hi >= 1 > 2^-13 > |t.lo + t.hi q|`). In all, under `7 u |z| + 2^-106`.

The test's bound is `2^-50 |z|`, which is `8 u |z|`, plus `2^-69 v.hi`, which covers `2^-69.77 + 2^-102.8` relative, the `2^-106`, and the test's own margin of `2^-104` relative. On the subnormal path, `r` and its error scale together by an exact power of 2, and forming `1 + r` adds one rounding under `2^-105`, covered by an extra `2^-103` in the bound.

### Fast path, hardware

Each fused multiply-add rounds once where the portable path rounds the product and then the sum, so its error is at most the portable path's second rounding:

- **Tables.** `p + (T0.hi T1.hi - p)` is the exact product of the high parts, as in `dd::mul`; the cross terms round twice instead of three times, and their sum with the exact error once, as in `dd::mul`; the dropped `T0.lo T1.lo` is under `u^2` relative. So `p + t_lo` is within `7 * 2^-106` relative, and the tables within `2^-102.8` as before. `|t_lo| < 2^-53 + 2^-51 < 2^-50.7`.
- **Evaluation.** The bracket carries two roundings of under `0.6932 u` each, as before, and `q` is within `2.08 u |z|`; times `p < 2`, `4.16 u |z|`. `RN(p q + t_lo)` rounds once, by under `1.387 u |z| + 2^-103.7`. In all, under `5.55 u |z| + 2^-103.7`.
- **Unnormalized value.** The rounding test's margin includes `2^-53 |lo|`, which for `|lo| <= 1.387 |z| + 2^-50.7` is under `1.39 u |z| + 2^-103.7`. With it, under `6.94 u |z| + 2^-102.7`.

The bound's `8 u |z|` covers the first term, and `2^-69 p` (`p` is within a factor `1 + 2^-13` of the value) covers the polynomial's and tables' error and the `2^-102.7`.

### Fixed-point path

Where the test fails, `2^x` is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation rounds toward zero, by at most one unit `2^-F`):

1. `x = K + f` with the integer `K = floor(x)` and `f` in `[0, 1)`, exactly: `|x| >= 2^-54` makes `x` a multiple of `2^-106`, inside the 126 fractional bits. An integer `x` gives `2^K` exactly.
2. `2^f = e^(f ln 2) = e^(j/16) e^g` with `j = floor(16 f ln 2)`, `0 <= g < 1/16`, `e^(j/16)` from a table of 12 constants (shared with `f32::pow`, from `tools/gen/sollya/fixed.sollya`) and the series of `e^g`, summed until its terms vanish.
3. The rounding to `f64` (`fixed::round_f64`) of `2^K` times the computed value and of `2^K` times the value plus the bound, subnormal results included; the result is decided where both round the same way and neither is a tie.

The computed `2^f` is at most `5F/4 + 16` units below the exact value (`exp2_frac_err`): `ln 2` truncated costs under 6.6 units through `e^(j/16) e^g`, the series is short by under `0.55 F + 2.4` units (two truncations per term, at most `F/4` nonzero terms, and the tail), times `e^(j/16) < 2`, the anchor by under 2 units times `e^g < 1.07`, and the last product by 1: under `1.1 F + 15` units. As `2^f >= 1`, that is under `2^-118.5` relative at 126 bits and `2^-373` at 382.

This is Ziv's strategy: every result the 126-bit test decides is justified by the proven bound, and so is every result the 382-bit test decides. Where that test fails too, the 382-bit value is rounded as it stands, which is wrong only for an input whose result lies within `2^-373` relative of a midpoint without being one. The hardest input of CORE-MATH's list of worst cases, `0x3f5e4596526bf94d`, lies `2^-60.5` ulp from a midpoint, about `2^-113` relative, so the 126-bit path decides every listed case.

## Verification

The function has 2^64 inputs, so no exhaustive run covers them. The runs below check it against MPFR (`crmath-verify`, 53-bit precision with subnormal rounding).

- Every input of CORE-MATH's list of worst cases, 77 182 inputs, for each path (`crmath-verify worst <exp2.wc> f64::exp2 f64::exp2_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32, for each path (`crmath-verify random <count> f64::exp2 f64::exp2_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs for each path (`crmath-verify edges f64::exp2 f64::exp2_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, power of 2 and its neighbours); every integer from -1100 to 1100, its neighbours and the half above it (the exact results and thresholds); and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `exp2_const` has the same digest as `exp2`.
- `const` evaluation of `exp2_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values and thresholds, every exact power of 2 on both paths, that both fast paths and the 126-bit and 62-bit fixed-point paths agree with the 382-bit path wherever they decide, on 20 000 inputs spread over the normal and subnormal ranges and next to -1022, and that the fast path's error, on the portable path and on AArch64 the hardware path, measured against the 382-bit value, lies within the bound it hands the rounding test, across every pair of table indices and at random.

## Exception table

None.
