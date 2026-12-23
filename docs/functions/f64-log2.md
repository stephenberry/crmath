# `crmath::f64::log2` and `log2_const`

The base-2 logarithm of an `f64`, correctly rounded to nearest, ties to even. It replaces Rust's `f64::log2`.

Source: [`crates/crmath/src/f64/log.rs`](../../crates/crmath/src/f64/log.rs), with its tables and polynomial ([`tables/log2.rs`](../../crates/crmath/src/f64/tables/log2.rs), from [`tools/gen/sollya/log2.sollya`](../../tools/gen/sollya/log2.sollya)) and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs).

## Special values

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `±0` | `-inf` | IEEE 754 (divide-by-zero). |
| `x < 0`, `-inf` included | NaN, `0x7ff8_0000_0000_0000` | Domain error. |
| `+inf` | `+inf` | |
| `2^k`, `k` in `[-1074, 1023]` | `k`, exact (`+0` for `x = 1`) | |

For any other positive `x`, `log2(x)` is irrational, so no result is exact or halfway between two `f64` values. Subnormal inputs are normalized first.

## Method

With `x = 2^e m`, `m` in `[1, 2)`:

1. **First reduction.** `i1 = round(64 (m - 1))`, in `0..=64`, picks `R1 ~ 1/m`, a multiple of `2^-9`, so `u = m R1` lies within about `2^-7` of 1. From `i1 = 27` on (`m` above about `sqrt(2)`), the integer part is taken as `E = e + 1` and the table's logarithm carries the `-1`, which keeps `|L1| <= 1/2` and makes `R1[64] = 1/2` give `L1 = 0`, so that for `x` just below 1 the integer part cancels exactly.
2. **Second reduction.** `i2 = round(4096 (u - 1))`, in `[-35, 33]`, picks `R2 ~ 1/u`, a multiple of `2^-14`. It is computed from the exact product in integer arithmetic: with `M = m 2^52`, `m R1 = M (512 R1) 2^-61`, a product below `2^62`, so `i2` is that product less `2^61`, plus `2^48`, shifted right by 49. The table and the range of `z` cover every `u` within `2^-53` of `m R1`, so any rounding of `u` would do as well. `R = R1 R2` is exact, with at most 24 significant bits.
3. **`z = m R - 1`, exactly.** `m = mh + ml` with `mh` the top 26 bits of `m`, so `mh R` (50 bits) and `ml R` (51 bits) are exact, as is `mh R - 1` (Sterbenz), and TwoSum gives `z` as a normalized double-double, `|z| < 2^-12.68`.
4. **`log2(1 + z) ~ K1 z + z^2 Q(z)`**, `Q` of degree 4, with `K1 = K1_HI + K1_LO ~ 1/ln 2` (within `2^-87.3` relative): `K1_HI` has 26 significant bits, so `zh K1_HI` is exact by TwoProduct without fused multiply-add, and the cross terms `zh K1_LO + zl K1_HI` are rounded. `z^2 Q(z)` uses `zh` alone, in binary64.
5. **Sum.** `log2(x) = E + L1 + L2 + log2(1 + z)` with `L = -log2(R)`. The tables' high parts lie on the grid `2^-42`, so `S = E + L1.hi + L2.hi` is exact (`|E| <= 1075`). `S + zh K1_HI` by Fast2Sum (`|S| > |zh K1_HI|` whenever `S != 0`), then the low parts are summed smallest first and the result renormalized by Fast2Sum.
6. **Rounding test** (`f64_if_unambiguous`) with the bound `2^-63 |zh| + 2^-79 |v.hi|`.
7. Where it fails, about one input in 2^10 near `x = 1` and far fewer elsewhere, the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add, which rounds `a b + c` once; `log2_const`, and the run-time function on every other target, use the portable path above. The hardware path:

- forms `z` as `ph = RN(m R)`, `pl = m R - ph` (exact by fused multiply-add) and Fast2Sum of `ph - 1` (exact by Sterbenz's lemma) and `pl`, which applies since `ph - 1` is zero or a multiple of `ulp(ph) > 2 |pl|`: the same normalized double-double as the portable path's;
- forms `zh K1_HI` exactly by fused multiply-add, the same pair as TwoProduct, and the cross terms with one rounding fewer;
- evaluates the tail as `RN(zh^3 RN(zh^2 RN(c5 + zh c6) + RN(c3 + zh c4)) + RN(c2 zh^2))`, which rounds about three times relative to it, like the portable path's, on a shorter dependent chain;
- sums the low parts with the tail last, and applies the rounding test to `h.hi + lo` directly, unnormalized, with the bound `2^-63 |zh| + 2^-78 |h.hi|`.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`, in units of `|z|` (`|log2(1 + z)| > 1.44 |z|`):

- **Polynomial.** Within `2^-71.81` relative of `log2(1 + z)` over the range of `z` (Sollya `supnorm`, with `K1` fixed): under `2^-71.3 |z|`.
- **Dropping `zl` from `z^2 Q`.** `|zl| <= u |zh|`, which moves `c2 z^2` by under `2 |c2| |z| u |z| < 2^-65.15 |z|`.
- **Evaluating `z^2 Q(zh)`.** `|z^2 Q| < 2^-13.15 |z|`, and its evaluation rounds about three times relative to it (`zh^2`, `c2 + zh (...)`, the product; the inner terms are below `2^-13` of `c2`): under `2^-64.57 |z|`.
- **Cross terms.** `p.lo`, `zh K1_LO` and `zl K1_HI` are all under `2^-26 |z|`, so their roundings are under `2^-78 |z|`.
- **Summing the low parts.** Two roundings on sums under `2^-13.1 |z|`: under `2^-65.15 |z|`.

In all, under `1.8 * 2^-64 |z|`, which the bound's `2^-63 |zh|` covers. Where `S != 0`, the low parts add absolute errors: the tables' low parts, each within `2^-96` of its value, and four roundings of sums below `1.5 * 2^-42` (`|h.lo| <= 2^-43`, `|L.lo| <= 2^-43`), each under `1.5 * 2^-95` or `2^-95`: under `5.5 * 2^-95 = 2^-92.5`. There `|log2(x)| > 2^-12.88`, so this is under `2^-79.7` relative, which the bound's `2^-79 |v.hi|` covers with the test's own margin of `2^-104` relative. Where `S = 0`, `x` is within the reach of `z` of 1 and the error is relative to `|z|`, so the result keeps its full relative precision down to `log2(1 + 2^-52)`.

### Fast path, hardware

`z` and `zh K1_HI` are the same as on the portable path. Each fused multiply-add rounds once where the portable path rounds twice, the second time by at least as much:

- the polynomial and dropping `zl`, as above: under `2^-71.3 |z|` and `2^-65.15 |z|`;
- the tail: roundings of `zh^2`, `c2 zh^2` and the last fused multiply-add, each relative to the tail, and the others relative to terms under `2^-13` of it: under `2^-64.57 |z|`;
- the cross terms: under `2^-78 |z|`;
- the sum with the tail last: one rounding that scales with `|z|`, under `2^-66.15 |z|`;
- the rounding test's margin on the unnormalized low part: `2^-53 |lo|` with `|lo| < 2^-13.1 |z| + 1.5 * 2^-42`, under `2^-66.1 |z| + 2^-94.4`.

In all, under `1.6 * 2^-64 |z|`, which `2^-63 |zh|` covers. Where `S != 0`, the absolute part is the tables' `2^-95`, four sums under `1.5 * 2^-95` or `2^-95` each, and the margin's `1.5 * 2^-95`: under `7.5 * 2^-95 = 2^-92.1`, which relative to `|log2(x)| > 2^-12.88` is under `2^-79.2`. `h.hi` is within a factor `1 + 2^-12` of the result, and the bound's `2^-78 |h.hi|` covers this with room.

### Fixed-point path

Where the test fails, `log2(x)` is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`):

1. With `m = M 2^-52` and the anchor `a = k/16` nearest `m` (`k` in `16..=32`), `ln m = ln a + 2 atanh(s)` for the exact rational `s = (m - a)/(m + a)`, `|s| <= 2^-6`, with `atanh(s) = s S(s^2)` and `S(w) = sum w^n/(2n + 1)` summed until its terms vanish. `ln a` comes from a table of 17 constants and `1/ln 2` from one more, both shared with `f32::pow` (`tools/gen/sollya/fixed.sollya`).
2. **Near 1** (`e = 0` with `a = 1`, or `e = -1` with `a = 2`), the result is `±2 atanh(|s|)/ln 2` alone, as small as `2^-52`: `s` is formed scaled by `2^t` into `[1/2, 2)`, so the value keeps `F` bits relative.
3. **Elsewhere** `|log2(x)| >= 2^-5.5`, and the result is formed as `±(I + P)` with the integer `I` and `P` in `[0, 1)` (for `e < 0`, `P = 1 - log2 m`), shifted into `[1, 4)`.
4. The rounding to `f64` (`fixed::round_f64`) of the value less and plus the bound; the result is decided where both round the same way and neither is a tie.

The errors, in units of `2^-F`: `s` 1, `s^2` about 1, the series under `0.112 F + 0.4` (`atanh_series`: the powers and terms truncate, at most `F/12` terms are nonzero, and the tail), times `s` and doubled, then the anchor's 2 units and the subtraction or addition, all times `1/ln 2 < 1.443` with its own 2 units: under `0.33 F + 12` in all. For `e < 0` the subtraction `1 - log2 m` turns the deficit into an excess, so the bound is applied on both sides. The scaled values lie above `0.72`, and the test uses `F/2 + 16` units: under `2^-119` relative at 126 bits and `2^-373` at 382.

This is Ziv's strategy, as for [`exp2`](f64-exp2.md): every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-373` relative of a midpoint without being one. The hardest input of CORE-MATH's list of worst cases as listed, `0x3f71ba39ff28e3ea`, lies `2^-55.8` ulp from a midpoint, about `2^-108` relative, far outside the 126-bit bound. Scaling an input by `2^j` adds `j` to the result, which moves the midpoints, so each scaling is a separate case; all of them are checked against MPFR below.

## Verification

The function has 2^64 inputs, so no exhaustive run covers them. The runs below check it against MPFR (`crmath-verify`, 53-bit precision).

- Every input of CORE-MATH's list of worst cases at every scaling by a power of 2 that keeps it a positive `f64` (33 248 significands, 69 754 304 inputs), for each path (`crmath-verify worst <log2.wc> f64::log2 f64::log2_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32, for each path (`crmath-verify random <count> f64::log2 f64::log2_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs for each path (`crmath-verify edges f64::log2 f64::log2_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100 and its neighbours; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `log2_const` has the same digest as `log2`.
- `const` evaluation of `log2_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, every exact power of 2, the neighbours of 1, that both fast paths and the 126-bit and 62-bit fixed-point paths agree with the 382-bit path wherever they decide, on 20 000 inputs over the whole range, near 1 and near other powers of 2, and that the fast path's error, on the portable path and on AArch64 the hardware path, measured against the 382-bit value, lies within the bound it hands the rounding test, at every table cell's edges, next to every product of table factors, near 1 and 4, and at random.

## Exception table

None.
