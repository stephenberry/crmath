# `crmath::f64::pow` and `pow_const`

`x^y` for `f64` `x` and `y`, correctly rounded to nearest, ties to even. It replaces Rust's `f64::powf`.

Source: [`crates/crmath/src/f64/pow.rs`](../../crates/crmath/src/f64/pow.rs), with `ln`'s reduction and tables ([`log.rs`](../../crates/crmath/src/f64/log.rs), [`tables/log.rs`](../../crates/crmath/src/f64/tables/log.rs)), `exp`'s tables of `2^(i/4096)` and rounding of its result ([`exp.rs`](../../crates/crmath/src/f64/exp.rs), [`tables/exp.rs`](../../crates/crmath/src/f64/tables/exp.rs), [`tables/exp2.rs`](../../crates/crmath/src/f64/tables/exp2.rs)), `log2`'s fixed-point logarithm, and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs).

## Special values

| `x` | `y` | Result |
|---|---|---|
| any, including NaN | `±0` | `1` |
| `+1` | any, including NaN | `1` |
| `-1` | `±inf` | `1` |
| NaN | other | `x`, quieted |
| not NaN | NaN, `x != +1` | `y`, quieted |
| `\|x\| < 1` | `-inf` | `+inf` |
| `\|x\| < 1` | `+inf` | `+0` |
| `\|x\| > 1` | `-inf` | `+0` |
| `\|x\| > 1` | `+inf` | `+inf` |
| `±0` | odd integer, negative | `±inf` |
| `±0` | other negative, including `-inf` | `+inf` |
| `±0` | odd integer, positive | `±0` |
| `±0` | other positive, including `+inf` | `+0` |
| `-inf` | odd integer, negative | `-0` |
| `-inf` | other negative | `+0` |
| `-inf` | odd integer, positive | `-inf` |
| `-inf` | other positive | `+inf` |
| `+inf` | negative | `+0` |
| `+inf` | positive | `+inf` |
| finite, negative | finite, not an integer | NaN (domain error, `0x7ff8_0000_0000_0000`) |

These follow C23, which settles the cases IEEE 754 leaves open (`pow(1, NaN)`, `pow(NaN, 0)`, `pow(-1, ±inf)`). For finite negative `x` and integer `y` the result is `|x|^y`, negated for odd `y`; every `|y| >= 2^53` is an even integer. Otherwise the result overflows to `+inf` from `2^1024 (1 - 2^-54)` and rounds to zero at `2^-1075` and below.

## Exact and halfway results

As for [`f32::pow`](f32-pow.md#exact-and-halfway-results), with `|x| = M 2^E` and `|y| = Y 2^F` for odd integers `M` and `Y`:

- If `F >= 0`, `y = n` is an integer. For `M = 1`, `x^n = 2^(E n)` is exact. For `M >= 3`, `x^n` is exact or halfway only if `n >= 1` and `M^n < 2^54`, which bounds `n` by 34 (`3^35 > 2^54`).
- If `F < 0`, `y = ±Y/2^f` with `f = -F`, and `x^y` is rational only if `M = N^(2^f)` for an integer `N` and `2^f` divides `E Y`. Then `x^y = N^(±Y) 2^(±E Y/2^f)`: a power of 2 for `N = 1`, and for `N >= 3` exact or halfway only if `y > 0` and `N^Y < 2^54`, which needs `f <= 5` (`M < 2^53 < 3^64`).

Every other `x^y` is irrational or has a denominator that is not a power of 2, so it is neither. `pow(9, 16.5) = 3^33` is exact (53 significant bits), and `pow(3, 34)` is a tie (`3^34` is odd with 54). A rounding test never decides a tie, so `pow` forms these results exactly where its test fails.

## Method

`|x|^y = e^t` with `t = y ln|x|`.

1. **Special values** and **domain**: `x` or `y` zero, infinite or NaN go to a cold path. For negative `x`, `y` must be an integer, whose parity gives the result's sign.
2. **Tiny and huge exponents.** For `|y| < 2^-64`, `|t| < 2^-64 * 745 < 2^-54.4`, so `x^y` is within `2^-54.4` of 1 and rounds to 1. For `|y| >= 2^64`, `y` is an even integer and, for `|x| != 1`, `|t| >= 2^64 |ln(1 - 2^-53)| > 2^11`, so the result overflows or rounds to zero.
3. **The logarithm**, in double-double. `ln`'s reduction, exact: `|x| = 2^E R1^-1 R2^-1 (1 + z)`, `z = zh + zl` normalized, `|z| < 2^-12.68`, and its tables, `L1 ~ -ln(R1)` and `L2 ~ -ln(R2)` as `L.hi` on the grid `2^-42` and `L.lo`, with `ln(2) = LN_2_HI + LN_2_LO`. `S = E LN_2_HI + L1.hi + L2.hi` is exact; `h = S + zh` by Fast2Sum; `zh^2` exactly by TwoProduct, and `w = h.hi - zh^2/2` by Fast2Sum (`|h.hi| >= zh^2/2`: `h.hi = zh` where `S = 0`, and `|h.hi| > 2^-13.42` elsewhere). `vh = w.hi`, and the rest gathers in the low part `vl`: the low parts of these sums and of `zh^2`, the cross term `zl (1 - zh + zh^2)` (the derivative of `z - z^2/2 + z^3/3`), `L1.lo + L2.lo + E LN_2_LO`, and last the Taylor tail `zh^3 (1/3 - zh/4 + zh^2/5 - zh^3/6 + zh^4/7)`. `v = vh + vl` is left unnormalized, `|vl| < 2^-25.9 |vh|`, so that `vh` is ready early.
4. **The product.** `y vh = th + p.lo` by TwoProduct, and `tl = y vl + p.lo` by multiply-add, `|tl| < 2^-25.9 |th|`.
5. **Range.** `th > 709.79` overflows (`ln(2^1024 (1 - 2^-54)) = 709.7827`), and `th < -745.14` rounds to zero (`ln(2^-1075) = -745.1332`): the margins are far above the error of `t`.
6. **The exponential**, as `exp`: `k = round(th 4096/ln 2)` (from the multiply-add `th SCALE + SHIFT`), `th - k LN2_4096_HI` exact, `k LN2_4096_LO = c` by TwoProduct, and `a = (th - k LN2_4096_HI) - c.hi` and `zh + z.lo = a.hi + tl` by TwoSums, so that `z = zh + z.lo + a.lo - c.lo` exactly, `|z| < 2^-13.34`, with `zh` ready before the low parts. `e^t = 2^(k/4096) e^z`: the table product `T = T0[(k >> 6) & 63] T1[k & 63]` as `dd::mul` forms it, left unnormalized as `T.hi + T.lo`, `|T.lo| < 2^-51.4 T.hi`, and `T e^z ~ T.hi + T.hi zh + T.hi zh^2 P(zh) + (T.lo + T.hi zl) (1 + zh)`, with `P = 1/2 + zh/6 + zh^2/24 + zh^3/120` in Estrin's form and `zl = z.lo + (a.lo - c.lo)`. `T.hi zh = pz` is exact by TwoProduct, and `pz.hi` joins `T.hi` by Fast2Sum, as `b`; the rest gathers in a low part, `z.lo`'s term last of the computed ones, and `b.lo + pz.lo` added at the end. The result `b.hi + lo` is left unnormalized.
7. **Rounding test**, `exp`'s `round_fast` (which handles overflow and subnormal results), with the bound `(2^-75 |th| + 2^-76) b.hi`. It fails for about one input in 2^13 with `|t|` uniform up to 709 (`fast_path_decides`), more often for large `|t|`, and for every halfway result.
8. Where it fails: **exact and halfway results**, detected from the inputs' integer parts as above and rounded once from the exact integer `M^n` or `N^Y` (at most 54 bits) and power of 2; otherwise the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

Both paths spell the same operations in the same order, with two that differ. TwoProduct by fused multiply-add returns the same pair as Dekker's: both are exact, with the same rounded high part. The multiply-adds `a b + c` (in `tl`, the reductions, the polynomials and the low parts) round once with fused multiply-add and twice without. So `pow` on AArch64 and `pow_const` (and `pow` everywhere else) can compute different values before the rounding test; the error analysis below covers both, and each is verified separately.

## Error analysis

### Fast path

With `u = 2^-53`, and relative errors. A fused multiply-add rounds once where the portable path rounds twice, the second time on the sum; the counts below are the portable path's, which bound both.

**The logarithm**, `v = vh + vl ~ ln|x|`. `ln(1 + z) = z - z^2/2 + z^3/3 - ... `, and with `|z| < 2^-12.68`:

- **Truncation** after `z^7/7`: under `|z|^8/8`, `2^-91.8 |z|`.
- **The tail's coefficients** `1/3`, `1/5`, `1/6` and `1/7`, rounded: under `u |z|^3/3 < 2^-79.9 |z|`.
- **Evaluating the tail.** `|tail| < 0.3334 |z|^3 < 2^-26.94 |z|`, with `zh^2` rounded once, two products, and the inner polynomial's two sums of terms near `1/3` (its other roundings are on terms `2^-12` smaller): under `5u` relative to it, `2^-77.6 |z|`. Dropping `zl` from `z^4` and beyond costs under `u |z|^4`.
- **The low part.** Its sums before the tail round on values under `3u |z|` where `S = 0`, and the last, with the tail, on a value under `2^-26.93 |z|`: under `2^-79.9 |z|` in all.

Where `S = 0` (`E = 0` and both indices 0), every error is relative to `|z|`, and `|ln(1 + z)| > 0.9997 |z|`: under `2^-77.13` relative in all. Where `S != 0` and `E = 0`, `|ln|x|| > 2^-13.41` (as for [`ln`](f64-ln-log10.md)) against `|z| < 2^-12.68`, which scales the terms above by at most 1.66, and the tables' low parts (each within `2^-96`) and their sums' roundings add under `2^-92.5` absolute, `2^-79.1` relative: under `2^-76.2` relative in all. With `E != 0`, `|ln|x|| > 0.5 |E| ln 2`, and `E LN_2_LO`, within `|E| 2^-102` of `E` times the remainder of `ln 2` and rounded below `2^-33.3`, stays under `2^-84` relative. So `v` is within `2^-76.2` of `ln|x|` relative.

`|vl|` is largest where `S != 0` and `E = 0`: the tail under `2^-39.62`, the tables' low parts under `2^-42`, and the other low parts under `2u |vh|`, against `|vh| > 2^-13.41`: `|vl| < 2^-25.96 |vh|`. Where `S = 0` it is under `2^-26.9 |vh|`, and with `E != 0` far smaller.

**The product.** `p` is exact, and `|y vl + p.lo| < 2^-25.96 |th|`, so `tl`'s two roundings are under `2 u 2^-25.96 |th| = 2^-77.96 |th|`, and `|tl| < 2^-25.9 |th|`. So `th + tl` is within `2^-76.2 |t| + 2^-77.96 |th|` of `t`. With `|th| < 745.14`, `|tl| < 2^-16.42`.

**The exponential.** `k` is the integer nearest `4096 th/ln 2` as rounded (once or twice), which makes `|th - k ln(2)/4096| < 2^-13.528`, and with `tl`, `|z| < 2^-13.346`. The reduction is exact but for `a.lo - c.lo`, rounded on values under `2^-65.4` (`|z.lo|` and `|a.lo|` are under `u 2^-13.34`, `|c.lo|` under `2^-76.9`). `LN2_4096_HI + LN2_4096_LO` is within `2^-101.29` of `ln(2)/4096`, so the reduction's constant costs `|k| 2^-101.29 < 2^-88.7 |t|`, as `|k| < 5910 |t| + 1`. The tables' product is within `2^-102.8` relative, as for [`exp2`](f64-exp2.md), and `|T.lo| < 3u T.hi < 2^-51.4 T.hi`. Relative to `T.hi`, with `|zh^2 P| < 2^-27.69`:

- **Taylor truncation** after `z^5/120`: under `|z|^6/720 < 2^-89.5`.
- **`T.hi zh^2 P`**: `zz = RN(zh^2)`, `T.hi zz`, `P`'s two sums near `1/2`, and the multiply-add that joins it to the low part, which rounds the product and the sum: under `6u` relative to it, `2^-78.1`.
- **Dropped `T.lo zh^2 P`**: under `2^-51.4 2^-27.69 = 2^-79.1`.
- **`zl`'s terms.** `(T.lo + T.hi zl) (1 + zh)` is formed from values under `2^-51.4`, with roundings under `2^-103`; dropping `zl^2/2` and `zl`'s terms from `z^3` on costs under `2^-93`.
- **The last sum**, `(b.lo + pz.lo) + ...`, on a value under `2^-27.68`: `2^-80.7`.

In all, under `2^-77.37` relative to the result (`2^-77.52` on the hardware path), besides the `2^-88.7 |t|`.

An error `d` in `t` moves `e^t` by `e^d - 1`, under `1.0001 |d|` here. So the fast result is within `2^-75.83 |t| + 2^-77.37` relative (`2^-76 |t| + 2^-77.52` on the hardware path), and the bound `2^-75 |th| + 2^-76`, taken on `b.hi` (within `2^-27.6` of the result, and `|th|` within `2^-25.9` of `|t|`), covers it with the rounding test's own margin, `u |lo|` with `|lo| < 2^-27.6 b.hi`, under `2^-80.7` (`bound_covers_the_analysis`). The worst error measured on 3 * 2^13 random pairs against the 382-bit fixed-point value is 0.10 of the bound on the portable path and 0.13 on the hardware path, at small `|t|`, and 0.07 and 0.04 with `|t|` up to 709 (`fast_path_within_its_bound`).

### Fixed-point path

In `N`-limb unsigned fixed point, `F = 64 N - 2` fractional bits, each operation truncating by at most one unit `2^-F`:

- **`log2|x|`** as [`log2`](f64-log2.md) computes it: `V 2^j`, `V` within `F/2 + 16` units of its value and `V > 0.72`, so within `2 (F/2 + 16)` units per unit of `V`.
- **`|t| = |y| log2|x|`.** With `|y| = Y 2^q`, `Y` odd, the product `V Y` is exact, over `N + 1` limbs, and the shift by `2^(j + q)` exact to the left and truncating by under one unit to the right: `|t|` is within `2 (F/2 + 16) |t| + 1 <= 2 (F/2 + 16) (I + 1) + 1` units, `I` the integer part of the computed `|t|`.
- **The split.** `t = K + f` with `f` in `[0, 1)`, exact (for negative `t`, `f = 1 - frac`).
- **`2^f`** by `exp2_frac`, in `[1, 2)`, short by at most `5F/4 + 16` units. An error `d` in `f` moves `2^f` by under `2 ln(2) d < 1.4 d`, counted as `2 d`.

The bound is `2 err_t + 5F/4 + 16 + 2` units, with `err_t` the bound of `|t|`'s error, and the rounding test rounds the value with the bound added and subtracted, accepting the result only where both round alike and neither lies on a midpoint. With `|t| < 1076`, that is under `2^18.4` units at 126 bits (`2^-107.6` relative) and `2^19.8` at 382 (`2^-362.2`).

As for [`f32::pow`](f32-pow.md), this is Ziv's strategy: every result the fast test or the 126-bit test decides is justified by a proven bound, and so is every result the 382-bit test decides. Exact and halfway results never reach the fixed-point path. Where the 382-bit test fails too, the 382-bit value is rounded as it stands, which is wrong only for an input whose result lies within `2^-362` relative of a midpoint without being one. Heuristically, with results spread evenly, about `2^128 * 2^-308` such inputs are expected among all 2^128; none is known. Of CORE-MATH's million worst cases for `pow`, the nearest that is not a midpoint lies `2^-118.8` of a unit from one (below).

## Verification

The function has 2^128 inputs, so no exhaustive run covers them. The runs below check the implementation against MPFR, for each path. Times are on 8 cores of a 10-core Apple M1 Max.

- Exact and halfway results, and the pairs around them, against MPFR, for each path (`crmath-verify exact f64::pow f64::pow_const`). Unlike `f32`'s, they cannot all be enumerated: every power of 2, `2^e`, to every `y = t/e` that is an `f64` value with `2^t` near the range; every odd `M` to every integer `n` from 3 to 34 with `M^n < 2^54`, and to `n = 2` every `M` below `2^14` and 2^16 more at random, half of them ties; and every perfect `2^f`-th power of an odd `N` below `2^18`, `f` from 1 to 5, to `Y/2^f` with `N^Y < 2^54`, with 2^16 more square roots at random. Each is placed with its result below the least subnormal, in the subnormal range, at the least normal binade, around 1 and at the greatest finite binade, with `x` and `y` each also moved one unit either way and with `-x` for an integer `y`: 25 788 197 pairs per path. No mismatch, in 11 s per path.
- All 1 005 613 pairs of CORE-MATH's list of worst cases for `pow` (`crmath-verify worst .../pow.wc ...`), for each path: no mismatch. The 128 hardest of them are in `goldens/f64-binary-hard.txt`: 16 ties, and the 112 results nearest a midpoint without lying on one, within `2^-118.8` to `2^-112.4` of a unit, beyond the 126-bit level's reach.
- 2^32 pseudo-random pairs against MPFR for each path (`crmath-verify random 4294967296 ...`), in four kinds: both uniform over all bit patterns; `x` uniform with `y` drawn from those that keep the result within about `2^±1100`; `x` among the 2^20 nearest `f64` values to `±1` with such a `y`, which reaches beyond `2^60`; and `x = ±M 2^E` for an integer `M < 2^12` and `|E| <= 63` with `y = ±n/2^f`, `n <= 64` and `f <= 5`, where exact and halfway results lie. No mismatch, in about 1415 s per path.
- 1932 edge values of `x` against 38 edge exponents of either sign (`crmath-verify edges ...`): 146 832 pairs, including every special value, overflow and underflow. No mismatch.
- Output digests over the edge pairs, 2^24 random pairs and the 128 hardest listed pairs: `goldens/f64-binary.txt`. Matched on aarch64 at opt-level 3 and 0, with Cranelift, on wasm32 with and without `simd128` under wasmtime, and on x86_64. `pow_const` has the same digest as `pow`.
- `const` evaluation of `pow_const` on 8192 sampled pairs, in four kinds like the random pairs, matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, 30 known results from mpmath at 600 bits (CORE-MATH worst cases, overflow and underflow, subnormal results, `x` near 1), exact integer powers, powers of 2 and exact roots at several scales, inexact neighbours of exact results, that the fast path's error lies within its bound, that the bound covers the error analysis', and that it decides all but one input in 1024, that the accurate path's two levels agree with the fast path wherever it decides, there and on subnormal inputs and perfect powers to negative fractional exponents, the exact-result helpers at their limits, and that the two paths agree on 65 536 pairs.

## Exception table

None.
