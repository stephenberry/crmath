# `crmath::f32::pow` and `pow_const`

`x^y` for `f32` `x` and `y`, correctly rounded to nearest, ties to even. It replaces Rust's `f32::powf`. For an `i32` exponent, [`powi`](f32-powi.md) is correctly rounded too, and for every integer `y` the two agree.

Source: [`crates/crmath/src/f32/pow.rs`](../../crates/crmath/src/f32/pow.rs), with `log2`'s reduction tables ([`tables/log2.rs`](../../crates/crmath/src/f32/tables/log2.rs)), `exp2`'s table of `2^(i/64)` ([`tables/exp2.rs`](../../crates/crmath/src/f32/tables/exp2.rs)), its own polynomials and fixed-point constants ([`tables/pow.rs`](../../crates/crmath/src/f32/tables/pow.rs), from `tools/gen/sollya/powf.sollya`), and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs).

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
| finite, negative | finite, not an integer | NaN (domain error, `0x7fc0_0000`) |

These follow C23, which settles the cases IEEE 754 leaves open (`pow(1, NaN)`, `pow(NaN, 0)`, `pow(-1, ±inf)`). For finite negative `x` and integer `y` the result is `|x|^y`, negated for odd `y`; every `|y| >= 2^24` is an even integer. Otherwise the result overflows to `+inf` from `2^128 (1 - 2^-25)` and rounds to zero at `2^-150` and below.

## Exact and halfway results

`x^y` is often exact (`9^1.5 = 27`, `2^-3 = 0.125`) and sometimes exactly halfway between two `f32` values (`(1 + 2^-12)^2`). With `|x| = M 2^E` and `|y| = Y 2^F` for odd integers `M` and `Y`:

- If `F >= 0`, `y = n` is an integer. For `M = 1`, `x^n = 2^(E n)` is exact. For `M >= 3`, `M^n` is odd, so `x^n` is exact or halfway only if `n >= 1` and `M^n < 2^25` (25 significant bits), which bounds `n` by 15: the cases of [`powi`](f32-powi.md).
- If `F < 0`, `y = ±Y/2^f` with `f = -F`, and `x^y = (M^Y 2^(E Y))^(±1/2^f)` is rational only if it is a perfect `2^f`-th power: since `Y` is odd, `M` must be `N^(2^f)` for an integer `N`, and `2^f` must divide `E Y`. Then `x^y = N^(±Y) 2^(±E Y/2^f)`. For `N = 1` that is a power of 2, exact. For `N >= 3` it is exact or halfway only if `y > 0` and `N^Y < 2^25`; since `M = N^(2^f) < 2^24` and `3^16 > 2^24`, that needs `f <= 3`.

Any other `x^y` is irrational or has a denominator that is not a power of 2, so it is neither exact nor a midpoint. Where the fast path's rounding test fails, these cases are detected from the bits of `x` and `y` (with an integer square root for the roots), formed exactly in binary64 (at most 25 significant bits) and rounded once, ties to even. Exact results that are `f32` values already pass the rounding test, which only halfway results never do.

## Method

1. **Special values**, `x` or `y` zero, infinite or NaN, on a cold path. For negative `x`, the parity of `y` gives the sign, or a domain error.
2. **`log2|x|`** with `log2`'s reduction: `|x| = 2^e m`, the leading 7 fraction bits of `m` select `R ~ 1/m` from a 128-entry table, `z = m R - 1` is exact with `|z| < 2^-7` and at most 40 significant bits, and `log2|x| = E + L + log2(1 + z)` with `E` an integer and `L` a double-double from the table. `log2(1 + z) = C1_A z + (C1_B z + z^2 Q(z))`, with `C1_A + C1_B = RN(1/ln 2)` split so that `C1_A` has 13 significant bits and `C1_A z` is exact, and `Q` of degree 5, evaluated as `(C1_B z + z^2 (c2 + c3 z)) + z^4 ((c4 + c5 z) + z^2 (c6 + c7 z))`. The sum `E + L + log2(1 + z)` is formed as a double-double `(hi, lo)` by three Fast2Sums, the last adding `C1_B z + z^2 Q(z)`, the last term ready, with `|lo| < 3 ulp(hi)`.
3. **`t = y log2|x|`** as `th + tl`: `hi`'s leading 29 bits times the 24 of `y` is exact in binary64, `th`; the rest, `y (hi2 + lo)`, is under `2^-27.9 |t|`.
4. **Range exits**: `th >= 129` overflows, and `th <= -151` rounds to zero, since `|tl|` is far below the margins.
5. **`2^t`**: `k = round(64 th)` by adding `1.5 * 2^46`, whose binary64 neighbours are `2^-6` apart, `z = (th - k/64) + tl` with `|z| <= 1/128 + 2^-20.7`, and `2^t = 2^(k >> 6) T[k & 63] (1 + z r(z))` with `exp2`'s table and a degree-4 polynomial on that slightly wider interval.
6. **Rounding test** with ε = 2^-47 relative, the bit test for normal results and the general test for subnormal ones and overflow.
7. Where it fails, **exact and halfway results** as above, and otherwise the **fixed-point path** at 190 fractional bits, then 382 (below).

## Hardware path

The run-time function on AArch64 evaluates `Q` and the exponential's polynomial with the hardware's fused multiply-add, which rounds less, so the same bounds hold. It also forms `t` as `th = RN(y hi)` and `tl = (y hi - th) + y lo`, the first term exact by fused multiply-add, so `|tl| < 2^-50 |t|` and `tl` is within `2^-102 |t|`; this avoids moving `hi` through the integer unit to split it. `pow_const`, and the run-time function on every other target, use separate multiplications and additions. The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`:

- **`log2(1 + z)`.** The polynomial's relative error is at most `2^-60.69` (Sollya `supnorm` over the exact range of `z`). In `C1_B z + z^2 Q(z)`, `|z^2 Q(z)| < 2^-7.46 |z|` and `|C1_B z| < 2^-13.8 |z|`, and `|z^4 ((c4 + c5 z) + z^2 (c6 + c7 z))| < 2^-22.5 |z|`, so the roundings of the evaluation (about three units of `u` on `z^2 (c2 + c3 z)`, one on each of the two sums, one on `C1_B z`, and a few on the `z^4` term) cost under `2^-58.1 |z|`, that is `2^-58.6` relative to `log2(1 + z) >= 1.43 |z|`. In all, under `2^-58.3` relative to `p = log2(1 + z)`.
- **`log2|x|`.** `L` is within `2^-106` relative. The three Fast2Sums, `E + L.hi`, then `+ C1_A z`, then `+ (C1_B z + z^2 Q)`, are exact with their errors: each first operand is the larger (it is zero, or `|E| >= 1 > |L|`; and `|p_lo| < 2^-7 |sum|` since the terms never cancel by much: `|p| < |L|/2` where `L != 0`, and `|E + L| >= 1/2 > |p|` where `E != 0`, so `|p| <= |log2|x||`). The errors and `L.lo` gather in `lo`, under `3 ulp(hi)`, whose roundings are near `2^-103 |log2|x||`. So `hi + lo` is within `2^-58.2` relative of `log2|x|`.
- **`t`.** `th` is exact and `tl` rounds twice, under `2^-80 |t|` (`2^-102 |t|` on the hardware path). For `|t| < 151`, `|t̂ - t| < 151 * 2^-58.2 < 2^-50.96`, which moves `2^t` by under `2^-51.49` relative.
- **`2^t`.** `z`'s one rounding is under `2^-60` absolute (`2^-60.5` on the result). The polynomial is within `2^-48.54` relative on the interval, the table value within `u`, the final addition rounds once, and the roundings inside `s z r(z)`, a term under `2^-7.4` of `s`, add under `2^-59`: under `2^-48.42`.

Together, under `2^-48.26`, so the test's `2^-47` holds with margin. Over 2^29 pairs with results in range (half with `x` uniform over all bit patterns, half with `x` within 2^16 units of 1), the test failed on 110, one in 2^22.2; the 190-bit fixed-point test decided all of them.

### Fixed-point path

Where the test fails and the result is neither exact nor halfway, `x^y` is computed from the exact inputs in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation rounds toward zero, by at most one unit `2^-F`):

1. `ln m = ln(k/16) + 2 atanh(s)` for the anchor `k/16` nearest `m`, with `s = (m - k/16)/(m + k/16)`, an exact ratio of integers, `|s| <= 2^-6`, and the series `atanh(s) = s sum s^(2n)/(2n + 1)`, summed until its terms vanish; `ln(k/16)` from a table of 17 constants.
2. `log2 m = ln m / ln 2`, and `|log2|x|| = A + B` with an integer `A` and `B` in `[0, 1)`.
3. `|t| = |y| (A + B)`, exactly from `B` (a multiplication by `y`'s odd integer significand and a shift), split into an integer and a fraction, so `|x|^y = 2^K 2^f` with `f` in `[0, 1)`.
4. `2^f = e^(f ln 2) = e^(j/16) e^g` with `j = floor(16 f ln 2)`, `0 <= g < 1/16`, `e^(j/16)` from a table of 12 constants and the series of `e^g`.
5. The rounding test on `2^K e^(j/16) e^g` with the error bound below, and the rounding to `f32` (`fixed::round_f32`), subnormal results and overflow included.

The errors, in units of `2^-F`: `s` 1, `s^2` under 1.04, the `atanh` series under 75 (about two per term, at most 33 terms, and the truncation), `s` times it under 3.2, doubled 6.4, `ln m` under 7.4 with the table constant, `log2 m` under 12.4 with the constant `1/ln 2`. Multiplying by `|y|` scales this, and the shifts add at most 2: `|t|` within `12.4 |y| + 2`. Then `f ln 2` adds 2 and scales by `ln 2`, the exponential series adds under 101 (about two per term, at most 50 terms) plus `1.07` times its input's error, and the final product adds about 2 and doubles the rest: under `18.5 |y| + 213` units in all. The test uses `32 ceil(|y|) + 512`. In range, `|y| < 2^31.5` (for `x != 1`, `|log2|x|| > 2^-23.6`), so at 190 bits the bound is under `2^-151` relative, and at 382 under `2^-343`.

As for [`atan2`](f32-atan2.md), this is Ziv's strategy: every result the 190-bit test decides is justified by the proven bound, and so is every result the 382-bit test decides. Where that test fails too, the 382-bit value is rounded as it stands, which is wrong only for an input whose result lies within `2^-343` relative of a midpoint without being one. Heuristically, with results spread evenly, about `2^64 * 2^-320` such inputs are expected among all 2^64; none is known.

[The worst cases](../worst-cases.md#pow) narrow this. For `|y| <= 2^-16` and for `|y|` beyond about `2^30.7`, it is a proof: the tiny and huge `|y|` analytically, and a complete search over the rest finds 31 336 pairs within `2^-45` units of a midpoint, the largest at 58 identical bits after the round bit, far from the first level's `2^-151` relative, and crmath matches MPFR on all of them. For the other `y`, CORE-MATH's list of 460 544 hard pairs is the evidence, with its largest count also at 58; it agrees with this search on every negative binade where both run, but lacks 14 of its pairs in one band of positive `y`, so it is not taken as complete.

## Verification

The function has 2^64 inputs, so no exhaustive run covers them. The runs below check each path against MPFR.

- Every pair with `|y| <= 2^-16` whose result has at least 44 identical bits after the round bit, found by a complete search over `(y, midpoint)` (`crmath-verify pow-search`; [worst cases](../worst-cases.md#pow)): 31 336 pairs, against MPFR for each path (`crmath-verify worst`). No mismatch. 2528 s for the search.
- CORE-MATH's hard pairs (`powf.wc`, 460 544 pairs, covering the other `y`), against MPFR for each path (`crmath-verify worst`). No mismatch.

- Every exact and halfway result near the `f32` range against MPFR, for each path (`crmath-verify exact f32::pow f32::pow_const`): every power of 2 to every `f32` exponent `y` that keeps `E y` an integer between `-160` and `140`, every odd `M` to every integer `n >= 2` with `M^n < 2^25`, and every perfect `2^f`-th power to `Y/2^f` with `N^Y < 2^25`, at every scale near the range: 750 460 pairs, each also with `x` and `y` moved one unit either way and with both signs of `x`, 13 508 280 pairs per path. No mismatch.
- Exhaustive slices against MPFR for each path (`crmath-verify slices f32::pow f32::pow_const`), 2^32 pairs each: every `x` against `y` = 0.5, 1.5, -0.5, `RN(1/3)`, `RN(pi)` and `RN(-2.5e-3)`, and every `y` against `x` = 2, 10, `RN(0.1)` and `1 + 2^-23`. No mismatch.
- 4 billion pseudo-random pairs against MPFR for each path (`crmath-verify random 4000000000 f32::pow f32::pow_const`), in four kinds: both uniform over all bit patterns; any `x` with `y` drawn from those that keep `x^y` within about `2^±160`; `x` among the 2^17 nearest `f32` values to `±1` with such a `y`, which reaches into the billions; and small integers `x` times powers of 2 with `y = ±n/2^f`, `n <= 40`, `f <= 3`, where exact and halfway results lie. No mismatch.
- Every pair of 1536 binade-edge values of `x` (both signs) and 64 edge exponents, against MPFR for each path (`crmath-verify edges f32::pow f32::pow_const`): 98 304 pairs, including every special value. No mismatch.
- Output digests over the edge pairs and the first 2^24 random pairs: `goldens/f32-binary.txt`. Matched on aarch64 at opt-level 3 and 0, with Cranelift, on wasm32 with and without `simd128` under wasmtime, and on x86_64. `pow_const` has the same digest as `pow`.
- `const` evaluation of `pow_const` on 8192 sampled pairs, in four kinds like the random pairs, matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, sixteen known results (from mpmath at 600 bits), exact roots and powers at several scales, agreement with the verified `powi` for every integer `y` on 450 000 pairs, including `x` near 1 with `|y|` in the millions, and the fixed-point path at both precisions against the fast path on 3000 pairs spread over every kind of input.

## Exception table

None.
