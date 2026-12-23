# `crmath::f64::asinh`, `acosh` and `atanh`, with `const` twins

The inverse hyperbolic sine, cosine and tangent of `f64` values, each correctly rounded to nearest, ties to even. They replace Rust's `f64::asinh`, `f64::acosh` and `f64::atanh`.

Source: [`crates/crmath/src/f64/inv_hyperbolic.rs`](../../crates/crmath/src/f64/inv_hyperbolic.rs), with [`ln_1p`](f64-ln-1p.md)'s reduction, tables, polynomial and fixed-point path in [`log.rs`](../../crates/crmath/src/f64/log.rs), and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs). No new tables. The method is that of crmath's [`f32` inverse hyperbolics](f32-asinh-acosh-atanh.md); CORE-MATH's (Sibidanov and Zimmermann) also take a logarithm of an argument formed in double-double, with their own reduction.

## Special values and thresholds

| `x` | `asinh` | `acosh` | `atanh` |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | `x`, quieted |
| `±0` | `x` | NaN (domain error) | `x` |
| `+inf` | `+inf` | `+inf` | NaN (domain error) |
| `-inf` | `-inf` | NaN (domain error) | NaN (domain error) |
| `\|x\| < 2^-26` | `x` | NaN (domain error) | |
| `\|x\| < 2^-27` | | | `x` |
| `x = 1` | | `+0` | `+inf` |
| `x = -1` | | NaN (domain error) | `-inf` |
| `x < 1` | | NaN (domain error) | |
| `\|x\| > 1` | | | NaN (domain error) |

Below `2^-26`, `x - asinh(x) < |x|^3/6 < 2^-54.58 |x|`, under half the spacing of `f64` values below `x`, even where `x` is a power of 2; `asinh` still rounds to `x` a little beyond, and the general path takes it from `2^-26`. Below `2^-27`, `atanh(x) - x < |x|^3/3 (1 + 2^-50) < 2^-55.58 |x|`, under half the spacing above `x`; at `2^-27` it still rounds to `x`, and the general path takes it. The thresholds are checked in mpmath at 600 bits and against MPFR (`crmath-verify edges`).

`asinh` and `atanh` are odd. Exact results: only `asinh(0)`, `atanh(0)` and `acosh(1)`, by the argument of the [`f32` functions](f32-asinh-acosh-atanh.md): an algebraic nonzero result `y` would make `e^y` algebraic, which Lindemann–Weierstrass rules out, and the midpoints between `f64` values are rational. So no result is exact or halfway. No result overflows: the largest is `asinh(f64::MAX) = acosh(f64::MAX)`, about 710.48, and `atanh` of the greatest `f64` below 1 is about 18.71. Every result on the general path is a normal `f64`, at least `2^-27` in magnitude (`acosh` of the least `f64` above 1 is `2^-25.5` rounded).

## Method

Each function is `ln(1 + t)`, halved for `atanh`, for `a = |x|` (`x` itself for `acosh`), with `t` formed so that no step cancels:

```text
asinh(a) = ln(1 + t),     t = a + (sqrt(1 + a^2) - 1)
acosh(a) = ln(1 + t),     t = d + sqrt(d (d + 2)),  d = a - 1
atanh(a) = ln(1 + t)/2,   t = 2a/(1 - a)
```

1. **Special values and thresholds** from the bits of `x`, with one comparison for each function.
2. **The series**, for `asinh` and `atanh` below `2^-13`: `a + a^3 P(a^2)` with the Taylor coefficients `-1/6, 3/40, -5/112` and `1/3, 1/5, 1/7`, as the pair `a` and `a p`, `p = a^2 (c0 + a^2 (c1 + a^2 c2))`, with the bound `2^-76 a`.
3. **`t` in double-double** elsewhere, below `2^28` for `asinh` and `acosh`.
   - `asinh`: `1 + a^2` from an exact product and a TwoSum, the low parts joined with one rounding; `sh = RN(sqrt((1 + a^2).hi))`; `sl = (r + y.lo) sh RN(0.5/y.hi)` with the remainder `r = y.hi - sh^2` exact (an exact product and Sterbenz's lemma), the Newton correction of the square root, `0.5/y.hi` standing in for `1/(2 sh)` so that the division runs beside the square root, not after it; then `a + (sh - 1)` by TwoSum, `sh - 1` exact, and `sl` joined to the low part.
   - `acosh`: `d = a - 1` is exact (Sterbenz below 2, and a multiple of `ulp(a)` under `2a` above); `d (d + 2) = d^2 + 2d` and its square root as for `asinh`, and `d + sh` by TwoSum, with `sl` joined to the low part.
   - `atanh`: `1 - a` exactly as a double-double by Fast2Sum, `q = RN(2a/(1 - a).hi)`, the remainder `2a - q (1 - a).hi` exact by an exact product and Sterbenz's lemma, less `q (1 - a).lo`, times `RN(1/(1 - a).hi)`, formed beside the first division.
4. **The logarithm**, `ln_1p`'s fast path: `1 + t` as `two_sum(1, t.hi)`, then `t.lo` joined with one rounding and a Fast2Sum; the reduction `1 + t = 2^E m (1 + z)` with `ln_1p`'s two tables, the low part of `1 + t` entering `z` through its scaled product with the tables' reciprocal; and `ln(1 + t) = E ln 2 + L1 + L2 + log1p(z)`, with `ln`'s polynomial and its bound, `2^-63 |z| + 2^-78 |ln(1 + t)|`. `atanh` halves the value and its bound, exactly.
5. **Large inputs**, from `2^28` for `asinh` and `acosh`: `ln(a ± 1/(4a)) + ln 2`, the same reduction with `±1/(4a)` as the low part and `E` one higher. This is `ln(2a) ± 1/(4a^2) - 1/(32 a^4)`, within `1/(16 a^4) < 2^-116` of `asinh(a)` and `acosh(a)`, both over 20.
6. **Rounding test** on the pair, with the bound handed on, and the sign of `x` onto the bits for `asinh` and `atanh`.
7. Where the test fails, the **fixed-point path** (below), first with 126 fractional bits, then 382. That is about one input in `2^16` for `atanh`, `2^19` for `asinh` and under `2^21` for `acosh` over uniformly random bit patterns on the general path; one in `2^14` for `asinh` and `atanh` between `2^-13` and 1; and one in `2^11` for `acosh` with `x - 1` log-uniform from `2^-52` to `1/2`, where `ln(1 + t)` is small and its bound mostly `ln`'s `2^-63 |z|`.

A relative error `δ` in `t` moves `ln(1 + t)` by `t/((1 + t) ln(1 + t)) δ`, at most `δ`, since `t/(1 + t) <= ln(1 + t)` for `t > 0`. So `t`'s error passes to the result at most unchanged.

## Hardware path

On AArch64 the run-time functions use the hardware's fused multiply-add and square root: `a^2`'s and `d^2`'s exact products, the square root's remainder and `atanh`'s remainders in one fused multiply-add each, the series' polynomial, and `ln_1p`'s hardware reduction and evaluation, with its bound `2^-63 |z| + 2^-77 |ln(1 + t)|`. On x86, x86-64 and WebAssembly with `simd128`, `asinh` and `acosh` use only the hardware square root, which returns the portable square root's bits, with every other operation the portable path's in the same order: the same result for every input. The `const` twins, and every other target, run the portable path. Each path is verified on its own.

## Error analysis

### Fast path

With `u = 2^-53`, relative to the result.

- **`t`**. For `atanh`, the quotient's correction is within `3u` of the remainder's quotient, under `2^-102.9 t` in all. For `asinh` and `acosh`, `y = 1 + a^2` or `d (d + 2)` is within `2^-105 y`, its square root's correction within `2^-103.4 sh` of `sqrt(y) - sh` (the Newton step's second-order term, `0.5/y.hi` for `1/(2 sh)`, and four roundings on a correction under `2^-52 sh`), and joining `sl` to `t`'s low part rounds by under `u (|t.lo| + |sl|)`. For `acosh`, `t >= sh`, so `t` is within `2^-102.5 t`; for `asinh`, `t` is as small as `a` while `sh` is near 1, so within `2^-89.5 t` at `a = 2^-13`, and `2^-102.5 t` from `a = 1`.
- **`1 + t`**. Joining `t.lo` rounds by under `2^-105 (1 + t)`, as `|1 + t - (s.hi + s.lo)|` and `|t.lo|` are each under `u (1 + t)`, and so moves the logarithm by under `2^-105` absolute. Where the reduction's tables and `E` are zero, `z` is `1 + t - 1` and the bound's `2^-63 |z|` has a slack of `0.45 * 2^-63 |z|` over the polynomial's `1.1 * 2^-64 |z|`, which takes it for `|z| > 2^-41.8`; there `|z| > t/2 >= 2^-26.5`. Elsewhere `|ln(1 + t)| > 2^-13.41`, and it is under `2^-91.5` relative.
- **The logarithm.** For an exact `1 + t`, `ln_1p`'s analysis gives under `1.1 * 2^-64 |z|` for the polynomial and `2^-92.5` absolute for the tables and the summation, where `|ln(1 + t)| > 2^-13.41` (`2^-92.1` on the hardware path): under `2^-79.09` relative, against `2^-78` (`2^-77`) in the bound. The bound's slack, over `2^-78.9` relative, takes the `2^-89.5` of `t` and the `2^-91.5` of `1 + t`.
- **Large inputs.** `ln(a ± 1/(4a)) + ln 2` is within `2^-116` of the function, `1/(4a)` rounds by `u` relative to a term under `2^-58` of the result, and the low part enters the reduction as `t.lo` does.
- **The series.** The tail after `a^7` is under `2^-107.2 a`; the coefficients' roundings, `a^2`'s, the polynomial's three, and `a p`'s are each under `u |p|` with `|p| < 2^-27.58` (`atanh`; `2^-28.58` for `asinh`), under `2^-78.26 a` in all; the rounding test's own margin, `u (|a p| + 2^-76 a)`, is under `2^-80.5 a`. Under `2^-77.9 a` in all, which `2^-76 a` covers.

The largest measured ratio of error, with the test's margin, to the bound handed on, against the 382-bit value over 100 000 inputs for each function on each path (log-uniform over each range, near the series' and the large branch's thresholds, near `acosh(1)` and `atanh(1)`, and uniform near `t = 1`), is 0.34.

### Fixed-point path

Where the test fails, `t` is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`), as `T 2^tau` with `T` in `[1, 2)` within `e_t` units, and `ln(1 + t)` by `ln_1p`'s fixed-point path from it. `|x| = A 2^q` with `A` in `[1, 2)`, exact (53 bits), and the square root takes `u` in `[1/4, 4)`, as `2 sqrt(u/4)` from 1 on, within 14 units.

- **`atanh`.** `1 - a` is exact (`a >= 2^-27` has no bit below `2^-79`), normalized to `D 2^j` exactly, and `A/D` in `(1/2, 2)` by long division, one unit short, doubled into `[1, 2)` where below 1: `e_t = 2`.
- **`asinh`.** `t = a (1 + g)` with `g = a/(1 + sqrt(1 + a^2))`. For `q >= 0`, `g = (A/2)/(2^-(q+1) + sqrt(2^-(2q+2) + (A/2)^2))`, the square root's argument in `[1/4, 5/4)`; for `q < 0`, `g 2^-q = A/(1 + sqrt(1 + A^2 2^(2q)))`, which keeps `g`'s relative precision before the shift. The square root is within 15 units with its argument's truncations, `g` within 35 and `1 + g` within 36, and `A (1 + g)` in `[1, 4)` within 73, halved into `[1, 2)` where it reaches 2: `e_t = 80`.
- **`acosh`.** `d = a - 1 = D 2^p`, exact for `a < 2` and within 2 units otherwise (`2^-q` dropped past the precision). For `p < 0`, with `p + 1 = 2r + rho`, `sqrt(d (d + 2)) = 2^(r+1) sqrt(u)` with `u = 2^rho D (1 + D 2^(p-1))/4` in `[1/4, 3/2)`, and `t = 2^(r+1) (sqrt(u) + D 2^(p-r-1))`, within 18 units before its normalization doubles it at most. For `p >= 0`, `t = 2^(p+1) D (1 + sqrt(1 + 2^(1-p)/D))/2`, within 23 units. `e_t = 64`.

`ln(1 + t)` from `T 2^tau`: for `t < 2^-5`, `2 atanh(t/(2 + t))` with the quotient scaled into `[1/2, 2)`, which keeps `t`'s relative precision; otherwise `1 + t` normalized and `ln_1p`'s logarithm. The value `V 2^exp` is within `F/2 + 20` units for an exact `t`, and `V` is below 4 and at least `ln(1 + 2^-5) > 2^-5.03` (where `t` is just above `2^-5`, `1 + t` takes the branch near 1 unscaled). `t`'s relative error of `e_t 2^-F` moves `V` by under `4 e_t` units. The bound is `F/2 + 20 + 4 e_t + 1` units, under `2^-112.3`, `2^-112.5` and `2^-114.4` relative at 126 bits and `2^-367.9`, `2^-368.1` and `2^-369.2` at 382, for `asinh`, `acosh` and `atanh`. `atanh` halves the value by its exponent.

The rounding to `f64` (`fixed::round_f64`) of both ends of the interval decides the result where they round the same way and neither is a tie, and the sign of `x` goes onto the bits for `asinh` and `atanh`.

This is Ziv's strategy, as for `exp`: every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-367` relative of a midpoint without being one. The hardest inputs of CORE-MATH's lists lie `2^-62.0` ulp (`asinh`), `2^-62.1` ulp (`acosh`) and `2^-56.9` ulp (`atanh`) from a midpoint, about `2^-115` and `2^-110` relative; the 126-bit level cannot decide the hardest, and the 382-bit level does.

## Verification

The functions have 2^64 inputs each, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision, `mpfr_asinh`, `mpfr_acosh` and `mpfr_atanh`), each path on its own.

- Every input of CORE-MATH's lists of worst cases, 1 174 907 for `asinh`, 1 121 441 for `acosh` and 31 113 for `atanh` (`crmath-verify worst <asinh.wc> f64::asinh f64::asinh_const`, and likewise for the others). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::asinh f64::asinh_const f64::acosh f64::acosh_const f64::atanh f64::atanh_const`), `atanh`'s folded into `[-1, 1]`. No mismatch.
- 35 380 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest; every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases of each (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the digest of its run-time function.
- `const` evaluation of each `const` twin on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`), `acosh`'s reflected above 1 and `atanh`'s folded into `[-1, 1]`. The unit tests check the special values and thresholds; MPFR's results (from mpmath) at the thresholds, at small integers and halves, at the domain's ends and at some of CORE-MATH's worst cases on each branch, for both entry points, the accurate path and both fixed-point levels; that the fast path's error, on each path and for each function, lies within the bound it hands the rounding test, measured against the 382-bit value; that the accurate path at both precisions gives the fast path's result wherever the fast path decides; that `t` at 126 bits lies within `e_t` of `t` at 382, and the 126-bit value within its bound of the 382-bit interval; and that the rounding test's bound scales with the value.

## Exception table

None.
