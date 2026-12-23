# `crmath::f64::sinh`, `cosh` and `tanh`, with `const` twins

The hyperbolic sine, cosine and tangent of `f64` values, each correctly rounded to nearest, ties to even. They replace Rust's `f64::sinh`, `f64::cosh` and `f64::tanh`.

Source: [`crates/crmath/src/f64/hyperbolic.rs`](../../crates/crmath/src/f64/hyperbolic.rs), with `exp`'s reduction constants ([`tables/exp.rs`](../../crates/crmath/src/f64/tables/exp.rs)), `exp2`'s tables, `exp`'s fixed-point path, and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs). The method is that of crmath's [`f32` hyperbolics](f32-sinh-cosh-tanh.md); CORE-MATH's `sinh` and `cosh` (Sibidanov and Zimmermann) take `e^|x|` and `e^-|x|` from the same kind of tables; its `tanh` takes `1 - 2/(e^(2|x|) + 1)` instead, with a polynomial below 1/4.

## Special values and thresholds

| `x` | `sinh(x)` | `cosh(x)` | Reason |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | Contract. |
| `±0` | `x` | 1 | Exact. |
| `\|x\| < 2^-26` | `x` | 1 | `sinh(x) - x < x^3/6 (1 + 2^-50) < 2^-54.58 \|x\|`, under half the spacing of `f64` values on either side of `x`; `cosh(x) - 1 < x^2/2 + x^4/24 < 2^-53`, half the spacing above 1. At `2^-26` itself `cosh` rounds to `1 + 2^-52`. |
| `\|x\| >= 0x1.633ce8fb9f87ep+9` (710.4758...), `±inf` | `±inf` | `+inf` | The least `f64` from which both reach `2^1024 (1 - 2^-54)`; at the `f64` below it they are under `2^1024 (1 - 2^-43.5)`. |

| `x` | `tanh(x)` | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `±0` | `x` | Exact. |
| `\|x\| < 2^-27` | `x` | `x - tanh(x) < x^3/3 < 2^-55.58 \|x\|`, under half the spacing of `f64` values below `x`, even where `x` is a power of 2. At `2^-26`, `tanh` rounds below `x`. |
| `\|x\| >= 0x1.30fc1931f09cap+4` (19.0615...), `±inf` | `±1` | The least `f64` from which `1 - tanh(x)` falls below `2^-54`, half the spacing of `f64` values below 1; at the `f64` below it, `1 - tanh(x)` lies just above. |

The thresholds are checked in mpmath at 300 to 400 bits and against MPFR (`crmath-verify edges`).

The three functions are exact only at 0: for algebraic `x != 0`, `e^x` is transcendental (Lindemann), and an algebraic `sinh(x)` or `cosh(x)` would make `e^x = s ± sqrt(s^2 ± 1)` algebraic, and an algebraic `tanh(x) = t` would make `e^(2x) = (1 + t)/(1 - t)` algebraic. So no result is exact or halfway between two `f64` values.

## Method

The functions are odd and even; both work on `|x|`, and `sinh` takes the sign of `x` at the end.

1. **Special values and thresholds** from the bits of `|x|`, with one comparison.
2. **Reduction**, `exp_m1`'s: `k = round(4096 |x|/ln(2))` and `dx = |x| - k C_HI`, both exact, then `z = dx - RN(k C_LO)` as a double-double by TwoSum, exact, with `|z.hi| < 2^-13.5`.
3. **Tables**, `exp2`'s: `2^(k/4096) = 2^e t+` and `2^(-k/4096) = 2^e' t-`, with `e = k >> 12`, `e' = -k >> 12` and `t± = T0[i0] T1[i1]` in double-double, in `[1, 2)`. `t-` is scaled by `2^(e' - e)`, exact (for `e' - e < -128`, by `2^-128` instead, as `t-` is then far below the precision of `t+`). Then `A = t+ - t-` and `B = t+ + t-`, the high parts by Fast2Sum and the low parts summed with two roundings, so that `2 sinh(kC) = 2^e A` and `2 cosh(kC) = 2^e B`, with `C = ln(2)/4096`.
4. **Addition formulas.** In units of `2^(e - 1)`, `sinh(|x|) = A cosh(z) + B sinh(z)` and `cosh(|x|) = B cosh(z) + A sinh(z)`. Both evaluate `u cosh(z) + v sinh(z)` as `u.hi + v.hi zh` by an exact product and a Fast2Sum, plus `u (cosh(zh) - 1) + v.hi (sinh(zh) - zh + zl) + v.lo zh + u.lo` in binary64, with the Taylor polynomials `zh^2 (1/2 + zh^2/24)` and `zh^3 (1/6 + zh^2/120)`. The Fast2Sum is exact: for `cosh`, `u = B > 1`; for `sinh`, `u = A` is 0 when `k = 0`, at least `2 sinh(C) > 2C` when `k >= 1` and `e = 0`, against `|B zh| <= 2.5 (1/2 + 2^-29) C`, and above 3/4 when `e >= 1`.
5. **Rounding test** on the unnormalized pair, with the bound `2^-73 |hi|`, then the exact scaling by `2^(e - 1)`, as an addition to the exponent field (`e` reaches 1025 just below the overflow threshold, where `2^(e - 1)` is not a binary64 number; the results are normal, from `2^-26` to below `2^1024`).
6. Where the test fails, about one input in 2^19 for each function, the **fixed-point path** (below), first with 126 fractional bits, then 382.

**`tanh`** takes steps 1 to 4 once for both `S`, `sinh`'s value, and `C`, `cosh`'s, which share the reduction, the tables, `A`, `B` and the polynomials in `z`; `2^(e - 1)` cancels in `S/C`. The quotient is a double-double: `q = RN(S.hi/C.hi)`, the remainder `S.hi - q C.hi` exact by an exact product and Sterbenz's lemma, and `(S - q C) RN(1/RN(C.hi + C.lo))`, with the reciprocal formed beside the first division, off the critical chain. `C.lo` must enter that reciprocal: for small `|x|`, `C = 2 + 2 (cosh(z) - 1)` keeps its second term whole in the low part, up to `2^-33.6 C`, far above the precision needed. The rounding test takes the same bound, `2^-73 |q|`, and `x`'s sign goes onto the bits. About one input in 2^19 takes the fixed-point path.

`sinh`'s two terms cancel where `z < 0`, by at most a factor of 3, at `k = 1` and `z = -C/2`: `(sinh(C) + C/2 cosh(C))/sinh(C/2)`. Nothing else cancels. `A` itself is a difference of two values near 1 for small `k`, but its high part is exact (Sterbenz), and its low part, up to `2^-41 |A.hi|`, is carried: it multiplies `cosh(zh) - 1` with the high part.

## Hardware path

The run-time functions on AArch64 use the hardware's fused multiply-add; the `const` twins, and the run-time functions on every other target, use the portable path above. The hardware path reduces with `k` from `RN(|x| SCALE + 1.5 * 2^52)`, as `exp_m1`'s does, so `k` may differ by one from the portable path's where `|x| 4096/ln(2)` lies within `2^-30` of a half-integer, with `|z|` then up to `(1/2 + 2^-30) C`; forms `k C_LO` exactly as a pair, its low part joined to `zl` with one rounding, under `2^-106 |z|`; forms the tables' products as unnormalized pairs `p + t_lo` (`|t_lo| < 2^-50.7`, within `7 * 2^-106`), as `exp`'s hardware path does; and evaluates the polynomials, the exact product and the low parts with fused multiply-adds, rounding no more often than the portable path. `tanh`'s remainder `S.hi - q C.hi` is one fused multiply-add, exact, and `S.lo - q C.lo` joins it in a second. The same bound holds, and both paths are verified on their own.

## Error analysis

### Fast path

Relative to the result `S` in units of `2^(e - 1)`, with `u = 2^-53`, `r = 2^-13.5 > |zh|`, and `M = |u| + |v zh|`, the magnitude of the two terms, at most `3 |S|`.

- **Reduction.** `z` is within `|k| 2^-99.1` of `|x| - kC`, as for `exp_m1`. A change `δ` in `z` changes `S` by `δ` times the other function's value, relatively `δ coth(|x|)` for `sinh` and `δ tanh(|x|)` for `cosh`. For `|x| >= 1`, `|k| coth(|x|)` grows with `|x|` up to `2^22.01`, so the error is under `2^-77.1`; for `|x| < 1`, `|k| coth(|x|) < 2.4/C`, so under `2^-85.3`.
- **Tables and `A`, `B`.** `t±` are within `2^-102.8` relative, and the low parts' two roundings add under `2^-101.5` absolute (with the hardware path's `t_lo`), so `A` and `B` are within `2^-100.5` absolute. Multiplied by `cosh(z) + |sinh(z)| < 1 + 2^-13`, and against `S`: `S > B (1 - 2^-13.5)` for `cosh`; for `sinh`, `B/S <= cosh(kC)/sinh(|x|) < 2^14.2` for `k >= 1` and `e = 0`, where `|x| >= (k - 1/2) C`, and under 2 for `e >= 1`; for `k = 0`, `A = 0` and `B = 2` exactly. Under `2^-86` in all.
- **`u (cosh(zh) - 1)`.** `cosh(zh) - 1 < 2^-28` is computed within `2.5 u` relative; the dropped `zl sinh(zh)` is under `u r^2`, and the polynomial's tail `zh^6/720` under `2^-90.9`; `u.hi + u.lo` and the product round once each. Under `3.2 * 2^-80 |u|`.
- **`v (sinh(z) - zh)`.** The polynomial's three roundings, the sum with `zl`, the dropped `zl zh^2/2` and the tail `zh^7/5040`: under `1.25 * 2^-80 |v zh|`. `v.lo zh` rounds by under `2^-104 |v zh|`, and `v.lo (sinh(z) - zh)`, dropped, is smaller still.
- **Sums.** The products `v.hi zh` and the Fast2Sum are exact. The low part sums six terms, under `2^-27.9 M` in all, with four roundings that matter, each under `2^-81 M`: `2 * 2^-80 M`.
- **Rounding test.** Its own margin, `u (|lo| + err)`, is under `2^-79.3 |S|`, and the bound is taken on `|hi|`, within `2^-26 |S|` of `|S|`.

The roundings in the evaluation are under `6.5 * 2^-80 M = 2^-77.3 M`, so under `2^-75.7 |S|` where `sinh` cancels most, at `k = 1`, where the reduction's error is tiny, and `2^-77.3 |S|` elsewhere. In all, under `2^-75.3 |S|`, which `2^-73 |hi|` covers. The largest measured error, against the 382-bit value over 2 million inputs, is `2^-77.1`, near `|x| = 708`, where the reduction's `|k| 2^-99.1` dominates.

For `tanh`, relative to `q = S/C`:

- **`S` and `C`.** Their evaluation is within `2^-75.7 |S|` and `2^-77.3 |C|`, and the tables and `A`, `B` within `2^-86` each. The reduction's error largely cancels: a change `δ` in `z` changes `S/C` by `δ (coth(|x|) - tanh(|x|)) = 2δ/sinh(2|x|)` relatively, under `δ/|x|`, and `|k|/|x| <= 2/C` for `k >= 1` (for `k = 0`, `z` is exact), so under `2^-85.6`. In all, `S/C` is within `2^-75.28` of `tanh(|x|)`.
- **The division.** The low parts are under `2^-27.9 M`, so `|S.lo| < 2^-26.3 |S|` and `|C.lo| < 2^-27.9 |C|`, and `q.hi = RN(S.hi/C.hi)` is within `2^-25.9` of `S/C`. The remainder's difference with `p.lo` rounds by under `2^-105`; the sum with `S.lo`, the product `q.hi C.lo` and the difference round by under `2^-79.3`, `2^-80.9` and `2^-78.9`; the reciprocal and the final product put `3u` on `q.lo`, under `2^-77.3`. Under `2^-76.6` in all.
- **Rounding test.** Its margin, under `2^-79.3 |q|`.

In all, under `2^-74.7 |q|`, which `2^-73 |q.hi|` covers. The largest measured error, with the test's margin, over 400 000 inputs in the first cells, at the cells' edges, near multiples of `ln(2)` and below the rounding to 1, is `2^-78.3`.

### Fixed-point path

Where the test fails, the result is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`).

**`sinh`, `|x| < 1/4`: the series.** `sinh(|x|) = |x| E` with `E = sum_(n >= 0) x^(2n)/(2n + 1)!`. `|x| >= 2^-26` (`2^-27` for `tanh`) is a multiple of `2^-78` (`2^-79`), exact in fixed point, as is `M` in `|x| = M 2^K`, `M` in `[1, 2)`. The terms `T_0 = 1` and `T_n = floor(floor(floor(T_(n-1) |x|) |x|)/(2n (2n + 1)))` each fall short of the exact term by `d_n < (d_(n-1) x^2 + |x| + 1)/(2n (2n + 1)) + 1`, so by under 1.23 units. A term is nonzero only for `n < F/4`, and the loop stops at the first zero term; the tail after it, falling by at least 96 per term, is under 1.25 units. Every partial sum lies in `[1, 1.02)`, so the additions are exact. The sum is short by under `F/3 + 2` units, and `V = M E` by under `2 (F/3 + 2) + 1`: `2^-119.5` relative at 126 bits and `2^-373.9` at 382.

**Otherwise: from `e^|x|` and `e^-|x|`.** `e^|x| = W 2^J` and `e^-|x| = W' 2^J'` as for [`exp`](f64-exp-exp10.md), `W` within `5F/4 + 16 + 5679` units above, `W'` likewise, with `J >= 0 > J'`. `P = W' 2^(J' - J)`, truncated, lies at most `1 + err'/2` units below the exact `e^-|x| 2^-J` (all of it, under one unit, once the shift passes the precision). So `2 cosh(|x|) 2^-J = W + P` within `err + err' + 1` units above, and `2 sinh(|x|) 2^-J = W - P` within `err' + 1` units below and `err` above, taken as an interval from `W - P - err' - 1`. `W - P = 2 sinh(|x|) 2^-J` is over 1/2: for `J = 0` it is `2 sinh(|x|) >= 2 sinh(1/4) > 0.505`, and for `J >= 1`, where `|x| >= ln 2` and `2^J <= e^|x|`, at least `1 - e^-2|x| >= 3/4`. With `W + P >= 1`, the bound is under `2^-111.4` relative at 126 bits and `2^-367.4` at 382 for `sinh`, and `2^-112.4` and `2^-368.4` for `cosh`.

**`tanh`: the quotient.** With `sinh(|x|)` in `[N, N + n]` and `cosh(|x|)` in `[D, D + d]` as above, `tanh(|x|)` lies between `N/(D + d)` and `(N + n)/D`, each computed by long division (`fixed::div`, truncating by at most one unit), the upper one raised by a unit. For `|x| < 1/4` the numerator is the series and the scales differ, `2^(K - K')`. Both quotients lie in `[0.24, 1.02)`, as the division needs: from the exponentials they are `tanh(|x|) >= tanh(1/4)`, and below 1/4 `M E` in `[1, 2.04)` meets `W + P` in `[2, 2.07)`. As `D >= 1`, the interval is under `n + 1.02 d + 2` units wide: `2^-109.4` relative at 126 bits and `2^-365.3` at 382. Its width is the computed difference of the two quotients, not this bound.

The rounding to `f64` (`fixed::round_f64`) of both ends of the interval decides the result where they round the same way and neither is a tie, and `sinh`'s and `tanh`'s sign is applied to the bits.

This is Ziv's strategy, as for `exp`: every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-365` relative of a midpoint without being one. The hardest inputs of CORE-MATH's lists lie `2^-57.5` ulp (`sinh`), `2^-58.1` ulp (`cosh`) and `2^-79.5` ulp (`tanh`) from a midpoint, about `2^-110` and `2^-132` relative; the 126-bit level cannot decide the hardest `tanh` cases, and the 382-bit level does.

## Verification

The functions have 2^64 inputs each, so no exhaustive run covers them. The runs below check them against MPFR (`crmath-verify`, 53-bit precision, `mpfr_sinh`, `mpfr_cosh` and `mpfr_tanh`), each path on its own.

- Every input of CORE-MATH's lists of worst cases, 290 545 for `sinh`, 36 692 for `cosh` and 31 451 for `tanh` (`crmath-verify worst <sinh.wc> f64::sinh f64::sinh_const`, and likewise for the others). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::sinh f64::sinh_const f64::cosh f64::cosh_const f64::tanh f64::tanh_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest; every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases of each (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the digest of its run-time function.
- `const` evaluation of `sinh_const`, `cosh_const` and `tanh_const` on 8192 sampled inputs, scaled by `ln(2)` as for `exp`, matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values and thresholds; MPFR's results (from mpmath) at the thresholds, at both ends of the first cell, on both sides of 1/4, at `ln(2)`, at integers, near overflow and at some of CORE-MATH's worst cases, for both entry points, the accurate path and both fixed-point levels; that the fast path's error, on each path and for both functions, lies within the bound it hands the rounding test, measured against the 382-bit value, in the first cells, at every cell's edge, where `e` steps and near overflow; that the accurate path at both precisions gives the fast path's result wherever the fast path decides; that the 126-bit value lies within its bound of the 382-bit one; that `sinh`'s series and its value from the exponentials agree within their bounds below 1/4; that the accurate path's widths, relative to its values, stay within the bounds above; and, for `tanh`, the same checks of its special values, thresholds, known values, fast-path bound, agreement and fixed-point bounds, over inputs in the first cells, at the cells' edges, near multiples of `ln(2)` and just below the rounding to 1.

## Exception table

None.
