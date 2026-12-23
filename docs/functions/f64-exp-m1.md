# `crmath::f64::exp_m1` and `exp_m1_const`

`e^x - 1` for `f64` `x`, correctly rounded to nearest, ties to even, accurate even when `x` is near zero. It replaces Rust's `f64::exp_m1`.

Source: [`crates/crmath/src/f64/exp.rs`](../../crates/crmath/src/f64/exp.rs), shared with [`exp`](f64-exp-exp10.md) and [`exp2`](f64-exp2.md), with the reduction constants and polynomial of [`tables/exp.rs`](../../crates/crmath/src/f64/tables/exp.rs) (from [`tools/gen/sollya/exp.sollya`](../../tools/gen/sollya/exp.sollya)), `exp2`'s tables, and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs). The structure of the fast path follows CORE-MATH's `expm1` by Alexei Sibidanov; see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md).

## Special values and thresholds

| `x` | Result | Reason |
|---|---|---|
| NaN | `x`, quieted | Contract. |
| `±0` | `x` | Exact. |
| `\|x\| < 2^-53` | `x` | `e^x - 1 - x` is about `x^2/2`, under a quarter of the spacing of `f64` values next to `x`. At `2^-53` itself the result is `2^-53 + 2^-107 + ...`, which still rounds to `x`, but the general path handles it. |
| `+inf`, or from `0x1.62e42fefa39fp+9` (709.78...) up | `+inf` | `exp`'s overflow threshold: `ln(2^1024 (1 - 2^-54) + 1)` lies below the same least `f64`. |
| `-inf`, or from `-0x1.2b708872320e2p+5` (-37.43...) down | `-1` | The least `f64` above `54 ln(2)` in magnitude: from it down, `e^x < 2^-54`, and `e^x - 1` lies within a quarter ulp of -1, which rounds to -1. The next `f64` up gives `-1 + 2^-53`. |

All thresholds are checked in Sollya and against MPFR (`crmath-verify edges`).

`e^x - 1` is exact only for `x = 0`: for any other algebraic `x`, `e^x` is transcendental (Lindemann), so never exact or halfway between two `f64` values.

## Method

1. **Special values and thresholds** from the bits of `x`, as above, with one comparison after a selection by the sign.
2. **Below `2^-14`** in magnitude, `k = 0` and `z = x` exactly: the result is `x + tail(x)`, with `tail` the polynomial below less its leading term, and the rounding test of step 6 on the unnormalized pair.
3. **Reduction**, `exp`'s: `k = round(4096 x / ln(2))` and `dx = x - k C_HI`, both exact, then `z = dx - RN(k C_LO)` as a double-double by TwoSum, exact, with `|z| < 2^-13.52`.
4. **Tables**, `exp2`'s: with `e = k >> 12`, `t = T0[i0] T1[i1] ~ 2^(i0/64 + i1/4096)`, in `[1, 2)`, in double-double.
5. **Polynomial and sum.** `e^z - 1 ~ q = z + z^2 P(z)`, the Taylor polynomial of degree 5 with `c2 = 1/2` exact and `c3`, `c4`, `c5` rounded to nearest, within `2^-77.11` relative on `[-2^-13.52, 2^-13.52]` (Sollya `supnorm`; `fpminimax` finds no better fit, its system being singular at this degree on this range). `q - zh` is formed as `ql = zl + zh (zh P(zh) + zl)`, the low part entering linearly. Then, in units of `2^e`,

   `(e^x - 1) 2^-e = (t.hi - 2^-e) + t.hi zh + (t.hi ql + t.lo zh + t.lo)`:

   `t.hi - 2^-e` by TwoSum, exact (for `e` in `{0, -1}`, where it cancels, a single binary64 value by Sterbenz), `t.hi zh` exactly by TwoProduct, their sum by TwoSum, then the low parts, smallest first, and the result renormalized by Fast2Sum. Nothing is lost to cancellation: the only subtraction that cancels is exact. For `e > 1022`, `2^-e` is replaced by `2^-1022`, far below the result's precision; `2^-e` itself is exact for every other `e` in `[-55, 1024]`.
6. **Rounding test** (`round_fast`) on the value with the bound `2^-63 |zh| + 2^-74 |v.hi|`, then the exact scaling by `2^e`.
7. Where the test fails, about one input in 2^9 near 0 and fewer elsewhere, the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add; `exp_m1_const`, and the run-time function on every other target, use the portable path above. The hardware path:

- reduces with `k` from `RN(x SCALE + 1.5 * 2^52)`, as `exp`'s does, so `k` may differ by one from the portable path's, inside the polynomial's range either way; forms `dx` with one fused multiply-add, exact; and forms `k C_LO` exactly as a pair by a fused multiply-add, its low part joined to `zl` with one rounding, under `2^-106 |z|`;
- forms the tables' product as an unnormalized pair `p + t_lo`, as `exp`'s hardware path does, `|t_lo| < 2^-50.7`;
- evaluates the polynomial as `P = RN(RN(zh^2) RN(c4 + zh c5) + RN(c2 + zh c3))` and `ql = RN(zh RN(zh P + zl) + zl)`, each step a fused multiply-add;
- forms `t ql + t_lo zh + t_lo` with two fused multiply-adds, and applies the rounding test to `h.hi + lo` directly, unnormalized, with the relative term taken on `h.hi`.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53` and `|zh| < r = 2^-13.52`, so `zh^2 < r |z|`; in units of `2^-64 |z|` in the totals.

- **Polynomial.** Within `2^-77.11` relative of `e^z - 1`, so under `2^-77.1 |z|`, and twice that after the product with `t < 2`: `0.0002`.
- **`P(zh)`.** Near `1/2`; its sums round by under `u/2` each, and the terms in `zh` and `zh^2` by far less: within about `u`.
- **`ql`.** `RN(zh P)` is within `1.5 u |zh|` of `zh P(zh)`, adding `zl` (`|zl| <= u |zh|/2`) rounds by under `0.5 u |zh|`, the product with `zh` adds `0.5 u zh^2` to the propagated `2 u zh^2`, and adding `zl` rounds by under `0.5 u zh^2`: within `3 u zh^2 < 3 u r |z|`, `0.52`. Dropping `zl`'s terms of degree 2 and up in `P` costs under `u r^2 |z|`.
- **Small path.** `t = 1`, so the error is `ql`'s and the polynomial's: under `0.53 * 2^-64 |z|`.
- **Products with `t`.** `ql`'s error times `t.hi < 2`: `1.05`. `RN(t.hi ql)`, with `|t.hi ql| < r |z|`: `0.17`. The dropped `t.lo ql`, `|t.lo| <= 2^-53`: `0.09`. `t.lo zh` and the sum with `t.lo` round by under `2^-106` and `u r |z|`: `0.17`.
- **Sums.** `t.hi - 2^-e`, `t.hi zh` and their sum are exact. The low parts sum to under about `2^-52 |v|`, so their roundings and the test's own margin, `2^-53 (|lo| + err)`, are under `2^-104` relative.

In all, under `1.5 * 2^-64 |z|` (`0.53` on the small path) and `2^-104` relative, which `2^-63 |zh|` covers.

**Absolute terms.** `RN(k C_LO)` rounds by under `u |k| 2^-46.47 = |k| 2^-99.47`, and `C_HI + C_LO` is within `2^-101.29` of `ln(2)/4096`, so `z` is within `|k| 2^-99.1` of its exact value, and `e^x - 1` in units of `2^e` within `|k| 2^-98.1`. The tables are within `2^-102.8` relative, `2^-101.8` after scaling. Where `|x| <= ln(2)`, `e` is 0 or -1 and the result is at least `|x|/2 >= |k| 2^-14.56` in units of `2^e`, so these are under `2^-83.5` relative. Elsewhere the result is at least `1/2` in units of `2^e`, and `|k| < 2^22.07`, so they are under `2^-75.0` relative. The bound's `2^-74 |v.hi|` covers them, with the `2^-104` above.

The largest measured error, against the 382-bit value, is 0.36 of the bound, near `|x| = 10^-4` where `e = -1` and `t` is near 2.

### Fast path, hardware

`z` is the same double-double up to the rounding of `zl - lo(k C_LO)`, under `2^-106 |z|`; `k` changes only which `z` and table entries are used. The polynomial rounds less: `P` within `u/2`, `RN(zh P + zl)` within `u |zh|`, and `ql` within `1.5 u zh^2`, `0.26`; times `t`, `0.52`. `RN(t ql + RN(t_lo zh + t_lo))` rounds by under `u r |z| + 2^-103.7`, `0.17`; the dropped `t_lo ql`, now with `|t_lo| < 2^-50.7`, costs `0.43`, and the sum with `a.lo + p_lo` `0.17` more. The rounding test's margin on the unnormalized low part is `2^-53 |lo|`, under `2^-103.7` absolute and `2^-104` relative. In all, under `1.3 * 2^-64 |z|`, with the absolute terms as before plus `2^-102.7`, which the same bound covers, taken on `h.hi`, within a factor `1 + 2^-51` of the result.

### Fixed-point path

Where the test fails, `e^x - 1` is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`), in two ways.

**`|x| < 1/4`: the series.** `|e^x - 1| = |x| E(x)` with `E(x) = sum_(n >= 0) x^n/(n+1)!`. With `y = |x|`, exact in fixed point (`|x| >= 2^-53` makes `x` a multiple of `2^-105`), the terms `T_0 = 1` and `T_n = floor(floor(T_(n-1) y)/(n+1))` are each at most `1.72` units short of `y^n/(n+1)!` (the deficit obeys `d_n < d_(n-1)/8 + 3/2`), and the loop stops at the first zero term, the omitted tail under 2 units. The terms from `n = 1` are below `4^-n`, so at most `F/2` are nonzero. For positive `x` the sum is short by under `F + 2` units; for negative `x`, with the odd terms subtracted, it lies between `F/2 + 4` units short and `F/2 + 4` over. Every partial sum lies in `[0, 2)`, so the additions are exact. Then `|x| = M 2^K` with `M` in `[1, 2)` exact, and `V = M E` within `2 (F/2 + 4) + 2 (F + 2) + 1` units, with its lower end taken as the value. `E(x) > 7/8`, so the bound is under `2^-117.7` relative at 126 bits and `2^-372.2` at 382.

**`|x| >= 1/4`: from `e^x`.** `e^x = W 2^J` as for [`exp`](f64-exp-exp10.md), within `5F/4 + 16 + 5679` units above `W`. For `x > 0`, `J >= 0` and `e^x - 1 = (W - 2^-J) 2^J`, with `2^-J` exact or, past `2^-F`, dropped: one unit more. For `x < 0`, `J <= -1` and `1 - e^x = 1 - W 2^J`, with `W 2^J` truncated: one unit more, below. As `e^x - 1 > 0.28` and `1 - e^x > 0.22` in these units, the bound is under `2^-111.3` relative at 126 bits and `2^-367.2` at 382.

The rounding to `f64` (`fixed::round_f64`) of both ends of the interval decides the result where they round the same way and neither is a tie, and the sign is applied to the bits.

This is Ziv's strategy, as for `exp`: every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-367` relative of a midpoint without being one. The hardest input of CORE-MATH's list of worst cases lies `2^-59.9` ulp from a midpoint (`0x3f5274bbf1efb1a2`), about `2^-112` relative, and is decided at 126 bits.

## Verification

The function has 2^64 inputs, so no exhaustive run covers them. The runs below check it against MPFR (`crmath-verify`, 53-bit precision), each path on its own.

- Every input of CORE-MATH's list of worst cases, 123 591 (`crmath-verify worst <expm1.wc> f64::exp_m1 f64::exp_m1_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::exp_m1 f64::exp_m1_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges f64::exp_m1 f64::exp_m1_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value and threshold binade, every power of 2 and its neighbours); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `exp_m1_const` has the same digest as `exp_m1`.
- `const` evaluation of `exp_m1_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values and thresholds and their neighbours, that both fast paths and the 126-bit and 62-bit fixed-point paths agree with the 382-bit path wherever they decide, and that the fast path's error, on the portable path and on AArch64 the hardware path, measured against the 382-bit value, lies within the bound it hands the rounding test: near 0 on either side of `2^-14`, at the reduction's cell edges, around `1/4`, where `e` changes, next to the thresholds and at random.

## Exception table

None.
