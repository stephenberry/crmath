# `crmath::f64::exp`, `exp10` and their `const` twins

`e^x` and `10^x` for `f64` `x`, correctly rounded to nearest, ties to even. `exp` replaces Rust's `f64::exp`; `std` has no `f64` `exp10`.

Source: [`crates/crmath/src/f64/exp.rs`](../../crates/crmath/src/f64/exp.rs), shared with [`exp2`](f64-exp2.md), with the reduction constants and polynomials of [`tables/exp.rs`](../../crates/crmath/src/f64/tables/exp.rs) (from [`tools/gen/sollya/exp.sollya`](../../tools/gen/sollya/exp.sollya)), `exp2`'s tables, and the fixed-point arithmetic of [`common/fixed.rs`](../../crates/crmath/src/common/fixed.rs) and [`common/fixed_math.rs`](../../crates/crmath/src/common/fixed_math.rs). The structure of the fast path follows CORE-MATH's `exp` and `exp10` by Alexei Sibidanov; see [THIRD-PARTY-NOTICES.md](../../THIRD-PARTY-NOTICES.md).

## Special values and thresholds

| `x` | `exp(x)` | `exp10(x)` | Reason |
|---|---|---|---|
| NaN | `x`, quieted | `x`, quieted | Contract. |
| `+inf`, or from the overflow threshold up | `+inf` | `+inf` | Thresholds `0x1.62e42fefa39fp+9` (709.78...) and `0x1.34413509f79ffp+8` (308.25...): the least `f64` above `log_b(2^1024 (1 - 2^-54))`, the overflow boundary. |
| `-inf`, or from the underflow threshold down | `+0` | `+0` | Thresholds `-0x1.74910d52d3052p+9` (-745.13...) and `-0x1.439b746e36b53p+8` (-323.61...): the greatest `f64` below `-1075 log_b(2)`, where `b^x` falls below `2^-1075`, half the least subnormal. No `f64` gives exactly `2^-1075`. |
| `\|x\|` below the "one" threshold, `±0` included | `1` | `1` | `2^-54` for `exp`: `\|e^x - 1\| < 2^-54 (1 + 2^-54)`, inside `(1 - 2^-54, 1 + 2^-53)`, the values that round to 1. For `exp10`, `0x1.bcb7b1526e50fp-56`, the least `f64` above `2^-54/ln(10)` whose `10^-x` lies below `1 - 2^-54`. |

All thresholds are checked in Sollya and against MPFR (`crmath-verify edges`).

`e^x` is exact only for `x = 0`: for any other algebraic `x` it is transcendental (Lindemann), so never exact or halfway between two `f64` values. `10^x` is exact for the integers `0..=22` and halfway between two `f64` values for `x = 23` (`5^23` has 54 significant bits; it rounds to even, `0x1.52d02c7e14af6p+76`). It is neither for any other `f64`: an integer `x >= 24` needs more than 54 significant bits, a negative integer gives a non-dyadic rational, and any other `x` gives an irrational. `exp10` takes the integers `1..=23` from a table of powers of ten, built at compile time by repeated products that each round once from an exact value; the check is branch-free, as a branch on the input's exponent would mispredict on about half of random inputs.

## Method

With `b = e` or 10:

1. **Special values and thresholds** from the bits of `x`, as above; for `exp10`, the integers `1..=23`.
2. **Reduction** (Cody-Waite): `k = round(x * SCALE)`, ties to even, with `SCALE = RN(4096 log2(b))`, by adding `1.5 * 2^52` and reading the integer from the sum's bits. Then `z = (x - k C_HI) - k C_LO` with `log_b(2)/4096 = C_HI + C_LO`, `C_HI` rounded to 30 significant bits. `k` is within `1/2 + 2^-30` of `4096 x log2(b)` (`|x SCALE| < 2^22.07`, so the product's rounding is under `2^-31`, and `SCALE`'s own error adds under `2^-31`), so `|z| <= (1/2 + 2^-29) log_b(2)/4096`: `|z| < 2^-13.52` for `exp`, `2^-14.73` for `exp10`.
   - `k C_HI` is exact: `|k| < 2^23` and `C_HI` has 30 bits.
   - `x - k C_HI` is exact: both terms are multiples of `min(ulp(x), 2^-42)`, and their difference lies below `2^-13.5 <= 2^30 * 2^-42` and, when `k != 0`, below `(1 + 2^-28) |x|`, so it fits in 53 bits.
   - `k C_LO` and the last subtraction each round once.
3. **Tables**, shared with `exp2`: with `e = k >> 12`, `i0 = (k >> 6) & 63` and `i1 = k & 63`, `t = T0[i0] T1[i1] ~ 2^(i0/64 + i1/4096)`, in `[1, 2)`, in double-double.
4. **Polynomial**: `q = z ((c1 + z c2) + z^2 (c3 + z c4)) ~ b^z - 1`, in binary64, `|q| < 2^-13.5`. For `exp`, `c1 = 1` and `c2 = 1/2` exactly. Then `v = t.hi + (t.lo + t.hi q)` by Fast2Sum, near `b^x 2^-e`, in `(1/2, 2)`.
5. **Rounding test** (`f64_if_unambiguous`) on `v` with the bound `2^-49 |z| + 2^-75 v.hi` for `exp` and `2^-48 |z| + 2^-67 v.hi` for `exp10`, then the exact scaling by `2^e`, with subnormal results rounded on the subnormal grid as for `exp2`.
6. Where the test fails, about one input in 2^10, the **fixed-point path** (below), first with 126 fractional bits, then 382.

## Hardware path

The run-time functions on AArch64 use the hardware's fused multiply-add; `exp_const`, `exp10_const`, and the run-time functions on every other target, use the portable path above. The hardware path:

- reduces with `k` the integer nearest `RN(x SCALE + 1.5 * 2^52)`, one rounding of the exact product: `k` may differ by one from the portable path's where `x SCALE` lies within about `2^-31` of a half-integer, and stays within `1/2 + 2^-30` of `4096 x log2(b)`, inside the polynomial's range either way;
- forms `z = RN((x - k C_HI) - k C_LO)` with two fused multiply-adds, the inner one exact as above, so `z` rounds once and `k C_LO` not at all;
- forms the tables' product, the polynomial and the value `p + RN(p q + t_lo)`, unnormalized, as for `exp2`.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`. An error `d` in `z` moves `b^z` by `ln(b) d` relative, and `v < 2`.

**`exp`**:

- **Reduction.** The last subtraction rounds by under `u |z|`; `k C_LO` (`|C_LO| < 2^-46.47`, so `|k C_LO| < 2^-24.4`) rounds by under `2^-77.4`; and `C_HI + C_LO` is within `2^-101.29` of `ln(2)/4096`, so `k (C_HI + C_LO)` is within `2^-79.2` of `k ln(2)/4096`. In `v`: under `2 u |z|`, and `2^-76.96` relative.
- **Tables.** Within `2^-102.8` relative, as for `exp2`.
- **Polynomial.** `1 + q(z)` is within `2^-77.48` relative of `e^z` on `[-2^-13.52, 2^-13.52]` (Sollya `supnorm`).
- **Evaluation.** The bracket `f ~ q/z ~ 1` carries two roundings of about `u` each (`c1 + z c2`, with `z c2` exact, and the sum with the `z^2` term; the others are relative to terms under `2^-27`): under `2 u`. Multiplying by `z` adds `u |z|`, so `q` is within `3 u |z|`, and times `t.hi < 2`, `6 u |z|`. The product `t.hi q` rounds by under `2 u |z|`, and adding `t.lo` by under `2 u |z| + 2^-106`. Fast2Sum is exact.

In all, under `12.1 u |z|` and `2^-76.1` relative, which `2^-49 |z| = 16 u |z|` and `2^-75 v.hi` cover with the test's own margin of `2^-104` relative.

**`exp10`**, where `c1 ~ ln(10) < 2.31` scales most terms:

- **Reduction.** The subtraction's `u |z|`, `k C_LO`'s rounding under `2^-75.95` (`|C_LO| < 2^-45.02`) and the split's `2^-78.18`, all times `ln(10)`: in `v`, under `4.61 u |z|`, and `2^-74.4` relative.
- **Polynomial.** `1 + q(z)` is within `2^-68.27` relative of `10^z` on `[-2^-14.73, 2^-14.73]`, mostly from rounding `c1`.
- **Evaluation.** The bracket, near `ln(10)`, carries two roundings of under `2.31 u` each, and multiplying by `z` one of `2.31 u |z|`: `q` within `6.92 u |z|`, times `t.hi`, `13.84 u |z|`. `t.hi q` and the sum with `t.lo` round by under `4.61 u |z|` each, plus `2^-106`.

In all, under `27.7 u |z|` and `2^-68.2` relative, which `2^-48 |z| = 32 u |z|` and `2^-67 v.hi` cover.

### Fast path, hardware

The reduction rounds `z` once, by under `u |z|`, and drops `k C_LO`'s rounding; `k` changes only which `z` and table entries are used, within the same ranges. The tables are within `2^-102.8` relative and `|t_lo| < 2^-50.7`, as for `exp2`. The polynomial's bracket rounds twice (`RN(c1 + z c2)` and the outer fused multiply-add), so `q` is within `3 u |z|` for `exp` and `6.92 u |z|` for `exp10`, as before; `RN(p q + t_lo)` rounds once, by under `2 u |z| + 2^-103.7` (`exp`) or `4.61 u |z| + 2^-103.7` (`exp10`). The rounding test's margin on the unnormalized low part, `2^-53 |lo|` with `|lo| <= |p q| + |t_lo|`, adds the same again. In all, under `12 u |z| + 2^-102.7` for `exp` and `27.7 u |z| + 2^-102.7` for `exp10`, with the same relative terms (less `k C_LO`'s rounding), which the same bounds cover, taken on `p`, within a factor `1 + 2^-13` of the value.

### Fixed-point path

Where the test fails, `b^x = 2^(x log2(b))` is computed from the exact input in `N`-limb unsigned fixed point (`F = 64 N - 2` fractional bits; each operation truncates, by at most one unit `2^-F`):

1. `X = |x| 2^-11`, exact: `|x| >= 2^-56` makes `x` a multiple of `2^-108`, inside the `F >= 126` fractional bits.
2. `Y = X log2(b)` with `log2(b)` truncated (`1/ln 2` or `log2(10)`, from `tools/gen/sollya/fixed.sollya`) and the product truncated: `Y` is under 2 units short of `|x| log2(b) 2^-11 < 0.53`.
3. `|x| log2(b) = Y 2^11 = I + f`, the integer `I` from `Y`'s top bits and `f` in `[0, 1)`, short by under `2 * 2^11` units. For negative `x`, `Y + 2` units, an excess, gives `-(I + f) = -(I + 1) + (1 - f)` with `1 - f` short by at most as much (or `-I` exactly where `f = 0`). So `x log2(b) = K + g` with `g` in `[0, 1)` short by at most `2 * 2^11` units.
4. `2^g` as for `exp2`, at most `5F/4 + 16` units short (`exp2_frac_err`). The deficit in `g` costs at most `2^g (2^(4096 * 2^-F) - 1) < 2 ln(2) 4096 (1 + 2^-100) < 5679` units more.
5. The rounding to `f64` (`fixed::round_f64`) of `2^K` times the value and of `2^K` times the value plus the bound, `5F/4 + 16 + 5679` units; the result is decided where both round the same way and neither is a tie.

As `2^g >= 1`, the bound is under `2^-113.5` relative at 126 bits and `2^-369.4` at 382.

This is Ziv's strategy, as for [`exp2`](f64-exp2.md): every result either level decides is justified by its proven bound, and an undecided 382-bit value is rounded as it stands, wrong only for an input whose result lies within `2^-369` relative of a midpoint without being one. The hardest inputs of CORE-MATH's lists of worst cases lie `2^-59.3` ulp from a midpoint for `exp` (`0xc0412d31a20fb38b`) and, apart from the halfway case `x = 23`, `2^-61.6` ulp for `exp10` (`0x3e5a83b1cf779890`), about `2^-111` and `2^-114` relative, far outside the 382-bit bound.

## Verification

Each function has 2^64 inputs, so no exhaustive run covers them. The runs below check both functions against MPFR (`crmath-verify`, 53-bit precision with subnormal rounding), each path on its own.

- Every input of CORE-MATH's lists of worst cases: 1 129 433 for `exp` and 65 430 for `exp10` (`crmath-verify worst <exp.wc> f64::exp f64::exp_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::exp f64::exp_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges f64::exp f64::exp_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest; every integer from -1100 to 1100, its neighbours and the half above it (for `exp10`, every exact and halfway result); and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases of each function (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. Each `const` twin has the same digest as its run-time function.
- `const` evaluation of `exp_const` and `exp10_const` on 8192 sampled inputs matches the run-time functions (`tests/const_eval.rs`). The unit tests check the special values and thresholds and their neighbours, every exact power of 10 and the halfway `10^23` on both paths, that both fast paths and the 126-bit and 62-bit fixed-point paths agree with the 382-bit path wherever they decide, and that the fast path's error, on the portable path and on AArch64 the hardware path, measured against the 382-bit value, lies within the bound it hands the rounding test, across every pair of table indices and at random. The largest measured error is 0.70 of the bound for each function.

## Exception table

None.
