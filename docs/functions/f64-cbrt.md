# `crmath::f64::cbrt` and `cbrt_const`

The cube root of an `f64`, correctly rounded to nearest, ties to even. It replaces Rust's `f64::cbrt`.

Source: [`crates/crmath/src/f64/cbrt.rs`](../../crates/crmath/src/f64/cbrt.rs), with the reduction of [`log.rs`](../../crates/crmath/src/f64/log.rs) and the tables and polynomial of [`tables/cbrt.rs`](../../crates/crmath/src/f64/tables/cbrt.rs) (from [`tools/gen/sollya/cbrt.sollya`](../../tools/gen/sollya/cbrt.sollya), which shares the reduction of [`log_reduction.sollya`](../../tools/gen/sollya/log_reduction.sollya)).

## Special values

| `x` | Result |
|---|---|
| NaN | `x`, quieted |
| `±0` | `x` |
| `±inf` | `x` |

`cbrt(-x) = -cbrt(x)` for every `x`. No result overflows or underflows: results lie between `2^-358` (for the least subnormal, `2^-1074`) and about `2^341.4` in magnitude, all normal.

Exact results: `x = y^3` for an `f64` `y`, which needs at most 18 significant bits for its cube to fit in 53, such as `cbrt(27) = 3` or `cbrt(2^-1074) = 2^-358`. No result is halfway: a midpoint between two `f64` values has 54 significant bits, an odd integer times a power of 2, and its cube, the cube of that odd integer times a power of 2, has more than 53.

## Method

1. `|x| = 2^e m` with `m` in `[1, 2)`, subnormal inputs normalized on a cold path with the special values, and `e = 3q + r` with `r` in `0..3`, found without division: `n = e + 1077` lies in `[3, 2100]`, and `(n * 21846) >> 16 = floor(n/3)` for `n < 2^15`.
2. **Reduction**, `ln`'s, exact: `i1` from the leading fraction bits of `m` picks `R1`, a multiple of `2^-9`; `i2` from the exact product `m R1` picks `R2`, a multiple of `2^-14`; and `z = m R1 R2 - 1` as a normalized double-double, `|z| < 2^-12.68`. So `cbrt(|x|) = 2^q 2^(r/3) R1^(-1/3) R2^(-1/3) (1 + z)^(1/3)`.
3. **Tables**: `2^(r/3) R1^(-1/3)` for each `r` and `i1` (195 entries) and `R2^(-1/3)` (69 entries), each as a double-double, multiplied in double-double (`dd::mul`), `t` in `[1, 2.01]`, then scaled exactly by `±2^q` (`|q| <= 358`, so `t 2^q` and its low part stay normal).
4. **Polynomial**: `(1 + z)^(1/3) ~ 1 + c1 z + ... + c4 z^4`, within `2^-70.06` relative on the range of `z` (Sollya `supnorm`); degree 3 reaches only `2^-57.88`. The tail is `zh ((c1 + zh c2) + zh^2 (c3 + zh c4)) + zl c1`, `zl` entering through the linear term alone, in binary64, `|tail| < 2^-14.26`.
5. **Sum**: `hi = t.hi 2^q` and `lo = t.lo 2^q + hi tail`, left unnormalized.
6. **Rounding test** (`f64_if_unambiguous`) with the bound `2^-63 |hi|`.
7. Where it fails, about one input in 2^9.7, the **exact decision** (below).

## Hardware path

The run-time function on AArch64 uses the hardware's fused multiply-add; `cbrt_const`, and the run-time function on every other target, use the portable path above. The hardware path forms the same `z` (as `ln`'s hardware path does), the tables' product as an unnormalized pair `t + t_lo` with three fused multiply-adds, `P` as `RN(RN(zh^2) RN(c3 + zh c4) + RN(c1 + zh c2))` and the tail as `RN(zh P + RN(zl c1))`, each step a fused multiply-add, and `lo = RN(hi tail + t_lo 2^q)` with one more. The rounding test and the bound are the same.

The two paths can give different binary64 values before the rounding test, but both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53` and `|zh| < r = 2^-12.68`, in units of `2^-64 |hi|`. Nothing cancels: `|tail| < 2^-14.26`, so `hi + lo` is within a factor `1 + 2^-14.2` of `hi`.

- **Polynomial.** Within `2^-70.06` relative: `0.016`.
- **`P`.** Near `1/3`; its two sums round by under `2^-55` each, and the terms in `zh` and `zh^2` by far less: within `2^-54`.
- **Tail.** `RN(zh P)` is within `2^-54 |zh| + u |zh P|`, and adding `RN(zl c1)` (`|zl| <= u |zh|`, its rounding under `u^2 |zh|`) rounds by under `u |tail|`: within `2.33 * 2^-54 |zh| < 2^-65.46`, `0.364`. Dropping `zl` from the terms of degree 2 and up costs under `u r^2`.
- **`hi tail`** rounds by under `u |hi| 2^-14.26`: `0.104`; adding `t.lo 2^q` (`|t.lo| <= u |t.hi|`, normalized by `dd::mul`'s Fast2Sum) by as much: `0.104`; and the dropped `t.lo tail` costs `0.104`.
- **Tables.** Each entry is within `2^-106` relative, and `dd::mul` within `7 * 2^-106`: under `2^-102`. The scaling by `±2^q` is exact.
- **Rounding test margin.** `2^-53 (|lo| + err)`, with `|lo| < 2^-14.26 |hi|`: `0.104`.

In all, under `0.80 * 2^-64 |hi|`, which `2^-63 |hi|` covers.

### Fast path, hardware

`z` is the same. `P` rounds twice near `1/3`, within `2^-54`, and the tail once more, by under `u |tail|`, with `zl c1`'s rounding as before: within `1.67 * 2^-54 |zh|`, `0.26`. `t + t_lo` is within `2^-103.5` of the tables' product, but `|t_lo| < 3u |t|`, so the dropped `t_lo tail` costs `0.316`. `lo` rounds once, by under `u (|hi tail| + |t_lo 2^q|)`, `0.104`, and the test's margin is `0.104`. In all, under `0.80 * 2^-64 |hi|`, which the same bound covers.

The largest measured error, against a Newton step from the fast path's value in 382-bit fixed point, is 0.18 of the bound.

### Exact decision

Where the test fails, the fast path's value `hi + lo` is still within `2^-63 |hi|` of `c = cbrt(x)`, far below half an ulp, so `y0 = RN(hi + lo)` is within one ulp of `c` (where `y0` is a power of 2 and `hi + lo` lies below it, within half the smaller spacing below), and the correctly rounded result is `y0` or one of its neighbours. With `|y0| = Y 2^k`, `Y` in `[2^52, 2^53)`, the midpoint above is `(2Y + 1) 2^(k - 1)`, and the one below `(2Y - 1) 2^(k - 1)`, or `(4Y - 1) 2^(k - 2)` where `Y = 2^52`. The result is the neighbour above if `|x|` exceeds the cube of the upper midpoint, the neighbour below if it is less than the cube of the lower one, and `y0` otherwise.

Each comparison is exact, in integer arithmetic: with the midpoint `a 2^j` (`a` odd, in `[2^53 + 1, 2^54 - 1]`) and `|x| = m 2^ex` (`m` in `[2^52, 2^53)`), `(a 2^j)^3 < |x|` exactly when `a^3 < m 2^s` with `s = ex - 3j`. The midpoint is within `1.5` ulps of `c`, a factor `1 + 2^-51`, so `2^s` is within a factor `1 + 2^-49.4` of `a^3/m`, and `s` lies in `[106, 110]`: `a^3 < 2^162` comes from two 128-bit products, `m 2^s < 2^163` from a shift, and both fit in three 64-bit limbs. They are never equal: `a^3` is odd and `m 2^s` even. So the decision needs no error bound and no second level: it is exact for every input that reaches it.

The hardest inputs of CORE-MATH's list of worst cases lie `2^-56.0` ulp from a midpoint (`0x4009b78223aa307c`) and `2^-55.2` (`0x3fea202bfc89ddff`); CORE-MATH's `cbrt` corrects both by hand after its Newton iterations, and here they take the exact decision like any other.

## Verification

The function has 2^64 inputs, so no exhaustive run covers them. The runs below check it against MPFR (`crmath-verify`, 53-bit precision), each path on its own.

- Every input of CORE-MATH's list of worst cases, 106 254 (`crmath-verify worst <cbrt.wc> f64::cbrt f64::cbrt_const`). No mismatch.
- 2^24 pseudo-random inputs, the digest's, and 2^32 (`crmath-verify random <count> f64::cbrt f64::cbrt_const`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges f64::cbrt f64::cbrt_const`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it (the exact cubes up to `10^3` among them); and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, the 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `cbrt_const` has the same digest as `cbrt`.
- `const` evaluation of `cbrt_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values; every integer cube `n^3` up to `n = 208 063`, scaled by powers `2^(3j)` from the subnormal range to the largest, of both signs; that the fast path's error, on the portable path and on AArch64 the hardware path, lies within the bound it hands the rounding test, measured against a Newton step in 382-bit fixed point, next to the reduction's cell edges, next to 1 and next to exact cubes for each residue of the exponent, and at random; and that the exact decision gives the fast path's result wherever the fast path decides, from that result or either neighbour as the candidate.

## Exception table

None.
