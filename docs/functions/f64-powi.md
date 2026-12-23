# `crmath::f64::powi` and `powi_const`

`x^n` for an `f64` `x` and an `i32` exponent `n`, correctly rounded to nearest, ties to even. It replaces Rust's `f64::powi`, which multiplies in `f64` (or calls the platform's `__powidf2`) and can be off by many units in the last place for large `|n|`. For every `n`, `powi(x, n)` equals [`pow`](f64-pow.md)`(x, n as f64)`.

Source: [`crates/crmath/src/f64/powi.rs`](../../crates/crmath/src/f64/powi.rs), with the double-double arithmetic of [`common/dd.rs`](../../crates/crmath/src/common/dd.rs), `exp`'s rounding of a scaled double-double ([`exp.rs`](../../crates/crmath/src/f64/exp.rs)) and `pow`'s exact and fixed-point paths ([`pow.rs`](../../crates/crmath/src/f64/pow.rs)). No tables.

## Special values

| `x` | `n` | Result |
|---|---|---|
| any, including NaN | 0 | `1` |
| NaN | not 0 | `x`, quieted |
| `±0` | odd, positive | `±0` |
| `±0` | even, positive | `+0` |
| `±0` | odd, negative | `±inf` |
| `±0` | even, negative | `+inf` |
| `±inf` | odd, positive | `±inf` |
| `±inf` | even, positive | `+inf` |
| `±inf` | odd, negative | `±0` |
| `±inf` | even, negative | `+0` |

These follow C23's `pown`. Otherwise the result has the sign of `x` for odd `n` and is positive for even `n`; its magnitude depends only on `|x|` and `n`. It overflows to `+inf` from `2^1024 (1 - 2^-54)` and rounds to zero at `2^-1075` and below.

## Exact and halfway results

`x^n` is rational. With `|x| = M 2^E` for an odd integer `M`, `|x|^n = M^n 2^(n E)`, which is an `f64` value or halfway between two only if:

- `M = 1`: `x` is a power of 2, and so is `x^n`, exact unless it overflows or rounds to zero (`2^-1075` is a tie and rounds to the even `0`);
- `M >= 3` and `n >= 2`: `M^n` is odd, so it must fit in 54 significant bits, `M^n < 2^54`, which bounds `n` by 34 (`3^35 > 2^54`). In the subnormal range fewer bits fit, so some exact values there become halfway or round.

A negative `n` with `M >= 3` gives a fraction whose denominator is not a power of 2, never exact or halfway. `powi(3, 33)` is exact and `powi(3, 34)` a tie.

## Method

1. **Special values**, `x` zero, infinite or NaN, on a cold path.
2. **Split** `|x| = m 2^e` with `m` in `[1, 2)`, subnormal inputs included, so `|x|^n = m^n 2^(n e)`.
3. **Range exits**, as for [`f32::powi`](f32-powi.md): `T = n log2|x|` lies between `n (e + m - 1)` and that plus `n C (m - 1)(2 - m)`, `C = 1/ln 2 - 1` (the chord bound on `log2 m - (m - 1)`), computed to within `2^-10` absolute for `|n| <= 2^31`. With a margin of 1, a low end at least 1024 means `|x^n| >= 2^1024`, which overflows, and a high end at most `-1075` means `|x^n| <= 2^-1075`, which rounds to zero.
4. **Double-double powering**: binary powering of `m` in double-double, with the exponents of the accumulator and the base kept as integers and each value halved back into `[1, 2)`, then a double-double division for negative `n`, giving `v 2^k` with `v` in `[1/2, 2)`. `n = 0` gives exactly 1.
5. **Rounding.** From `k = 1025` up the result overflows, and below `k = -1076` it rounds to zero. Between, `exp`'s `round_fast` applies the rounding test with the bound `(|n| + 2) 2^-103 v.hi`, scaling by `2^k` exactly for normal results and rounding on the subnormal grid for the others.
6. Where the test fails, `pow`'s accurate path, with `y = n` exactly: **exact and halfway results**, detected from `M` and `n` as above and rounded once from the exact integer `M^n` (at most 54 bits) and power of 2, and otherwise `pow`'s **fixed-point path**, at 126 then 382 fractional bits ([`pow`](f64-pow.md#fixed-point-path)). There `|log2|x^n|| < 1078`, within that path's range.

## Hardware path

The run-time function on AArch64 forms the double-double products with the hardware's fused multiply-add (Joldes–Muller–Popescu Algorithm 12, relative error at most `5 * 2^-106`); `powi_const`, and the run-time function on every other target, use `dd::mul` (at most `7 * 2^-106`). The two give different double-doubles, but each result the rounding test accepts is the correctly rounded one, and the fallback is the same on both, so every path gives the same bits for every input; each is verified separately.

## Error analysis

With `u = 2^-53`: binary powering of `m^k` for `k = |n|` takes the product of `k` factors of `m`, and a relative error `d` in a factor that is squared `j` times becomes `2^j d`, so the products' roundings, at most `7 u^2` each, add up to at most `(k - 1) 7 u^2` relative, plus terms of order `k^2 u^4`; halving is exact. The division adds `14 u^2`. In all, under `(|n| + 1) 7 * 2^-106 < 2^-72` for `|n| <= 2^31`. The bound `(|n| + 2) 2^-103 = (|n| + 2) 8 * 2^-106` covers it with at least `9 * 2^-106` to spare, which absorbs the rounding test's own margin (`u |v.lo| <= 2^-106`), the bound's computation, and the difference between `v.hi` and the result. `round_fast`'s subnormal rounding adds `2^-103` of its own. The worst error measured on 2^16 random pairs against `pow`'s 382-bit fixed point is 0.11 of the bound (`powering_within_its_bound`).

Where the test fails, `pow`'s accurate path decides: exactly for exact and halfway results, and otherwise by Ziv's strategy with proven bounds at 126 and 382 bits, as analysed for [`pow`](f64-pow.md#fixed-point-path).

## Verification

The function has 2^96 inputs, so no exhaustive run covers them. The runs below check the implementation against MPFR, for each path. Times are on 8 cores of a 10-core Apple M1 Max.

- Exact and halfway results, and the pairs around them, against MPFR, for each path (`crmath-verify exact f64::powi f64::powi_const`): the families of [`pow`'s run](f64-pow.md#verification) with an integer exponent, at the same scales, with `x` also moved one unit either way and with `-x`: 9 878 128 pairs per path. No mismatch, in 1 s per path.
- The 880 114 pairs of CORE-MATH's list of worst cases for `pow` whose `y` is an integer in the `i32` range, for each path: no mismatch. The 128 hardest of them are in `goldens/f64-binary-hard.txt`: 16 ties, and the 112 results nearest a midpoint without lying on one, within `2^-65.4` to `2^-60.4` of a unit.
- 2^32 pseudo-random pairs against MPFR for each path (`crmath-verify random 4294967296 ...`), in four kinds: `x` uniform over all bit patterns with any `n`; with `n` from -40 to 40; with `n` drawn from those that keep `|x|^n` within about `2^±1100`; and `x` among the 2^20 nearest `f64` values to `±1` with such an `n`, which reaches the `i32` range. No mismatch, in about 850 s per path.
- 1932 edge values of `x` against 31 edge exponents of either sign (small ones up to 35, past the limit of exact odd powers, those near 1024 and 1075, and large ones up to `i32::MAX` and `i32::MIN`) (`crmath-verify edges ...`): 119 784 pairs, including every special value. No mismatch.
- Output digests over the edge pairs, 2^24 random pairs and the 128 hardest listed pairs: `goldens/f64-binary.txt`. Matched on aarch64 at opt-level 3 and 0, with Cranelift, on wasm32 with and without `simd128` under wasmtime, and on x86_64. `powi_const` has the same digest as `powi`.
- `const` evaluation of `powi_const` on 8192 sampled pairs matches the run-time function (`tests/const_eval.rs`): small `n`, `x` near 1 with `|n|` up to `2^20` and up to `2^31`, and any `x` with any `n`. The unit tests check the special values, 30 known results from mpmath at 600 bits, agreement with `pow` on 65 536 random pairs, exact and halfway results against `pow_const`, that the powering's error lies within its bound (at most 0.11 of it on 2^16 random pairs) and that the bound covers the error analysis', and the early exits to overflow and zero at the edges of their range.

## Exception table

None.
