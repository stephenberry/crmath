# `crmath::f32::powi` and `powi_const`

`x^n` for an `i32` exponent `n`, correctly rounded to nearest, ties to even. It replaces Rust's `f32::powi`, which multiplies in `f32` (or calls the platform's `__powisf2`) and can be off by many units in the last place for large `|n|`.

Source: [`crates/crmath/src/f32/powi.rs`](../../crates/crmath/src/f32/powi.rs), with the double-double arithmetic of [`common/dd.rs`](../../crates/crmath/src/common/dd.rs). No tables.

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

These follow C23's `pown`. Otherwise the result has the sign of `x` for odd `n` and is positive for even `n`; its magnitude depends only on `|x|` and `n`. It overflows to `+inf` from `2^128 (1 - 2^-25)` and rounds to zero at `2^-150` and below.

## Exact and halfway results

`x^n` is rational. With `|x| = M 2^E` for an odd integer `M`, `|x|^n = M^n 2^(n E)`, which is an `f32` value or halfway between two only if:

- `M = 1`: `x` is a power of 2, and so is `x^n`, exact unless it overflows or rounds to zero (`2^-150` is a tie and rounds to the even `0`);
- `M >= 3` and `n >= 2`: `M^n` is odd, so it must fit in 25 significant bits, `M^n < 2^25`, which bounds `n` by 15 (`3^16 > 2^25`). There are 3132 such pairs `(M, n)`, 891 of them halfway for a normal result. In the subnormal range fewer bits fit, so some exact values there become halfway or round.

A negative `n` with `M >= 3` gives a fraction whose denominator is not a power of 2, never exact or halfway. Ties occur: every `n = 2` tie rounds down, since `M^2 = 1 mod 8` makes the `f32` value below even (`(1 + 2^-12)^2 = 1 + 2^-11 + 2^-24`), and `n = 3` ties with `M = 3 mod 4` round up (`259^3`).

## Method

1. **Special values**, `x` zero, infinite or NaN, on a cold path. For any other `x`, `n = 0` takes the binary64 path, which gives exactly 1.
2. **Split** `|x| = m 2^e` with `m` in `[1, 2)`, subnormal inputs included, so `|x|^n = m^n 2^(n e)`.
3. **Range exits**: `T = n log2|x| = n e + n log2 m`. For `|n| <= 32`, `0 <= |n log2 m| < |n| <= 32`, so `n e >= 160` (an integer product) means `T > 128`, which overflows, and `n e <= -182` means `T < -150`, which rounds to zero. For larger `|n|`, `log2 m = (m - 1) + d` with `log2 m = (m - 1) + d` with `0 <= d <= C (m - 1)(2 - m)`, `C = 1/ln 2 - 1`. The lower bound is the concavity of `log2` (above its chord from 1 to 2). For the upper, `h = C (m - 1)(2 - m) - d` has `h(1) = h'(1) = 0` and `h(2) = 0`; `h'' = 1/(m^2 ln 2) - 2C` is positive up to `m = 1.28` and negative beyond, so `h` rises from 0 and then, concave, stays above its chord to `h(2) = 0`. So `T` lies between `n (e + m - 1)` and that plus `n C (m - 1)(2 - m)`, computed to within `2^-52` relative, under `2^-13` absolute for `|n| <= 2^31`. With a margin of 1, a low end at least 128 means `|x^n| >= 2^128`, which overflows, and a high end at most `-150` means `|x^n| <= 2^-150`, which rounds to zero. Every other input is near the range.
4. **Binary64 powering** for `|n| <= 32`: `m^2`, `m^4`, `m^8` and `m^16` by squaring, and the product of those that the bits of `|n|` select, each joining as it is ready, without branches (`m^32` is `m^16 m^16`); then `1/acc` for negative `n`, and the exact scaling by `2^(n e)`, which also carries the sign (here `-181 <= n e <= 159`, so the result lies between `2^-213` and `2^191`, a normal binary64 number). Then the rounding test with ε = 2^-47.
5. **Double-double powering**, for `|n| > 32` and where the test fails: binary powering of `m` in double-double, with the exponents of the accumulator and the base kept as integers and each value halved back into `[1, 2)`, then a double-double division for negative `n`. The result `v 2^k` overflows for `k > 129` and rounds to zero for `k < -152`; otherwise the rounding test with ε = 2^-52 on the scaled high word.
6. Where that test fails, **exact results**: if `x^n` is exact or halfway (above), it is formed exactly in binary64 as `M^n 2^(n E)` and rounded once to `f32`, ties to even. Otherwise the double-double is rounded to nearest (`f32_nearest`), which the exhaustive run below justifies.

## Hardware path

The run-time function on AArch64 forms the double-double products with the hardware's fused multiply-add (Joldes–Muller–Popescu Algorithm 12, relative error at most `5 * 2^-106`); `powi_const`, and the run-time function on every other target, use `dd::mul` (at most `7 * 2^-106`). The two give different double-doubles, but both are verified on every pair in range, and the portable path gives the same bits on every target, which the digests confirm.

## Error analysis

With `u = 2^-53`:

- **Binary64 powering.** Each multiplication rounds once, and binary powering of `m^k` for `k = |n|` takes the product of `k` factors of `m` with `k - 1` roundings in all (factors of 1 for clear bits are exact), so the computed power is within `(k - 1) u + O(u^2)` relative; the division adds `u`. For `|n| <= 32`, under `32 u + O(u^2) < 2^-47.9`, inside the test's `2^-47`. Scaling by a power of 2 is exact.
- **Double-double powering.** In the same way, `(|n| - 1)` products at `7 * 2^-106` each and the division at `14 * 2^-106` give at most `(|n| + 1) 7 * 2^-106 + O(2^-200)`, under `2^-72` for `|n| <= 2^31`. Halving and scaling are exact (the scaled double-double stays above `2^-154`, far from binary64's subnormal range). The high word is within `2^-53` of the double-double, so within `2^-52.99` of `x^n`, inside the test's `2^-52`.

Where the double-double test fails, the error of `2^-72` might still cross a midpoint only if `x^n` lies within `2^-72` relative of one. Exact and halfway results do, and are decided exactly. For every other pair, no bound on how close `x^n` comes to a midpoint is known in closed form, so the exhaustive run below establishes that none comes within `2^-72` where the test fails: it checks every pair with a result between `2^-154` and `2^131`. Outside that interval no midpoint that matters lies within a factor of 8 (the nearest are `2^-150`, the tie between 0 and the least subnormal, and the overflow boundary), so every rounding test passes there and returns `0` or `inf` correctly.

## Verification

- **Exhaustive, in range**, for each path (`crmath-verify exhaustive f32::powi f32::powi_const`): every positive finite `x` other than 1 against every `n` with `x^n` between `2^-154` and `2^131`, 103 237 026 162 pairs (2^36.59) per path, both checked in one pass. The reference is independent of crmath: for each `x` it walks `n = 1, 2, ...` and `n = -1, -2, ...`, multiplying a double-double power by the significand of `x` (or by its double-double reciprocal) at each step, with relative error at most `|n| 2^-103`, and asks MPFR wherever that bound leaves the rounding in doubt (113 350 pairs). No mismatch, in 4332 s for both paths on 8 cores of a 10-core Apple M1 Max. `x = 1` and negative `x` are covered by the unit tests, the random and edge pairs below, and the code, which computes the magnitude from `|x|` alone.
- 4 billion pseudo-random pairs against MPFR for each path (`crmath-verify random 4000000000 f32::powi f32::powi_const`), in four kinds: any `x` with any `n`; any `x` with `n` from -40 to 40; any `x` with `n` drawn from those that keep `x^n` within about `2^±160`; and `x` among the 2^17 nearest `f32` values to `±1` with such an `n`, which reaches into the millions. No mismatch, in 358 s for both paths.
- Every pair of 1536 binade-edge values of `x` (both signs) and 64 edge exponents, against MPFR for each path (`crmath-verify edges f32::powi f32::powi_const`): 98 304 pairs, including every special value and the exponents 0, `±1`, `±2`, the ends of the binary64 path and the exact cases, the `f32` exponent range, `i32::MIN` and `i32::MAX`. No mismatch.
- Output digests over the edge pairs and the first 2^24 random pairs: `goldens/f32-binary.txt`. Matched on aarch64 at opt-level 3 and 0, with Cranelift, on wasm32 with and without `simd128` under wasmtime, and on x86_64. `powi_const` has the same digest as `powi`.
- `const` evaluation of `powi_const` on 8192 sampled pairs (small `n`, `x` near 1 with `|n|` up to `2^25`, and any `n`) matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, 25 known results (exact, ties to even in both directions, subnormal ties, overflow, and `|n|` up to `2^31` near 1), every power of 2 to every exponent from -300 to 300, and every exact and halfway power of a small odd significand at eight scales.

## Exception table

None.
