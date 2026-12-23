# `crmath::f64::hypot` and `hypot_const`

`sqrt(x^2 + y^2)` for `f64` values, the length of the vector `(x, y)`, correctly rounded to nearest, ties to even, without overflow or underflow in between.

Source: [`crates/crmath/src/f64/hypot.rs`](../../crates/crmath/src/f64/hypot.rs), with the square root from [`common/sqrt.rs`](../../crates/crmath/src/common/sqrt.rs) and the double-double operations from [`common/dd.rs`](../../crates/crmath/src/common/dd.rs). No tables.

## Special values

| `x` | `y` | Result |
|---|---|---|
| `±inf` | any, including NaN | `+inf` |
| any, including NaN | `±inf` | `+inf` |
| NaN | not `±inf` | `x`, quieted |
| finite | NaN | `y`, quieted |
| `±0` | `±0` | `+0` |

An infinity wins over a NaN, as C23 specifies. The result ignores the signs of `x` and `y` and is symmetric in them, and `hypot(x, ±0) = |x|`. It overflows to `+inf` from `2^1024 (1 - 2^-54)`, the overflow boundary, and is subnormal only when both inputs are.

## Exact and halfway results

As for [`f32::hypot`](f32-hypot.md#exact-and-halfway-results), many inputs have exact results (`hypot(3, 4) = 5`) or results exactly halfway between two `f64` values: `x = A 2^s` and `y = B 2^s` with integers `A^2 + B^2 = C^2`, where `C` has at most 53 significant bits (exact) or 54 (halfway). `3 (2^51 - 1)` and `4 (2^51 - 1)`, whose hypotenuse `5 (2^51 - 1)` is odd with 54 bits, give a tie. A rounding test never resolves a halfway result, so `hypot` decides those cases, and those near them, exactly.

## Method

1. **Order and scaling.** `u = max(|x|, |y|)` and `v = min(|x|, |y|)`, compared on their bits. Both are scaled by the power of 2 that puts `u` in `[1, 2)`, by building their bits from the significands and the difference `g` of exponents (a subnormal `v` normalized first): exact. `v = 0` returns `u`.
2. **Large gaps.** From `g = 28`, `v < 2^-27 u`, so `hypot - u < v^2/(2u) < 2^-55 u`, under a quarter of a unit of `u`, and the result is `u`. Below, the scaled `v` is at least `2^-28`.
3. **The sum of squares, exactly.** `u^2 = p.hi + p.lo` and `v^2 = q.hi + q.lo` by TwoProduct (Dekker's, or by fused multiply-add on AArch64: both return the same pair), `p.hi + q.hi = s + e` by FastTwoSum (`p.hi >= q.hi`), and `lo = RN(e + RN(p.lo + q.lo))`. `S = u^2 + v^2` lies in `[1, 8)`.
4. **The square root and one Newton step.** `r = RN(sqrt(s))`, `r^2 = t.hi + t.lo` by TwoProduct, `dz = RN(RN((s - t.hi) - t.lo) + lo)`, where `s - t.hi` is exact by Sterbenz's lemma, and the correction `c = RN(dz RN(r RN(0.5/s)))`: `r 0.5/s` stands for `1/(2r)`, and `0.5/s` is computed beside the square root, so no division follows it on the dependency chain. `r + c` approximates `sqrt(S)`.
5. **Rounding test** (`f64_if_unambiguous`) on `r + c` with the bound `2^-102 r`. It fails for about one input in 2^48 at random, and for every halfway result.
6. **Exact decision** (cold), where it fails (below).
7. **Unscaling.** The rounded result, in `[1, 4)`, times the normal power of 2 `2^E` for `u` in `[2^E, 2^(E+1))`: exact, or `+inf` where the result overflows, which rounding to nearest gives exactly when the scaled result times `2^E` reaches `2^1024`.
8. **Both inputs below `2^-1022`** (subnormal or zero), on the cold path with the special values: their bit patterns `X` and `Y` are their values in units of `2^-1074`, and the result in those units is `sqrt(X^2 + Y^2) < 2^52.5`, where every integer is an `f64` value (subnormal below `2^52`, and in the least normal binade, whose spacing is also `2^-1074`, above). So the result is the integer nearest `sqrt(N)` for `N = X^2 + Y^2 < 2^105`, in 128-bit arithmetic: `q = isqrt(N)`, plus 1 if `N - q^2 > q`. `N` never equals `(q + 1/2)^2 = q^2 + q + 1/4`, so no tie occurs, and `q` is the result's bit pattern.

## Hardware path

The products and the square root are the only operations that differ between paths, and each returns the same value on all of them: TwoProduct is exact either way, with the same rounded high part, and the square root is correctly rounded. On AArch64 the run-time function uses fused multiply-add for TwoProduct and the hardware square root; on x86, x86-64 and WebAssembly with `simd128`, the hardware square root alone; elsewhere and in `hypot_const`, Dekker's TwoProduct and `sqrt_f64`, in integer arithmetic. So every path gives the same bits for every input, and each is verified separately.

## Error analysis

### Fast path

With `u = 2^-53` (here the unit roundoff, not the input) and the scaled inputs:

- **The sum.** `|p.lo| <= u p.hi` and `|q.lo| <= u q.hi`; the two roundings in `lo` cost at most `u |p.lo + q.lo| <= u^2 S` and `u |lo| <= 2 u^2 S`. So `|S - (s + lo)| <= 3 u^2 S`.
- **The residual.** `r` is within `u r` of `sqrt(s)`, so `|s - r^2| <= 2.01 u r^2`. `s - t.hi` is exact; subtracting `t.lo` rounds once, by at most `2.01 u^2 r^2`; and adding `lo`, `|lo| <= 2 u S`, rounds once more, by at most `4.02 u^2 S`. With `S` within `1 + 2.01 u` of `r^2`, `dz` is within `9.03 u^2 r^2` of `S - r^2`.
- **The correction.** `|S - r^2| <= 2.01 u r^2`, so `|c| <= 1.01 u r`. The factor `RN(r RN(0.5/s))` is within `4.01 u` of `1/(2r)`: `r = sqrt(s)(1 + d)` with `|d| <= u` makes `r/(2s)` equal to `(1 + d)^2/(2r)`, and the two roundings add `2u`. That costs `4.04 u^2 r`, and the product's rounding `1.01 u^2 r`; the residual's error times the factor costs `4.52 u^2 r`. The Newton step's own error is exactly `(S - r^2)^2/(2r (sqrt(S) + r)^2) <= 0.51 u^2 r`.

In all, `|sqrt(S) - (r + c)| <= 10.1 u^2 r`. The rounding test needs that plus `2^-53 (|c| + err) <= 1.02 u^2 r`, so `11.1 u^2 r = 11.1 * 2^-106 r < 2^-102 r`, the bound used. The worst error measured on 2^14 random scaled pairs against 382-bit fixed point is 0.25 of the bound (`fast_path_within_its_bound`).

### Exact decision

Where the test fails, the true value `h` lies within the bound of `r + c`, and `r + c` within a small fraction of a unit of a midpoint. Let `lo` be `r` for `c >= 0`, or the `f64` below `r` for `c < 0`, and `hi` the next `f64` up: `h` lies between them, or within the bound outside them, where it rounds to the nearer of the two anyway. With `lo = L 2^(e - 52)` (`e` from -1 to 1), the midpoint is `m = (2L + 1) 2^(e - 53)`, and the sign of `u^2 + v^2 - m^2` places `h` above `m`, below it, or on it, a tie that goes to the neighbour with an even significand.

The decision is exact, in units of `2^-110`: `u^2 = U^2 2^6` and `m^2 = (2L + 1)^2 2^(2e + 4)` are integers below `2^115`, from the integer significands `U` and `L`, and `v^2 = V^2 2^(6 - 2g)` is split into its integer part and a sticky flag for the bits below the unit (`2g <= 54`). With `I` the integer part of `u^2 + v^2` and `f` in `[0, 1)` its fraction, `I + f > m^2` if `I > m^2`, or `I = m^2` and `f > 0`; `I + f < m^2` if `I < m^2`; and equality only for `I = m^2`, `f = 0`.

No error bound enters this decision beyond placing `h` within the bound of `[lo, hi]`, so it is correct for every input that reaches it.

## Verification

The function has 2^128 inputs, so no exhaustive run covers them, but every rounding is justified by the proofs above, with no heuristic step. The runs below check the implementation against MPFR. Times are on 8 cores of a 10-core Apple M1 Max.

- Exact and halfway results against MPFR, for each path (`crmath-verify triples f64::hypot f64::hypot_const`). The triples cannot all be enumerated, as they are for `f32`: every primitive triple from Euclid's formula with `m < 2^10`, and 2^20 drawn at random with `m^2 + n^2 < 2^54`, each times its eight smallest odd factors and the eight largest with a hypotenuse below `2^54` (ties where it has 54 bits), with the hypotenuse placed in the subnormal range or just above it, the least normal binade, around 1 and the greatest finite binade where the legs stay `f64` values, in both orders and with alternating signs. 38 087 690 pairs per path, no mismatch, in 6 s for both.
- Inputs just off a midpoint, against MPFR, for each path (`crmath-verify near f64::hypot f64::hypot_const`): for `x = X` and `y = Y 2^-g` with 53-bit integers, `hypot^2 = (X + j + 1/2)^2 + d` with `d` a multiple of `4^-g`. For each gap `g` from 1 to 27 and 2^20 random `Y`, the four `X` nearest a solution with `d = 0`, with `j` placing `X` near `sqrt(2) 2^52`, in both orders: 215 435 952 pairs per path, of which about 8% reach the exact decision (estimated on a sample from the exact distance to the midpoint). No mismatch, in 49 s for both.
- All 33 210 pairs of CORE-MATH's list of worst cases for `hypot` (`crmath-verify worst .../hypot.wc ...`), for each path: no mismatch. The 128 hardest of them, ties and results within `2^-56.2` of a unit of a midpoint, are in `goldens/f64-binary-hard.txt`.
- 2^32 pseudo-random pairs against MPFR for each path (`crmath-verify random 4294967296 ...`), with the exponent gap uniform, near 0, from -8 to 8, or large. No mismatch, in about 170 s per path.
- About 3.7 million edge pairs (`crmath-verify edges ...`), whose exponent gaps cross 27 and 28, including every special value, overflow and both inputs subnormal. No mismatch.
- Output digests over the edges, 2^24 random pairs and the 128 hardest listed pairs: `goldens/f64-binary.txt`. `hypot_const` has the same digest as `hypot`.
- `const` evaluation of `hypot_const` on 8192 sampled pairs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, 27 exact results from integer arithmetic (exact results, ties, the gaps of 27 and 28, overflow and the largest finite results, subnormal and mixed inputs, and CORE-MATH worst cases) in both orders and with a sign flipped, every triple from Euclid's formula with `m < 64` times small and large odd factors at seven scales, subnormal pairs, that the fast path's error lies within its bound and that it decides every random input, and that the exact decision agrees with the fast path wherever the fast path decides.

## Exception table

None.
