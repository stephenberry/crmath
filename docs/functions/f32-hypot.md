# `crmath::f32::hypot` and `hypot_const`

`sqrt(x^2 + y^2)`, the length of the vector `(x, y)`, correctly rounded to nearest, ties to even, without overflow or underflow in between.

Source: [`crates/crmath/src/f32/hypot.rs`](../../crates/crmath/src/f32/hypot.rs), with the square root from [`common/sqrt.rs`](../../crates/crmath/src/common/sqrt.rs). No tables.

## Special values

| `x` | `y` | Result |
|---|---|---|
| `±inf` | any, including NaN | `+inf` |
| any, including NaN | `±inf` | `+inf` |
| NaN | not `±inf` | `x`, quieted |
| finite | NaN | `y`, quieted |
| `±0` | `±0` | `+0` |

An infinity wins over a NaN, as C23 specifies (IEEE 754 leaves it open). The result ignores the signs of `x` and `y` and is symmetric in them, and `hypot(x, ±0) = |x|`. It overflows to `+inf` from `2^128 (1 - 2^-25)`, the overflow boundary, which it reaches only when an input is within a factor of `sqrt(2)` of it.

## Exact and halfway results

`hypot` is algebraic, and many inputs have exact results (`hypot(3, 4) = 5`) or results exactly halfway between two `f32` values. Such inputs are `x = A 2^s` and `y = B 2^s` with integers `A^2 + B^2 = C^2`, where `C` has at most 24 significant bits (exact) or 25 (halfway). Up to scaling, signs and order, there are 33 527 705 of them with both legs `f32` values, 12 222 355 of them halfway: every multiple `k (a, b, c)` with odd `k` and `k c < 2^25` of a primitive Pythagorean triple. A primitive triple's hypotenuse is 1 mod 4, so its ties round down to even, and `k = 3` gives ties that round up. A rounding test never resolves a halfway result, so `hypot` decides those cases exactly.

## Method

1. **Fast path**, binary64: with `a = |x|` and `b = |y|`, `a^2` and `b^2` are exact (24 significant bits squared, between `2^-298` and `2^256`), `s = RN(a^2 + b^2)`, and `r = RN(sqrt(s))`. Fused multiply-add would round `a^2 + b^2` once too, so it gains nothing here.
2. **Rounding test** on the bits of `r` (`f32_if_unambiguous_normal`), with ε = 2^-52 relative. It fails when the low 29 bits of `r`'s significand are within 2 of `2^28`, the pattern of a midpoint between two `f32` values: for about 5 inputs in 2^29, and for every halfway result.
3. **Exact decision** (cold), where the test fails: `r` lies within two binary64 units of the midpoint `m` obtained by clearing those 29 bits and setting bit 28, between the `f32` value `lo` formed by clearing them and the next one up. The sign of `a^2 + b^2 - m^2` places the true value above `m`, below it, or on it, a tie that rounds to even.
4. **Both inputs below `2^-126`** (subnormal or zero), on the cold path with the special values: their bit patterns `X` and `Y` are their values in units of `2^-149`, and the result in those units is `sqrt(X^2 + Y^2) < 2^23.5`, where every integer is an `f32` value (subnormal below `2^23`, and in the least normal binade, whose spacing is also `2^-149`, above). So the result is the integer nearest `sqrt(N)` for `N = X^2 + Y^2 < 2^47`: `q = isqrt(N)`, plus 1 if `N - q^2 > q`. `N` never equals `(q + 1/2)^2 = q^2 + q + 1/4`, so no tie occurs, and `q` is the result's bit pattern.

When one input is at least `2^-126`, so is the result, and `r >= 2^-126` because rounding is monotonic. From `2^128`, the test reads bits that no longer describe `f32` midpoints, but either way the result is right: if it passes, `r as f32` is `+inf`, and if it fails, the exact decision returns `+inf`. The true value is then above `2^128 (1 - 2^-52)`, past the overflow boundary.

## Hardware path

The square root is the only operation that differs between paths, and it is correctly rounded on all of them: the hardware's on AArch64, x86, x86-64 and WebAssembly with `simd128`, and `sqrt_f64`, in integer arithmetic, elsewhere and in `hypot_const`. So every path gives the same bits for every input. Both are verified separately.

## Error analysis

### Fast path

With `u = 2^-53`, `s = (a^2 + b^2)(1 + δ1)` with `|δ1| <= u`, so `sqrt(s) = hypot(x, y) sqrt(1 + δ1)` within `u/2 + u^2` relative, and `r = sqrt(s)(1 + δ2)` with `|δ2| <= u`. In all, `|r - hypot(x, y)| <= (1.5 u + 2 u^2) hypot(x, y) < 2^-52 r`: the test's ε, with no margin needed, since every step is a single correctly rounded operation on exact operands.

### Exact decision

Where the test fails below `2^128`, `|r - m| <= 2 * 2^-52 * 2^E <= 2^-51 r` for `2^E <= r < 2^(E+1)`, so the true value is within `2^-51 + 1.5 * 2^-53 < 2^-50` relative of `m`, and `a^2 + b^2` within `2^-49` of `m^2`. Every term of `a^2 + b^2 - m^2` is exact in binary64:

- `a^2` and `b^2`, as above, and `m^2`, since `m` has at most 25 significant bits and lies between `2^-126` and `2^128`;
- `two_sum(a^2, b^2) = (s, e)` with `s + e = a^2 + b^2` exactly;
- `s - m^2`, by Sterbenz's lemma, since `s` and `m^2` are within a factor of 2.

So `(s - m^2) + e` is the correctly rounded value of `a^2 + b^2 - m^2`, and has its sign: rounding preserves signs, and returns 0 only for an exact 0. Positive gives the `f32` above `m`, negative the one below, and 0 a tie, which goes to whichever of the two has an even significand. Above the largest finite value, the `f32` "above" is the bit pattern of `+inf`, which is how a value past the boundary `m = 2^128 (1 - 2^-25)` overflows, and a tie there rounds to `+inf`'s even pattern, as IEEE 754 specifies.

No error bound enters this decision, so it is correct for every input that reaches it; the exhaustive runs below only confirm the implementation.

## Verification

The function has 2^64 inputs, so as for [`atan2`](f32-atan2.md), no exhaustive run covers them. Unlike `atan2`, every rounding is justified by the proofs above, with no heuristic step. The runs below check the implementation against MPFR.

- Every exact and halfway result against MPFR, for each path (`crmath-verify triples f32::hypot f32::hypot_const`): each multiple `k (a, b, c)` above, with the hypotenuse placed in the subnormal range or just above it, the least normal binade, around 1 and the greatest finite binade where the legs stay `f32` values, in both orders and with alternating signs. 243 776 930 pairs per path, no mismatch, in 45 s for both.
- Every input just off a midpoint that a structured search finds, against MPFR, for each path (`crmath-verify near f32::hypot f32::hypot_const`). A non-tie reaches the exact decision only if `a^2 + b^2 - m^2` is tiny, which needs the inputs' exponents to differ by 1 to 12: for `x = X` and `y = Y 2^-g` with 24-bit integers in one binade, `a^2 + b^2 - m^2` is a multiple of `1/4` and keeps the result at least `2^-27` from `m`. For each gap `g` from 1 to 12 and every `Y`, the four `X` nearest a solution of `(X + j + 1/2)^2 = X^2 + Y^2 4^-g`, with `j` placing `X` mid-binade, in both orders: 762 426 590 pairs per path, of which 3 459 256 reach the exact decision (9278 ties). No mismatch, in 114 s for both.
- Exhaustive slices against MPFR for each path (`crmath-verify slices f32::hypot f32::hypot_const`), 2^32 pairs each: every `x` against `y = 1` and against `y = 3 2^-149`, and every `y` against `x = 1` and against `x = -RN(pi)`. By scale invariance, each slice checks one significand against every other at every exponent gap. No mismatch. 1347 s for both paths on 8 cores of a 10-core Apple M1 Max.
- 4 billion pseudo-random pairs against MPFR for each path (`crmath-verify random 4000000000 f32::hypot f32::hypot_const`), with the exponent gap drawn to cover equal, nearby, moderate and extreme ratios. No mismatch. 501 s for both paths.
- Every pair of binade edges against MPFR for each path (`crmath-verify edges f32::hypot f32::hypot_const`): 2 359 296 pairs, including every special value, overflow and both inputs subnormal. No mismatch.
- Output digests over the binade-edge pairs and the first 2^24 random pairs: `goldens/f32-binary.txt`. Matched on aarch64 at opt-level 3 and 0, with Cranelift, on wasm32 with and without `simd128` under wasmtime, and on x86_64. `hypot_const` has the same digest as `hypot`.
- `const` evaluation of `hypot_const` on 8192 sampled pairs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values, exact rational results at eighteen pairs in both orders (exact results, ties to even in both directions, results just above and just below a midpoint where a tie would round the other way, overflow, and the integer path), and every triple from Euclid's formula with `m < 64`, times small and large odd factors, at seven scales.

## Exception table

None.
