# `sqrt` (`f32` and `f64`)

The square root, correctly rounded. IEEE 754 requires every conforming square root to return these same bits, so `crmath::f64::sqrt` and `f64::sqrt` agree on every input but NaNs. crmath's exists for code without `std` and for `const` code, and to specify the NaN bits.

## Method

**Portable path** (`sqrt_const`, and `sqrt` on targets without a hardware square root). Write a positive finite `x` as `m 2^s` with an integer significand `m` and an even `s`, scaled so that `q = isqrt(m)` has exactly the target precision: `m` in `[2^104, 2^106)` for `f64`, `[2^46, 2^48)` for `f32`. Then `sqrt(x) = sqrt(m) 2^(s/2)` lies in `[q, q + 1)` units of `2^(s/2)`, and rounds up exactly when `sqrt(m) > q + 1/2`, that is when `m - q^2 > q`. `m` is an integer, so it never equals `(q + 1/2)^2`, and no result is halfway between two values of the format. `q = 2^p` after rounding up carries into the exponent field. The code is in `common/sqrt.rs`.

**Hardware path** (`sqrt` on AArch64, x86, x86-64, and WebAssembly with `simd128`). `fsqrt`, `sqrtsd` and `f64x2.sqrt` round the binary64 square root once, as IEEE 754 requires. For `f32`, the input is widened to binary64 exactly, and the binary64 square root rounded to `f32`: rounding twice gives the correctly rounded result because binary64 has at least `2 * 24 + 2` significant bits (S. A. Figueroa, "When is double rounding innocuous?", SIGNUM Newsletter 30(3), 1995). A NaN result is replaced by the NaN the contract specifies: the input quieted if it is a NaN, else the domain-error NaN.

## Special values

| `x` | result |
|---|---|
| `±0` | `x` |
| `+inf` | `+inf` |
| below 0, including `-inf` | the positive quiet NaN with an empty payload |
| NaN | `x`, quieted |

Results lie between `2^-537` and `2^512` (`2^-74.5` and `2^64` for `f32`), so none overflows or underflows. A result is exact when `x` is the square of a value of the format.

## Verification

- `f32`: all 2^32 inputs of each path against MPFR, and against `std`'s square root (`cargo test --release -p crmath -- --ignored`).
- `f64`: 2^32 random inputs and about 35 000 edge inputs of each path against MPFR, and 12 million sampled inputs, perfect squares and their neighbours included, against `std`'s square root in the unit tests.

There are no hard-case lines for `f64::sqrt` in `goldens/f64-unary-hard.txt`: neither path depends on the distance of a result from a midpoint, and CORE-MATH has no worst-case list for it.
