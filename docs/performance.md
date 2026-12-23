# Performance

Measured with `cargo run --release -p crmath-bench` on an Apple M1 Max (aarch64, macOS), in nanoseconds per call, the best of 30 runs over 65 536 inputs. "std" is Apple's libm.

- **Throughput** and **latency** call through a function pointer, so nothing is inlined, and each call pays for its own setup. For crmath that is mostly loading the polynomial's constants: LLVM builds each binary64 constant from four integer moves and a transfer, about 25 instructions per call in `exp2` and 33 in `log2`.
- **Direct** throughput calls the function by name in a loop, as most code does. crmath's functions are `#[inline]`, so the compiler inlines them and hoists the constants out of the loop; Apple's libm is a library call either way.

Latency repeats to within about 0.5 ns between runs. Function-pointer throughput moves by up to 0.6 ns from build to build with no source change (code alignment, most likely), so a difference smaller than that means nothing.

| Function | Implementation | Throughput | Latency | Direct |
|---|---|---|---|---|
| `exp2`, `x` in `[-20, 20)` | crmath `exp2` (hardware FMA) | 2.8–3.4 | 11.8–12.4 | 1.5 |
| | crmath `exp2_const` (portable) | 3.0 | 13.5–13.7 | 1.6–1.7 |
| | std | 1.9 | 11.3–11.5 | 1.6 |
| | libm crate | 2.5 | 13.5–13.9 | 2.5 |
| `exp`, `x` in `[-20, 20)` | crmath `exp` (hardware FMA) | 3.4 | 13.9 | 1.6 |
| | crmath `exp_const` (portable) | 3.6 | 17.2–17.3 | 2.0 |
| | std | 1.9 | 11.8 | 1.6 |
| | libm crate | 3.9–4.0 | 28.9–29.5 | 3.7–3.8 |
| `exp10`, `x` in `[-10, 10)` | crmath `exp10` (hardware FMA) | 3.5–3.6 | 14.0–14.1 | 1.6 |
| | crmath `exp10_const` (portable) | 3.8 | 17.5–17.6 | 2.0–2.1 |
| | libm crate | 8.1 | 26.8–27.1 | 7.4 |
| `exp_m1`, `x` in `[-1, 1)` | crmath `exp_m1` (hardware FMA) | 4.0 | 15.9 | 2.0 |
| | crmath `exp_m1_const` (portable) | 4.2 | 18.2–18.3 | 2.6 |
| | std | 5.4 | 19.3 | 4.9 |
| | libm crate | 9.0 | 31.5 | 7.8 |
| `log2`, `x` in `[1e-3, 1e3)` | crmath `log2` (hardware FMA) | 3.5–3.8 | 13.6–14.5 | 1.5–1.6 |
| | crmath `log2_const` (portable) | 3.7–4.0 | 17.0–18.0 | 1.9 |
| | std | 2.2 | 14.9–15.4 | 2.0–2.1 |
| | libm crate | 3.7–3.8 | 25.7–26.2 | 3.2–3.3 |
| `ln`, `x` in `[1e-3, 1e3)` | crmath `ln` (hardware FMA) | 3.4–3.5 | 13.4–13.5 | 1.5 |
| | crmath `ln_const` (portable) | 3.8 | 17.0 | 2.0 |
| | std | 2.2 | 11.7 | 2.1 |
| | libm crate | 3.2 | 24.0 | 2.4 |
| `log10`, `x` in `[1e-3, 1e3)` | crmath `log10` (hardware FMA) | 3.7 | 13.3 | 1.5 |
| | crmath `log10_const` (portable) | 4.0 | 16.9 | 2.0 |
| | std | 2.2 | 14.1–14.3 | 2.1 |
| | libm crate | 4.2 | 27.1–27.4 | 3.5 |
| `ln_1p`, `x` in `[-0.5, 1)` | crmath `ln_1p` (hardware FMA) | 3.8 | 15.7 | 2.1 |
| | crmath `ln_1p_const` (portable) | 4.2 | 20.7 | 2.9 |
| | std | 2.6 | 14.2 | 2.6 |
| | libm crate | 8.0 | 29.7 | 7.1–7.2 |
| `cbrt`, `x` in `[-1e3, 1e3)` | crmath `cbrt` (hardware FMA) | 4.1 | 16.9 | 2.1 |
| | crmath `cbrt_const` (portable) | 4.4 | 17.9 | 2.3 |
| | std | 3.5–3.6 | 26.1 | 3.3 |
| | libm crate | 2.6 | 26.5 | 1.4 |
| `sqrt`, `x` in `[0, 1e3)` | crmath `sqrt` (hardware) | 1.6 | 7.2 | 0.2 |
| | crmath `sqrt_const` (portable) | 9.3 | 30.1 | 8.7 |
| | std | 0.9 | 5.3 | 0.2 |
| | libm crate | 0.9 | 5.3 | 0.6 |
| `mul_add`, `x` in `[-10, 10)` | crmath `mul_add` (hardware FMA) | 0.9 | 6.2 | 0.2 |
| | crmath `mul_add_const` (portable) | 15.5 | 30.1 | 14.1 |
| | std | 0.9 | 5.6 | 0.1 |
| | libm crate | 0.9 | 5.6 | 0.3 |
| `sin`, `x` in `[-10, 10)` | crmath `sin` (hardware FMA) | 4.7 | 16.2 | 2.1 |
| | crmath `sin_const` (portable) | 5.1 | 19.2 | 2.9–3.0 |
| | std | 7.9 | 17.2 | 7.0 |
| | libm crate | 13.8 | 24.5 | 11.9 |
| `cos`, `x` in `[-10, 10)` | crmath `cos` (hardware FMA) | 4.7 | 16.5 | 2.1 |
| | crmath `cos_const` (portable) | 5.1 | 19.2 | 3.0 |
| | std | 8.3–8.4 | 17.7 | 7.4–7.5 |
| | libm crate | 14.1 | 23.7–23.8 | 12.1 |
| `sin_cos` (sum of both), `x` in `[-10, 10)` | crmath `sin_cos` (hardware FMA) | 5.6 | 17.4 | 3.0 |
| | crmath `sin_cos_const` (portable) | 6.1 | 20.3 | 5.9 |
| | std | 11.3 | 16.3–16.4 | 10.0–10.1 |
| | libm crate | 15.8 | 24.5 | 13.8 |
| `tan`, `x` in `[-10, 10)` | crmath `tan` (hardware FMA) | 5.2 | 19.5 | 2.8 |
| | crmath `tan_const` (portable) | 6.0 | 22.3 | 4.0 |
| | std | 7.8 | 16.8 | 6.6 |
| | libm crate | 12.2–12.3 | 27.7–27.8 | 10.1–10.2 |
| `sin_pi`, `x` in `[-4, 4)` | crmath `sin_pi` (hardware FMA) | 4.2 | 19.0 | 2.2 |
| | crmath `sin_pi_const` (portable) | 4.4 | 20.4 | 2.8 |
| `cos_pi`, `x` in `[-4, 4)` | crmath `cos_pi` (hardware FMA) | 3.7 | 16.6 | 2.1 |
| | crmath `cos_pi_const` (portable) | 3.9 | 17.6 | 2.7 |
| `tan_pi`, `x` in `[-0.45, 0.45)` | crmath `tan_pi` (hardware FMA) | 4.5 | 19.5 | 2.9 |
| | crmath `tan_pi_const` (portable) | 5.0 | 20.8 | 3.7 |
| `asin`, `x` in `[-1, 1)` | crmath `asin` (hardware FMA and square root) | 8.4 | 20.4 | 5.3 |
| | crmath `asin_const` (portable) | 24.3–24.4 | 42.6–43.0 | 20.4–20.9 |
| | std | 6.8 | 16.3–16.4 | 5.6–5.8 |
| | libm crate | 6.5–6.7 | 22.2–22.9 | 5.7–5.8 |
| `acos`, `x` in `[-1, 1)` | crmath `acos` (hardware FMA and square root) | 8.5 | 20.2 | 5.4 |
| | crmath `acos_const` (portable) | 24.5 | 42.8–42.9 | 20.3–20.4 |
| | std | 8.4–8.5 | 16.1–16.2 | 7.2 |
| | libm crate | 8.1 | 23.2 | 6.3 |
| `atan`, `x` in `[-10, 10)` | crmath `atan` (hardware FMA) | 3.2 | 19.4 | 1.8 |
| | crmath `atan_const` (portable) | 3.7 | 23.1 | 2.3 |
| | std | 3.6 | 15.3 | 3.2 |
| | libm crate | 5.1 | 22.6 | 4.7 |
| `asin_pi`, `x` in `[-1, 1)` | crmath `asin_pi` (hardware FMA and square root) | 8.5 | 20.3 | 5.3 |
| | crmath `asin_pi_const` (portable) | 24.8–24.9 | 42.7–42.8 | 20.3–20.4 |
| `acos_pi`, `x` in `[-1, 1)` | crmath `acos_pi` (hardware FMA and square root) | 8.8 | 20.6 | 5.3–5.5 |
| | crmath `acos_pi_const` (portable) | 24.7–24.9 | 42.5–43.1 | 20.5–21.1 |
| `atan_pi`, `x` in `[-10, 10)` | crmath `atan_pi` (hardware FMA) | 3.5–3.6 | 20.6 | 1.9–2.0 |
| | crmath `atan_pi_const` (portable) | 4.0–4.2 | 24.5 | 2.5 |
| `atan2`, `(y, x) = (t, 3 - 0.7 t)`, `t` in `[-10, 10)` | crmath `atan2` (hardware FMA) | 6.7 | 29.5 | 4.5 |
| | crmath `atan2_const` (portable) | 7.6 | 33.0 | 5.4 |
| | std | 6.3–6.5 | 21.0 | 5.4–5.5 |
| | libm crate | 14.8 | 31.9–32.2 | 13.0 |
| `atan2_pi`, as `atan2` | crmath `atan2_pi` (hardware FMA) | 7.0 | 29.4 | 4.6 |
| | crmath `atan2_pi_const` (portable) | 7.8 | 33.0–33.1 | 5.4 |
| `sinh`, `x` in `[-10, 10)` | crmath `sinh` (hardware FMA) | 4.4 | 20.6 | 2.9 |
| | crmath `sinh_const` (portable) | 4.7 | 21.9 | 3.5 |
| | std | 3.9 | 18.1 | 3.3 |
| | libm crate | 8.8 | 44.6 | 8.3 |
| `cosh`, `x` in `[-10, 10)` | crmath `cosh` (hardware FMA) | 4.2 | 18.4 | 2.6 |
| | crmath `cosh_const` (portable) | 4.5 | 18.9 | 3.3 |
| | std | 4.1 | 18.4 | 3.5 |
| | libm crate | 6.0 | 34.4 | 5.6 |
| `tanh`, `x` in `[-5, 5)` | crmath `tanh` (hardware FMA) | 4.9 | 24.6 | 3.3 |
| | crmath `tanh_const` (portable) | 5.3 | 25.1 | 4.0 |
| | std | 3.8 | 21.0 | 3.3 |
| | libm crate | 8.7 | 45.6 | 8.4 |
| `asinh`, `x` in `[-10, 10)` | crmath `asinh` (hardware FMA and square root) | 5.9 | 30.0 | 4.1–4.2 |
| | crmath `asinh_const` (portable) | 35.8–36.1 | 76.0 | 33.3–33.4 |
| | std | 7.0 | 20.1–20.2 | 6.0–6.1 |
| | libm crate | 7.0 | 37.1 | 6.5 |
| `acosh`, `x` in `[1, 20)` | crmath `acosh` (hardware FMA and square root) | 4.2 | 23.1 | 3.3 |
| | crmath `acosh_const` (portable) | 34.6 | 69.1 | 32.3–32.4 |
| | std | 4.4 | 15.3 | 3.8 |
| | libm crate | 5.1 | 33.9 | 4.8 |
| `atanh`, `x` in `[-0.99, 0.99)` | crmath `atanh` (hardware FMA) | 4.9–5.0 | 23.9 | 3.2 |
| | crmath `atanh_const` (portable) | 6.1 | 28.7 | 4.5 |
| | std | 3.1 | 17.8 | 2.5 |
| | libm crate | 11.6 | 38.3 | 10.3–10.4 |
| `hypot`, `(x, y) = (t, 3 - 0.7 t)`, `t` in `[-10, 10)` | crmath `hypot` (hardware square root) | 1.5 | 12.1 | 1.1 |
| | crmath `hypot_const` (portable) | 32.5 | 53.5–53.6 | 31.0 |
| | std | 1.6 | 11.5 | 1.2 |
| | libm crate | 2.4 | 18.8 | 1.7 |
| `powi`, `x` in `[0.5, 2)`, `n` from -8 to 7 | crmath `powi` | 3.4 | 21.6 | 3.3 |
| | crmath `powi_const` (portable) | 3.4–3.5 | 21.6 | 3.3 |
| | std | 6.3 | 13.9 | 5.3 |
| | libm crate (`powf`) | 29.5 | 78.0 | 29.2–29.3 |
| `powi`, `x` in `[0.95, 1.05)`, `n` from ±33 to ±1056 | crmath `powi` (hardware FMA) | 62.8–62.9 | 113.4 | 62.2–62.3 |
| | crmath `powi_const` (portable) | 85.7 | 138.9–139.0 | 85.0 |
| | std | 8.9 | 25.5–25.6 | 8.0 |
| | libm crate (`powf`) | 34.8 | 97.5–97.6 | 34.6 |
| `pow`, `(x, y) = (t, 3 - 0.7 t)`, `t` in `[0.1, 10)` | crmath `pow` (hardware FMA) | 8.5–8.7 | 29.4–29.5 | 8.1 |
| | crmath `pow_const` (portable) | 10.3 | 36.1–36.2 | 9.7 |
| | std | 3.8 | 23.7 | 3.6 |
| | libm crate | 36.4 | 99.1 | 35.2 |

Rust's `std` has no `exp10` for `f32`, and neither `std` nor the `libm` crate has `sin_pi`, `cos_pi`, `tan_pi` or the inverse `pi` forms. The `atan2`, `hypot` and `pow` rows map each input `t` to a pair, so every implementation also pays one fused multiply-add per call; for `atan2` that pair reaches every quadrant and ratios from 0 to infinity. The `powi` rows take `n` from the low bits of `x`, and the `libm` crate, which has no `powi`, calls `powf` with `n` converted exactly. In the sessions that measured them and the hyperbolic, inverse hyperbolic and `hypot` rows, the `atan` rows matched those shown, and in the sessions that measured the `powi` and `pow` rows, the `hypot` rows did. The trigonometric and inverse trigonometric rows come from later sessions, in which the other rows measured about 2% faster than shown (`exp` 13.7 ns latency, Apple's `expf` 11.6). The `exp_m1`, `ln_1p` and `cbrt` rows come from a later session, in which the other rows measured about 4% slower than shown (`exp` 14.5 ns latency, Apple's `expf` 12.3). The `sqrt` and `mul_add` rows, `f32` and `f64`, come from a later session still (`exp` 15.2 ns latency, Apple's `expf` 11.6). Their `mul_add` rows map each input `t` to the triple `(t, 3 - 0.7 t, 0.5 t)`.

`sqrt` and `mul_add` are single instructions on AArch64 (`fsqrt`, `fmadd`), which `std` and the `libm` crate call too. crmath's run-time functions add one select after the instruction, which replaces a NaN result with the NaN its contract specifies. That select costs up to 2 ns of latency, but it does not stop a loop from vectorizing. The `const` twins, which other targets run at run time too (for `mul_add`, every target but AArch64 and x86 built with the `fma` feature), compute in integer arithmetic: an integer square root of a 48- or 106-bit significand, and a 128-bit product, alignment and rounding.

## `f64`

Measured in the same way, `x` drawn from the same domains with 53 random bits.

| Function | Implementation | Throughput | Latency | Direct |
|---|---|---|---|---|
| `f64::exp2`, `x` in `[-20, 20)` | crmath `exp2` (hardware FMA) | 5.4–5.9 | 16.0–19.0 | 2.5–3.0 |
| | crmath `exp2_const` (portable) | 6.6–6.9 | 28.3 | 5.6 |
| | std | 2.4 | 14.8–15.1 | 2.2 |
| | libm crate | 3.3 | 20.1–20.2 | 3.1 |
| `f64::log2`, `x` in `[1e-3, 1e3)` | crmath `log2` (hardware FMA) | 5.8 | 25.0–25.1 | 5.5 |
| | crmath `log2_const` (portable) | 8.3 | 31.6–31.7 | 7.8–7.9 |
| | std | 2.8–2.9 | 16.4 | 2.6 |
| | libm crate | 6.0 | 31.7 | 5.6 |
| `f64::exp`, `x` in `[-20, 20)` | crmath `exp` (hardware FMA) | 4.9 | 16.6 | 2.8 |
| | crmath `exp_const` (portable) | 7.1 | 28.9 | 6.0 |
| | std | 6.7 | 22.0 | 5.8 |
| | libm crate | 5.8 | 35.7 | 5.4 |
| `f64::exp10`, `x` in `[-10, 10)` | crmath `exp10` (hardware FMA) | 5.7 | 16.5 | 3.1 |
| | crmath `exp10_const` (portable) | 8.0 | 28.9 | 7.9 |
| | libm crate | 6.2 | 28.9 | 5.7 |
| `f64::ln`, `x` in `[1e-3, 1e3)` | crmath `ln` (hardware FMA) | 5.2 | 21.7 | 3.9 |
| | crmath `ln_const` (portable) | 7.1 | 30.3 | 6.7 |
| | std | 2.9 | 16.2 | 2.7 |
| | libm crate | 5.1 | 29.7 | 3.4 |
| `f64::log10`, `x` in `[1e-3, 1e3)` | crmath `log10` (hardware FMA) | 6.3 | 24.8 | 6.0 |
| | crmath `log10_const` (portable) | 8.8 | 31.5 | 8.4 |
| | std | 3.2 | 16.1 | 3.0 |
| | libm crate | 6.7 | 32.6 | 6.2 |
| `f64::exp_m1`, `x` in `[-1, 1)` | crmath `exp_m1` (hardware FMA) | 6.8 | 20.5 | 6.7 |
| | crmath `exp_m1_const` (portable) | 12.4 | 37.1 | 12.0–12.1 |
| | std | 4.5 | 18.1–18.4 | 4.3 |
| | libm crate | 9.5–9.6 | 37.3–38.0 | 8.4–8.6 |
| `f64::ln_1p`, `x` in `[-0.5, 1)` | crmath `ln_1p` (hardware FMA) | 7.1 | 28.8 | 6.9 |
| | crmath `ln_1p_const` (portable) | 9.7 | 37.8–38.4 | 9.2–9.4 |
| | std | 7.8–7.9 | 19.5–19.6 | 7.2–7.3 |
| | libm crate | 8.9–9.0 | 34.9 | 7.9 |
| `f64::cbrt`, `x` in `[-1e3, 1e3)` | crmath `cbrt` (hardware FMA) | 5.2 | 23.1 | 4.9–5.0 |
| | crmath `cbrt_const` (portable) | 7.2 | 27.5 | 6.9 |
| | std | 2.5 | 18.0 | 2.4 |
| | libm crate | 7.3 | 32.2 | 7.1–7.2 |
| `f64::sqrt`, `x` in `[0, 1e3)` | crmath `sqrt` (hardware) | 1.1 | 6.8 | 0.3 |
| | crmath `sqrt_const` (portable) | 30.3 | 48.3 | 29.5 |
| | std | 0.9 | 6.2 | 0.3 |
| | libm crate | 0.9 | 6.2 | 0.6 |
| `f64::mul_add`, `x` in `[-10, 10)` | crmath `mul_add` (hardware FMA) | 0.9 | 6.2 | 0.5 |
| | crmath `mul_add_const` (portable) | 14.8 | 28.7 | 14.0 |
| | std | 0.9 | 5.6 | 0.2 |
| | libm crate | 0.9 | 5.6 | 0.3 |
| `f64::sin`, `x` in `[-10, 10)` | crmath `sin` (hardware FMA) | 7.9 | 27.7–28.0 | 6.8–6.9 |
| | crmath `sin_const` (portable) | 10.1 | 29.4 | 9.7 |
| | std | 8.6 | 25.3 | 7.7–7.8 |
| | libm crate | 16.9–17.0 | 34.5–34.6 | 14.9–15.2 |
| `f64::cos`, `x` in `[-10, 10)` | crmath `cos` (hardware FMA) | 7.7–7.8 | 28.8 | 6.9 |
| | crmath `cos_const` (portable) | 10.2 | 30.2 | 9.9 |
| | std | 8.8–8.9 | 25.5–25.9 | 7.7–7.8 |
| | libm crate | 16.6–16.9 | 34.6–35.2 | 15.1 |
| `f64::sin_cos` (sum of both), `x` in `[-10, 10)` | crmath `sin_cos` (hardware FMA) | 11.3 | 29.5 | 10.9–11.0 |
| | crmath `sin_cos_const` (portable) | 15.1 | 31.8 | 14.6 |
| | std | 10.7 | 27.7 | 9.2 |
| | libm crate | 18.4–18.6 | 35.0 | 16.6–16.7 |
| `f64::tan`, `x` in `[-10, 10)` | crmath `tan` (hardware FMA) | 12.7 | 36.7 | 11.8 |
| | crmath `tan_const` (portable) | 19.1–19.4 | 46.7–46.8 | 18.8 |
| | std | 4.8–4.9 | 25.8 | 4.4 |
| | libm crate | 19.3–19.6 | 52.3–53.1 | 18.1–18.3 |
| `f64::sin_pi`, `x` in `[-4, 4)` | crmath `sin_pi` (hardware FMA) | 6.2 | 22.8 | 5.3 |
| | crmath `sin_pi_const` (portable) | 10.5–10.7 | 31.7 | 10.1 |
| `f64::cos_pi`, `x` in `[-4, 4)` | crmath `cos_pi` (hardware FMA) | 6.0 | 23.2 | 5.4 |
| | crmath `cos_pi_const` (portable) | 10.5 | 32.1 | 10.0 |
| `f64::tan_pi`, `x` in `[-0.45, 0.45)` | crmath `tan_pi` (hardware FMA) | 10.5–10.7 | 31.7 | 9.9 |
| | crmath `tan_pi_const` (portable) | 19.9–20.3 | 48.8 | 19.7 |
| `f64::atan`, `x` in `[-10, 10)` | crmath `atan` (hardware FMA) | 4.7–5.7 | 22.1 | 4.2 |
| | crmath `atan_const` (portable) | 8.2 | 29.5 | 7.7 |
| | std | 9.9–10.0 | 31.1–31.2 | 8.5–8.6 |
| | libm crate | 7.1 | 30.2 | 6.6 |
| `f64::atan_pi`, `x` in `[-10, 10)` | crmath `atan_pi` (hardware FMA) | 6.1 | 28.5 | 5.5 |
| | crmath `atan_pi_const` (portable) | 11.5 | 39.5 | 10.8 |
| `f64::asin`, `x` in `[-1, 1)` | crmath `asin` (hardware FMA) | 9.8 | 31.1 | 8.6 |
| | crmath `asin_const` (portable) | 27.5 | 55.1 | 26.4 |
| | std | 8.3 | 29.5 | 7.3 |
| | libm crate | 9.0 | 30.6 | 8.1 |
| `f64::acos`, `x` in `[-1, 1)` | crmath `acos` (hardware FMA) | 11.1 | 31.3 | 10.1 |
| | crmath `acos_const` (portable) | 27.8 | 54.9 | 27.0 |
| | std | 10.2 | 30.3 | 9.7 |
| | libm crate | 10.0 | 32.3 | 8.8 |
| `f64::asin_pi`, `x` in `[-1, 1)` | crmath `asin_pi` (hardware FMA) | 10.9 | 37.6 | 9.9 |
| | crmath `asin_pi_const` (portable) | 30.7 | 65.2 | 29.7 |
| `f64::acos_pi`, `x` in `[-1, 1)` | crmath `acos_pi` (hardware FMA) | 11.6 | 37.4 | 10.3 |
| | crmath `acos_pi_const` (portable) | 30.9 | 65.0 | 30.1 |
| `f64::atan2`, `(y, x) = (t, 3 - 0.7 t)`, `t` in `[-10, 10)` | crmath `atan2` (hardware FMA) | 9.7 | 34.3 | 9.4 |
| | crmath `atan2_const` (portable) | 16.2 | 46.9 | 15.7 |
| | std | 19.7 | 35.7 | 17.8 |
| | libm crate | 15.4 | 43.0 | 13.9 |
| `f64::atan2_pi`, as `atan2` | crmath `atan2_pi` (hardware FMA) | 11.3 | 40.4 | 10.8 |
| | crmath `atan2_pi_const` (portable) | 20.6 | 57.2 | 20.0 |
| `f64::sinh`, `x` in `[-10, 10)` | crmath `sinh` (hardware FMA) | 7.2–7.3 | 27.1–27.6 | 6.9–7.1 |
| | crmath `sinh_const` (portable) | 14.0–14.2 | 38.4–39.1 | 13.5–13.8 |
| | std | 4.1–4.2 | 19.7–20.1 | 3.8–3.9 |
| | libm crate | 11.4–11.6 | 50.3 | 11.3 |
| `f64::cosh`, `x` in `[-10, 10)` | crmath `cosh` (hardware FMA) | 6.9–7.0 | 26.8–27.4 | 6.7–6.8 |
| | crmath `cosh_const` (portable) | 13.8–14.1 | 38.0 | 13.4–13.5 |
| | std | 4.0–4.1 | 19.3–19.7 | 3.6–3.7 |
| | libm crate | 8.1–8.3 | 42.2–42.5 | 7.8–8.0 |
| `f64::tanh`, `x` in `[-10, 10)` | crmath `tanh` (hardware FMA) | 9.4 | 31.8 | 9.1 |
| | crmath `tanh_const` (portable) | 20.6 | 46.0 | 20.2 |
| | std | 6.0 | 27.7 | 5.3 |
| | libm crate | 11.3 | 51.2 | 11.2 |
| `f64::asinh`, `x` in `[-10, 10)` | crmath `asinh` (hardware FMA) | 12.0 | 44.7 | 11.7 |
| | crmath `asinh_const` (portable) | 44.3–44.4 | 102.6 | 44.0 |
| | std | 7.0–7.1 | 30.2 | 6.7–6.8 |
| | libm crate | 9.6 | 44.7 | 9.2 |
| `f64::acosh`, `x` in `[1, 20)` | crmath `acosh` (hardware FMA) | 11.8 | 41.6 | 11.4 |
| | crmath `acosh_const` (portable) | 43.5–43.6 | 100.5–100.6 | 43.3 |
| | std | 4.3 | 26.0 | 4.1 |
| | libm crate | 7.5 | 41.3 | 7.2 |
| `f64::atanh`, `x` in `[-0.99, 0.99)` | crmath `atanh` (hardware FMA) | 10.9 | 43.0 | 10.6 |
| | crmath `atanh_const` (portable) | 16.3 | 58.2 | 16.0 |
| | std | 6.6 | 24.9 | 5.7 |
| | libm crate | 12.9 | 45.0–45.1 | 11.8 |
| `f64::hypot`, `(x, y) = (t, 3 - 0.7 t)`, `t` in `[-10, 10)` | crmath `hypot` (hardware FMA and square root) | 4.1 | 25.5 | 3.3 |
| | crmath `hypot_const` (portable) | 38.1 | 72.4 | 36.9 |
| | std | 1.9 | 15.3 | 1.7 |
| | libm crate | 2.8 | 23.8 | 2.3 |
| `f64::powi`, `x` in `[0.5, 2)`, `n` from -8 to 7 | crmath `powi` (hardware FMA) | 18.4 | 48.0 | 17.8 |
| | crmath `powi_const` (portable) | 22.4 | 57.5 | 21.6 |
| | std | 6.2 | 14.5 | 5.3 |
| | libm crate (`pow`) | 31.9 | 81.1 | 31.4 |
| `f64::powi`, `x` in `[0.95, 1.05)`, `n` from ±33 to ±1056 | crmath `powi` (hardware FMA) | 64.5 | 115.0 | 63.5 |
| | crmath `powi_const` (portable) | 89.2 | 140.1 | 88.4 |
| | std | 8.9 | 26.1 | 8.1 |
| | libm crate (`pow`) | 37.0 | 100.9 | 37.0 |
| `f64::pow`, `(x, y) = (t, 3 - 0.7 t)`, `t` in `[0.1, 10)` | crmath `pow` (hardware FMA) | 15.0 | 42.4 | 14.5 |
| | crmath `pow_const` (portable) | 23.6 | 49.7 | 23.1 |
| | std | 11.8 | 36.9 | 10.8 |
| | libm crate | 38.1 | 101.3 | 37.5 |

Without fused multiply-add, an exact product is Dekker's TwoProduct, about 17 operations with two Veltkamp splits: `exp2_const` takes one to multiply its two double-double table values (`dd::mul`), and `log2_const` one for `K1 z`, besides the TwoSum that forms `z` and the sum of five low parts. The hardware paths take two instructions for each exact product. Faithful rounding, which is what Apple's libm and the `libm` crate give, needs no such products.

- **Hardware FMA on AArch64.** Besides the exact products, the hardware paths evaluate their polynomials with fused multiply-adds, form `exp2`'s reduction in one instruction per step, shorten `log2`'s tail by computing `z^3` alongside, and apply the rounding test to the value unnormalized, which saves a Fast2Sum at the end of the chain. Latency went from 27.6 to 16.0 ns for `exp2` and from 37.2 to 25.0 for `log2`, and inlined throughput from 5.5 to 2.5 and from 9.5 to 5.5.
- **`log2`'s second index in integer arithmetic.** On both paths `i2 = round(4096 (m R1 - 1))` now comes from the exact product `M (512 R1)` with an integer multiplication and a shift, instead of a binary64 product, a scaling, a shifted sum and a move back to the integer unit, between the two dependent table loads. Latency went from 37.2 to 31.6 ns for `log2_const`, and from 31.5 to 27.6 ns on the hardware path before the changes above.

Outputs are unchanged: the digests match, and MPFR agrees on CORE-MATH's worst cases, 2^32 random inputs and the edge inputs, for each path.

Rust's `std` has no `exp10` for `f64`, and neither `std` nor the `libm` crate has `sin_pi`, `cos_pi`, `tan_pi`, `atan_pi`, `asin_pi`, `acos_pi` or `atan2_pi`. The `atan2`, `hypot` and `pow` rows map each input `t` to a pair, and the `powi` rows take `n` from the low bits of `x`, as for `f32`. The `exp`, `exp10`, `ln` and `log10` rows come from a later session, in which the `exp2` and `log2` rows matched those shown.

- **`exp` and `exp10`** share `exp2`'s tables and polynomial shape after a Cody–Waite reduction, which puts a multiplication and a rounding to an integer ahead of the table index, and a second step for `z`; latency stays level with `exp2`'s, and below Apple's `exp`. `exp10` first checks whether `x` is an integer in `[1, 23]`, whose results come from a table of exact powers of ten: the check is branchless, as a branch on `x`'s exponent mispredicted on random inputs and made `exp10` about 1 ns slower than `exp` inlined.
- **`exp_m1` and `ln_1p`** come from a later session, in which the `exp` and `ln` rows matched those shown. Inlined, neither gains much over a call through a function pointer, unlike `exp` and `ln`. `exp_m1` trails Apple's `expm1` by about 2.4 ns on latency: after `exp`'s reduction it forms `t - 2^-e` and `t zh` exactly and sums four low parts. `exp_m1_const` pays two Dekker products, for the tables' product and `t.hi zh`. `ln_1p` trails Apple's `log1p` by about 9 ns on latency, 7 ns more than `ln` takes: the TwoSum that forms `1 + x` precedes `ln`'s reduction, and joining its remainder to `z` adds a product, a sum and a second TwoSum to the chain.
- **`tan`** comes from a later session, in which the `exp` and `sin` rows matched those shown. It computes `sin_cos`'s two values from one reduction, normalizes them and divides in double-double, so it costs about `sin_cos` plus the quotient: Apple's `tan`, faithfully rounded, is about 2.6 times faster on throughput and 11 ns ahead on latency. Taking `1/c.hi` beside the first division, instead of dividing the correction by `c.hi` after it, cut latency from 38.6 to 36.7 ns on the hardware path and from 56.3 to 46.7 ns on the portable path, where it also replaces `dd::div`'s renormalization of the product.
- **`atan`** comes from a later session, in which the `sin` row's latency matched the one shown. Its chain is short: the anchor and its table index come from the bits of `x`, so the reduced argument needs one exact product, a TwoSum and one division (the reciprocal for the correction runs beside it), then a degree-3 polynomial in `h^2`. It is ahead of Apple's `atan` and the `libm` crate on latency, by about 9 ns with hardware FMA and 1.5 ns without. The accurate path runs on about one input in 2^11.4.
- **`atan_pi`** comes from the same session as `atan`'s row, which matched. It is `atan`'s fast path followed by a FastTwoSum and the product by `1/pi` as a double-double: about 6.4 ns more latency with hardware FMA, and 10 ns more without, where the product is a Dekker product. The accurate path runs on about one input in 2^11.4.
- **`asin` and `acos`** come from a later session, in which the `atan` row matched the one shown. Half the inputs have `|x| > 1/2`, where the chain starts with the square root of `(1 - |x|)/2`, ahead of the table row and a degree-7 polynomial. Apple's `asin` is about 1.5 ns ahead on throughput and latency, its `acos` about 1 ns; the `libm` crate is level on latency. The `const` twins take about 18 ns more throughput and 24 ns more latency, mostly the software square root on that chain, as for `f32`'s; the run-time functions use the hardware square root on x86, x86-64 and WebAssembly with `simd128` too. The accurate path runs on about one input in 2^12.5.
- **`asin_pi` and `acos_pi`** come from the same session as `asin`'s and `acos`'s rows, which matched. They are `asin`'s and `acos`'s fast path with the product by `1/pi` between `P` and the combination, as for `atan_pi`: about 6.3 ns more latency with hardware FMA, and 10 ns more without, where the product is a Dekker product. The combination with the exact `1/2` and 1 saves the constants' low parts. The accurate path runs on about one input in 2^13.4.
- **`atan2` and `atan2_pi`** come from a later session, in which the `atan` row matched the one shown. Their chain has two divisions in series, `u/v` to choose the cell and `th` from the exact numerator and the double-double denominator, where `atan` has one: about 12 ns more latency than `atan`. They are ahead of Apple's `atan2` on throughput, by about half, and 1.4 ns ahead on latency, and ahead of the `libm` crate by about 9 ns. The `const` twins pay three Dekker products, about 13 ns more latency; `atan2_pi` adds the product by `1/pi`, about 6 ns with hardware FMA and 10 without. The accurate path runs on about one input in 2^11.5.
- **`sinh` and `cosh`** come from two later sessions, in which the `exp` row's latency matched the one shown or ran about 4% slower. After `exp`'s reduction they form the tables' products at `k` and `-k` side by side, scale the second, and take the sum and difference by Fast2Sum ahead of the addition formulas' exact product and Fast2Sum: about 10.5 ns more latency than `exp`. Apple's `sinh` and `cosh`, faithfully rounded, are about 7.5 ns ahead on latency and 1.7 times as fast on throughput; the `libm` crate's trail by about 23 and 15 ns. The `const` twins pay three Dekker products, two for the tables and one for `v.hi zh`, about 11 ns more latency. The accurate path runs on about one input in 2^19.
- **`tanh`** comes from a later session, in which the `sinh` and `cosh` rows matched those shown. It shares their reduction, tables and polynomials, forms both functions' values side by side and divides in double-double, with the reciprocal for the correction beside the first division: about 4.4 ns more latency than `sinh`, the one division on the chain. Apple's `tanh`, faithfully rounded, is about 4 ns ahead on latency and 1.6 times as fast on throughput; the `libm` crate trails by about 19 ns. `tanh_const` pays five Dekker products, about 14 ns more latency. The accurate path runs on about one input in 2^19.
- **`asinh`, `acosh` and `atanh`** come from a later session, in which the `ln_1p` row's latency matched the one shown. Each forms `t` in double-double before `ln_1p`'s reduction can start: for `asinh` and `acosh` an exact square, the square root and its Newton correction, for `atanh` a division and its correction. That puts them about 13 to 16 ns behind `ln_1p` and 14 to 18 ns behind Apple's libm on latency, level with the `libm` crate (`atanh` slightly ahead), and 1.6 to 2.8 times behind Apple's on throughput. The `const` twins of `asinh` and `acosh` take about 58 ns more latency, the software square root and Dekker products, as for `asin`; `atanh_const` about 15 ns more. The accurate path runs on about one input in 2^14 between `2^-13` and 1, and more rarely beyond, except near `acosh(1)`, about one in 2^11.
- **`hypot`** comes from a later session, in which the `atan2` row matched the one shown. Its chain runs through the scaling of both inputs in integer arithmetic, the exact squares and their sum, the square root, the exact square of the root for one Newton correction, and the rounding test: about 10 ns behind Apple's `hypot` on latency and 2 ns behind the `libm` crate, both faithfully rounded, and about twice as slow on throughput. `hypot_const` pays the software square root and Dekker products, about 47 ns more latency. The exact decision near midpoints is cold.
- **`pow` and `powi`** come from the same session as `hypot`'s row, in which the `exp` row matched the one shown. `pow`'s chain is `ln`'s reduction and two dependent table loads, a degree-7 polynomial in double-double, the exact product with `y`, then `exp`'s reduction, tables and polynomial: about 42 ns of latency, 6 ns behind Apple's `pow`, which is faithfully rounded, and 59 ns ahead of the `libm` crate. It was 64 ns before the logarithm, the table product and the result were left unnormalized, each low part joined its sum where it is ready (`tl`, `z.lo` and the Taylor tails last), and the hardware path took fused multiply-adds beyond the exact products; the error bounds stayed as they were. `pow_const` pays Dekker products and unfused multiply-adds, about 7 ns more latency. `powi` raises `m` in `[1, 2)` to `|n|` by binary powering in double-double, a product per bit of `n` and one more per bit set, with the exponents kept apart, and divides for negative `n`. Rust's `powi` multiplies in `f64` and can be off by many units in the last place for large `|n|`; it is about 3 times faster for small `n` and 4 times for `n` near a thousand, where crmath's chain holds about 15 double-double products and the division. The accurate path runs on about one `pow` input in 2^13 and is cold.
- **`sin_pi`, `cos_pi` and `tan_pi`** come from a later session, in which the `sin` row matched the one shown. Their reduction is exact and short: a multiplication by 512, the bits of a shifted sum for `k`, and one exact product for `r`, against `sin`'s rounded product for `k`, Cody–Waite steps and TwoSums. On the hardware path that puts `sin_pi` and `cos_pi` about 5 ns ahead of `sin` and `cos` on latency, and `tan_pi` about 5 ns ahead of `tan`. On the portable path the exact product is a Dekker product, and they trail the radian functions by about 2 ns.
- **`cbrt`** comes from a later session, in which the `exp` row matched the one shown. It shares `ln`'s reduction, so its chain holds the same two dependent table loads and the products `R1 R2` and `m R` before `z`, then a degree-4 polynomial; it trails Apple's `cbrt`, which is faithfully rounded, by about 5 ns on latency, and leads the `libm` crate by 9. The exact decision near midpoints runs on about one input in 2^9.7 and is cold.
- **`sin`, `cos` and `sin_cos`** come from a later session, in which the `exp` row matched the one shown. Below `2^20` the reduction is binary64 Cody–Waite with exact products, so the portable path pays no Dekker product there; the evaluation pays one, for `B rh`. Inlined, `sin` and `cos` are ahead of Apple's libm on throughput and about 2.5 to 3 ns behind on latency: the chain runs through the rounded product for `k`, two TwoSums for `r`, the table loads, the exact product and the sum of `lo`. They are twice as fast as the `libm` crate. The accurate path runs on about one input in 2^11.4 and costs about 430 ns at 126 bits, about 0.16 ns per call on average.
- **`ln` and `log10`** share `log2`'s reduction, with their own tables. `ln`'s leading term is `zh` itself, which saves `log2`'s exact product and puts it about 3.5 ns ahead of `log2` on latency; `log10` keeps the exact product with `1/ln(10)`. Both trail Apple's libm by 5 to 9 ns on latency, as `log2` does, for the reason given for `f32`'s `ln` [below](#against-apples-libm).

## Against Apple's libm

Apple's `exp2f` and `log2f` are faithfully rounded, not correctly rounded, which takes less work. crmath's polynomials (degree 4 and 6) must reach 2^-47 for the rounding test to pass on all but about one input in 2^22. Inlined, crmath matches or beats Apple's throughput anyway; through a function pointer it trails by the constant setup above. On latency, crmath's `log2` is ahead and `exp2` is within about 0.7 ns. `exp2` takes the table index from the bits of a shifted sum and loads the table through the integer unit, and its chain through that load has a multiplication before the final step, because `s z` needs the scaled table value. For `exp` and `exp10`, the reduction adds a conversion to binary64 and a multiplication ahead of the table index (`exp2` takes it from the input's bits), and that path is about 2 ns behind Apple's `expf` on latency. Apple's `logf` is likewise about 1.7 ns ahead of crmath's `ln`, though its `log2f` and `log10f` are not. For `exp_m1` and `cbrt`, crmath is ahead of Apple's libm on latency and inlined throughput; `ln_1p` trails `log1pf` on latency by about 1.5 ns, the same gap as `ln`'s.

The trigonometric functions are ahead of Apple's libm on throughput, inlined or not. On latency, crmath's `sin` and `cos` are about 1 ns ahead of Apple's `sinf` and `cosf`; `tan` trails `tanf` by about 2.7 ns (it divides on its critical path), and `sin_cos` trails `std`'s `sin_cos` by about 1.1 ns. `sin_pi` measures about 2.4 ns slower than `cos_pi` on latency though both run the same code with a different table index; not yet explained.

Inlined, `asin`, `acos` and `atan` are ahead of Apple's libm on throughput; through a function pointer, `acos` is level, `atan` ahead and `asin` about 1.6 ns behind. On latency all three trail Apple's by about 4 ns. `asin` and `acos` need a degree-10 polynomial in `a^2` to reach 2^-47 over `|a| <= 1/2`, and `atan`'s chain divides to form `t`, as `tan`'s does. The `const` twins of `asin` and `acos` take about 22 ns more, nearly all of it the integer square root for `|x| > 1/2`, which is why the run-time functions use the hardware square root on x86, x86-64 and WebAssembly with `simd128` too; the twins, and targets without such a square root, still pay it.

Inlined, `atan2` and `atan2_pi` are ahead of Apple's `atan2f` on throughput, and through a function pointer within about 0.4 ns; the `libm` crate's `atan2f` is twice as slow. On latency they trail Apple's by about 8.5 ns. Their chain has two divisions in series: `u/v` in `f32` to index the anchor table, then `t` in binary64, where `atan` has only the second.

Inlined, `sinh` and `cosh` are ahead of Apple's libm on throughput and `tanh` is level; through a function pointer they trail by 0.1 to 1.1 ns. On latency `cosh` is level with Apple's `coshf`, `sinh` trails `sinhf` by about 2.5 ns and `tanh` trails `tanhf` by about 3.5 ns, nearly all of it the division. Both kinds of term in the addition formulas are ready together, so `sinh` and `cosh` cost about one `exp` each; the `libm` crate's versions take about twice as long.

Inlined and through a function pointer, `asinh` and `acosh` are ahead of Apple's libm on throughput, and `atanh` trails by 0.7 and 1.8 ns. On latency they trail by about 10, 8 and 6 ns: each chain forms `t` before `ln_1p`'s logarithm can start (for `asinh` a square root and a division in series, for `acosh` a square root, for `atanh` a division), and that logarithm is itself about 1.5 ns behind Apple's `log1pf`. All three are well ahead of the `libm` crate on latency. The `const` twins of `asinh` and `acosh` take about 30 ns more, the integer square root, as for `asin`.

`hypot` is ahead of Apple's `hypotf` on throughput, inlined or not, and about 0.6 ns behind on latency. Its chain is two multiplications in parallel, an addition, the square root and the rounding test on the result's bits; the exact decision near midpoints is cold. `hypot_const` takes about 31 ns more, the integer square root.

`powi` is correctly rounded where `std`'s is not: `std` multiplies in `f32`, with a rounding error at every step. For `|n| <= 32` crmath's powering has no branches on `n`, so with `n` varying from call to call it is about twice as fast as `std`, whose loop mispredicts. With a fixed `n` unknown to the compiler, `std` is ahead (1.6 against 4.1 ns throughput for `n = 5`), since crmath always forms `m^16`; with a constant `n` the selections fold away and it compiles to the minimal product. Beyond `|n| = 32`, the double-double powering takes about 63 ns with hardware FMA and 86 ns without, about 7 and 10 times `std`'s, against the `libm` crate's 35 ns for `powf`.

`pow` is correctly rounded at about 2.3 times the throughput cost of Apple's `powf` (through `std`) and 1.25 times its latency on the hardware path, and about 4 times faster than the `libm` crate's `powf`. Hardware counters on an inlined loop show about 116 instructions per call at 6.2 per cycle: throughput is bound by instruction count. About a third of those rebuild floating-point constants with `mov`/`movk`/`fmov` sequences, which LLVM prefers on Apple cores to loading them, even inside loops. The fast path is a double-double `log2` (to about 2^-58.2) feeding a table-driven `exp2`, accurate enough for a rounding test at 2^-47; its latency chain was shortened by a three-level polynomial for `log2`, adding the last polynomial term to the sum by one Fast2Sum, reducing `t` with a shift at `2^-6` granularity, and, with hardware FMA, an exact two-product for `t` instead of splitting `log2|x|` through the integer unit.

`ln`'s latency is mostly its polynomial. The rounding test needs about 2^-49, far more than faithful rounding does, and with 128 table entries that takes degree 6: four operations after `z` (`z^2`, `z^4`, the `z^4` term, and `z q + offset`), partly overlapped. Regrouping crmath's polynomial to three levels, `(offset + c0 z) + z^2 (c1 + c2 z) + z^4 (c3 + c4 z + c5 z^2)`, made `ln` slower (15.2 ns, and 14.2 with the offset as one fused multiply-add), because the offset then joins the critical path: it comes through an integer-to-float conversion, a second table load and two operations, which the current grouping overlaps with the polynomial. A degree-3 polynomial would shorten the chain, but at 2^-49 it needs a table of about 2^14 entries.

## History

- **Bit-level rounding test.** At first the fast path's rounding test found the neighbouring `f32` values and their midpoints on every call, which took about 100 of the roughly 170 instructions in `exp2`. For results known to be normal `f32` values, it now checks the low 29 significand bits of the binary64 result against the midpoint pattern: one subtraction, a mask and a comparison (`f32_if_unambiguous_normal`). Throughput went from 11.5 to 3.7 ns for `exp2` and from 9.7 to 4.1 ns for `log2`. Outputs are unchanged: the all-input digests match, and MPFR agrees on all 2^32 inputs.

- **Estrin's scheme.** The fast-path polynomials now evaluate the even and odd halves and the powers of the reduced argument in parallel. That shortens the dependent chain from 8 operations to 5 in `exp2` and from 13 to 7 in `log2`. `exp2`'s polynomial now takes `z = 64x - k` directly, with coefficients scaled by exact powers of two, which removes a multiply from the chain, and the table value is scaled by `2^e` off the critical path. Latency went from 20.8 to 14.9 ns for `exp2` and from 24.3 to 18.2 ns for `log2`; throughput stayed within noise. Outputs are unchanged: the all-input digests match, and MPFR agrees on all 2^32 inputs.

- **Hardware FMA on AArch64.** The run-time functions now use the hardware's fused multiply-add (and, for `exp2`, `frintn` to round to an integer) through `core::arch` intrinsics in the one audited `unsafe` module, `common/hw.rs`. The `const` twins keep the portable path. Latency went from 15.2 to 13.6 ns for `exp2` and from 18.6 to 15.1 ns for `log2`, level with Apple's libm. Each path is verified on all 2^32 inputs against MPFR, and both reproduce the same digests.

- **Shorter dependent chains, smaller hot paths.** `exp2` reduces its argument in `f32` with a shift constant, so the table index comes from the sum's bits with no conversion, multiplication or `frintn`. The scaling by `2^e` goes into the table value's exponent field with an integer addition, and `y = s + (s z) r(z)` keeps the multiplication by `s` off the end of the chain. The rounding test for subnormal results moved to a cold function, which brings `exp2` under LLVM's inlining threshold. `log2` handles subnormal inputs on its cold path with the special values, so the fast path takes the exponent straight from the bits. Latency went from 13.6 to about 12.2 ns for `exp2`, from 15.2 to 13.5 for `exp2_const`, and from 15.1 to about 13.6 for `log2`. Outputs are unchanged: the all-input digests match on aarch64 at opt-level 3 and 0, with Cranelift and on wasm32, and MPFR agrees on all 2^32 inputs.

- **Binary64 reduction for moderate arguments.** The radian trigonometric functions first ran Payne–Hanek reduction, an integer product with 128 bits of `1/pi`, for every input. Below `2^16` they now use a Cody–Waite reduction in binary64 with `32/pi` split in three, and every reduction is exactly odd in `x`, so the sine and tangent no longer apply the sign through the integer unit after the fast path. Latency went from 26.2 to 17.2 ns for `sin`, from 23.2 to 17.5 for `cos`, and from 29.5 to 20.7 for `tan`, measured back to back. Outputs are unchanged: the all-input digests match on aarch64 at opt-level 3 and 0, with Cranelift and on wasm32, and MPFR agrees on all 2^32 inputs.

## Next

x86_64 has only the hardware square root so far (in `asin` and `acos`): baseline x86_64 lacks FMA, so a full hardware path there would apply only to builds with `+fma`, and it needs verifying on x86 hardware.

`atan2`'s latency: an anchor index taken from the exponents and leading significand bits of `u` and `v`, without the first division, would take that division off the chain, at the cost of a larger table or a second lookup.

`asinh`'s latency: for `|x| >= 1`, `ln(a + sqrt(1 + a^2))` with `ln`'s kernel needs no division, at the cost of a branch on `|x|`.

`f64::ln_1p`'s latency: the final TwoSum that renormalizes `z` after the remainder is joined could become a Fast2Sum, or be dropped where the remainder is far below `zh`, with a fresh error analysis for `z` near 0 away from `x = 0`.

`f64::log2`'s latency: about half of it comes before `z`, in the two dependent table loads and the products `R1 R2` and `m R` between them.

Not yet measured: x86_64, and CORE-MATH's C as a comparison.
