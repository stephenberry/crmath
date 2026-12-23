# Changelog

A result changes only to fix a bug; each such entry lists the inputs it affects.

## 1.0.0

First release. Correctly rounded `f32` and `f64` functions, each with a `const` twin:

- `exp`, `exp2`, `exp10`, `exp_m1`, `ln`, `log2`, `log10`, `ln_1p`
- `sin`, `cos`, `tan`, `sin_cos`, `sin_pi`, `cos_pi`, `tan_pi`
- `asin`, `acos`, `atan`, `atan2`, `asin_pi`, `acos_pi`, `atan_pi`, `atan2_pi`
- `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`
- `cbrt`, `hypot`, `pow`, `powi`
- `sqrt`, `mul_add` (fused multiply-add), for `no_std` and `const` code

Also `environment_is_default()`. How each function is verified is in the README.
