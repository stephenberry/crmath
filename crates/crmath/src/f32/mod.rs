//! Correctly rounded `f32` functions.
//!
//! Each function is named after the `std` method it replaces, so `x.exp2()`
//! becomes `crmath::f32::exp2(x)`. The module shares its name with the
//! primitive type, so import it under an alias if that reads better:
//!
//! ```
//! use crmath::f32 as cr;
//! assert_eq!(cr::log2(8.0), 3.0);
//! ```
//!
//! Every function has a `const` twin with a `_const` suffix, such as
//! [`exp2_const`], which returns the same result for every input. The plain
//! function may use hardware instructions where the target has them (fused
//! multiply-add and square root on AArch64, the square root on x86, x86-64
//! and WebAssembly with `simd128`, and for `mul_add` the fused multiply-add on
//! x86 and x86-64 built with the `fma` target feature), which a `const fn`
//! cannot; the
//! twin uses only binary64 and integer arithmetic and runs anywhere, including in a
//! `const` context.
//!
//! ```
//! const ROOT2: f32 = crmath::f32::exp2_const(0.5);
//! assert_eq!(ROOT2, crmath::f32::exp2(core::hint::black_box(0.5)));
//! ```

mod atan2;
mod cbrt;
mod exp;
mod hyperbolic;
mod hypot;
mod inv_hyperbolic;
mod inv_trig;
mod log;
mod mul_add;
mod pow;
mod powi;
mod sqrt;
mod tables;
mod trig;

pub use atan2::{atan2, atan2_const, atan2_pi, atan2_pi_const};
pub use cbrt::{cbrt, cbrt_const};
pub use exp::{exp, exp_const, exp_m1, exp_m1_const, exp2, exp2_const, exp10, exp10_const};
pub use hyperbolic::{cosh, cosh_const, sinh, sinh_const, tanh, tanh_const};
pub use hypot::{hypot, hypot_const};
pub use inv_hyperbolic::{acosh, acosh_const, asinh, asinh_const, atanh, atanh_const};
pub use inv_trig::{
    acos, acos_const, acos_pi, acos_pi_const, asin, asin_const, asin_pi, asin_pi_const, atan,
    atan_const, atan_pi, atan_pi_const,
};
pub use log::{ln, ln_1p, ln_1p_const, ln_const, log2, log2_const, log10, log10_const};
pub use mul_add::{mul_add, mul_add_const};
pub use pow::{pow, pow_const};
pub use powi::{powi, powi_const};
pub use sqrt::{sqrt, sqrt_const};
pub use trig::{
    cos, cos_const, cos_pi, cos_pi_const, sin, sin_const, sin_cos, sin_cos_const, sin_pi,
    sin_pi_const, tan, tan_const, tan_pi, tan_pi_const,
};
