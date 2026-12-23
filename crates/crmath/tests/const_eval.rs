//! The `const` evaluator and compiled code give the same bits.
//!
//! Each `_const` function is evaluated at compile time on a sample of inputs
//! spread over the whole bit space, and the run-time function (which may take
//! a hardware path) at run time behind `black_box`, so the two results cannot
//! come from the same evaluation. (Evaluating all 2^32 inputs
//! in `const` would take far too long; the exhaustive comparison is the digest
//! run.)

#![allow(clippy::arithmetic_side_effects, reason = "test code")]

use core::hint::black_box;

const SAMPLES: usize = 8192;

/// Sample `i` of the input bit space: a prime stride, so every exponent and
/// sign appears, plus the low and high ends where special cases live.
const fn input(i: usize) -> f32 {
    let bits = (i as u64 * 524_309) as u32;
    f32::from_bits(bits ^ (i as u32 & 0xff))
}

const fn table(f: fn_ptr::Unary) -> [u32; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        out[i] = fn_ptr::call(f, input(i)).to_bits();
        i += 1;
    }
    out
}

/// Function pointers cannot be called in `const`, so the sample table selects
/// the function by name instead.
mod fn_ptr {
    #[derive(Clone, Copy)]
    pub enum Unary {
        Exp2,
        Exp,
        Exp10,
        ExpM1,
        Log2,
        Ln,
        Log10,
        Ln1p,
        Cbrt,
        Sqrt,
        Sin,
        Cos,
        Tan,
        SinPi,
        CosPi,
        TanPi,
        SinCos0,
        SinCos1,
        Asin,
        Acos,
        Atan,
        AsinPi,
        AcosPi,
        AtanPi,
        Sinh,
        Cosh,
        Tanh,
        Asinh,
        Acosh,
        Atanh,
    }

    pub const fn call(f: Unary, x: f32) -> f32 {
        match f {
            Unary::Exp2 => crmath::f32::exp2_const(x),
            Unary::Exp => crmath::f32::exp_const(x),
            Unary::Exp10 => crmath::f32::exp10_const(x),
            Unary::ExpM1 => crmath::f32::exp_m1_const(x),
            Unary::Log2 => crmath::f32::log2_const(x),
            Unary::Ln => crmath::f32::ln_const(x),
            Unary::Log10 => crmath::f32::log10_const(x),
            Unary::Ln1p => crmath::f32::ln_1p_const(x),
            Unary::Cbrt => crmath::f32::cbrt_const(x),
            Unary::Sqrt => crmath::f32::sqrt_const(x),
            Unary::Sin => crmath::f32::sin_const(x),
            Unary::Cos => crmath::f32::cos_const(x),
            Unary::Tan => crmath::f32::tan_const(x),
            Unary::SinPi => crmath::f32::sin_pi_const(x),
            Unary::CosPi => crmath::f32::cos_pi_const(x),
            Unary::TanPi => crmath::f32::tan_pi_const(x),
            Unary::SinCos0 => crmath::f32::sin_cos_const(x).0,
            Unary::SinCos1 => crmath::f32::sin_cos_const(x).1,
            Unary::Asin => crmath::f32::asin_const(x),
            Unary::Acos => crmath::f32::acos_const(x),
            Unary::Atan => crmath::f32::atan_const(x),
            Unary::AsinPi => crmath::f32::asin_pi_const(x),
            Unary::AcosPi => crmath::f32::acos_pi_const(x),
            Unary::AtanPi => crmath::f32::atan_pi_const(x),
            Unary::Sinh => crmath::f32::sinh_const(x),
            Unary::Cosh => crmath::f32::cosh_const(x),
            Unary::Tanh => crmath::f32::tanh_const(x),
            Unary::Asinh => crmath::f32::asinh_const(x),
            Unary::Acosh => crmath::f32::acosh_const(x),
            Unary::Atanh => crmath::f32::atanh_const(x),
        }
    }

    #[derive(Clone, Copy)]
    pub enum Binary {
        Atan2,
        Atan2Pi,
        Hypot,
    }

    pub const fn call2(f: Binary, y: f32, x: f32) -> f32 {
        match f {
            Binary::Atan2 => crmath::f32::atan2_const(y, x),
            Binary::Atan2Pi => crmath::f32::atan2_pi_const(y, x),
            Binary::Hypot => crmath::f32::hypot_const(y, x),
        }
    }
}

/// Sample pair `i` of the two-argument functions, as `(y, x)`: `y` is
/// [`input`]`(i)`, and `x` is spread over the whole bit space too, but every
/// other `x` takes an exponent field within 2 of `y`'s, so the ratio is near 1
/// and the accurate paths are reached more often than by chance.
const fn input_pair(i: usize) -> (f32, f32) {
    let y = input(i);
    let xb = (i as u64 * 786_433 + 0x3f80_0000) as u32;
    let xb = if i.is_multiple_of(2) {
        xb
    } else {
        let ey = (y.to_bits() >> 23) & 0xff;
        let ex = ey.saturating_add((i as u32 >> 1) % 5).saturating_sub(2);
        let ex = if ex > 254 { 254 } else { ex };
        (xb & 0x807f_ffff) | (ex << 23)
    };
    (y, f32::from_bits(xb))
}

const fn table2(f: fn_ptr::Binary) -> [u32; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (y, x) = input_pair(i);
        out[i] = fn_ptr::call2(f, y, x).to_bits();
        i += 1;
    }
    out
}

/// Sample pair `i` of `powi`, as `(x, n)`, in four kinds: every `x` with a
/// small `n`, for the binary64 path; `x` within `2^-7` of 1 with `|n|` from 33
/// to 4095, and `x` within `2^-15` of 1 with `|n|` from `2^17` to `2^25`, for
/// the double-double path, mostly within range; and every `x` with any `n`,
/// mostly overflowing or underflowing.
const fn input_powi(i: usize) -> (f32, i32) {
    let x = input(i);
    let h = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32;
    match i % 4 {
        0 => (x, (h % 65) as i32 - 32),
        1 => {
            let near_one = if h & 1 == 0 { 0x3f7f_0000 } else { 0x3f80_0000 };
            let n = 33 + ((h >> 1) % 4063) as i32;
            let n = if h & 0x8000 == 0 { n } else { -n };
            (f32::from_bits(near_one | (x.to_bits() & 0xffff)), n)
        }
        2 => {
            let xb = 0x3f80_0000 + (h & 0x1ff) - 0x100;
            (f32::from_bits(xb), (h as i32) >> (6 + (h >> 9) % 9))
        }
        _ => (x, h as i32),
    }
}

const fn table_powi() -> [u32; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (x, n) = input_powi(i);
        out[i] = crmath::f32::powi_const(x, n).to_bits();
        i += 1;
    }
    out
}

/// Sample pair `i` of `pow`, as `(x, y)`, in four kinds: both spread over
/// the whole bit space; every `x` with `y` in `[-4, 4)`; `x` within `2^-8` of
/// 1 with `|y|` up to `2^13`; and small integers `x` with `y = ±n/2^f`, `n` up
/// to 40 and `f` up to 3, where exact and halfway results lie.
const fn input_pow(i: usize) -> (f32, f32) {
    let x = input(i);
    let h = ((i as u64).wrapping_mul(0xd1b5_4a32_d192_ed03) >> 32) as u32;
    match i % 4 {
        0 => (x, f32::from_bits(h)),
        1 => (x, (h as i32 as f32) * (1.0 / 536_870_912.0)),
        2 => {
            let near = (x.to_bits() & 0x8000_ffff) | 0x3f80_0000;
            let near = if h & 1 == 0 { near } else { near ^ 0x00ff_0000 };
            (f32::from_bits(near), (h as i32 >> 18) as f32 * 0.5)
        }
        _ => {
            let m = (h % 4095 + 1) as f32;
            let n = ((h >> 12) % 81) as f32 - 40.0;
            let scale = [1.0, 0.5, 0.25, 0.125][((h >> 20) % 4) as usize];
            let m = if h & 0x0100_0000 == 0 { m } else { -m };
            (m, n * scale)
        }
    }
}

const fn table_pow() -> [u32; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (x, y) = input_pow(i);
        out[i] = crmath::f32::pow_const(x, y).to_bits();
        i += 1;
    }
    out
}

/// Sample `i` of the `f64` input bit space, like [`input`]: a prime stride,
/// with every fourth sample instead near 1, where the logarithms' results are
/// tiny, and every fourth near an exponent's integer and table boundaries.
const fn input_f64(i: usize) -> f64 {
    let bits = (i as u64).wrapping_mul(0x0008_0000_0000_0d01) ^ (i as u64 & 0xfff);
    match i % 4 {
        1 => f64::from_bits(0x3ff0_0000_0000_0000 - (1 << 40) + (bits >> 23)),
        2 => {
            let e = ((bits >> 52) % 2100) as f64 - 1076.0;
            e + (bits & 0xff) as f64 * (1.0 / 4096.0)
                + f64::from_bits(bits >> 12 | 0x3c00_0000_0000_0000)
        }
        _ => f64::from_bits(bits),
    }
}

/// The `f64` functions, selected by name as for [`fn_ptr::Unary`].
#[derive(Clone, Copy)]
enum UnaryF64 {
    Exp2,
    Exp,
    Exp10,
    ExpM1,
    Log2,
    Ln,
    Log10,
    Ln1p,
    Cbrt,
    Sqrt,
    Sin,
    Cos,
    SinCos0,
    SinCos1,
    Tan,
    SinPi,
    CosPi,
    TanPi,
    Atan,
    AtanPi,
    Asin,
    Acos,
    AsinPi,
    AcosPi,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
}

/// `x ln 2` or `x log10(2)`, so that [`input_f64`]'s samples land near the
/// integers and table boundaries of `log2` of the result, as for `exp2`. The
/// product rounds the same way at compile time and at run time; a NaN is
/// passed on as it is, since arithmetic may change its payload differently.
const fn scaled(x: f64, c: f64) -> f64 {
    if x.is_nan() { x } else { x * c }
}

const fn exp_scaled(x: f64) -> f64 {
    crmath::f64::exp_const(scaled(x, core::f64::consts::LN_2))
}

const fn exp10_scaled(x: f64) -> f64 {
    crmath::f64::exp10_const(scaled(x, core::f64::consts::LOG10_2))
}

const fn exp_m1_scaled(x: f64) -> f64 {
    crmath::f64::exp_m1_const(scaled(x, core::f64::consts::LN_2))
}

/// `x - 1`, so that [`input_f64`]'s samples near 1 land near 0, where
/// `ln_1p` works hardest, and its tiny ones near -1; a NaN is passed on as
/// in [`scaled`].
const fn shifted(x: f64) -> f64 {
    if x.is_nan() { x } else { x - 1.0 }
}

const fn ln_1p_shifted(x: f64) -> f64 {
    crmath::f64::ln_1p_const(shifted(x))
}

/// `x` folded into `[-1, 1]` for `asin`, `acos` and their `pi` forms: a finite `x` beyond it
/// keeps its sign and significand, with an exponent from -4 to -1 picked by
/// the low bits of its own, so that most of [`input_f64`]'s samples land in
/// the domain; NaN and `|x| <= 1` are passed on.
const fn folded(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    if x.is_nan() || exp < 0x3ff || bits & !(1 << 63) == 0x3ff0_0000_0000_0000 {
        x
    } else {
        f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | ((0x3fe - (exp & 3)) << 52))
    }
}

fn asin_folded_runtime(x: f64) -> f64 {
    crmath::f64::asin(folded(x))
}

fn acos_folded_runtime(x: f64) -> f64 {
    crmath::f64::acos(folded(x))
}

fn asin_pi_folded_runtime(x: f64) -> f64 {
    crmath::f64::asin_pi(folded(x))
}

fn acos_pi_folded_runtime(x: f64) -> f64 {
    crmath::f64::acos_pi(folded(x))
}

fn sinh_scaled_runtime(x: f64) -> f64 {
    crmath::f64::sinh(scaled(x, core::f64::consts::LN_2))
}

fn cosh_scaled_runtime(x: f64) -> f64 {
    crmath::f64::cosh(scaled(x, core::f64::consts::LN_2))
}

fn tanh_scaled_runtime(x: f64) -> f64 {
    crmath::f64::tanh(scaled(x, core::f64::consts::LN_2))
}

/// `|x|` for `x` below 1 in magnitude reflected to `2 - |x|`, exactly, and
/// `|x|` otherwise: `acosh`'s domain, with [`input_f64`]'s samples just
/// below 1 landing just above it.
const fn reflected(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 { 2.0 - a } else { a }
}

fn acosh_reflected_runtime(x: f64) -> f64 {
    crmath::f64::acosh(reflected(x))
}

fn atanh_folded_runtime(x: f64) -> f64 {
    crmath::f64::atanh(folded(x))
}

fn exp_m1_scaled_runtime(x: f64) -> f64 {
    crmath::f64::exp_m1(scaled(x, core::f64::consts::LN_2))
}

fn ln_1p_shifted_runtime(x: f64) -> f64 {
    crmath::f64::ln_1p(shifted(x))
}

fn exp_scaled_runtime(x: f64) -> f64 {
    crmath::f64::exp(scaled(x, core::f64::consts::LN_2))
}

fn exp10_scaled_runtime(x: f64) -> f64 {
    crmath::f64::exp10(scaled(x, core::f64::consts::LOG10_2))
}

const fn call_f64(f: UnaryF64, x: f64) -> f64 {
    match f {
        UnaryF64::Exp2 => crmath::f64::exp2_const(x),
        UnaryF64::Exp => exp_scaled(x),
        UnaryF64::Exp10 => exp10_scaled(x),
        UnaryF64::ExpM1 => exp_m1_scaled(x),
        UnaryF64::Log2 => crmath::f64::log2_const(x),
        UnaryF64::Ln => crmath::f64::ln_const(x),
        UnaryF64::Log10 => crmath::f64::log10_const(x),
        UnaryF64::Ln1p => ln_1p_shifted(x),
        UnaryF64::Cbrt => crmath::f64::cbrt_const(x),
        UnaryF64::Sqrt => crmath::f64::sqrt_const(x),
        UnaryF64::Sin => crmath::f64::sin_const(x),
        UnaryF64::Cos => crmath::f64::cos_const(x),
        UnaryF64::SinCos0 => crmath::f64::sin_cos_const(x).0,
        UnaryF64::SinCos1 => crmath::f64::sin_cos_const(x).1,
        UnaryF64::Tan => crmath::f64::tan_const(x),
        UnaryF64::SinPi => crmath::f64::sin_pi_const(x),
        UnaryF64::CosPi => crmath::f64::cos_pi_const(x),
        UnaryF64::TanPi => crmath::f64::tan_pi_const(x),
        UnaryF64::Atan => crmath::f64::atan_const(x),
        UnaryF64::AtanPi => crmath::f64::atan_pi_const(x),
        UnaryF64::Asin => crmath::f64::asin_const(folded(x)),
        UnaryF64::Acos => crmath::f64::acos_const(folded(x)),
        UnaryF64::AsinPi => crmath::f64::asin_pi_const(folded(x)),
        UnaryF64::AcosPi => crmath::f64::acos_pi_const(folded(x)),
        UnaryF64::Sinh => crmath::f64::sinh_const(scaled(x, core::f64::consts::LN_2)),
        UnaryF64::Cosh => crmath::f64::cosh_const(scaled(x, core::f64::consts::LN_2)),
        UnaryF64::Tanh => crmath::f64::tanh_const(scaled(x, core::f64::consts::LN_2)),
        UnaryF64::Asinh => crmath::f64::asinh_const(x),
        UnaryF64::Acosh => crmath::f64::acosh_const(reflected(x)),
        UnaryF64::Atanh => crmath::f64::atanh_const(folded(x)),
    }
}

const fn table_f64(f: UnaryF64) -> [u64; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        out[i] = call_f64(f, input_f64(i)).to_bits();
        i += 1;
    }
    out
}

/// Sample pair `i` of the two-argument `f64` functions, as `(y, x)`: `y` is
/// [`input_f64`]`(i)`, and `x` is spread over the whole bit space too, but
/// half the `x` take an exponent field within 2 of `y`'s, so the ratio is
/// near 1 and the accurate paths are reached more often than by chance, and
/// a quarter one 950 to 1079 away, so the ratio is tiny or huge, its results
/// subnormal or rounded to a constant.
const fn input_pair_f64(i: usize) -> (f64, f64) {
    let y = input_f64(i);
    let xb = (i as u64).wrapping_mul(0x0004_0000_0000_1a03) ^ 0x3ff0_0000_0000_0000;
    let ey = (y.to_bits() >> 52) & 0x7ff;
    let ex = match i % 4 {
        0 => return (y, f64::from_bits(xb)),
        2 => {
            let gap = 950 + (i as u64 >> 2) % 130;
            if (i >> 3).is_multiple_of(2) {
                ey.saturating_add(gap)
            } else {
                ey.saturating_sub(gap)
            }
        }
        _ => (ey + (i as u64 >> 1) % 5).saturating_sub(2),
    };
    let ex = if ex > 2046 { 2046 } else { ex };
    (y, f64::from_bits((xb & 0x800f_ffff_ffff_ffff) | (ex << 52)))
}

/// The two-argument `f64` functions with a `const` twin.
#[derive(Clone, Copy)]
enum BinaryF64 {
    Atan2,
    Atan2Pi,
    Hypot,
}

/// The `const` twin of `f` at the sample pairs.
const fn table2_f64(f: BinaryF64) -> [u64; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (y, x) = input_pair_f64(i);
        out[i] = match f {
            BinaryF64::Atan2 => crmath::f64::atan2_const(y, x),
            BinaryF64::Atan2Pi => crmath::f64::atan2_pi_const(y, x),
            BinaryF64::Hypot => crmath::f64::hypot_const(y, x),
        }
        .to_bits();
        i += 1;
    }
    out
}

/// Sample pair `i` of `f64` `pow`, as `(x, y)`, in four kinds: both spread
/// over the whole bit space; every `x` with `y` in `[-4, 4)`; `x` within
/// `2^-12` of 1 with `|y|` up to `2^20`; and small integers `x` with
/// `y = ±n/2^f`, `n` up to 64 and `f` up to 5, where exact and halfway results
/// lie.
const fn input_pow_f64(i: usize) -> (f64, f64) {
    let x = input_f64(i);
    let h = (i as u64).wrapping_mul(0xd1b5_4a32_d192_ed03);
    match i % 4 {
        0 => (x, f64::from_bits(h)),
        1 => (x, (h as i64 as f64) * (1.0 / 2_305_843_009_213_693_952.0)),
        2 => {
            let near = (x.to_bits() & 0x8000_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000;
            let near = if h & 1 == 0 {
                near
            } else {
                near ^ 0x001f_0000_0000_0000
            };
            (f64::from_bits(near), (h as i64 >> 43) as f64)
        }
        _ => {
            let m = (h % 4095 + 1) as f64;
            let n = ((h >> 12) % 129) as f64 - 64.0;
            let scale = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.031_25][((h >> 20) % 6) as usize];
            let m = if h & (1 << 40) == 0 { m } else { -m };
            (m, n * scale)
        }
    }
}

/// Sample pair `i` of `f64` `powi`, as `(x, n)`, in four kinds: small `n`;
/// `x` within `2^-12` of 1 with `|n|` from 33 to 2^20; `x` within `2^-40` of
/// 1 with `|n|` up to `2^31`; and every `x` with any `n`, mostly overflowing
/// or underflowing.
const fn input_powi_f64(i: usize) -> (f64, i32) {
    let x = input_f64(i);
    let h = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32;
    match i % 4 {
        0 => (x, (h % 65) as i32 - 32),
        1 => {
            let near = (x.to_bits() & 0x8000_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000;
            let n = 33 + ((h >> 1) % (1 << 20)) as i32;
            let n = if h & 1 == 0 { n } else { -n };
            (f64::from_bits(near), n)
        }
        2 => {
            let xb = 0x3ff0_0000_0000_0000 + (x.to_bits() & 0xfff) - 0x800;
            (f64::from_bits(xb), h as i32)
        }
        _ => (x, h as i32),
    }
}

const fn table_powi_f64() -> [u64; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (x, n) = input_powi_f64(i);
        out[i] = crmath::f64::powi_const(x, n).to_bits();
        i += 1;
    }
    out
}

const fn table_pow_f64() -> [u64; SAMPLES] {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (x, y) = input_pow_f64(i);
        out[i] = crmath::f64::pow_const(x, y).to_bits();
        i += 1;
    }
    out
}

// Statics are evaluated at compile time, by the same evaluator as `const`.
static ATAN2_F64: [u64; SAMPLES] = table2_f64(BinaryF64::Atan2);
static ATAN2_PI_F64: [u64; SAMPLES] = table2_f64(BinaryF64::Atan2Pi);
static HYPOT_F64: [u64; SAMPLES] = table2_f64(BinaryF64::Hypot);
static POW_F64: [u64; SAMPLES] = table_pow_f64();
static POWI_F64: [u64; SAMPLES] = table_powi_f64();
static EXP2_F64: [u64; SAMPLES] = table_f64(UnaryF64::Exp2);
static EXP_F64: [u64; SAMPLES] = table_f64(UnaryF64::Exp);
static EXP10_F64: [u64; SAMPLES] = table_f64(UnaryF64::Exp10);
static LOG2_F64: [u64; SAMPLES] = table_f64(UnaryF64::Log2);
static LN_F64: [u64; SAMPLES] = table_f64(UnaryF64::Ln);
static LOG10_F64: [u64; SAMPLES] = table_f64(UnaryF64::Log10);
static EXP_M1_F64: [u64; SAMPLES] = table_f64(UnaryF64::ExpM1);
static LN_1P_F64: [u64; SAMPLES] = table_f64(UnaryF64::Ln1p);
static CBRT_F64: [u64; SAMPLES] = table_f64(UnaryF64::Cbrt);
static SQRT_F64: [u64; SAMPLES] = table_f64(UnaryF64::Sqrt);
static SIN_F64: [u64; SAMPLES] = table_f64(UnaryF64::Sin);
static COS_F64: [u64; SAMPLES] = table_f64(UnaryF64::Cos);
static SIN_COS_0_F64: [u64; SAMPLES] = table_f64(UnaryF64::SinCos0);
static SIN_COS_1_F64: [u64; SAMPLES] = table_f64(UnaryF64::SinCos1);
static TAN_F64: [u64; SAMPLES] = table_f64(UnaryF64::Tan);
static SIN_PI_F64: [u64; SAMPLES] = table_f64(UnaryF64::SinPi);
static COS_PI_F64: [u64; SAMPLES] = table_f64(UnaryF64::CosPi);
static TAN_PI_F64: [u64; SAMPLES] = table_f64(UnaryF64::TanPi);
static ATAN_F64: [u64; SAMPLES] = table_f64(UnaryF64::Atan);
static ATAN_PI_F64: [u64; SAMPLES] = table_f64(UnaryF64::AtanPi);
static ASIN_F64: [u64; SAMPLES] = table_f64(UnaryF64::Asin);
static ACOS_F64: [u64; SAMPLES] = table_f64(UnaryF64::Acos);
static ASIN_PI_F64: [u64; SAMPLES] = table_f64(UnaryF64::AsinPi);
static ACOS_PI_F64: [u64; SAMPLES] = table_f64(UnaryF64::AcosPi);
static SINH_F64: [u64; SAMPLES] = table_f64(UnaryF64::Sinh);
static COSH_F64: [u64; SAMPLES] = table_f64(UnaryF64::Cosh);
static TANH_F64: [u64; SAMPLES] = table_f64(UnaryF64::Tanh);
static ASINH_F64: [u64; SAMPLES] = table_f64(UnaryF64::Asinh);
static ACOSH_F64: [u64; SAMPLES] = table_f64(UnaryF64::Acosh);
static ATANH_F64: [u64; SAMPLES] = table_f64(UnaryF64::Atanh);
static EXP2: [u32; SAMPLES] = table(fn_ptr::Unary::Exp2);
static EXP: [u32; SAMPLES] = table(fn_ptr::Unary::Exp);
static EXP10: [u32; SAMPLES] = table(fn_ptr::Unary::Exp10);
static LOG2: [u32; SAMPLES] = table(fn_ptr::Unary::Log2);
static LN: [u32; SAMPLES] = table(fn_ptr::Unary::Ln);
static LOG10: [u32; SAMPLES] = table(fn_ptr::Unary::Log10);
static EXP_M1: [u32; SAMPLES] = table(fn_ptr::Unary::ExpM1);
static LN_1P: [u32; SAMPLES] = table(fn_ptr::Unary::Ln1p);
static CBRT: [u32; SAMPLES] = table(fn_ptr::Unary::Cbrt);
static SQRT: [u32; SAMPLES] = table(fn_ptr::Unary::Sqrt);
static SIN: [u32; SAMPLES] = table(fn_ptr::Unary::Sin);
static COS: [u32; SAMPLES] = table(fn_ptr::Unary::Cos);
static TAN: [u32; SAMPLES] = table(fn_ptr::Unary::Tan);
static SIN_PI: [u32; SAMPLES] = table(fn_ptr::Unary::SinPi);
static COS_PI: [u32; SAMPLES] = table(fn_ptr::Unary::CosPi);
static TAN_PI: [u32; SAMPLES] = table(fn_ptr::Unary::TanPi);
static SIN_COS_0: [u32; SAMPLES] = table(fn_ptr::Unary::SinCos0);
static SIN_COS_1: [u32; SAMPLES] = table(fn_ptr::Unary::SinCos1);
static ASIN: [u32; SAMPLES] = table(fn_ptr::Unary::Asin);
static ACOS: [u32; SAMPLES] = table(fn_ptr::Unary::Acos);
static ATAN: [u32; SAMPLES] = table(fn_ptr::Unary::Atan);
static ASIN_PI: [u32; SAMPLES] = table(fn_ptr::Unary::AsinPi);
static ACOS_PI: [u32; SAMPLES] = table(fn_ptr::Unary::AcosPi);
static ATAN_PI: [u32; SAMPLES] = table(fn_ptr::Unary::AtanPi);
static SINH: [u32; SAMPLES] = table(fn_ptr::Unary::Sinh);
static COSH: [u32; SAMPLES] = table(fn_ptr::Unary::Cosh);
static TANH: [u32; SAMPLES] = table(fn_ptr::Unary::Tanh);
static ASINH: [u32; SAMPLES] = table(fn_ptr::Unary::Asinh);
static ACOSH: [u32; SAMPLES] = table(fn_ptr::Unary::Acosh);
static ATANH: [u32; SAMPLES] = table(fn_ptr::Unary::Atanh);
static ATAN2: [u32; SAMPLES] = table2(fn_ptr::Binary::Atan2);
static ATAN2_PI: [u32; SAMPLES] = table2(fn_ptr::Binary::Atan2Pi);
static HYPOT: [u32; SAMPLES] = table2(fn_ptr::Binary::Hypot);
static POWI: [u32; SAMPLES] = table_powi();
static POW: [u32; SAMPLES] = table_pow();

fn check(name: &str, consts: &[u32; SAMPLES], f: fn(f32) -> f32) {
    // Under Miri, which also randomizes the payload of any NaN produced by
    // arithmetic, every 16th sample keeps the run short.
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in consts.iter().enumerate().step_by(step) {
        let x = black_box(input(i));
        let got = black_box(f)(x).to_bits();
        assert_eq!(
            got, want,
            "{name}({x:e}): run time 0x{got:08x}, const 0x{want:08x}"
        );
    }
}

fn check_f64(name: &str, consts: &[u64; SAMPLES], f: fn(f64) -> f64) {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in consts.iter().enumerate().step_by(step) {
        let x = black_box(input_f64(i));
        let got = black_box(f)(x).to_bits();
        assert_eq!(
            got, want,
            "{name}({x:e}): run time 0x{got:016x}, const 0x{want:016x}"
        );
    }
}

#[test]
fn f64_exp2_const_matches_runtime() {
    check_f64("f64::exp2", &EXP2_F64, crmath::f64::exp2);
}

#[test]
fn f64_exp_const_matches_runtime() {
    check_f64("f64::exp", &EXP_F64, exp_scaled_runtime);
}

#[test]
fn f64_exp10_const_matches_runtime() {
    check_f64("f64::exp10", &EXP10_F64, exp10_scaled_runtime);
}

#[test]
fn f64_exp_m1_const_matches_runtime() {
    check_f64("f64::exp_m1", &EXP_M1_F64, exp_m1_scaled_runtime);
}

#[test]
fn f64_ln_1p_const_matches_runtime() {
    check_f64("f64::ln_1p", &LN_1P_F64, ln_1p_shifted_runtime);
}

#[test]
fn f64_cbrt_const_matches_runtime() {
    check_f64("f64::cbrt", &CBRT_F64, crmath::f64::cbrt);
}

#[test]
fn f64_sqrt_const_matches_runtime() {
    check_f64("f64::sqrt", &SQRT_F64, crmath::f64::sqrt);
}

#[test]
fn f64_sin_const_matches_runtime() {
    check_f64("f64::sin", &SIN_F64, crmath::f64::sin);
}

#[test]
fn f64_cos_const_matches_runtime() {
    check_f64("f64::cos", &COS_F64, crmath::f64::cos);
}

#[test]
fn f64_sin_cos_const_matches_runtime() {
    check_f64("f64::sin_cos.0", &SIN_COS_0_F64, |x| {
        crmath::f64::sin_cos(x).0
    });
    check_f64("f64::sin_cos.1", &SIN_COS_1_F64, |x| {
        crmath::f64::sin_cos(x).1
    });
}

#[test]
fn f64_tan_const_matches_runtime() {
    check_f64("f64::tan", &TAN_F64, crmath::f64::tan);
}

#[test]
fn f64_sin_pi_const_matches_runtime() {
    check_f64("f64::sin_pi", &SIN_PI_F64, crmath::f64::sin_pi);
}

#[test]
fn f64_cos_pi_const_matches_runtime() {
    check_f64("f64::cos_pi", &COS_PI_F64, crmath::f64::cos_pi);
}

#[test]
fn f64_tan_pi_const_matches_runtime() {
    check_f64("f64::tan_pi", &TAN_PI_F64, crmath::f64::tan_pi);
}

#[test]
fn f64_atan_const_matches_runtime() {
    check_f64("f64::atan", &ATAN_F64, crmath::f64::atan);
}

#[test]
fn f64_atan_pi_const_matches_runtime() {
    check_f64("f64::atan_pi", &ATAN_PI_F64, crmath::f64::atan_pi);
}

#[test]
fn f64_asin_const_matches_runtime() {
    check_f64("f64::asin", &ASIN_F64, asin_folded_runtime);
}

#[test]
fn f64_acos_const_matches_runtime() {
    check_f64("f64::acos", &ACOS_F64, acos_folded_runtime);
}

#[test]
fn f64_sinh_const_matches_runtime() {
    check_f64("f64::sinh", &SINH_F64, sinh_scaled_runtime);
}

#[test]
fn f64_cosh_const_matches_runtime() {
    check_f64("f64::cosh", &COSH_F64, cosh_scaled_runtime);
}

#[test]
fn f64_tanh_const_matches_runtime() {
    check_f64("f64::tanh", &TANH_F64, tanh_scaled_runtime);
}

#[test]
fn f64_asinh_const_matches_runtime() {
    check_f64("f64::asinh", &ASINH_F64, crmath::f64::asinh);
}

#[test]
fn f64_acosh_const_matches_runtime() {
    check_f64("f64::acosh", &ACOSH_F64, acosh_reflected_runtime);
}

#[test]
fn f64_atanh_const_matches_runtime() {
    check_f64("f64::atanh", &ATANH_F64, atanh_folded_runtime);
}

#[test]
fn f64_asin_pi_const_matches_runtime() {
    check_f64("f64::asin_pi", &ASIN_PI_F64, asin_pi_folded_runtime);
}

#[test]
fn f64_acos_pi_const_matches_runtime() {
    check_f64("f64::acos_pi", &ACOS_PI_F64, acos_pi_folded_runtime);
}

#[test]
fn f64_log2_const_matches_runtime() {
    check_f64("f64::log2", &LOG2_F64, crmath::f64::log2);
}

#[test]
fn f64_ln_const_matches_runtime() {
    check_f64("f64::ln", &LN_F64, crmath::f64::ln);
}

#[test]
fn f64_log10_const_matches_runtime() {
    check_f64("f64::log10", &LOG10_F64, crmath::f64::log10);
}

fn check2_f64(name: &str, consts: &[u64; SAMPLES], f: fn(f64, f64) -> f64) {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in consts.iter().enumerate().step_by(step) {
        let (y, x) = black_box(input_pair_f64(i));
        let got = black_box(f)(y, x).to_bits();
        assert_eq!(
            got, want,
            "{name}({y:e}, {x:e}): run time 0x{got:016x}, const 0x{want:016x}"
        );
    }
}

#[test]
fn f64_atan2_const_matches_runtime() {
    check2_f64("f64::atan2", &ATAN2_F64, crmath::f64::atan2);
}

#[test]
fn f64_atan2_pi_const_matches_runtime() {
    check2_f64("f64::atan2_pi", &ATAN2_PI_F64, crmath::f64::atan2_pi);
}

#[test]
fn f64_hypot_const_matches_runtime() {
    check2_f64("f64::hypot", &HYPOT_F64, crmath::f64::hypot);
}

#[test]
fn f64_powi_const_matches_runtime() {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in POWI_F64.iter().enumerate().step_by(step) {
        let (x, n) = black_box(input_powi_f64(i));
        let got = black_box(crmath::f64::powi)(x, n).to_bits();
        assert_eq!(
            got, want,
            "f64::powi({x:e}, {n}): run time 0x{got:016x}, const 0x{want:016x}"
        );
    }
}

#[test]
fn f64_pow_const_matches_runtime() {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in POW_F64.iter().enumerate().step_by(step) {
        let (x, y) = black_box(input_pow_f64(i));
        let got = black_box(crmath::f64::pow)(x, y).to_bits();
        assert_eq!(
            got, want,
            "f64::pow({x:e}, {y:e}): run time 0x{got:016x}, const 0x{want:016x}"
        );
    }
}

fn check2(name: &str, consts: &[u32; SAMPLES], f: fn(f32, f32) -> f32) {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in consts.iter().enumerate().step_by(step) {
        let (y, x) = black_box(input_pair(i));
        let got = black_box(f)(y, x).to_bits();
        assert_eq!(
            got, want,
            "{name}({y:e}, {x:e}): run time 0x{got:08x}, const 0x{want:08x}"
        );
    }
}

#[test]
fn exp2_const_matches_runtime() {
    check("exp2", &EXP2, crmath::f32::exp2);
}

#[test]
fn exp_const_matches_runtime() {
    check("exp", &EXP, crmath::f32::exp);
}

#[test]
fn exp10_const_matches_runtime() {
    check("exp10", &EXP10, crmath::f32::exp10);
}

#[test]
fn log2_const_matches_runtime() {
    check("log2", &LOG2, crmath::f32::log2);
}

#[test]
fn ln_const_matches_runtime() {
    check("ln", &LN, crmath::f32::ln);
}

#[test]
fn log10_const_matches_runtime() {
    check("log10", &LOG10, crmath::f32::log10);
}

#[test]
fn exp_m1_const_matches_runtime() {
    check("exp_m1", &EXP_M1, crmath::f32::exp_m1);
}

#[test]
fn ln_1p_const_matches_runtime() {
    check("ln_1p", &LN_1P, crmath::f32::ln_1p);
}

#[test]
fn cbrt_const_matches_runtime() {
    check("cbrt", &CBRT, crmath::f32::cbrt);
}

#[test]
fn sqrt_const_matches_runtime() {
    check("sqrt", &SQRT, crmath::f32::sqrt);
}

#[test]
fn sin_const_matches_runtime() {
    check("sin", &SIN, crmath::f32::sin);
}

#[test]
fn cos_const_matches_runtime() {
    check("cos", &COS, crmath::f32::cos);
}

#[test]
fn tan_const_matches_runtime() {
    check("tan", &TAN, crmath::f32::tan);
}

#[test]
fn sin_pi_const_matches_runtime() {
    check("sin_pi", &SIN_PI, crmath::f32::sin_pi);
}

#[test]
fn cos_pi_const_matches_runtime() {
    check("cos_pi", &COS_PI, crmath::f32::cos_pi);
}

#[test]
fn tan_pi_const_matches_runtime() {
    check("tan_pi", &TAN_PI, crmath::f32::tan_pi);
}

#[test]
fn sin_cos_const_matches_runtime() {
    check("sin_cos.0", &SIN_COS_0, |x| crmath::f32::sin_cos(x).0);
    check("sin_cos.1", &SIN_COS_1, |x| crmath::f32::sin_cos(x).1);
}

#[test]
fn asin_const_matches_runtime() {
    check("asin", &ASIN, crmath::f32::asin);
}

#[test]
fn acos_const_matches_runtime() {
    check("acos", &ACOS, crmath::f32::acos);
}

#[test]
fn atan_const_matches_runtime() {
    check("atan", &ATAN, crmath::f32::atan);
}

#[test]
fn asin_pi_const_matches_runtime() {
    check("asin_pi", &ASIN_PI, crmath::f32::asin_pi);
}

#[test]
fn acos_pi_const_matches_runtime() {
    check("acos_pi", &ACOS_PI, crmath::f32::acos_pi);
}

#[test]
fn atan_pi_const_matches_runtime() {
    check("atan_pi", &ATAN_PI, crmath::f32::atan_pi);
}

#[test]
fn sinh_const_matches_runtime() {
    check("sinh", &SINH, crmath::f32::sinh);
}

#[test]
fn cosh_const_matches_runtime() {
    check("cosh", &COSH, crmath::f32::cosh);
}

#[test]
fn tanh_const_matches_runtime() {
    check("tanh", &TANH, crmath::f32::tanh);
}

#[test]
fn asinh_const_matches_runtime() {
    check("asinh", &ASINH, crmath::f32::asinh);
}

#[test]
fn acosh_const_matches_runtime() {
    check("acosh", &ACOSH, crmath::f32::acosh);
}

#[test]
fn atanh_const_matches_runtime() {
    check("atanh", &ATANH, crmath::f32::atanh);
}

#[test]
fn atan2_const_matches_runtime() {
    check2("atan2", &ATAN2, crmath::f32::atan2);
}

#[test]
fn atan2_pi_const_matches_runtime() {
    check2("atan2_pi", &ATAN2_PI, crmath::f32::atan2_pi);
}

#[test]
fn hypot_const_matches_runtime() {
    check2("hypot", &HYPOT, crmath::f32::hypot);
}

#[test]
fn powi_const_matches_runtime() {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in POWI.iter().enumerate().step_by(step) {
        let (x, n) = black_box(input_powi(i));
        let got = black_box(crmath::f32::powi as fn(f32, i32) -> f32)(x, n).to_bits();
        assert_eq!(
            got, want,
            "powi({x:e}, {n}): run time 0x{got:08x}, const 0x{want:08x}"
        );
    }
}

#[test]
fn pow_const_matches_runtime() {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in POW.iter().enumerate().step_by(step) {
        let (x, y) = black_box(input_pow(i));
        let got = black_box(crmath::f32::pow as fn(f32, f32) -> f32)(x, y).to_bits();
        assert_eq!(
            got, want,
            "pow({x:e}, {y:e}): run time 0x{got:08x}, const 0x{want:08x}"
        );
    }
}

/// Sample triple `i` of `mul_add`, as `(x, a, b)`: `(x, a)` is
/// [`input_pair`]`(i)`, and `b` is spread over the whole bit space every other
/// time, and otherwise the negated product moved by up to one unit in the
/// last place, so that the sum cancels.
const fn input_triple(i: usize) -> (f32, f32, f32) {
    let (x, a) = input_pair(i);
    let b = if i.is_multiple_of(2) {
        input(i.wrapping_mul(7).wrapping_add(3) % SAMPLES)
    } else {
        let p = (-(x * a)).to_bits();
        f32::from_bits(p.wrapping_add((i as u32 >> 1) % 3).wrapping_sub(1))
    };
    (x, a, b)
}

/// As [`input_triple`], for `f64`.
const fn input_triple_f64(i: usize) -> (f64, f64, f64) {
    let (x, a) = input_pair_f64(i);
    let b = if i.is_multiple_of(2) {
        input_f64(i.wrapping_mul(7).wrapping_add(3) % SAMPLES)
    } else {
        let p = (-(x * a)).to_bits();
        f64::from_bits(p.wrapping_add((i as u64 >> 1) % 3).wrapping_sub(1))
    };
    (x, a, b)
}

static MUL_ADD: [u32; SAMPLES] = {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (x, a, b) = input_triple(i);
        out[i] = crmath::f32::mul_add_const(x, a, b).to_bits();
        i += 1;
    }
    out
};

static MUL_ADD_F64: [u64; SAMPLES] = {
    let mut out = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        let (x, a, b) = input_triple_f64(i);
        out[i] = crmath::f64::mul_add_const(x, a, b).to_bits();
        i += 1;
    }
    out
};

#[test]
fn mul_add_const_matches_runtime() {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in MUL_ADD.iter().enumerate().step_by(step) {
        let (x, a, b) = black_box(input_triple(i));
        let got = black_box(crmath::f32::mul_add)(x, a, b).to_bits();
        assert_eq!(
            got, want,
            "mul_add({x:e}, {a:e}, {b:e}): run time 0x{got:08x}, const 0x{want:08x}"
        );
    }
}

#[test]
fn f64_mul_add_const_matches_runtime() {
    let step = if cfg!(miri) { 16 } else { 1 };
    for (i, &want) in MUL_ADD_F64.iter().enumerate().step_by(step) {
        let (x, a, b) = black_box(input_triple_f64(i));
        let got = black_box(crmath::f64::mul_add)(x, a, b).to_bits();
        assert_eq!(
            got, want,
            "f64::mul_add({x:e}, {a:e}, {b:e}): run time 0x{got:016x}, const 0x{want:016x}"
        );
    }
}
