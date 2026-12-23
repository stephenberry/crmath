//! Throughput and latency of crmath against `std` (the platform's libm) and
//! the `libm` crate. Run with `cargo run --release -p crmath-bench`, followed
//! by function names (`exp2 pow`) to measure only those.
//!
//! Throughput maps a function over a buffer of independent inputs; latency
//! feeds each result back into the next input, so calls cannot overlap. Both
//! call through a function pointer, so nothing is inlined and each call pays
//! for its own setup, such as loading constants. "Direct" throughput calls
//! the function by name in a loop that stores each result, as most code does,
//! so the compiler may inline it and hoist that setup out of the loop.
//! Inputs are drawn from each function's typical domain. The figures are
//! nanoseconds per call, the best of several repetitions.

use std::hint::black_box;
use std::ops::{Add, AddAssign, Mul};
use std::time::Instant;

/// The floating-point types the harness measures functions of.
trait Float: Copy + Default + Add<Output = Self> + AddAssign + Mul<Output = Self> {
    /// The value at `[lo, hi)`'s point chosen by the random bits `state`:
    /// `lo + (hi - lo) u` with `u` from the top bits, as many as the type's
    /// significand holds.
    fn sample(lo: Self, hi: Self, state: u64) -> Self;
}

impl Float for f32 {
    fn sample(lo: f32, hi: f32, state: u64) -> f32 {
        let u = (state >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
}

impl Float for f64 {
    fn sample(lo: f64, hi: f64, state: u64) -> f64 {
        let u = (state >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * u
    }
}

struct Candidate<T: 'static> {
    name: &'static str,
    f: fn(T) -> T,
    /// [`throughput_direct`] instantiated for `f`.
    direct: fn(&[T], &mut [T]) -> f64,
}

/// A [`Candidate`] for the function at `path`.
macro_rules! candidate {
    ($name:literal, $path:path) => {
        Candidate {
            name: $name,
            f: $path,
            direct: |xs, ys| throughput_direct($path, xs, ys),
        }
    };
}

/// `sin_cos` as one-result functions for the harness: the sum of the two
/// values, so neither can be optimized away.
mod sin_cos_sum {
    pub fn crmath(x: f32) -> f32 {
        let (s, c) = crmath::f32::sin_cos(x);
        s + c
    }

    pub fn crmath_const(x: f32) -> f32 {
        let (s, c) = crmath::f32::sin_cos_const(x);
        s + c
    }

    pub fn std(x: f32) -> f32 {
        let (s, c) = x.sin_cos();
        s + c
    }

    pub fn libm(x: f32) -> f32 {
        let (s, c) = libm::sincosf(x);
        s + c
    }
}

/// `sin_cos` for `f64`, as above.
mod sin_cos_sum_f64 {
    pub fn crmath(x: f64) -> f64 {
        let (s, c) = crmath::f64::sin_cos(x);
        s + c
    }

    pub fn crmath_const(x: f64) -> f64 {
        let (s, c) = crmath::f64::sin_cos_const(x);
        s + c
    }

    pub fn std(x: f64) -> f64 {
        let (s, c) = x.sin_cos();
        s + c
    }

    pub fn libm(x: f64) -> f64 {
        let (s, c) = libm::sincos(x);
        s + c
    }
}

/// A two-argument function as a one-argument function for the harness: input
/// `t` becomes the pair `(t, 3 - 0.7 t)`, so for `atan2`, `t` in `[-10, 10)`
/// reaches every quadrant and ratios from near 0 to infinity. Every candidate
/// pays the same extra multiply-add.
macro_rules! pair_of {
    ($vis:vis fn $name:ident = $f:expr) => {
        $vis fn $name(t: f32) -> f32 {
            $f(t, 0.7_f32.mul_add(-t, 3.0))
        }
    };
}

/// `mul_add` as one-argument functions for the harness: `t` becomes
/// `(t, 3 - 0.7 t, 0.5 t)`, whose product and addend partly cancel.
macro_rules! triple_of {
    ($vis:vis fn $name:ident = $f:expr, $t:ty) => {
        $vis fn $name(t: $t) -> $t {
            $f(t, 3.0 - 0.7 * t, 0.5 * t)
        }
    };
}

mod mul_add_triple {
    triple_of!(pub fn crmath = crmath::f32::mul_add, f32);
    triple_of!(pub fn crmath_const = crmath::f32::mul_add_const, f32);
    triple_of!(pub fn std = f32::mul_add, f32);
    triple_of!(pub fn libm = libm::fmaf, f32);
}

mod mul_add_f64_triple {
    triple_of!(pub fn crmath = crmath::f64::mul_add, f64);
    triple_of!(pub fn crmath_const = crmath::f64::mul_add_const, f64);
    triple_of!(pub fn std = f64::mul_add, f64);
    triple_of!(pub fn libm = libm::fma, f64);
}

mod atan2_pair {
    pair_of!(pub fn crmath = crmath::f32::atan2);
    pair_of!(pub fn crmath_const = crmath::f32::atan2_const);
    pair_of!(pub fn std = f32::atan2);
    pair_of!(pub fn libm = libm::atan2f);
}

mod atan2_pi_pair {
    pair_of!(pub fn crmath = crmath::f32::atan2_pi);
    pair_of!(pub fn crmath_const = crmath::f32::atan2_pi_const);
}

/// [`pair_of`] for the `f64` functions: `t` becomes `(t, 3 - 0.7 t)`.
macro_rules! pair_of_f64 {
    ($vis:vis fn $name:ident = $f:expr) => {
        $vis fn $name(t: f64) -> f64 {
            $f(t, 0.7_f64.mul_add(-t, 3.0))
        }
    };
}

mod atan2_f64_pair {
    pair_of_f64!(pub fn crmath = crmath::f64::atan2);
    pair_of_f64!(pub fn crmath_const = crmath::f64::atan2_const);
    pair_of_f64!(pub fn std = f64::atan2);
    pair_of_f64!(pub fn libm = libm::atan2);
}

mod atan2_pi_f64_pair {
    pair_of_f64!(pub fn crmath = crmath::f64::atan2_pi);
    pair_of_f64!(pub fn crmath_const = crmath::f64::atan2_pi_const);
}

mod hypot_f64_pair {
    pair_of_f64!(pub fn crmath = crmath::f64::hypot);
    pair_of_f64!(pub fn crmath_const = crmath::f64::hypot_const);
    pair_of_f64!(pub fn std = f64::hypot);
    pair_of_f64!(pub fn libm = libm::hypot);
}

mod pow_f64_pair {
    pair_of_f64!(pub fn crmath = crmath::f64::pow);
    pair_of_f64!(pub fn crmath_const = crmath::f64::pow_const);
    pair_of_f64!(pub fn std = f64::powf);
    pair_of_f64!(pub fn libm = libm::pow);
}

mod hypot_pair {
    pair_of!(pub fn crmath = crmath::f32::hypot);
    pair_of!(pub fn crmath_const = crmath::f32::hypot_const);
    pair_of!(pub fn std = f32::hypot);
    pair_of!(pub fn libm = libm::hypotf);
}

mod pow_pair {
    pair_of!(pub fn crmath = crmath::f32::pow);
    pair_of!(pub fn crmath_const = crmath::f32::pow_const);
    pair_of!(pub fn std = f32::powf);
    pair_of!(pub fn libm = libm::powf);
}

/// `powi` as a one-argument function for the harness: input `t` becomes the
/// pair `(t, n)`, with `n` taken from `t`'s low bits, either small, from -8
/// to 7, or large, from 33 to 1056 in magnitude with either sign. Every
/// candidate pays the same few integer operations.
macro_rules! powi_of {
    ($vis:vis fn $name:ident = $f:expr, $n:path) => {
        $vis fn $name(t: f32) -> f32 {
            $f(t, $n(t))
        }
    };
}

fn small_n(t: f32) -> i32 {
    (t.to_bits() & 15) as i32 - 8
}

fn large_n(t: f32) -> i32 {
    let bits = t.to_bits();
    let n = 33 + (bits & 1023) as i32;
    if bits & 1024 == 0 { n } else { -n }
}

/// `powf` with `n` converted, exactly, to `f32`: `libm` has no `powi`.
fn libm_powi(x: f32, n: i32) -> f32 {
    libm::powf(x, n as f32)
}

/// [`small_n`] and [`large_n`] for `f64` inputs, from the low bits.
fn small_n_f64(t: f64) -> i32 {
    (t.to_bits() & 15) as i32 - 8
}

fn large_n_f64(t: f64) -> i32 {
    let bits = t.to_bits();
    let n = 33 + (bits & 1023) as i32;
    if bits & 1024 == 0 { n } else { -n }
}

/// `pow` with `n` converted, exactly, to `f64`: `libm` has no `powi`.
fn libm_powi_f64(x: f64, n: i32) -> f64 {
    libm::pow(x, f64::from(n))
}

/// [`powi_of`] for `f64`.
macro_rules! powi_of_f64 {
    ($vis:vis fn $name:ident = $f:expr, $n:path) => {
        $vis fn $name(t: f64) -> f64 {
            $f(t, $n(t))
        }
    };
}

mod powi_small_f64 {
    powi_of_f64!(pub fn crmath = crmath::f64::powi, super::small_n_f64);
    powi_of_f64!(pub fn crmath_const = crmath::f64::powi_const, super::small_n_f64);
    powi_of_f64!(pub fn std = f64::powi, super::small_n_f64);
    powi_of_f64!(pub fn libm = super::libm_powi_f64, super::small_n_f64);
}

mod powi_large_f64 {
    powi_of_f64!(pub fn crmath = crmath::f64::powi, super::large_n_f64);
    powi_of_f64!(pub fn crmath_const = crmath::f64::powi_const, super::large_n_f64);
    powi_of_f64!(pub fn std = f64::powi, super::large_n_f64);
    powi_of_f64!(pub fn libm = super::libm_powi_f64, super::large_n_f64);
}

mod powi_small {
    powi_of!(pub fn crmath = crmath::f32::powi, super::small_n);
    powi_of!(pub fn crmath_const = crmath::f32::powi_const, super::small_n);
    powi_of!(pub fn std = f32::powi, super::small_n);
    powi_of!(pub fn libm = super::libm_powi, super::small_n);
}

mod powi_large {
    powi_of!(pub fn crmath = crmath::f32::powi, super::large_n);
    powi_of!(pub fn crmath_const = crmath::f32::powi_const, super::large_n);
    powi_of!(pub fn std = f32::powi, super::large_n);
    powi_of!(pub fn libm = super::libm_powi, super::large_n);
}

struct Function<T: 'static> {
    name: &'static str,
    /// Inputs are drawn uniformly from `[lo, hi)`.
    domain: (T, T),
    /// Maps an output back into the domain for the latency chain, cheaply.
    feedback: fn(T, T) -> T,
    candidates: &'static [Candidate<T>],
}

const N: usize = 1 << 16;
const REPS: usize = 30;

fn inputs<T: Float>(lo: T, hi: T) -> Vec<T> {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    (0..N)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            T::sample(lo, hi, state)
        })
        .collect()
}

fn throughput<T: Float>(f: fn(T) -> T, xs: &[T]) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let start = Instant::now();
        let mut acc = T::default();
        for &x in xs {
            acc += f(black_box(x));
        }
        black_box(acc);
        best = best.min(start.elapsed().as_nanos() as f64 / xs.len() as f64);
    }
    best
}

/// Throughput with `f` called by name, so it can be inlined. Monomorphized
/// for each function, unlike [`throughput`].
#[inline(always)]
fn throughput_direct<T: Float>(f: impl Fn(T) -> T, xs: &[T], ys: &mut [T]) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let start = Instant::now();
        for (x, y) in black_box(xs).iter().zip(ys.iter_mut()) {
            *y = f(*x);
        }
        black_box(&mut *ys);
        best = best.min(start.elapsed().as_nanos() as f64 / xs.len() as f64);
    }
    best
}

fn latency<T: Float>(f: fn(T) -> T, xs: &[T], feedback: fn(T, T) -> T) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let start = Instant::now();
        let mut y = T::default();
        for &x in xs {
            y = f(feedback(x, y));
        }
        black_box(y);
        best = best.min(start.elapsed().as_nanos() as f64 / xs.len() as f64);
    }
    best
}

fn main() {
    let functions = [
        Function {
            name: "exp2",
            domain: (-20.0, 20.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::exp2),
                candidate!("cr-const", crmath::f32::exp2_const),
                candidate!("std", f32::exp2),
                candidate!("libm", libm::exp2f),
            ],
        },
        Function {
            name: "exp",
            domain: (-20.0, 20.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::exp),
                candidate!("cr-const", crmath::f32::exp_const),
                candidate!("std", f32::exp),
                candidate!("libm", libm::expf),
            ],
        },
        Function {
            name: "exp10",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::exp10),
                candidate!("cr-const", crmath::f32::exp10_const),
                candidate!("libm", libm::exp10f),
            ],
        },
        Function {
            name: "exp_m1",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::exp_m1),
                candidate!("cr-const", crmath::f32::exp_m1_const),
                candidate!("std", f32::exp_m1),
                candidate!("libm", libm::expm1f),
            ],
        },
        Function {
            name: "log2",
            domain: (1e-3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::log2),
                candidate!("cr-const", crmath::f32::log2_const),
                candidate!("std", f32::log2),
                candidate!("libm", libm::log2f),
            ],
        },
        Function {
            name: "ln",
            domain: (1e-3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::ln),
                candidate!("cr-const", crmath::f32::ln_const),
                candidate!("std", f32::ln),
                candidate!("libm", libm::logf),
            ],
        },
        Function {
            name: "log10",
            domain: (1e-3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::log10),
                candidate!("cr-const", crmath::f32::log10_const),
                candidate!("std", f32::log10),
                candidate!("libm", libm::log10f),
            ],
        },
        Function {
            name: "ln_1p",
            domain: (-0.5, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::ln_1p),
                candidate!("cr-const", crmath::f32::ln_1p_const),
                candidate!("std", f32::ln_1p),
                candidate!("libm", libm::log1pf),
            ],
        },
        Function {
            name: "cbrt",
            domain: (-1e3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::cbrt),
                candidate!("cr-const", crmath::f32::cbrt_const),
                candidate!("std", f32::cbrt),
                candidate!("libm", libm::cbrtf),
            ],
        },
        Function {
            name: "sqrt",
            domain: (0.0, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::sqrt),
                candidate!("cr-const", crmath::f32::sqrt_const),
                candidate!("std", f32::sqrt),
                candidate!("libm", libm::sqrtf),
            ],
        },
        Function {
            name: "mul_add",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", mul_add_triple::crmath),
                candidate!("cr-const", mul_add_triple::crmath_const),
                candidate!("std", mul_add_triple::std),
                candidate!("libm", mul_add_triple::libm),
            ],
        },
        Function {
            name: "sin",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::sin),
                candidate!("cr-const", crmath::f32::sin_const),
                candidate!("std", f32::sin),
                candidate!("libm", libm::sinf),
            ],
        },
        Function {
            name: "cos",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::cos),
                candidate!("cr-const", crmath::f32::cos_const),
                candidate!("std", f32::cos),
                candidate!("libm", libm::cosf),
            ],
        },
        Function {
            name: "sin_cos",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", sin_cos_sum::crmath),
                candidate!("cr-const", sin_cos_sum::crmath_const),
                candidate!("std", sin_cos_sum::std),
                candidate!("libm", sin_cos_sum::libm),
            ],
        },
        Function {
            name: "tan",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::tan),
                candidate!("cr-const", crmath::f32::tan_const),
                candidate!("std", f32::tan),
                candidate!("libm", libm::tanf),
            ],
        },
        Function {
            name: "sin_pi",
            domain: (-4.0, 4.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::sin_pi),
                candidate!("cr-const", crmath::f32::sin_pi_const),
            ],
        },
        Function {
            name: "cos_pi",
            domain: (-4.0, 4.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::cos_pi),
                candidate!("cr-const", crmath::f32::cos_pi_const),
            ],
        },
        Function {
            name: "tan_pi",
            domain: (-0.45, 0.45),
            // Inside one period, so no input is a pole.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::tan_pi),
                candidate!("cr-const", crmath::f32::tan_pi_const),
            ],
        },
        Function {
            name: "asin",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::asin),
                candidate!("cr-const", crmath::f32::asin_const),
                candidate!("std", f32::asin),
                candidate!("libm", libm::asinf),
            ],
        },
        Function {
            name: "acos",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::acos),
                candidate!("cr-const", crmath::f32::acos_const),
                candidate!("std", f32::acos),
                candidate!("libm", libm::acosf),
            ],
        },
        Function {
            name: "atan",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::atan),
                candidate!("cr-const", crmath::f32::atan_const),
                candidate!("std", f32::atan),
                candidate!("libm", libm::atanf),
            ],
        },
        Function {
            name: "asin_pi",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::asin_pi),
                candidate!("cr-const", crmath::f32::asin_pi_const),
            ],
        },
        Function {
            name: "acos_pi",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::acos_pi),
                candidate!("cr-const", crmath::f32::acos_pi_const),
            ],
        },
        Function {
            name: "atan_pi",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::atan_pi),
                candidate!("cr-const", crmath::f32::atan_pi_const),
            ],
        },
        Function {
            name: "sinh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::sinh),
                candidate!("cr-const", crmath::f32::sinh_const),
                candidate!("std", f32::sinh),
                candidate!("libm", libm::sinhf),
            ],
        },
        Function {
            name: "cosh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::cosh),
                candidate!("cr-const", crmath::f32::cosh_const),
                candidate!("std", f32::cosh),
                candidate!("libm", libm::coshf),
            ],
        },
        Function {
            name: "tanh",
            domain: (-5.0, 5.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::tanh),
                candidate!("cr-const", crmath::f32::tanh_const),
                candidate!("std", f32::tanh),
                candidate!("libm", libm::tanhf),
            ],
        },
        Function {
            name: "asinh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::asinh),
                candidate!("cr-const", crmath::f32::asinh_const),
                candidate!("std", f32::asinh),
                candidate!("libm", libm::asinhf),
            ],
        },
        Function {
            name: "acosh",
            domain: (1.0, 20.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::acosh),
                candidate!("cr-const", crmath::f32::acosh_const),
                candidate!("std", f32::acosh),
                candidate!("libm", libm::acoshf),
            ],
        },
        Function {
            name: "atanh",
            domain: (-0.99, 0.99),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f32::atanh),
                candidate!("cr-const", crmath::f32::atanh_const),
                candidate!("std", f32::atanh),
                candidate!("libm", libm::atanhf),
            ],
        },
        Function {
            name: "atan2",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", atan2_pair::crmath),
                candidate!("cr-const", atan2_pair::crmath_const),
                candidate!("std", atan2_pair::std),
                candidate!("libm", atan2_pair::libm),
            ],
        },
        Function {
            name: "atan2_pi",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", atan2_pi_pair::crmath),
                candidate!("cr-const", atan2_pi_pair::crmath_const),
            ],
        },
        Function {
            name: "hypot",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", hypot_pair::crmath),
                candidate!("cr-const", hypot_pair::crmath_const),
                candidate!("std", hypot_pair::std),
                candidate!("libm", hypot_pair::libm),
            ],
        },
        Function {
            name: "pow",
            domain: (0.1, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", pow_pair::crmath),
                candidate!("cr-const", pow_pair::crmath_const),
                candidate!("std", pow_pair::std),
                candidate!("libm", pow_pair::libm),
            ],
        },
        Function {
            name: "powi",
            domain: (0.5, 2.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", powi_small::crmath),
                candidate!("cr-const", powi_small::crmath_const),
                candidate!("std", powi_small::std),
                candidate!("libm", powi_small::libm),
            ],
        },
        Function {
            name: "powi_big",
            domain: (0.95, 1.05),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", powi_large::crmath),
                candidate!("cr-const", powi_large::crmath_const),
                candidate!("std", powi_large::std),
                candidate!("libm", powi_large::libm),
            ],
        },
    ];
    let functions_f64 = [
        Function {
            name: "f64::exp2",
            domain: (-20.0, 20.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::exp2),
                candidate!("cr-const", crmath::f64::exp2_const),
                candidate!("std", f64::exp2),
                candidate!("libm", libm::exp2),
            ],
        },
        Function {
            name: "f64::exp",
            domain: (-20.0, 20.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::exp),
                candidate!("cr-const", crmath::f64::exp_const),
                candidate!("std", f64::exp),
                candidate!("libm", libm::exp),
            ],
        },
        Function {
            name: "f64::exp10",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::exp10),
                candidate!("cr-const", crmath::f64::exp10_const),
                candidate!("libm", libm::exp10),
            ],
        },
        Function {
            name: "f64::exp_m1",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::exp_m1),
                candidate!("cr-const", crmath::f64::exp_m1_const),
                candidate!("std", f64::exp_m1),
                candidate!("libm", libm::expm1),
            ],
        },
        Function {
            name: "f64::log2",
            domain: (1e-3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::log2),
                candidate!("cr-const", crmath::f64::log2_const),
                candidate!("std", f64::log2),
                candidate!("libm", libm::log2),
            ],
        },
        Function {
            name: "f64::ln",
            domain: (1e-3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::ln),
                candidate!("cr-const", crmath::f64::ln_const),
                candidate!("std", f64::ln),
                candidate!("libm", libm::log),
            ],
        },
        Function {
            name: "f64::log10",
            domain: (1e-3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::log10),
                candidate!("cr-const", crmath::f64::log10_const),
                candidate!("std", f64::log10),
                candidate!("libm", libm::log10),
            ],
        },
        Function {
            name: "f64::ln_1p",
            domain: (-0.5, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::ln_1p),
                candidate!("cr-const", crmath::f64::ln_1p_const),
                candidate!("std", f64::ln_1p),
                candidate!("libm", libm::log1p),
            ],
        },
        Function {
            name: "f64::cbrt",
            domain: (-1e3, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::cbrt),
                candidate!("cr-const", crmath::f64::cbrt_const),
                candidate!("std", f64::cbrt),
                candidate!("libm", libm::cbrt),
            ],
        },
        Function {
            name: "f64::sqrt",
            domain: (0.0, 1e3),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::sqrt),
                candidate!("cr-const", crmath::f64::sqrt_const),
                candidate!("std", f64::sqrt),
                candidate!("libm", libm::sqrt),
            ],
        },
        Function {
            name: "f64::mul_add",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", mul_add_f64_triple::crmath),
                candidate!("cr-const", mul_add_f64_triple::crmath_const),
                candidate!("std", mul_add_f64_triple::std),
                candidate!("libm", mul_add_f64_triple::libm),
            ],
        },
        Function {
            name: "f64::sin",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::sin),
                candidate!("cr-const", crmath::f64::sin_const),
                candidate!("std", f64::sin),
                candidate!("libm", libm::sin),
            ],
        },
        Function {
            name: "f64::cos",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::cos),
                candidate!("cr-const", crmath::f64::cos_const),
                candidate!("std", f64::cos),
                candidate!("libm", libm::cos),
            ],
        },
        Function {
            name: "f64::sin_cos",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", sin_cos_sum_f64::crmath),
                candidate!("cr-const", sin_cos_sum_f64::crmath_const),
                candidate!("std", sin_cos_sum_f64::std),
                candidate!("libm", sin_cos_sum_f64::libm),
            ],
        },
        Function {
            name: "f64::tan",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::tan),
                candidate!("cr-const", crmath::f64::tan_const),
                candidate!("std", f64::tan),
                candidate!("libm", libm::tan),
            ],
        },
        Function {
            name: "f64::sin_pi",
            domain: (-4.0, 4.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::sin_pi),
                candidate!("cr-const", crmath::f64::sin_pi_const),
            ],
        },
        Function {
            name: "f64::cos_pi",
            domain: (-4.0, 4.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::cos_pi),
                candidate!("cr-const", crmath::f64::cos_pi_const),
            ],
        },
        Function {
            name: "f64::tan_pi",
            domain: (-0.45, 0.45),
            // Inside one period, so no input is a pole.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::tan_pi),
                candidate!("cr-const", crmath::f64::tan_pi_const),
            ],
        },
        Function {
            name: "f64::atan",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::atan),
                candidate!("cr-const", crmath::f64::atan_const),
                candidate!("std", f64::atan),
                candidate!("libm", libm::atan),
            ],
        },
        Function {
            name: "f64::atan_pi",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::atan_pi),
                candidate!("cr-const", crmath::f64::atan_pi_const),
            ],
        },
        Function {
            name: "f64::asin",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::asin),
                candidate!("cr-const", crmath::f64::asin_const),
                candidate!("std", f64::asin),
                candidate!("libm", libm::asin),
            ],
        },
        Function {
            name: "f64::acos",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::acos),
                candidate!("cr-const", crmath::f64::acos_const),
                candidate!("std", f64::acos),
                candidate!("libm", libm::acos),
            ],
        },
        Function {
            name: "f64::asin_pi",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::asin_pi),
                candidate!("cr-const", crmath::f64::asin_pi_const),
            ],
        },
        Function {
            name: "f64::acos_pi",
            domain: (-1.0, 1.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::acos_pi),
                candidate!("cr-const", crmath::f64::acos_pi_const),
            ],
        },
        Function {
            name: "f64::atan2",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", atan2_f64_pair::crmath),
                candidate!("cr-const", atan2_f64_pair::crmath_const),
                candidate!("std", atan2_f64_pair::std),
                candidate!("libm", atan2_f64_pair::libm),
            ],
        },
        Function {
            name: "f64::atan2_pi",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", atan2_pi_f64_pair::crmath),
                candidate!("cr-const", atan2_pi_f64_pair::crmath_const),
            ],
        },
        Function {
            name: "f64::hypot",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", hypot_f64_pair::crmath),
                candidate!("cr-const", hypot_f64_pair::crmath_const),
                candidate!("std", hypot_f64_pair::std),
                candidate!("libm", hypot_f64_pair::libm),
            ],
        },
        Function {
            name: "f64::pow",
            domain: (0.1, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", pow_f64_pair::crmath),
                candidate!("cr-const", pow_f64_pair::crmath_const),
                candidate!("std", pow_f64_pair::std),
                candidate!("libm", pow_f64_pair::libm),
            ],
        },
        Function {
            name: "f64::powi",
            domain: (0.5, 2.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", powi_small_f64::crmath),
                candidate!("cr-const", powi_small_f64::crmath_const),
                candidate!("std", powi_small_f64::std),
                candidate!("libm", powi_small_f64::libm),
            ],
        },
        Function {
            name: "f64::powi_big",
            domain: (0.95, 1.05),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", powi_large_f64::crmath),
                candidate!("cr-const", powi_large_f64::crmath_const),
                candidate!("std", powi_large_f64::std),
                candidate!("libm", powi_large_f64::libm),
            ],
        },
        Function {
            name: "f64::sinh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::sinh),
                candidate!("cr-const", crmath::f64::sinh_const),
                candidate!("std", f64::sinh),
                candidate!("libm", libm::sinh),
            ],
        },
        Function {
            name: "f64::cosh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::cosh),
                candidate!("cr-const", crmath::f64::cosh_const),
                candidate!("std", f64::cosh),
                candidate!("libm", libm::cosh),
            ],
        },
        Function {
            name: "f64::tanh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::tanh),
                candidate!("cr-const", crmath::f64::tanh_const),
                candidate!("std", f64::tanh),
                candidate!("libm", libm::tanh),
            ],
        },
        Function {
            name: "f64::asinh",
            domain: (-10.0, 10.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::asinh),
                candidate!("cr-const", crmath::f64::asinh_const),
                candidate!("std", f64::asinh),
                candidate!("libm", libm::asinh),
            ],
        },
        Function {
            name: "f64::acosh",
            domain: (1.0, 20.0),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::acosh),
                candidate!("cr-const", crmath::f64::acosh_const),
                candidate!("std", f64::acosh),
                candidate!("libm", libm::acosh),
            ],
        },
        Function {
            name: "f64::atanh",
            domain: (-0.99, 0.99),
            // A zero-cost dependency on y that leaves x unchanged.
            feedback: |x, y| x + y * 0.0,
            candidates: &[
                candidate!("crmath", crmath::f64::atanh),
                candidate!("cr-const", crmath::f64::atanh_const),
                candidate!("std", f64::atanh),
                candidate!("libm", libm::atanh),
            ],
        },
    ];

    println!(
        "{:<10} {:<8} {:>14} {:>12} {:>10}",
        "function", "impl", "throughput ns", "latency ns", "direct ns"
    );
    // Function names given as arguments (`exp2`, `f64::exp2`) select those
    // rows; none selects all.
    let only: Vec<String> = std::env::args().skip(1).collect();
    run(&functions, &only);
    run(&functions_f64, &only);
}

/// Measures and prints each candidate of each of `functions` selected by
/// `only`.
fn run<T: Float>(functions: &[Function<T>], only: &[String]) {
    let mut ys = vec![T::default(); N];
    for func in functions
        .iter()
        .filter(|f| only.is_empty() || only.iter().any(|name| name == f.name))
    {
        let xs = inputs(func.domain.0, func.domain.1);
        for c in func.candidates {
            let t = throughput(c.f, &xs);
            let l = latency(c.f, &xs, func.feedback);
            let d = (c.direct)(&xs, &mut ys);
            println!(
                "{:<10} {:<8} {t:>14.2} {l:>12.2} {d:>10.2}",
                func.name, c.name
            );
        }
    }
}
