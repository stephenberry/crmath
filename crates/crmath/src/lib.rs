//! Correctly rounded `f32` and `f64` math in pure Rust.
//!
//! Every function returns the exact mathematical result rounded to nearest,
//! ties to even. That result is unique, so it is the same on every target,
//! with every compiler backend and optimization level, in a `const` and at
//! run time, and in every future version of this crate: an output changes
//! only to fix a bug, and the changelog names the inputs affected.
//!
//! ```
//! let y = crmath::f32::exp2(0.5);
//! assert_eq!(y, core::f32::consts::SQRT_2);
//!
//! // Every function has a `const` twin with the same result.
//! const LOG: f32 = crmath::f32::log2_const(10.0);
//! assert_eq!(LOG, crmath::f32::log2(core::hint::black_box(10.0)));
//! ```
//!
//! # Contract
//!
//! - **Correct rounding** for every input, including subnormal results.
//! - **Special values** follow IEEE 754-2019 §9.2 and C23 Annex F. Each
//!   function documents its own.
//! - **NaN bits are specified.** An input NaN is returned quieted, with its
//!   sign and payload kept. A NaN created by a domain error is the positive
//!   quiet NaN with an empty payload (`0x7fc0_0000` for `f32`).
//! - **A `const` twin for every function** (`exp2_const` for `exp2`), with
//!   the same result for every input.
//! - **The default floating-point environment**, which Rust itself assumes:
//!   round to nearest, no flush-to-zero, no denormals-are-zero. A thread that
//!   changes it voids the guarantee; [`environment_is_default`] detects that.
//!
//! The crate is `no_std` and has no dependencies. Each function has a portable
//! path built only from operations IEEE 754 defines exactly (no FMA), which
//! the `const` twin always uses, and the run-time function may add a hardware
//! path where a target offers exactly specified instructions that make it
//! faster: fused multiply-add and square root on AArch64, and the square root
//! alone on x86, x86-64 and WebAssembly with `simd128` (and the fused
//! multiply-add for `mul_add` on x86 and x86-64 built with the `fma` target
//! feature). Every path is verified on its own, and its outputs must hash to
//! the same digests on every target. The only
//! `unsafe` code is the audited module of hardware intrinsics.
//!
//! crmath needs IEEE binary32 and binary64 arithmetic, so a 32-bit x86 target
//! without SSE2, which computes on the x87 stack in extended precision, is
//! refused at compile time.

#![no_std]

#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
compile_error!(
    "crmath needs IEEE binary32 and binary64 arithmetic; on 32-bit x86 that means SSE2 \
     (x87 rounds every operation to a wider format). Build for an i686 target or enable \
     `target-feature=+sse2`."
);

mod common;
pub mod f32;
pub mod f64;

/// Whether the calling thread's floating-point environment is the default one
/// that Rust and crmath assume: round to nearest ties to even, with subnormal
/// numbers neither flushed to zero as results nor treated as zero as inputs.
///
/// A process can change the environment behind Rust's back (some audio hosts
/// set flush-to-zero on their threads, for instance). crmath's results are
/// guaranteed only in the default environment, so code running on a thread it
/// does not control can check it first. The check evaluates a few operations
/// at run time whose results differ in any other environment.
#[must_use]
#[inline(never)]
pub fn environment_is_default() -> bool {
    use core::hint::black_box;
    // The crate's `f32` module shadows the primitive type's name here.
    use core::primitive::f32 as F32;

    // Round to nearest, ties to even: 1 + 2^-53 is a tie and rounds down to
    // the even neighbour 1, and 1 + 3 * 2^-53 rounds up to 1 + 2^-51. Every
    // directed mode gets at least one of these, or their negations, wrong.
    let one = black_box(1.0_f64);
    let half_ulp = black_box(f64::EPSILON / 2.0);
    let nearest = one + half_ulp == one
        && one + 3.0 * half_ulp == 1.0 + 2.0 * f64::EPSILON
        && -one - half_ulp == -one
        && -one - 3.0 * half_ulp == -1.0 - 2.0 * f64::EPSILON;

    // Flush-to-zero: halving the smallest normal number gives a subnormal.
    let min = black_box(f64::MIN_POSITIVE);
    let min32 = black_box(F32::MIN_POSITIVE);
    let no_ftz = min / 2.0 != 0.0 && min32 / 2.0 != 0.0;

    // Denormals-are-zero: a subnormal operand is not treated as zero.
    let tiny = black_box(f64::from_bits(1));
    let tiny32 = black_box(F32::from_bits(1));
    let no_daz = tiny * 2.0 != 0.0 && tiny32 * 2.0 != 0.0;

    nearest && no_ftz && no_daz
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, reason = "test code")]
mod tests {
    #[test]
    fn default_environment_is_detected() {
        assert!(super::environment_is_default());
    }
}
