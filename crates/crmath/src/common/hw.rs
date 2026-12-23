//! Hardware instructions for the run-time entry points (`exp2`, not
//! `exp2_const`): fused multiply-add and square root on AArch64 with NEON
//! (see [`with_hw!`](super::with_hw)), and the square root alone on x86 and
//! x86-64 with SSE2 and on WebAssembly with `simd128` (see
//! [`with_sqrt_hw!`](super::with_sqrt_hw)). On x86 and x86-64 built with the
//! `fma` target feature, also the fused multiply-add, which only `mul_add`
//! uses (see [`with_fma_hw!`](super::with_fma_hw)).
//!
//! # Why this does not weaken the guarantees
//!
//! A correctly rounded result is unique, so a hardware path may compute it
//! differently as long as it provably returns the same value. Each function's
//! hardware path is verified exhaustively against MPFR on its own, exactly like
//! the portable path, and the digests over all inputs must match the same
//! goldens on every target. The instructions here are exactly specified by
//! IEEE 754: `fmadd` and `vfmadd` round `a * b + c` once, and `fsqrt`, `sqrtsd` and
//! `f64x2.sqrt` round the square root once, so they return the same bits as
//! [`sqrt_f64`](super::sqrt::sqrt_f64).
//!
//! # Why `unsafe`
//!
//! This is crmath's only `unsafe` code; the crate denies it everywhere else.
//! The `core::arch` intrinsics are `#[target_feature]` functions (NEON, SSE2),
//! and Rust treats calling one as safe only from a function with the same
//! attribute, not from code compiled with the feature enabled globally. Here
//! the feature is guaranteed by `cfg`, and the intrinsics touch no memory.
//! WebAssembly's are safe to call: an unsupported instruction fails
//! validation rather than misbehaving. Intrinsics rather than `asm!`, so LLVM
//! knows what they compute and can schedule around them.

#![allow(unsafe_code)]

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vdup_n_f32, vdup_n_f64, vfma_f32, vfma_f64, vget_lane_f32, vget_lane_f64, vsqrt_f64,
};
#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::{f64x2_extract_lane, f64x2_splat, f64x2_sqrt};
#[cfg(target_arch = "x86")]
use core::arch::x86::{_mm_cvtsd_f64, _mm_set_sd, _mm_sqrt_pd};
#[cfg(all(target_arch = "x86", target_feature = "fma"))]
use core::arch::x86::{_mm_cvtss_f32, _mm_fmadd_sd, _mm_fmadd_ss, _mm_set_ss};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{_mm_cvtsd_f64, _mm_set_sd, _mm_sqrt_pd};
#[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
use core::arch::x86_64::{_mm_cvtss_f32, _mm_fmadd_sd, _mm_fmadd_ss, _mm_set_ss};

/// `a * b + c` with a single rounding.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 {
    // SAFETY: NEON is enabled at compile time (`with_hw!`), and these
    // intrinsics only move and compute register values.
    unsafe { vget_lane_f64::<0>(vfma_f64(vdup_n_f64(c), vdup_n_f64(a), vdup_n_f64(b))) }
}

/// `a * b + c` with a single rounding, in binary32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    // SAFETY: as for `fma`.
    unsafe { vget_lane_f32::<0>(vfma_f32(vdup_n_f32(c), vdup_n_f32(a), vdup_n_f32(b))) }
}

/// The correctly rounded square root of `a`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn sqrt(a: f64) -> f64 {
    // SAFETY: as for `fma`.
    unsafe { vget_lane_f64::<0>(vsqrt_f64(vdup_n_f64(a))) }
}

/// `a * b + c` with a single rounding.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "fma"))]
#[inline(always)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 {
    // SAFETY: FMA is enabled at compile time (`with_fma_hw!`), and these
    // intrinsics only move and compute register values.
    unsafe { _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c))) }
}

/// `a * b + c` with a single rounding, in binary32.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "fma"))]
#[inline(always)]
pub(crate) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    // SAFETY: as for `fma`.
    unsafe { _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))) }
}

/// The correctly rounded square root of `a`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn sqrt(a: f64) -> f64 {
    // SAFETY: SSE2 is enabled at compile time (`with_sqrt_hw!`), and these
    // intrinsics only move and compute register values.
    unsafe { _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(a))) }
}

/// The correctly rounded square root of `a`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub(crate) fn sqrt(a: f64) -> f64 {
    f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(a)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(
        target_arch = "aarch64",
        all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "fma")
    ))]
    #[test]
    fn fma_rounds_once() {
        // (1 + 2^-30)^2 - 1 = 2^-29 + 2^-60: exact with one rounding, but the
        // product alone rounds away the 2^-60.
        let a = 1.0 + f64::from_bits((1023 - 30) << 52);
        let want = f64::from_bits((1023 - 29) << 52) + f64::from_bits((1023 - 60) << 52);
        assert_eq!(fma(a, a, -1.0), want);
    }

    /// The instruction and the integer square root agree; `common/sqrt.rs`
    /// checks the latter against `std` more thoroughly.
    #[test]
    fn sqrt_is_correctly_rounded() {
        let mut bits: u64 = 0x0010_0000_0000_0000;
        while bits < 0x7ff0_0000_0000_0000 {
            let x = f64::from_bits(bits);
            assert_eq!(sqrt(x).to_bits(), super::super::sqrt::sqrt_f64(x).to_bits(), "{x:e}");
            bits = bits.wrapping_add(0x0000_3c5a_1f0e_9b71);
        }
    }
}
