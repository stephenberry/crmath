//! Machinery shared by every function: error-free transformations and
//! double-double arithmetic, rounding to the target format, the integer square
//! root, special-value helpers, and the hardware instructions used by the
//! run-time entry points where a target has them.

pub(crate) mod dd;
pub(crate) mod fixed;
pub(crate) mod fixed_math;
pub(crate) mod fma;
#[rustfmt::skip]
pub(crate) mod fixed_tables;
pub(crate) mod round;
pub(crate) mod special;
pub(crate) mod sqrt;

/// `2^e` exactly, for `e` in `[-1074, 1023]`, subnormal results included.
/// Tests use it instead of `powi`, which Miri does not evaluate exactly.
#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::panic, reason = "test code")]
pub(crate) fn exact_pow2(e: i32) -> f64 {
    match e {
        -1022..=1023 => f64::from_bits(((1023 + e) as u64) << 52),
        -1074..=-1023 => f64::from_bits(1 << (e + 1074)),
        _ => panic!("2^{e} is not a binary64 number"),
    }
}

/// Items compiled only where all of [`hw`] exists, fused multiply-add and
/// square root: AArch64 with NEON (every AArch64 target except soft-float
/// ones), and not under Miri, which interprets the portable path instead. This
/// macro and [`hw_or_portable!`] are the only two places that spell the
/// condition out.
macro_rules! with_hw {
    ($($item:item)*) => {
        $(
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            $item
        )*
    };
}

/// Evaluates `$hw` where all of [`hw`] exists and `$portable` elsewhere, or,
/// given a middle argument, `$sqrt_hw` where [`hw`] has the square root alone.
/// All must return the same bits for every input; that is what the exhaustive
/// runs of each path, and the digests compared across targets, establish.
macro_rules! hw_or_portable {
    ($hw:expr, $sqrt_hw:expr, $portable:expr $(,)?) => {{
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let result = $hw;
        #[cfg(all(
            any(
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "sse2"
                ),
                all(target_arch = "wasm32", target_feature = "simd128"),
            ),
            not(miri),
        ))]
        let result = $sqrt_hw;
        #[cfg(not(all(
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                any(
                    all(
                        any(target_arch = "x86", target_arch = "x86_64"),
                        target_feature = "sse2"
                    ),
                    all(target_arch = "wasm32", target_feature = "simd128"),
                ),
            ),
            not(miri),
        )))]
        let result = $portable;
        result
    }};
    ($hw:expr, $portable:expr $(,)?) => {{
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        let result = $hw;
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        let result = $portable;
        result
    }};
}

/// Items compiled only where [`hw`] has the square root alone: x86 and x86-64
/// (SSE2, which crmath requires on x86), and WebAssembly with the `simd128`
/// feature, whose scalar square root is not yet stable Rust; not under Miri.
/// Disjoint from [`with_hw!`]. This macro and the three-argument
/// [`hw_or_portable!`] are the only two places that spell the condition out.
macro_rules! with_sqrt_hw {
    ($($item:item)*) => {
        $(
            #[cfg(all(
                any(
                    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
                    all(target_arch = "wasm32", target_feature = "simd128"),
                ),
                not(miri),
            ))]
            $item
        )*
    };
}

/// Items compiled only where [`hw`] has a fused multiply-add: AArch64 with
/// NEON, as for [`with_hw!`], and x86 or x86-64 built with the `fma` target
/// feature (for instance with `-C target-cpu=x86-64-v3`); not under Miri.
/// Only `mul_add` uses it: the other functions' fused multiply-add paths are
/// verified on AArch64 alone, so x86 keeps their portable paths. This macro
/// and [`fma_hw_or_portable!`] are the only two places that spell the
/// condition out.
macro_rules! with_fma_hw {
    ($($item:item)*) => {
        $(
            #[cfg(all(
                any(
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(
                        any(target_arch = "x86", target_arch = "x86_64"),
                        target_feature = "sse2",
                        target_feature = "fma"
                    ),
                ),
                not(miri),
            ))]
            $item
        )*
    };
}

/// Evaluates `$hw` where [`hw`] has a fused multiply-add (see
/// [`with_fma_hw!`]) and `$portable` elsewhere. Both must return the same
/// bits for every input.
macro_rules! fma_hw_or_portable {
    ($hw:expr, $portable:expr $(,)?) => {{
        #[cfg(all(
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "sse2",
                    target_feature = "fma"
                ),
            ),
            not(miri),
        ))]
        let result = $hw;
        #[cfg(not(all(
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "sse2",
                    target_feature = "fma"
                ),
            ),
            not(miri),
        )))]
        let result = $portable;
        result
    }};
}

pub(crate) use {fma_hw_or_portable, hw_or_portable, with_fma_hw, with_hw, with_sqrt_hw};

// The two conditions are disjoint, so at most one declares the module.
with_hw! {
    pub(crate) mod hw;
}
with_sqrt_hw! {
    pub(crate) mod hw;
}
