# crmath

Correctly rounded `f32` and `f64` math in pure Rust.

Every function returns the exact mathematical result rounded to nearest, ties to even. That result is unique, so it is:

- **the same bits everywhere**: on every target, with every compiler backend and optimization level, in a `const` and at run time;
- **the same bits forever**: an output changes only to fix a bug, and the changelog names the inputs affected;
- **as accurate as possible**: at most 0.5 ulp, on every input.

```rust
let y = crmath::f32::exp2(0.5); // == core::f32::consts::SQRT_2
const L: f32 = crmath::f32::log2_const(10.0); // every function has a const twin
```

The platform's math library, which `f32::exp2` and friends call, promises none of this: its results differ between vendors, between versions, and between a call LLVM folds at compile time and the same call at run time.

crmath is `no_std` and has no dependencies. Every function has a portable path built only from operations IEEE 754 defines exactly, which its `const` twin (`exp2_const`) always uses. The run-time function may also use a hardware path where the target has exactly specified instructions that make it faster: fused multiply-add and square root on AArch64, and the square root alone on x86, x86-64 and WebAssembly with `simd128`. `mul_add` also uses the fused multiply-add on x86 and x86-64 when the build enables the `fma` target feature (`-C target-cpu=x86-64-v3`, for instance). A correctly rounded result is unique, so the paths cannot disagree once each is proven. Every path is verified on its own, and all of them must reproduce the same output digests. The only `unsafe` code is one audited module of `core::arch` intrinsics.

## Status

Version 1.0 has every function of [the plan](dev/PLAN.md)'s first set, for `f32` and `f64`, each with its `const` twin (`exp_const` and so on). It also has `sqrt` and `mul_add`. IEEE 754 already requires these two to be correctly rounded, but `std` provides them only with `std`, makes `mul_add` `const` only from Rust 1.94, and leaves their NaN bits unspecified.

| Function | Verification |
|---|---|
| `f32::exp`, `f32::exp2`, `f32::exp10`, `f32::exp_m1` | all 2^32 inputs against MPFR, each path |
| `f32::ln`, `f32::log2`, `f32::log10`, `f32::ln_1p` | all 2^32 inputs against MPFR, each path |
| `f32::cbrt` | all 2^32 inputs against MPFR, each path |
| `f32::sqrt` | all 2^32 inputs against MPFR, each path |
| `f32::sin`, `f32::cos`, `f32::tan`, `f32::sin_cos` | all 2^32 inputs against MPFR, each path |
| `f32::sin_pi`, `f32::cos_pi`, `f32::tan_pi` | all 2^32 inputs against MPFR, each path |
| `f32::asin`, `f32::acos`, `f32::atan` | all 2^32 inputs against MPFR, each path |
| `f32::asin_pi`, `f32::acos_pi`, `f32::atan_pi` | all 2^32 inputs against MPFR, each path |
| `f32::sinh`, `f32::cosh`, `f32::tanh` | all 2^32 inputs against MPFR, each path |
| `f32::asinh`, `f32::acosh`, `f32::atanh` | all 2^32 inputs against MPFR, each path |
| `f32::atan2`, `f32::atan2_pi` | error analysis with a two-level accurate path and a complete [worst-case search](docs/worst-cases.md); 4 billion random pairs, 2^34 structured pairs and every pair of binade edges against MPFR, each path |
| `f32::hypot` | proof: exact decision near every midpoint; every exact and halfway result, 4 billion random pairs, 2^34 structured pairs and every pair of binade edges against MPFR, each path |
| `f32::powi` | every pair whose result is near the `f32` range (about 2^36.6) against an independent reference and MPFR, each path; exact and halfway results decided exactly |
| `f32::pow` | error analysis with a two-level accurate path; [worst cases](docs/worst-cases.md#pow), complete for small `y`, and CORE-MATH's list; every exact and halfway result near the `f32` range, 4 billion random pairs, ten exhaustive slices of 2^32 pairs and every pair of binade edges against MPFR, each path |
| `f64::exp2` | error analysis with a two-level accurate path; CORE-MATH's 77 182 worst cases, 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::log2` | error analysis with a two-level accurate path; CORE-MATH's worst cases at every scaling (69.8 million inputs), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::exp`, `f64::exp10` | error analysis with a two-level accurate path; CORE-MATH's worst cases (1 129 433 and 65 430), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::ln`, `f64::log10` | error analysis with a two-level accurate path; CORE-MATH's worst cases (134 960 and 65 528), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::exp_m1`, `f64::ln_1p` | error analysis with a two-level accurate path; CORE-MATH's worst cases (123 591 and 347 771), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::sqrt` | proof: an exact integer square root; 2^32 random inputs and about 35 000 edge inputs against MPFR, each path |
| `f32::mul_add`, `f64::mul_add` | proof: the exact result in 128-bit integers, rounded once; 2^32 random triples built to reach ties, cancellation, every alignment, overflow and underflow, and 64 000 edge triples against MPFR, each path |
| `f64::cbrt` | error analysis with an exact decision near midpoints; CORE-MATH's 106 254 worst cases, 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::sin`, `f64::cos`, `f64::sin_cos` | error analysis with a two-level accurate path; CORE-MATH's worst cases (1 975 927, 1 107 744 and 81 551 for `sincos`), 81 241 inputs nearest multiples of `pi/2` and `pi/512`, 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::tan` | error analysis with a two-level accurate path; CORE-MATH's 1 098 260 worst cases (and its lists for `sin` and `cos`), 81 241 inputs nearest multiples of `pi/2` and `pi/512`, 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::sin_pi`, `f64::cos_pi`, `f64::tan_pi` | error analysis with an exact reduction and a two-level accurate path; CORE-MATH's worst cases (74 279, 51 564 and 98 559), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::atan`, `f64::atan_pi` | error analysis with a two-level accurate path; CORE-MATH's worst cases (83 878 and 114 384), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::asin`, `f64::acos` | error analysis with a two-level accurate path; CORE-MATH's worst cases (249 134 and 264 099), 2^32 random inputs in `[-1, 1]` and about 35 000 edge inputs against MPFR |
| `f64::asin_pi`, `f64::acos_pi` | error analysis with a two-level accurate path; CORE-MATH's worst cases (58 412 and 82 380), 2^32 random inputs in `[-1, 1]` and about 35 000 edge inputs against MPFR |
| `f64::atan2`, `f64::atan2_pi` | error analysis with a two-level accurate path and exact rounding of subnormal quotients; CORE-MATH's worst cases (29 270 and 208 004 pairs), 2^32 random pairs and about 3.7 million edge pairs against MPFR |
| `f64::sinh`, `f64::cosh`, `f64::tanh` | error analysis with a two-level accurate path; CORE-MATH's worst cases (290 545, 36 692 and 31 451), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::asinh`, `f64::acosh`, `f64::atanh` | error analysis with a two-level accurate path; CORE-MATH's worst cases (1 174 907, 1 121 441 and 31 113), 2^32 random inputs and about 35 000 edge inputs against MPFR |
| `f64::hypot` | proof: exact decision near every midpoint; CORE-MATH's 33 210 worst cases, 38 million exact and halfway results, 215 million pairs near a midpoint, 2^32 random pairs and about 3.7 million edge pairs against MPFR, each path |
| `f64::powi` | error analysis with an exact decision of exact and halfway results, and `pow`'s accurate path behind it; the 880 114 of CORE-MATH's worst cases for `pow` with an integer exponent, 9.9 million exact and halfway results and their neighbours, 2^32 random pairs and about 120 000 edge pairs against MPFR, each path |
| `f64::pow` | error analysis with a two-level accurate path and an exact decision of exact and halfway results; CORE-MATH's 1 005 613 worst cases, 26 million exact and halfway results and their neighbours, 2^32 random pairs and about 147 000 edge pairs against MPFR, each path |

Per-function notes (method, error bounds, special values) are in [docs/functions](docs/functions).

## Contract

- **Correct rounding** for every input, including subnormal results.
- **Special values** follow IEEE 754-2019 §9.2 and C23 Annex F; each function documents its own.
- **NaN bits are specified.** An input NaN is returned quieted with its sign and payload kept. A domain error returns the positive quiet NaN with an empty payload (`0x7fc0_0000`, `0x7ff8_0000_0000_0000`).
- **A `const` twin for every function**, with the same result for every input.
- **Default floating-point environment**: round to nearest, no flush-to-zero, no denormals-are-zero, as Rust itself assumes. `crmath::environment_is_default()` checks it at run time.
- **Targets**: any target with IEEE binary32 and binary64 arithmetic. 32-bit x86 without SSE2 (x87 arithmetic) is refused at compile time.

## Keeping platform math out

Paste this into a crate's `clippy.toml` so a platform call cannot creep back in. It lists every `std` method crmath currently replaces. `sqrt` and `mul_add` are already correctly rounded in `std`, so leave them out if NaN bits and `no_std` do not matter to the crate.

```toml
disallowed-methods = [
    { path = "f32::exp", reason = "use crmath::f32::exp: correctly rounded, the same bits on every target" },
    { path = "f32::exp2", reason = "use crmath::f32::exp2: correctly rounded, the same bits on every target" },
    { path = "f32::exp_m1", reason = "use crmath::f32::exp_m1: correctly rounded, the same bits on every target" },
    { path = "f32::ln", reason = "use crmath::f32::ln: correctly rounded, the same bits on every target" },
    { path = "f32::log2", reason = "use crmath::f32::log2: correctly rounded, the same bits on every target" },
    { path = "f32::log10", reason = "use crmath::f32::log10: correctly rounded, the same bits on every target" },
    { path = "f32::ln_1p", reason = "use crmath::f32::ln_1p: correctly rounded, the same bits on every target" },
    { path = "f32::cbrt", reason = "use crmath::f32::cbrt: correctly rounded, the same bits on every target" },
    { path = "f32::sqrt", reason = "use crmath::f32::sqrt: the same bits on every target, NaNs included" },
    { path = "f32::mul_add", reason = "use crmath::f32::mul_add: the same bits on every target, NaNs included" },
    { path = "f32::sin", reason = "use crmath::f32::sin: correctly rounded, the same bits on every target" },
    { path = "f32::cos", reason = "use crmath::f32::cos: correctly rounded, the same bits on every target" },
    { path = "f32::tan", reason = "use crmath::f32::tan: correctly rounded, the same bits on every target" },
    { path = "f32::sin_cos", reason = "use crmath::f32::sin_cos: correctly rounded, the same bits on every target" },
    { path = "f32::asin", reason = "use crmath::f32::asin: correctly rounded, the same bits on every target" },
    { path = "f32::acos", reason = "use crmath::f32::acos: correctly rounded, the same bits on every target" },
    { path = "f32::atan", reason = "use crmath::f32::atan: correctly rounded, the same bits on every target" },
    { path = "f32::atan2", reason = "use crmath::f32::atan2: correctly rounded, the same bits on every target" },
    { path = "f32::hypot", reason = "use crmath::f32::hypot: correctly rounded, the same bits on every target" },
    { path = "f32::powi", reason = "use crmath::f32::powi: correctly rounded, the same bits on every target" },
    { path = "f32::powf", reason = "use crmath::f32::pow: correctly rounded, the same bits on every target" },
    { path = "f32::sinh", reason = "use crmath::f32::sinh: correctly rounded, the same bits on every target" },
    { path = "f32::cosh", reason = "use crmath::f32::cosh: correctly rounded, the same bits on every target" },
    { path = "f32::tanh", reason = "use crmath::f32::tanh: correctly rounded, the same bits on every target" },
    { path = "f32::asinh", reason = "use crmath::f32::asinh: correctly rounded, the same bits on every target" },
    { path = "f32::acosh", reason = "use crmath::f32::acosh: correctly rounded, the same bits on every target" },
    { path = "f32::atanh", reason = "use crmath::f32::atanh: correctly rounded, the same bits on every target" },
    { path = "f64::exp2", reason = "use crmath::f64::exp2: correctly rounded, the same bits on every target" },
    { path = "f64::log2", reason = "use crmath::f64::log2: correctly rounded, the same bits on every target" },
    { path = "f64::exp", reason = "use crmath::f64::exp: correctly rounded, the same bits on every target" },
    { path = "f64::ln", reason = "use crmath::f64::ln: correctly rounded, the same bits on every target" },
    { path = "f64::log10", reason = "use crmath::f64::log10: correctly rounded, the same bits on every target" },
    { path = "f64::exp_m1", reason = "use crmath::f64::exp_m1: correctly rounded, the same bits on every target" },
    { path = "f64::ln_1p", reason = "use crmath::f64::ln_1p: correctly rounded, the same bits on every target" },
    { path = "f64::cbrt", reason = "use crmath::f64::cbrt: correctly rounded, the same bits on every target" },
    { path = "f64::sqrt", reason = "use crmath::f64::sqrt: the same bits on every target, NaNs included" },
    { path = "f64::mul_add", reason = "use crmath::f64::mul_add: the same bits on every target, NaNs included" },
    { path = "f64::sin", reason = "use crmath::f64::sin: correctly rounded, the same bits on every target" },
    { path = "f64::cos", reason = "use crmath::f64::cos: correctly rounded, the same bits on every target" },
    { path = "f64::sin_cos", reason = "use crmath::f64::sin_cos: correctly rounded, the same bits on every target" },
    { path = "f64::tan", reason = "use crmath::f64::tan: correctly rounded, the same bits on every target" },
    { path = "f64::asin", reason = "use crmath::f64::asin: correctly rounded, the same bits on every target" },
    { path = "f64::acos", reason = "use crmath::f64::acos: correctly rounded, the same bits on every target" },
    { path = "f64::atan", reason = "use crmath::f64::atan: correctly rounded, the same bits on every target" },
    { path = "f64::atan2", reason = "use crmath::f64::atan2: correctly rounded, the same bits on every target" },
    { path = "f64::sinh", reason = "use crmath::f64::sinh: correctly rounded, the same bits on every target" },
    { path = "f64::cosh", reason = "use crmath::f64::cosh: correctly rounded, the same bits on every target" },
    { path = "f64::tanh", reason = "use crmath::f64::tanh: correctly rounded, the same bits on every target" },
    { path = "f64::asinh", reason = "use crmath::f64::asinh: correctly rounded, the same bits on every target" },
    { path = "f64::acosh", reason = "use crmath::f64::acosh: correctly rounded, the same bits on every target" },
    { path = "f64::atanh", reason = "use crmath::f64::atanh: correctly rounded, the same bits on every target" },
    { path = "f64::hypot", reason = "use crmath::f64::hypot: correctly rounded, the same bits on every target" },
    { path = "f64::powi", reason = "use crmath::f64::powi: correctly rounded, the same bits on every target" },
    { path = "f64::powf", reason = "use crmath::f64::pow: correctly rounded, the same bits on every target" },
]
```

## Repository layout

| Path | Contents |
|---|---|
| `crates/crmath` | The library. |
| `crates/verify` | Exhaustive and corpus checks against MPFR, and the search for each function's hardest inputs to round. |
| `crates/digest` | Output digests over all 2^32 inputs, or over a sample that includes each function's hardest inputs (for `f64` functions and those of two or three arguments, over a fixed corpus), compared with `goldens/` on every target and backend. |
| `crates/bench` | Throughput and latency against `std` and the `libm` crate. |
| `tools/gen` | Sollya scripts that generate every table and coefficient, and the driver that renders them as Rust. |
| `goldens` | Committed output digests, and the hardest inputs to round that the sampled digests include. |
| `docs/functions` | Per-function method, error analysis and special values. |
| `docs/mutation-testing.md` | How mutation testing is run, and what its surviving mutants are. |

## Development

```bash
cargo test                                   # unit tests, sampled digests vs goldens/, pow exact cases
cargo test --release -p crmath -- --ignored  # exhaustive integer sqrt vs hardware sqrt, atan2 path counts
cargo test --release -p crmath-digest -- --ignored  # mul_add vs mul_add_const on 2^32 random triples
cargo run --release -p crmath-digest         # all-input digests vs goldens/
cargo run --release -p crmath-digest -- --sample  # sampled digests, in seconds
cargo +nightly miri nextest run -p crmath    # Miri, one process per test (needs cargo-nextest)
```

Digests and the ignored `mul_add` test run on all cores but two; set `CRMATH_DIGEST_THREADS` to a count, or to `all`, to change that.

wasm32 has no threads, so `--via` runs a wasm build once per function, on all cores but two:

```bash
cargo build --release -p crmath-digest --target wasm32-wasip1
cargo run --release -p crmath-digest -- --via wasmtime run --dir goldens::goldens --env CRMATH_GOLDENS=goldens/f32-unary.txt target/wasm32-wasip1/release/crmath-digest.wasm
cargo run -p crmath-gen -- --check           # generated tables match their Sollya scripts (needs sollya)
cargo run --release -p crmath-bench
```

The MPFR verifier links the system's MPFR and GMP. On macOS with Homebrew:

```bash
brew install mpfr sollya
CPATH=$(brew --prefix)/include LIBRARY_PATH=$(brew --prefix)/lib cargo run --release -p crmath-verify -- exhaustive all
```

`crmath-verify -- hard-cases all` rewrites `goldens/f32-unary-hard.txt`, the inputs the sampled digests add; run it for each new function. Two-argument functions are checked with `random <count> all2`, `slices all2` and `edges all2`.

`f64` functions are checked with `random <count>`, `edges` and `worst <list>` followed by their names (`f64::exp2 f64::exp2_const`), where `<list>` is one of CORE-MATH's lists of worst cases (`src/binary64/<function>/<function>.wc` in a [CORE-MATH](https://core-math.gitlabpages.inria.fr/) checkout). `hard-cases <list> <name>` rewrites that function's lines of `goldens/f64-unary-hard.txt`, or for `atan2`, `atan2_pi`, `hypot`, `pow` and `powi` (from `pow`'s list), whose lists hold pairs, of `goldens/f64-binary-hard.txt`. `triples` and `near` check `f64::hypot` at sampled exact, halfway and near-midpoint results, and `exact` checks `f64::pow` and `f64::powi` at sampled exact and halfway results and their neighbours.

`mul_add` is checked with `random <count>` and `edges` followed by its names (`f32::mul_add f64::mul_add_const`), on the triples its digests hash.

## Third-party notices

The `f64` worst cases and the structure of `f64::exp2`, `exp`, `exp10` and `exp_m1` come from CORE-MATH, under the MIT license: see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## License

MIT OR Apache-2.0, at your option.
