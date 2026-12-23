# crmath: correctly rounded `f32` and `f64` math in pure Rust

## Goal

Every function returns the exact mathematical result rounded to nearest, ties to even: the *correctly rounded* result. Three properties follow from that one rule, and they are the reason the library exists:

- **The same bits everywhere.** A correctly rounded result is unique, so it does not depend on the target, the compiler backend, the optimization level, inlining, or whether it was evaluated in a `const` or at run time.
- **The same bits forever.** A function's output can only change if it was wrong. Any change is a bug fix, and the changelog lists it with the inputs it affected.
- **The best possible accuracy**: at most 0.5 ulp, on every input.

The platform's math library (what `f32::sin` and friends call) promises none of these. Its results differ between vendors, between versions, and between a call LLVM folds at compile time and the same call at run time.

```rust
let s = crmath::f32::sin(x);
let p = crmath::f64::pow(x, y);
```

## Non-goals

- **Rounding modes other than nearest-even, and floating-point exception flags.** Rust assumes the default floating-point environment, so neither is observable from safe Rust.
- **Operations the hardware already does exactly.** IEEE 754 defines `+ − × ÷`, `sqrt`, `mul_add`, `floor`, `ceil`, `trunc`, `round`, `abs`, `copysign`, `min` and `max` to be exact or correctly rounded, and every conforming target agrees on them. crmath does not wrap them, except `sqrt` and `mul_add` (M12): those two are `std`-only on stable, not `const` at the MSRV, `mul_add` falls back to the platform's library on targets without an FMA instruction, and their NaN bits are unspecified. The rounding operations are exact bit manipulations that `core` will offer once its float math is stable.
- **Faster faithfully rounded variants** (error under 1 ulp but not correctly rounded). If one is ever added, it goes in its own module and is never the default.
- **SIMD versions, `f16`, and `f128`** in 1.0.

## Prior art

[CORE-MATH](https://core-math.gitlabpages.inria.fr/) is the reference for correct rounding: binary32 and binary64 functions in C, MIT licensed, with published error analyses and worst cases. crmath builds on those published methods and is tested on those worst cases.

What crmath sets out to give in one Rust crate: pure Rust, `no_std`, no dependencies, correct rounding stated per function and verified, and bits proven identical across targets.

## The contract

1. **Correct rounding.** For every input, the result is the exact real-valued function rounded to nearest, ties to even, including subnormal results.
2. **Special values** follow IEEE 754-2019 §9.2 and C23 Annex F: signed zeros, infinities, overflow to infinity, underflow, and domain errors (`ln(-1)`, `asin(2)`) returning NaN. The few cases where they disagree (`pow(1, NaN)`, `pow(NaN, 0)`, `hypot(inf, NaN)`) follow C23, and each function's docs list its own.
3. **NaN bits are specified.** Rust leaves the payload of a NaN produced by arithmetic unspecified, so no arithmetic-produced NaN may escape. An input NaN is returned quieted with its payload and sign kept (`bits | quiet_bit`). A NaN created by a domain error is the canonical positive quiet NaN (`0x7fc0_0000`, `0x7ff8_0000_0000_0000`). A two-argument function returns its first NaN argument, quieted.
4. **Every function has a `const` twin.** `exp2_const` is `exp2` as a `const fn`, with the same result for every input, so a `const` table built from crmath matches the run-time result. The plain function is not `const`, because it may use hardware instructions (FMA, round-to-integer) that a `const fn` cannot call, and stable Rust has no way to pick a different body for compile-time evaluation (`const_eval_select` is unstable). The twin uses only binary64 arithmetic, and it is what the plain function runs on targets without a hardware path.
5. **Environment.** The default floating-point environment that Rust itself assumes: round to nearest, no flush-to-zero, no denormals-are-zero. A process that changes it (some audio hosts set FTZ/DAZ on their threads) voids the guarantee. `crmath::environment_is_default()` evaluates a few sentinel operations whose results differ under a changed environment, so a caller can check it on a thread they don't control.
6. **Targets.** Any target whose `f32` and `f64` are IEEE binary32 and binary64 with round-to-nearest. A target that does float arithmetic on the x87 stack (`target_arch = "x86"` without `sse2`) is refused with `compile_error!`, because x87 rounds every operation to a wider format.

## Implementation rules

- **`#![no_std]`, no dependencies**, at build time or at run time. The verification and generation tools live in separate workspace crates that the library never depends on.
- **`unsafe` is denied everywhere except one audited module**, `common/hw.rs`, which wraps `core::arch` intrinsics. Calling an intrinsic is `unsafe` even when its target feature is enabled for the whole build, so that module carries the `unsafe` blocks, each with a `SAFETY` comment, and nothing else may. Intrinsics rather than `asm!`, so LLVM knows what they compute. Under Miri the module is compiled out.
- **A portable path per function, and hardware paths only where measured and proven.** The portable path uses only operations IEEE defines exactly, so a proof on one target holds on all of them. A hardware path (FMA where the target has it at compile time, selected by `cfg`, never by run-time detection) needs its own proof: an exhaustive run for one-argument `f32` functions, its own error analysis otherwise. It is added only where measurements show a clear gain, and every path must reproduce the same digests. A correctly rounded result is unique, so a proven hardware path cannot make targets disagree.
- **No FMA in the portable path.** `mul_add` is not in `core` on stable, and on targets without hardware FMA (baseline wasm32) it is a slow software routine. Exact products and sums use Dekker/Veltkamp splitting (`two_prod`) and Knuth's `two_sum` instead. Hardware paths use the FMA instruction directly.
- **An internal correctly rounded `sqrt`**, in integer arithmetic. `f32::sqrt` and `f64::sqrt` are `std`-only on stable, and the functions that need a square root (`asin`, `acos`, `hypot`, `acosh`) must build without `std`. A correctly rounded square root gives the same bits as the hardware's, so once `core`'s float math is stable, switching to it changes no result. The swap is verified exhaustively for `f32` and on the test corpus for `f64`.
- **Integer arithmetic for argument reduction and exactness tests.** Large-argument trig reduction (Payne–Hanek) multiplies by the bits of `2/π` in `u64`/`u128`. Detecting exact and halfway results of `pow`, `cbrt` and `hypot` is integer work too.
- **Constants as bit patterns.** Rust has no hexadecimal float literals, so every polynomial coefficient and table entry is written as `f64::from_bits(0x…)`, with a comment giving its decimal value. Every table is generated by a script in `tools/gen/` (Sollya for minimax polynomials, MPFR for tabulated values), and a test regenerates it and compares.
- **No panics.** Every function is total. Table indices come from masked bits (`(bits >> s) & 63` into a `[_; 64]`), so no index can be out of range and no bounds-check panic path exists. Clippy's `panic`, `unwrap_used`, `expect_used` and `arithmetic_side_effects` (on integer code) are denied.
- **Slow paths are `#[cold]` and `#[inline(never)]`**, so the fast path stays small enough to inline.

## Algorithm template

Every function follows the same structure, adapted from CORE-MATH's:

1. **Filter special inputs** on the bit pattern: NaN, infinities, zeros, and ranges where the answer is known in closed form (`sin(x)` rounds to `x` below a threshold, `exp(x)` overflows above one). For `f32` the exact thresholds come from an exhaustive search; for `f64` from a proof.
2. **Reduce the argument** exactly, or with a stated error: `exp(x) = 2^(k/N) · exp(r)` with Cody–Waite reduction in double-double, `sin` and `cos` by `π/2` with Payne–Hanek for large arguments, `ln` by table lookup on the leading mantissa bits.
3. **Fast path.** A minimax polynomial (Sollya's `fpminimax`) evaluated in `f64` for `f32` functions and in double-double for `f64` functions, with a proven relative error bound `ε`.
4. **Rounding test.** If `y − ε·|y|` and `y + ε·|y|` round to the same target value, that value is the correctly rounded result. Return it.
5. **Accurate path**, for the rare inputs that fail the test: double-double for `f32`, and triple-double or a 128-bit dyadic integer format for `f64`, with an error bound small enough that no input stays undecided, given the function's known worst cases. Where the worst cases are not known (the two-argument functions), the accurate path has a rounding test of its own and a second, more precise level; see Verification.
6. **Exact and halfway cases.** Transcendental functions have no nontrivial exact results at floating-point inputs (Lindemann–Weierstrass), but algebraic ones do: `cbrt(27) = 3`, `pow(x, y)` for many pairs, `hypot(3, 4) = 5`, and results exactly halfway between two floats. These are detected explicitly, because the rounding test never resolves an exact halfway value.
7. **An exception table**, only where needed: inputs where the accurate path still cannot decide, stored with their correctly rounded results from MPFR. Every entry is listed in the function's docs.

## Verification

Verification is most of the work, and it is what makes the contract worth stating.

- **Reference.** MPFR, through `rug`, in the `verify` crate. That crate may depend on C libraries; the library never does. CORE-MATH's C implementation is a second, independent reference where it exists: two correctly rounded implementations must agree on every input, so a disagreement means one of them has a bug.
- **One-argument `f32` functions: exhaustive.** All 2^32 inputs, compared against MPFR. This is a proof, not a test. It is fast enough to run for every function on every release (minutes to an hour per function on a many-core machine; record the real figures once measured).
- **Two-argument `f32` functions** (`atan2`, `pow`, `hypot`): 2^64 inputs cannot be enumerated, so each gets a written error analysis, exhaustive runs over structured subsets (every `x` against a set of `y`, every integer and dyadic `y` for `pow`, every exponent pairing for `hypot`), the known hardest-to-round inputs, and billions of random inputs against MPFR.
  - **What that proves.** A two-argument function's worst cases are not known: `atan2`'s reduce, by scale invariance, to about 2^53 significand pairs and exponent gaps, far too many for MPFR. So no exhaustive run can show that an accurate path suffices, as it does for one argument. Instead the accurate path follows Ziv's strategy: a proven error bound and a rounding test of its own, and on failure a second level at about twice the precision, which returns its nearest value. Every returned rounding is then justified by a proven bound, except for an input whose result lies within the second level's error (about 2^-373 relative for `atan2`) of a midpoint; heuristically, about 2^-280 such inputs are expected among all 2^64. `atan2` computes both levels in integer fixed-point arithmetic, from an exact rational argument.
  - **The worst-case search** ([`docs/worst-cases.md`](../docs/worst-cases.md), 2026-12-04). `atan2` and `atan2_pi`: complete, by continued fractions over every midpoint (Legendre's theorem bounds which ratios can come close), about 12 minutes each; the first level decides every input but `atan2`'s exact midpoint ratios. `pow`: complete for `|y| <= 2^-16` (a search over `y` and midpoints) and for tiny and huge `|y|` (analytically); for the other `y`, CORE-MATH's list, which lacks 14 pairs this search found in one band, so it is evidence, not proof. Lefèvre's or SLZ's algorithm could close `pow`; Lean could certify a search and Gappa could machine-check the error bounds.
- **`f64` functions**: a written error analysis per function, ideally machine-checked with Gappa as CORE-MATH does; the published worst cases for correct rounding; and large random and targeted corpora against MPFR.
- **The cross-target digest.** For each `f32` one-argument function, a hash of all 2^32 outputs (an in-house FNV or similar, no dependency) is committed under `goldens/`; for `f64` and the two-argument functions, a hash over a fixed corpus. Recomputing a digest needs only crmath, not MPFR, and takes seconds to minutes, so it runs on every target and backend:
  - x86_64 and aarch64 natively, wasm32 under wasmtime, riscv64 and i686 (with SSE2) under QEMU;
  - LLVM at `opt-level` 0 and 3, and Cranelift (`rustc_codegen_cranelift`);
  - `const` evaluation, on a sample (the const evaluator is too slow for 2^32);
  - Miri, on a sample. Miri randomizes the payload of NaNs produced by arithmetic, so it catches an arithmetic NaN escaping, the one way a function could return different bits while staying "correct".
- **Mutation testing** (`cargo-mutants`) on each function, to show the verification catches a changed coefficient, a dropped correction or a wrong threshold. First run over M0 to M5 on 2026-12-01; see `docs/mutation-testing.md`.
- **CI.** The digest matrix runs on every push, and the exhaustive MPFR runs before each release.

## API

- `crmath::f32::{sin, cos, …}` and `crmath::f64::{sin, cos, …}`: free functions named after `std`'s methods, so moving a call over is mechanical (`x.sin()` becomes `crmath::f32::sin(x)`), each with a `const` twin (`sin_const`). The module names match the primitive types, so a caller writes the path in full or imports with an alias (`use crmath::f32 as cr;`).
- `pow` takes a float exponent (std's `powf`), and `powi(x, n: i32)` is correctly rounded too, unlike std's.
- The pi-scaled functions from IEEE 754-2019 (`sin_pi`, `cos_pi`, `tan_pi`, `asin_pi`, `acos_pi`, `atan_pi`, `atan2_pi`), which compute `sin(πx)` and so on. They are exact at rational fractions of a turn and avoid the error of multiplying by an `f32` approximation of π, which is what angle code that works in turns needs.
- `sin_cos` returns both values, each correctly rounded on its own. It must never use a combined routine whose results differ from `sin` and `cos`.
- **A clippy configuration fragment** in the docs, listing every `std` float method crmath replaces as a `disallowed-methods` entry with the crmath path as its reason. A consumer pastes it into its `clippy.toml` to keep the platform's math out of a crate.
- **Later, on demand:** a `CrFloat` trait implemented for both types, for generic code. Its methods take a prefix (`cr_sin`), since inherent methods would win a name clash.

### Function set

| Group | `f32` | `f64` |
|---|---|---|
| Exponential | `exp`, `exp2`, `exp10`, `exp_m1` | same |
| Logarithm | `ln`, `log2`, `log10`, `ln_1p` | same |
| Trigonometric | `sin`, `cos`, `sin_cos`, `tan`, `sin_pi`, `cos_pi`, `tan_pi` | same |
| Inverse trigonometric | `asin`, `acos`, `atan`, `atan2`, `asin_pi`, `acos_pi`, `atan_pi`, `atan2_pi` | same |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | same |
| Algebraic | `cbrt`, `hypot`, `pow`, `powi` | same |
| Basic (M12) | `sqrt`, `mul_add` | same |
| Later | `erf`, `erfc`, `gamma`, `ln_gamma`, `rsqrt` | same |

## Repository layout

```text
crmath/
  Cargo.toml              workspace
  crates/
    crmath/               the library: no dependencies
      src/
        lib.rs
        f32/              one file per function group
        f64/
        common/           double-double, sqrt, Payne–Hanek reduction, special values, rounding test
    verify/               MPFR (rug) and CORE-MATH references, exhaustive runner, digests, corpora
    bench/                throughput and latency against std, libm and CORE-MATH
  tools/gen/              Sollya and MPFR scripts that generate every coefficient and table
  goldens/                per-function output digests
  docs/functions/         per function: method, error analysis, thresholds, exception list
```

**License:** MIT OR Apache-2.0, the Rust convention. The implementations are written from the published methods. Where one follows a CORE-MATH routine closely, its file header credits it, and `THIRD-PARTY-NOTICES.md` carries CORE-MATH's MIT notice.

## Milestones

Each milestone is done when every function in it meets the whole verification bar: exhaustive or corpus agreement with MPFR, digests identical on every target and backend in the matrix, the `const` and Miri samples passing, mutation testing run, and benchmarks recorded.

- **M0, the machinery, proven on `exp2` and `log2`.** The workspace, `common/` (double-double, the rounding test, the integer `sqrt`, special-value handling), the generators, the `verify` harness with exhaustive and digest runners, the CI matrix, and the benchmark crate. `exp2` and `log2` are the simplest functions that exercise all of it.
- **M1, `f32` exponentials and logarithms**, and `cbrt` (the first exact cases).
- **M2, `f32` trigonometry**, including Payne–Hanek reduction and the pi-scaled forms.
- **M3, `f32` inverse trigonometry**, including `atan2`, the first two-argument function.
- **M4, `f32` hyperbolics.**
- **M5, `f32` `hypot`, `pow` and `powi`**, the hardest exact and halfway cases. 1.0 was planned after M5, and in the end held until the `f64` set was done too (M11).
- **M6 onward, `f64`**, in the same order. Each function needs its written error analysis before it lands. Consider porting CORE-MATH's `f64` routines along with their proofs rather than deriving new ones: the proofs are the expensive part. M6 began as M0 did, with `exp2` and `log2` and the `f64` machinery: the `f64` rounding test, fixed-point accurate paths rounded to `f64`, the MPFR corpora (CORE-MATH's worst cases, random and edge inputs), the hard-case goldens and the corpus digests. M7, as M1 did for `f32`, adds the other exponentials and logarithms, beginning with `exp`, `exp10`, `ln` and `log10`, which share `exp2`'s tables and `log2`'s reduction, then `exp_m1` and `ln_1p`, which reuse them, and `cbrt`, which shares the logarithms' reduction and decides its rounding exactly in integer arithmetic. M8, as M2 did, adds trigonometry, beginning with `sin`, `cos` and `sin_cos`: a Cody–Waite reduction to multiples of `pi/512` below `2^20` and Payne–Hanek above, and a fixed-point accurate path that reduces with 512 bits of `1/pi`; then `tan`, the quotient of the same sine and cosine, its accurate path a scaled fixed-point division; then `sin_pi`, `cos_pi` and `tan_pi`, with an exact reduction modulo 2 onto the same tables and a scaled accurate path for tiny arguments, whose results may be subnormal. M8 done. M9, as M3 did, adds inverse trigonometry, beginning with `atan`: anchors at the centres of 256 cells of `|x|`, each a binade's sixteenth, and a reduced argument `(|x| - a)/(1 + |x| a)` in double-double, with `pi/2 - atan(1/|x|)` above them; its accurate path sums the series in fixed point from an exact rational argument, like `f32::atan2`'s. Then `atan_pi`, the same paths multiplied by `1/pi`, the accurate path alone for tiny arguments, whose results may be subnormal. Then `asin` and `acos`, from one table of `asin(sqrt t)/sqrt t` on `[0, 1/4]`, at `t = x^2` up to `1/2` and `t = (1 - |x|)/2` above; their accurate path rotates `|x|` to the nearest multiple of `pi/32` with an exact `sqrt(1 - x^2)` in fixed point. Then `asin_pi` and `acos_pi`, the same fast path multiplied by `1/pi` and combined with the exact `1/2` and 1, and the same accurate path as `m/32 ± s/pi`, extended down to subnormal arguments. Then `atan2` and `atan2_pi`, the first two-argument `f64` functions: both arguments scaled together, `atan`'s cells applied to the quotient with an exact numerator, and its fixed-point series from the exact rational quotient, with the quotients halfway between two subnormal numbers rounded exactly. M9 done. M10, as M4 did, adds the hyperbolic functions, beginning with `sinh` and `cosh`: `|x| = k ln(2)/4096 + z` with `z` in double-double, `exp`'s tables at `k` and `-k`, and the addition formulas with Taylor polynomials in `z`; their accurate path takes `e^|x|` and `e^-|x|` in fixed point, and `sinh`'s series below 1/4. `tanh` is their quotient, in double-double on the fast path and as an interval of fixed-point quotients on the accurate path. Then `asinh`, `acosh` and `atanh`, each `ln(1 + t)` with `t` formed without cancellation in double-double and `ln_1p`'s reduction, tables and polynomial, Taylor series near 0 and `ln(2|x|)` far out; their accurate path forms `t` in fixed point from the exact input and takes `ln_1p`'s fixed-point logarithm. M10 done. M11, as M5 did, adds `hypot`, `pow` and `powi`, beginning with `hypot`: both inputs scaled by one power of 2, `x^2 + y^2` exact as a sum of four binary64 numbers, its square root with one Newton step in double-double, and where the rounding test fails, an exact decision on the sign of `x^2 + y^2 - m^2` for the midpoint `m` in 128-bit integers, which settles the exact and halfway results too. Then `pow`: `ln|x|` in double-double from `ln`'s reduction and tables, its product with `y` and `exp`'s reduction, tables and polynomial, with exact and halfway results detected from the odd part of `x` and the bits of `y` and rounded once from exact integers, and a fixed-point accurate path that takes `log2` and `exp2` at 126 then 382 bits. `powi` raises `x` to `n` by binary powering in double-double with the exponent kept apart, and falls back to `pow`'s accurate path where the rounding test fails. M11 done.
- **M12, `sqrt` and `mul_add`**, so that code without `std`, and `const` code, has the two correctly rounded basic operations it lacks, with crmath's NaN bits. `sqrt` makes the internal integer square root public, with the hardware's square root on the run-time path. `mul_add` is new: the exact product of the significands in 128 bits, the addend aligned with a sticky bit, one rounding; AArch64's `fmadd` on the run-time path, and x86's `vfmadd` where the build enables `fma`. Its inputs have three arguments, so it brings a third kind of corpus, triples built to reach ties, cancellation, every alignment, overflow and underflow, hashed by the digests and checked against MPFR. M12 done.

If an early consumer needs particular functions sooner, reorder M1 to M3 (trigonometry, `pow` and `atan2` are the usual first needs). M0 stays first either way.

## Performance

- Measure against glibc, Apple's libm, the `libm` crate and CORE-MATH's C, for throughput and latency, on aarch64 and x86_64.
- Set the target after M0's first measurements rather than guessing now. The working goal: the `f32` fast path within a small factor of the platform library on typical inputs, with the slow path rare enough not to show in throughput.
- The likely costs are double-double arithmetic without FMA (most of all in the `f64` functions) and the internal integer `sqrt` until `core`'s is stable. Measure both before considering any second code path.

## Risks and open questions

- **`f64` cost.** Without FMA, the double-double arithmetic in `f64` functions may be noticeably slower than FMA-based implementations. Hardware FMA paths are now allowed; each one doubles that function's verification, and an `f64` path needs its own error analysis. x86_64 FMA paths need verifying on x86 hardware (baseline x86_64 has no FMA, so such a path applies only to builds with `target-feature=+fma` or a newer `target-cpu`).
- **`f64` proof effort** is far larger than `f32`'s exhaustive runs. Porting CORE-MATH's proven routines is the realistic route.
- **`core` float math.** Until `sqrt` (and `mul_add`) are stable in `core`, crmath carries its own `sqrt`.
- **The environment.** A process that sets FTZ/DAZ or a directed rounding mode silently voids the guarantee for any float code, crmath included. The environment check makes this testable but cannot prevent it.

## Adopting crmath in a consumer

1. Replace each platform call (`x.sin()`) with crmath's (`crmath::f32::sin(x)`). `sin_cos` replaces a paired `sin` and `cos`.
2. Paste the clippy fragment into the crate's `clippy.toml`, so a platform call cannot come back.
3. Rebless any golden or pinned output that depended on platform math once, on any machine. From then on it holds on every target and backend.
4. Results move only on a crmath bug fix, which the changelog names, so pin crmath's version exactly if a pinned output must never move without a deliberate upgrade.
