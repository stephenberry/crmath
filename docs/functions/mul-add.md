# `mul_add` (`f32` and `f64`)

`x * a + b` computed exactly and rounded once: the fused multiply-add, IEEE 754's `fusedMultiplyAdd`. IEEE 754 requires every conforming implementation to return these same bits, so `crmath::f64::mul_add` and `f64::mul_add` agree on every input but NaNs. crmath's exists for code without `std` and for `const` code, to specify the NaN bits, and to give targets without an FMA instruction an implementation verified with the rest of the crate rather than the platform library's. Rust never fuses `x * a + b` written out, which rounds twice.

## Method

**Portable path** (`mul_add_const`, and `mul_add` on targets without a hardware path), in `common/fma.rs`, in integer arithmetic. `f32` inputs are widened to binary64 exactly and take the same steps, with the final rounding at `f32`'s precision.

1. Special cases first: NaNs, infinities, and a zero `x` or `a`, as in the table below.
2. Write the finite, nonzero operands as `x = mx 2^ex`, `a = ma 2^ea`, `b = mb 2^eb`, with integer significands below `2^53`. The product `P = mx ma` is exact in 128 bits (below `2^106`).
3. Shift `P` and `mb` left so that the top bit of each is bit 125. `P` then has at least 20 zero bits at the bottom, and `mb` at least 73.
4. Shift the operand with the smaller exponent right by the difference `d` of the exponents. If any 1 is shifted out, set bit 0 (the sticky bit).
5. Add the two, or subtract the smaller from the larger. The sum is below `2^127`, so nothing overflows.
6. Round the sum once, to nearest with ties to even, at the format's precision or at the least subnormal, whichever is coarser. A carry out of the significand moves into the exponent field, and from the largest finite value into infinity.

**Why the sticky bit gives the right rounding.** The alignment is exact unless `d` exceeds the operand's zero bits at the bottom: more than 20 for `P`, more than 73 for `mb`. When it is not exact, the larger operand is even (its low bits are zero), so the computed sum is odd, and the exact sum lies strictly between the computed sum's two even neighbours. Every rounding boundary at a precision coarser by at least two bits is a multiple of 4, so the exact sum and the computed one round alike: this is rounding to odd. Here, `d > 20` makes the smaller operand less than `2^-20` times the larger, so the sum has at least 124 significant bits and is rounded to 53 or 24: far more than two bits are dropped.

**Why an exact zero is found exactly.** Cancellation of more than one leading bit needs `d <= 1`, where the alignment is exact. So a sum of zero is an exact cancellation, and is `+0`, as IEEE 754 specifies in rounding to nearest.

**Hardware path** (`mul_add` on AArch64, and on x86 and x86-64 built with the `fma` target feature, such as with `-C target-cpu=x86-64-v3`). `fmadd` and `vfmadd213sd`/`ss` (the form the compiler picks may differ) round once, as IEEE 754 requires. A NaN result is replaced by the NaN the contract specifies, computed from the operands with a few selects. The feature must be enabled at compile time: a `no_std` crate has no run-time feature detection, and a build without it takes the portable path. The other functions' fused multiply-add paths stay AArch64's alone, since they are verified there.

## Special values

| `x`, `a` and `b` | result |
|---|---|
| any NaN | the first NaN of `x`, `a`, `b`, quieted |
| `x * a` is `0 * inf` or `inf * 0` | the positive quiet NaN with an empty payload |
| `x * a` is infinite and `b` the opposite infinity | the same NaN |
| `x * a` is infinite otherwise | `x * a` |
| `x` and `a` finite, `b` infinite | `b` |
| `x * a` and `b` both `-0` | `-0` |
| an exact zero otherwise | `+0` |

A nonzero result that underflows to zero keeps its sign. Overflow gives an infinity of the result's sign.

## Verification

- **Against MPFR's `mpfr_fma`**, each path: 2^32 random triples per format and every triple of 40 edge values (64 000), the same triples the digests hash (`crates/digest/src/ternary.rs`). The random triples come in eight kinds, built to reach what uniform triples almost never do: the addend within a few binades of the product, at every alignment, and far beyond it; the negated product nudged by up to two units in the last place (exact and near-exact cancellation); products exactly halfway between two values of the format, with a zero or tiny addend deciding the tie; and products near the least subnormal and near the overflow threshold.
- **Run-time path against the portable path** (`cargo test --release -p crmath-digest -- --ignored`): the same 2^32 random triples and the edge triples. The portable path is integer arithmetic, the same on every target, so this extends the MPFR check to each hardware instruction: AArch64's natively, and x86-64's with FMA under Rosetta and in CI on x86-64 hardware.
- **Unit tests** in `common/fma.rs` against `std`'s `mul_add` (the hardware's on AArch64): every triple of 23 boundary values, 4 million random triples per format aimed at overlap and cancellation, and 200 000 constructed ties. Each of the rounding steps was checked to matter: removing the sticky bit, the subnormal clamp, the sign of a cancelled sum, or the tie rule makes these tests fail.
