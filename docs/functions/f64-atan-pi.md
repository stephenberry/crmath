# `crmath::f64::atan_pi`, with `const` twin

The arctangent of an `f64` divided by pi, `atan(x)/pi`, in half-turns in `[-1/2, 1/2]`, correctly rounded to nearest, ties to even. C23 and IEEE 754-2019 call it `atanpi`; Rust's standard library has no equivalent.

Source: [`crates/crmath/src/f64/atan_pi.rs`](../../crates/crmath/src/f64/atan_pi.rs), built on the fast and accurate paths of [`atan`](f64-atan.md) in [`atan.rs`](../../crates/crmath/src/f64/atan.rs).

## Special values

| `x` | `atan_pi` |
|---|---|
| NaN | `x`, quieted |
| `±inf` | `±1/2` |
| `±0` | `x` |
| `±1` | `±1/4` |
| `\|x\| >= 0x1.45f306dc9c883p53` | `±1/2` |
| `2^53 <= \|x\| < 0x1.45f306dc9c883p53` | `±(1/2 - 2^-54)` |

For `|x| >= 2^53`, `1/2 - atan_pi(|x|) = atan(1/|x|)/pi` lies within `1/(3 pi |x|^3) < 2^-160` below `1/(pi |x|)`, which equals `2^-55`, the midpoint between `1/2` and the `f64` below it, at `|x| = 2^55/pi`. The `f64` values on either side of `2^55/pi`, `0x1.45f306dc9c882p53` and `0x1.45f306dc9c883p53`, lie `2^-52.98` and `2^-53.85` from it, relative, so the term in `|x|^-3` cannot move either across. From `2^53` on, `1/(pi |x|) <= 2^-54.65` also stays clear of the next midpoint down, `1.5 * 2^-54` below `1/2`.

`atan_pi` is odd and exact only at `x = 0` and `x = ±1`: for rational `x`, `atan(x)/pi` is rational only there (every `f64` is rational). So no result is a midpoint between two `f64` values. Results are subnormal for `|x|` below about `2^-1020.35` (`pi 2^-1022`), and `atan_pi(±2^-1074)` is `±0`, as `2^-1074/pi` lies below half the least subnormal.

## Method

1. **Branches**, on `|x|`:
   - **Fast path**, `2^-960 <= |x| < 2^53`: the fast path of [`atan`](f64-atan.md) gives `atan(|x|)` as an unnormalized double-double `v`, from its cells, its small branch (`h = |x|`, used here below `2^-27` too, where `atan` returns `x` itself) or its large branch (`pi/2 - atan(1/|x|)`).
   - **Tiny**, `0 < |x| < 2^-960`: the accurate path alone, as the fast path's exact products would leave the normal range.
   - **Large**, `|x| >= 2^53`: the constants above.
2. **Product by `1/pi`.** `v` is normalized by FastTwoSum, exactly, so `|n.lo| <= 2^-53 |n.hi|`. `n.hi INV_PI.0` by TwoProduct, exact, and the cross terms `n.hi INV_PI.1 + n.lo INV_PI.0` rounded and added to its low part; `n.lo INV_PI.1` is left out. `1/pi = INV_PI.0 + INV_PI.1` is a double-double from Sollya. With `|x| >= 2^-960`, every product stays normal.
3. **Rounding test** (`f64_if_unambiguous`) on `hi + lo` with the bound `2^-65 |hi|`, as for `atan`.
4. Where it fails, about one input in 2^11.4 (2^11.5 in the small branch, 2^11.3 in the cells, 2^11.1 in the large branch), the **accurate path** (below).

## Hardware path

The run-time function on AArch64 uses `atan`'s hardware fast path, and in the product by `1/pi` the hardware's fused multiply-add for the exact product's low part (`fma(n.hi, INV_PI.0, -hi)`) and for the cross terms (`fma(n.hi, INV_PI.1, n.lo INV_PI.0)`, one rounding fewer). Each rounds no more than the portable path's operations it replaces, so the same bound holds. The `const` twin, and the run-time function on every other target, uses the portable path. Both are correct roundings wherever the test passes, and both are verified on their own.

## Error analysis

### Fast path

With `u = 2^-53`, `R = atan(|x|)` and `c = 1/pi`:

- **`atan(|x|)`.** `v` lies within `2^-65.88 R` of `R` ([`atan`'s analysis](f64-atan.md#fast-path), which includes a margin for its own rounding test that is not needed here). Its small branch holds below `2^-27` too: the correction only shrinks, and its underflow, below about `2^-341`, costs under `2^-115 |x|`.
- **Product**, relative to `|n.hi| c`: `INV_PI.1` is under `2^-53.84 c`, so the omitted `n.lo INV_PI.1` and the rounding of `n.hi INV_PI.1` are each under `2^-106.84`; the rounding of `n.lo INV_PI.0`, `2^-106`; of the cross sum (under `2^-52.42`), `2^-105.42`; of the last sum (under `2^-51.83`), `2^-104.83`; and `INV_PI` lies within `2^-107.35` of `c`. In all under `2^-103.35`, and `|lo| < 2^-51.8 |hi|`.
- **Rounding test's margin**, `u (|lo| + err)`: under `2^-104.8 |hi|`.

The total is under `2^-65.87 R/pi`, and `|hi| >= (R/pi)(1 - 2^-51.8)`: the bound `2^-65 |hi|` covers it, with room for its own computation (exact: a power of 2 times `hi`).

The unit tests measure each path on 250 000 inputs (those of `atan`'s tests, from `2^-27` to `2^53`, and from `2^-960` up to `2^-27`) against the accurate path's 382-bit value, with the margin: the largest ratio of error to bound is 0.20.

### Accurate path

`atan`'s fixed-point value of `atan(|x|)` ([its accurate path](f64-atan.md#accurate-path), with `N = 2` limbs, 126 fractional bits, then `N = 6`, 382), multiplied by `1/pi` truncated to `N` limbs. Below `2^-5`, `atan`'s scaled branch takes every input down to the least subnormal: `|x| = X 2^-s'` with `X` in `[1/2, 1)` and `s'` up to 1073 (a subnormal significand is normalized first), and `w = X^2 2^-2s'` is then 0 once `2s'` reaches the width.

With `E = F/14 + 9` units, `atan`'s bound (18 at 126 bits, 36 at 382), the product's error is `E/pi`, plus under 2 units for the truncated `1/pi` against a value below 2, plus 1 for its own truncation: `E/pi + 3 <= E`. The code uses `E`.

**Decision.** Decided if the value and the value plus and minus the bound round to the same `f64` with no tie, with subnormal results rounded on the subnormal grid. Every value is at least `atan(2^-5)/pi > 2^-6.65`, or at least `1/(2 pi)` at its scale below `2^-5`, so at 126 bits the bound is under `2^-115.18` relative, and the first level decides every value farther than `2^-61.2` ulp from a midpoint; at 382 bits it is under `2^-370.1`. The hardest cases in CORE-MATH's list lie `2^-61.0` and `2^-60.7` ulp from a midpoint, at the first level's edge, which the second decides wherever the first does not. A subnormal result's ulp is coarser than its relative precision, which only widens the margin.

## Verification

The function has 2^64 inputs, so no exhaustive run covers it. The runs below check it against MPFR (`crmath-verify`, 53-bit precision, `mpfr_atanpi`), each path on its own.

- Every input of CORE-MATH's list of worst cases for `atanpi`, 114 384, subnormal results among them (`crmath-verify worst <atanpi.wc> f64::atan_pi f64::atan_pi_const`). No mismatch.
- 2^32 pseudo-random inputs for `atan_pi` and `atan_pi_const` (`crmath-verify random <count> ...`), in four kinds: uniform over all bit patterns, uniform in `[-1100, 1100]`, positive with a uniform exponent, and within `2^-10` of 1. No mismatch.
- About 35 000 edge inputs (`crmath-verify edges ...`): for every sign and exponent, the significands 0, 1, 2, half and the two largest (every special value, every power of 2 and its neighbours, the extreme subnormals); every integer from -1100 to 1100, its neighbours and the half above it; and the 1000 neighbours of 1 on each side. No mismatch.
- Output digests over the edges, 2^24 random inputs and the 128 hardest listed cases (`goldens/f64-unary-hard.txt`): `goldens/f64-unary.txt`. `atan_pi_const` has the digest of `atan_pi`.
- `const` evaluation of `atan_pi_const` on 8192 sampled inputs matches the run-time function (`tests/const_eval.rs`). The unit tests check the special values and the constants from `2^53` on, with the threshold `0x1.45f306dc9c883p53` and its neighbour below; MPFR's results on both sides of every threshold and branch (`2^-960`, `2^-27`, `2^-7`, `2^-5`, 1, `2^9`, `2^53`), at subnormal results and at the boundary of the normal range, and at three of CORE-MATH's worst cases, for both entry points and for the accurate path at both precisions; that the fast path's error, on each path, lies within the bound it hands the rounding test, measured against the accurate path's 382-bit value; that the 126-bit value lies within its bound of the 382-bit one, down to the least subnormal; and that the accurate path, at both precisions, gives the fast path's result wherever the fast path decides.

## Exception table

None.
