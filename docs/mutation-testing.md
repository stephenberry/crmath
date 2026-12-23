# Mutation testing

[`cargo-mutants`](https://mutants.rs) changes the library one operator or return value at a time and runs the tests against each change. A change the tests miss either leaves every output the same, or exposes a gap in the tests.

```bash
cargo mutants -p crmath --test-package crmath --test-package crmath-digest --gitignore true -j 8
cargo mutants -p crmath --test-package crmath --test-package crmath-digest --gitignore true -j 8 --iterate
```

The oracle is `cargo test` for the library and the digest crate: the unit tests, the `const` evaluation test, the sampled digests against `goldens/` (every function's 128 hardest inputs among them), and `pow` on every exact and halfway pair. `--gitignore true` keeps `target/` and `tmp/` out of the copied trees.

A timeout under load is not a catch. With eight jobs, a test that takes 2 s alone can pass the 20 s limit, so rerun with `--iterate`, which tests only the mutants not yet caught, before counting the timeouts.

## Results

Run on 2026-12-01 over the `f32` functions:

| Outcome | Mutants |
|---|---|
| Caught by `cargo test` | 2,478 |
| Hung (an endless loop) | 13 |
| Did not compile | 142 |
| Survived | 197 |
| Total | 2,830 |

Each survivor was applied on its own and the full digests rerun for every function that can reach the changed code: all 2^32 inputs for one-argument functions, and the pair corpus for `atan2`, `hypot`, `powi` and `pow`. The `pow` and `powi` survivors were also checked against MPFR on their edge pairs, and `pow`'s on every exact and halfway pair with its neighbours. No survivor changes an output in any of these checks. They are:

- **14 in `environment_is_default`.** Its checks differ only in a non-default floating-point environment, and Rust code cannot create one without undefined behavior.
- **34 bitwise ORs of disjoint bits** turned into XORs, which compute the same value.
- **149 changes to comparisons (57), arithmetic (88) and return values (4)**, of three kinds:
  - A change at a value that never reaches it: an infinity compared with zero, a tie that an earlier branch has excluded, or a loop bound one past the last iteration that does anything.
  - A change to a range check or rounding test that only sends more inputs to the accurate path. That is a slowdown, not a wrong result, so it shows in the benchmarks rather than the tests.
  - A change deep in an accurate path, such as a dropped low-order term, that leaves it accurate enough for every input, because the proven error bounds are not tight there. For example, `powi`'s exact-result check (`exact_power`) can return `None` without changing any checked output: the double-double path seems to round exact results correctly on its own. If a proof confirms that, the check can go.

## Gaps found and closed

Ten mutants changed an output that `cargo test` did not check: five only in the full digests, and five only in MPFR's exact set. The new tests cover them:

- The portable fast paths of `atan`, `atan2` and `pow`'s `log2` are checked against their error analyses' bounds directly, at the edges of every reduction cell, rather than through final roundings.
- `sin` at `0x6916_271e`, the one input whose result needs the reduced argument's low part.
- `pow` on every exact and halfway pair, against the exact value rounded once. For integer `y`, it is also checked on the pairs with `x` one unit off, against `powi`.

The shared helpers gained direct tests:

- `dd::add` with both low parts nonzero;
- `f32_if_tested` in the subnormal and overflow ranges;
- `f32_midpoint` next to negative infinity;
- the fixed-point bit queries;
- NaN quieting of an already-quiet NaN.

## `f64` `exp2` and `log2`

Run on 2026-12-01 over `f64/` and the fixed-point and rounding code it shares with the `f32` functions (`common/fixed.rs`, `common/fixed_math.rs`, `common/round.rs`):

| Outcome | Mutants |
|---|---|
| Caught by `cargo test` | 503 |
| Hung (an endless loop) | 9 |
| Did not compile | 102 |
| Survived | 53 |
| Total | 667 |

Each survivor in the `f64` and fixed-point code was applied on its own and the full `f64` digests, CORE-MATH's worst cases for both functions (69 831 486 inputs) and, for the fixed-point code, `f32::pow`'s full digest rerun. Three changed an output, and new tests now catch 16 survivors, those three among them:

- **The fast paths' error bounds.** Zeroing `log2`'s `ERR_Z` term misrounded inputs about `2^-26` ulp from a midpoint, which the full digest and CORE-MATH's lists catch but the sampled digest cannot: its hardest cases (under `2^-50` ulp) go to the accurate path either way. Both fast paths are now checked against the 382-bit fixed-point value directly: the error must lie within the bound handed to the rounding test, with the test's margin, at the edges of every table cell, where `|z|` is tiny next to every pair of `log2`'s table factors, and at random.
- **`log2`'s fixed-point method near 1**, which a mutant applied near 4 instead: the same test covers `x` near 4.
- **The fixed-point paths' rounding test.** No known input is undecided at 126 bits, so the decision and its error bound never ran. The tests now also run both paths at one limb (62 fractional bits), where they often cannot decide, and check every decision against the 382-bit result.
- **`exp2`'s split between the normal and subnormal grids** at `e = -1022`: the tests now sample `x` within `2^-12` of -1022.
- **`round_f64` on values with fewer bits than a binary64 significand.**

Six more survivors now time out under load, because they send many more inputs to the accurate path, which the new tests run more of; none changes an output. The 31 left change no output either:

- **11 bitwise ORs of disjoint bits** turned into XORs.
- **7 comparisons in code the `f32` functions share and this work did not change**: the `f32` rounding tests, `fixed::less` and `fixed::shr`.
- **13 that only send more inputs to a slower path, or loosen a bound that is not tight**: a larger bound in `exp2`'s fast path or its subnormal rounding, or a smaller one by `2^-103`; `exp2`'s threshold for `|x| < 2^-54` moved (the general path also returns 1); `log2`'s relative bound divided by `|v|`, still above the tables' error; `log2`'s fixed-point anchor taken by truncation instead of rounding, or its near-1 method skipped (still accurate); and the fixed-point bounds `5F/4 + 16` and `F/2 + 16` shrunk below their proofs but above the errors that occur.

Rerun over `f64/exp.rs` and `f64/log.rs` after the AArch64 FMA paths and `log2`'s integer second index: 263 caught, 1 hung, 62 did not compile, 22 survived. None is in the hardware paths' arithmetic. Twenty are the survivors above, and two are new, neither changing an output: an OR of disjoint bits in the second index, and a larger `ERR_REL_HW`, which only sends more inputs to the accurate path.

## `f64` `exp`, `exp10`, `ln` and `log10`

Run on 2026-12-01 over `f64/exp.rs` and `f64/log.rs`: 448 caught, 1 hung, 97 did not compile, 30 survived. Five survivors changed `exp10`'s table of exact powers of ten (no lookup, or a wrong index) without changing an output: the general path rounds `10^1` to `10^22` correctly, and `10^23`, a tie, by the direction of its 382-bit truncation. A test now checks the table lookup directly and catches them. None of the 25 left changes an output:

- **8 bitwise ORs of disjoint bits** turned into XORs.
- **15 that only send more inputs to a slower path, or loosen or tighten a bound that is not tight**: the hardware paths' relative bounds for `log2`, `ln` and `log10` made huge; the relative bounds of `exp`'s fast path divided by `v`, in `(1/2, 2)`, and of `log2`'s and `log10`'s divided by `|v|`, still above the tables' error; the subnormal rounding skipped, or its bound loosened, or tightened by `2^-103`; and, as in the earlier run, the fixed-point bound `F/2 + 16` shrunk, `log2`'s fixed-point anchor truncated and its near-1 method skipped.
- **A shift in `exp2_fixed_value`'s branch for `|x| >= 2^52`**, which the general path never reaches.
- **The sign of the degree-6 term** in the logarithms' tail: at `|z| < 2^-12.68` it moves the value by at most `2^-64.5 |z|` (for `log2`), and the errors stay inside the bounds, which the tests check against the 382-bit value.

## `f64` `exp_m1` and `ln_1p`

Run on 2026-12-02 over the new code in `f64/exp.rs`, `f64/log.rs` and `common/fixed.rs` (`exp_m1`, `ln_1p` and their helpers, the shared `log2_from_ratio`, `near_one` and `log2_fixed_value`, and `fixed::div`): 291 caught, 6 hung, 36 did not compile, 30 survived. None changes an output:

- **16 that change only a boundary or a choice between correct paths**: which inputs take the `2^-14` and `2^-13` shortcuts (the general paths give the same `z` there), `<` against `<=` at `2^-53`, at `1/4` (series or `e^x`), at the thresholds, where `e = 1022` or `q + 52 = 0` or the normalization shift is 0, and a fourth subtraction in `fixed::div`, unreachable while `a < 4 b`.
- **4 bitwise ORs of disjoint bits** turned into XORs.
- **6 that only send more inputs to a slower path, or loosen or tighten a bound that is not tight**: `exp_m1`'s small-path bound made huge or divided by `|x|`; the series bound for negative `x` doubled, or shrunk from `F/2 + 4` units to 4 (applied on its own, CORE-MATH's 123 591 worst cases and the full digests still match); and the near-1 scaling skipped, as in the earlier runs, which only leaves the 126-bit level undecided.
- **`2^-1022` replaced by 0 in `ln_1p`'s remainder for `e = 1023`**, a term `2^-1023` far below the result's precision.
- **The sign of `zl`'s cross term in `exp_m1`'s tail**, which moves the value by at most `u zh^2`, about `0.17 * 2^-64 |z|`, inside the proven bound.
- **2 in `log2_fixed_value`**, survivors of the earlier runs: an OR of disjoint bits and a shift on the branch for `|x| >= 2^52` that does not occur.

## `f64` `cbrt`

Run on 2026-12-02 over `f64/cbrt.rs`: 92 caught, 2 hung, 21 did not compile, 4 survived. None changes an output:

- **3 bitwise ORs of disjoint bits** turned into XORs, in the scaling's sign and in the exact decision's significand; the two that hung are the same kind, in the exact decision, and only ran past the time limit under load.
- **`zl`'s linear term** subtracted instead of added, or multiplied by 3 instead of `c1`: it moves the value by at most `0.83 * 2^-64 |hi|`, which with the proven `0.80` stays inside the bound `2^-63 |hi|`, so the rounding test still decides correctly.

## `f64` `sin`, `cos` and `sin_cos`

Run on 2026-12-02 over `f64/trig.rs`: 231 caught, 39 did not compile, 16 survived (counting a rerun after a unit test of the accurate path's rounding decision caught 5 more). None changes an output:

- **6 bitwise ORs of disjoint bits** turned into XORs.
- **4 comparisons where `<` and `<=` agree**: the rare-input test, the sign of the 128-bit fraction (0 gives the same zero either way), a word index into `1/pi` whose word 0 is 0, and which inputs `sin_cos_const` sends to `x` and `cos`, where the general path also returns `x`.
- **1 more on that shortcut** (`<` against `==`), for the same reason.
- **2 that make the large-input reduction's absolute bound `2^-134` almost 0**: for `|x| >= 2^20`, `|sin x|` and `|cos x|` are above `2^-62` (the closest doubles to multiples of `pi/2`), so that error is below `2^-72 |result|`, inside the slack of the relative bound.
- **The sign of `rh rl` in the cosine part**, which moves the value by about `2^-68.7 |result|`, inside the proven bound.
- **2 that only defer more inputs to the accurate path**: the relative bound divided by `|hi| <= 1` instead of multiplied, and the accurate path's bound raised from `F/2 + 24` units to `2F + 24`, which still decides at 382 bits.

## `f64` `tan`

Run on 2026-12-02 over `f64/tan.rs`, and over the parts of `f64/trig.rs` that `tan` shares with `sin` and `cos` (the reduction of the accurate path and its rounding decision): 109 caught, 16 did not compile, 3 survived (counting a rerun after two unit tests caught 5 more, for the accurate path's scaling and its bound near the zeros and poles). None changes an output:

- **2 bitwise ORs of disjoint bits** turned into XORs, in `trig.rs`, the survivors of the run for `sin` and `cos` moved into the shared helpers.
- **`s > 0` against `s >= 0`** in the shift of the accurate path's bound, which gives 0 either way at `s = 0`.

## `f64` `sin_pi`, `cos_pi` and `tan_pi`

Run on 2026-12-02 over `f64/trig_pi.rs`: 200 caught, 23 did not compile, 10 survived (one a timeout under load). Over the helpers it shares with `sin`, `cos` and `tan` (the accurate paths at a given phase, and the series with a scaled square): 34 caught, 11 did not compile, none survived. Two survivors showed that `cos_pi`'s branch for `|x| < 2^-29` was redundant, as the branch for integers from `2^52` up returns 1 there too, and it was removed. The other 8 change no output:

- **3 bitwise ORs of disjoint bits** turned into XORs, among them the timeout.
- **`1 << 52` against `1 >> 52`** in the reduction modulo 2, whose mask keeps at most 11 bits, never the implicit one.
- **2 comparisons where `<` and `<=` agree** on the rare inputs of `sin_pi` and `tan_pi`: the threshold itself never takes the rare path.
- **2 more at `2^-24`**, which send that one input to the tiny arguments' accurate path instead of the general one; both decide it.

## `f64` `atan`

Run on 2026-12-02 over `f64/atan.rs`, and over the arctangent series it shares with `f32::atan2` in `common/fixed_math.rs`. In `atan.rs`: 146 caught, 10 did not compile, 11 hung and 9 survived, after a rerun of the timeouts with a 600 s limit. In the series: 8 caught, 1 survived. The hung mutants corrupt the rational argument of the accurate path (its significand, exponent or sign) and leave the series summing powers that never reach zero. Five mutants first showed gaps, now closed by two tests:

- **`round(16/|x|)` taken as `q - 1/2` or `q/2`**, in the accurate path above 1. The anchor is then one off, and the series still converges to a correct value at the precisions tested. A test now checks that the rational argument is exact and within `2^-5 (1 + 2^-48)`.
- **The series' error bound replaced by 0, 1, or `F mod 14 + 2`.** The bound is a worst case that the end-to-end tests never approach. A test now measures the series at 126 bits against 382, with `w` up to the top of its range and every low bit set, and checks that the largest error exceeds 2 units.

The 10 survivors change no output:

- **3 bitwise ORs of disjoint bits** turned into XORs: the anchor's half bit, and the implicit bit of the significand (twice, as two functions rebuild it).
- **3 comparisons where `<` and `<=` agree**: the rare inputs, which never include the threshold itself, and the thresholds at `2^-7` and `2^-5`, where both branches decide the one input that moves.
- **2 changes to the clamp** of the anchor's index (`k > 16` to `>=` or `==`), which gives the same index for every `k <= 16`.
- **The fast path's bound `2^-65 |hi|` as `2^-65/|hi|`**, still above the error analysis' bound in every branch (`|hi| < 2^-7` where the bound is tightest, `|hi| < pi/2` elsewhere), so only more inputs take the accurate path.
- **The series' bound as `F * 14 + 2`** (in `common/fixed_math.rs`): the 126-bit level never decides, and the 382-bit level, still well within its precision, decides every input.

## `f64` `atan_pi`

Run on 2026-12-03 over `f64/atan_pi.rs`, and over `fixed_atan` in `f64/atan.rs`, which now also takes subnormal inputs. In `atan_pi.rs`: 49 caught, 8 did not compile and 2 survived. In `fixed_atan`: 13 caught, 4 did not compile and 4 survived, all among `atan`'s survivors above. None hung. The 2 new survivors change no output:

- **A comparison where `<` and `<=` agree**: the rare inputs below `2^-960`, which never include the threshold itself.
- **The fast path's bound `2^-65 |hi|` as `2^-65/|hi|`**, as in `atan`: with `|hi| < 1/2`, it stays above the bound of the error analysis, so only more inputs take the accurate path.

## `f64` `asin` and `acos`

Run on 2026-12-03 over `f64/asin.rs`, and over the arcsine series and the square root that `common/fixed_math.rs` gains for it. In `asin.rs`: 181 caught, 24 did not compile, 4 hung and 4 survived. In `fixed_math.rs`: 19 caught, 1 survived. The hung mutants leave the accurate path's anchor at 0 for every input, or corrupt the significand, and the series then sums terms that shrink too slowly to finish. The 5 survivors change no output:

- **A bitwise OR of disjoint bits** turned into an XOR: the implicit bit of the significand.
- **2 changes to the clamp** of the table's row (`j > 32` to `>=` or `==`), which gives the same row for every `j <= 32`.
- **The branch at `|x| = 1/2` taken as `>=`**, in the portable path: both regions give the correctly rounded `asin(1/2)`, the one input that moves.
- **The square root's Newton loop run while `bits <= F + 8`** (in `common/fixed_math.rs`): `bits` is odd and `F + 8` even, so the loop stops at the same step.

## `f64` `asin_pi` and `acos_pi`

Run on 2026-12-03 over `f64/asin_pi.rs`, and over the functions of `f64/asin.rs` that the `pi` forms changed or extended: `fixed_result`, `fixed_parts` (now down to subnormal inputs) and `combine`. In `asin_pi.rs`: 38 caught, 8 did not compile and 1 survived. In `asin.rs`: 38 caught, 11 did not compile, 4 hung and 1 survived; the hung mutants are those of `asin`'s run above. The 2 survivors change no output:

- **The branch at `|x| = 1/2` taken as `>=`**, as in `asin`: both regions give the correctly rounded `asin_pi(1/2)`, the one input that moves.
- **A bitwise OR of disjoint bits** turned into an XOR: the implicit bit of the significand.

## `f64` `atan2` and `atan2_pi`

Run on 2026-12-03 over `f64/atan2.rs`: 183 caught, 34 did not compile, 1 hung and 13 survived. The hung mutant corrupts the significand in `sig_exp`, and the accurate path's series then never finishes. Two mutants first showed gaps, now closed by two tests:

- **The numerator's low part subtracted instead of added**, in the portable cell branch. `u - a v` fits one binary64 number except where `v` lies within about 2^-47 of 2 and `u/v` at the lower edge of a cell, which random pairs never reach. A test now builds such pairs and checks the fast path's bound on them.
- **The fast path's bound `2^-65 |hi|` as `2^-65/|hi|`**. Unlike `atan`'s, it falls below the error analysis' bound for `|hi|` above 1, up to `pi`, but the inputs that would misround are too rare to meet. A test now calls the rounding test at values a quarter of the bound from a midpoint.

The 11 survivors change no output:

- **4 bitwise ORs of disjoint bits** turned into XORs: the implicit bit of the significand, the scaled numbers' exponent fields, and the sign of a subnormal quotient.
- **The swap at `|y| = |x|` taken as `>=`**: `pi/2 - pi/4` and `pi/4` round alike.
- **The far branch taken from a gap of 958 rather than 959**: it rounds correctly at that gap too.
- **The small branch taken at `u/v = 2^-7`**: both branches decide the one quotient that moves.
- **2 changes to `scale_of` at `small = big`** (`<` to `<=` or `==`): the quotient `X 2^-s` keeps its value, normalized one bit off, well within the accurate path's precision.
- **2 changes to the clamp** of the anchor's index (`k > 16` to `>=` or `==`), which gives the same index for every `k <= 16`.

## `f64` `sinh` and `cosh`

Run on 2026-12-03 over `f64/hyperbolic.rs`: 187 caught, 16 did not compile and 10 survived. Three showed gaps, now closed by two tests:

- **The fast path's bound `2^-73 |S|` as `2^-73/|S|`**. It falls below the error analysis' bound for `|S|` above 2.2, up to 4, but stays above the largest error measured. A test now calls the rounding test at values a quarter of the bound from a midpoint.
- **`sinh`'s series taken only at exactly 1/4, and its bound `2 (F/3 + 2) + 1` as `2 (3F + 2) + 1`**. Both keep every result correct: the exponentials' value and the wider interval are still proven, only less precise. A test now checks the accurate path's widths, relative to its values, against the analysis' bounds. It found two of them stated too tight, `cosh`'s at 126 bits (2^-112.48, not 2^-112.5) and the series' at 382 (2^-373.98, not 2^-374); the analysis now gives 2^-112.4 and 2^-373.9, and, with a tighter floor on `W - P`, 2^-111.4 and 2^-367.4 for `sinh`'s exponentials.

The 7 survivors change no output:

- **4 bitwise ORs of disjoint bits** turned into XORs: the implicit bit in the series, and the sign on a positive result in `finish`, `fixed_value` and `special`'s infinity.
- **The `2^-128` clamp in `exponents` at `d = -128`** (`<` to `<=`): the same power.
- **`special`'s tiny branch at `|x| = 2^-26`** (`<` to `<=`): `2^-26` takes the general path and never reaches it.
- **`sinh`'s series at exactly 1/4** (`<` to `<=`): the series' bound holds there too.

## `f64` `tanh`

Run on 2026-12-03 over the functions in `f64/hyperbolic.rs` that `tanh` added or changed (its own, and the reduction it shares with `sinh` and `cosh`): 55 caught, 2 did not compile and 5 survived. One showed a gap, now closed:

- **The fast path's bound `2^-73 |q|` as `2^-73/|q|`**. As `|q| < 1`, the bound only grows, so no result changes, but quotients below about `2^-10` all take the accurate path. The test that calls the rounding test near a midpoint now includes a quotient near `2^-20`, which the fast path must decide.

The 4 others change no output:

- **3 bitwise ORs of disjoint bits** turned into XORs: the sign on a positive result in `tanh_finish`, `tanh_fixed_value` and `tanh_special`'s `±1`.
- **`tanh_special`'s tiny branch at `|x| = 2^-27`** (`<` to `<=`): `2^-27` takes the general path and never reaches it.

## `f64` `asinh`, `acosh` and `atanh`

Run on 2026-12-03 over `f64/inv_hyperbolic.rs` and the functions of `f64/log.rs` it added (the double-double reductions of `1 + t`, `ln_1p_fixed_of` and the shared tail of the fixed-point logarithm): 260 caught, 14 timed out, 24 did not compile and 22 survived. The timeouts are mostly mutants that break the fixed-point path's arithmetic (a zero significand, a zero normalization), on which the tests hang. Five survivors showed gaps, now closed:

- **Bounds handed to the rounding test made looser**: the series' `2^-76` as `2^76`, its `err` as `2^-76 + a` or `2^-76/a`, and `half`'s bound doubled instead of halved for `atanh`. No result changes, but the fast path decides far fewer inputs, or none in the series. A test now requires the fast path to decide all but one input in 64 in each branch (the series, the logarithm of `1 + t` and the large inputs) of each function, and another checks `half` directly.
- **The 126-bit decision with `||` for `&&`**, which would accept an interval that straddles a rounding boundary. The module now takes `trig.rs`'s tested `round_within` instead of its own copy.

The 17 others change no output:

- **The `a^7` coefficients** (`-5/112` and `1/7`) altered or of the other sign: the term is under `2^-80.8 a`, within the bound's slack.
- **The series' and the large inputs' thresholds** moved by one input (`<` to `<=`, `==`) or the series removed: both branches are correct on either side of `2^-13` and `2^28`; the series is the faster one.
- **`acosh_fixed_t`'s branch for `d < 1` taken at `d` in `[1, 2)`** (`<` to `<=`): its derivation holds there too.
- **4 bitwise ORs of disjoint bits** turned into XORs: the sign on a positive result and the implicit bit of the significand.
- **`rare`'s tiny branch for `atanh` at `2^-27`** (`<` to `<=`): `2^-27` takes the general path and never reaches it.

## `f64` `hypot`

Run on 2026-12-04 over `f64/hypot.rs`: 73 caught, 7 did not compile and 10 survived. Three of the survivors first timed out under load and pass every test of the library when rerun alone. None showed a gap. The 10 survivors change no output:

- **5 bitwise ORs of disjoint bits** turned into XORs: the exponent fields of the scaled `u` and `v`, and the implicit bits of both significands and of the midpoint.
- **2 of `rare`'s NaN checks at `INF`** (`>` to `>=`): an infinity returned just before.
- **`decide`'s `t < 0` taken at `t = 0`** (`<` to `<=`): the rounding test accepts every `t = 0`, so `decide` never sees one.
- **`decide`'s `sum > m2` as `>=`**: it is reached only where `sum != m2`.
- **The far branch taken from a gap of 27** (`>` to `>=`): it returns the larger input `u`, which is the correctly rounded result there too, as `u` lies in `[2^e, 2^(e+1))` and `v` below `2^(e-26)`, so `hypot - u < v^2/(2u) < 2^(e-53)`, half a unit of `u`.

## `f64` `pow` and `powi`

Run on 2026-12-04 over `f64/pow.rs` and `f64/powi.rs`: 308 caught, 30 did not compile, 7 timed out and 46 survived. Of those 53, the new tests below now catch 26, 2 went with the code they mutated, and 25 change no output.

Eight, in six places, showed gaps that could change a result:

- **The `|t|` term of `pow`'s fast-path bound** zeroed (`2^-75` as `0`): the measured errors stay far below the analysis' worst case, so no test saw it, but rare inputs at large `|t|` would misround. A test now checks the bound handed to the rounding test against the analysis' directly.
- **The `z^7` coefficient of the logarithm as 7** for `1/7`: an error near `2^-73.3` relative in the cell around 1, where `|z|` is largest, which the tests' pairs near 1 (within `2^-33`) never reached. They now spread over 32 binades up to `2^-12`.
- **`odd_power` refusing `n = 34`** (`>` to `>=` or `==`), which loses `3^34`, a tie, to the fixed-point path. A test now checks `odd_power` at its limits and `pow(3 2^e, 34)`.
- **`exact_power` taking roots for negative `y`** (`||` to `&&`), which would return `N^Y` for `N^-Y` wherever the fast path fails. A test now checks the accurate path against the fast path on perfect powers to negative fractional exponents.
- **`powi`'s bound `(|n| + 2) 2^-103` as `(|n| - 2) 2^-103`**, below the analysis' for `|n| < 23`. The bound is now a function of its own, `relative_bound`, checked against the analysis.
- **`powi`'s range check without its margin**, which could send results just above `2^-1075`, within the check's rounding error of `2^-10` in the exponent, to zero instead of `2^-1074`. A test now checks the range classification at its edges.

Seven more corrupt helpers in ways `pow` and `powi` never reach today, but their documented contracts cover; tests now pin `odd_parts` on subnormal inputs (through the accurate path), `round_exact` at scales far out and `clamp_scale`. Ten more change `powi`'s range gap so that fewer inputs exit early: slower, not wrong, and now pinned by the range test. One timeout, in `wide_shl`, was load. Two timeouts were in `pow_fixed`'s interval decision (`&&` to `||`), which now uses `trig.rs`'s tested `round_within` instead of its own copy.

The 25 survivors change no output:

- **6 bitwise ORs of disjoint bits** turned into XORs, or the reverse: the implicit bit and the sign on a nonnegative result.
- **3 comparisons at a value an earlier branch has returned on** (`>` to `>=`): `|x| = 1` in `huge` and `special`, `n = 0` in `powi`'s `rare`.
- **4 clamps at their exact limit** in `round_exact` and `clamp_scale`.
- **5 of `exact_power`'s shortcuts** on `y` (`fy > 11`, `f > 5`), which only skip work: a larger integer `y` never comes near a midpoint inside the range, and no fifth-level root gives a tie (`3^33` has 53 bits).
- **The `z^7` coefficient as 1** for `1/7`: the term stays under `2^-76.3` relative, within the bound's slack.
- **A larger buffer** (`WIDE` as `MAX_LIMBS * 2`) and **one more empty iteration** of `wide_shr`.
- **`powi`'s range gap ordered at 0** (`<` to `<=`), the same interval.
- **2 changes to `finish`'s zero exit** (`<` to `<=` or `==`): below it, `round_fast`'s subnormal rounding gives zero too.
- **`relative_bound` as `2 |n| 2^-103`**, which still covers the analysis.
