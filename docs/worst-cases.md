# Worst cases of `f32::atan2`, `atan2_pi` and `pow`

These functions take two `f32` arguments, so their 2^64 inputs cannot be enumerated. Their accurate paths follow Ziv's strategy ([`atan2`](functions/f32-atan2.md#accurate-path), [`pow`](functions/f32-pow.md#fixed-point-path)): a first level at 190 fractional bits with a proven error bound and a rounding test, and on failure a second at 382 bits that returns its nearest value. Every rounding either level decides is correct. The open question is whether some input lies so close to a midpoint between two `f32` values that the second level's nearest value is wrong.

A list of every input whose result lies within some radius of a midpoint settles it, when that radius exceeds the first level's error: an input off the list is decided by the first level, and each input on the list is checked against MPFR. This page records such lists and what makes them complete.

**Notation.** As in CORE-MATH's lists, a result has `k` identical bits after the round bit when it lies within `2^-(k + 1)` units in the last place of a midpoint. Only rounding to nearest matters here. Exact and halfway results are a separate, structured family, decided exactly by each function and checked exhaustively ([`atan2`](functions/f32-atan2.md), [`pow`](functions/f32-pow.md#exact-and-halfway-results)).

## `atan2` and `atan2_pi`: complete

`crmath-verify atan2-search f32::atan2|f32::atan2_pi <zmin> <zmax>` ([`atan2_search.rs`](../crates/verify/src/atan2_search.rs)) takes every midpoint `z` between consecutive positive `f32` values below `RN(pi)` (below 1 for the `pi` form), about 2^30 of them, and finds every pair `(y, x)` whose result lies within `2^-51.01 sin(2z)` of `z` (`2^-51.01 sin(2 pi z)/pi`).

**Why that finds them all.** By symmetry only `y > 0` matters, where the result is `atan(r)` for `x > 0` and `pi - atan(r)` for `x < 0`, with `r = y/|x|`; below `pi/2` only the first comes within the radius, and above it only the second. Either lies near `z` only if `r` lies near `T = |tan z|`. Write `T = A 2^s` with `A` in `[1, 2)`. Every ratio of two `f32` values is `(P/Q) 2^s` with integers `0 < P < 2^25` and `0 < Q < 2^24`: move the power of 2 into whichever of the two 24-bit significands keeps the quotient in `[1, 2)`. A ratio within `2^-50` of `T`, relative, has `|A - P/Q| < 2^-49 < 1/(2 Q^2)`, so by Legendre's theorem `P/Q` in lowest terms is a convergent of `A`'s continued fraction. So the convergents with denominators below 2^24 and numerators below 2^25, about 15 per midpoint, include every such ratio, and `d(tan t)/tan t = 2 dt/sin(2t)` turns the `2^-50` into the radius above. The search expands `A` from 126 bits of `T` computed at 192 (Legendre's bound has room for that), skips convergents that are no ratio of `f32` values, and measures each remaining one's result with MPFR at 192 bits.

**Results**, `bits = 44`:

| | Midpoints | Pairs found (`k >= 44`) | Largest `k` | Least radius | Time |
|---|---|---|---|---|---|
| `atan2` | 1 078 530 011 | 302 | 64 | 2^-52.92 units | 712 s |
| `atan2_pi` | 1 065 353 216 | 549 | 52 | 2^-51.01 units | 635 s |

Times are on 8 cores of a 10-core Apple M1 Max. The radius is least where `sin(2z)` is: next to `pi/2` and `pi` (`1/2` and `1`), about 2^-53 and 2^-51 units there, and about 2^-27 elsewhere.

`atan2` also has 2^23 ratios that equal a midpoint exactly: `z = (2m + 1) 2^-150` below `2^-126`, as `y = (2m + 1) 2^-149`, `x = 2` and their rescalings. They are counted apart. There `atan(z)` lies `z^3/3` below `z`, at least `2^-300` relative, which the second level (`2^-373.6`) decides; the slices (`y = 3 2^-149`) and the random pairs check many of them against MPFR.

**What it proves.** The first level's error is under 256 units of `2^-190` absolute where `|y/x| >= 2^-5 (1 - 2^-24)`, so the result is at least about `2^-5` (below that, under 2 * 256 units of the result's own scale), at most about 2^-153 units in the last place (`2^-182` absolute against units of at least `2^-29`), far inside the least radius. Every pair off the list is decided by the first level, apart from the exact ratios above. crmath matches MPFR on every pair on the list, each path (`crmath-verify worst`). With the largest `k` at 64 and 52, the first level decides those too: **`atan2` and `atan2_pi` never need the second level, except for `atan2`'s exact ratios.**

**Against CORE-MATH.** CORE-MATH's `atan2f.wc` was made the same way for `z >= 2^-7`, keeping only the last convergent; `atan2pif.wc` lists hard pairs of the `pi` form. On `z` in `[1, 2)` this search finds all 97 of `atan2f.wc`'s nearest-mode entries there, with the same counts, and 41 more from earlier convergents; on `[1/4, 1)` all but 4 of `atan2pif.wc`'s 132, and 52 more. The 4 lie next to `1/2` and `1`, where the radius drops below the `2^-45` units that `k = 44` needs. Every count compared, and every count in `[1, 2)`, agrees with mpmath at 300 bits.

## `pow`

**Tiny and huge `|y|`, analytically.** For `0 < y <= 0x1.3d46d6p-32`, `|y ln x| <= 149 y ln 2 < 2^-25` for every positive `f32` `x`, and for `-0x1.715476p-32 <= y < 0`, `y ln x` lies in `(-2^-25, 2^-24.78)`. So `x^y` lies strictly between `1 - 2^-25` and `1 + 2^-24`, the midpoints on either side of 1, and rounds to 1. For `y >= 0x1.9fe368p+30` or `y <= -0x1.62e43p+30`, every `x^y` with `|x| != 1` overflows or rounds to zero: the `x` nearest 1, `1 - 2^-24` and `1 + 2^-23`, already give `log2` of the result beyond -150 or 128. Negative `x` gives `|x|^y` or NaN.

**Small `|y|`, complete.** `crmath-verify pow-search <ymin> <ymax>` ([`pow_search.rs`](../crates/verify/src/pow_search.rs)) runs over pairs of `y` and a midpoint `m` instead of `(x, y)`. For `|y| <= 2^-14` every result lies within `e^(103.3 |y|) - 1 < 2^-7.3` of 1, so a few thousand midpoints per `y` cover its range, and each midpoint has one real preimage `x* = e^(ln(1 + u)/y)`, `u = m - 1`. `x^y` lies within `T m` of `m` only if `|x/x* - 1| < 1.01 T/|y|`, far below the spacing of the `f32` values, so only the `f32` value nearest `x*` can be hard. Stage 1 forms `x*` in binary64 from crmath's correctly rounded `f64::ln_1p`, a division and `f64::exp`, within `2^-45.2` relative, and keeps every pair it cannot rule out with an allowance of `2^-44`; stage 2 counts each kept pair's bits with MPFR at 192 bits. The cost per `y` grows with the range of its results, doubling per binade.

| `y` | Values | Midpoints | Pairs found (`k >= 44`) | Largest `k` | Time |
|---|---|---|---|---|---|
| `0x1.3d46d8p-32` to `2^-16` | 132 209 812 | 476 billion | 15 756 | 57 | 1312 s |
| `-0x1.715478p-32` to `-2^-16` | 130 504 132 | 453 billion | 15 580 | 58 | 1216 s |

crmath matches MPFR on every pair found, each path. The first level's error, `2^-151` relative, is about `2^-127` units in the last place, so it decides every other pair. With the analytic ranges, **`pow` is proven correctly rounded for `|y| <= 2^-16`, and for `|y|` beyond about `2^30.7`.**

**Larger `|y|`: CORE-MATH's list.** CORE-MATH's `powf.wc` (460 544 pairs) covers every negative `y` from `-0x1.715478p-32` and every positive `y` from `2^-16`, and `[2^-18, 2^-17)` besides, with a Lefèvre-style search (`worst.c`) for `k >= 44`; crmath matches MPFR on every entry. Its largest `k` is 58, so if the list is complete, the first level decides every pair off it. Where both run, the searches agree exactly on every negative `y` up to `2^-16` in magnitude, 16 ranges and 15 580 pairs. On `[2^-18, 2^-17)`, though, this search finds 14 genuine pairs (`k` 44 to 48, all with `x < 1` and `y` within `[0x1.553fcap-18, 0x1.61099ap-18]`, all recounted with mpmath) that the list lacks while it has their neighbours, out of 1031. So the list is not complete everywhere, and for `2^-16 < |y| < 2^30.7` it is evidence rather than proof. What remains there is the heuristic in [`pow`'s analysis](functions/f32-pow.md#fixed-point-path): about `2^64 * 2^-320` inputs are expected within the second level's error of a midpoint.

## Reproducing

```text
crmath-verify atan2-search f32::atan2 0 0x1.921fb6p+1 > atan2.wc
crmath-verify atan2-search f32::atan2_pi 0 1 > atan2pi.wc
crmath-verify worst atan2.wc f32::atan2
crmath-verify worst atan2pi.wc f32::atan2_pi
crmath-verify pow-search 0x1.3d46d8p-32 0x1p-16 > pow-small-y.wc  # one binade at a time is easier
crmath-verify pow-search -0x1p-16 -0x1.715478p-32 >> pow-small-y.wc
crmath-verify worst pow-small-y.wc f32::pow f32::pow_const
```
