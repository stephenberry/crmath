//! `pow` on every pair whose result is exact or halfway between two `f32`
//! values, of both signs of `x`, against the exact result rounded once; and,
//! for an integer `y`, on the pairs with `x` one unit either way, which lie
//! just off a midpoint, against `powi`. These are the pairs `crmath-verify
//! exact` checks against MPFR (which adds the rest of their neighbours); here
//! they need no MPFR, since each exact result is a binary64 number and `powi`
//! is verified on its own.

use crmath_digest::{POW_F32, pow_exact_pairs};

#[test]
fn exact_and_halfway_results() {
    let pairs = pow_exact_pairs();
    assert!(pairs.len() > 500_000, "{}", pairs.len());
    for (x, y, exact) in pairs {
        let y = f32::from_bits(y);
        // A negative x has a real power only for an integer y, odd or even.
        let odd = y.fract() == 0.0 && (y / 2.0).fract() != 0.0;
        // x one unit either way, against powi, verified separately.
        if y.fract() == 0.0 && y.abs() < 64.0 {
            #[allow(clippy::cast_possible_truncation, reason = "|y| < 64")]
            let n = y as i32;
            for xn in [x - 1, x + 1, (x - 1) | 0x8000_0000, (x + 1) | 0x8000_0000] {
                let xn = f32::from_bits(xn);
                let want = crmath::f32::powi(xn, n);
                for &crmath_digest::BinaryF32 { name, f } in POW_F32 {
                    let got = f(xn, y);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{name}({xn:e}, {y:e}): {got:e}, want powi's {want:e}"
                    );
                }
            }
        }
        for (x, want) in [
            (x, Some(exact as f32)),
            (
                x | 0x8000_0000,
                (y.fract() == 0.0).then_some(if odd { -exact } else { exact } as f32),
            ),
        ] {
            let x = f32::from_bits(x);
            for &crmath_digest::BinaryF32 { name, f } in POW_F32 {
                let got = f(x, y);
                match want {
                    Some(want) => assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{name}({x:e}, {y:e}): {got:e}, want {want:e}"
                    ),
                    None => assert!(got.is_nan(), "{name}({x:e}, {y:e}): {got:e}, want NaN"),
                }
            }
        }
    }
}
