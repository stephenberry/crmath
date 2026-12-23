//! Generated tables and polynomial coefficients. Every file here is written by
//! `cargo run -p crmath-gen` from a script in `tools/gen/sollya/`, and a test
//! in that crate regenerates them and checks they match. rustfmt leaves them
//! alone, so the generator's output is the committed text byte for byte.

#[rustfmt::skip]
pub(super) mod exp2;
#[rustfmt::skip]
pub(super) mod log2;
#[rustfmt::skip]
pub(super) mod exp;
#[rustfmt::skip]
pub(super) mod log;
#[rustfmt::skip]
pub(super) mod cbrt;
#[rustfmt::skip]
pub(super) mod trig;
#[rustfmt::skip]
pub(super) mod atan;
#[rustfmt::skip]
pub(super) mod asin;
