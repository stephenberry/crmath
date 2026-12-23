//! NaN results, as the crate's contract specifies them.
//!
//! Rust leaves the payload of a NaN produced by arithmetic unspecified, so no
//! function may return one: an input NaN is passed through [`quiet_f32`], and
//! a domain error returns the canonical [`F32_DOMAIN_NAN`].

/// The NaN returned on a domain error: positive, quiet, empty payload.
pub(crate) const F32_DOMAIN_NAN: f32 = f32::from_bits(0x7fc0_0000);

/// The NaN returned on a domain error: positive, quiet, empty payload.
pub(crate) const F64_DOMAIN_NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

/// `x` with its quiet bit set; sign and payload kept. Only for NaN `x`.
pub(crate) const fn quiet_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() | 0x0040_0000)
}

/// `x` with its quiet bit set; sign and payload kept. Only for NaN `x`.
pub(crate) const fn quiet_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quieting_keeps_sign_and_payload() {
        // Signaling in, quiet out; quiet in, unchanged.
        assert_eq!(
            quiet_f32(f32::from_bits(0xff80_0001)).to_bits(),
            0xffc0_0001
        );
        assert_eq!(
            quiet_f32(f32::from_bits(0x7fc0_0005)).to_bits(),
            0x7fc0_0005
        );
        assert_eq!(
            quiet_f64(f64::from_bits(0xfff0_0000_0000_0001)).to_bits(),
            0xfff8_0000_0000_0001
        );
        assert_eq!(
            quiet_f64(f64::from_bits(0x7ff8_0000_0000_0005)).to_bits(),
            0x7ff8_0000_0000_0005
        );
    }
}
