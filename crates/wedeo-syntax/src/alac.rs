//! Extract ALACSpecificConfig from the transport representations accepted by
//! FFmpeg's CAF and MOV readers. A raw cookie may include channel layout data.

use wedeo_core::{Error, Result};

pub fn magic_cookie(mut data: &[u8]) -> Result<&[u8]> {
    if data.get(4..12) == Some(b"frmaalac") {
        if data.get(..4) != Some(&12u32.to_be_bytes()) || data.get(16..20) != Some(b"alac") {
            return Err(Error::invalid_data("alac", "invalid CAF ALAC cookie"));
        }
        data = &data[12..];
    }
    if data.get(4..8) == Some(b"alac") {
        let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        if !matches!(size, 36 | 60) || size > data.len() {
            return Err(Error::invalid_data("alac", "invalid ALAC atom size"));
        }
        data = &data[8..size];
    }
    match data.len() {
        24 | 48 => Ok(data),
        28 | 52 if data.starts_with(&[0; 4]) => Ok(&data[4..]),
        _ => Err(Error::invalid_data(
            "alac",
            "invalid ALAC configuration length or version",
        )),
    }
}
