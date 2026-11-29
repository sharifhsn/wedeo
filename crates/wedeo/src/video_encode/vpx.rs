//! Options for native constant-quality VP8 and VP9 output.
use super::invalid;
#[cfg(feature = "vp9-encode")]
use super::planar_pixel_format;
use oxideav_core as ox;
use wedeo_core::*;

fn gop_length(value: &str) -> Result<u32> {
    value
        .parse()
        .ok()
        .filter(|g| *g > 0)
        .ok_or_else(|| invalid("GOP length must be a positive integer"))
}
fn crf(value: &str) -> Result<u8> {
    value
        .parse()
        .ok()
        .filter(|q| *q <= 63)
        .ok_or_else(|| invalid("CRF must be in 0..63"))
}
#[cfg(feature = "vp8-encode")]
pub(super) fn vp8_encoder(params: &ox::CodecParameters) -> ox::Result<Box<dyn ox::Encoder>> {
    // A one-picture window has one visible packet per submission and no
    // invisible anchor to drain. The backend keeps its reconstructed references.
    let config = oxideav_vp8::Vp8EncoderConfig {
        qindex: params
            .options
            .get("qindex")
            .and_then(|s| s.parse().ok())
            .unwrap_or(24),
        golden_interval: params
            .options
            .get("gop")
            .and_then(|s| s.parse().ok())
            .unwrap_or(48),
        lookahead_window: 1,
        alt_ref_interval: 0,
        ..Default::default()
    };
    oxideav_vp8::make_encoder_with_config(params, config)
}

#[cfg(feature = "vp8-encode")]
pub(super) fn configure_vp8(
    params: &mut ox::CodecParameters,
    v: &VideoStreamParams,
    options: &[(&str, &str)],
) -> Result<()> {
    if v.layout != PixelLayout::YUV420P || v.bit_rate != 0 {
        return Err(Error::unsupported(
            "vp8 encoder",
            "requires 8-bit YUV420P and constant quality",
        ));
    }
    params.pixel_format = Some(ox::PixelFormat::Yuv420P);
    for &(key, value) in options {
        match key {
            "g" => {
                let g = gop_length(value)?;
                params.options.insert("gop", g.to_string());
            }
            "crf" => {
                let q = crf(value)?;
                params
                    .options
                    .insert("qindex", (u16::from(q) * 127 / 63).to_string());
            }
            "bf" if value == "0" => (),
            _ => {
                return Err(Error::unsupported(
                    "vp8 encoder",
                    format!("unsupported option '{key}'"),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "vp9-encode")]
pub(super) fn configure_vp9(
    params: &mut ox::CodecParameters,
    v: &VideoStreamParams,
    options: &[(&str, &str)],
) -> Result<Option<u32>> {
    let mut gop = None;
    if v.bit_rate != 0 {
        return Err(Error::unsupported(
            "vp9 encoder",
            "target bitrate control is unsupported",
        ));
    }
    let mut quality = None;
    let mut lossless = None;
    let mut profile = None;
    for &(key, value) in options {
        match key {
            "g" => {
                let g = gop_length(value)?;
                gop = Some(g);
            }
            "crf" => quality = Some(crf(value)?),
            "lossless" => {
                lossless = Some(match value {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(invalid("invalid VP9 lossless switch")),
                })
            }
            "profile" => {
                profile = Some(
                    value
                        .parse::<u8>()
                        .map_err(|_| invalid("invalid VP9 profile"))?,
                )
            }
            "bf" if value == "0" => (),
            _ => {
                return Err(Error::unsupported(
                    "vp9 encoder",
                    format!("unsupported option '{key}'"),
                ));
            }
        }
    }
    let lossless = lossless.unwrap_or(quality.is_none_or(|q| q == 0));
    let layout = v.layout;
    if lossless && layout != PixelLayout::YUV420P {
        return Err(Error::unsupported(
            "vp9 encoder",
            "lossless mode requires 8-bit yuv420p",
        ));
    }
    if layout.model != ColorModel::Ycbcr
        || layout.alpha != AlphaMode::None
        || !matches!(
            layout.subsampling,
            Subsampling::Cs420 | Subsampling::Cs422 | Subsampling::Cs444
        )
        || !matches!(
            layout.depth,
            SampleDepth::U8 | SampleDepth::U10 | SampleDepth::U12
        )
    {
        return Err(Error::unsupported(
            "vp9 encoder",
            "requires planar 8-, 10- or 12-bit YUV",
        ));
    }
    let actual_profile = u8::from(layout.subsampling != Subsampling::Cs420)
        + 2 * u8::from(layout.depth != SampleDepth::U8);
    if profile.is_some_and(|p| p != actual_profile) {
        return Err(invalid("VP9 profile conflicts with the input pixel format"));
    }
    params.pixel_format =
        Some(planar_pixel_format(layout).ok_or_else(|| invalid("unsupported VP9 pixel layout"))?);
    params.options.insert("lossless", lossless.to_string());
    if !lossless {
        let q = quality.map_or(110, |q| (u16::from(q) * 255 / 63).max(1));
        params.options.insert("q", q.to_string());
    }
    Ok(gop)
}
