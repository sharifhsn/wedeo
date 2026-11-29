//! hvcC and length-prefixed samples for the HEVC movie encoder.
use super::{invalid, planar_pixel_format};
use oxideav_core as ox;
use wedeo_core::*;
use wedeo_syntax::hevc::{HevcDecoderConfig, iter_annexb_nals};

pub(super) fn configure(
    p: &mut ox::CodecParameters,
    v: &VideoStreamParams,
    options: &[(&str, &str)],
) -> Result<()> {
    let sub = v.layout.subsampling;
    if v.layout.model != ColorModel::Ycbcr
        || v.layout.alpha != PixelLayout::YUV420P.alpha
        || !matches!(
            v.layout.depth,
            SampleDepth::U8 | SampleDepth::U10 | SampleDepth::U12
        )
        || !matches!(
            sub,
            Subsampling::Cs420 | Subsampling::Cs422 | Subsampling::Cs444
        )
    {
        return Err(Error::unsupported(
            "hevc encoder",
            "requires planar 8-, 10- or 12-bit YUV",
        ));
    }
    if (sub != Subsampling::Cs444 && !v.width.is_multiple_of(2))
        || (sub == Subsampling::Cs420 && !v.height.is_multiple_of(2))
    {
        return Err(Error::unsupported(
            "hevc encoder",
            "visible dimensions must align with chroma sampling",
        ));
    }
    p.pixel_format = Some(
        planar_pixel_format(v.layout).ok_or_else(|| invalid("unsupported HEVC pixel layout"))?,
    );
    if v.layout == PixelLayout::YUV420P {
        p.options.insert("mode", "inter");
        p.options.insert("gop", "48");
    } else {
        p.options.insert("mode", "intra");
        p.options.insert("ctb", "16");
    }
    for &(key, value) in options {
        match key {
            "qp" => {
                let qp = value
                    .parse::<i32>()
                    .map_err(|_| invalid("QP must be a signed integer"))?;
                let min = -6 * (i32::from(v.layout.depth.bits()) - 8);
                if !(min..=51).contains(&qp) {
                    return Err(invalid("QP outside the sample depth's range"));
                }
                // The FFmpeg frontend gives an explicit target bitrate priority over CQP.
                if v.bit_rate == 0 {
                    p.options.insert("qp", qp.to_string());
                }
            }
            "g" => {
                let period = value
                    .parse::<u16>()
                    .map_err(|_| invalid("invalid GOP length"))?;
                if period == 0 || (period != 1 && v.layout != PixelLayout::YUV420P) {
                    return Err(Error::unsupported(
                        "hevc encoder",
                        "GOP lengths above one require 8-bit 4:2:0",
                    ));
                }
                if v.layout == PixelLayout::YUV420P {
                    p.options.insert("gop", period.to_string());
                }
            }
            "bf" if value == "0" => {}
            _ => {
                return Err(Error::unsupported(
                    "hevc encoder",
                    format!("unsupported setting '{key}'"),
                ));
            }
        }
    }
    if v.bit_rate > 0 {
        p.options.insert("bitrate", v.bit_rate.to_string());
    }
    if v.avg_frame_rate.num > 0 && v.avg_frame_rate.den > 0 {
        p.options.insert(
            "fps",
            format!("{}/{}", v.avg_frame_rate.num, v.avg_frame_rate.den),
        );
    }
    for (name, code) in [
        ("colorprim", v.color.primaries as u8),
        ("transfer", v.color.transfer as u8),
        ("matrix", v.color.matrix as u8),
    ] {
        if code != 2 {
            p.options.insert(name, code.to_string());
        }
    }
    match v.color.range {
        ColorRange::Full => {
            p.options.insert("range", "full");
        }
        ColorRange::Limited => {
            p.options.insert("range", "limited");
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn movie_sample(au: &[u8], config: &HevcDecoderConfig) -> Result<Buffer> {
    let mut sample = Vec::with_capacity(au.len());
    let mut seen_picture = false;
    for unit in iter_annexb_nals(au) {
        let n = unit?;
        if matches!(n.header.nal_unit_type.code(), 32..=34) {
            if !config
                .arrays
                .iter()
                .any(|a| a.nalus.iter().any(|u| u == n.raw))
            {
                return Err(invalid(
                    "encoded parameter sets changed after the movie header",
                ));
            }
        } else {
            seen_picture |= n.header.nal_unit_type.is_vcl();
            let size = u32::try_from(n.raw.len())
                .map_err(|_| invalid("encoded HEVC NAL exceeds 32-bit length"))?;
            sample.extend_from_slice(&size.to_be_bytes());
            sample.extend_from_slice(n.raw);
        }
    }
    if !seen_picture {
        return Err(invalid("encoder returned no coded picture"));
    }
    Ok(Buffer::from_slice(&sample))
}
