//! Read the JPEG sampling ratios and COM range marker before graph negotiation.
use oxideav_mjpeg::MjpegPixelFormat as Format;
use wedeo_core::*;

pub fn signal(
    bytes: &[u8],
    format: Format,
    precision: u8,
    mut color: ColorDesc,
) -> Option<(PixelLayout, ColorDesc)> {
    if precision != 8 {
        return None;
    }
    let header = oxideav_mjpeg::inspect_jpeg(bytes).ok()?;
    let layout = match format {
        Format::Gray8 => PixelLayout::GRAY8,
        Format::Rgb24 => PixelLayout::RGB24,
        Format::YuvJ420P | Format::YuvJ422P | Format::YuvJ444P => {
            let [y, u, v] = header.components.as_slice() else {
                return None;
            };
            if (u.h_sampling, u.v_sampling) != (v.h_sampling, v.v_sampling) {
                return None;
            }
            match (y.h_sampling, y.v_sampling) {
                (h, k) if h == u.h_sampling && k == u.v_sampling => PixelLayout::YUV444P,
                (h, k) if h == 2 * u.h_sampling && k == u.v_sampling => PixelLayout::YUV422P,
                (h, k) if h == 2 * u.h_sampling && k == 2 * u.v_sampling => PixelLayout::YUV420P,
                _ => return None,
            }
        }
        _ => return None,
    };
    // FFmpeg's mjpegdec.c interprets this exact comment as studio range.
    let limited = header
        .comments
        .iter()
        .any(|c| c.bytes.split(|&v| v == 0).next() == Some(b"CS=ITU601"));
    color.range = if limited {
        ColorRange::Limited
    } else {
        ColorRange::Full
    };
    color.matrix = if layout == PixelLayout::RGB24 {
        MatrixCoefficients::Identity
    } else {
        MatrixCoefficients::Bt470bg
    };
    color.chroma_location = ChromaLocation::Center;
    Some((layout, color))
}
pub fn refine(v: &mut VideoStreamParams, bytes: &[u8]) {
    if let Ok(info) = oxideav_mjpeg::info(bytes)
        && let Some((layout, color)) = signal(bytes, info.format, info.precision, v.color)
    {
        v.layout = layout;
        v.color = color;
    }
}

/// Inspect one packet-fed JPEG before building an image sequence's video track.
pub fn parameters(bytes: &[u8]) -> Option<VideoStreamParams> {
    let info = oxideav_mjpeg::info(bytes).ok()?;
    let (layout, color) = signal(bytes, info.format, info.precision, ColorDesc::UNSPECIFIED)?;
    let mut params = VideoStreamParams::new(info.width, info.height, layout);
    params.color = color;
    Some(params)
}
