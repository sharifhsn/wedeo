//! FFV1 configuration determines native sample layout before a graph is negotiated.
use oxideav_ffv1::{
    ColorspaceType, parse_configuration_record, parse_v0v1_frame_parameters, pixel_format_for,
};
use wedeo_core::{AlphaMode, Error, PixelLayout, Result, SampleDepth};

pub fn layout(bytes: &[u8], inline: bool) -> Result<PixelLayout> {
    let conf = if inline {
        parse_v0v1_frame_parameters(bytes)
    } else {
        parse_configuration_record(bytes)
    }
    .map_err(|e| Error::invalid_data("ffv1", e.to_string()))?;
    if conf.colorspace_type == ColorspaceType::Rgb
        && conf.extra_plane
        && conf.bits_per_raw_sample == 8
    {
        return Ok(PixelLayout::BGRA8);
    }
    if pixel_format_for(&conf).is_none() {
        return Err(Error::unsupported("ffv1", "unmapped native pixel format"));
    }
    let base = if conf.colorspace_type == ColorspaceType::Rgb {
        PixelLayout::GBRP
    } else if !conf.chroma_planes {
        PixelLayout::GRAY8
    } else {
        match (conf.log2_h_chroma_subsample, conf.log2_v_chroma_subsample) {
            (1, 1) => PixelLayout::YUV420P,
            (1, 0) => PixelLayout::YUV422P,
            (0, 0) => PixelLayout::YUV444P,
            _ => return Err(Error::unsupported("ffv1", "unsupported planar subsampling")),
        }
    };
    let depth = match conf.bits_per_raw_sample {
        8 => SampleDepth::U8,
        10 => SampleDepth::U10,
        12 => SampleDepth::U12,
        14 => SampleDepth::U14,
        16 => SampleDepth::U16,
        _ => return Err(Error::unsupported("ffv1", "unsupported sample depth")),
    };
    Ok(PixelLayout {
        depth,
        alpha: if conf.extra_plane {
            AlphaMode::Straight
        } else {
            AlphaMode::None
        },
        ..base
    })
}
