//! Signal in the mandatory ProRes frame header, ahead of optional quantization matrices.
use wedeo_core::{
    AlphaMode, ColorDesc, ColorPrimaries, ColorRange, MatrixCoefficients, PixelLayout, SampleDepth,
    TransferCharacteristic,
};

pub fn picture_signal(prefix: &[u8], tag: u32) -> Option<(PixelLayout, ColorDesc)> {
    if prefix.len() < 28 || &prefix[4..8] != b"icpf" {
        return None;
    }
    let header = u16::from_be_bytes(prefix[8..10].try_into().ok()?);
    let frame = u32::from_be_bytes(prefix[..4].try_into().ok()?);
    if header < 20 || frame < u32::from(header) + 8 {
        return None;
    }
    let base = match prefix[20] >> 6 {
        2 => PixelLayout::YUV422P,
        3 => PixelLayout::YUV444P,
        _ => return None,
    };
    let depth = if matches!(&tag.to_be_bytes(), b"ap4h" | b"ap4x") {
        SampleDepth::U12
    } else {
        SampleDepth::U10
    };
    let alpha = match prefix[25] & 15 {
        0 => AlphaMode::None,
        1 | 2 => AlphaMode::Straight,
        _ => return None,
    };
    let color = ColorDesc {
        primaries: ColorPrimaries::from_cicp(prefix[22]),
        transfer: TransferCharacteristic::from_cicp(prefix[23]),
        matrix: MatrixCoefficients::from_cicp(prefix[24]),
        range: ColorRange::Limited,
        ..ColorDesc::UNSPECIFIED
    };
    Some((
        PixelLayout {
            depth,
            alpha,
            ..base
        },
        color,
    ))
}
