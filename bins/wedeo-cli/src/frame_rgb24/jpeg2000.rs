//! Reversible JPEG 2000 stills using the native Rust port of OpenJPEG.
use image::DynamicImage;
use openjp2::{EncodeParameters, Image};
use wedeo::{Error, Result};

fn invalid(reason: impl ToString) -> Error {
    Error::invalid_data("jpeg2000", reason.to_string())
}
pub(super) fn signature(bytes: &[u8]) -> bool {
    bytes.starts_with(openjp2::JP2_RFC3745_MAGIC)
        || bytes.starts_with(openjp2::J2K_CODESTREAM_MAGIC)
}
pub(super) fn decode(bytes: Vec<u8>, reduce: u32) -> Result<DynamicImage> {
    let signal = wedeo::syntax::jpeg2000::signal(&bytes).ok();
    let mut core = wedeo::jpeg2000::decode_components(bytes, reduce)?;
    if let Some(mut signal) = signal
        && signal.layout.model == wedeo::core::ColorModel::Ycbcr
    {
        signal.width = core.comps.iter().map(|c| c.w).max().unwrap_or(0);
        signal.height = core.comps.iter().map(|c| c.h).max().unwrap_or(0);
        return yuv_image(signal, core);
    }
    if signal.is_some_and(|s| s.layout == wedeo::PixelLayout::XYZ12LE) {
        return Err(Error::unsupported(
            "jpeg2000",
            "use the native xyz12le video output for digital-cinema XYZ",
        ));
    }
    // image2 infers gray/alpha for two equal planes. Raw J2K lacks a channel
    // definition box, and FFmpeg writes the sYCC enum for YA in boxed JP2.
    if let [gray, alpha] = core.comps.as_mut_slice()
        && matches!(
            core.color_space,
            openjp2::ColorSpace::Unknown | openjp2::ColorSpace::Gray | openjp2::ColorSpace::Sycc
        )
        && gray.prec == alpha.prec
        && gray.w == alpha.w
        && gray.h == alpha.h
    {
        alpha.alpha = 1;
        core.color_space = openjp2::ColorSpace::Gray;
    }
    let depth = core.comps.iter().map(|c| c.prec).max().unwrap_or(0);
    if depth == 0 || depth > 16 {
        return Err(Error::unsupported(
            "jpeg2000",
            "expected 1 through 16 significant bits",
        ));
    }
    let storage = if depth <= 8 { 8 } else { 16 };
    for component in &mut core.comps {
        let bits = component.prec;
        if bits == 0 {
            return Err(invalid("zero component precision"));
        }
        if component.sgnd != 0 || bits != storage {
            // jpeg2000dec.c write_frame applies the DC level shift, clips to
            // the component's precision and left-aligns into the output word.
            let bias = if component.sgnd != 0 {
                1 << (bits - 1)
            } else {
                0
            };
            let max = (1 << bits) - 1;
            for sample in &mut component.data {
                *sample = (sample.saturating_add(bias).clamp(0, max)) << (storage - bits);
            }
            component.prec = storage;
            component.bpp = storage;
            component.sgnd = 0;
        }
    }
    let image = Image::from_core_image(core);
    DynamicImage::try_from(&image).map_err(invalid)
}
pub(super) fn encode(image: &DynamicImage, boxed: bool) -> Result<Vec<u8>> {
    let resolutions = image.width().min(image.height()).ilog2().min(5) + 1;
    let params = EncodeParameters::new()
        .num_resolutions(resolutions)
        .irreversible(false);
    let input = Image::from_dynamic_image(image);
    if boxed {
        input.encode_jp2(params)
    } else {
        input.encode(params)
    }
    .map_err(invalid)
}

fn yuv_image(
    signal: wedeo::syntax::jpeg2000::Signal,
    core: openjp2::CoreImage,
) -> Result<DynamicImage> {
    use wedeo::core::*;
    use wedeo::video_ops::{SwsBackend, SwsOpList, SwsOptions, VideoContract, planar::rgb};
    let pool = BufferPool::new();
    let frame = wedeo::jpeg2000::component_frame(signal, core, &pool)?;
    let (w, h) = (frame.width, frame.height);
    let src = VideoContract::from_frame(&frame);
    let deep = src.layout.depth != SampleDepth::U8;
    let dst_layout = if deep {
        PixelLayout::GBRAP16LE
    } else {
        PixelLayout::RGBA8
    };
    let dst = VideoContract::new(w, h, dst_layout)
        .with_color(rgb::output_color(src.layout, dst_layout, src.color));
    let mut ops = SwsOpList::build(&src, &dst, SwsOptions::default())?;
    ops.src = src.clone();
    ops.dst = dst;
    let converted = rgb::Backend {
        kernel: wedeo::video_ops::SwsScaler::Bicubic.into(),
        accurate: false,
        bitexact: false,
        sar: frame.sar,
        input_range: src.color.range,
        input_matrix: src.color.matrix,
        input_location: src.color.chroma_location,
    }
    .compile(&ops)?
    .execute(&frame, &pool)?;
    let planes = converted
        .planes()
        .ok_or_else(|| invalid("missing converted image planes"))?;
    if deep {
        let mut out = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(w, h);
        for (y, row) in out.as_mut().chunks_exact_mut(w as usize * 4).enumerate() {
            for (channel, k) in [2, 0, 1, 3].into_iter().enumerate() {
                let input = planes[k]
                    .row(y)
                    .ok_or_else(|| invalid("short converted row"))?;
                for (dst, s) in row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(input.as_chunks::<2>().0)
                {
                    dst[channel] = u16::from_le_bytes(*s);
                }
            }
        }
        Ok(DynamicImage::ImageRgba16(out))
    } else {
        let mut out = image::RgbaImage::new(w, h);
        for (y, row) in out.as_mut().chunks_exact_mut(w as usize * 4).enumerate() {
            row.copy_from_slice(
                planes[0]
                    .row(y)
                    .ok_or_else(|| invalid("short converted row"))?,
            );
        }
        Ok(DynamicImage::ImageRgba8(out))
    }
}
