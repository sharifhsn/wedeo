//! Reversible JPEG 2000 stills using the native Rust port of OpenJPEG.
use image::DynamicImage;
use openjp2::{DecodeLimits, Decoder, EncodeParameters, Image, Stream};
use wedeo::{Error, Result};

fn invalid(reason: impl ToString) -> Error {
    Error::invalid_data("jpeg2000", reason.to_string())
}
pub(super) fn signature(bytes: &[u8]) -> bool {
    bytes.starts_with(openjp2::JP2_RFC3745_MAGIC)
        || bytes.starts_with(openjp2::J2K_CODESTREAM_MAGIC)
}
pub(super) fn decode(bytes: Vec<u8>, reduce: u32) -> Result<DynamicImage> {
    let format = openjp2::detect_format(&bytes).map_err(invalid)?;
    let mut decoder = Decoder::new(format).map_err(invalid)?;
    decoder
        .apply_settings(&openjp2::DecoderSettings {
            reduce,
            ..Default::default()
        })
        .map_err(invalid)?;
    decoder.set_strict(true).map_err(invalid)?;
    decoder
        .set_limits(
            DecodeLimits::new()
                .max_tile_pixels(32 * 1024 * 1024)
                .max_mem_alloc(512 * 1024 * 1024)
                .max_metadata_len(16 * 1024 * 1024),
        )
        .map_err(invalid)?;
    let mut stream = Stream::from_bytes(bytes);
    let header = decoder.read_header(&mut stream).map_err(invalid)?;
    super::dimensions(header.width(), header.height())?;
    if !(1..=4).contains(&header.num_components()) {
        return Err(Error::unsupported(
            "jpeg2000",
            "expected one to four image components",
        ));
    }
    let mut core = decoder.decode(&mut stream).map_err(invalid)?;
    decoder.end_decompress(&mut stream).map_err(invalid)?;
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
