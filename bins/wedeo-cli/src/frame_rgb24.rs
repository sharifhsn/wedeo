//! File-fed, first-picture RGB24 export.
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use wedeo::video::VideoReader;
use wedeo::video_ops::{CpuSwsBackend, SwsBackend, SwsOpList, SwsOptions, VideoContract};
use wedeo::{BufferPool, ColorDesc, Error, ErrorPolicy, PixelLayout, Registry, Result, SideData};

mod jpeg2000;

const NAME: &str = "frame-rgb24";
const USAGE: &str = "Usage: wedeo frame-rgb24 <file>\nWrites top-down packed RGB24 to stdout and one JSON object with dimensions to stderr.";

fn dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > 32 * 1024 * 1024 {
        return Err(Error::invalid_data(NAME, "expected 1 to 33554432 pixels"));
    }
    Ok(())
}

fn image_error(err: image::ImageError) -> Error {
    Error::invalid_data(NAME, err.to_string())
}

/// Decode only the first displayed picture. PNG's strict single-picture RGBA
/// contract remains available separately through frame-rgba8.
fn still_picture(
    reg: &Registry,
    path: &str,
    requested: Option<PixelLayout>,
    hint: Option<ImageFormat>,
    reduce: u32,
) -> Result<Option<DynamicImage>> {
    if matches!(path, "-" | "pipe:0") {
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .take(MAX_ENCODED_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::io(NAME, &e))?;
        let length = bytes.len() as u64;
        if hint.is_none() && wedeo::formats::mp4::demuxer::is_heif_still(&bytes) {
            return heif_picture(
                reg,
                Box::new(wedeo::core::MemorySource::new(bytes)),
                length,
                reduce,
                requested,
            )
            .map(Some);
        }
        return decode_still(io::Cursor::new(bytes), length, hint, None, reduce);
    }
    let mut file = BufReader::new(File::open(path).map_err(|e| Error::io(NAME, &e))?);
    let length = file
        .get_ref()
        .metadata()
        .map_err(|e| Error::io(NAME, &e))?
        .len();
    if hint.is_none()
        && wedeo::formats::mp4::demuxer::is_heif_still(
            file.fill_buf().map_err(|e| Error::io(NAME, &e))?,
        )
    {
        file.rewind().map_err(|e| Error::io(NAME, &e))?;
        return heif_picture(
            reg,
            Box::new(wedeo::core::FileSource::from_file(file.into_inner())),
            length,
            reduce,
            requested,
        )
        .map(Some);
    }
    let from_name = || {
        std::path::Path::new(path)
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| s.eq_ignore_ascii_case("tga"))
            .map(|_| ImageFormat::Tga)
    };
    decode_still(file, length, hint, from_name(), reduce)
}

const MAX_ENCODED_BYTES: u64 = 256 * 1024 * 1024;

const TGA_SIGNATURE: &[u8; 18] = b"TRUEVISION-XFILE.\0";

fn decode_still(
    mut file: impl Read + Seek,
    length: u64,
    forced: Option<ImageFormat>,
    hint: Option<ImageFormat>,
    reduce: u32,
) -> Result<Option<DynamicImage>> {
    let mut input = BufReader::new(&mut file);
    if forced.is_none() && jpeg2000::signature(input.fill_buf().map_err(|e| Error::io(NAME, &e))?) {
        if length > MAX_ENCODED_BYTES {
            return Err(Error::invalid_data(NAME, "encoded image exceeds 256 MiB"));
        }
        let mut bytes = Vec::new();
        input
            .take(MAX_ENCODED_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::io(NAME, &e))?;
        if bytes.len() as u64 > MAX_ENCODED_BYTES {
            return Err(Error::invalid_data(NAME, "encoded image exceeds 256 MiB"));
        }
        return jpeg2000::decode(bytes, reduce).map(Some);
    }
    if reduce != 0 {
        return Err(Error::invalid_argument(
            NAME,
            "--reduce requires JPEG 2000 input",
        ));
    }
    let mut reader = ImageReader::new(input)
        .with_guessed_format()
        .map_err(|e| Error::io(NAME, &e))?;
    if let Some(format) = forced {
        reader.set_format(format);
    }
    if reader.format().is_none() {
        // Targa 1.0 carries no magic. A file extension or an explicit input
        // hint covers that case. The 2.0 footer also identifies anonymous pipes.
        let mut input = reader.into_inner();
        let mut signature = [0u8; 18];
        let signed = length >= 26 && {
            input
                .seek(SeekFrom::End(-18))
                .map_err(|e| Error::io(NAME, &e))?;
            input
                .read_exact(&mut signature)
                .map_err(|e| Error::io(NAME, &e))?;
            &signature == TGA_SIGNATURE
        };
        input.rewind().map_err(|e| Error::io(NAME, &e))?;
        if signed || hint == Some(ImageFormat::Tga) {
            reader = ImageReader::with_format(input, ImageFormat::Tga);
        } else {
            return Ok(None);
        }
    }
    if !matches!(
        reader.format(),
        Some(
            ImageFormat::Png
                | ImageFormat::Jpeg
                | ImageFormat::Bmp
                | ImageFormat::Gif
                | ImageFormat::Pnm
                | ImageFormat::Tiff
                | ImageFormat::WebP
                | ImageFormat::Tga
                | ImageFormat::Qoi
        )
    ) {
        return Ok(None);
    }
    if length > MAX_ENCODED_BYTES {
        return Err(Error::invalid_data(NAME, "encoded image exceeds 256 MiB"));
    }
    let format = reader.format();
    let mut decoder = reader.into_decoder().map_err(image_error)?;
    let (width, height) = decoder.dimensions();
    dimensions(width, height)?;
    let orientation = decoder.orientation().map_err(image_error)?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(image_error)?;
    if format == Some(ImageFormat::Tga) {
        file.seek(SeekFrom::Start(17))
            .map_err(|e| Error::io(NAME, &e))?;
        let mut flags = [0];
        file.read_exact(&mut flags)
            .map_err(|e| Error::io(NAME, &e))?;
        image = tga_scanlines(image, flags[0])?;
    }
    if format == Some(ImageFormat::Bmp) {
        image = bmp_alpha(&mut file, image).map_err(|e| Error::io(NAME, &e))?;
    }
    image.apply_orientation(orientation);
    Ok(Some(image))
}

// image has already normalized both origin flags. Interleaved TGA stores
// every second or fourth scanline together; undo that permutation in display order.
fn tga_scanlines(image: DynamicImage, flags: u8) -> Result<DynamicImage> {
    let step = match flags >> 6 {
        0 => return Ok(image),
        1 => 2,
        2 => 4,
        _ => {
            return Err(Error::invalid_data(
                NAME,
                "reserved TGA scanline interleaving",
            ));
        }
    };
    let pixels = image.into_rgba8();
    let (w, h) = pixels.dimensions();
    let stride = w as usize * 4;
    let mut output = image::RgbaImage::new(w, h);
    let order = |row: u32| if flags & 32 != 0 { row } else { h - 1 - row };
    let rows = (0..step).flat_map(|phase| (phase..h).step_by(step as usize));
    for (stored, logical) in rows.enumerate() {
        let src = order(stored as u32) as usize * stride;
        let dst = order(logical) as usize * stride;
        output.as_mut()[dst..dst + stride].copy_from_slice(&pixels.as_raw()[src..src + stride]);
    }
    Ok(DynamicImage::ImageRgba8(output))
}

// FFmpeg reads the reserved fourth byte of 32-bit BI_RGB as alpha whenever
// any pixel uses it. The image crate returns RGB only for this BMP subtype.
fn bmp_alpha(file: &mut (impl Read + Seek), image: DynamicImage) -> io::Result<DynamicImage> {
    file.rewind()?;
    let mut reader = BufReader::new(file);
    let header = reader.fill_buf()?;
    if header.len() < 54
        || &header[0..2] != b"BM"
        || u32::from_le_bytes(header[14..18].try_into().unwrap()) < 40
        || header[28..30] != [32, 0]
        || header[30..34] != [0; 4]
    {
        return Ok(image);
    }
    let offset = u32::from_le_bytes(header[10..14].try_into().unwrap());
    let bottom_up = i32::from_le_bytes(header[22..26].try_into().unwrap()) > 0;
    reader.seek(SeekFrom::Start(u64::from(offset)))?;
    let mut rgba = image.into_rgba8();
    let mut row = vec![0u8; rgba.width() as usize * 4];
    let mut has_alpha = false;
    for file_y in 0..rgba.height() {
        reader.read_exact(&mut row)?;
        let y = if bottom_up {
            rgba.height() - 1 - file_y
        } else {
            file_y
        };
        for (pixel, bgra) in rgba
            .rows_mut()
            .nth(y as usize)
            .unwrap()
            .zip(row.as_chunks::<4>().0)
        {
            pixel[3] = bgra[3];
            has_alpha |= bgra[3] != 0;
        }
    }
    if !has_alpha {
        for pixel in rgba.pixels_mut() {
            pixel[3] = 255;
        }
    }
    Ok(DynamicImage::ImageRgba8(rgba))
}

fn heif_picture(
    reg: &Registry,
    source: Box<dyn wedeo::core::ByteSource>,
    length: u64,
    reduce: u32,
    requested: Option<PixelLayout>,
) -> Result<DynamicImage> {
    if reduce != 0 {
        return Err(Error::invalid_argument(
            NAME,
            "--reduce requires JPEG 2000 input",
        ));
    }
    if length > MAX_ENCODED_BYTES {
        return Err(Error::invalid_data(NAME, "encoded image exceeds 256 MiB"));
    }
    let mut reader = VideoReader::from_source_for_output(
        reg,
        source,
        ErrorPolicy::Strict,
        requested.or(Some(PixelLayout::RGBA8)),
    )?;
    dimensions(reader.params().width, reader.params().height)?;
    let frame = reader
        .next_frame()?
        .ok_or_else(|| Error::invalid_data(NAME, "missing coded image"))?;
    let layout = requested.unwrap_or(if frame.layout.depth.bits() > 8 {
        PixelLayout::RGBA64LE
    } else {
        PixelLayout::RGBA8
    });
    let wide = layout == PixelLayout::RGBA64LE;
    let image = crate::scale::convert_still(frame, reader.params(), layout)?;
    let (w, h) = (image.width, image.height);
    let plane = image
        .planes()
        .and_then(|p| p.first())
        .ok_or_else(|| Error::internal(NAME, "missing packed image plane"))?;
    let mut pixels = Vec::with_capacity(w as usize * h as usize * (if wide { 8 } else { 4 }));
    for y in 0..h as usize {
        pixels.extend_from_slice(
            plane
                .row(y)
                .ok_or_else(|| Error::invalid_data(NAME, "incomplete image row"))?,
        );
    }
    if layout == PixelLayout::RGB24 {
        image::RgbImage::from_raw(w, h, pixels).map(DynamicImage::ImageRgb8)
    } else if wide {
        let samples = pixels
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        image::ImageBuffer::from_raw(w, h, samples).map(DynamicImage::ImageRgba16)
    } else {
        image::ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageRgba8)
    }
    .ok_or_else(|| Error::invalid_data(NAME, "invalid image dimensions"))
}

pub(crate) fn convert(reg: &Registry, args: &[String]) -> Result<()> {
    const USAGE: &str = "Usage: wedeo frame-image [--from tga | --reduce LEVELS] --to <bmp|gif|jpeg|jp2|j2k|pam|png|qoi|tga|tiff|webp|rgba8|rgba64le> <file|pipe:0>\nWrites the first oriented picture to stdout. JP2, J2K, PNG, TIFF and PAM preserve 16-bit integer samples.";
    if matches!(args, [help] if matches!(help.as_str(), "-h" | "--help")) {
        println!("{USAGE}");
        return Ok(());
    }
    let (hint, reduce, args) = match args {
        [from, value, rest @ ..] if from == "--from" && value == "tga" => {
            (Some(ImageFormat::Tga), 0, rest)
        }
        [from, value, rest @ ..] if from == "--reduce" => (
            None,
            value
                .parse::<u32>()
                .ok()
                .filter(|n| *n <= 32)
                .ok_or_else(|| {
                    Error::invalid_argument(NAME, "--reduce requires 0 through 32 wavelet levels")
                })?,
            rest,
        ),
        _ => (None, 0, args),
    };
    let [flag, format, path] = args else {
        return Err(Error::invalid_argument("frame-image", USAGE));
    };
    if flag != "--to" {
        return Err(Error::invalid_argument("frame-image", USAGE));
    }
    let target = match format.as_str() {
        "bmp" => Some(ImageFormat::Bmp),
        "gif" => Some(ImageFormat::Gif),
        "jpeg" => Some(ImageFormat::Jpeg),
        "png" => Some(ImageFormat::Png),
        "pam" => Some(ImageFormat::Pnm),
        "tiff" => Some(ImageFormat::Tiff),
        "qoi" => Some(ImageFormat::Qoi),
        "tga" => Some(ImageFormat::Tga),
        "webp" => Some(ImageFormat::WebP),
        "jp2" | "j2k" | "rgba8" | "rgba64le" => None,
        _ => return Err(Error::invalid_argument("frame-image", USAGE)),
    };
    let wide = match format.as_str() {
        "rgba8" | "jpeg" | "webp" | "gif" | "bmp" | "qoi" | "tga" => Some(PixelLayout::RGBA8),
        "rgba64le" => Some(PixelLayout::RGBA64LE),
        _ => None,
    };
    let image = still_picture(reg, path, wide, hint, reduce)?
        .ok_or_else(|| Error::unsupported("frame-image", "unrecognized still-image format"))?;
    if matches!(format.as_str(), "jp2" | "j2k") {
        let encoded = jpeg2000::encode(&image, format == "jp2")?;
        return io::stdout()
            .lock()
            .write_all(&encoded)
            .map_err(|e| Error::io(NAME, &e));
    }
    let Some(target) = target else {
        if format == "rgba64le" {
            let mut rgba = image.into_rgba16();
            if cfg!(target_endian = "big") {
                for sample in rgba.as_flat_samples_mut().samples {
                    *sample = sample.to_le();
                }
            }
            let output = DynamicImage::ImageRgba16(rgba);
            return write_pixels(
                output.as_bytes(),
                output.width(),
                output.height(),
                8,
                "rgba64le",
            );
        }
        let image = image.into_rgba8();
        return write_pixels(image.as_raw(), image.width(), image.height(), 4, "rgba8");
    };
    let deep = matches!(
        image,
        DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
    );
    let output = if deep
        && matches!(
            target,
            ImageFormat::Png | ImageFormat::Tiff | ImageFormat::Pnm
        ) {
        // The TIFF encoder supports gray and RGBA but has no gray-alpha encoding.
        if target == ImageFormat::Tiff && matches!(image, DynamicImage::ImageLumaA16(_)) {
            DynamicImage::ImageRgba16(image.into_rgba16())
        } else {
            image
        }
    } else if target == ImageFormat::Jpeg {
        DynamicImage::ImageRgb8(image.into_rgb8())
    } else {
        DynamicImage::ImageRgba8(image.into_rgba8())
    };
    let mut bytes = io::Cursor::new(Vec::new());
    if let (ImageFormat::Pnm, DynamicImage::ImageLumaA16(samples)) = (target, &output) {
        // image 0.25.10 decodes LA16 PAM, but its encoder rejects that tuple.
        let buffer = bytes.get_mut();
        write!(
            buffer,
            "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 2\nMAXVAL 65535\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n",
            output.width(),
            output.height()
        )
        .map_err(|e| Error::io("frame-image", &e))?;
        buffer.reserve(samples.as_raw().len() * 2);
        for sample in samples.as_raw() {
            buffer.extend_from_slice(&sample.to_be_bytes());
        }
    } else {
        output.write_to(&mut bytes, target).map_err(image_error)?;
        if target == ImageFormat::Tga {
            // image writes a 1.0 raster. A 2.0 footer with no extension or
            // developer area gives the same pixels and a detectable signature.
            bytes.get_mut().extend_from_slice(&[0; 8]);
            bytes.get_mut().extend_from_slice(TGA_SIGNATURE);
        }
    }
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(bytes.get_ref())
        .and_then(|()| stdout.flush())
        .map_err(|e| Error::io("frame-image", &e))
}

fn first_picture(reg: &Registry, path: &str) -> Result<RgbImage> {
    if let Some(image) = still_picture(reg, path, Some(PixelLayout::RGB24), None, 0)? {
        return Ok(image.into_rgb8());
    }

    let mut reader = VideoReader::open_with_policy(reg, path, ErrorPolicy::Strict)?;
    let frame = reader
        .next_frame()?
        .ok_or_else(|| Error::invalid_data(NAME, "video contains no picture"))?;
    let mut src = VideoContract::from_frame(&frame);
    if let Some(matrix) = reader.params().display_matrix
        && !frame
            .side_data
            .iter()
            .any(|sd| matches!(sd, SideData::DisplayMatrix(_)))
    {
        src = src.with_display_matrix(matrix);
    }
    let (width, height) = src.effective_dimensions()?;
    dimensions(width, height)?;
    let dst = VideoContract::new(width, height, PixelLayout::RGB24).with_color(ColorDesc::SRGB);
    let ops = SwsOpList::build(&src, &dst, SwsOptions::default())?;
    let rgb = CpuSwsBackend::new()
        .compile(&ops)?
        .execute(&frame, &BufferPool::new())?;
    let plane = rgb
        .planes()
        .and_then(|planes| planes.first())
        .ok_or_else(|| Error::internal(NAME, "missing RGB plane"))?;
    let mut image = RgbImage::new(width, height);
    let stride = width as usize * 3;
    for (y, dst) in image.chunks_exact_mut(stride).enumerate() {
        let row = plane
            .row(y)
            .and_then(|row| row.get(..stride))
            .ok_or_else(|| Error::internal(NAME, "short RGB row"))?;
        dst.copy_from_slice(row);
    }
    Ok(image)
}

pub(crate) fn run(reg: &Registry, args: &[String]) -> Result<()> {
    let [path] = args else {
        return Err(Error::invalid_argument(NAME, USAGE));
    };
    if matches!(path.as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let image = first_picture(reg, path)?;
    let (width, height) = image.dimensions();
    write_pixels(image.as_raw(), width, height, 3, "rgb24")
}

pub(crate) fn rgba8(reg: &Registry, args: &[String]) -> Result<()> {
    const USAGE: &str = "Usage: wedeo frame-rgba8 <png-file|pipe:0>\nWrites stored top-down RGBA8 pixels to stdout and JSON dimensions to stderr.";
    let [path] = args else {
        return Err(Error::invalid_argument("frame-rgba8", USAGE));
    };
    if matches!(path.as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let mut reader = if let Some(src) = crate::input_clock::stdin_source(path) {
        VideoReader::from_source(reg, src, ErrorPolicy::Strict)?
    } else {
        VideoReader::open_with_policy(reg, path, ErrorPolicy::Strict)?
    };
    if reader.header().format_name != "png" {
        return Err(Error::unsupported("frame-rgba8", "expected a static PNG"));
    }
    let frame = reader
        .next_frame()?
        .ok_or_else(|| Error::invalid_data("frame-rgba8", "PNG produced no picture"))?;
    let plane = frame
        .planes()
        .and_then(|p| p.first())
        .ok_or_else(|| Error::internal("frame-rgba8", "missing RGBA plane"))?;
    if frame.layout != PixelLayout::RGBA8
        || plane.origin_offset != 0
        || plane.stride != frame.width as isize * 4
        || plane.buffer.len() != frame.width as usize * frame.height as usize * 4
    {
        return Err(Error::internal(
            "frame-rgba8",
            "unexpected PNG pixel layout",
        ));
    }
    if reader.next_frame()?.is_some() {
        return Err(Error::invalid_data(
            "frame-rgba8",
            "expected one PNG picture",
        ));
    }
    write_pixels(plane.buffer.data(), frame.width, frame.height, 4, "rgba8")
}

fn write_pixels(
    bytes: &[u8],
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
    format: &str,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(bytes)
        .and_then(|()| stdout.flush())
        .map_err(|e| Error::io("frame export", &e))?;
    eprintln!(
        "{{\"width\":{width},\"height\":{height},\"stride\":{},\"pixel_format\":\"{format}\"}}",
        width * bytes_per_pixel
    );
    Ok(())
}
