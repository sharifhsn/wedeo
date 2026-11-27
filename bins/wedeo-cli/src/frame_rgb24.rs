//! File-fed, first-picture RGB24 export.
use std::fs::File;
use std::io::{self, BufReader, Write};

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use wedeo::video::VideoReader;
use wedeo::video_ops::{CpuSwsBackend, SwsBackend, SwsOpList, SwsOptions, VideoContract};
use wedeo::{BufferPool, ColorDesc, Error, ErrorPolicy, PixelLayout, Registry, Result, SideData};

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

fn first_picture(reg: &Registry, path: &str) -> Result<RgbImage> {
    let file = File::open(path).map_err(|e| Error::io(NAME, &e))?;
    let reader = ImageReader::new(BufReader::new(file))
        .with_guessed_format()
        .map_err(|e| Error::io(NAME, &e))?;
    if matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)) {
        let mut decoder = reader.into_decoder().map_err(image_error)?;
        let (width, height) = decoder.dimensions();
        dimensions(width, height)?;
        let orientation = decoder.orientation().map_err(image_error)?;
        let mut img = DynamicImage::from_decoder(decoder).map_err(image_error)?;
        img.apply_orientation(orientation);
        return Ok(img.into_rgb8());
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
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(image.as_raw())
        .and_then(|()| stdout.flush())
        .map_err(|e| Error::io(NAME, &e))?;
    eprintln!(
        "{{\"width\":{width},\"height\":{height},\"stride\":{},\"pixel_format\":\"rgb24\"}}",
        width * 3
    );
    Ok(())
}
