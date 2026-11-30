//! The legacy swscale XYZ12 boundary uses 12-bit gamma codewords on both
//! sides of a 16-bit linear-light matrix product. Preserve those rounding steps.
use super::packing::{bad, make_plane};
use std::sync::LazyLock;
use wedeo::core::*;

struct Transfer {
    input: Vec<u16>,
    output: Vec<u16>,
    matrix: [[i32; 3]; 3],
}
impl Transfer {
    fn new(from_gamma: f64, to_gamma: f64, matrix: [[i32; 3]; 3]) -> Self {
        let lut = |max: u32, scale: f64, power: f64| {
            (0..=max)
                .map(|i| {
                    ((f64::from(i) / f64::from(max)).powf(power) * scale).round_ties_even() as u16
                })
                .collect()
        };
        Self {
            input: lut(4095, 65535., from_gamma),
            output: lut(65535, 4095., 1.0 / to_gamma),
            matrix,
        }
    }
}
static TO_XYZ: LazyLock<Transfer> = LazyLock::new(|| {
    Transfer::new(
        2.2,
        2.6,
        [[1689, 1464, 739], [871, 2929, 296], [79, 488, 3891]],
    )
});
static TO_RGB: LazyLock<Transfer> = LazyLock::new(|| {
    Transfer::new(
        2.6,
        2.2,
        [[13270, -6295, -2041], [-3969, 7682, 170], [228, -835, 4329]],
    )
});

pub(super) fn convert(mut frame: VideoFrame, target: PixelLayout) -> Result<VideoFrame> {
    let transform = match (frame.layout, target) {
        (PixelLayout::RGB48LE, PixelLayout::XYZ12LE) => &*TO_XYZ,
        (PixelLayout::XYZ12LE, PixelLayout::RGB48LE) => &*TO_RGB,
        _ => return Err(bad()),
    };
    let plane = frame.planes().and_then(|p| p.first()).ok_or_else(bad)?;
    let bytes = frame.width as usize * 6;
    let dst = make_plane(bytes, frame.height as usize, |y, out| {
        let row = plane.row(y).and_then(|r| r.get(..bytes)).ok_or_else(bad)?;
        for (src, dst) in row
            .as_chunks::<6>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<6>().0)
        {
            let linear = src.as_chunks::<2>().0;
            let [a, b, c] = [linear[0], linear[1], linear[2]]
                .map(|v| i32::from(transform.input[usize::from(u16::from_le_bytes(v) >> 4)]));
            for (coeff, pixel) in transform.matrix.iter().zip(dst.as_chunks_mut::<2>().0) {
                let value = (a * coeff[0] + b * coeff[1] + c * coeff[2]) >> 12;
                *pixel = (transform.output[value.clamp(0, 65535) as usize] << 4).to_le_bytes();
            }
        }
        Ok(())
    })?;
    frame.layout = target;
    frame.storage = VideoStorage::Cpu(vec![dst]);
    Ok(frame)
}
