//! Exact packing boundary for filters which accept independent 4:2:2 planes.
use wedeo::core::*;

pub(super) fn packed(l: PixelLayout) -> bool {
    matches!(l, PixelLayout::YUYV422 | PixelLayout::UYVY422)
}

fn bad() -> Error {
    Error::invalid_data("packed 4:2:2", "incomplete picture planes")
}

pub(super) fn convert(mut frame: VideoFrame, target: PixelLayout) -> Result<VideoFrame> {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let chroma = width.div_ceil(2);
    let planes = frame.planes().ok_or_else(bad)?;
    let output = if packed(frame.layout) && target == PixelLayout::YUV422P {
        let (mut y, mut u, mut v) = (
            Buffer::new(width * height),
            Buffer::new(chroma * height),
            Buffer::new(chroma * height),
        );
        let (luma, cb, cr) = (
            y.try_data_mut().ok_or_else(bad)?,
            u.try_data_mut().ok_or_else(bad)?,
            v.try_data_mut().ok_or_else(bad)?,
        );
        let shift = usize::from(frame.layout == PixelLayout::UYVY422);
        for line in 0..height {
            let src = planes
                .first()
                .and_then(|p| p.row(line))
                .and_then(|r| r.get(..chroma * 4))
                .ok_or_else(bad)?;
            let dst = &mut luma[line * width..(line + 1) * width];
            for (i, pair) in src.as_chunks::<4>().0.iter().enumerate() {
                dst[2 * i] = pair[shift];
                if 2 * i + 1 < width {
                    dst[2 * i + 1] = pair[2 + shift];
                }
                cb[line * chroma + i] = pair[1 - shift];
                cr[line * chroma + i] = pair[3 - shift];
            }
        }
        [(y, width), (u, chroma), (v, chroma)]
            .into_iter()
            .map(|(b, w)| BorderedPlane::from_buffer(b, 0, w as isize, w, height))
            .collect()
    } else if frame.layout == PixelLayout::YUV422P && packed(target) {
        let stride = chroma * 4;
        let mut buffer = Buffer::new(stride * height);
        let dst = buffer.try_data_mut().ok_or_else(bad)?;
        let shift = usize::from(target == PixelLayout::UYVY422);
        for (line, row) in dst.chunks_exact_mut(stride).enumerate() {
            let src = |i: usize, w| {
                planes
                    .get(i)
                    .and_then(|p| p.row(line))
                    .and_then(|r| r.get(..w))
                    .ok_or_else(bad)
            };
            let (y, u, v) = (src(0, width)?, src(1, chroma)?, src(2, chroma)?);
            for (i, pair) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                pair[shift] = y[2 * i];
                pair[shift + 2] = y[(2 * i + 1).min(width - 1)];
                pair[1 - shift] = u[i];
                pair[3 - shift] = v[i];
            }
        }
        vec![BorderedPlane::from_buffer(
            buffer,
            0,
            stride as isize,
            stride,
            height,
        )]
    } else {
        return Err(bad());
    };
    frame.layout = target;
    frame.storage = VideoStorage::Cpu(output);
    Ok(frame)
}
