//! Packed and semiplanar boundaries for the native planar filter kernels.
use wedeo::core::*;

fn packed422(l: PixelLayout) -> bool {
    matches!(l, PixelLayout::YUYV422 | PixelLayout::UYVY422)
}

pub(super) fn bad() -> Error {
    Error::invalid_data("packed 4:2:2", "incomplete picture planes")
}

fn convert422(mut frame: VideoFrame, target: PixelLayout) -> Result<VideoFrame> {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let chroma = width.div_ceil(2);
    let planes = frame.planes().ok_or_else(bad)?;
    let output = if packed422(frame.layout) && target == PixelLayout::YUV422P {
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
    } else if frame.layout == PixelLayout::YUV422P && packed422(target) {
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

/// Corresponding planar working layout. YA uses a full-range luma plane,
/// neutral chroma and a separate alpha plane, preserving alpha through scaling.
pub(super) fn working(layout: PixelLayout) -> Option<PixelLayout> {
    Some(match layout {
        PixelLayout::YUYV422 | PixelLayout::UYVY422 => PixelLayout::YUV422P,
        PixelLayout::XYZ12LE => PixelLayout::RGB48LE,
        PixelLayout::NV12 | PixelLayout::NV21 => PixelLayout::YUV420P,
        PixelLayout::P010 | PixelLayout::YUV420P10BE => PixelLayout::YUV420P10LE,
        PixelLayout::YA8 | PixelLayout::YA16LE => PixelLayout {
            depth: layout.depth,
            ..PixelLayout::YUVA444P
        },
        _ => return None,
    })
}

pub(super) fn make_plane<F>(bytes: usize, rows: usize, mut fill: F) -> Result<BorderedPlane>
where
    F: FnMut(usize, &mut [u8]) -> Result<()>,
{
    let mut buffer = Buffer::new(bytes * rows);
    for (y, row) in buffer
        .try_data_mut()
        .ok_or_else(bad)?
        .chunks_exact_mut(bytes)
        .enumerate()
    {
        fill(y, row)?;
    }
    Ok(BorderedPlane::from_buffer(
        buffer,
        0,
        bytes as isize,
        bytes,
        rows,
    ))
}

pub(super) fn convert(mut frame: VideoFrame, target: PixelLayout) -> Result<VideoFrame> {
    if target == PixelLayout::XYZ12LE || frame.layout == PixelLayout::XYZ12LE {
        return super::packing_xyz::convert(frame, target);
    }
    if packed422(target) || packed422(frame.layout) {
        return convert422(frame, target);
    }
    let unpack = working(frame.layout).is_some();
    let gray_only = matches!(frame.layout, PixelLayout::YA8 | PixelLayout::YA16LE)
        && target
            == (PixelLayout {
                depth: frame.layout.depth,
                ..PixelLayout::GRAY8
            });
    if (unpack && working(frame.layout) != Some(target) && !gray_only)
        || (!unpack && working(target) != Some(frame.layout))
    {
        return Err(bad());
    }
    let packed = if unpack { frame.layout } else { target };
    let bps = packed.depth.bytes_per_sample();
    let w = frame.width as usize;
    let h = frame.height as usize;
    let input = frame.planes().ok_or_else(bad)?;
    let row = |i: usize, y: usize, w: usize| {
        input
            .get(i)
            .and_then(|p| p.row(y))
            .and_then(|r| r.get(..w))
            .ok_or_else(bad)
    };
    let mut output = Vec::new();
    if packed == PixelLayout::YUV420P10BE {
        for (i, p) in input.iter().enumerate() {
            let (bytes, rows) = target
                .plane_dims(frame.width, frame.height, i)
                .ok_or_else(bad)?;
            output.push(make_plane(bytes, rows, |y, d| {
                let s = p.row(y).and_then(|r| r.get(..bytes)).ok_or_else(bad)?;
                for (to, from) in d
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(s.as_chunks::<2>().0)
                {
                    *to = [from[1], from[0]];
                }
                Ok(())
            })?);
        }
    } else if matches!(packed, PixelLayout::YA8 | PixelLayout::YA16LE) {
        if unpack {
            for i in 0..target.plane_count() {
                output.push(make_plane(w * bps, h, |y, d| {
                    if i == 1 || i == 2 {
                        if bps == 1 {
                            d.fill(128);
                        } else {
                            for v in d.as_chunks_mut::<2>().0 {
                                *v = 32768u16.to_le_bytes();
                            }
                        }
                    } else {
                        let offset = usize::from(i == 3) * bps;
                        for (dst, pixel) in d
                            .chunks_exact_mut(bps)
                            .zip(row(0, y, 2 * w * bps)?.chunks_exact(2 * bps))
                        {
                            dst.copy_from_slice(&pixel[offset..offset + bps]);
                        }
                    }
                    Ok(())
                })?);
            }
        } else {
            output.push(make_plane(w * 2 * bps, h, |y, d| {
                let luma = row(0, y, w * bps)?;
                let alpha = row(3, y, w * bps)?;
                for (x, pixel) in d.chunks_exact_mut(2 * bps).enumerate() {
                    pixel[..bps].copy_from_slice(&luma[x * bps..(x + 1) * bps]);
                    pixel[bps..].copy_from_slice(&alpha[x * bps..(x + 1) * bps]);
                }
                Ok(())
            })?);
        }
    } else {
        let shifted = packed == PixelLayout::P010;
        let cb = usize::from(packed == PixelLayout::NV21);
        if shifted {
            output.push(make_plane(w * 2, h, |y, d| {
                for (dst, src) in d
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(row(0, y, w * 2)?.as_chunks::<2>().0)
                {
                    let v = u16::from_le_bytes(*src);
                    *dst = (if unpack { v >> 6 } else { v << 6 }).to_le_bytes();
                }
                Ok(())
            })?);
        } else {
            output.push(input.first().ok_or_else(bad)?.clone());
        }
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        if unpack {
            for slot in [cb, 1 - cb] {
                output.push(make_plane(cw * bps, ch, |y, d| {
                    let uv = row(1, y, 2 * cw * bps)?;
                    if shifted {
                        for (dst, pair) in d
                            .as_chunks_mut::<2>()
                            .0
                            .iter_mut()
                            .zip(uv.as_chunks::<4>().0)
                        {
                            *dst = (u16::from_le_bytes([pair[slot * 2], pair[slot * 2 + 1]]) >> 6)
                                .to_le_bytes();
                        }
                    } else {
                        for (dst, pair) in d.iter_mut().zip(uv.as_chunks::<2>().0) {
                            *dst = pair[slot];
                        }
                    }
                    Ok(())
                })?);
            }
        } else {
            output.push(make_plane(cw * 2 * bps, ch, |y, d| {
                let u = row(1, y, cw * bps)?;
                let v = row(2, y, cw * bps)?;
                if shifted {
                    for ((dst, u), v) in d
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(u.as_chunks::<2>().0)
                        .zip(v.as_chunks::<2>().0)
                    {
                        dst[..2].copy_from_slice(&(u16::from_le_bytes(*u) << 6).to_le_bytes());
                        dst[2..].copy_from_slice(&(u16::from_le_bytes(*v) << 6).to_le_bytes());
                    }
                } else {
                    for ((pair, &u), &v) in d.as_chunks_mut::<2>().0.iter_mut().zip(u).zip(v) {
                        pair[cb] = u;
                        pair[1 - cb] = v;
                    }
                }
                Ok(())
            })?);
        }
    }
    frame.storage = VideoStorage::Cpu(output);
    frame.layout = target;
    Ok(frame)
}
