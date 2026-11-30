//! Lossless CPU reordering of planar samples or complete packed pixels.
use crate::DisplayTransform;
use std::sync::Arc;
use wedeo_core::{BorderedPlane, Buffer, BufferPool, Error, Result};

fn invalid() -> Error {
    Error::invalid_data("orientation", "rectangle outside picture plane")
}

/// Read a rectangle at a byte/row origin. Output is tightly packed and owned.
/// The dimensions are measured in whole sample groups of `unit` bytes.
pub fn oriented_plane(
    src: &BorderedPlane,
    origin: (usize, usize),
    size: (usize, usize),
    unit: usize,
    transform: DisplayTransform,
    pool: Option<&Arc<BufferPool>>,
) -> Result<BorderedPlane> {
    let (w, h) = size;
    let bytes = w.checked_mul(unit).ok_or_else(invalid)?;
    let len = bytes.checked_mul(h).ok_or_else(invalid)?;
    if w == 0
        || h == 0
        || origin
            .0
            .checked_add(bytes)
            .is_none_or(|n| n > src.width_bytes)
        || origin.1.checked_add(h).is_none_or(|n| n > src.height)
    {
        return Err(invalid());
    }
    let mut buf = pool.map_or_else(|| Buffer::new(len), |p| p.acquire_reused(len));
    let dst = buf.try_data_mut().ok_or_else(invalid)?;
    if transform.swaps_axes()
        && let Some(kernel) = match unit {
            1 => Some(fast_transpose::transpose_plane as ByteKernel),
            2 => Some(fast_transpose::transpose_plane_with_alpha as ByteKernel),
            3 => Some(fast_transpose::transpose_rgb as ByteKernel),
            4 => Some(fast_transpose::transpose_rgba as ByteKernel),
            _ => None,
        }
    {
        // The dependency accepts positive byte strides and a whole-stride
        // slice. Reflected source views can use the same kernel by reversing X
        // in the transposed output. Crops without a complete tail use copy().
        let reversed = src.stride < 0;
        let first = if reversed { origin.1 + h - 1 } else { origin.1 };
        let start = src
            .row_offset(first)
            .and_then(|n| n.checked_add(origin.0))
            .ok_or_else(invalid)?;
        let stride = src.stride.unsigned_abs();
        let end = stride
            .checked_mul(h)
            .and_then(|n| start.checked_add(n))
            .ok_or_else(invalid)?;
        if stride >= bytes
            && let Some(input) = src.buffer.as_slice().and_then(|data| data.get(start..end))
        {
            use fast_transpose::{FlipMode, FlopMode};
            let flip = if (transform.c < 0) ^ reversed {
                FlipMode::Flip
            } else {
                FlipMode::NoFlip
            };
            let flop = if transform.b > 0 {
                FlopMode::Flop
            } else {
                FlopMode::NoFlop
            };
            kernel(input, stride, dst, h * unit, w, h, flip, flop).map_err(|_| invalid())?;
            return Ok(BorderedPlane::from_buffer(
                buf,
                0,
                (h * unit) as isize,
                h * unit,
                w,
            ));
        }
    }
    match unit {
        1 => copy::<1>(src, origin, size, transform, dst)?,
        2 => copy::<2>(src, origin, size, transform, dst)?,
        3 => copy::<3>(src, origin, size, transform, dst)?,
        4 => copy::<4>(src, origin, size, transform, dst)?,
        6 => copy::<6>(src, origin, size, transform, dst)?,
        8 => copy::<8>(src, origin, size, transform, dst)?,
        _ => {
            return Err(Error::unsupported(
                "orientation",
                "unsupported pixel group size",
            ));
        }
    }
    let (dw, dh) = if transform.swaps_axes() {
        (h, w)
    } else {
        (w, h)
    };
    Ok(BorderedPlane::from_buffer(
        buf,
        0,
        (dw * unit) as isize,
        dw * unit,
        dh,
    ))
}
type ByteKernel = fn(
    &[u8],
    usize,
    &mut [u8],
    usize,
    usize,
    usize,
    fast_transpose::FlipMode,
    fast_transpose::FlopMode,
) -> std::result::Result<(), fast_transpose::TransposeError>;
fn copy<const N: usize>(
    src: &BorderedPlane,
    (left, top): (usize, usize),
    (w, h): (usize, usize),
    t: DisplayTransform,
    dest: &mut [u8],
) -> Result<()> {
    let dst = dest.as_chunks_mut::<N>().0;
    let source_row = |y: usize| -> Result<&[[u8; N]]> {
        Ok(src
            .row(top + y)
            .and_then(|r| r.get(left..left + w * N))
            .ok_or_else(invalid)?
            .as_chunks::<N>()
            .0)
    };
    if !t.swaps_axes() {
        for (y, out) in dst.chunks_exact_mut(w).enumerate() {
            let row = source_row(if t.d < 0 { h - 1 - y } else { y })?;
            if t.a < 0 {
                for (d, s) in out.iter_mut().zip(row.iter().rev()) {
                    *d = *s;
                }
            } else {
                out.copy_from_slice(row);
            }
        }
    } else {
        // A tile keeps both the contiguous input rows and the transposed
        // output rows in cache, including the short blocks at either edge.
        for y0 in (0..h).step_by(32) {
            let y1 = (y0 + 32).min(h);
            for x0 in (0..w).step_by(32) {
                let x1 = (x0 + 32).min(w);
                for y in y0..y1 {
                    let row = &source_row(y)?[x0..x1];
                    let dx = if t.c < 0 { h - 1 - y } else { y };
                    let first = if t.b < 0 { w - x1 } else { x0 };
                    let rows = dst[first * h..(first + row.len()) * h].chunks_exact_mut(h);
                    if t.b < 0 {
                        for (out, s) in rows.zip(row.iter().rev()) {
                            out[dx] = *s;
                        }
                    } else {
                        for (out, s) in rows.zip(row) {
                            out[dx] = *s;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
