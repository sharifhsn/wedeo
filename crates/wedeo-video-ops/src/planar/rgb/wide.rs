//! Packed 16-bit RGB uses the native-precision planar scaler after a lossless channel shuffle.
use super::{alloc, unsupported};
use crate::CompiledSws;
use std::sync::Arc;
use wedeo_core::*;

pub(super) fn planar_layout(packed: PixelLayout) -> Option<PixelLayout> {
    match packed {
        PixelLayout::RGB48LE => Some(PixelLayout::GBRP16LE),
        PixelLayout::RGBA64LE => Some(PixelLayout::GBRAP16LE),
        _ => None,
    }
}
pub(super) fn wrap(
    inner: Box<dyn CompiledSws>,
    input: Option<PixelLayout>,
    output: Option<PixelLayout>,
) -> Box<dyn CompiledSws> {
    if input.is_none() && output.is_none() {
        inner
    } else {
        Box::new(Repack {
            inner,
            input,
            output,
        })
    }
}
struct Repack {
    inner: Box<dyn CompiledSws>,
    input: Option<PixelLayout>,
    output: Option<PixelLayout>,
}
fn shuffle(
    mut frame: VideoFrame,
    layout: PixelLayout,
    pool: &Arc<BufferPool>,
) -> Result<VideoFrame> {
    let src = frame
        .planes()
        .ok_or_else(|| unsupported("expected 16-bit CPU planes"))?;
    let unpack = layout.packing == PlanePacking::Planar;
    let channels = if layout.alpha == AlphaMode::None {
        3
    } else {
        4
    };
    let width = frame.width as usize;
    let mut dest = alloc(pool, layout, frame.width, frame.height);
    let channel_order = [1, 2, 0, 3]; // G, B, R, A in planar storage
    for y in 0..frame.height as usize {
        for (plane, &channel) in channel_order[..channels].iter().enumerate() {
            let (source, target) = if unpack { (0, plane) } else { (plane, 0) };
            let from = src
                .get(source)
                .and_then(|p| p.row(y))
                .ok_or_else(|| unsupported("missing 16-bit RGB row"))?;
            let to = dest[target]
                .row_mut(y)
                .ok_or_else(|| unsupported("missing output row"))?;
            let (from_step, from_offset, to_step, to_offset) = if unpack {
                (channels, channel, 1, 0)
            } else {
                (1, 0, channels, channel)
            };
            let from = from
                .get(..width * from_step * 2)
                .ok_or_else(|| unsupported("short 16-bit RGB row"))?;
            let to = to
                .get_mut(..width * to_step * 2)
                .ok_or_else(|| unsupported("short 16-bit output row"))?;
            for (a, b) in from
                .as_chunks::<2>()
                .0
                .iter()
                .skip(from_offset)
                .step_by(from_step)
                .zip(
                    to.as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .skip(to_offset)
                        .step_by(to_step),
                )
            {
                *b = *a;
            }
        }
    }
    frame.layout = layout;
    frame.storage = VideoStorage::Cpu(dest);
    Ok(frame)
}
impl CompiledSws for Repack {
    fn execute(&mut self, src: &VideoFrame, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
        let unpacked;
        let picture = if let Some(layout) = self.input {
            if planar_layout(src.layout) != Some(layout) {
                return Err(unsupported("packed RGB input contract changed"));
            }
            unpacked = shuffle(src.clone(), layout, pool)?;
            &unpacked
        } else {
            src
        };
        let result = self.inner.execute(picture, pool)?;
        if let Some(layout) = self.output {
            shuffle(result, layout, pool)
        } else {
            Ok(result)
        }
    }
    fn blend_overlay(
        &mut self,
        _: &mut VideoFrame,
        _: &[PositionedPlane],
        _: &Arc<BufferPool>,
    ) -> Result<()> {
        Err(unsupported("overlay requires the overlay backend"))
    }
}

/// FFmpeg's unscaled yuv2rgb_c_48 uses the 8-bit RGB table and repeats
/// each component byte into both halves of its output word.
pub(super) fn unscaled_rgb48(
    frame: &mut VideoFrame,
    pool: &Arc<BufferPool>,
    table: &super::HalfChroma,
) -> Result<()> {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let sub_y = frame.layout.subsampling == Subsampling::Cs420;
    let src = frame
        .planes()
        .ok_or_else(|| unsupported("expected CPU YUV planes"))?;
    let mut output = alloc(pool, PixelLayout::GBRP16LE, frame.width, frame.height);
    let [green, blue, red] = output.as_mut_slice() else {
        unreachable!()
    };
    for y in 0..height {
        let cy = if sub_y { y / 2 } else { y };
        let row = |plane: usize, line: usize, n: usize| {
            src.get(plane)
                .and_then(|p| p.row(line))
                .and_then(|r| r.get(..n))
                .ok_or_else(|| unsupported("short input plane row"))
        };
        let luma = row(0, y, width)?;
        let u = row(1, cy, width.div_ceil(2))?;
        let v = row(2, cy, width.div_ceil(2))?;
        let red = red
            .row_mut(y)
            .expect("allocated output row")
            .as_chunks_mut::<2>()
            .0;
        let green = green
            .row_mut(y)
            .expect("allocated output row")
            .as_chunks_mut::<2>()
            .0;
        let blue = blue
            .row_mut(y)
            .expect("allocated output row")
            .as_chunks_mut::<2>()
            .0;
        for x in 0..width {
            let [g, b, r] = table.gbr([
                i64::from(luma[x]) << 19,
                i64::from(u[x / 2]) << 19,
                i64::from(v[x / 2]) << 19,
            ]);
            red[x] = [r as u8; 2];
            green[x] = [g as u8; 2];
            blue[x] = [b as u8; 2];
        }
    }
    frame.layout = PixelLayout::GBRP16LE;
    frame.storage = VideoStorage::Cpu(output);
    Ok(())
}
