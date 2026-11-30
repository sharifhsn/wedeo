//! Reconstruct the selected HEIF presentation from its physical coded items.
//! Packet inspection and explicitly mapped tracks use the original demuxer.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use wedeo_core::*;
use wedeo_video_ops::{
    VideoContract,
    planar::{Kernel, PlanarResize},
};

fn bad(s: &'static str) -> Error {
    Error::invalid_data("heif/presentation", s)
}
fn decode(
    reg: &Registry,
    track: &TrackDescriptor,
    p: &Packet,
    pool: &Arc<BufferPool>,
) -> Result<VideoFrame> {
    let mut ctx = CodecContext::new(pool.clone());
    ctx.error_policy = ErrorPolicy::Strict;
    let mut dec = reg
        .find_decoder(track.codec_id)
        .ok_or_else(|| bad("missing image decoder"))?
        .open(track, ctx)?;
    if dec.send_packet(Some(p))? != SendStatus::Accepted {
        return Err(bad("decoder did not accept image"));
    }
    let mut result = None;
    let mut draining = false;
    loop {
        match dec.receive()? {
            RecvStatus::Ready(MediaUnit::Video(v)) if result.is_none() => result = Some(v),
            RecvStatus::Ready(_) => {
                return Err(bad("image item produced unexpected additional output"));
            }
            RecvStatus::NeedMore if !draining => {
                if dec.send_packet(None)? != SendStatus::Accepted {
                    return Err(bad("decoder failed to drain"));
                }
                draining = true;
            }
            RecvStatus::Eof => break,
            RecvStatus::NeedMore => return Err(bad("incomplete image at EOS")),
        }
    }
    result.ok_or_else(|| bad("image item produced no picture"))
}

fn assemble(
    grid: &ImageGrid,
    frames: &BTreeMap<TrackId, VideoFrame>,
    pool: &Arc<BufferPool>,
) -> Result<VideoFrame> {
    let first = grid
        .tiles
        .first()
        .and_then(|id| frames.get(id))
        .ok_or_else(|| bad("missing first tile"))?;
    if grid.tiles.len() == 1 && (first.width, first.height) == (grid.width, grid.height) {
        return Ok(first.clone());
    }
    let (w, h) = (grid.width, grid.height);
    let (tw, th) = (first.width, first.height);
    let layout = first.layout;
    if layout.packing != PlanePacking::Planar
        || tw == 0
        || th == 0
        || grid.columns != w.div_ceil(tw) as usize
        || grid.tiles.len() != grid.columns * h.div_ceil(th) as usize
    {
        return Err(bad("incompatible tile geometry"));
    }
    let mut planes = Vec::new();
    for i in 0..layout.plane_count() {
        let (bytes, rows) = layout
            .plane_dims(w, h, i)
            .ok_or_else(|| bad("invalid output plane"))?;
        let mut buf = pool.acquire(bytes * rows);
        let dest = buf
            .try_data_mut()
            .ok_or_else(|| bad("shared output plane"))?;
        for (idx, id) in grid.tiles.iter().enumerate() {
            let tile = frames.get(id).ok_or_else(|| bad("missing coded tile"))?;
            if tile.width != tw || tile.height != th || tile.layout != layout {
                return Err(bad("tile format differs within grid"));
            }
            let x = (idx % grid.columns) as u32 * tw;
            let y = (idx / grid.columns) as u32 * th;
            let (left, top) = layout
                .plane_dims(x, y, i)
                .ok_or_else(|| bad("invalid tile offset"))?;
            let (span, lines) = layout
                .plane_dims(tw.min(w - x), th.min(h - y), i)
                .ok_or_else(|| bad("invalid tile rectangle"))?;
            if left + span > bytes || top + lines > rows {
                return Err(bad("unaligned subsampled tile"));
            }
            let plane = tile
                .planes()
                .and_then(|planes| planes.get(i))
                .ok_or_else(|| bad("missing tile plane"))?;
            for row in 0..lines {
                let src = plane
                    .row(row)
                    .and_then(|r| r.get(..span))
                    .ok_or_else(|| bad("short tile row"))?;
                let at = (top + row) * bytes + left;
                dest[at..at + span].copy_from_slice(src);
            }
        }
        planes.push(BorderedPlane::from_buffer(
            buf,
            0,
            bytes as isize,
            bytes,
            rows,
        ));
    }
    let mut out = VideoFrame::from_planes(w, h, layout, planes);
    out.color = first.color;
    out.sar = first.sar;
    Ok(out)
}

fn convert(frame: VideoFrame, layout: PixelLayout, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
    use wedeo_video_ops::{SwsBackend, SwsOpList, SwsOptions, SwsScaler, planar::rgb};
    if frame.layout == layout {
        return Ok(frame);
    }
    let src = VideoContract::from_frame(&frame);
    let mut dst = src.clone();
    dst.layout = layout;
    let kernel = Kernel::from(SwsScaler::Bicubic);
    if rgb::supports(src.layout, layout) {
        dst.color = rgb::output_color(src.layout, layout, src.color);
        if layout.model == ColorModel::Rgb {
            dst.color.range = ColorRange::Full;
        }
        let mut ops = SwsOpList::build(&src, &dst, SwsOptions::default())?;
        ops.src = src.clone();
        ops.dst = dst;
        return rgb::Backend {
            kernel,
            accurate: false,
            bitexact: false,
            sar: frame.sar,
            input_range: src.color.range,
            input_matrix: src.color.matrix,
            input_location: src.color.chroma_location,
        }
        .compile(&ops)?
        .execute(&frame, pool);
    }
    PlanarResize::convert(&src, &dst, kernel, false, false)?.execute(frame, pool)
}

// Align coverage with coded color coordinates before the common final display
// transform. A separately mirrored or cropped auxiliary item has its own geometry.
fn aligned_alpha(
    alpha: VideoFrame,
    plan: &ImagePresentation,
    pool: &Arc<BufferPool>,
) -> Result<VideoFrame> {
    use wedeo_video_ops::{DisplayTransform, IDENTITY_DISPLAY_MATRIX};
    let color = &plan.color;
    if (alpha.width, alpha.height) == (color.width, color.height)
        && plan.crop == plan.alpha_crop
        && plan.display_matrix == plan.alpha_matrix
    {
        return Ok(alpha);
    }
    let c = DisplayTransform::from_matrix(&plan.display_matrix.unwrap_or(IDENTITY_DISPLAY_MATRIX))?;
    let a = DisplayTransform::from_matrix(&plan.alpha_matrix.unwrap_or(IDENTITY_DISPLAY_MATRIX))?;
    let (cw, ch) = plan.crop.display_size(color.width, color.height);
    let (aw, ah) = plan.alpha_crop.display_size(alpha.width, alpha.height);
    let (w, h) = c.output_dims(cw, ch);
    if (w, h) != a.output_dims(aw, ah) {
        return Err(bad("auxiliary alpha dimensions differ"));
    }
    let plane = alpha
        .planes()
        .and_then(|p| p.first())
        .ok_or_else(|| bad("missing auxiliary plane"))?;
    let mut buf = pool.acquire(color.width as usize * color.height as usize);
    let dst = buf
        .try_data_mut()
        .ok_or_else(|| bad("shared auxiliary output"))?;
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = c.map_to_src(x, y, cw, ch);
            let (ax, ay) = a.map_to_src(x, y, aw, ah);
            dst[((cy + plan.crop.top) * color.width + cx + plan.crop.left) as usize] = *plane
                .row((ay + plan.alpha_crop.top) as usize)
                .and_then(|r| r.get((ax + plan.alpha_crop.left) as usize))
                .ok_or_else(|| bad("auxiliary pixel outside image"))?;
        }
    }
    let packed = BorderedPlane::from_buffer(
        buf,
        0,
        color.width as isize,
        color.width as usize,
        color.height as usize,
    );
    Ok(VideoFrame::from_planes(
        color.width,
        color.height,
        PixelLayout::GRAY8,
        vec![packed],
    ))
}

fn merge_alpha(
    color: VideoFrame,
    alpha: VideoFrame,
    plan: &ImagePresentation,
    hint: Option<PixelLayout>,
    pool: &Arc<BufferPool>,
) -> Result<VideoFrame> {
    let supported = [
        PixelLayout::YUVA444P,
        PixelLayout::YUVA422P,
        PixelLayout::YUVA420P,
        PixelLayout::GBRAP,
        PixelLayout::RGBA8,
        PixelLayout::BGRA8,
        PixelLayout::ARGB8,
        PixelLayout::ABGR8,
    ];
    let mut fallback = color.layout;
    fallback.depth = SampleDepth::U8;
    fallback.alpha = AlphaMode::Straight;
    let turn = wedeo_video_ops::DisplayTransform::from_matrix(
        &plan
            .display_matrix
            .unwrap_or(wedeo_video_ops::IDENTITY_DISPLAY_MATRIX),
    )?;
    // transpose negotiates symmetric chroma planes. A requested 4:2:2 output
    // therefore converts after the quarter turn, as in FFmpeg's group graph.
    let eligible = |l: &PixelLayout| {
        supported.contains(l) && !(turn.swaps_axes() && *l == PixelLayout::YUVA422P)
    };
    let chosen = hint.filter(eligible).unwrap_or(if eligible(&fallback) {
        fallback
    } else {
        PixelLayout::YUVA444P
    });
    let alpha = aligned_alpha(convert(alpha, PixelLayout::GRAY8, pool)?, plan, pool)?;
    if (color.width, color.height) != (alpha.width, alpha.height) {
        return Err(bad("incompatible auxiliary alpha"));
    }
    let coverage = alpha
        .planes()
        .and_then(|p| p.first())
        .ok_or_else(|| bad("missing alpha plane"))?;
    if chosen.packing == PlanePacking::Packed {
        let mut image = convert(color, chosen, pool)?;
        let w = image.width as usize;
        let h = image.height as usize;
        let src = image
            .planes()
            .and_then(|p| p.first())
            .ok_or_else(|| bad("missing packed image"))?;
        let mut buffer = pool.acquire(w * 4 * h);
        let dst = buffer
            .try_data_mut()
            .ok_or_else(|| bad("shared packed image"))?;
        let a = if matches!(chosen.order, CompOrder::Argb | CompOrder::Abgr) {
            0
        } else {
            3
        };
        for y in 0..h {
            let row = &mut dst[y * w * 4..(y + 1) * w * 4];
            row.copy_from_slice(
                src.row(y)
                    .and_then(|r| r.get(..w * 4))
                    .ok_or_else(|| bad("short color row"))?,
            );
            for (pixel, &sample) in row
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(coverage.row(y).ok_or_else(|| bad("short alpha row"))?)
            {
                pixel[a] = sample;
            }
        }
        image.storage = VideoStorage::Cpu(vec![BorderedPlane::from_buffer(
            buffer,
            0,
            (w * 4) as isize,
            w * 4,
            h,
        )]);
        return Ok(image);
    }
    let mut plain = chosen;
    plain.alpha = AlphaMode::None;
    let mut image = convert(color, plain, pool)?;
    let VideoStorage::Cpu(planes) = &mut image.storage else {
        return Err(bad("missing color planes"));
    };
    planes.push(coverage.clone());
    image.layout = chosen;
    Ok(image)
}

pub fn present(
    reg: &Registry,
    mut demux: Box<dyn Demuxer>,
    hint: Option<PixelLayout>,
) -> Result<Box<dyn Demuxer>> {
    let Some(plan) = demux.header().image_presentation.clone() else {
        return Ok(demux);
    };
    let ids: BTreeSet<_> = plan
        .color
        .tiles
        .iter()
        .chain(plan.alpha.iter().flat_map(|a| a.tiles.iter()))
        .copied()
        .collect();
    let mut pixels = 0u64;
    for &id in &ids {
        let v = demux
            .header()
            .track(id)
            .and_then(|t| t.params.video())
            .ok_or_else(|| bad("missing tile track"))?;
        pixels = pixels
            .checked_add(u64::from(v.width) * u64::from(v.height))
            .ok_or_else(|| bad("tile pixel count overflow"))?;
    }
    if pixels > 64 * 1024 * 1024 {
        return Err(bad("image components exceed the decoded pixel limit"));
    }
    let pool = BufferPool::new();
    let mut frames = BTreeMap::new();
    while frames.len() < ids.len() {
        match demux.read_packet()? {
            RecvStatus::Ready(p) if ids.contains(&p.track_id) => {
                let t = demux
                    .header()
                    .track(p.track_id)
                    .ok_or_else(|| bad("missing image track"))?;
                let frame = decode(reg, t, &p, &pool)?;
                let v = t.params.video().ok_or_else(|| bad("not an image"))?;
                if (frame.width, frame.height) != (v.width, v.height) {
                    return Err(bad("decoded dimensions differ from item properties"));
                }
                if frames.insert(p.track_id, frame).is_some() {
                    return Err(bad("duplicate image packet"));
                }
            }
            RecvStatus::Ready(_) | RecvStatus::NeedMore => continue,
            RecvStatus::Eof => return Err(bad("missing image item at EOF")),
        }
    }
    let mut color = assemble(&plan.color, &frames, &pool)?;
    if let Some(grid) = &plan.alpha {
        color = merge_alpha(color, assemble(grid, &frames, &pool)?, &plan, hint, &pool)?;
    }
    color.crop = plan.crop;
    color.sar = plan.sar;
    crate::raw_video::from_still(color, plan.display_matrix)
}
