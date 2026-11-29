//! Preserve the VP9 sequence reference state and copy only visible native samples.
use std::sync::Arc;

use oxideav_vp9::Vp9SequenceDecoder;
use wedeo_core::*;
use wedeo_syntax::vp9::parse_frame_header;

#[derive(Default)]
pub(crate) struct Sequence {
    decoder: Vp9SequenceDecoder,
    current: Option<(PixelLayout, ColorDesc)>,
    refs: [Option<(PixelLayout, ColorDesc)>; 8],
}

impl Sequence {
    pub(crate) fn decode(
        &mut self,
        data: &[u8],
        pkt: &Packet,
        sar: Rational,
        fallback: ColorDesc,
        pool: &Arc<BufferPool>,
    ) -> Result<Option<VideoFrame>> {
        let h = parse_frame_header(data)?;
        if h.width
            .zip(h.height)
            .is_some_and(|(w, h)| u64::from(w) * u64::from(h) > 32 * 1024 * 1024)
        {
            return Err(Error::unsupported("vp9", "picture exceeds 32 megapixels"));
        }
        let params = if let Some(slot) = h.show_existing_frame {
            self.refs[usize::from(slot)]
        } else if h.bit_depth.is_some() {
            let layout = h
                .pixel_layout
                .ok_or_else(|| Error::unsupported("vp9", "unsupported chroma subsampling"))?;
            let mut color = h.color;
            color.chroma_location = fallback.chroma_location;
            Some((layout, color))
        } else {
            self.current
        }
        .ok_or_else(|| {
            Error::invalid_data("vp9", "frame references uninitialized picture parameters")
        })?;
        let decoded = self
            .decoder
            .push_frame(data)
            .map_err(|e| Error::invalid_data("vp9", e.to_string()))?;
        if h.show_existing_frame.is_none() {
            self.current = Some(params);
            for (slot, item) in self.refs.iter_mut().enumerate() {
                if h.refresh_frame_flags & (1 << slot) != 0 {
                    *item = Some(params)
                }
            }
        }
        let Some(p) = decoded else { return Ok(None) };
        let (layout, color) = params;
        if layout.depth.bits() != p.bit_depth {
            return Err(Error::invalid_data(
                "vp9",
                "decoded bit depth differs from header",
            ));
        }
        let mut planes = Vec::with_capacity(3);
        for (index, samples) in [p.y, p.u, p.v].into_iter().enumerate() {
            let (width_bytes, height) = layout
                .plane_dims(p.width, p.height, index)
                .ok_or_else(|| Error::invalid_data("vp9", "invalid plane layout"))?;
            let size = width_bytes
                .checked_mul(height)
                .ok_or_else(|| Error::invalid_data("vp9", "plane size overflow"))?;
            let sample_bytes = if p.bit_depth == 8 { 1 } else { 2 };
            if size / sample_bytes != samples.len() {
                return Err(Error::invalid_data(
                    "vp9",
                    "decoded plane dimensions differ from header",
                ));
            }
            let mut buf = pool.acquire_reused(size);
            let dst = buf
                .try_data_mut()
                .ok_or_else(|| Error::internal("vp9", "shared output plane"))?;
            if sample_bytes == 1 {
                for (byte, sample) in dst.iter_mut().zip(samples) {
                    *byte = sample as u8;
                }
            } else {
                for (bytes, sample) in dst.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                    *bytes = sample.to_le_bytes();
                }
            }
            planes.push(BorderedPlane::from_buffer(
                buf,
                0,
                width_bytes as isize,
                width_bytes,
                height,
            ));
        }
        let mut frame = VideoFrame::from_planes(p.width, p.height, layout, planes);
        frame.color = color;
        frame.sar = sar;
        frame.pkt_dts = pkt.dts;
        frame.time_base = pkt.time_base;
        frame.pts = if pkt.pts.is_known() { pkt.pts } else { pkt.dts };
        frame.duration = pkt.duration;
        frame.picture_type = if h.is_keyframe || h.intra_only {
            PictureType::I
        } else {
            PictureType::P
        };
        if h.is_keyframe {
            frame.flags.insert(FrameFlags::KEY);
        }
        Ok(Some(frame))
    }
}
