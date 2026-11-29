//! VP8 reference pictures and entropy state persist between container packets.
use std::sync::Arc;

use oxideav_vp8::Vp8DecoderState;
use wedeo_core::*;

const PIXEL_LIMIT: u64 = 32 * 1024 * 1024;

pub(crate) struct Factory;

impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Vp8,
            name: "vp8",
            long_name: "VP8 (OxideAV)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, track: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let color = track
            .params
            .video()
            .ok_or_else(|| Error::invalid_data("vp8", "missing video parameters"))?
            .color;
        Ok(Box::new(Pictures {
            state: Vp8DecoderState::new().with_max_pixels_per_frame(PIXEL_LIMIT),
            color,
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Pictures {
    state: Vp8DecoderState,
    color: ColorDesc,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl Decoder for Pictures {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(pkt) = packet else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(Error::invalid_data("vp8", "packet after end of stream"));
        }
        let bytes = pkt.data.data();
        let tag = *bytes
            .first()
            .ok_or_else(|| Error::invalid_data("vp8", "empty packet"))?;
        let decoded = self
            .state
            .decode_frame(bytes)
            .map_err(|e| Error::invalid_data("vp8", e.to_string()))?;
        // Invisible alternate references update prediction state without presentation.
        if tag & 0x10 == 0 {
            return Ok(SendStatus::Accepted);
        }
        let (w, h) = (decoded.width as usize, decoded.height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let plane = |bytes: &[u8], width: usize, height: usize| {
            BorderedPlane::from_buffer(Buffer::from_slice(bytes), 0, width as isize, width, height)
        };
        let mut frame = VideoFrame::from_planes(
            decoded.width,
            decoded.height,
            PixelLayout::YUV420P,
            vec![
                plane(&decoded.y, w, h),
                plane(&decoded.u, cw, ch),
                plane(&decoded.v, cw, ch),
            ],
        );
        frame.color = self.color;
        frame.pts = pkt.pts;
        frame.pkt_dts = pkt.dts;
        frame.time_base = pkt.time_base;
        frame.duration = pkt.duration;
        if tag & 1 == 0 {
            frame.picture_type = PictureType::I;
            frame.flags.insert(FrameFlags::KEY);
        } else {
            frame.picture_type = PictureType::P;
        }
        self.ready = Some(frame);
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(frame) = self.ready.take() {
            RecvStatus::Ready(MediaUnit::Video(frame))
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.state = Vp8DecoderState::new().with_max_pixels_per_frame(PIXEL_LIMIT);
        self.ready = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
pub(crate) fn register(reg: &mut Registry) {
    reg.register_decoder(Arc::new(Factory));
}
