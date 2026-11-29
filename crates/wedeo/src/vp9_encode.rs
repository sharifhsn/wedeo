//! Single-pass, lossless, 8-bit 4:2:0 VP9 encode through the Rust OxideAV backend.
use oxideav_core as ox;
use wedeo_core::*;

pub(crate) struct Factory;

fn invalid(detail: impl ToString) -> Error {
    Error::invalid_data("vp9 encoder", detail.to_string())
}

impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Vp9,
            name: "vp9",
            long_name: "Lossless VP9 (8-bit YUV420P, OxideAV)",
            media_type: MediaType::Video,
        }
    }
    fn open(
        &self,
        track: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("expected video parameters"))?;
        if !matches!(pass, PassMode::Single) || v.layout != PixelLayout::YUV420P {
            return Err(Error::unsupported(
                "vp9 encoder",
                "requires single-pass 8-bit YUV420P",
            ));
        }
        if v.width == 0
            || v.height == 0
            || u64::from(v.width) * u64::from(v.height) > 32 * 1024 * 1024
        {
            return Err(invalid("unsupported dimensions"));
        }
        let mut params = ox::CodecParameters::video(ox::CodecId::new("vp9"));
        params.width = Some(v.width);
        params.height = Some(v.height);
        params.pixel_format = Some(ox::PixelFormat::Yuv420P);
        params.options.insert("lossless", "true");
        let backend = Some(oxideav_vp9::make_encoder(&params).map_err(invalid)?);
        Ok(Box::new(Writer {
            params,
            backend,
            id: track.id,
            ready: None,
            drained: false,
        }))
    }
}

struct Writer {
    params: ox::CodecParameters,
    backend: Option<Box<dyn ox::Encoder>>,
    id: TrackId,
    ready: Option<Packet>,
    drained: bool,
}

impl Encoder for Writer {
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, hint: EncodeHint) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(invalid("picture after end of stream"));
        }
        let MediaUnit::Video(frame) = unit else {
            return Err(invalid("expected video picture"));
        };
        if self.params.width != Some(frame.width)
            || self.params.height != Some(frame.height)
            || frame.layout != PixelLayout::YUV420P
        {
            return Err(invalid("picture layout or size changed"));
        }
        if hint.target_qp.is_some_and(|q| q != 0) {
            return Err(Error::unsupported(
                "vp9 encoder",
                "lossless encoder requires QP 0",
            ));
        }
        let src = frame
            .planes()
            .ok_or_else(|| invalid("expected CPU picture"))?;
        if src.len() != 3 {
            return Err(invalid("expected three planes"));
        }
        let mut planes = Vec::with_capacity(3);
        for (i, plane) in src.iter().enumerate() {
            let (width, height) = frame
                .layout
                .plane_dims(frame.width, frame.height, i)
                .ok_or_else(|| invalid("missing plane geometry"))?;
            let mut data = Vec::with_capacity(width * height);
            for y in 0..height {
                data.extend_from_slice(
                    plane
                        .row(y)
                        .and_then(|r| r.get(..width))
                        .ok_or_else(|| invalid("short plane"))?,
                );
            }
            planes.push(ox::VideoPlane {
                stride: width,
                data,
            });
        }
        if hint.force_keyframe || self.backend.is_none() {
            self.backend = Some(oxideav_vp9::make_encoder(&self.params).map_err(invalid)?);
        }
        let encoder = self
            .backend
            .as_mut()
            .ok_or_else(|| invalid("missing encoder"))?;
        encoder
            .send_frame(&ox::Frame::Video(ox::VideoFrame {
                pts: (!frame.pts.is_none()).then(|| frame.pts.raw()),
                planes,
            }))
            .map_err(invalid)?;
        // This backend emits exactly one packet synchronously for every submitted frame.
        let packet = encoder.receive_packet().map_err(invalid)?;
        let mut out = Packet::new(Buffer::from_slice(&packet.data), self.id, frame.time_base);
        out.pts = frame.pts;
        out.dts = frame.pts;
        out.duration = frame.duration;
        if packet.flags.keyframe {
            out.flags.insert(PacketFlags::KEY)
        }
        self.ready = Some(out);
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.ready.take() {
            RecvStatus::Ready(p)
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.backend = None;
        self.ready = None;
        self.drained = false;
    }
}
