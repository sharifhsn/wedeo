//! FFV1 maintains per-slice probability state across inter pictures.
use oxideav_core as ox;
use wedeo_core::*;

fn invalid(reason: impl ToString) -> Error {
    Error::invalid_data("ffv1", reason.to_string())
}
pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Ffv1,
            name: "ffv1",
            long_name: "FFV1 lossless video (OxideAV)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, track: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?;
        if v.width == 0
            || v.height == 0
            || u64::from(v.width) * u64::from(v.height) > 32 * 1024 * 1024
        {
            return Err(invalid("invalid picture dimensions"));
        }
        let mut params = ox::CodecParameters::video(ox::CodecId::new("ffv1"));
        params.width = Some(v.width);
        params.height = Some(v.height);
        params.extradata.clone_from(&v.extradata);
        let inline = params.extradata.is_empty();
        let layout = if inline {
            None
        } else {
            Some(wedeo_syntax::ffv1::layout(&params.extradata, false)?)
        };
        let mut codecs = ox::CodecRegistry::new();
        oxideav_ffv1::register_codecs(&mut codecs);
        let decoder = codecs.first_decoder(&params).map_err(invalid)?;
        Ok(Box::new(Pictures {
            decoder,
            inline,
            layout,
            width: v.width,
            height: v.height,
            color: v.color,
            sar: v.sar,
            health: StreamHealth::new(),
            ready: None,
            drained: false,
            reset_error: None,
        }))
    }
}
struct Pictures {
    decoder: Box<dyn ox::Decoder>,
    inline: bool,
    layout: Option<PixelLayout>,
    width: u32,
    height: u32,
    color: ColorDesc,
    sar: Rational,
    health: StreamHealth,
    ready: Option<VideoFrame>,
    drained: bool,
    reset_error: Option<Error>,
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if let Some(e) = &self.reset_error {
            return Err(e.clone());
        }
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            if !self.drained {
                self.decoder.flush().map_err(invalid)?;
                self.drained = true;
            }
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(invalid("packet after EOS"));
        }
        if self.inline && (self.layout.is_none() || p.flags.contains(PacketFlags::KEY)) {
            self.layout = Some(wedeo_syntax::ffv1::layout(p.data.data(), true)?);
        }
        let layout = self
            .layout
            .ok_or_else(|| invalid("missing frame configuration"))?;
        let base = ox::TimeBase::new(i64::from(p.time_base.num), i64::from(p.time_base.den));
        let mut packet = ox::Packet::new(p.track_id.0, base, p.data.data().to_vec());
        packet.flags.keyframe = p.flags.contains(PacketFlags::KEY);
        packet.pts = p.pts.is_known().then(|| p.pts.raw());
        self.decoder.send_packet(&packet).map_err(invalid)?;
        let ox::Frame::Video(frame) = self.decoder.receive_frame().map_err(invalid)? else {
            return Err(invalid("expected a decoded picture"));
        };
        let mut planes = Vec::with_capacity(layout.plane_count());
        if layout == PixelLayout::BGRA8 {
            // Eight significant RGBA bits are carried as unshifted 16-bit
            // GBRAP words in OxideAV. FFV1's public eight-bit alpha layout is BGRA.
            let source = frame.image_planes();
            let n = self.width as usize * self.height as usize;
            if source.len() != 4
                || source
                    .iter()
                    .any(|p| p.stride != 2 * self.width as usize || p.data.len() != 2 * n)
            {
                return Err(invalid("incorrect eight-bit RGBA storage"));
            }
            let mut buffer = Buffer::new(n * 4);
            for (i, px) in buffer
                .try_data_mut()
                .unwrap()
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                for (d, c) in px.iter_mut().zip([1, 0, 2, 3]) {
                    let b = &source[c].data;
                    *d = u8::try_from(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
                        .map_err(|_| invalid("sample exceeds eight coded bits"))?;
                }
            }
            planes.push(BorderedPlane::from_buffer(
                buffer,
                0,
                4 * self.width as isize,
                4 * self.width as usize,
                self.height as usize,
            ));
        } else {
            if frame.image_planes().len() != layout.plane_count() {
                return Err(invalid("unexpected decoded plane count"));
            }
            for (i, src) in frame.image_planes().iter().enumerate() {
                let (w, h) = layout
                    .plane_dims(self.width, self.height, i)
                    .ok_or_else(|| invalid("unknown plane dimensions"))?;
                if src.stride != w || src.data.len() != w * h {
                    return Err(invalid(
                        "decoded stride or size disagrees with configuration",
                    ));
                }
                planes.push(BorderedPlane::from_buffer(
                    Buffer::from_slice(&src.data),
                    0,
                    w as isize,
                    w,
                    h,
                ));
            }
        }
        let mut f = VideoFrame::from_planes(self.width, self.height, layout, planes);
        f.color = self.color;
        f.sar = self.sar;
        f.pts = p.pts;
        f.pkt_dts = p.dts;
        f.duration = p.duration;
        f.time_base = p.time_base;
        if p.flags.contains(PacketFlags::KEY) {
            f.flags.insert(FrameFlags::KEY);
        }
        self.ready = Some(f);
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(f) = self.ready.take() {
            return Ok(RecvStatus::Ready(MediaUnit::Video(f)));
        }
        if self.drained {
            match self.decoder.receive_frame() {
                Err(ox::Error::Eof) => Ok(RecvStatus::Eof),
                Err(e) => Err(invalid(e)),
                Ok(_) => Err(invalid("unexpected delayed FFV1 picture")),
            }
        } else {
            Ok(RecvStatus::NeedMore)
        }
    }
    fn flush(&mut self) {
        self.ready = None;
        self.drained = false;
        if self.inline {
            self.layout = None;
        }
        self.reset_error = self.decoder.reset().err().map(invalid);
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
