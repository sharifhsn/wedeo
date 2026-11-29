//! MPEG-1/2 picture reconstruction. A packet token follows the picture through
//! reference reordering so container PTS, DTS and duration remain associated.
use std::{collections::VecDeque, sync::Arc};
use veloster_mpeg2v as mpeg;
use wedeo_core::*;
use wedeo_syntax::mpeg12::{SequenceSignal, units};
fn invalid(e: impl ToString) -> Error {
    Error::invalid_data("mpegvideo", e.to_string())
}

pub(crate) struct Factory(pub CodecId);
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        if self.0 == CodecId::Mpeg1video {
            &DecoderDescriptor {
                codec_id: CodecId::Mpeg1video,
                name: "mpeg1video",
                long_name: "MPEG-1 video",
                media_type: MediaType::Video,
            }
        } else {
            &DecoderDescriptor {
                codec_id: CodecId::Mpeg2video,
                name: "mpeg2video",
                long_name: "MPEG-2 video",
                media_type: MediaType::Video,
            }
        }
    }
    fn open(&self, t: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = t
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?;
        let mut state = Pictures {
            backend: mpeg::Decoder::new(),
            signal: Default::default(),
            queue: VecDeque::new(),
            clocks: VecDeque::new(),
            serial: 0,
            next_display: None,
            drained: false,
            initialized: false,
            extradata: v.extradata.clone(),
            policy: ctx.error_policy,
            track: t.id,
            pool: ctx.pool,
            time_base: t.time_base,
            color: v.color,
            sar: v.sar,
            health: StreamHealth::new(),
        };
        state.initialize()?;
        Ok(Box::new(state))
    }
}
struct Clock {
    temporal_ref: u16,
    field: u8,
    id: i64,
    pts: Timestamp,
    dts: Timestamp,
    duration: i64,
    time_base: Rational,
}
struct Pictures {
    backend: mpeg::Decoder,
    signal: SequenceSignal,
    queue: VecDeque<mpeg::Picture>,
    clocks: VecDeque<Clock>,
    serial: i64,
    next_display: Option<(Timestamp, Rational)>,
    drained: bool,
    initialized: bool,
    extradata: Vec<u8>,
    policy: ErrorPolicy,
    track: TrackId,
    pool: Arc<BufferPool>,
    time_base: Rational,
    color: ColorDesc,
    sar: Rational,
    health: StreamHealth,
}
impl Pictures {
    fn damaged(&mut self, packet: Option<&Packet>) -> Result<()> {
        let detail = self.backend.last_error().unwrap_or("damaged MPEG slice");
        self.health.record(HealthEvent {
            track: self.track,
            pts: packet.map_or(Timestamp::NONE, |p| p.pts),
            byte_offset: packet.and_then(|p| p.pos),
            kind: HealthIssue::CorruptSyntax,
            detail,
        });
        if self.policy == ErrorPolicy::Strict {
            Err(invalid(detail))
        } else {
            Ok(())
        }
    }
    fn initialize(&mut self) -> Result<()> {
        if !self.initialized && !self.extradata.is_empty() {
            for (_, u) in units(&self.extradata) {
                self.signal.observe(u)?
            }
            self.backend.decode(&self.extradata, -1).map_err(invalid)?;
        }
        self.initialized = true;
        Ok(())
    }
    fn output(&mut self, p: mpeg::Picture) -> Result<VideoFrame> {
        let layout = match p.chroma {
            mpeg::ChromaFormat::Yuv420 => PixelLayout::YUV420P,
            mpeg::ChromaFormat::Yuv422 => PixelLayout::YUV422P,
            mpeg::ChromaFormat::Yuv444 => PixelLayout::YUV444P,
        };
        let mut planes = Vec::with_capacity(3);
        for (i, bytes) in [p.y, p.cb, p.cr].into_iter().enumerate() {
            let (w, h) = layout
                .plane_dims(p.width, p.height, i)
                .ok_or_else(|| invalid("unknown plane layout"))?;
            if bytes.len() != w * h {
                return Err(invalid("incorrect decoded plane size"));
            }
            planes.push(BorderedPlane::from_buffer(
                self.pool.acquire_from_slice(&bytes),
                0,
                w as isize,
                w,
                h,
            ));
        }
        let mut f = VideoFrame::from_planes(p.width, p.height, layout, planes);
        f.time_base = self.time_base;
        f.sar = self.sar;
        f.color = self.color;
        if let Some((primaries, transfer, matrix)) = p.info.colour {
            f.color.primaries = ColorPrimaries::from_cicp(primaries);
            f.color.transfer = TransferCharacteristic::from_cicp(transfer);
            f.color.matrix = MatrixCoefficients::from_cicp(matrix);
        }
        f.picture_type = match p.picture_type {
            mpeg::PictureType::I | mpeg::PictureType::D => PictureType::I,
            mpeg::PictureType::P => PictureType::P,
            mpeg::PictureType::B => PictureType::B,
        };
        if f.picture_type == PictureType::I {
            f.flags.insert(FrameFlags::KEY)
        }
        if !p.progressive_frame {
            f.flags.insert(FrameFlags::INTERLACED)
        }
        if p.top_field_first {
            f.flags.insert(FrameFlags::TOP_FIELD_FIRST)
        }
        if let Some(idx) = self.clocks.iter().position(|c| c.id == p.pts) {
            let c = self.clocks.remove(idx).expect("index in same queue");
            f.pts = c.pts;
            f.pkt_dts = c.dts;
            f.duration = c.duration;
            f.time_base = c.time_base;
            if p.field_pictures
                && self.clocks.get(idx).is_some_and(|next| {
                    next.id == c.id + 1
                        && next.temporal_ref == c.temporal_ref
                        && matches!((next.field, c.field), (1, 2) | (2, 1))
                })
            {
                self.clocks.remove(idx);
            }
        }
        // A reordered anchor can legitimately lack PTS in a program stream.
        // Once in display order the previous frame duration provides its presentation clock.
        if f.pts.is_none()
            && let Some((pts, tb)) = self.next_display
            && tb == f.time_base
        {
            f.pts = pts;
        }
        self.next_display = if f.duration > 0 {
            f.pts.checked_add(f.duration).map(|t| (t, f.time_base))
        } else {
            None
        };
        Ok(f)
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        self.initialize()?;
        let Some(p) = p else {
            if !self.drained {
                let errors = self.backend.errors();
                self.queue.extend(self.backend.flush());
                if errors != self.backend.errors() {
                    self.damaged(None)?;
                }
                self.drained = true;
            }
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(invalid("packet after EOS"));
        }
        let bytes = p.data.data();
        if bytes.is_empty() {
            return Err(invalid("empty MPEG video packet"));
        }
        let mut temporal = None;
        let mut field = 3;
        for (_, u) in units(bytes) {
            self.signal.observe(u)?;
            if u[0] == 0 && temporal.is_none() {
                let head = u.get(1..3).ok_or_else(|| invalid("short picture header"))?;
                temporal = Some(u16::from_be_bytes([head[0], head[1]]) >> 6);
            } else if temporal.is_some() && u[0] == 0xb5 && u.get(1).is_some_and(|b| b >> 4 == 8) {
                field = *u
                    .get(3)
                    .ok_or_else(|| invalid("short picture coding extension"))?
                    & 3;
            }
        }
        // A receiver may join a transport mid-GOP, before the first sequence header.
        if self.signal.size.is_none() {
            if temporal.is_some() {
                self.health.record(HealthEvent {
                    track: p.track_id,
                    pts: p.pts,
                    byte_offset: p.pos,
                    kind: HealthIssue::MissingRef,
                    detail: "picture before first MPEG sequence header",
                });
                if self.policy == ErrorPolicy::Strict {
                    return Err(invalid("picture before first MPEG sequence header"));
                }
            }
            return Ok(SendStatus::Accepted);
        }
        if self.signal.size.is_some_and(|(w, h, _)| w == 0 || h == 0) {
            return Err(invalid("invalid MPEG picture dimensions"));
        }
        if self
            .signal
            .size
            .is_some_and(|(_, _, l)| l == PixelLayout::YUV444P)
        {
            return Err(Error::unsupported(
                "mpegvideo",
                "4:4:4 picture reconstruction is unsupported",
            ));
        }
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or_else(|| invalid("picture count overflow"))?;
        if let Some(temporal_ref) = temporal {
            if self.clocks.len() >= 256 {
                return Err(invalid("excess unmatched picture clocks"));
            }
            self.clocks.push_back(Clock {
                temporal_ref,
                field,
                id: self.serial,
                pts: p.pts,
                dts: p.dts,
                duration: p.duration,
                time_base: p.time_base,
            });
        }
        let errors = self.backend.errors();
        let decoded = self.backend.decode(bytes, self.serial).map_err(invalid)?;
        if self.backend.errors() != errors {
            self.damaged(Some(p))?;
        }
        self.queue.extend(decoded);
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(RecvStatus::Ready(MediaUnit::Video(self.output(p)?)));
        }
        Ok(if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.backend = mpeg::Decoder::new();
        self.initialized = false;
        self.queue.clear();
        self.clocks.clear();
        self.serial = 0;
        self.next_display = None;
        self.drained = false;
        self.signal = Default::default();
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
