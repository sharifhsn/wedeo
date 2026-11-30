//! High 10 and High 4:2:2 picture reconstruction. Caller metadata follows the
//! upstream decoder's delayed previous-picture finalization and POC reordering.
use rust_h264::decoder::{Frame, OrderedDecoder};
use rust_h264::nal::{NalUnit, NalUnitType};
use std::borrow::Cow;
use std::collections::VecDeque;
use wedeo_core::*;
use wedeo_syntax::h264::{self, ParamSetStore, SliceHeaderPrefix, Sps};

mod fields;
mod predictive;
use predictive::PredictiveDecoder;

#[derive(Clone, Copy)]
pub(super) enum Profile {
    High,
    Predictive,
}
enum Engine {
    Ordered(Box<OrderedDecoder<Clock>>),
    Predictive(PredictiveDecoder),
}
impl Profile {
    fn decoder(self) -> Result<Engine> {
        match self {
            Self::High => Ok(Engine::Ordered(Box::default())),
            Self::Predictive => Ok(Engine::Predictive(PredictiveDecoder::new()?)),
        }
    }
}

fn bad(s: impl ToString) -> Error {
    Error::invalid_data("h264", s.to_string())
}
fn select(s: &Sps) -> Result<Option<Profile>> {
    valid(s)?;
    Ok(
        if s.chroma_format_idc == 3 || s.qpprime_y_zero_transform_bypass {
            Some(Profile::Predictive)
        } else if s.decoder_applies_crop() {
            Some(Profile::High)
        } else {
            None
        },
    )
}
fn valid(s: &Sps) -> Result<()> {
    if s.chroma_format_idc > 3
        || s.separate_colour_plane_flag
        || !matches!(s.bit_depth_luma, 8 | 10)
        || s.bit_depth_luma != s.bit_depth_chroma
    {
        return Err(Error::unsupported(
            "h264",
            "unsupported AVC chroma or sample depth",
        ));
    }
    let pixels = u64::from(s.coded_width()) * u64::from(s.coded_height());
    if pixels == 0 || pixels > 32 * 1024 * 1024 || s.max_num_ref_frames > 16 {
        return Err(bad("invalid AVC decoded-picture geometry"));
    }
    Ok(())
}
pub(super) fn profile(t: &TrackDescriptor) -> Result<Option<Profile>> {
    let v = t
        .params
        .video()
        .ok_or_else(|| bad("expected AVC parameters"))?;
    let mut selected =
        if v.layout.subsampling == Subsampling::Cs444 && v.layout.model != ColorModel::Gray {
            Some(Profile::Predictive)
        } else if v.layout.model == ColorModel::Gray
            || v.layout.depth != SampleDepth::U8
            || v.layout.subsampling != Subsampling::Cs420
        {
            Some(Profile::High)
        } else {
            None
        };
    let mut inspect = |raw: &[u8]| -> Result<()> {
        if raw.first().is_some_and(|b| b & 31 == 7) {
            let s = Sps::parse_nal(raw)?;
            let profile = select(&s)?;
            if matches!(profile, Some(Profile::Predictive)) || selected.is_none() {
                selected = profile;
            }
        }
        Ok(())
    };
    if v.extradata.first() == Some(&1) {
        for n in &h264::parse_avcc(&v.extradata)?.sps {
            inspect(n)?;
        }
    } else {
        for n in h264::iter_annexb_nals(&v.extradata) {
            inspect(n?.raw)?;
        }
    }
    Ok(selected)
}
#[derive(Clone, Copy)]
struct Clock {
    width: u32,
    height: u32,
    flags: FrameFlags,
    pts: Timestamp,
    dts: Timestamp,
    base: Rational,
    duration: i64,
    discard: bool,
    key: bool,
    kind: PictureType,
    color: ColorDesc,
    sar: Rational,
    crop: CropRect,
    layout: PixelLayout,
}
impl Clock {
    fn frame(self, width: u32, height: u32, planes: Vec<BorderedPlane>) -> VideoFrame {
        let mut out = VideoFrame::from_planes(width, height, self.layout, planes);
        out.pts = self.pts;
        out.pkt_dts = self.dts;
        out.duration = self.duration;
        out.time_base = self.base;
        out.crop = self.crop;
        out.color = self.color;
        out.sar = self.sar;
        out.picture_type = self.kind;
        out.flags |= self.flags;
        if self.key {
            out.flags.insert(FrameFlags::KEY);
        }
        out
    }
}
struct Pixels(Vec<u8>);
impl ExternalCpuBuffer for Pixels {
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}
pub(super) struct Pictures {
    timing: Vec<u8>,
    previous_interlaced: bool,
    x264_build: Option<u32>,
    v: VideoStreamParams,
    sets: ParamSetStore,
    scratch: Vec<u8>,
    decoder: Engine,
    profile: Profile,
    ready: VecDeque<VideoFrame>,
    length: Option<u8>,
    done: bool,
    health: StreamHealth,
    failure: Option<Error>,
}
impl Pictures {
    pub fn open(track: &TrackDescriptor, profile: Profile) -> Result<Self> {
        let v = track
            .params
            .video()
            .ok_or_else(|| bad("missing AVC parameters"))?
            .clone();
        let mut s = Self {
            timing: Vec::new(),
            previous_interlaced: false,
            x264_build: None,
            v,
            sets: ParamSetStore::new(),
            scratch: Vec::new(),
            decoder: profile.decoder()?,
            profile,
            ready: VecDeque::new(),
            length: None,
            done: false,
            health: StreamHealth::new(),
            failure: None,
        };
        s.configure()?;
        Ok(s)
    }
    fn configure(&mut self) -> Result<()> {
        let extra = self.v.extradata.clone();
        if extra.first() == Some(&1) {
            let conf = h264::parse_avcc(&extra)?;
            self.length = Some(conf.nal_length_size);
            for n in conf.sps.iter().chain(&conf.pps) {
                self.nal(n, None)?;
            }
        } else {
            for n in h264::iter_annexb_nals(&extra) {
                self.nal(n?.raw, None)?;
            }
        }
        if let Engine::Predictive(full) = &mut self.decoder {
            full.submit(&mut self.ready)?;
        }
        Ok(())
    }
    fn picture(&self, f: Frame, m: Clock) -> Result<VideoFrame> {
        let mut planes = Vec::with_capacity(m.layout.plane_count());
        if f.bit_depth != m.layout.depth.bits() {
            return Err(bad("AVC output precision disagrees with SPS"));
        }
        for (i, data) in [f.y, f.u, f.v]
            .into_iter()
            .enumerate()
            .take(m.layout.plane_count())
        {
            let (w, h) = m
                .layout
                .plane_dims(f.width, f.height, i)
                .ok_or_else(|| bad("bad AVC plane dimensions"))?;
            if w.checked_mul(h) != Some(data.len()) {
                return Err(bad("AVC output plane length disagrees with SPS"));
            }
            planes.push(BorderedPlane::from_buffer(
                Buffer::from_external(Box::new(Pixels(data))),
                0,
                w as isize,
                w,
                h,
            ));
        }
        Ok(m.frame(f.width, f.height, planes))
    }
    fn enqueue(&mut self, frames: Vec<(Frame, Clock)>) -> Result<()> {
        for (f, m) in frames {
            if !m.discard {
                let v = self.picture(f, m)?;
                self.ready.push_back(v);
            }
        }
        Ok(())
    }
    fn nal(&mut self, raw: &[u8], packet: Option<&Packet>) -> Result<()> {
        let h = *raw.first().ok_or_else(|| bad("empty AVC NAL"))?;
        if h & 128 != 0 {
            return Err(bad("invalid AVC NAL header"));
        }
        let ty = h & 31;
        if ty == 7 {
            valid(self.sets.parse_sps_nal(raw)?)?;
        } else if ty == 8 {
            self.sets.parse_pps_nal(raw)?;
        }
        let rbsp = if (ty == 6 || matches!(self.decoder, Engine::Ordered(_)))
            && raw[1..].windows(3).any(|s| s == [0, 0, 3])
        {
            Cow::Owned(h264::nal_to_rbsp(&raw[1..]))
        } else {
            Cow::Borrowed(&raw[1..])
        };
        if ty == 6 {
            for (kind, body) in fields::sei_messages(&rbsp) {
                if kind == 1 {
                    self.timing.clear();
                    self.timing.extend_from_slice(&body[..body.len().min(64)]);
                } else if kind == 5
                    && let Some(build) = fields::x264_build(body)
                {
                    self.x264_build = Some(build);
                }
            }
        }
        let mut meta = Clock {
            width: self.v.width,
            height: self.v.height,
            flags: FrameFlags::empty(),
            pts: Timestamp::NONE,
            dts: Timestamp::NONE,
            base: Rational::new(1, 1),
            duration: 0,
            discard: false,
            key: false,
            kind: PictureType::None,
            color: self.v.color,
            sar: self.v.sar,
            crop: self.v.crop,
            layout: self.v.layout,
        };
        if matches!(ty, 1 | 5) {
            let p = packet.ok_or_else(|| bad("picture in AVC configuration"))?;
            let slice = SliceHeaderPrefix::parse_nal(raw, &self.sets, &mut self.scratch)?;
            let pps = self
                .sets
                .pps(slice.pps_id)
                .ok_or_else(|| bad("missing active AVC PPS"))?;
            let sps = self
                .sets
                .sps(pps.sps_id)
                .ok_or_else(|| bad("missing active AVC SPS"))?;
            // h264_mb.c uses different lossless 8x8 intra prediction for old
            // x264. A standards-mode result here can have incorrect luma.
            if self.x264_build.is_some_and(|v| v < 151)
                && sps.profile_idc == 244
                && sps.qpprime_y_zero_transform_bypass
                && pps.transform_8x8_mode
            {
                return Err(Error::unsupported(
                    "h264",
                    "legacy x264 lossless 8x8 intra prediction",
                ));
            }
            if let Some(id) = slice.pic_id {
                meta.flags = fields::flags(sps, id, &self.timing, self.previous_interlaced);
                self.previous_interlaced = meta.flags.contains(FrameFlags::INTERLACED);
            }
            if (sps.chroma_format_idc == 3 || sps.qpprime_y_zero_transform_bypass)
                && !matches!(self.profile, Profile::Predictive)
            {
                return Err(bad("changing to full chroma requires a new AVC decoder"));
            }
            meta.width = sps.display_width();
            meta.height = sps.display_height();
            meta.layout = sps.pixel_layout();
            meta.pts = p.pts;
            meta.dts = p.dts;
            meta.duration = p.duration;
            meta.base = p.time_base;
            meta.key = ty == 5;
            meta.kind = match slice.slice_type {
                0 | 3 => PictureType::P,
                1 => PictureType::B,
                _ => PictureType::I,
            };
            meta.discard = p.flags.contains(PacketFlags::DISCARD);
            if meta.color == ColorDesc::UNSPECIFIED {
                meta.color = sps.vui.color;
            }
            if sps.vui.sar.is_valid() {
                meta.sar = sps.vui.sar;
            }
            // The Rust decoder returns the SPS display window already cropped.
            if meta.crop == sps.crop
                && self.v.width == sps.coded_width()
                && self.v.height == sps.coded_height()
            {
                meta.crop = CropRect::ZERO;
            }
        }
        let decoder = match &mut self.decoder {
            Engine::Predictive(full) => {
                return full.push_nal(raw, matches!(ty, 1 | 5).then_some(meta));
            }
            Engine::Ordered(decoder) => decoder,
        };
        let nal = NalUnit {
            nal_ref_idc: (h >> 5) & 3,
            nal_unit_type: NalUnitType::from(ty),
            rbsp,
        };
        let ready = decoder.decode_nal_with_meta(&nal, meta).map_err(bad)?;
        self.enqueue(ready)
    }
}
impl Pictures {
    fn submit_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if let Some(e) = &self.failure {
            return Err(e.clone());
        }
        if !self.ready.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            if !self.done {
                match &mut self.decoder {
                    Engine::Predictive(full) => full.finish(&mut self.ready)?,
                    Engine::Ordered(d) => {
                        let frames = d.flush_with_meta();
                        self.enqueue(frames)?;
                    }
                }
                self.done = true;
            }
            return Ok(SendStatus::Accepted);
        };
        if self.done {
            return Err(bad("AVC packet after EOS"));
        }
        let mut b = p
            .data
            .as_slice()
            .ok_or_else(|| bad("expected CPU AVC packet"))?;
        let mut vcl = false;
        if let Some(n) = self.length {
            while !b.is_empty() {
                let (prefix, tail) = b
                    .split_at_checked(n as usize)
                    .ok_or_else(|| bad("short AVC NAL length"))?;
                let len = prefix
                    .iter()
                    .fold(0usize, |n, &b| (n << 8) | usize::from(b));
                let (nal, next) = tail
                    .split_at_checked(len)
                    .ok_or_else(|| bad("truncated AVC sample"))?;
                vcl |= nal.first().is_some_and(|h| matches!(h & 31, 1 | 5));
                self.nal(nal, Some(p))?;
                b = next;
            }
        } else {
            let mut any = false;
            for nal in h264::iter_annexb_nals(b) {
                let raw = nal?.raw;
                vcl |= matches!(raw[0] & 31, 1 | 5);
                self.nal(raw, Some(p))?;
                any = true;
            }
            if !any {
                return Err(bad("missing AVC Annex B NAL"));
            }
        }
        if let Engine::Predictive(full) = &mut self.decoder {
            full.submit(&mut self.ready)?;
        }
        if vcl {
            self.timing.clear();
        }
        Ok(SendStatus::Accepted)
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        let result = self.submit_packet(p);
        if let Err(e) = &result {
            self.failure = Some(e.clone());
        }
        result
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(v) = self.ready.pop_front() {
            RecvStatus::Ready(MediaUnit::Video(v))
        } else if self.done {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.ready.clear();
        self.done = false;
        self.sets.clear();
        self.timing.clear();
        self.previous_interlaced = false;
        self.failure = self
            .profile
            .decoder()
            .and_then(|engine| {
                self.decoder = engine;
                self.configure()
            })
            .err();
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}

/// With no container configuration, defer the engine choice until the first
/// coded sequence header. A reported 8-bit 4:2:0 layout alone cannot identify
/// High 4:4:4 Predictive lossless transform bypass.
pub(super) struct Probe {
    track: TrackDescriptor,
    ctx: CodecContext,
    inner: Option<Box<dyn Decoder>>,
    early: Vec<Packet>,
    early_bytes: usize,
    health: StreamHealth,
}
impl Probe {
    pub fn new(track: TrackDescriptor, ctx: CodecContext) -> Self {
        Self {
            track,
            ctx,
            inner: None,
            early: Vec::new(),
            early_bytes: 0,
            health: StreamHealth::new(),
        }
    }
}
impl Decoder for Probe {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        if let Some(inner) = self.inner.as_mut() {
            return inner.send_packet(packet);
        }
        let mut engine = None;
        let mut decided = packet.is_none();
        if let Some(p) = packet {
            for nal in h264::iter_annexb_nals(p.data.data()) {
                let n = nal?;
                match n.raw[0] & 31 {
                    7 => {
                        engine = select(&Sps::parse_nal(n.raw)?)?;
                        decided = true;
                        break;
                    }
                    1 | 5 => {
                        decided = true;
                        break;
                    }
                    _ => {}
                }
            }
            if !decided {
                self.early_bytes = self
                    .early_bytes
                    .checked_add(p.data.len())
                    .filter(|n| *n <= 4 * 1024 * 1024)
                    .ok_or_else(|| bad("missing AVC sequence header"))?;
                if self.early.len() >= 64 {
                    return Err(bad("missing AVC sequence header"));
                }
                self.early.push(p.clone());
                return Ok(SendStatus::Accepted);
            }
        }
        let mut inner: Box<dyn Decoder> = match engine {
            Some(profile) => Box::new(Pictures::open(&self.track, profile)?),
            None => Box::new(crate::H264Decoder::open(&self.track, self.ctx.clone())?),
        };
        for p in self.early.drain(..) {
            inner.send_packet(Some(&p))?;
        }
        self.inner = Some(inner);
        self.inner.as_mut().unwrap().send_packet(packet)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        match self.inner.as_mut() {
            Some(d) => d.receive(),
            None => Ok(RecvStatus::NeedMore),
        }
    }
    fn flush(&mut self) {
        self.early.clear();
        self.early_bytes = 0;
        if let Some(d) = &mut self.inner {
            d.flush();
        }
    }
    fn health(&self) -> &StreamHealth {
        self.inner.as_ref().map_or(&self.health, |d| d.health())
    }
}
