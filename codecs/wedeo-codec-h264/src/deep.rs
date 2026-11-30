//! High 10 and High 4:2:2 picture reconstruction. Caller metadata follows the
//! upstream decoder's delayed previous-picture finalization and POC reordering.
use rust_h264::decoder::{Frame, OrderedDecoder};
use rust_h264::nal::{NalUnit, NalUnitType};
use std::borrow::Cow;
use std::collections::VecDeque;
use wedeo_core::*;
use wedeo_syntax::h264::{self, ParamSetStore, SliceHeaderPrefix, Sps};

mod fields;

fn bad(s: impl ToString) -> Error {
    Error::invalid_data("h264", s.to_string())
}
fn valid(s: &Sps) -> Result<()> {
    if s.chroma_format_idc > 2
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
pub(super) fn required(t: &TrackDescriptor) -> Result<bool> {
    let Some(v) = t.params.video() else {
        return Err(bad("expected AVC video parameters"));
    };
    let extra = &v.extradata;
    let mut choice = false;
    let mut inspect = |raw: &[u8]| -> Result<()> {
        if raw.first().is_some_and(|b| (b & 31) == 7) {
            let s = Sps::parse_nal(raw)?;
            valid(&s)?;
            choice |= !s.is_8bit_420();
        }
        Ok(())
    };
    if extra.first() == Some(&1) {
        for raw in &h264::parse_avcc(extra)?.sps {
            inspect(raw)?;
        }
    } else {
        for n in h264::iter_annexb_nals(extra) {
            inspect(n?.raw)?;
        }
    }
    Ok(choice
        || matches!(v.layout.model, ColorModel::Gray)
        || v.layout.depth != SampleDepth::U8
        || v.layout.subsampling != Subsampling::Cs420)
}
#[derive(Clone, Copy)]
struct Clock {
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
struct Pixels(Vec<u8>);
impl ExternalCpuBuffer for Pixels {
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}
pub(super) struct Pictures {
    timing: Vec<u8>,
    previous_interlaced: bool,
    v: VideoStreamParams,
    sets: ParamSetStore,
    scratch: Vec<u8>,
    decoder: OrderedDecoder<Clock>,
    ready: VecDeque<VideoFrame>,
    length: Option<u8>,
    done: bool,
    health: StreamHealth,
    reset_error: Option<Error>,
}
impl Pictures {
    pub fn open(track: &TrackDescriptor) -> Result<Self> {
        let v = track
            .params
            .video()
            .ok_or_else(|| bad("missing AVC parameters"))?
            .clone();
        let mut s = Self {
            timing: Vec::new(),
            previous_interlaced: false,
            v,
            sets: ParamSetStore::new(),
            scratch: Vec::new(),
            decoder: OrderedDecoder::new(),
            ready: VecDeque::new(),
            length: None,
            done: false,
            health: StreamHealth::new(),
            reset_error: None,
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
        let mut out = VideoFrame::from_planes(f.width, f.height, m.layout, planes);
        out.pts = m.pts;
        out.pkt_dts = m.dts;
        out.duration = m.duration;
        out.time_base = m.base;
        out.crop = m.crop;
        out.color = m.color;
        out.sar = m.sar;
        out.picture_type = m.kind;
        out.flags |= m.flags;
        if m.key {
            out.flags.insert(FrameFlags::KEY);
        }
        Ok(out)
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
        let rbsp = if raw[1..].windows(3).any(|s| s == [0, 0, 3]) {
            Cow::Owned(h264::nal_to_rbsp(&raw[1..]))
        } else {
            Cow::Borrowed(&raw[1..])
        };
        if ty == 6
            && let Some(t) = fields::timing_payload(&rbsp)
        {
            // Picture timing with three full clock timestamps is under 64 bytes.
            self.timing.clear();
            self.timing.extend_from_slice(&t[..t.len().min(64)]);
        }
        let mut meta = Clock {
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
            let sps = self
                .sets
                .pps(slice.pps_id)
                .and_then(|pps| self.sets.sps(pps.sps_id))
                .ok_or_else(|| bad("missing active AVC parameter set"))?;
            if let Some(id) = slice.pic_id {
                meta.flags = fields::flags(sps, id, &self.timing, self.previous_interlaced);
                self.previous_interlaced = meta.flags.contains(FrameFlags::INTERLACED);
            }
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
        let nal = NalUnit {
            nal_ref_idc: (h >> 5) & 3,
            nal_unit_type: NalUnitType::from(ty),
            rbsp,
        };
        let ready = self.decoder.decode_nal_with_meta(&nal, meta).map_err(bad)?;
        self.enqueue(ready)
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if let Some(e) = &self.reset_error {
            return Err(e.clone());
        }
        if !self.ready.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            if !self.done {
                let frames = self.decoder.flush_with_meta();
                self.enqueue(frames)?;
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
        if vcl {
            self.timing.clear();
        }
        Ok(SendStatus::Accepted)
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
        self.decoder = OrderedDecoder::new();
        self.reset_error = self.configure().err();
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
