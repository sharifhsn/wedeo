//! OP1a content packages and OP-Atom clip wrapping. The first real picture
//! supplies the codestream descriptor before the dependency writes the header.
use super::{bad, ioerr};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, Seek, SeekFrom, Write};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};
use veloce_mxf::{self as mxf, write::Jpeg2000Siz};
use wedeo_core::*;

const LIMIT: usize = 256 * 1024 * 1024;
pub(super) fn register(reg: &mut Registry) {
    for pattern in [mxf::Pattern::Op1a, mxf::Pattern::OpAtom] {
        reg.register_muxer(Arc::new(Factory(pattern)));
    }
}
struct Factory(mxf::Pattern);
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        match self.0 {
            mxf::Pattern::Op1a => &MuxerDescriptor {
                name: "mxf",
                long_name: "MXF OP1a",
                extensions: &["mxf"],
                mime_types: &["application/mxf"],
                default_video: CodecId::Jpeg2000,
                default_audio: CodecId::PcmS16le,
            },
            mxf::Pattern::OpAtom => &MuxerDescriptor {
                name: "mxf_opatom",
                long_name: "MXF OP-Atom",
                extensions: &[],
                mime_types: &[],
                default_video: CodecId::Jpeg2000,
                default_audio: CodecId::PcmS16le,
            },
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer {
            next_display: 0,
            reordered: BTreeSet::new(),
            decode_origin: None,
            pattern: self.0,
            output: Some(Output::new(sink)?),
            cfg: None,
            inner: None,
            picture: None,
            sounds: BTreeMap::new(),
            origin: None,
            pictures: 0,
            grid: None,
            early: Vec::new(),
            early_bytes: 0,
            pending: VecDeque::new(),
            pending_bytes: 0,
            emitted: 0,
        }))
    }
}
enum Output {
    Direct(Box<dyn ByteSink>),
    #[cfg(not(target_arch = "wasm32"))]
    Spool(std::fs::File, Box<dyn ByteSink>),
}
impl Output {
    fn new(sink: Box<dyn ByteSink>) -> Result<Self> {
        if sink.is_seekable() {
            return Ok(Self::Direct(sink));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(Self::Spool(tempfile::tempfile().map_err(ioerr)?, sink))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(Error::not_seekable(
                "mxf",
                "indexed MXF on wasm needs seekable output",
            ))
        }
    }
    fn publish(mut self) -> io::Result<()> {
        self.flush()?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Self::Spool(mut f, mut sink) = self {
            f.rewind()?;
            io::copy(&mut f, &mut sink)?;
            sink.flush()?;
        }
        Ok(())
    }
}
impl Write for Output {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        match self {
            Self::Direct(s) => s.write(b),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Spool(f, _) => f.write(b),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Direct(s) => s.flush(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Spool(f, _) => f.flush(),
        }
    }
}
impl Seek for Output {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        match self {
            Self::Direct(s) => s.seek(to),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Spool(f, _) => f.seek(to),
        }
    }
}
struct Sound {
    ordinal: usize,
    align: usize,
    samples: i64,
    rate: i32,
}
struct Writer {
    next_display: i64,
    reordered: BTreeSet<i64>,
    decode_origin: Option<(Timestamp, Rational)>,
    pattern: mxf::Pattern,
    output: Option<Output>,
    cfg: Option<mxf::WriterConfig>,
    inner: Option<mxf::MxfWriter<Output>>,
    picture: Option<TrackDescriptor>,
    sounds: BTreeMap<TrackId, Sound>,
    origin: Option<(Timestamp, Rational)>,
    pictures: i64,
    grid: Option<Jpeg2000Siz>,
    early: Vec<Packet>,
    early_bytes: usize,
    pending: VecDeque<usize>,
    pending_bytes: usize,
    emitted: u64,
}
fn rate(track: &TrackDescriptor, v: &VideoStreamParams) -> Result<Rational> {
    let r = if v.avg_frame_rate.is_valid() {
        v.avg_frame_rate
    } else {
        track.time_base.invert()
    };
    if r.num <= 0 || r.den <= 0 {
        return Err(bad("MXF requires a positive picture rate"));
    }
    // A Matroska DefaultDuration is an integer number of nanoseconds.
    for n in [24000, 30000, 60000, 120000] {
        let a = Rational::new(n, 1001);
        if (r.invert().to_f64() - a.invert().to_f64()).abs() < 0.5e-9 {
            return Ok(a);
        }
    }
    Ok(r)
}
struct MpegPicture {
    sequence: Option<(u8, u8)>,
    field: u8,
    kind: mxf::CodedKind,
    random_access: bool,
}
impl MpegPicture {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let mut sequence = None;
        let mut field = None;
        let mut closed = false;
        let mut start = false;
        let mut kind = None;
        for (_, u) in wedeo_syntax::mpeg12::units(bytes) {
            match u {
                [0xb3, ..] => start = true,
                [0xb5, a, b, ..] if a >> 4 == 1 => sequence = Some((a & 7, b >> 4)),
                [0xb5, a, _, _, c, d, ..] if a >> 4 == 8 => {
                    field = Some(if d & 128 != 0 {
                        0
                    } else if c & 128 != 0 {
                        1
                    } else {
                        2
                    })
                }
                [0xb8, _, _, _, b, ..] => closed = b & 0x40 != 0,
                [0, _, b, ..] => {
                    kind = Some(match (b >> 3) & 7 {
                        1 => mxf::CodedKind::Intra,
                        2 => mxf::CodedKind::Predicted,
                        3 => mxf::CodedKind::Bidirectional,
                        _ => return Err(bad("unsupported MPEG-2 picture type")),
                    })
                }
                [1..=0xaf, ..] => break,
                _ => (),
            }
        }
        Ok(Self {
            sequence,
            field: field.ok_or_else(|| bad("missing MPEG-2 picture coding extension"))?,
            kind: kind.ok_or_else(|| bad("missing MPEG-2 picture header"))?,
            random_access: closed && start,
        })
    }
}
fn prores_fields(bytes: &[u8]) -> Result<u8> {
    if bytes.len() < 28
        || &bytes[4..8] != b"icpf"
        || u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize != bytes.len()
    {
        return Err(bad("incomplete ProRes picture"));
    }
    let fields = (bytes[20] >> 2) & 3;
    if fields == 3 {
        return Err(bad("reserved ProRes frame type"));
    }
    Ok(fields)
}
fn timecode(text: &str, rate: mxf::Rational) -> Result<mxf::StartTimecode> {
    let bad_tc = || bad("invalid material timecode");
    let base = (i64::from(rate.num) + i64::from(rate.den) / 2) / i64::from(rate.den);
    let digits = ((base - 1).max(1).ilog10() as usize + 1).max(2);
    let b = text.as_bytes();
    if b.len() != 9 + digits || b[2] != b':' || b[5] != b':' || !matches!(b[8], b':' | b';') {
        return Err(bad_tc());
    }
    let val = |i: usize| -> Result<i64> {
        let p = &b[i..i + 2];
        if !p.iter().all(u8::is_ascii_digit) {
            return Err(bad_tc());
        }
        Ok(i64::from(p[0] - 48) * 10 + i64::from(p[1] - 48))
    };
    let (h, m, s, f) = (
        val(0)?,
        val(3)?,
        val(6)?,
        text[9..].parse::<i64>().map_err(|_| bad_tc())?,
    );
    if !b[9..].iter().all(u8::is_ascii_digit) || h > 23 || m > 59 || s > 59 || f >= base {
        return Err(bad_tc());
    }
    let drop_frame = b[8] == b';';
    let mut frames = ((h * 60 + m) * 60 + s) * base + f;
    if drop_frame {
        if rate.den != 1001 || !matches!(rate.num, 30000 | 60000) {
            return Err(bad_tc());
        }
        let drop = base / 15;
        if m % 10 != 0 && s == 0 && f < drop {
            return Err(bad_tc());
        }
        let minutes = h * 60 + m;
        frames -= drop * (minutes - minutes / 10);
    }
    Ok(mxf::StartTimecode {
        frames,
        rate,
        drop_frame,
    })
}
fn ids(name: &str) -> mxf::PackageIds {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    use std::hash::{BuildHasher, RandomState};
    let count = SERIAL.fetch_add(1, Ordering::Relaxed);
    let hashed = RandomState::new().hash_one((time, count));
    mxf::PackageIds::from_seed(&format!("{time}-{hashed}-{count}"), name)
}
impl Writer {
    fn start(&mut self, packet: Option<&[u8]>) -> Result<()> {
        let mut cfg = self.cfg.take().ok_or_else(|| bad("missing MXF header"))?;
        if let Some(t) = &self.picture {
            let bytes = packet.ok_or_else(|| bad("no picture supplied"))?;
            let v = t
                .params
                .video()
                .ok_or_else(|| bad("missing picture descriptor"))?;
            let coding = match t.codec_id {
                CodecId::Jpeg2000 => {
                    let signal = wedeo_syntax::jpeg2000::signal(bytes)?;
                    if (signal.width, signal.height) != (v.width, v.height) {
                        return Err(bad("MXF picture and SIZ geometry disagree"));
                    }
                    let grid = Jpeg2000Siz::parse(wedeo_syntax::jpeg2000::siz_payload(bytes)?)
                        .map_err(ioerr)?;
                    self.grid = Some(grid);
                    mxf::PictureCoding::Jpeg2000(grid)
                }
                CodecId::Mpeg2video => {
                    let pic = MpegPicture::parse(bytes)?;
                    let (profile, level) = pic.sequence.ok_or_else(|| {
                        bad("MXF MPEG-2 must start with an in-band sequence extension")
                    })?;
                    if !matches!((profile, level), (4, 8 | 4 | 6) | (0, 5 | 2)) {
                        return Err(bad("unsupported MPEG-2 profile or level for MXF"));
                    }
                    mxf::PictureCoding::Mpeg2 { profile, level }
                }
                CodecId::Prores => {
                    let profile = match &t.codec_tag.to_be_bytes() {
                        b"apco" => 1,
                        b"apcs" => 2,
                        b"apcn" => 3,
                        b"apch" => 4,
                        b"ap4h" => 5,
                        b"ap4x" => 6,
                        _ => return Err(bad("missing ProRes profile for MXF")),
                    };
                    mxf::PictureCoding::ProRes { profile }
                }
                _ => return Err(bad("unsupported MXF picture codec")),
            };
            let mut desc = mxf::PictureDesc::new(coding, v.width, v.height);
            if v.sar.num > 0 && v.sar.den > 0 {
                let (n, d, _) = reduce(
                    i64::from(v.width) * i64::from(v.sar.num),
                    i64::from(v.height) * i64::from(v.sar.den),
                    i64::from(i32::MAX),
                );
                desc.aspect = mxf::Rational::new(n, d);
            }
            desc.color = super::color::labels(v.color);
            desc.full_range = match v.color.range {
                ColorRange::Limited => Some(false),
                ColorRange::Full => Some(true),
                ColorRange::Unspecified => None,
            };
            if t.codec_id == CodecId::Prores {
                desc.field_dominance = prores_fields(bytes)?;
                if desc.field_dominance != 0 && !v.height.is_multiple_of(2) {
                    return Err(bad("odd height in field-coded ProRes track"));
                }
            }
            if t.codec_id == CodecId::Mpeg2video {
                desc.field_dominance = MpegPicture::parse(bytes)?.field;
            }
            cfg.picture = Some(desc);
        }
        self.inner = Some(
            mxf::MxfWriter::new(
                self.output
                    .take()
                    .ok_or_else(|| bad("MXF output already opened"))?,
                cfg,
            )
            .map_err(ioerr)?,
        );
        Ok(())
    }
    fn clock(&self, p: &Packet, tb: Rational) -> Option<i64> {
        let (origin, base) = self.origin?;
        Some(
            p.pts
                .rescale(p.time_base, tb, Rounding::NearInf)
                .get()?
                .saturating_sub(origin.rescale(base, tb, Rounding::NearInf).get()?),
        )
    }
    fn sound(&mut self, p: &Packet) -> Result<()> {
        let info = self
            .sounds
            .get(&p.track_id)
            .ok_or_else(|| bad("unknown MXF track"))?;
        let tb = Rational::new(1, info.rate);
        let tick = self.clock(p, tb);
        let s = self
            .sounds
            .get_mut(&p.track_id)
            .ok_or_else(|| bad("missing MXF sound"))?;
        let bytes = p
            .data
            .as_slice()
            .ok_or_else(|| bad("expected CPU sound packet"))?;
        if bytes.len() % s.align != 0 {
            return Err(bad("partial PCM sample frame"));
        }
        let tol = rescale_q(1, p.time_base, tb).max(1) / 2;
        if tick.is_some_and(|v| v.abs_diff(s.samples) > tol as u64) {
            return Err(bad("MXF PCM clock has a gap or overlap"));
        }
        s.samples = s
            .samples
            .checked_add((bytes.len() / s.align) as i64)
            .ok_or_else(|| bad("PCM duration overflow"))?;
        if let Some(t) = &self.picture {
            let r = rate(
                t,
                t.params
                    .video()
                    .ok_or_else(|| bad("missing video parameters"))?,
            )?;
            let consumed = rescale_q(self.emitted as i64, r.invert(), tb);
            if s.samples
                .saturating_sub(consumed)
                .saturating_mul(s.align as i64)
                > LIMIT as i64
            {
                return Err(bad("MXF audio interleave exceeds 256 MiB"));
            }
        }
        self.inner
            .as_mut()
            .ok_or_else(|| bad("missing MXF writer"))?
            .push_sound(s.ordinal, bytes)
            .map_err(ioerr)?;
        Ok(())
    }
    fn account(&mut self) {
        let n = self.inner.as_ref().map_or(0, |w| w.edit_units());
        for _ in self.emitted..n {
            if let Some(bytes) = self.pending.pop_front() {
                self.pending_bytes -= bytes;
            } else {
                break;
            }
        }
        self.emitted = n;
    }
}
impl Muxer for Writer {
    fn needs_dts_order(&self) -> bool {
        true
    }
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        if self.cfg.is_some() || self.inner.is_some() || h.tracks.is_empty() {
            return Err(bad("invalid MXF header"));
        }
        if self.pattern == mxf::Pattern::OpAtom && h.tracks.len() != 1 {
            return Err(bad("MXF OP-Atom requires exactly one essence track"));
        }
        let mut sound = Vec::new();
        let mut fps = None;
        for t in &h.tracks {
            if self.sounds.contains_key(&t.id)
                || self.picture.as_ref().is_some_and(|v| v.id == t.id)
            {
                return Err(bad("duplicate MXF track ID"));
            }
            match &t.params {
                StreamParams::Video(v) => {
                    if self.picture.is_some() || !sound.is_empty() {
                        return Err(bad("MXF OP1a requires its sole picture track first"));
                    }
                    if !matches!(
                        t.codec_id,
                        CodecId::Jpeg2000 | CodecId::Prores | CodecId::Mpeg2video
                    ) {
                        return Err(Error::unsupported(
                            "mxf",
                            format!("unsupported MXF picture codec {}", t.codec_id.name()),
                        ));
                    }
                    fps = Some(rate(t, v)?);
                    self.picture = Some(t.clone());
                }
                StreamParams::Audio(a) => {
                    let bits = match t.codec_id {
                        CodecId::PcmS16le => 16,
                        CodecId::PcmS24le => 24,
                        CodecId::PcmS32le => 32,
                        _ => return Err(bad("MXF requires integer little-endian PCM audio")),
                    };
                    if a.sample_rate != 48000
                        || !(1..=64).contains(&a.channel_layout.nb_channels)
                        || sound.len() >= 254
                    {
                        return Err(bad("MXF requires 48 kHz PCM with 1 through 64 channels"));
                    }
                    if self.pattern == mxf::Pattern::OpAtom && a.channel_layout.nb_channels != 1 {
                        return Err(bad("MXF OP-Atom sound must be mono"));
                    }
                    let desc = mxf::SoundDesc {
                        bits,
                        channels: a.channel_layout.nb_channels,
                        sample_rate: a.sample_rate,
                    };
                    self.sounds.insert(
                        t.id,
                        Sound {
                            ordinal: sound.len(),
                            align: desc.block_align() as usize,
                            samples: 0,
                            rate: a.sample_rate as i32,
                        },
                    );
                    sound.push(desc);
                }
                _ => return Err(bad("unsupported MXF track type")),
            }
        }
        if fps.is_none() && self.pattern == mxf::Pattern::Op1a {
            return Err(bad("a picture track is required for MXF OP1a"));
        }
        let fps = fps.unwrap_or(Rational::new(48000, 1));
        let er = mxf::Rational::new(fps.num, fps.den);
        let mut cfg = mxf::WriterConfig::new(
            self.pattern,
            er,
            ids(h.metadata.get("material_package_name").unwrap_or("Wedeo")),
        );
        cfg.sound = sound;
        cfg.product = "Wedeo".into();
        cfg.version = env!("CARGO_PKG_VERSION").into();
        let text = h.metadata.get("timecode").unwrap_or("00:00:00:00");
        let tc_rate = if self.picture.is_some() || text.len() == 14 {
            er
        } else {
            mxf::Rational::new(25, 1)
        };
        cfg.timecode = Some(timecode(text, tc_rate)?);
        self.cfg = Some(cfg);
        if self.picture.is_none() {
            self.start(None)?;
        }
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.picture.as_ref().is_some_and(|t| t.id == p.track_id) {
            let bytes = p
                .data
                .as_slice()
                .ok_or_else(|| bad("expected CPU picture packet"))?;
            if bytes.is_empty() || bytes.len() > LIMIT {
                return Err(bad("invalid MXF picture size"));
            }
            if self.inner.is_none() {
                self.start(Some(bytes))?;
            }
            let mpeg = if self
                .picture
                .as_ref()
                .is_some_and(|t| t.codec_id == CodecId::Mpeg2video)
            {
                Some(MpegPicture::parse(bytes)?)
            } else {
                None
            };
            let bytes = if let Some(grid) = self.grid {
                let coded = wedeo_syntax::jpeg2000::essence(bytes)?;
                if Jpeg2000Siz::parse(wedeo_syntax::jpeg2000::siz_payload(coded)?).map_err(ioerr)?
                    != grid
                {
                    return Err(bad("JPEG 2000 SIZ changed within MXF track"));
                }
                // JP2 can distinguish equal-grid YCbCr from RGB. A bare
                // codestream with a different interpretation cannot safely be copied.
                if coded.len() != bytes.len()
                    && wedeo_syntax::jpeg2000::signal(coded)?.layout
                        != wedeo_syntax::jpeg2000::signal(bytes)?.layout
                {
                    return Err(bad(
                        "JP2 colour signalling is required for this component layout",
                    ));
                }
                coded
            } else if let Some(pic) = &mpeg {
                let configured = self
                    .inner
                    .as_ref()
                    .and_then(|w| w.config().picture.as_ref())
                    .ok_or_else(|| bad("missing MXF picture descriptor"))?;
                if configured.field_dominance != pic.field
                    || pic.sequence.is_some_and(|(profile, level)| {
                        configured.coding != mxf::PictureCoding::Mpeg2 { profile, level }
                    })
                {
                    return Err(bad(
                        "MPEG-2 field order, profile or level changed within MXF track",
                    ));
                }
                bytes
            } else {
                let picture = self
                    .picture
                    .as_ref()
                    .and_then(|t| t.params.video())
                    .ok_or_else(|| bad("missing MXF picture geometry"))?;
                if bytes.len() < 20
                    || u32::from(u16::from_be_bytes([bytes[16], bytes[17]])) != picture.width
                    || u32::from(u16::from_be_bytes([bytes[18], bytes[19]])) != picture.height
                {
                    return Err(bad("ProRes dimensions changed within MXF track"));
                }
                if Some(prores_fields(bytes)?)
                    != self
                        .inner
                        .as_ref()
                        .and_then(|w| w.config().picture.as_ref())
                        .map(|d| d.field_dominance)
                {
                    return Err(bad("ProRes field order changed within MXF track"));
                }
                bytes
            };
            let cfg = self.inner.as_ref().unwrap().config();
            let tb = Rational::new(cfg.edit_rate.den, cfg.edit_rate.num);
            self.origin.get_or_insert((p.pts, p.time_base));
            let display = self.clock(p, tb).unwrap_or(self.pictures);
            let info = if let Some(m) = mpeg {
                if p.pts.get().is_none()
                    || display < self.next_display
                    || display.abs_diff(self.pictures) > 127
                    || !self.reordered.insert(display)
                {
                    return Err(bad("invalid or duplicate MPEG-2 presentation index"));
                }
                while self.reordered.remove(&self.next_display) {
                    self.next_display += 1;
                }
                if p.dts.is_known() {
                    let (origin, base) = *self.decode_origin.get_or_insert((p.dts, p.time_base));
                    let d = p
                        .dts
                        .rescale(p.time_base, tb, Rounding::NearInf)
                        .raw()
                        .saturating_sub(origin.rescale(base, tb, Rounding::NearInf).raw());
                    if d != self.pictures {
                        return Err(bad("nonconsecutive MPEG-2 decode timestamps"));
                    }
                }
                mxf::FrameInfo {
                    key: m.random_access
                        || self.pictures == 0 && matches!(m.kind, mxf::CodedKind::Intra),
                    kind: m.kind,
                    display: Some(display),
                }
            } else {
                if display != self.pictures {
                    return Err(bad("picture is off the constant MXF edit grid"));
                }
                mxf::FrameInfo::intra()
            };
            if let (Some(pts), Some((origin, base))) = (p.pts.get(), self.origin)
                && let Some(start) = origin.rescale(base, p.time_base, Rounding::NearInf).get()
            {
                let expected = rescale_q(display, tb, p.time_base);
                if pts.saturating_sub(start).abs_diff(expected) > 1
                    || p.duration > 0 && p.duration.abs_diff(rescale_q(1, tb, p.time_base)) > 1
                {
                    return Err(bad(
                        "variable picture timing cannot be preserved on the MXF edit grid",
                    ));
                }
            }
            self.pending_bytes = self
                .pending_bytes
                .checked_add(bytes.len())
                .filter(|n| *n <= LIMIT)
                .ok_or_else(|| bad("MXF picture interleave exceeds 256 MiB"))?;
            self.pending.push_back(bytes.len());
            self.inner
                .as_mut()
                .unwrap()
                .push_picture(bytes, info)
                .map_err(ioerr)?;
            self.pictures += 1;
            for early in std::mem::take(&mut self.early) {
                self.sound(&early)?;
            }
            self.early_bytes = 0;
        } else if !self.sounds.contains_key(&p.track_id) {
            return Err(bad("unknown MXF track"));
        } else if self.inner.is_none() {
            self.early_bytes = self
                .early_bytes
                .checked_add(p.data.len())
                .filter(|n| *n <= LIMIT)
                .ok_or_else(|| bad("MXF sound before the first picture exceeds 256 MiB"))?;
            self.early.push(p.clone());
        } else {
            if self.picture.is_none() {
                self.origin.get_or_insert((p.pts, p.time_base));
            }
            self.sound(p)?;
        }
        self.account();
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        if !self.reordered.is_empty() {
            return Err(bad("incomplete MPEG-2 presentation order at EOF"));
        }
        let w = self
            .inner
            .take()
            .ok_or_else(|| bad("no MXF picture packets"))?;
        if self.picture.is_some() {
            let r = w.config().edit_rate;
            for s in self.sounds.values() {
                if s.samples
                    > rescale_q(
                        self.pictures,
                        Rational::new(r.den, r.num),
                        Rational::new(1, s.rate),
                    )
                {
                    return Err(bad("PCM exceeds MXF picture duration"));
                }
            }
        }
        w.finish().map_err(ioerr)?.publish().map_err(ioerr)
    }
}
