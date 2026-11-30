//! Animated WebP ANMF packets and their millisecond presentation timeline.
mod picture;
mod still;
pub use still::open_sequence as open_webp_sequence;
mod write;
use std::io::{Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::*;
pub use write::create_webp_muxer;

const CLOCK: Rational = Rational::new(1, 1000);
const MAX_PIXELS: u64 = 32 * 1024 * 1024;
const MAX_CHUNK: usize = 128 * 1024 * 1024;
fn bad(e: impl ToString) -> Error {
    Error::invalid_data("webp_anim", e.to_string())
}
fn io(e: std::io::Error) -> Error {
    Error::io("webp_anim", &e)
}
fn le24(b: &[u8]) -> usize {
    usize::from(b[0]) | usize::from(b[1]) << 8 | usize::from(b[2]) << 16
}
fn le32(b: &[u8]) -> usize {
    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize
}
fn signature(b: &[u8]) -> bool {
    b.len() >= 30
        && &b[..4] == b"RIFF"
        && &b[8..16] == b"WEBPVP8X"
        && le32(&b[16..20]) == 10
        && b[20] & 2 != 0
}
struct Factory;
pub(crate) fn register(reg: &mut Registry) {
    still::register(reg);
    reg.register_muxer(Arc::new(Factory));
    reg.register_encoder(Arc::new(Factory));
    reg.register_decoder(Arc::new(Factory));
    reg.register_demuxer(Arc::new(Factory));
}
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "webp_anim",
            long_name: "Animated WebP",
            extensions: &["webp"],
            mime_types: &["image/webp"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if signature(b) { 100 } else { 0 }
    }
    fn open(&self, input: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Movie::open(input, DemuxOptions::default())?))
    }
    fn open_with_options(
        &self,
        input: Box<dyn ByteSource>,
        _: ErrorPolicy,
        _: DemuxPurpose,
        options: DemuxOptions,
    ) -> Result<Box<dyn Demuxer>> {
        options.check_non_movie_options()?;
        options.check_animation_format("webp_anim")?;
        Ok(Box::new(Movie::open(input, options)?))
    }
}

#[derive(Clone, Copy)]
struct Rectangle {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    delay: i64,
    flags: u8,
}
impl Rectangle {
    fn parse(b: &[u8], width: usize, height: usize) -> Result<Self> {
        if b.len() < 16 {
            return Err(bad("short ANMF header"));
        }
        let r = Self {
            x: le24(b) * 2,
            y: le24(&b[3..]) * 2,
            w: le24(&b[6..]) + 1,
            h: le24(&b[9..]) + 1,
            delay: le24(&b[12..]) as i64,
            flags: b[15],
        };
        if r.x > width
            || r.w > width - r.x
            || r.y > height
            || r.h > height - r.y
            || r.flags & !3 != 0
        {
            return Err(bad("invalid WebP animation rectangle"));
        }
        Ok(r)
    }
}
struct Subframe<'a> {
    alpha: Option<&'a [u8]>,
    data: &'a [u8],
    lossless: bool,
}
impl<'a> Subframe<'a> {
    fn parse(mut b: &'a [u8]) -> Result<Self> {
        let mut alpha = None;
        let mut image = None;
        while !b.is_empty() {
            if b.len() < 8 {
                return Err(bad("truncated WebP subchunk header"));
            }
            let kind = &b[..4];
            let n = le32(&b[4..]);
            let padded = n
                .checked_add(n & 1)
                .ok_or_else(|| bad("subchunk length overflow"))?;
            let (part, rest) = b[8..]
                .split_at_checked(padded)
                .ok_or_else(|| bad("short WebP image subchunk"))?;
            match kind {
                b"ALPH" if alpha.is_none() && image.is_none() => alpha = Some(&part[..n]),
                b"VP8 " | b"VP8L" if image.is_none() => image = Some((kind == b"VP8L", &part[..n])),
                b"ANIM" | b"ANMF" => return Err(bad("animation control inside a WebP image")),
                b"ALPH" | b"VP8 " | b"VP8L" => {
                    return Err(bad("duplicate or misplaced WebP subchunk"));
                }
                _ => {}
            }
            b = rest;
        }
        let (lossless, data) = image.ok_or_else(|| bad("missing WebP image data"))?;
        if data.is_empty() || lossless && alpha.is_some() {
            return Err(bad("invalid WebP image subchunks"));
        }
        Ok(Self {
            alpha,
            data,
            lossless,
        })
    }
}
#[derive(Clone, Copy)]
struct Chunk {
    kind: [u8; 4],
    size: usize,
    start: u64,
}

struct Movie {
    input: Box<dyn ByteSource>,
    header: ContainerHeader,
    end: u64,
    pos: u64,
    start: u64,
    pts: i64,
    first: bool,
    pending: Option<Packet>,
    next: Option<Chunk>,
    prefix: Buffer,
    options: WebpOptions,
    repeat: bool,
    plays: u16,
    pass: u64,
    health: StreamHealth,
}
impl Movie {
    fn open(input: Box<dyn ByteSource>, options: DemuxOptions) -> Result<Self> {
        let repeat = options.ignore_animation_loop == Some(false);
        let mut input: Box<dyn ByteSource> = if repeat && !input.is_seekable() {
            let mut replay = BufByteSource::new(input);
            replay.retain_for_replay(crate::animation::spool()?);
            Box::new(replay)
        } else {
            input
        };
        let mut b = [0; 30];
        input.read_exact(&mut b).map_err(io)?;
        if !signature(&b) {
            return Err(bad("expected animated VP8X header"));
        }
        let w = le24(&b[24..]) + 1;
        let h = le24(&b[27..]) + 1;
        let end = le32(&b[4..]) as u64 + 8;
        if w as u64 * h as u64 > MAX_PIXELS || end < 30 {
            return Err(bad("invalid canvas or RIFF length"));
        }
        let v = VideoStreamParams::new(w as u32, h as u32, PixelLayout::ARGB8);
        let mut header = ContainerHeader::new("webp_anim");
        header.time_base = CLOCK;
        let mut track =
            TrackDescriptor::new(TrackId(0), CodecId::WebpAnim, CLOCK, StreamParams::Video(v));
        track.start_time = Timestamp::new(0);
        header.tracks.push(track);
        let mut m = Self {
            input,
            header,
            end,
            pos: 30,
            start: 0,
            pts: 0,
            first: true,
            pending: None,
            next: None,
            prefix: Buffer::new(0),
            options: options.webp.unwrap_or_default(),
            repeat,
            plays: 1,
            pass: 1,
            health: StreamHealth::new(),
        };
        let mut prefix = b.to_vec();
        let mut anim = false;
        loop {
            let c = m.chunk_header()?.ok_or_else(|| bad("missing ANMF"))?;
            if &c.kind == b"ANMF" {
                if !anim {
                    return Err(bad("ANMF before ANIM"));
                }
                m.start = c.start;
                m.next = Some(c);
                break;
            }
            if &c.kind == b"VP8X" || &c.kind == b"ANIM" && (anim || c.size != 6) {
                return Err(bad("invalid WebP control chunk"));
            }
            let at = prefix.len() + 8;
            m.append_chunk(c, &mut prefix)?;
            if &c.kind == b"ANIM" {
                anim = true;
                let ctl = &prefix[at..at + 6];
                m.plays = u16::from_le_bytes([ctl[4], ctl[5]]);
                m.header.metadata.set("plays", m.plays.to_string());
                m.header.metadata.set(
                    "background_bgra",
                    format!("{:08x}", u32::from_be_bytes(ctl[..4].try_into().unwrap())),
                );
                if m.options.use_background
                    && let StreamParams::Video(v) = &mut m.header.tracks[0].params
                {
                    v.extradata = ctl[..4].to_vec();
                }
            }
        }
        m.prefix = Buffer::from_slice(&prefix);
        let first = m.packet()?.ok_or_else(|| bad("missing ANMF"))?;
        let sub = Subframe::parse(&first.data.data()[16..])?;
        if !sub.lossless
            && let StreamParams::Video(v) = &mut m.header.tracks[0].params
        {
            v.layout = PixelLayout::YUVA420P;
            v.color = picture::lossy_color();
        }
        m.pending = Some(first);
        Ok(m)
    }
    fn chunk_header(&mut self) -> Result<Option<Chunk>> {
        if let Some(c) = self.next.take() {
            return Ok(Some(c));
        }
        if self.pos == self.end {
            return Ok(None);
        }
        if self.end - self.pos < 8 {
            return Err(bad("truncated RIFF chunk header"));
        }
        let start = self.pos;
        let mut h = [0; 8];
        self.input.read_exact(&mut h).map_err(io)?;
        self.pos += 8;
        let size = le32(&h[4..]);
        if size as u64 + (size & 1) as u64 > self.end - self.pos {
            return Err(bad("chunk exceeds RIFF length"));
        }
        Ok(Some(Chunk {
            kind: h[..4].try_into().unwrap(),
            size,
            start,
        }))
    }
    fn payload(&mut self, c: Chunk, out: &mut Vec<u8>) -> Result<()> {
        let n = c
            .size
            .checked_add(c.size & 1)
            .ok_or_else(|| bad("chunk length overflow"))?;
        if n > MAX_CHUNK.saturating_sub(out.len()) {
            return Err(bad("WebP chunk group exceeds size limit"));
        }
        let got = self
            .input
            .by_ref()
            .take(n as u64)
            .read_to_end(out)
            .map_err(io)?;
        if got != n {
            return Err(bad("truncated WebP chunk"));
        }
        self.pos += n as u64;
        Ok(())
    }
    fn append_chunk(&mut self, c: Chunk, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(&c.kind);
        out.extend_from_slice(&(c.size as u32).to_le_bytes());
        self.payload(c, out)
    }
    fn packet(&mut self) -> Result<Option<Packet>> {
        let c = match self.chunk_header()? {
            Some(c) => c,
            None if self.repeat && (self.plays == 0 || self.pass < u64::from(self.plays)) => {
                self.rewind()?;
                self.pass += 1;
                self.chunk_header()?
                    .ok_or_else(|| bad("missing replay frame"))?
            }
            None => return Ok(None),
        };
        if &c.kind != b"ANMF" {
            return Err(bad("expected WebP picture"));
        }
        let mut b = Vec::new();
        self.payload(c, &mut b)?;
        let v = self.header.tracks[0].params.video().unwrap();
        let r = Rectangle::parse(&b[..c.size], v.width as usize, v.height as usize)?;
        let mut following = Vec::new();
        while let Some(h) = self.chunk_header()? {
            if &h.kind == b"ANMF" {
                self.next = Some(h);
                break;
            }
            if matches!(&h.kind, b"VP8X" | b"ANIM") {
                return Err(bad("unexpected WebP control after first frame"));
            }
            self.append_chunk(h, &mut following)?;
        }
        let mut p = Packet::new(Buffer::from_slice(&b), TrackId(0), CLOCK);
        p.pos = Some(c.start + 8);
        let ms = if r.delay <= i64::from(self.options.min_delay) {
            i64::from(self.options.default_delay)
        } else {
            r.delay
        };
        p.duration = ms.min(i64::from(self.options.max_delay));
        p.pts = Timestamp::new(self.pts);
        p.dts = p.pts;
        self.pts = self
            .pts
            .checked_add(p.duration)
            .ok_or_else(|| bad("WebP clock overflow"))?;
        p.side_data.push(SideData::WebpRiffLayout {
            prefix: self.prefix.clone(),
            following: Buffer::from_slice(&following),
        });
        if self.first {
            p.flags.insert(PacketFlags::KEY);
            self.first = false;
        }
        Ok(Some(p))
    }
    fn rewind(&mut self) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::not_seekable("webp_anim", "forward-only input"));
        }
        self.input.seek(SeekFrom::Start(self.start)).map_err(io)?;
        self.pos = self.start;
        self.first = true;
        self.next = None;
        self.pending = None;
        Ok(())
    }
}
impl Demuxer for Movie {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(match self.pending.take() {
            Some(p) => RecvStatus::Ready(p),
            None => match self.packet()? {
                Some(p) => RecvStatus::Ready(p),
                None => RecvStatus::Eof,
            },
        })
    }
    fn seek(&mut self, _: SeekTarget) -> Result<()> {
        self.rewind()?;
        self.pts = 0;
        self.pass = 1;
        Ok(())
    }
}
