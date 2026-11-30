//! Animated WebP ANMF packets and their millisecond presentation timeline.
mod picture;
use std::io::{Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::*;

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
        Ok(Box::new(Movie::open(input)?))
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
struct Movie {
    input: Box<dyn ByteSource>,
    header: ContainerHeader,
    end: u64,
    pos: u64,
    start: u64,
    pts: i64,
    first: bool,
    pending: Option<Packet>,
    health: StreamHealth,
}
impl Movie {
    fn open(mut input: Box<dyn ByteSource>) -> Result<Self> {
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
        let mut v = VideoStreamParams::new(w as u32, h as u32, PixelLayout::ARGB8);
        v.color = ColorDesc::UNSPECIFIED;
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
            health: StreamHealth::new(),
        };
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
    fn packet(&mut self) -> Result<Option<Packet>> {
        while self.pos < self.end {
            if self.end - self.pos < 8 {
                return Err(bad("truncated RIFF chunk header"));
            }
            let mut head = [0; 8];
            self.input.read_exact(&mut head).map_err(io)?;
            let n = le32(&head[4..]);
            let padded = n
                .checked_add(n & 1)
                .ok_or_else(|| bad("WebP chunk overflow"))?;
            if padded as u64 > self.end - self.pos - 8 {
                return Err(bad("WebP chunk exceeds RIFF length"));
            }
            let start = self.pos;
            self.pos += 8 + padded as u64;
            match &head[..4] {
                b"ANIM"
                    if self.start == 0 && self.header.metadata.get("plays").is_none() && n == 6 =>
                {
                    let mut b = [0; 6];
                    self.input.read_exact(&mut b).map_err(io)?;
                    self.header
                        .metadata
                        .set("plays", u16::from_le_bytes([b[4], b[5]]).to_string());
                    self.header.metadata.set(
                        "background_bgra",
                        format!("{:08x}", u32::from_be_bytes(b[..4].try_into().unwrap())),
                    );
                }
                b"ANMF" => {
                    if self.header.metadata.get("plays").is_none() || n > MAX_CHUNK {
                        return Err(bad("missing ANIM header or oversized ANMF"));
                    }
                    let mut b = Vec::new();
                    let got = self
                        .input
                        .by_ref()
                        .take(padded as u64)
                        .read_to_end(&mut b)
                        .map_err(io)?;
                    if got != padded {
                        return Err(bad("truncated ANMF"));
                    }
                    let v = self.header.tracks[0].params.video().unwrap();
                    let r = Rectangle::parse(&b[..n], v.width as usize, v.height as usize)?;
                    let mut p = Packet::new(Buffer::from_slice(&b), TrackId(0), CLOCK);
                    p.pos = Some(start + 8);
                    p.duration = if r.delay <= 10 { 100 } else { r.delay };
                    p.dts = Timestamp::new(self.pts);
                    p.pts = p.dts;
                    self.pts = self
                        .pts
                        .checked_add(p.duration)
                        .ok_or_else(|| bad("WebP clock overflow"))?;
                    if self.first {
                        self.start = start;
                        p.flags.insert(PacketFlags::KEY);
                        self.first = false;
                    }
                    return Ok(Some(p));
                }
                b"VP8X" | b"ANIM" => return Err(bad("invalid repeated WebP control chunk")),
                _ => {
                    let got = std::io::copy(
                        &mut self.input.by_ref().take(padded as u64),
                        &mut std::io::sink(),
                    )
                    .map_err(io)?;
                    if got != padded as u64 {
                        return Err(bad("truncated WebP ancillary chunk"));
                    }
                }
            }
        }
        Ok(None)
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
        if !self.input.is_seekable() {
            return Err(Error::not_seekable("webp_anim", "forward-only input"));
        }
        self.input.seek(SeekFrom::Start(self.start)).map_err(io)?;
        self.pos = self.start;
        self.pts = 0;
        self.first = true;
        self.pending = None;
        Ok(())
    }
}
