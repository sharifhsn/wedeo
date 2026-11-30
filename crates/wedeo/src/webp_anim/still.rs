//! Static WebP and consecutive RIFF images. Still packet copy keeps the entire
//! original RIFF form, including metadata and padding.
use super::{MAX_CHUNK, MAX_PIXELS, Subframe, bad, io, le24, le32, picture, signature};
use std::io::{Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::*;

const CLOCK: Rational = Rational::new(1, 25);
pub(super) struct Factory;
pub(super) fn register(r: &mut Registry) {
    r.register_demuxer(Arc::new(Factory));
    r.register_decoder(Arc::new(Factory));
    r.register_encoder(Arc::new(Factory));
}
pub(super) fn parts(wire: &[u8]) -> Result<(Subframe<'_>, usize, usize)> {
    if wire.len() < 20
        || &wire[..4] != b"RIFF"
        || &wire[8..12] != b"WEBP"
        || le32(&wire[4..]) != wire.len() - 8
        || signature(wire)
    {
        return Err(bad("invalid still WebP RIFF header"));
    }
    let sub = Subframe::parse(&wire[12..])?;
    let (w, h) = if sub.lossless {
        if sub.data.len() < 5 || sub.data[0] != 0x2f {
            return Err(bad("short VP8L picture header"));
        }
        let n = le32(&sub.data[1..]);
        ((n & 0x3fff) + 1, ((n >> 14) & 0x3fff) + 1)
    } else {
        if sub.data.len() < 10 || sub.data[0] & 1 != 0 || sub.data[3..6] != [0x9d, 0x01, 0x2a] {
            return Err(bad("invalid still VP8 key picture"));
        }
        let n = |i| usize::from(u16::from_le_bytes([sub.data[i], sub.data[i + 1]]) & 0x3fff);
        (n(6), n(8))
    };
    if w == 0 || h == 0 || w as u64 * h as u64 > MAX_PIXELS {
        return Err(bad("invalid still WebP dimensions"));
    }
    if &wire[12..16] == b"VP8X"
        && (wire.len() < 30
            || le32(&wire[16..]) != 10
            || (le24(&wire[24..]) + 1, le24(&wire[27..]) + 1) != (w, h))
    {
        return Err(bad("extended WebP dimensions disagree"));
    }
    Ok((sub, w, h))
}

impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "webp_pipe",
            long_name: "WebP image sequence",
            extensions: &["webp"],
            mime_types: &["image/webp"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if b.len() >= 20
            && &b[..4] == b"RIFF"
            && &b[8..12] == b"WEBP"
            && matches!(&b[12..16], b"VP8X" | b"VP8L" | b"VP8 ")
            && !signature(b)
        {
            100
        } else {
            0
        }
    }
    fn open(&self, input: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        open_sequence(input, CLOCK.invert())
    }
}
/// Read independent RIFF images in their input order at the requested cadence.
pub fn open_sequence(input: Box<dyn ByteSource>, rate: Rational) -> Result<Box<dyn Demuxer>> {
    if rate.num <= 0 || rate.den <= 0 {
        return Err(bad("invalid WebP image sequence rate"));
    }
    let time_base = rate.invert();
    let mut reader = Reader {
        input,
        time_base,
        header: ContainerHeader::new("webp_pipe"),
        pos: 0,
        picture: 0,
        pending: None,
        health: StreamHealth::new(),
    };
    let first = reader.next()?.ok_or_else(|| bad("missing WebP image"))?;
    let (sub, w, h) = parts(first.data.data())?;
    let mut v = VideoStreamParams::new(
        w as u32,
        h as u32,
        if sub.lossless {
            PixelLayout::ARGB8
        } else if sub.alpha.is_some() {
            PixelLayout::YUVA420P
        } else {
            PixelLayout::YUV420P
        },
    );
    v.avg_frame_rate = rate;
    if !sub.lossless {
        v.color = picture::lossy_color();
    }
    let mut track =
        TrackDescriptor::new(TrackId(0), CodecId::Webp, time_base, StreamParams::Video(v));
    track.start_time = Timestamp::new(0);
    reader.header.time_base = time_base;
    reader.header.tracks.push(track);
    reader.pending = Some(first);
    Ok(Box::new(reader))
}
struct Reader {
    time_base: Rational,
    input: Box<dyn ByteSource>,
    header: ContainerHeader,
    pos: u64,
    picture: i64,
    pending: Option<Packet>,
    health: StreamHealth,
}
impl Reader {
    fn next(&mut self) -> Result<Option<Packet>> {
        let mut h = [0; 12];
        if self.input.read(&mut h[..1]).map_err(io)? == 0 {
            return Ok(None);
        }
        self.input.read_exact(&mut h[1..]).map_err(io)?;
        if &h[..4] != b"RIFF" || &h[8..] != b"WEBP" {
            return Err(bad("invalid WebP sequence header"));
        }
        let n = le32(&h[4..]);
        if !(4..=MAX_CHUNK).contains(&n) {
            return Err(bad("invalid WebP image length"));
        }
        let mut bytes = h.to_vec();
        if self
            .input
            .by_ref()
            .take((n - 4) as u64)
            .read_to_end(&mut bytes)
            .map_err(io)?
            != n - 4
        {
            return Err(bad("truncated WebP image"));
        }
        parts(&bytes)?;
        let mut pkt = Packet::new(Buffer::from_slice(&bytes), TrackId(0), self.time_base);
        pkt.pts = Timestamp::new(self.picture);
        pkt.dts = pkt.pts;
        pkt.pos = Some(self.pos);
        pkt.duration = 1;
        pkt.flags.insert(PacketFlags::KEY);
        self.picture = self
            .picture
            .checked_add(1)
            .ok_or_else(|| bad("WebP sequence clock overflow"))?;
        self.pos += bytes.len() as u64;
        Ok(Some(pkt))
    }
}
impl Demuxer for Reader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(match self.pending.take() {
            Some(p) => RecvStatus::Ready(p),
            None => self.next()?.map_or(RecvStatus::Eof, RecvStatus::Ready),
        })
    }
    fn seek(&mut self, _: SeekTarget) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::not_seekable("webp", "forward-only input"));
        }
        self.input.seek(SeekFrom::Start(0)).map_err(io)?;
        self.pos = 0;
        self.picture = 0;
        self.pending = None;
        Ok(())
    }
}
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Webp,
            name: "webp",
            long_name: "WebP still (Rust VP8 and VP8L)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, _: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(Pictures {
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Pictures {
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        if let Some(p) = p {
            if self.drained {
                return Err(bad("still picture after EOS"));
            }
            let (sub, w, h) = parts(p.data.data())?;
            self.ready = Some(picture::still_frame(&sub, w, h, p)?);
        } else {
            self.drained = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(f) = self.ready.take() {
            RecvStatus::Ready(MediaUnit::Video(f))
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.drained = false;
        self.ready = None;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
