//! APNG pictures use the PNG scanline decoder and a persistent straight-alpha canvas.
pub(super) mod write;
use super::{MAX_BYTES, SIGNATURE, check_dimensions, invalid, parser};
use std::io::{Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::*;

const CLOCK: Rational = Rational::new(1, 100_000);
fn io(e: std::io::Error) -> Error {
    Error::io("apng", &e)
}
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn spool() -> Result<std::fs::File> {
    tempfile::tempfile().map_err(io)
}
#[cfg(target_arch = "wasm32")]
pub(super) fn spool() -> Result<std::fs::File> {
    Err(Error::not_seekable(
        "apng",
        "rewinding a pipe requires temporary-file storage",
    ))
}
fn u32be(data: &[u8]) -> u32 {
    u32::from_be_bytes(data[..4].try_into().unwrap())
}

#[derive(Clone, Copy)]
pub(super) struct Chunk {
    size: usize,
    pub(super) kind: [u8; 4],
}
impl Chunk {
    pub(super) fn header(input: &mut dyn Read) -> Result<Self> {
        let mut h = [0; 8];
        input.read_exact(&mut h).map_err(io)?;
        let kind: [u8; 4] = h[4..].try_into().unwrap();
        if !kind.iter().all(u8::is_ascii_alphabetic) {
            return Err(invalid("invalid PNG chunk type"));
        }
        if kind[0].is_ascii_uppercase() && !matches!(&kind, b"IHDR" | b"PLTE" | b"IDAT" | b"IEND") {
            return Err(invalid("unknown critical PNG chunk"));
        }
        let size = u32be(&h) as usize;
        if size as u64 > MAX_BYTES {
            return Err(invalid("PNG chunk exceeds size limit"));
        }
        Ok(Self { size, kind })
    }
    pub(super) fn append_header(self, bytes: &mut Vec<u8>) {
        bytes.extend_from_slice(&(self.size as u32).to_be_bytes());
        bytes.extend_from_slice(&self.kind);
    }
    pub(super) fn append(self, input: &mut dyn Read, bytes: &mut Vec<u8>) -> Result<()> {
        if bytes.len() as u64 + self.size as u64 + 12 > MAX_BYTES {
            return Err(invalid("PNG packet exceeds size limit"));
        }
        let at = bytes.len();
        self.append_header(bytes);
        let n = input
            .take(self.size as u64 + 4)
            .read_to_end(bytes)
            .map_err(io)?;
        if n != self.size + 4 {
            return Err(invalid("truncated PNG chunk"));
        }
        let crc = at + 8 + self.size;
        if crc32fast::hash(&bytes[at + 4..crc]) != u32be(&bytes[crc..]) {
            return Err(invalid("invalid PNG chunk CRC"));
        }
        Ok(())
    }
}

fn chunks(bytes: &[u8]) -> impl Iterator<Item = Result<([u8; 4], &[u8])>> {
    let mut rest = bytes;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        if rest.len() < 12 || u32be(rest) as usize > rest.len() - 12 {
            rest = &[];
            return Some(Err(invalid("truncated PNG packet chunk")));
        }
        let n = u32be(rest) as usize;
        let c = (rest[4..8].try_into().unwrap(), &rest[8..8 + n]);
        rest = &rest[n + 12..];
        Some(Ok(c))
    })
}

pub(super) fn signature(data: &[u8]) -> bool {
    if !data.starts_with(SIGNATURE) {
        return false;
    }
    for c in chunks(&data[8..]) {
        match c {
            Ok((k, b)) if k == *b"acTL" => return b.len() == 8,
            Ok((k, _)) if k != *b"IDAT" => {}
            _ => break,
        }
    }
    false
}

struct Factory;
pub(super) fn register(reg: &mut Registry) {
    reg.register_encoder(Arc::new(Factory));
    reg.register_muxer(Arc::new(Factory));
    reg.register_demuxer(Arc::new(Factory));
    reg.register_decoder(Arc::new(Factory));
}
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "apng",
            long_name: "Animated Portable Network Graphics",
            extensions: &["apng"],
            mime_types: &["image/apng"],
        }
    }
    fn probe(&self, data: &[u8], _: Option<&str>) -> u8 {
        if signature(data) { 100 } else { 0 }
    }
    fn open(&self, input: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        let movie = DemuxerFactory::open(&super::Factory, input, policy)?;
        if movie.header().format_name != "apng" {
            return Err(invalid("missing animation control"));
        }
        Ok(movie)
    }
    fn open_with_options(
        &self,
        input: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
        options: DemuxOptions,
    ) -> Result<Box<dyn Demuxer>> {
        let movie =
            DemuxerFactory::open_with_options(&super::Factory, input, policy, purpose, options)?;
        if movie.header().format_name != "apng" {
            return Err(invalid("missing animation control"));
        }
        Ok(movie)
    }
}

#[derive(Clone, Copy)]
struct Control {
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    numerator: u16,
    denominator: u16,
    dispose: u8,
    blend: u8,
}
impl Control {
    fn parse(b: &[u8], w: usize, h: usize) -> Result<Self> {
        if b.len() != 26 {
            return Err(invalid("invalid APNG frame control size"));
        }
        let (fw, fh, x, y) = (
            u32be(&b[4..]) as usize,
            u32be(&b[8..]) as usize,
            u32be(&b[12..]) as usize,
            u32be(&b[16..]) as usize,
        );
        if fw == 0
            || fh == 0
            || x > w
            || fw > w - x
            || y > h
            || fh > h - y
            || b[24] > 2
            || b[25] > 1
        {
            return Err(invalid("invalid APNG frame rectangle or operation"));
        }
        Ok(Self {
            w: fw,
            h: fh,
            x,
            y,
            numerator: u16::from_be_bytes([b[20], b[21]]),
            denominator: u16::from_be_bytes([b[22], b[23]]),
            dispose: b[24],
            blend: b[25],
        })
    }
    fn delay(self, o: ApngOptions) -> i64 {
        let n = i64::from(self.numerator);
        let d = if self.denominator == 0 {
            100
        } else {
            i64::from(self.denominator)
        };
        let (n, d) = if n == 0 || o.max_fps != 0 && d / n > i64::from(o.max_fps) {
            (1, i64::from(o.default_fps))
        } else {
            (n, d)
        };
        if d == 0 { 0 } else { (n * 100_000 + d / 2) / d }
    }
}
pub(super) struct Movie {
    input: Box<dyn ByteSource>,
    header: ContainerHeader,
    health: StreamHealth,
    pending: Option<Chunk>,
    position: u64,
    start: u64,
    pts: i64,
    sequence: u32,
    count: u32,
    total: u32,
    poster: bool,
    options: ApngOptions,
    plays: u32,
    pass: u32,
    done: bool,
}
impl Movie {
    pub(super) fn open(
        mut input: Box<dyn ByteSource>,
        prefix: Vec<u8>,
        options: ApngOptions,
    ) -> Result<Self> {
        if crc32fast::hash(&prefix[12..29]) != u32be(&prefix[29..33]) {
            return Err(invalid("invalid IHDR checksum"));
        }
        let w = u32be(&prefix[16..]);
        let h = u32be(&prefix[20..]);
        let bits = prefix[24];
        let mut total = 0;
        let mut plays = 0;
        for c in chunks(&prefix[8..]) {
            let (k, b) = c?;
            if k == *b"acTL" {
                if b.len() != 8 {
                    return Err(invalid("invalid acTL"));
                }
                total = u32be(b);
                plays = u32be(&b[4..]);
            }
        }
        if total == 0 {
            return Err(invalid("empty APNG timeline"));
        }
        check_dimensions(w, h)?;
        let mut global = prefix[8..].to_vec();
        let mut position = prefix.len() as u64;
        let mut poster = false;
        let first = loop {
            let c = Chunk::header(input.as_mut())?;
            if c.kind == *b"fcTL" {
                break c;
            }
            if matches!(&c.kind, b"IEND" | b"fdAT" | b"acTL" | b"IHDR") {
                return Err(invalid("missing first APNG frame control"));
            }
            poster |= c.kind == *b"IDAT";
            c.append(input.as_mut(), &mut global)?;
            position += 12 + c.size as u64;
        };
        let layout = if bits == 16 {
            PixelLayout::RGBA64LE
        } else {
            PixelLayout::RGBA8
        };
        let mut v = VideoStreamParams::new(w, h, layout);
        v.extradata = global;
        let mut track =
            TrackDescriptor::new(TrackId(0), CodecId::Apng, CLOCK, StreamParams::Video(v));
        track.start_time = Timestamp::new(0);
        track.nb_frames = if options.ignore_loop {
            Some(u64::from(total))
        } else if plays == 0 {
            None
        } else {
            Some(u64::from(total) * u64::from(plays))
        };
        let mut header = ContainerHeader::new("apng");
        header.time_base = CLOCK;
        header.metadata.set("plays", plays.to_string());
        header.tracks.push(track);
        Ok(Self {
            input,
            header,
            health: StreamHealth::new(),
            pending: Some(first),
            position,
            start: position,
            pts: 0,
            sequence: 0,
            count: 0,
            total,
            poster,
            options,
            plays,
            pass: 1,
            done: false,
        })
    }
    fn sequence(&mut self, data: &[u8]) -> Result<()> {
        if data.len() < 4 || u32be(data) != self.sequence {
            return Err(invalid("nonconsecutive APNG sequence number"));
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| invalid("APNG sequence overflow"))?;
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
        if self.done {
            if self.options.ignore_loop || self.plays != 0 && self.pass == self.plays {
                return Ok(RecvStatus::Eof);
            }
            let pts = self.pts;
            let pass = self.pass.saturating_add(1);
            self.rewind()?;
            self.pts = pts;
            self.pass = pass;
        }
        let mut bytes = Vec::new();
        let pos = self.position;
        let c = match self.pending.take() {
            Some(c) => c,
            None => Chunk::header(self.input.as_mut())?,
        };
        if c.kind != *b"fcTL" {
            return Err(invalid("expected APNG frame control"));
        }
        c.append(self.input.as_mut(), &mut bytes)?;
        self.sequence(&bytes[8..8 + c.size])?;
        let v = self.header.tracks[0].params.video().unwrap();
        let (w, h) = (v.width as usize, v.height as usize);
        let ctl = Control::parse(&bytes[8..8 + c.size], w, h)?;
        let full = (ctl.x, ctl.y, ctl.w, ctl.h) == (0, 0, w, h);
        if self.count == 0 && !self.poster && !full {
            return Err(invalid("first IDAT frame must fill the canvas"));
        }
        let mut has_pixels = false;
        loop {
            let c = Chunk::header(self.input.as_mut())?;
            if c.kind == *b"fcTL" {
                self.pending = Some(c);
                break;
            }
            if c.kind == *b"IEND" {
                if c.size != 0 {
                    return Err(invalid("invalid IEND"));
                }
                c.append(self.input.as_mut(), &mut Vec::new())?;
                self.done = true;
                break;
            }
            let at = bytes.len();
            c.append(self.input.as_mut(), &mut bytes)?;
            match &c.kind {
                b"fdAT" if self.count > 0 || self.poster => {
                    self.sequence(&bytes[at + 8..at + 8 + c.size])?;
                    has_pixels = true;
                }
                b"IDAT" if self.count == 0 && !self.poster => has_pixels = true,
                b"IDAT" | b"fdAT" | b"acTL" | b"IHDR" => {
                    return Err(invalid("unexpected chunk in APNG frame"));
                }
                _ => {}
            }
        }
        self.count += 1;
        if !has_pixels || self.done != (self.count == self.total) || self.count > self.total {
            return Err(invalid("incomplete APNG timeline"));
        }
        self.position += bytes.len() as u64;
        let mut p = Packet::new(Buffer::from_slice(&bytes), TrackId(0), CLOCK);
        p.pos = Some(pos);
        p.duration = ctl.delay(self.options);
        p.pts = if p.duration == 0 {
            Timestamp::NONE
        } else {
            Timestamp::new(self.pts)
        };
        p.dts = p.pts;
        if full && (ctl.blend == 0 || ctl.dispose == 1 || self.count == 1 && ctl.dispose == 2) {
            p.flags.insert(PacketFlags::KEY);
        }
        self.pts = self
            .pts
            .checked_add(p.duration)
            .ok_or_else(|| invalid("APNG timeline overflow"))?;
        Ok(RecvStatus::Ready(p))
    }
    fn seek(&mut self, _: SeekTarget) -> Result<()> {
        self.rewind()
    }
}
impl Movie {
    fn rewind(&mut self) -> Result<()> {
        self.pass = 1;
        if !self.input.is_seekable() {
            return Err(Error::not_seekable("apng", "forward-only input"));
        }
        self.input.seek(SeekFrom::Start(self.start)).map_err(io)?;
        self.pending = None;
        self.position = self.start;
        self.pts = 0;
        self.sequence = 0;
        self.count = 0;
        self.done = false;
        Ok(())
    }
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let at = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32fast::hash(&out[at..]).to_be_bytes());
}

struct Pictures {
    ihdr: [u8; 13],
    width: u32,
    height: u32,
    layout: PixelLayout,
    base: Vec<u8>,
    first: bool,
    palette: Vec<u8>,
    transparency: Vec<u8>,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
    pool: Arc<BufferPool>,
}
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Apng,
            name: "apng",
            long_name: "Animated PNG (straight alpha)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = t
            .params
            .video()
            .ok_or_else(|| invalid("missing APNG video parameters"))?;
        check_dimensions(v.width, v.height)?;
        if v.extradata.len() < 25 || &v.extradata[4..8] != b"IHDR" {
            return Err(invalid("missing APNG header"));
        }
        let width = u32be(&v.extradata[8..]);
        let height = u32be(&v.extradata[12..]);
        let layout = if v.extradata[16] == 16 {
            PixelLayout::RGBA64LE
        } else {
            PixelLayout::RGBA8
        };
        if (width, height, layout) != (v.width, v.height, v.layout) {
            return Err(invalid("IHDR disagrees with APNG track parameters"));
        }
        let mut s = Pictures {
            ihdr: v.extradata[8..21].try_into().unwrap(),
            width: v.width,
            height: v.height,
            layout: v.layout,
            base: Vec::new(),
            first: true,
            palette: Vec::new(),
            transparency: Vec::new(),
            ready: None,
            drained: false,
            health: StreamHealth::new(),
            pool: ctx.pool,
        };
        for c in chunks(&v.extradata) {
            let (k, b) = c?;
            match &k {
                b"PLTE" => s.palette = b.to_vec(),
                b"tRNS" => s.transparency = b.to_vec(),
                _ => {}
            }
        }
        Ok(Box::new(s))
    }
}

// Straight-alpha composition. FFmpeg rounds the output alpha and opaque-background
// division to nearest; its remaining color division truncates.
fn over(f: [u32; 4], b: [u32; 4], m: u32) -> [u32; 4] {
    if f[3] == m {
        return f;
    }
    if f[3] == 0 {
        return b;
    }
    let (m, fa, ba) = (u64::from(m), u64::from(f[3]), u64::from(b[3]));
    let alpha = fa + ((m - fa) * ba + m / 2) / m;
    let mut pixel = [0; 4];
    pixel[3] = alpha as u32;
    for i in 0..3 {
        let (fc, bc) = (u64::from(f[i]), u64::from(b[i]));
        pixel[i] = if m == 65535 {
            // Keep the exact alpha product until the final 16-bit rounding.
            let weight = m * fa + (m - fa) * ba;
            (m * fa * fc + (m - fa) * ba * bc + weight / 2) / weight
        } else if ba == m {
            (fa * fc + (m - fa) * bc + m / 2) / m
        } else {
            (m * fa * fc + (m - fa) * ba * bc) / (m * alpha)
        } as u32;
    }
    pixel
}
impl Pictures {
    fn picture(&mut self, p: &Packet) -> Result<VideoFrame> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut iter = chunks(p.data.data());
        let (k, b) = iter.next().ok_or_else(|| invalid("empty APNG frame"))??;
        if k != *b"fcTL" {
            return Err(invalid("missing APNG frame control"));
        }
        if b.len() == 26 && u32be(b) == 0 {
            self.base.clear();
            self.first = true;
        }
        let ctl = Control::parse(b, w, h)?;
        let mut header = self.ihdr;
        header[..4].copy_from_slice(&(ctl.w as u32).to_be_bytes());
        header[4..8].copy_from_slice(&(ctl.h as u32).to_be_bytes());
        let mut encoded = SIGNATURE.to_vec();
        chunk(&mut encoded, b"IHDR", &header);
        let mut data_started = false;
        for part in iter {
            let (k, b) = part?;
            match &k {
                b"PLTE" if !data_started => self.palette = b.to_vec(),
                b"tRNS" if !data_started => self.transparency = b.to_vec(),
                b"fdAT" | b"IDAT" => {
                    if !data_started {
                        if !self.palette.is_empty() {
                            chunk(&mut encoded, b"PLTE", &self.palette);
                        }
                        if !self.transparency.is_empty() {
                            chunk(&mut encoded, b"tRNS", &self.transparency);
                        }
                        data_started = true;
                    }
                    let data = if &k == b"fdAT" {
                        b.get(4..).ok_or_else(|| invalid("short fdAT"))?
                    } else {
                        b
                    };
                    chunk(&mut encoded, b"IDAT", data);
                }
                _ => {}
            }
        }
        chunk(&mut encoded, b"IEND", &[]);
        let mut reader = parser(&encoded).read_info().map_err(invalid)?;
        let mut raster = vec![
            0;
            reader
                .output_buffer_size()
                .ok_or_else(|| invalid("oversized PNG picture"))?
        ];
        let info = reader.next_frame(&mut raster).map_err(invalid)?;
        reader.finish().map_err(invalid)?;
        let wide = info.bit_depth == png::BitDepth::Sixteen;
        let bytes = if wide { 2 } else { 1 };
        let max = if wide { 65535 } else { 255 };
        let bpp = 4 * bytes;
        let stride = w * bpp;
        let size = stride * h;
        let channels = info.color_type.samples();
        if info.width as usize != ctl.w
            || info.height as usize != ctl.h
            || info.buffer_size() != ctl.w * ctl.h * channels * bytes
        {
            return Err(invalid("wrong decoded APNG rectangle"));
        }
        let opaque = matches!(header[9], 0 | 2) && self.transparency.is_empty();
        if self.base.is_empty() {
            self.base.resize(size, 0);
            if opaque {
                for pix in self.base.chunks_exact_mut(bpp) {
                    pix[3 * bytes..].fill(255);
                }
            }
        }
        let mut buf = self.pool.acquire_from_slice(&self.base);
        let out = buf
            .try_data_mut()
            .ok_or_else(|| invalid("shared PNG destination"))?;
        for y in 0..ctl.h {
            let left = (ctl.y + y) * stride + ctl.x * bpp;
            let row = &mut out[left..left + ctl.w * bpp];
            for (x, pix) in row.chunks_exact_mut(bpp).enumerate() {
                let at = (y * ctl.w + x) * channels * bytes;
                let read = |i: usize| {
                    if wide {
                        u32::from(u16::from_be_bytes([
                            raster[at + i * 2],
                            raster[at + i * 2 + 1],
                        ]))
                    } else {
                        u32::from(raster[at + i])
                    }
                };
                let mut fg = match channels {
                    1 => [read(0), read(0), read(0), max],
                    2 => [read(0), read(0), read(0), read(1)],
                    3 => [read(0), read(1), read(2), max],
                    4 => [read(0), read(1), read(2), read(3)],
                    _ => return Err(invalid("unsupported PNG component count")),
                };
                if ctl.blend == 1 && !self.first && fg[3] != max {
                    let bg = std::array::from_fn(|i| {
                        if wide {
                            u32::from(u16::from_le_bytes([pix[i * 2], pix[i * 2 + 1]]))
                        } else {
                            u32::from(pix[i])
                        }
                    });
                    fg = over(fg, bg, max);
                }
                for (i, v) in fg.into_iter().enumerate() {
                    if wide {
                        pix[2 * i..2 * i + 2].copy_from_slice(&(v as u16).to_le_bytes());
                    } else {
                        pix[i] = v as u8;
                    }
                }
            }
            let base = &mut self.base[left..left + row.len()];
            match ctl.dispose {
                0 => base.copy_from_slice(row),
                1 => {
                    base.fill(0);
                    if opaque {
                        for pix in base.chunks_exact_mut(bpp) {
                            pix[3 * bytes..].fill(255);
                        }
                    }
                }
                _ => {}
            }
        }
        self.first = false;
        let plane = BorderedPlane::from_buffer(buf, 0, stride as isize, stride, h);
        let mut frame = VideoFrame::from_planes(w as u32, h as u32, self.layout, vec![plane]);
        frame.pts = p.pts;
        frame.pkt_dts = p.dts;
        frame.time_base = p.time_base;
        frame.duration = p.duration;
        if p.flags.contains(PacketFlags::KEY) {
            frame.flags.insert(FrameFlags::KEY);
            frame.picture_type = PictureType::I;
        } else {
            frame.picture_type = PictureType::P;
        }
        Ok(frame)
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        if let Some(p) = p {
            if self.drained {
                return Err(invalid("APNG packet after EOS"));
            }
            self.ready = Some(self.picture(p)?);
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
        self.base.clear();
        self.first = true;
        self.ready = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
