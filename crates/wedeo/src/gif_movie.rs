//! Finite GIF timelines. Read one compressed image at a time and composite the
//! visible screen using the palette and disposal rules of FFmpeg's GIF decoder.
use gif::{DecodeOptions, DisposalMethod};
use std::io::{BufRead, BufReader, Cursor, Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::*;

const MAX_PIXELS: usize = 32 * 1024 * 1024;
const MAX_PACKET: usize = 128 * 1024 * 1024;
const CLEAR: [u8; 4] = [255, 255, 255, 0];
const CLOCK: Rational = Rational::new(1, 100);

fn bad(msg: impl ToString) -> Error {
    Error::invalid_data("gif", msg.to_string())
}
fn io(e: std::io::Error) -> Error {
    Error::io("gif", &e)
}
pub(super) fn signature(b: &[u8]) -> bool {
    b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a")
}
fn palette_bytes(flags: u8) -> usize {
    if flags & 128 == 0 {
        0
    } else {
        3 * (2usize << (flags & 7))
    }
}

pub(crate) fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(Factory));
    reg.register_decoder(Arc::new(Factory));
}
struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "gif",
            long_name: "Graphics Interchange Format",
            extensions: &["gif"],
            mime_types: &["image/gif"],
        }
    }
    fn probe(&self, data: &[u8], _: Option<&str>) -> u8 {
        if signature(data) { 100 } else { 0 }
    }
    fn open(&self, input: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Movie::open(input)?))
    }
    fn open_for_probe(
        &self,
        input: Box<dyn ByteSource>,
        _: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        let seekable = input.is_seekable();
        let mut movie = Movie::open(input)?;
        if seekable {
            let mut count = 0u64;
            while let RecvStatus::Ready(_) = movie.read_packet()? {
                count += 1;
            }
            let duration = movie.declared_duration;
            let track = &mut movie.header.tracks[0];
            track.nb_frames = Some(count);
            track.duration = duration;
            if duration > 0 && count > 0 {
                let avg_period = duration / count as i64;
                if let StreamParams::Video(video) = &mut track.params
                    && avg_period > 0
                {
                    video.avg_frame_rate = Rational::new(100, avg_period as i32);
                    if count > 1 {
                        video.avg_frame_rate.reduce(i64::from(i32::MAX));
                    }
                }
                movie.header.duration = Some(rescale_q(duration, CLOCK, TIME_BASE_Q));
            }
            movie.rewind()?;
        }
        Ok(Box::new(movie))
    }
}
struct Movie {
    input: BufReader<Box<dyn ByteSource>>,
    global: Vec<u8>,
    header: ContainerHeader,
    pts: i64,
    pos: u64,
    delay: i64,
    end: bool,
    declared_duration: i64,
    health: StreamHealth,
}
impl Movie {
    fn open(input: Box<dyn ByteSource>) -> Result<Self> {
        let mut input = BufReader::new(input);
        let mut global = vec![0u8; 13];
        input.read_exact(&mut global).map_err(io)?;
        if !signature(&global) {
            return Err(bad("invalid GIF signature"));
        }
        let w = u16::from_le_bytes([global[6], global[7]]);
        let h = u16::from_le_bytes([global[8], global[9]]);
        if w == 0 || h == 0 || usize::from(w) * usize::from(h) > MAX_PIXELS {
            return Err(bad("invalid GIF screen geometry"));
        }
        global.resize(13 + palette_bytes(global[10]), 0);
        input.read_exact(&mut global[13..]).map_err(io)?;
        let mut video = VideoStreamParams::new(w.into(), h.into(), PixelLayout::BGRA8);
        if global[12] != 0 {
            video.sar = Rational::new(i32::from(global[12]) + 15, 64);
        }
        let mut track =
            TrackDescriptor::new(TrackId(0), CodecId::Gif, CLOCK, StreamParams::Video(video));
        track.start_time = Timestamp::new(0);
        let mut header = ContainerHeader::new("gif");
        header.tracks.push(track);
        Ok(Self {
            input,
            global,
            header,
            pts: 0,
            pos: 0,
            delay: 10,
            end: false,
            declared_duration: 0,
            health: StreamHealth::new(),
        })
    }
    fn rewind(&mut self) -> Result<()> {
        let input = self.input.get_mut();
        if !input.is_seekable() {
            return Err(Error::not_seekable("gif", "forward-only input"));
        }
        input
            .seek(SeekFrom::Start(self.global.len() as u64))
            .map_err(io)?;
        self.input.consume(self.input.buffer().len());
        self.pts = 0;
        self.pos = 0;
        self.declared_duration = 0;
        self.delay = 10;
        self.end = false;
        Ok(())
    }
    fn append(&mut self, bytes: &mut Vec<u8>, n: usize) -> Result<()> {
        let start = bytes.len();
        if start + n > MAX_PACKET {
            return Err(bad("GIF image exceeds packet limit"));
        }
        bytes.resize(start + n, 0);
        self.input.read_exact(&mut bytes[start..]).map_err(io)
    }
    fn subblocks(&mut self, out: &mut Vec<u8>) -> Result<()> {
        loop {
            self.append(out, 1)?;
            let n = usize::from(out[out.len() - 1]);
            if n == 0 {
                return Ok(());
            }
            self.append(out, n)?;
        }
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
        if self.end {
            return Ok(RecvStatus::Eof);
        }
        let first = self.pos == 0;
        let mut bytes = if first {
            self.global.clone()
        } else {
            Vec::new()
        };
        loop {
            self.append(&mut bytes, 1)?;
            match bytes[bytes.len() - 1] {
                0x3b => {
                    self.end = true;
                    if first {
                        return Err(bad("GIF contains no picture"));
                    }
                    return Ok(RecvStatus::Eof);
                }
                0x21 => {
                    self.append(&mut bytes, 1)?;
                    let at = bytes.len();
                    self.subblocks(&mut bytes)?;
                    if bytes[at - 1] == 0xf9 {
                        if bytes[at..].len() != 6 || bytes[at] != 4 {
                            return Err(bad("invalid graphics control"));
                        }
                        let d = u16::from_le_bytes([bytes[at + 2], bytes[at + 3]]);
                        self.delay = if d == 0 { 10 } else { i64::from(d) };
                        self.declared_duration = self
                            .declared_duration
                            .checked_add(self.delay)
                            .ok_or_else(|| bad("GIF duration overflow"))?;
                    }
                }
                0x2c => {
                    self.append(&mut bytes, 9)?;
                    let n = palette_bytes(bytes[bytes.len() - 1]);
                    self.append(&mut bytes, n + 1)?;
                    self.subblocks(&mut bytes)?;
                    let mut packet = Packet::new(Buffer::from_slice(&bytes), TrackId(0), CLOCK);
                    if first {
                        packet.flags = PacketFlags::KEY;
                    }
                    packet.pts = Timestamp::new(self.pts);
                    packet.dts = packet.pts;
                    packet.duration = self.delay;
                    packet.pos = Some(self.pos);
                    self.pos += bytes.len() as u64;
                    self.pts = self
                        .pts
                        .checked_add(self.delay)
                        .ok_or_else(|| bad("GIF timeline overflow"))?;
                    return Ok(RecvStatus::Ready(packet));
                }
                _ => return Err(bad("invalid GIF block")),
            }
        }
    }
    fn seek(&mut self, _: SeekTarget) -> Result<()> {
        // Later pictures depend on earlier canvas contents. Decode preroll
        // from the first picture and let the caller trim the presentation.
        self.rewind()
    }
}
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Gif,
            name: "gif",
            long_name: "GIF animation (Rust gif)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        let params = t
            .params
            .video()
            .ok_or_else(|| bad("missing GIF video parameters"))?
            .clone();
        if u64::from(params.width) * u64::from(params.height) > MAX_PIXELS as u64 {
            return Err(bad("GIF screen is too large"));
        }
        Ok(Box::new(Pictures {
            params,
            pool: ctx.pool,
            global: Vec::new(),
            canvas: Vec::new(),
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Pictures {
    params: VideoStreamParams,
    pool: Arc<BufferPool>,
    global: Vec<u8>,
    canvas: Vec<u8>,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl Pictures {
    fn decode(&mut self, p: &Packet) -> Result<VideoFrame> {
        let raw = p.data.data();
        let first = signature(raw);
        let image = if first {
            let flags = *raw.get(10).ok_or_else(|| bad("truncated screen"))?;
            self.global = raw
                .get(..13 + palette_bytes(flags))
                .ok_or_else(|| bad("truncated global palette"))?
                .to_vec();
            raw.get(self.global.len()..).unwrap()
        } else {
            if self.global.is_empty() {
                return Err(bad("GIF image needs its first packet"));
            }
            raw
        };
        let mut cfg = DecodeOptions::new();
        cfg.check_lzw_end_code(true);
        cfg.check_frame_consistency(true);
        let source = Cursor::new(&self.global).chain(image).chain(&[0x3b][..]);
        let mut reader = cfg.read_info(source).map_err(bad)?;
        let width = usize::from(reader.width());
        let height = usize::from(reader.height());
        if width != self.params.width as usize || height != self.params.height as usize {
            return Err(bad("GIF screen changed"));
        }
        let palette = reader.global_palette().unwrap_or_default().to_vec();
        let bg = reader
            .bg_color()
            .and_then(|i| palette.get(i * 3..i * 3 + 3))
            .map_or(CLEAR, |c| [c[2], c[1], c[0], 255]);
        let f = reader
            .read_next_frame()
            .map_err(bad)?
            .ok_or_else(|| bad("missing GIF image"))?;
        if first {
            let color = if f.transparent.is_none() { bg } else { CLEAR };
            self.canvas.resize(width * height * 4, 0);
            for pixel in self.canvas.as_chunks_mut::<4>().0 {
                *pixel = color;
            }
        }
        let palette = f.palette.as_deref().unwrap_or(&palette);
        let (x, y, w, h) = (
            usize::from(f.left),
            usize::from(f.top),
            usize::from(f.width),
            usize::from(f.height),
        );
        if w == 0 || h == 0 || x + w > width || y + h > height || f.buffer.len() != w * h {
            return Err(bad("invalid GIF rectangle"));
        }
        let mut buf = self.pool.acquire_reused(self.canvas.len());
        let pixels = buf
            .try_data_mut()
            .ok_or_else(|| bad("shared output surface"))?;
        pixels.copy_from_slice(&self.canvas);
        for (iy, indices) in f.buffer.chunks_exact(w).enumerate() {
            let start = ((y + iy) * width + x) * 4;
            let range = start..start + w * 4;
            let row = &mut pixels[range.clone()];
            for (dest, &idx) in row.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
                if f.transparent == Some(idx) {
                    continue;
                }
                let at = usize::from(idx) * 3;
                let c = palette
                    .get(at..at + 3)
                    .ok_or_else(|| bad("GIF palette index out of range"))?;
                *dest = [c[2], c[1], c[0], 255];
            }
            match f.dispose {
                DisposalMethod::Previous => (),
                DisposalMethod::Background => {
                    let color = if f.transparent.is_some() { CLEAR } else { bg };
                    for pixel in self.canvas[range].as_chunks_mut::<4>().0 {
                        *pixel = color;
                    }
                }
                _ => self.canvas[range].copy_from_slice(row),
            }
        }
        let plane = BorderedPlane::from_buffer(buf, 0, (width * 4) as isize, width * 4, height);
        let mut frame = VideoFrame::from_planes(
            self.params.width,
            self.params.height,
            PixelLayout::BGRA8,
            vec![plane],
        );
        frame.pts = p.pts;
        frame.pkt_dts = p.dts;
        frame.duration = p.duration;
        frame.time_base = p.time_base;
        frame.sar = self.params.sar;
        if first {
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
                return Err(bad("packet after drain"));
            }
            self.ready = Some(self.decode(p)?);
        } else {
            self.drained = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(match self.ready.take() {
            Some(f) => RecvStatus::Ready(MediaUnit::Video(f)),
            None if self.drained => RecvStatus::Eof,
            None => RecvStatus::NeedMore,
        })
    }
    fn flush(&mut self) {
        self.global.clear();
        self.canvas.clear();
        self.ready = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
