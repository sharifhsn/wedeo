//! A single file-fed PNG image. RGBA8 uses straight alpha and stored row order.
use png::{BitDepth, ColorType};
use std::io::{Cursor, Read};
use std::sync::Arc;
use wedeo_core::*;

const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MAX_PIXELS: u64 = 32 * 1024 * 1024;
const MAX_BYTES: u64 = 256 * 1024 * 1024;

fn invalid(detail: impl std::fmt::Display) -> Error {
    Error::invalid_data("png", detail.to_string())
}

fn parser(data: &[u8]) -> png::Decoder<Cursor<&[u8]>> {
    let mut options = png::DecodeOptions::default();
    options.set_ignore_crc(false);
    options.set_ignore_adler32(false);
    options.set_skip_ancillary_crc_failures(false);
    let mut decoder = png::Decoder::new_with_options(Cursor::new(data), options);
    decoder.set_transformations(png::Transformations::EXPAND);
    decoder
}

fn geometry(info: &png::Info<'_>) -> Result<(u32, u32)> {
    if info.width == 0
        || info.height == 0
        || u64::from(info.width) * u64::from(info.height) > MAX_PIXELS
    {
        return Err(invalid("expected 1 to 33554432 pixels"));
    }
    if info.bit_depth == BitDepth::Sixteen {
        return Err(Error::unsupported(
            "png",
            "16-bit source cannot be exported losslessly as RGBA8",
        ));
    }
    if info.animation_control.is_some() {
        return Err(Error::unsupported(
            "png",
            "animated PNG requires a multi-picture decoder",
        ));
    }
    Ok((info.width, info.height))
}

fn decode(data: &[u8], pool: &Arc<BufferPool>) -> Result<VideoFrame> {
    let mut input = parser(data);
    geometry(input.read_header_info().map_err(invalid)?)?;
    let mut reader = input.read_info().map_err(invalid)?;
    let (w, h) = geometry(reader.info())?;
    let stride = w as usize * 4;
    let mut buffer = pool.acquire_reused(stride * h as usize);
    let rgba = buffer
        .try_data_mut()
        .ok_or_else(|| Error::internal("png", "pixel buffer is shared"))?;
    let info = reader.next_frame(rgba).map_err(invalid)?;
    reader.finish().map_err(invalid)?;
    if info.width != w
        || info.height != h
        || info.bit_depth != BitDepth::Eight
        || info.color_type == ColorType::Indexed
    {
        return Err(invalid("unexpected decoded PNG geometry or precision"));
    }
    if info.color_type != ColorType::Rgba {
        let channels = info.color_type.samples();
        // Expand in place from the end so source samples are never overwritten.
        for i in (0..w as usize * h as usize).rev() {
            let src = &rgba[i * channels..(i + 1) * channels];
            let pixel = match src {
                [y] => [*y, *y, *y, 255],
                [y, a] => [*y, *y, *y, *a],
                [r, g, b] => [*r, *g, *b, 255],
                _ => return Err(invalid("unexpected decoded PNG components")),
            };
            rgba[4 * i..4 * i + 4].copy_from_slice(&pixel);
        }
    }
    let plane = BorderedPlane::from_buffer(buffer, 0, stride as isize, stride, h as usize);
    Ok(VideoFrame::from_planes(
        w,
        h,
        PixelLayout::RGBA8,
        vec![plane],
    ))
}

pub(crate) fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(Factory));
    reg.register_decoder(Arc::new(Factory));
}

struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "png",
            long_name: "Portable Network Graphics still",
            extensions: &["png"],
            mime_types: &["image/png"],
        }
    }
    fn probe(&self, data: &[u8], _: Option<&str>) -> u8 {
        if data.starts_with(SIGNATURE) { 100 } else { 0 }
    }
    fn open(&self, mut input: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        let mut prefix = [0; 33];
        input
            .read_exact(&mut prefix)
            .map_err(|e| Error::io("png", &e))?;
        let (width, height) = geometry(parser(&prefix).read_header_info().map_err(invalid)?)?;
        let mut header = ContainerHeader::new("png");
        let track = TrackDescriptor::new(
            TrackId(0),
            CodecId::Png,
            Rational::new(1, 1),
            StreamParams::Video(VideoStreamParams::new(width, height, PixelLayout::RGBA8)),
        );
        header.tracks.push(track);
        Ok(Box::new(Still {
            input,
            prefix,
            header,
            health: StreamHealth::new(),
            done: false,
        }))
    }
}

struct Still {
    input: Box<dyn ByteSource>,
    prefix: [u8; 33],
    header: ContainerHeader,
    health: StreamHealth,
    done: bool,
}
impl Demuxer for Still {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if self.done {
            return Ok(RecvStatus::Eof);
        }
        if self.input.size_hint().is_some_and(|n| n > MAX_BYTES) {
            return Err(invalid("encoded PNG exceeds 256 MiB"));
        }
        let mut bytes = self.prefix.to_vec();
        (&mut self.input)
            .take(MAX_BYTES + 1 - self.prefix.len() as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::io("png", &e))?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(invalid("encoded PNG exceeds 256 MiB"));
        }
        self.done = true;
        let mut packet = Packet::new(Buffer::from_slice(&bytes), TrackId(0), Rational::new(1, 1));
        packet.flags = PacketFlags::KEY;
        packet.pos = Some(0);
        packet.pts = Timestamp::new(0);
        packet.dts = packet.pts;
        Ok(RecvStatus::Ready(packet))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::not_seekable("png", "forward-only input"));
        }
        self.input
            .seek(std::io::SeekFrom::Start(self.prefix.len() as u64))
            .map_err(|e| Error::io("png", &e))?;
        self.done = target.timestamp.get().is_some_and(|t| t > 0);
        Ok(())
    }
}
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Png,
            name: "png",
            long_name: "PNG still image (straight RGBA8)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, _: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(Pictures {
            pool: ctx.pool,
            frame: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Pictures {
    pool: Arc<BufferPool>,
    frame: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl Decoder for Pictures {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        if self.frame.is_some() {
            return Ok(SendStatus::Full);
        }
        if let Some(p) = packet {
            let mut frame = decode(p.data.data(), &self.pool)?;
            frame.pts = p.pts;
            frame.pkt_dts = p.dts;
            frame.time_base = p.time_base;
            frame.duration = p.duration;
            frame.picture_type = PictureType::I;
            frame.flags.insert(FrameFlags::KEY);
            self.frame = Some(frame);
        } else {
            self.drained = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(frame) = self.frame.take() {
            RecvStatus::Ready(MediaUnit::Video(frame))
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.frame = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
