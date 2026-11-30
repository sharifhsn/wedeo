//! Headerless, tightly packed video frames. Format, geometry and frame clock
//! are explicit on input, as in FFmpeg's rawvideodec.c.
use std::sync::Arc;
use wedeo_core::*;

fn bad(msg: &'static str) -> Error {
    Error::invalid_data("rawvideo", msg)
}
fn io(err: std::io::Error) -> Error {
    Error::io("rawvideo", &err)
}

#[derive(Clone)]
struct Geometry {
    width: u32,
    height: u32,
    layout: PixelLayout,
    planes: Vec<(usize, usize)>,
    size: usize,
}
impl Geometry {
    fn new(width: u32, height: u32, layout: PixelLayout) -> Result<Self> {
        if width == 0
            || height == 0
            || width > 32768
            || height > 32768
            || u64::from(width) * u64::from(height) > 64 * 1024 * 1024
        {
            return Err(bad("invalid raw picture dimensions"));
        }
        let mut planes = Vec::with_capacity(layout.plane_count());
        let mut size = 0usize;
        for i in 0..layout.plane_count() {
            let (row, rows) = layout
                .plane_dims(width, height, i)
                .ok_or_else(|| bad("invalid plane geometry"))?;
            let n = row
                .checked_mul(rows)
                .ok_or_else(|| bad("picture size overflow"))?;
            size = size
                .checked_add(n)
                .ok_or_else(|| bad("picture size overflow"))?;
            planes.push((row, rows));
        }
        if size == 0 || size > 512 * 1024 * 1024 {
            return Err(bad("invalid raw picture size"));
        }
        Ok(Self {
            width,
            height,
            layout,
            planes,
            size,
        })
    }
    fn from_track(t: &TrackDescriptor) -> Result<Self> {
        let v = t
            .params
            .video()
            .filter(|_| t.codec_id == CodecId::Rawvideo)
            .ok_or_else(|| bad("expected raw video"))?;
        Self::new(v.width, v.height, v.layout)
    }
}
pub struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "rawvideo",
            long_name: "Uncompressed video (explicit geometry and pixel layout)",
            extensions: &["yuv", "rgb", "cif", "qcif"],
            mime_types: &[],
        }
    }
    fn probe(&self, _: &[u8], _: Option<&str>) -> u8 {
        0
    }
    fn open(&self, _: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Err(Error::invalid_argument(
            "rawvideo",
            "input geometry is required; use raw_video::open or -f rawvideo -video_size WxH",
        ))
    }
}

impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Rawvideo,
            name: "rawvideo",
            long_name: "Uncompressed video",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(Reader {
            geometry: Geometry::from_track(t)?,
            params: t.params.video().unwrap().clone(),
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Reader {
    geometry: Geometry,
    params: VideoStreamParams,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl Decoder for Reader {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(bad("raw picture after EOS"));
        }
        let flip = self.params.extradata.ends_with(b"BottomUp\0");
        let dib = flip || self.params.extradata.ends_with(b"TopDown\0");
        let packed_dib = dib
            && self.geometry.planes.len() == 1
            && matches!(self.params.layout, PixelLayout::BGR24 | PixelLayout::BGRA8);
        let mut at = 0usize;
        let mut planes = Vec::with_capacity(self.geometry.planes.len());
        for &(width, rows) in &self.geometry.planes {
            let stride = if packed_dib {
                width.next_multiple_of(4)
            } else {
                width
            };
            let end = at + stride * rows;
            let buffer = p
                .data
                .subslice(at..end)
                .ok_or_else(|| bad("incomplete raw picture"))?;
            let (offset, step) = if packed_dib && flip {
                ((rows - 1) * stride, -(stride as isize))
            } else {
                (0, stride as isize)
            };
            planes.push(BorderedPlane::from_buffer(
                buffer, offset, step, width, rows,
            ));
            at = end;
        }
        if at != p.data.len() {
            return Err(bad("unexpected trailing raw picture bytes"));
        }
        let mut frame = VideoFrame::from_planes(
            self.geometry.width,
            self.geometry.height,
            self.geometry.layout,
            planes,
        );
        frame.pts = p.pts;
        frame.pkt_dts = p.dts;
        frame.duration = p.duration;
        frame.time_base = p.time_base;
        frame.color = self.params.color;
        frame.sar = self.params.sar;
        frame.crop = self.params.crop;
        frame.flags.insert(FrameFlags::KEY);
        frame.picture_type = PictureType::I;
        self.ready = Some(frame);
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
        self.ready = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Rawvideo,
            name: "rawvideo",
            long_name: "Uncompressed video",
            media_type: MediaType::Video,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        if !matches!(pass, PassMode::Single) {
            return Err(Error::unsupported("rawvideo", "requires single pass"));
        }
        Ok(Box::new(Writer {
            geometry: Geometry::from_track(t)?,
            id: t.id,
            ready: None,
            drained: false,
        }))
    }
}
struct Writer {
    geometry: Geometry,
    id: TrackId,
    ready: Option<Packet>,
    drained: bool,
}
impl Encoder for Writer {
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, u: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(MediaUnit::Video(frame)) = u else {
            if u.is_some() {
                return Err(bad("expected video picture"));
            }
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained
            || (frame.width, frame.height, frame.layout)
                != (
                    self.geometry.width,
                    self.geometry.height,
                    self.geometry.layout,
                )
        {
            return Err(bad("picture geometry changed or input after EOS"));
        }
        let planes = frame
            .planes()
            .filter(|p| p.len() == self.geometry.planes.len())
            .ok_or_else(|| bad("expected CPU picture planes"))?;
        let mut buffer = Buffer::new(self.geometry.size);
        let bytes = buffer
            .try_data_mut()
            .ok_or_else(|| bad("shared output buffer"))?;
        let mut at = 0;
        for (p, &(width, rows)) in planes.iter().zip(&self.geometry.planes) {
            for y in 0..rows {
                let row = p
                    .row(y)
                    .and_then(|r| r.get(..width))
                    .ok_or_else(|| bad("short picture plane"))?;
                bytes[at..at + width].copy_from_slice(row);
                at += width;
            }
        }
        let mut packet = Packet::new(buffer, self.id, frame.time_base);
        packet.pts = frame.pts;
        packet.dts = frame.pts;
        packet.duration = frame.duration;
        packet.flags = PacketFlags::KEY;
        self.ready = Some(packet);
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(match self.ready.take() {
            Some(p) => RecvStatus::Ready(p),
            None if self.drained => RecvStatus::Eof,
            None => RecvStatus::NeedMore,
        })
    }
    fn flush(&mut self) {
        self.ready = None;
        self.drained = false;
    }
}

pub fn open(
    source: Box<dyn ByteSource>,
    size: (u32, u32),
    layout: PixelLayout,
    fps: Rational,
) -> Result<Box<dyn Demuxer>> {
    let geometry = Geometry::new(size.0, size.1, layout)?;
    if fps.num <= 0 || fps.den <= 0 {
        return Err(bad("invalid input frame rate"));
    }
    let tb = fps.invert();
    let mut video = VideoStreamParams::new(size.0, size.1, layout);
    video.avg_frame_rate = fps;
    video.bit_rate = rescale_q(
        geometry.size as i64 * 8,
        Rational::new(fps.num, fps.den),
        Rational::new(1, 1),
    );
    make_demux(source, video, geometry.size, tb)
}

#[cfg(feature = "video-ops")]
pub(crate) fn from_still(frame: VideoFrame, matrix: Option<[i32; 9]>) -> Result<Box<dyn Demuxer>> {
    let g = Geometry::new(frame.width, frame.height, frame.layout)?;
    let mut data = Vec::with_capacity(g.size);
    let planes = frame
        .planes()
        .ok_or_else(|| bad("missing presentation planes"))?;
    for (i, &(bytes, rows)) in g.planes.iter().enumerate() {
        let p = planes
            .get(i)
            .ok_or_else(|| bad("missing presentation plane"))?;
        for y in 0..rows {
            data.extend_from_slice(
                p.row(y)
                    .and_then(|r| r.get(..bytes))
                    .ok_or_else(|| bad("short presentation row"))?,
            );
        }
    }
    let mut video = VideoStreamParams::new(frame.width, frame.height, frame.layout);
    video.crop = frame.crop;
    video.display_matrix = matrix;
    video.color = frame.color;
    video.sar = frame.sar;
    video.avg_frame_rate = Rational::new(1, 1);
    make_demux(
        Box::new(MemorySource::new(data)),
        video,
        g.size,
        Rational::new(1, 1),
    )
}

fn make_demux(
    source: Box<dyn ByteSource>,
    video: VideoStreamParams,
    size: usize,
    tb: Rational,
) -> Result<Box<dyn Demuxer>> {
    let mut track = TrackDescriptor::new(
        TrackId(0),
        CodecId::Rawvideo,
        tb,
        StreamParams::Video(video),
    );
    track.start_time = Timestamp::new(0);
    let mut header = ContainerHeader::new("rawvideo");
    header.start_time = Timestamp::new(0);
    if let Some(n) = source.size_hint() {
        track.duration = (n / size as u64) as i64;
        track.packet_presence = Some(n != 0);
        header.duration = Some(rescale_q(track.duration, tb, TIME_BASE_Q));
    }
    header.tracks.push(track);
    Ok(Box::new(Demux {
        src: BufByteSource::new(source),
        header,
        size,
        tb,
        health: StreamHealth::new(),
    }))
}
struct Demux {
    src: BufByteSource,
    header: ContainerHeader,
    size: usize,
    tb: Rational,
    health: StreamHealth,
}
impl Demuxer for Demux {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if self.src.buffered_len().map_err(io)? == 0 {
            return Ok(RecvStatus::Eof);
        }
        let pos = self.src.tell();
        let mut data = Buffer::new(self.size);
        self.src
            .read_exact_bytes(data.try_data_mut().unwrap())
            .map_err(io)?;
        let mut p = Packet::new(data, TrackId(0), self.tb);
        p.pos = Some(pos);
        p.pts = Timestamp::new((pos / self.size as u64) as i64);
        p.dts = p.pts;
        p.duration = 1;
        p.flags = PacketFlags::KEY;
        Ok(RecvStatus::Ready(p))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.src.is_seekable() {
            return Err(Error::unsupported("rawvideo", "input is not seekable"));
        }
        let ts = target
            .timestamp
            .get()
            .ok_or_else(|| bad("missing seek time"))?;
        let n = rescale_q_rnd(
            ts,
            target.time_base,
            self.tb,
            if target.backward {
                Rounding::Down
            } else {
                Rounding::Up
            },
            false,
        )
        .max(0) as u64;
        self.src
            .seek_abs(
                n.checked_mul(self.size as u64)
                    .ok_or_else(|| bad("seek offset overflow"))?,
            )
            .map(|_| ())
            .map_err(io)
    }
    fn indexed_decode_seek(&self) -> bool {
        self.src.is_seekable()
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        if !self.src.is_seekable() {
            return Ok(false);
        }
        self.seek(SeekTarget {
            track: None,
            timestamp: Timestamp::new(movie_us),
            time_base: TIME_BASE_Q,
            backward: true,
        })?;
        Ok(true)
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
struct Mux {
    sink: Box<dyn ByteSink>,
    track: Option<(TrackId, usize)>,
}
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "rawvideo",
            long_name: "Raw video",
            extensions: &["yuv", "rgb", "cif", "qcif"],
            mime_types: &[],
            default_video: CodecId::Rawvideo,
            default_audio: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Mux { sink, track: None }))
    }
}
impl Muxer for Mux {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("requires exactly one video track"));
        };
        self.track = Some((t.id, Geometry::from_track(t)?.size));
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.track != Some((p.track_id, p.data.len())) {
            return Err(bad("invalid raw output packet"));
        }
        self.sink.write_all(p.data.data()).map_err(io)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(io)
    }
}
pub(super) fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(Factory));
    reg.register_decoder(Arc::new(Factory));
    reg.register_encoder(Arc::new(Factory));
    reg.register_muxer(Arc::new(Factory));
}
