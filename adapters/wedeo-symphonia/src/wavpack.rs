//! Native WavPack packets contain one complete channel group. OxideAV decodes
//! the group under a budget checked against its validated frame/channel shape.
mod encoder;
mod tags;

use oxideav_wavpack as wv;
use std::io::{self, Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::*;
use wedeo_syntax::wavpack::{HEADER, Header, Signal, codec_error, group_shape};

fn io_error(e: io::Error) -> Error {
    Error::io("wv", &e)
}
fn bad(msg: &'static str) -> Error {
    Error::invalid_data("wv", msg)
}
struct Group {
    bytes: Vec<u8>,
    head: Header,
    pos: u64,
}
fn read_group(src: &mut BufByteSource, audio_end: Option<u64>) -> Result<Option<Group>> {
    let mut bytes = Vec::new();
    let mut first = None;
    let pos = src.tell();
    let mut channels = 0u32;
    loop {
        if audio_end.is_some_and(|end| src.tell() >= end) {
            if first.is_some() {
                return Err(bad("incomplete channel group"));
            }
            return Ok(None);
        }
        let mut header = [0u8; HEADER];
        if src.read(&mut header[..1]).map_err(io_error)? == 0 {
            return if first.is_none() {
                Ok(None)
            } else {
                Err(bad("incomplete channel group"))
            };
        }
        src.read_exact(&mut header[1..4]).map_err(io_error)?;
        if first.is_none() && header.starts_with(b"TAG") {
            return Ok(None);
        }
        if first.is_none() && header.starts_with(b"APET") {
            src.read_exact(&mut header[4..8]).map_err(io_error)?;
            if &header[4..8] == b"AGEX" {
                return Ok(None);
            }
        }
        if &header[..4] != b"wvpk" {
            return Err(bad("invalid block boundary"));
        }
        src.read_exact(&mut header[4..]).map_err(io_error)?;
        let h = Header::parse(&header)?;
        let n = h.len - HEADER;
        if audio_end.is_some_and(|end| src.tell().saturating_add(n as u64) > end) {
            return Err(bad("incomplete block"));
        }
        if h.frames == 0 && first.is_none() {
            bytes.extend(header);
            bytes.resize(h.len, 0);
            src.read_exact(&mut bytes[HEADER..]).map_err(io_error)?;
            return Ok(Some(Group {
                head: h,
                pos,
                bytes,
            }));
        }
        if h.first() != first.is_none() || h.frames == 0 {
            return Err(bad("invalid channel group"));
        }
        let start = first.get_or_insert(h);
        if start.index != h.index || start.frames != h.frames || start.version != h.version {
            return Err(bad("inconsistent channel group"));
        }
        channels += h.channels();
        if channels > 255 {
            return Err(Error::unsupported("wv", "more than 255 channels"));
        }
        bytes.extend(header);
        let begin = bytes.len();
        bytes.resize(begin + n, 0);
        src.read_exact(&mut bytes[begin..]).map_err(io_error)?;
        if h.last() {
            return Ok(Some(Group {
                head: *start,
                pos,
                bytes,
            }));
        }
    }
}

struct WvReader {
    source: BufByteSource,
    header: ContainerHeader,
    end: Option<u64>,
    pending: Option<Group>,
    info: Signal,
    index: Vec<(u32, u64)>,
    health: StreamHealth,
    eof: bool,
}
impl WvReader {
    fn open(input: Box<dyn ByteSource>) -> Result<Self> {
        let mut source = BufByteSource::new(input);
        let group = loop {
            let g = read_group(&mut source, None)?.ok_or_else(|| bad("no WavPack audio blocks"))?;
            if g.head.frames != 0 {
                break g;
            }
        };
        let info = Signal::parse(&group.bytes)?;
        if group_shape(&group.bytes)?.1 != info.channels {
            return Err(bad("WavPack channel count disagrees with block group"));
        }
        let tb = Rational::new(1, info.rate as i32);
        let mut ap = AudioStreamParams::new(info.rate, info.format(), info.layout());
        ap.bits_per_coded_sample = u32::from(info.width) * 8;
        ap.extradata = info.version.to_le_bytes().to_vec();
        let mut t = TrackDescriptor::new(TrackId(0), CodecId::WavPack, tb, StreamParams::Audio(ap));
        let mut header = ContainerHeader::new("wv");
        header.start_time = Timestamp::new(0);
        if group.head.total != u32::MAX {
            t.duration = i64::from(group.head.total);
            header.duration = Some(rescale_q(t.duration, tb, TIME_BASE_Q));
        }
        header.tracks.push(t);
        let end = tags::read(&mut source, &mut header)?;
        let index = vec![(group.head.index, group.pos)];
        Ok(Self {
            source,
            header,
            end,
            index,
            pending: Some(group),
            info,
            health: StreamHealth::new(),
            eof: false,
        })
    }
    fn next(&mut self) -> Result<Option<Group>> {
        if let Some(g) = self.pending.take() {
            return Ok(Some(g));
        }
        if self.eof {
            return Ok(None);
        }
        let g = read_group(&mut self.source, self.end)?;
        if let Some(g) = &g {
            if g.head.frames != 0 {
                let (h, ch) = group_shape(&g.bytes)?;
                let (block, _) = wv::parse_block(&g.bytes).map_err(codec_error)?;
                if h.version != self.info.version
                    || ch != self.info.channels
                    || h.bytes_per_sample() != u32::from(self.info.width)
                    || block.is_float() != self.info.float
                    || block
                        .sample_rate()
                        .map_err(codec_error)?
                        .is_some_and(|r| r != self.info.rate)
                {
                    return Err(bad("WavPack stream parameters changed"));
                }
            }
            if self.source.is_seekable()
                && g.head.frames != 0
                && self.index.last().is_none_or(|&(i, _)| i < g.head.index)
            {
                self.index.push((g.head.index, g.pos));
            }
        } else {
            self.eof = true;
        }
        Ok(g)
    }
}
impl Demuxer for WvReader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let Some(g) = self.next()? else {
            return Ok(RecvStatus::Eof);
        };
        let mut p = Packet::new(
            Buffer::from_slice(&g.bytes),
            TrackId(0),
            self.header.tracks[0].time_base,
        );
        p.pos = Some(g.pos);
        p.pts = Timestamp::new(i64::from(g.head.index));
        p.dts = p.pts;
        p.duration = i64::from(g.head.frames);
        p.flags |= PacketFlags::KEY;
        Ok(RecvStatus::Ready(p))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.source.is_seekable() {
            return Err(Error::not_seekable("wv", "forward-only WavPack source"));
        }
        let t = target
            .timestamp
            .get()
            .ok_or_else(|| bad("seek without timestamp"))?;
        let t = if target.time_base.is_valid() {
            rescale_q(t, target.time_base, self.header.tracks[0].time_base)
        } else {
            t
        }
        .max(0);
        let i = self
            .index
            .partition_point(|&(idx, _)| i64::from(idx) <= t)
            .saturating_sub(1);
        self.source.seek_abs(self.index[i].1).map_err(io_error)?;
        self.pending = None;
        self.eof = false;
        while let Some(g) = self.next()? {
            let start = i64::from(g.head.index);
            if start >= t || (target.backward && start + i64::from(g.head.frames) > t) {
                self.pending = Some(g);
                break;
            }
        }
        Ok(())
    }
}

pub(crate) struct WvDecoder {
    ctx: CodecContext,
    pending: Option<Packet>,
    eos: bool,
    health: StreamHealth,
    rate: u32,
    layout: ChannelLayout,
}
impl WvDecoder {
    pub fn new(track: &TrackDescriptor, ctx: CodecContext) -> Result<Self> {
        let ap = track
            .params
            .audio()
            .ok_or_else(|| bad("WavPack requires an audio track"))?;
        Ok(Self {
            ctx,
            pending: None,
            eos: false,
            health: StreamHealth::new(),
            rate: ap.sample_rate,
            layout: ap.channel_layout.clone(),
        })
    }
    fn decode(&mut self, p: &Packet) -> Result<AudioBlock> {
        let data = p.data.data();
        let (h, ch) = group_shape(data)?;
        if h.flags >> 31 != 0 {
            return Err(Error::unsupported("wavpack", "DSD decoding is unavailable"));
        }
        let (first, _) = wv::parse_block(data).map_err(codec_error)?;
        let rate = first
            .sample_rate()
            .map_err(codec_error)?
            .unwrap_or(self.rate);
        if rate == 0 || rate > i32::MAX as u32 {
            return Err(bad("invalid decoded rate"));
        }
        let budget = u64::from(h.frames) * u64::from(ch);
        let (decoded, crc) =
            wv::decode_multichannel_stream_muted_bounded(data, budget).map_err(codec_error)?;
        if !crc {
            return Err(Error::corrupt("wavpack", "decoded block CRC mismatch"));
        }
        if decoded.channels != ch as usize || decoded.samples.len() as u64 != budget {
            return Err(bad("decoded shape disagrees with block headers"));
        }
        let width = first.header.flags.bytes_per_sample();
        let format = h.sample_format();
        if let Some(info) = first.channel_info().map_err(codec_error)? {
            if u32::from(info.count) != ch {
                return Err(bad("invalid coded channel count"));
            }
            if info.mask.count_ones() == ch {
                self.layout = ChannelLayout::from_wav_channel_mask(info.mask);
            }
        }
        let layout = if self.layout.nb_channels == ch {
            self.layout.clone()
        } else {
            ChannelLayout::default_for_count(ch)
        };
        let mut plane = self
            .ctx
            .pool
            .acquire_reused(decoded.samples.len() * format.bytes_per_sample());
        let bytes = plane
            .try_data_mut()
            .ok_or_else(|| Error::internal("wv", "output is not writable"))?;
        if format == SampleFormat::S16 {
            for (out, s) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(decoded.samples) {
                *out = ((s << (16 - 8 * width)) as i16).to_ne_bytes();
            }
        } else {
            for (out, s) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(decoded.samples) {
                *out = (s << (32 - 8 * width)).to_ne_bytes();
            }
        }
        let mut block = AudioBlock::new(vec![plane], h.frames, format, rate, layout);
        block.time_base = p.time_base;
        block.pts = p.pts;
        block.duration = rescale_q(
            i64::from(h.frames),
            Rational::new(1, rate as i32),
            p.time_base,
        );
        let (start, end) = crate::decoder::extract_sample_trim(p);
        if start != 0 || end != 0 {
            crate::decoder::trim_audio_block(&mut block, start, end);
            block.duration = rescale_q(
                i64::from(block.nb_samples),
                Rational::new(1, rate as i32),
                p.time_base,
            );
        }
        crate::decoder::propagate_non_trim_side_data(p, &mut block);
        Ok(block)
    }
}
impl Decoder for WvDecoder {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.pending.is_some() {
            return Ok(SendStatus::Full);
        }
        if let Some(p) = p {
            self.pending = Some(p.clone());
        } else {
            self.eos = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(p) = self.pending.take() {
            if Header::parse(p.data.data()).is_ok_and(|h| h.frames == 0 && h.len == p.len()) {
                return Ok(if self.eos {
                    RecvStatus::Eof
                } else {
                    RecvStatus::NeedMore
                });
            }
            match self.decode(&p) {
                Ok(b) if b.nb_samples > 0 => return Ok(RecvStatus::Ready(MediaUnit::Audio(b))),
                Ok(_) => {}
                Err(e) => {
                    self.health.record(HealthEvent {
                        track: p.track_id,
                        pts: p.pts,
                        byte_offset: p.pos,
                        kind: HealthIssue::CorruptSyntax,
                        detail: "WavPack block decode failed",
                    });
                    if self.ctx.error_policy == ErrorPolicy::Strict
                        || e.kind == ErrorKind::Unsupported
                    {
                        return Err(e);
                    }
                }
            }
        }
        Ok(if self.eos {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.eos = false;
        self.pending = None;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}

struct WvWriter {
    sink: Box<dyn ByteSink>,
    tags: Option<Vec<u8>>,
    frames: u64,
}
impl Muxer for WvWriter {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        if h.tracks.len() != 1 || h.tracks[0].codec_id != CodecId::WavPack {
            return Err(Error::unsupported("wv", "expected one WavPack track"));
        }
        if self.tags.is_some() {
            return Err(bad("duplicate WavPack header"));
        }
        self.tags = Some(tags::encode(h)?);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.tags.is_none() {
            return Err(bad("write before header"));
        }
        let mut raw = p.data.data();
        let h = Header::parse(raw)?;
        if h.frames == 0 && h.len == raw.len() {
            self.sink.write_all(raw).map_err(io_error)?;
            return Ok(());
        }
        group_shape(raw)?;
        while !raw.is_empty() {
            let b = Header::parse(raw)?;
            let (member, tail) = raw.split_at(b.len);
            let index = u32::try_from(self.frames)
                .map_err(|_| Error::unsupported("wv", "sample index exceeds 32 bits"))?;
            // Matroska omits file coordinates. A cut can also start at a
            // nonzero source index. Keep each member on the output timeline.
            let first = self.frames == 0 && b.first();
            let total = if first && (!self.sink.is_seekable() || h.total == 0) {
                u32::MAX
            } else {
                b.total
            };
            if b.index != index || b.total != total {
                self.sink
                    .write_all(&member[..12])
                    .and_then(|_| self.sink.write_all(&total.to_le_bytes()))
                    .and_then(|_| self.sink.write_all(&index.to_le_bytes()))
                    .and_then(|_| self.sink.write_all(&member[20..]))
                    .map_err(io_error)?;
            } else {
                self.sink.write_all(member).map_err(io_error)?;
            }
            raw = tail;
        }
        self.frames += u64::from(h.frames);
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        if let Some(tags) = self.tags {
            if self.frames > 0 && self.frames < u64::from(u32::MAX) && self.sink.is_seekable() {
                let end = self.sink.seek(SeekFrom::Current(0)).map_err(io_error)?;
                self.sink.seek(SeekFrom::Start(12)).map_err(io_error)?;
                self.sink
                    .write_all(&(self.frames as u32).to_le_bytes())
                    .map_err(io_error)?;
                self.sink.seek(SeekFrom::Start(end)).map_err(io_error)?;
            }
            self.sink.write_all(&tags).map_err(io_error)?;
        }
        self.sink.flush().map_err(io_error)
    }
}

struct WvFactory;
impl DemuxerFactory for WvFactory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "wv",
            long_name: "WavPack",
            extensions: &["wv"],
            mime_types: &["audio/x-wavpack"],
        }
    }
    fn probe(&self, head: &[u8], _: Option<&str>) -> u8 {
        if Header::parse(head).is_ok() { 100 } else { 0 }
    }
    fn open(&self, source: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(WvReader::open(source)?))
    }
}
impl MuxerFactory for WvFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "wv",
            long_name: "raw WavPack",
            extensions: &["wv"],
            mime_types: &["audio/x-wavpack"],
            default_audio: CodecId::WavPack,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(WvWriter {
            sink,
            tags: None,
            frames: 0,
        }))
    }
}
pub(crate) fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(WvFactory));
    reg.register_muxer(Arc::new(WvFactory));
    reg.register_encoder(Arc::new(encoder::Factory));
}
