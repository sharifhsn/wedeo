//! Sun/NeXT AU containers for linear PCM and G.711 (libavformat/au.c).

use std::io::{self, BufRead, BufReader, Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::{
    AudioStreamParams, BufByteSource, Buffer, ByteSink, ByteSource, ChannelLayout, CodecId,
    ContainerHeader, Demuxer, DemuxerDescriptor, DemuxerFactory, Error, ErrorPolicy, HealthEvent,
    HealthIssue, Muxer, MuxerDescriptor, MuxerFactory, Packet, PacketFlags, Rational, RecvStatus,
    Registry, Result, SampleFormat, SeekTarget, StreamHealth, StreamParams, TIME_BASE_Q, Timestamp,
    TrackDescriptor, TrackId, rescale_q,
};

const TAGS: &[(u32, CodecId, u32, SampleFormat)] = &[
    (1, CodecId::PcmMulaw, 1, SampleFormat::S16),
    (2, CodecId::PcmS8, 1, SampleFormat::U8),
    (3, CodecId::PcmS16be, 2, SampleFormat::S16),
    (4, CodecId::PcmS24be, 3, SampleFormat::S32),
    (5, CodecId::PcmS32be, 4, SampleFormat::S32),
    (6, CodecId::PcmF32be, 4, SampleFormat::F32),
    (7, CodecId::PcmF64be, 8, SampleFormat::F64),
    (27, CodecId::PcmAlaw, 1, SampleFormat::S16),
];
const KEYS: [&str; 5] = ["Title", "Artist", "Album", "Track", "Genre"];
fn io_error(e: io::Error) -> Error {
    Error::io("au", &e)
}

fn alignment(channels: u32, rate: u32, width: u32) -> Result<u32> {
    if channels == 0
        || channels >= i32::MAX as u32 / (1024 * width)
        || rate == 0
        || rate > i32::MAX as u32
    {
        return Err(Error::invalid_data(
            "au",
            "invalid channel count or sample rate",
        ));
    }
    Ok(channels * width)
}

struct AuReader {
    source: BufByteSource,
    header: ContainerHeader,
    offset: u64,
    declared: Option<u64>,
    align: u32,
    packet_bytes: usize,
    health: StreamHealth,
    policy: ErrorPolicy,
    eof: bool,
}

impl AuReader {
    fn open(input: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Self> {
        let mut source = BufByteSource::new(input);
        if source.read_tag().map_err(io_error)? != *b".snd" {
            return Err(Error::invalid_data("au", "missing .snd header"));
        }
        let offset = u64::from(source.read_u32be().map_err(io_error)?);
        let size = source.read_u32be().map_err(io_error)?;
        if offset < 24 || offset > i32::MAX as u64 || (size > i32::MAX as u32 && size != u32::MAX) {
            return Err(Error::invalid_data(
                "au",
                "invalid AU header or data length",
            ));
        }
        let tag = source.read_u32be().map_err(io_error)?;
        let &(_, codec, width, format) = TAGS
            .iter()
            .find(|t| t.0 == tag)
            .ok_or_else(|| Error::unsupported("au", format!("unsupported encoding tag {tag}")))?;
        let rate = source.read_u32be().map_err(io_error)?;
        let channels = source.read_u32be().map_err(io_error)?;
        let align = alignment(channels, rate, width)?;
        let mut header = ContainerHeader::new("au");
        if offset > 24 {
            let mut annotation = BufReader::new(source.by_ref().take(offset - 24));
            let mut text = Vec::new();
            let n = annotation.read_until(0, &mut text).map_err(io_error)?;
            if n as u64 + io::copy(&mut annotation, &mut io::sink()).map_err(io_error)?
                != offset - 24
            {
                return Err(Error::invalid_data("au", "truncated AU annotation"));
            }
            for line in text.split_inclusive(|&c| c == 0 || c == b'\n') {
                if !matches!(line.last(), Some(0 | b'\n')) {
                    continue;
                }
                let Some(split) = line.iter().position(|&c| c == b'=') else {
                    continue;
                };
                if let Some(key) = KEYS
                    .iter()
                    .find(|k| line[..split].eq_ignore_ascii_case(k.as_bytes()))
                {
                    header.metadata.set(
                        key.to_ascii_lowercase(),
                        String::from_utf8_lossy(&line[split + 1..line.len() - 1]),
                    );
                }
            }
        }
        let declared = (size != u32::MAX).then_some(u64::from(size));
        let tb = Rational::new(1, rate as i32);
        let mut params =
            AudioStreamParams::new(rate, format, ChannelLayout::default_for_count(channels));
        params.channel_layout_is_guess = true;
        params.block_align = align;
        params.bits_per_coded_sample = 8 * width;
        params.bit_rate = i64::from(rate) * i64::from(align) * 8;
        let packet_bytes = super::pcm_packet_size(params.bit_rate as u64, align as usize);
        let mut track = TrackDescriptor::new(TrackId(0), codec, tb, StreamParams::Audio(params));
        track.codec_tag = tag;
        header.start_time = Timestamp::new(0);
        if let Some(bytes) = declared.or_else(|| source.size_hint()?.checked_sub(offset)) {
            track.duration = i64::try_from(bytes / u64::from(align)).unwrap_or(i64::MAX);
            header.duration = Some(rescale_q(track.duration, tb, TIME_BASE_Q));
        }
        header.tracks.push(track);
        Ok(Self {
            source,
            header,
            offset,
            declared,
            align,
            packet_bytes,
            health: StreamHealth::new(),
            policy,
            eof: false,
        })
    }
}

impl Demuxer for AuReader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if self.eof {
            return Ok(RecvStatus::Eof);
        }
        let pos = self.source.tell();
        let raw = super::read_payload(&mut self.source, self.packet_bytes).map_err(io_error)?;
        self.eof = raw.len() < self.packet_bytes;
        let n = raw.len() as u64;
        let frame = (pos - self.offset) / u64::from(self.align);
        let truncated = !n.is_multiple_of(u64::from(self.align))
            || (self.eof
                && self
                    .declared
                    .is_some_and(|bytes| self.source.tell() - self.offset < bytes));
        if truncated {
            self.health.record(HealthEvent {
                track: TrackId(0),
                pts: Timestamp::new(frame as i64),
                byte_offset: Some(pos),
                kind: HealthIssue::TruncatedPacket,
                detail: "truncated AU samples",
            });
            if self.policy == ErrorPolicy::Strict {
                return Err(Error::corrupt("au", "truncated AU samples"));
            }
        }
        if raw.is_empty() {
            return Ok(RecvStatus::Eof);
        }
        let mut pkt = Packet::new(
            Buffer::from_slice(&raw),
            TrackId(0),
            self.header.tracks[0].time_base,
        );
        pkt.pos = Some(pos);
        pkt.pts = Timestamp::new(frame as i64);
        pkt.dts = pkt.pts;
        pkt.duration = (n / u64::from(self.align)) as i64;
        pkt.flags |= PacketFlags::KEY;
        if truncated {
            pkt.flags |= PacketFlags::CORRUPT;
        }
        Ok(RecvStatus::Ready(pkt))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.source.is_seekable() {
            return Err(Error::not_seekable("au", "AU input is forward-only"));
        }
        let ts = target
            .timestamp
            .get()
            .ok_or_else(|| Error::invalid_argument("au", "missing seek timestamp"))?;
        let tb = self.header.tracks[0].time_base;
        let ticks = if target.time_base.is_valid() {
            target
                .timestamp
                .rescale(
                    target.time_base,
                    tb,
                    if target.backward {
                        wedeo_core::Rounding::Down
                    } else {
                        wedeo_core::Rounding::Up
                    },
                )
                .get()
                .unwrap_or(ts)
        } else {
            ts
        };
        let mut pos = (ticks.max(0) as u64)
            .checked_mul(u64::from(self.align))
            .and_then(|n| self.offset.checked_add(n))
            .ok_or_else(|| Error::invalid_argument("au", "seek exceeds byte offset range"))?;
        if let Some(size) = self.source.size_hint() {
            pos = pos.min(size.max(self.offset));
        }
        self.source.seek_abs(pos).map_err(io_error)?;
        self.eof = false;
        Ok(())
    }
}

struct AuWriter {
    sink: Box<dyn ByteSink>,
    header: Option<(u64, TrackId)>,
    size: u64,
}
impl Muxer for AuWriter {
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        if self.header.is_some() {
            return Err(Error::invalid_argument("au", "header already written"));
        }
        let [track] = header.tracks.as_slice() else {
            return Err(Error::invalid_argument("au", "AU requires one audio track"));
        };
        let params = track
            .params
            .audio()
            .ok_or_else(|| Error::invalid_argument("au", "expected audio"))?;
        let &(tag, _, width, _) = TAGS
            .iter()
            .find(|t| t.1 == track.codec_id)
            .ok_or_else(|| Error::unsupported("au", "unsupported AU codec"))?;
        let channels = params.channel_layout.nb_channels;
        alignment(channels, params.sample_rate, width)?;
        let mut annotation = Vec::new();
        for key in KEYS {
            if let Some(value) = header.metadata.get(key) {
                if !annotation.is_empty() {
                    annotation.push(b'\n');
                }
                annotation.extend(key.bytes());
                annotation.push(b'=');
                annotation.extend(value.bytes());
            }
        }
        let padded = annotation
            .len()
            .checked_add(8)
            .map(|n| n & !7)
            .filter(|&n| n <= i32::MAX as usize - 24)
            .ok_or_else(|| Error::invalid_argument("au", "annotation too long"))?;
        annotation.resize(padded, 0);
        let start = 24 + padded as u32;
        self.sink.write_all(b".snd").map_err(io_error)?;
        for value in [start, u32::MAX, tag, params.sample_rate, channels] {
            self.sink
                .write_all(&value.to_be_bytes())
                .map_err(io_error)?;
        }
        self.sink.write_all(&annotation).map_err(io_error)?;
        self.header = Some((u64::from(start), track.id));
        Ok(())
    }
    fn write_packet(&mut self, pkt: &Packet) -> Result<()> {
        let Some((_, track)) = self.header else {
            return Err(Error::invalid_argument("au", "write packet before header"));
        };
        if pkt.track_id != track {
            return Err(Error::invalid_argument(
                "au",
                "packet does not belong to the AU audio track",
            ));
        }
        self.sink.write_all(pkt.data.data()).map_err(io_error)?;
        self.size += pkt.len() as u64;
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        if let Some((start, _)) = self.header
            && self.sink.is_seekable()
            && start + self.size < i32::MAX as u64
        {
            self.sink.seek(SeekFrom::Start(8)).map_err(io_error)?;
            self.sink
                .write_all(&(self.size as u32).to_be_bytes())
                .map_err(io_error)?;
            self.sink
                .seek(SeekFrom::Start(start + self.size))
                .map_err(io_error)?;
        }
        self.sink.flush().map_err(io_error)
    }
}

struct AuFactory;
impl DemuxerFactory for AuFactory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "au",
            long_name: "Sun AU",
            extensions: &["au", "snd"],
            mime_types: &["audio/basic"],
        }
    }
    fn probe(&self, head: &[u8], _ext: Option<&str>) -> u8 {
        if head.len() >= 24 && head.starts_with(b".snd") {
            100
        } else {
            0
        }
    }
    fn open(&self, source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(AuReader::open(source, policy)?))
    }
}
impl MuxerFactory for AuFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "au",
            long_name: "Sun AU",
            extensions: &["au", "snd"],
            mime_types: &["audio/basic"],
            default_audio: CodecId::PcmS16be,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AuWriter {
            sink,
            header: None,
            size: 0,
        }))
    }
}
pub fn register_au(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(AuFactory));
    reg.register_muxer(Arc::new(AuFactory));
}
