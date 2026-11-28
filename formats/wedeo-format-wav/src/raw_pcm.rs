//! Headerless PCM transports and the PCM packet reader shared with AU.
use std::sync::Arc;
use wedeo_core::*;

pub(super) fn alignment(
    component: &'static str,
    channels: u32,
    rate: u32,
    width: u32,
) -> Result<u32> {
    if channels == 0
        || channels >= i32::MAX as u32 / (1024 * width)
        || rate == 0
        || rate > i32::MAX as u32
    {
        return Err(Error::invalid_data(
            component,
            "invalid channel count or sample rate",
        ));
    }
    Ok(channels * width)
}

pub(super) struct PcmReader {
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

impl PcmReader {
    pub(super) fn new(
        source: BufByteSource,
        mut header: ContainerHeader,
        mut track: TrackDescriptor,
        align: u32,
        declared: Option<u64>,
        policy: ErrorPolicy,
    ) -> Self {
        let tb = track.time_base;
        let packet_bytes =
            super::pcm_packet_size(tb.den as u64 * u64::from(align) * 8, align as usize);
        let offset = source.tell();
        header.start_time = Timestamp::new(0);
        let available = source.size_hint().map(|end| end.saturating_sub(offset));
        track.packet_presence = available.map(|n| n.min(declared.unwrap_or(u64::MAX)) > 0);
        if let Some(bytes) = declared.or(available) {
            let samples = bytes / u64::from(align);
            track.duration = i64::try_from(samples).unwrap_or(i64::MAX);
            if bytes.is_multiple_of(u64::from(align)) {
                track.audio_extent = Some(AudioExtent::Pcm(samples));
            }
            header.duration = Some(rescale_q(track.duration, tb, TIME_BASE_Q));
        }
        header.tracks.push(track);
        Self {
            source,
            header,
            offset,
            declared,
            align,
            packet_bytes,
            health: StreamHealth::new(),
            policy,
            eof: false,
        }
    }
}

impl PcmReader {
    fn seek_audio(&mut self, target: SeekTarget, forward: bool) -> Result<()> {
        if !self.source.is_seekable() && !forward {
            return Err(Error::not_seekable(
                self.header.format_name,
                "PCM input is forward-only",
            ));
        }
        let ts = target.timestamp.get().ok_or_else(|| {
            Error::invalid_argument(self.header.format_name, "missing seek timestamp")
        })?;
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
            .ok_or_else(|| {
                Error::invalid_argument(self.header.format_name, "seek exceeds byte offset range")
            })?;
        if let Some(size) = self.source.size_hint() {
            pos = pos.min(size.max(self.offset));
        }
        self.eof = !super::seek_audio_bytes(&mut self.source, pos, self.declared.is_none())
            .map_err(|e| Error::io(self.header.format_name, &e))?;
        Ok(())
    }
}

impl Demuxer for PcmReader {
    fn indexed_decode_seek(&self) -> bool {
        true
    }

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
        let raw = super::read_payload(&mut self.source, self.packet_bytes)
            .map_err(|e| Error::io(self.header.format_name, &e))?;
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
                detail: "truncated PCM samples",
            });
            if self.policy == ErrorPolicy::Strict {
                return Err(Error::corrupt(
                    self.header.format_name,
                    "truncated PCM samples",
                ));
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
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        let tb = self.header.tracks[0].time_base;
        self.seek_audio(
            SeekTarget {
                track: None,
                timestamp: Timestamp::new(wedeo_core::rescale_q(
                    movie_us,
                    wedeo_core::TIME_BASE_Q,
                    tb,
                )),
                time_base: tb,
                backward: true,
            },
            true,
        )?;
        Ok(true)
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        self.seek_audio(target, false)
    }
}

/// A forced input format supplies the information absent from headerless PCM.
#[derive(Clone, Copy, Debug)]
pub struct RawPcm {
    name: &'static str,
    codec: CodecId,
    extensions: &'static [&'static str],
}

const fn format(name: &'static str, codec: CodecId, extensions: &'static [&'static str]) -> RawPcm {
    RawPcm {
        name,
        codec,
        extensions,
    }
}

use CodecId::{
    PcmAlaw, PcmF32be, PcmF32le, PcmF64be, PcmF64le, PcmMulaw, PcmS8, PcmS16be, PcmS16le, PcmS24be,
    PcmS24le, PcmS32be, PcmS32le, PcmU8, PcmU16be, PcmU16le, PcmU24be, PcmU24le, PcmU32be,
    PcmU32le,
};
const FORMATS: &[RawPcm] = &[
    format("vidc", CodecId::PcmVidc, &[]),
    format("s8", PcmS8, &["sb"]),
    format("u8", PcmU8, &["ub"]),
    format("alaw", PcmAlaw, &["al"]),
    format("mulaw", PcmMulaw, &["ul"]),
    format(
        "s16le",
        PcmS16le,
        if cfg!(target_endian = "little") {
            &["sw"]
        } else {
            &[]
        },
    ),
    format(
        "s16be",
        PcmS16be,
        if cfg!(target_endian = "big") {
            &["sw"]
        } else {
            &[]
        },
    ),
    format(
        "u16le",
        PcmU16le,
        if cfg!(target_endian = "little") {
            &["uw"]
        } else {
            &[]
        },
    ),
    format(
        "u16be",
        PcmU16be,
        if cfg!(target_endian = "big") {
            &["uw"]
        } else {
            &[]
        },
    ),
    format("s24le", PcmS24le, &[]),
    format("s24be", PcmS24be, &[]),
    format("u24le", PcmU24le, &[]),
    format("u24be", PcmU24be, &[]),
    format("s32le", PcmS32le, &[]),
    format("s32be", PcmS32be, &[]),
    format("u32le", PcmU32le, &[]),
    format("u32be", PcmU32be, &[]),
    format("f32le", PcmF32le, &[]),
    format("f32be", PcmF32be, &[]),
    format("f64le", PcmF64le, &[]),
    format("f64be", PcmF64be, &[]),
    format("sln", PcmS16le, &["sln"]),
];

impl RawPcm {
    pub fn codec(self) -> CodecId {
        self.codec
    }
    pub fn named(name: &str) -> Option<Self> {
        FORMATS.iter().copied().find(|f| f.name == name)
    }
    pub fn extension(ext: &str) -> Option<Self> {
        FORMATS
            .iter()
            .copied()
            .find(|f| f.extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)))
    }
    pub fn open(
        self,
        input: Box<dyn ByteSource>,
        rate: Option<u32>,
        layout: ChannelLayout,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        let rate = rate.unwrap_or(if self.name == "sln" { 8000 } else { 44100 });
        let width = self.codec.pcm_coded_bytes().unwrap() as u32;
        let align = alignment(self.name, layout.nb_channels, rate, width)?;
        let mut params =
            AudioStreamParams::new(rate, self.codec.pcm_sample_format().unwrap(), layout);
        params.block_align = align;
        params.bits_per_coded_sample = 8 * width;
        params.bit_rate = i64::from(rate) * i64::from(align) * 8;
        let track = TrackDescriptor::new(
            TrackId(0),
            self.codec,
            Rational::new(1, rate as i32),
            StreamParams::Audio(params),
        );
        Ok(Box::new(PcmReader::new(
            BufByteSource::new(input),
            ContainerHeader::new(self.name),
            track,
            align,
            None,
            policy,
        )))
    }
}

struct Factory {
    format: RawPcm,
    input: DemuxerDescriptor,
    output: MuxerDescriptor,
}
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &self.input
    }
    fn probe(&self, _: &[u8], ext: Option<&str>) -> u8 {
        if ext.is_some_and(|x| {
            self.format
                .extensions
                .iter()
                .any(|e| e.eq_ignore_ascii_case(x))
        }) {
            1
        } else {
            0
        }
    }
    fn open(&self, input: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        self.format.open(input, None, ChannelLayout::mono(), policy)
    }
}
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &self.output
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer {
            format: self.format,
            track: None,
            sink,
        }))
    }
}

struct Writer {
    format: RawPcm,
    track: Option<TrackId>,
    sink: Box<dyn ByteSink>,
}
impl Muxer for Writer {
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        let [track] = header.tracks.as_slice() else {
            return Err(Error::invalid_argument(
                self.format.name,
                "expected one audio stream",
            ));
        };
        if self.track.is_some()
            || track.codec_id != self.format.codec
            || track.params.audio().is_none()
        {
            return Err(Error::invalid_argument(
                self.format.name,
                "expected a single matching PCM stream",
            ));
        }
        self.track = Some(track.id);
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.track != Some(packet.track_id) {
            return Err(Error::invalid_argument(
                self.format.name,
                "unexpected output track",
            ));
        }
        self.sink
            .write_all(packet.data.data())
            .map_err(|e| Error::io(self.format.name, &e))
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink
            .flush()
            .map_err(|e| Error::io(self.format.name, &e))
    }
}
pub fn register(reg: &mut Registry) {
    for &format in FORMATS {
        let input = DemuxerDescriptor {
            name: format.name,
            long_name: format.codec.name(),
            extensions: format.extensions,
            mime_types: &[],
        };
        let output = MuxerDescriptor {
            name: input.name,
            long_name: input.long_name,
            extensions: input.extensions,
            mime_types: &[],
            default_audio: format.codec,
            default_video: CodecId::None,
        };
        let factory = Arc::new(Factory {
            format,
            input,
            output,
        });
        reg.register_demuxer(factory.clone());
        if format.name != "sln" {
            reg.register_muxer(factory);
        }
    }
}
