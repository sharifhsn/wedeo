//! AIFF-C packet I/O. The aifc reader locates SSND without decoding its
//! samples; the codec graph gets the same packet bytes as libavformat.
mod caf;
mod caf_writer;
mod chan_reader;
mod writer;

use std::io::{self, Read, Seek, SeekFrom};
use std::sync::Arc;

use aifc::{AifcReader, SampleFormat as FileFormat};
use wedeo_core::*;

fn invalid(msg: &'static str) -> Error {
    Error::invalid_data("aifc", msg)
}
fn aiff_error(e: aifc::AifcError) -> Error {
    Error::invalid_data("aifc", format!("{e:?}"))
}
fn io_error(e: io::Error) -> Error {
    Error::io("aifc", &e)
}

struct Source(BufByteSource);
impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}
impl Seek for Source {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        ByteSource::seek(&mut self.0, pos)
    }
}

fn codec(info: &aifc::AifcReadInfo) -> Result<(CodecId, SampleFormat, u32)> {
    use CodecId as C;
    use FileFormat as F;
    use SampleFormat as S;
    let bits = info.comm_sample_size;
    Ok(match (info.comm_compression_type, info.sample_format) {
        (tag, _) if tag.eq_ignore_ascii_case(b"sowt") && bits == 24 => (C::PcmS24le, S::S32, 3),
        (tag, _) if tag.eq_ignore_ascii_case(b"sowt") && bits == 32 => (C::PcmS32le, S::S32, 4),
        (tag, _) if tag.eq_ignore_ascii_case(b"twos") && bits == 24 => (C::PcmS24be, S::S32, 3),
        (tag, _) if tag.eq_ignore_ascii_case(b"twos") && bits == 32 => (C::PcmS32be, S::S32, 4),
        (_, F::U8) => (C::PcmU8, S::U8, 1),
        (_, F::I8) => (C::PcmS8, S::U8, 1),
        (_, F::I16) => (C::PcmS16be, S::S16, 2),
        (_, F::I16LE) => (C::PcmS16le, S::S16, 2),
        (_, F::I24) => (C::PcmS24be, S::S32, 3),
        (_, F::I32) => (C::PcmS32be, S::S32, 4),
        (_, F::I32LE) => (C::PcmS32le, S::S32, 4),
        (_, F::F32) => (C::PcmF32be, S::F32, 4),
        (_, F::F64) => (C::PcmF64be, S::F64, 8),
        (_, F::CompressedAlaw) => (C::PcmAlaw, S::S16, 1),
        (_, F::CompressedUlaw) => (C::PcmMulaw, S::S16, 1),
        (_, F::CompressedIma4) => (C::AdpcmImaQt, S::S16, 34),
        _ => return Err(Error::unsupported("aifc", "unsupported sound encoding")),
    })
}

struct Reader {
    source: BufByteSource,
    header: ContainerHeader,
    start: u64,
    end: Option<u64>,
    priming: u32,
    remainder: u32,
    align: u32,
    frames: u32,
    packet_size: usize,
    health: StreamHealth,
}

impl Reader {
    fn open(
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        packet_report: bool,
    ) -> Result<Box<dyn Demuxer>> {
        let seekable = source.is_seekable();
        let mut source = Source(BufByteSource::new(source));
        let mut header = ContainerHeader::new("aiff");
        let (info, start, chan) = if seekable {
            let mut r = AifcReader::new(&mut source).map_err(aiff_error)?;
            let info = r.info();
            let start = r.get_mut().0.tell();
            let mut chan = Vec::new();
            let mut it = r.chunks().map_err(aiff_error)?;
            while let Some(item) = it.next() {
                let chunk = item.map_err(aiff_error)?;
                if &chunk.id == b"CHAN"
                    && (12..=12 + 20 * u32::from(info.channels as u16)).contains(&chunk.size)
                {
                    chan.resize(chunk.size as usize, 0);
                    it.read_data(&chunk, &mut chan).map_err(aiff_error)?;
                    continue;
                }
                if !packet_report
                    && info.sample_format != FileFormat::CompressedIma4
                    && legacy_pcm(info.comm_compression_type)
                {
                    continue;
                }
                let key = match &chunk.id {
                    b"NAME" => "title",
                    b"AUTH" => "author",
                    b"(c) " => "copyright",
                    b"ANNO" => "comment",
                    _ => continue,
                };
                if chunk.size > 1024 * 1024 {
                    return Err(invalid("text chunk too large"));
                }
                let mut data = vec![0; chunk.size as usize];
                it.read_data(&chunk, &mut data).map_err(aiff_error)?;
                header
                    .metadata
                    .set(key, String::from_utf8_lossy(&data).trim_end_matches('\0'));
            }
            r.into_inner().0.seek_abs(start).map_err(io_error)?;
            (info, start, chan)
        } else {
            let mut observed = chan_reader::ChanReader::new(&mut source);
            let r = AifcReader::new_single_pass(&mut observed).map_err(aiff_error)?;
            let info = r.info();
            (info, observed.source.0.tell(), observed.data)
        };
        let layout = wedeo_syntax::apple_channels::read(&chan, info.channels as u32);
        if seekable
            && !packet_report
            && info.sample_format != FileFormat::CompressedIma4
            && legacy_pcm(info.comm_compression_type)
        {
            source.0.seek_abs(0).map_err(io_error)?;
            let mut demux = crate::demuxer::SymphoniaDemuxer::open(Box::new(source.0), policy)?;
            demux.set_container_layout(layout);
            return Ok(Box::new(demux));
        }
        let rate = info.sample_rate.round();
        if !(1.0..=i32::MAX as f64).contains(&rate) {
            return Err(invalid("invalid sample rate"));
        }
        let rate = rate as u32;
        let channels = info.channels as u32;
        let (id, format, bytes) = codec(&info)?;
        let align = bytes * channels;
        let frames = if id == CodecId::AdpcmImaQt { 64 } else { 1 };
        let inferred = layout.is_none();
        let mut audio = AudioStreamParams::new(
            rate,
            format,
            layout.unwrap_or_else(|| ChannelLayout::default_for_count(channels)),
        );
        audio.channel_layout_is_guess = inferred;
        audio.frame_size = frames;
        audio.block_align = align;
        audio.bits_per_coded_sample = if frames == 64 { 4 } else { bytes * 8 };
        audio.bit_rate = i64::from(rate) * i64::from(align) * 8 / i64::from(frames);
        let tb = Rational::new(1, rate as i32);
        let mut track = TrackDescriptor::new(TrackId(0), id, tb, StreamParams::Audio(audio));
        track.nb_frames = Some(u64::from(info.comm_num_sample_frames));
        track.duration = i64::from(info.comm_num_sample_frames) * i64::from(frames);
        track.codec_tag = u32::from_be_bytes(info.comm_compression_type);
        header.duration = Some(rescale_q(track.duration, tb, TIME_BASE_Q));
        header.start_time = Timestamp::new(0);
        header.tracks.push(track);
        Ok(Box::new(Self {
            source: source.0,
            header,
            start,
            end: Some(start + u64::from(info.sample_byte_len)),
            priming: 0,
            remainder: 0,
            align,
            frames,
            packet_size: (if frames == 64 {
                align
            } else {
                (4096 / align).max(1) * align
            }) as usize,
            health: StreamHealth::new(),
        }))
    }
}
fn legacy_pcm(tag: [u8; 4]) -> bool {
    matches!(
        &tag,
        b"NONE"
            | b"none"
            | b"fl32"
            | b"fl64"
            | b"sowt"
            | b"SOWT"
            | b"twos"
            | b"TWOS"
            | b"ulaw"
            | b"ULAW"
            | b"alaw"
            | b"ALAW"
    )
}

impl Demuxer for Reader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let pos = self.source.tell();
        let mut count = self.end.map_or(self.packet_size, |end| {
            end.saturating_sub(pos).min(self.packet_size as u64) as usize
        });
        if count == 0 {
            return Ok(RecvStatus::Eof);
        }
        if !count.is_multiple_of(self.align as usize) {
            return Err(invalid("incomplete sound block"));
        }
        let mut buf = vec![0; count];
        if self.end.is_none() {
            let mut filled = 0;
            while filled < count {
                let n = self.source.read(&mut buf[filled..]).map_err(io_error)?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled == 0 {
                return Ok(RecvStatus::Eof);
            }
            if !filled.is_multiple_of(self.align as usize) {
                return Err(invalid("incomplete sound block"));
            }
            buf.truncate(filled);
            count = filled;
        } else {
            self.source.read_exact(&mut buf).map_err(io_error)?;
        }
        let mut pkt = Packet::new(
            Buffer::from_slice(&buf),
            TrackId(0),
            self.header.tracks[0].time_base,
        );
        pkt.pos = Some(pos);
        pkt.pts = Timestamp::new(
            ((pos - self.start) / u64::from(self.align) * u64::from(self.frames)) as i64
                - i64::from(self.priming),
        );
        pkt.dts = pkt.pts;
        pkt.duration = (count as i64 / i64::from(self.align)) * i64::from(self.frames);
        let skip_start = if pos == self.start { self.priming } else { 0 };
        let skip_end = if self.end == Some(self.source.tell()) {
            self.remainder
        } else {
            0
        };
        if skip_start != 0 || skip_end != 0 {
            pkt.side_data.push(SideData::SampleTrim {
                skip_start,
                skip_end,
            });
            pkt.duration -= i64::from(skip_end);
        }
        pkt.flags |= PacketFlags::KEY;
        Ok(RecvStatus::Ready(pkt))
    }
    fn indexed_decode_seek(&self) -> bool {
        true
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        let tb = self.header.tracks[0].time_base;
        let tick = rescale_q(movie_us, TIME_BASE_Q, tb).max(0);
        if self.source.is_seekable() {
            self.seek(SeekTarget {
                track: None,
                timestamp: Timestamp::new(tick),
                time_base: tb,
                backward: true,
            })?;
        } else {
            let offset =
                (tick as u64 / u64::from(self.frames)).saturating_mul(u64::from(self.align));
            let pos = self
                .start
                .saturating_add(offset)
                .min(self.end.unwrap_or(u64::MAX));
            let Some(ahead) = pos.checked_sub(self.source.tell()) else {
                return Ok(false);
            };
            self.source.skip(ahead).map_err(io_error)?;
        }
        Ok(true)
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.source.is_seekable() {
            return Err(Error::not_seekable("aifc", "stream is forward only"));
        }
        let tick = target
            .timestamp
            .get()
            .ok_or_else(|| invalid("missing seek timestamp"))?;
        let tick = if target.time_base.is_valid() {
            target
                .timestamp
                .rescale(
                    target.time_base,
                    self.header.tracks[0].time_base,
                    if target.backward {
                        Rounding::Down
                    } else {
                        Rounding::Up
                    },
                )
                .get()
                .unwrap_or(tick)
        } else {
            tick
        }
        .max(0) as u64;
        let frames = u64::from(self.frames);
        let block = if target.backward {
            tick / frames
        } else {
            tick.div_ceil(frames)
        };
        let offset = block
            .saturating_mul(u64::from(self.align))
            .min(self.end.unwrap_or(u64::MAX) - self.start);
        self.source
            .seek_abs(self.start + offset)
            .map_err(io_error)?;
        Ok(())
    }
}
struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "aifc",
            long_name: "Audio Interchange File Format (compressed)",
            extensions: &["aiff", "aif", "aifc"],
            mime_types: &["audio/aiff"],
        }
    }
    fn probe(&self, head: &[u8], _: Option<&str>) -> u8 {
        if !head.starts_with(b"FORM") || !matches!(head.get(8..12), Some(b"AIFF" | b"AIFC")) {
            return 0;
        }
        // Read the channel declaration even for legacy PCM. Seekable legacy
        // streams retain Symphonia's packet reader and container metadata.
        95
    }
    fn open_for_decode_seek(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        self.open_for_packet_copy_seek(source, policy)
    }
    fn open_for_packet_copy_seek(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        Reader::open(source, policy, true)
    }
    fn open_for_probe(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        Reader::open(source, policy, true)
    }
    fn open(&self, source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Reader::open(source, policy, false)
    }
}
pub(super) fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(Factory));
    reg.register_demuxer(Arc::new(caf::CafIma4));
    reg.register_muxer(Arc::new(Factory));
    reg.register_muxer(Arc::new(caf_writer::Factory));
}
