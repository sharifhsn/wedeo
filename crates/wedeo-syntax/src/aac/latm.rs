//! LOAS frame boundaries and LATM configuration, using rusty_aac for access-unit extraction.
use super::{aot, discover_sbr, parse_audio_specific_config};
use crate::raw::{ElementaryFramer, FrameParams, FrameStep};
use rusty_aac::config::StreamConfig;
use rusty_aac::latm::{LOAS_HEADER_LEN, LatmReader, is_loas};
use wedeo_core::*;

fn invalid(reason: impl std::fmt::Display) -> Error {
    Error::invalid_data("aac/latm", reason.to_string())
}

fn core_config(data: &[u8]) -> Result<(StreamConfig, usize)> {
    let mut bits = rusty_aac::BitReader::new(data);
    let config = rusty_aac::config::parse_from_opts(&mut bits, 0, false).map_err(invalid)?;
    Ok((config, bits.position()))
}

fn transfer(src: &mut BitReader<'_>, dst: &mut BitWriter, mut count: usize) -> Result<()> {
    while count != 0 {
        let n = count.min(32) as u32;
        dst.write_bits(src.read_bits(n)?, n);
        count -= n as usize;
    }
    Ok(())
}

fn latm_value(br: &mut BitReader<'_>) -> Result<u32> {
    let bytes = br.read_bits(2)? + 1;
    br.read_bits(bytes * 8)
}

// Keep the signalled ASC for MP4/Matroska and the existing AAC decoder.
// The transport reader exposes the decoded configuration but not its bit string.
fn stream_asc(body: &[u8]) -> Result<Vec<u8>> {
    let mut bits = BitReader::new(body);
    bits.skip_bits(1)?; // useSameStreamMux
    let version = bits.read_bool()?;
    if version {
        if bits.read_bool()? {
            return Err(Error::unsupported("aac/latm", "reserved audioMuxVersionA"));
        }
        latm_value(&mut bits)?;
    }
    let synchronous = bits.read_bool()?;
    if !synchronous || bits.read_bits(6)? != 0 || bits.read_bits(4)? != 0 || bits.read_bits(3)? != 0
    {
        return Err(Error::unsupported(
            "aac/latm",
            "expected one synchronous program, layer and subframe",
        ));
    }
    let count = if version {
        latm_value(&mut bits)? as usize
    } else {
        // In version zero the ASC starts exactly 16 bits into AudioMuxElement.
        core_config(&body[2..])?.1
    };
    if count == 0 || count > bits.bits_left() {
        return Err(invalid("invalid ASC length"));
    }
    let mut out = BitWriter::with_capacity(count.div_ceil(8));
    transfer(&mut bits, &mut out, count)?;
    Ok(out.finish())
}

// FFmpeg's raw LOAS demuxer feeds its parser 1024-byte input packets. A
// later batch with a complete AU lets demux.c backfill initial durations.
// On shorter inputs ffprobe has no packet clocks. Keep playback immediate.
fn reported_clock(buf: &[u8], first: usize, eof: bool) -> Option<bool> {
    let boundary = first.div_ceil(1024) * 1024;
    let mut end = first;
    while let Some(head) = buf.get(end..end + LOAS_HEADER_LEN) {
        if !is_loas(head) {
            return Some(false);
        }
        end += LOAS_HEADER_LEN + usize::from(u16::from_be_bytes([head[1], head[2]]) & 0x1fff);
        if end > buf.len() {
            break;
        }
        if end > boundary {
            return Some(true);
        }
    }
    eof.then_some(false)
}

#[derive(Default)]
pub struct LoasFramer {
    reader: LatmReader,
    asc: Vec<u8>,
    payload: Vec<u8>,
    decoder_asc: std::sync::Arc<[u8]>,
    report: bool,
    clock_known: Option<bool>,
    pts: i64,
    next_pts: i64,
}

impl ElementaryFramer for LoasFramer {
    fn packet_index_span(&self, packet: &Packet) -> (i64, Rational) {
        super::elementary_packet_span(packet.duration, packet.time_base)
    }
    fn format_name(&self) -> &'static str {
        "loas"
    }
    fn codec_id(&self) -> CodecId {
        CodecId::Aac
    }
    fn initial_params(&self) -> StreamParams {
        StreamParams::Audio(AudioStreamParams::new(
            0,
            SampleFormat::F32Planar,
            ChannelLayout::unspec(0),
        ))
    }
    fn probe(head: &[u8]) -> u8 {
        if !is_loas(head) {
            return 0;
        }
        let mut pos = 0;
        let mut frames = 0;
        while let Some(b) = head.get(pos..) {
            if !is_loas(b) {
                break;
            }
            let len = usize::from(u16::from_be_bytes([b[1], b[2]]) & 0x1fff);
            if len == 0 {
                break;
            }
            frames += 1;
            pos += LOAS_HEADER_LEN + len;
        }
        match frames {
            0 => 0,
            1 if head.get(3).is_some_and(|b| b & 0x80 == 0) => 65,
            1 => 20,
            _ => 100,
        }
    }
    fn preserve_transport(&mut self) {
        self.report = true;
    }
    fn next_unit(&mut self, buf: &[u8], eof: bool) -> Result<FrameStep> {
        if !is_loas(buf) {
            let skip = buf
                .windows(3)
                .position(is_loas)
                .unwrap_or_else(|| buf.len().saturating_sub(2));
            return Ok(if skip == 0 {
                FrameStep::NeedMore
            } else {
                FrameStep::Skip(skip)
            });
        }
        let size = LOAS_HEADER_LEN + usize::from(u16::from_be_bytes([buf[1], buf[2]]) & 0x1fff);
        let Some(frame) = buf.get(..size) else {
            return if eof {
                Err(invalid("truncated LOAS frame"))
            } else {
                Ok(FrameStep::NeedMore)
            };
        };
        if self.report && self.clock_known.is_none() {
            self.clock_known = reported_clock(buf, size, eof);
            if self.clock_known.is_none() {
                return Ok(FrameStep::NeedMore);
            }
        }
        let body = &frame[3..];
        let first = self.asc.is_empty();
        if body.first().is_some_and(|b| b & 0x80 == 0) {
            let asc = stream_asc(body)?;
            if !first && self.asc != asc {
                return Err(Error::unsupported(
                    "aac/latm",
                    "AAC configuration changed within the stream",
                ));
            }
            self.asc = asc;
        }
        let parsed = self.reader.parse(frame).map_err(invalid)?;
        if parsed.au.is_empty() {
            return Err(invalid("empty AAC access unit"));
        }
        let duration = parsed.stream.frame_length as i64;
        let tb = Rational::new(1, parsed.stream.sample_rate as i32);
        let stream_params = if first {
            let config = parse_audio_specific_config(&self.asc)?;
            let mut params = AudioStreamParams::new(
                config.effective_sample_rate(),
                SampleFormat::F32Planar,
                config.output_layout(&self.asc)?,
            );
            params.frame_size =
                rescale_q(duration, tb, Rational::new(1, params.sample_rate as i32)) as u32;
            params.extradata = self.asc.clone();
            if config.object_type == aot::AAC_LC && config.sbr.is_none() {
                discover_sbr(&mut params, &parsed.au);
            }
            self.decoder_asc = params.extradata.as_slice().into();
            Some(StreamParams::Audio(params))
        } else {
            None
        };
        self.pts = self.next_pts;
        self.next_pts = self
            .next_pts
            .checked_add(duration)
            .ok_or_else(|| invalid("sample position overflow"))?;
        self.payload = parsed.au;
        Ok(FrameStep::Emit {
            range: 0..size,
            consume: size,
            is_key: true,
            params: Some(FrameParams {
                duration: Some(if self.clock_known == Some(false) {
                    0
                } else {
                    duration
                }),
                time_base: Some(tb),
                stream_params,
            }),
        })
    }
    fn packet(&self, wire: &[u8], _: std::ops::Range<usize>, tb: Rational) -> Packet {
        let mut pkt = Packet::new(Buffer::from_slice(&self.payload), TrackId(0), tb);
        pkt.side_data.push(SideData::OriginalLoasFrame {
            wire: Buffer::from_slice(wire),
            decoder_asc: self.decoder_asc.clone(),
        });
        if self.clock_known != Some(false) {
            pkt.pts = Timestamp::new(self.pts);
            pkt.dts = pkt.pts;
        }
        pkt
    }
    fn reset(&mut self) {
        *self = Self {
            report: self.report,
            ..Self::default()
        };
    }
}

pub struct LatmMuxerFactory;
impl MuxerFactory for LatmMuxerFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "latm",
            long_name: "AAC Low Overhead Audio Transport Multiplex",
            extensions: &["latm", "loas"],
            mime_types: &["audio/MP4A-LATM"],
            default_video: CodecId::None,
            default_audio: CodecId::Aac,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Self::with_interval(sink, 20)
    }
}

impl LatmMuxerFactory {
    pub fn with_interval(sink: Box<dyn ByteSink>, interval: u16) -> Result<Box<dyn Muxer>> {
        if interval == 0 {
            return Err(invalid("smc-interval must be between 1 and 65535"));
        }
        Ok(Box::new(Writer {
            sink,
            interval,
            id: None,
            counter: 0,
            config: None,
            transport: LatmReader::new(),
        }))
    }
}

struct Writer {
    sink: Box<dyn ByteSink>,
    id: Option<TrackId>,
    counter: u16,
    interval: u16,
    config: Option<WriteConfig>,
    transport: LatmReader,
}
struct WriteConfig {
    asc: Vec<u8>,
    bits: usize,
    core: StreamConfig,
    decoded: StreamConfig,
}
impl Writer {
    fn configure(&mut self, data: &[u8]) -> Result<()> {
        let (core, bits) = core_config(data)?;
        self.config = Some(WriteConfig {
            asc: data.to_vec(),
            bits,
            core,
            decoded: rusty_aac::config::parse(data).map_err(invalid)?,
        });
        self.transport = LatmReader::new();
        self.counter = 0;
        Ok(())
    }
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [track] = h.tracks.as_slice() else {
            return Err(invalid("one AAC track required"));
        };
        if self.id.is_some() || track.codec_id != CodecId::Aac {
            return Err(invalid("expected a single AAC track"));
        }
        let a = track
            .params
            .audio()
            .ok_or_else(|| invalid("expected audio parameters"))?;
        if !a.extradata.is_empty() {
            self.configure(&a.extradata)?;
        }
        self.id = Some(track.id);
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.id != Some(packet.track_id) {
            return Err(invalid("unexpected packet track"));
        }
        for sd in &packet.side_data {
            if let SideData::NewExtradata(asc) = sd {
                self.configure(asc.data())?;
            }
        }
        let data = packet.data.data();
        if data.is_empty() || data.len() > 8191 {
            return Err(invalid("invalid raw AAC payload size"));
        }
        let config = self.config.as_ref().ok_or_else(|| invalid("missing ASC"))?;
        if let Some((wire, decoder_asc)) = packet.side_data.iter().find_map(|sd| match sd {
            SideData::OriginalLoasFrame { wire, decoder_asc } => {
                Some((wire.data(), decoder_asc.as_ref()))
            }
            _ => None,
        }) {
            // A cut can begin on useSameStreamMux, or a caller can edit the AU.
            // Reuse transport only when it parses against the actual output state.
            if let Ok(original) = self.transport.parse(wire)
                && original.frame_length == wire.len()
                && original.au == data
                && (config.decoded == original.stream
                    || (decoder_asc == config.asc && config.core == original.stream))
            {
                self.counter = 0;
                return self.sink.write_all(wire).map_err(|e| Error::io("latm", &e));
            }
        }
        if !matches!(config.decoded.object_type, 1..=4) {
            return Err(Error::unsupported(
                "latm",
                "unsupported AAC object type for new LATM framing",
            ));
        }
        self.transport = LatmReader::new();
        let mut body = BitWriter::with_capacity(data.len() + 16);
        body.write_bit(self.counter != 0);
        if self.counter == 0 {
            body.write_bit(false); // audioMuxVersion
            body.write_bit(true); // allStreamsSameTimeFraming
            body.write_bits(0, 13); // one subframe, program and layer
            transfer(&mut BitReader::new(&config.asc), &mut body, config.bits)?;
            body.write_bits(0, 3); // variable-length payload
            body.write_bits(255, 8); // latmBufferFullness
            body.write_bits(0, 2); // no other data or configuration checksum
        }
        for _ in 0..data.len() / 255 {
            body.write_bits(255, 8);
        }
        body.write_bits((data.len() % 255) as u32, 8);
        // FFmpeg clears byte_align on a leading DSE now embedded off-byte.
        let first = if data[0] & 0xe1 == 0x81 {
            data[0] & !1
        } else {
            data[0]
        };
        body.write_bits(u32::from(first), 8);
        transfer(
            &mut BitReader::new(&data[1..]),
            &mut body,
            (data.len() - 1) * 8,
        )?;
        let bytes = body.finish();
        if bytes.len() > 8191 {
            return Err(invalid("LOAS frame exceeds 13-bit length"));
        }
        let size = bytes.len() as u16;
        self.sink
            .write_all(&[0x56, 0xe0 | (size >> 8) as u8, size as u8])
            .and_then(|()| self.sink.write_all(&bytes))
            .map_err(|e| Error::io("latm", &e))?;
        self.counter = (self.counter + 1) % self.interval;
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(|e| Error::io("latm", &e))
    }
}
