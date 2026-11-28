//! Layer III encoding and gapless file output. The container owns the Xing
//! index, as in FFmpeg libmp3lame.c and mp3enc.c. Matroska receives audio
//! access units with presentation timing and never a synthetic index packet.
mod decode;
mod rate;
pub(crate) use decode::Decode;
use rate::AverageRate;
use rusty_mp3::{
    encode::{
        Mp3Encode,
        lametag::{self, TagInfo, TagStats},
    },
    header::{FrameHeader, MpegVersion},
};
use std::{collections::VecDeque, io::SeekFrom};
use wedeo_core::*;

pub const RATES: [u32; 9] = [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];
const GRANULE: usize = 576;
const DELAY: usize = GRANULE + lametag::DECODER_DELAY;
const PRIMER: usize = GRANULE - lametag::ENCODER_DELAY;
const BANK_FRAMES: usize = 8;
fn bad(e: impl std::fmt::Display) -> Error {
    Error::invalid_data("mp3", e.to_string())
}

fn parse(b: &[u8]) -> Result<FrameHeader> {
    FrameHeader::parse(
        b.get(..4)
            .ok_or_else(|| bad("short MP3 header"))?
            .try_into()
            .unwrap(),
    )
    .map_err(bad)
}
fn default_kbps(rate: u32, ch: u32) -> u32 {
    match (rate, ch) {
        (8000, 1) => 8,
        (8000, _) => 24,
        (11025 | 12000, _) => 16 * ch,
        (16000, _) => 24 * ch,
        (22050 | 24000, _) => 32 * ch,
        (32000, _) => 48 * ch,
        _ => 64 * ch,
    }
}
pub fn configure(a: &mut AudioStreamParams, bitrate: i64) -> Result<()> {
    let ch = a.channel_layout.nb_channels;
    if !(1..=2).contains(&ch) || !RATES.contains(&a.sample_rate) {
        return Err(bad("expected an MPEG audio rate and one or two channels"));
    }
    let kbps = if bitrate == 0 {
        default_kbps(a.sample_rate, ch)
    } else {
        u32::try_from(bitrate / 1000).map_err(bad)?.max(1)
    };
    let h = rusty_mp3::encoder_header(a.sample_rate, ch as u16, kbps).map_err(bad)?;
    a.bit_rate = i64::from(h.bitrate_kbps) * 1000;
    a.initial_padding = DELAY as u32;
    a.frame_size = h.version.samples_per_frame() as u32;
    Ok(())
}
pub struct Config {
    copyright: bool,
    original: bool,
    abr: bool,
    quality: Option<f32>,
    reservoir: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            copyright: false,
            original: true,
            abr: false,
            quality: None,
            reservoir: true,
        }
    }
}
impl Config {
    pub fn from_options(opts: &[(String, String)]) -> Result<Self> {
        Self::from_stream_options(opts, 0, 0)
    }

    pub fn from_stream_options(
        opts: &[(String, String)],
        stream: usize,
        ordinal: usize,
    ) -> Result<Self> {
        let boolean = |key: &str, default| {
            let Some(v) = crate::audio_option(opts, &[key], stream, ordinal) else {
                return Ok(default);
            };
            match v.to_ascii_lowercase().as_str() {
                "false" | "n" | "no" | "disable" | "disabled" | "off" => Ok(false),
                "true" | "y" | "yes" | "enable" | "enabled" | "on" => Ok(true),
                _ => match v.parse::<i32>() {
                    Ok(0) => Ok(false),
                    Ok(1) => Ok(true),
                    _ => Err(bad(format!("invalid {key} switch"))),
                },
            }
        };
        let quality = crate::audio_option(opts, &["q", "qscale"], stream, ordinal)
            .map(|v| {
                let q = v.parse::<f32>().map_err(bad)?;
                if !(0.0..=9.999).contains(&q) {
                    return Err(bad("MP3 VBR quality must be between 0 and 9.999"));
                }
                Ok(rusty_mp3::vbr_quality_index(q))
            })
            .transpose()?;
        Ok(Self {
            quality,
            abr: boolean("abr", false)?,
            copyright: boolean("copyright", false)?,
            original: boolean("original", true)?,
            reservoir: boolean("reservoir", true)?,
        })
    }

    pub fn configure(&mut self, a: &mut AudioStreamParams, bitrate: i64) -> Result<()> {
        configure(a, bitrate)?;
        self.abr &= self.quality.is_none() && bitrate > 0;
        if self.abr {
            // An average may fall between two legal per-frame bitrate indices.
            a.bit_rate = bitrate;
        }
        Ok(())
    }
}
impl EncoderFactory for Config {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Mp3,
            name: "mp3",
            long_name: "MPEG Audio Layer III",
            media_type: MediaType::Audio,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let mut a = t
            .params
            .audio()
            .ok_or_else(|| bad("expected audio"))?
            .clone();
        if !matches!(pass, PassMode::Single) || a.format != SampleFormat::F32 {
            return Err(bad("expected single-pass float PCM"));
        }
        let br = a.bit_rate;
        configure(&mut a, br)?;
        let mut h = rusty_mp3::encoder_header(
            a.sample_rate,
            a.channel_layout.nb_channels as u16,
            (a.bit_rate / 1000) as u32,
        )
        .map_err(bad)?;
        h.copyright = self.copyright;
        h.original = self.original;
        let average =
            (self.abr && br > 0 && self.quality.is_none()).then(|| AverageRate::new(br, h.version));
        let bank = average.is_none()
            && self.reservoir
            && self.quality.is_none()
            && h.version == MpegVersion::V1
            && h.bitrate_kbps <= 256;
        let mut e = Stream {
            state: Mp3Encode::new(),
            planes: Vec::new(),
            tb: Rational::new(1, a.sample_rate as i32),
            head: h,
            bank,
            banked: 0,
            slot_remainder: 0,
            quality: self.quality,
            average,
            queue: VecDeque::new(),
            id: t.id,
            origin: Timestamp::NONE,
            input: 0,
            submitted: 0,
            coded: 0,
            done: false,
        };
        e.reset();
        Ok(Box::new(e))
    }
}
struct Stream {
    state: Mp3Encode,
    planes: Vec<Vec<f32>>,
    head: FrameHeader,
    tb: Rational,
    id: TrackId,
    bank: bool,
    banked: usize,
    slot_remainder: u32,
    quality: Option<f32>,
    average: Option<AverageRate>,
    queue: VecDeque<Packet>,
    origin: Timestamp,
    input: i64,
    submitted: i64,
    coded: i64,
    done: bool,
}
impl Stream {
    fn reset(&mut self) {
        self.state = Mp3Encode::new();
        self.planes = vec![vec![0.; PRIMER]; self.head.channel_mode.channels()];
        self.banked = 0;
        self.slot_remainder = self.frame_fraction();
        self.input = 0;
        self.submitted = 0;
        self.coded = 0;
        self.done = false;
        self.origin = Timestamp::NONE;
        if let Some(a) = &mut self.average {
            a.reset();
        }
        self.queue.clear();
    }
    fn packet(&mut self, data: &[u8]) -> Result<()> {
        let h = parse(data)?;
        if h.frame_size() != data.len() {
            return Err(bad("invalid encoded frame size"));
        }
        let spf = h.version.samples_per_frame() as i64;
        let mut p = Packet::new(Buffer::from_slice(data), self.id, self.tb);
        let coded_start = self.coded - DELAY as i64;
        p.duration = (self.input - coded_start).clamp(0, spf);
        // ff_af_queue_remove timestamps a fully discarded postroll packet
        // from the previous input block when the last removal spans both
        // a complete PCM block and the short tail.
        let start = if p.duration == 0 && self.input > spf {
            coded_start - self.input % spf
        } else {
            coded_start
        };
        p.pts = self.origin.checked_add(start).unwrap_or(Timestamp::NONE);
        p.dts = p.pts;
        p.flags |= PacketFlags::KEY;
        if p.duration < spf {
            p.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: (spf - p.duration) as u32,
            });
        }
        self.coded += spf;
        self.queue.push_back(p);
        Ok(())
    }
    fn release_bank(&mut self) -> Result<()> {
        let stream = self.state.finish_reservoir();
        let mut b = stream.as_slice();
        while !b.is_empty() {
            let n = parse(b)?.frame_size();
            let (packet, rest) = b
                .split_at_checked(n)
                .ok_or_else(|| bad("incomplete reservoir frame"))?;
            self.packet(packet)?;
            b = rest;
        }
        self.banked = 0;
        Ok(())
    }
    fn frame_fraction(&self) -> u32 {
        (self.head.version.samples_per_frame() as u32 / 8 * self.head.bitrate_kbps * 1000)
            % self.head.sample_rate
    }
    fn submit(&mut self) -> Result<()> {
        let spf = self.head.version.samples_per_frame();
        for p in &mut self.planes {
            p.resize(spf, 0.);
        }
        let budget = self
            .average
            .as_ref()
            .map(AverageRate::budget)
            .or(self.quality);
        if budget.is_none() {
            let fraction = self.frame_fraction();
            self.head.padding = self.slot_remainder < fraction;
            if self.head.padding {
                self.slot_remainder += self.head.sample_rate;
            }
            self.slot_remainder -= fraction;
        }
        if self.bank {
            self.state
                .encode_frame_reservoir(&self.head, &self.planes, 0.2);
            self.banked += 1;
            if self.banked == BANK_FRAMES {
                self.release_bank()?;
            }
        } else {
            let bytes = if let Some(kbps) = budget {
                rate::encode(&mut self.state, &self.head, &self.planes, kbps)?
            } else {
                self.state
                    .encode_frame(&self.head, &self.planes, None)
                    .map_err(bad)?
            };
            if let Some(a) = &mut self.average {
                a.observe(bytes.len(), self.head.sample_rate, spf);
            }
            self.packet(&bytes)?;
        }
        self.submitted += spf as i64;
        for p in &mut self.planes {
            p.clear();
        }
        Ok(())
    }
}
impl Encoder for Stream {
    fn gapless_for_input(&self, samples: u64) -> Option<AudioGapless> {
        AudioGapless::for_encode(
            samples,
            self.head.version.samples_per_frame() as u32,
            DELAY as u32,
            2 * GRANULE as u32,
        )
    }
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, u: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(u) = u else {
            if !self.done && self.input > 0 {
                // LAME flushes one granule of analysis delay and at least one
                // granule of end padding. Decoder delay counts toward the
                // playback trim, but does not determine the coded frame count.
                let end = self.input + 2 * GRANULE as i64;
                while self.submitted < end {
                    self.submit()?;
                }
                if self.banked != 0 {
                    self.release_bank()?;
                }
            }
            self.done = true;
            return Ok(SendStatus::Accepted);
        };
        let a = u.as_audio().ok_or_else(|| bad("expected PCM"))?;
        let ch = self.planes.len();
        let n = a.nb_samples as usize;
        if self.done
            || a.sample_rate != self.head.sample_rate
            || a.channel_layout.nb_channels as usize != ch
            || a.format != SampleFormat::F32
            || a.planes.len() != 1
        {
            return Err(bad("incompatible PCM block"));
        }
        let raw = a.planes[0]
            .data()
            .get(
                ..n.checked_mul(ch * 4)
                    .ok_or_else(|| bad("PCM size overflow"))?,
            )
            .ok_or_else(|| bad("short PCM block"))?;
        if self.input == 0 {
            self.origin = a.pts.rescale(a.time_base, self.tb, Rounding::NearInf);
        }
        let spf = self.head.version.samples_per_frame();
        for sample in raw.chunks_exact(4 * ch) {
            for (p, v) in self.planes.iter_mut().zip(sample.as_chunks::<4>().0) {
                let v = f32::from_ne_bytes(*v);
                p.push(if v.is_finite() {
                    v.clamp(
                        -rusty_mp3::MAX_INPUT_AMPLITUDE,
                        rusty_mp3::MAX_INPUT_AMPLITUDE,
                    )
                } else {
                    0.
                });
            }
            self.input += 1;
            if self.planes[0].len() == spf {
                self.submit()?;
            }
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.queue.pop_front() {
            RecvStatus::Ready(p)
        } else if self.done {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.reset();
    }
}

pub(crate) struct Format;
impl MuxerFactory for Format {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "mp3",
            long_name: "MPEG audio layer III",
            extensions: &["mp3"],
            mime_types: &["audio/mpeg"],
            default_audio: CodecId::Mp3,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        create_muxer(sink, &[])
    }
}
pub fn create_muxer(sink: Box<dyn ByteSink>, opts: &[(String, String)]) -> Result<Box<dyn Muxer>> {
    let mut version = 4;
    let mut xing = true;
    for (k, v) in opts {
        match k.as_str() {
            "write_xing" => {
                xing = match v.as_str() {
                    "0" | "off" | "false" => false,
                    "1" | "on" | "true" => true,
                    _ => return Err(bad("invalid write_xing")),
                }
            }
            "id3v2_version" => {
                version = v.parse().map_err(bad)?;
                if !matches!(version, 0 | 3 | 4) {
                    return Err(bad("invalid id3v2_version"));
                }
            }
            _ => {}
        }
    }
    Ok(Box::new(Writer {
        sink,
        version,
        xing,
        track: None,
        tag: None,
        skip: 0,
        tail: 0,
        tag_offset: 0,
        first_rate: 0,
        vbr: false,
    }))
}
struct Writer {
    version: u8,
    xing: bool,
    sink: Box<dyn ByteSink>,
    track: Option<TrackId>,
    tag: Option<(FrameHeader, TagStats)>,
    skip: u32,
    tail: u32,
    tag_offset: u64,
    first_rate: u32,
    vbr: bool,
}
fn io(e: std::io::Error) -> Error {
    Error::io("mp3", &e)
}
fn synchsafe(size: usize) -> Result<[u8; 4]> {
    if size > 0x0fff_ffff {
        return Err(bad("ID3 tag too large"));
    }
    Ok(std::array::from_fn(|i| {
        ((size >> (21 - 7 * i)) & 127) as u8
    }))
}
fn id3(global: &Metadata, track: &Metadata, version: u8) -> Result<Vec<u8>> {
    if version == 0 {
        return Ok(Vec::new());
    }
    let mut tags = global.clone();
    for (k, v) in track.iter() {
        tags.set(k, v);
    }
    let mut body = Vec::new();
    for (key, value) in tags.iter() {
        let id = match key.to_ascii_lowercase().as_str() {
            "title" => b"TIT2",
            "artist" => b"TPE1",
            "album_artist" => b"TPE2",
            "album" => b"TALB",
            "genre" => b"TCON",
            "track" => b"TRCK",
            "disc" => b"TPOS",
            "date" | "year" if version == 3 => b"TYER",
            "date" | "year" => b"TDRC",
            "encoder" => b"TSSE",
            "copyright" => b"TCOP",
            "composer" => b"TCOM",
            "language" => b"TLAN",
            "comment" => b"COMM",
            _ => b"TXXX",
        };
        let utf16 = version == 3 && (!value.is_ascii() || !key.is_ascii());
        let mut frame = vec![if version == 4 { 3 } else { u8::from(utf16) }];
        let append = |bytes: &mut Vec<u8>, s: &str| {
            if utf16 {
                bytes.extend_from_slice(&[0xff, 0xfe]);
                bytes.extend(s.encode_utf16().flat_map(u16::to_le_bytes));
            } else {
                bytes.extend_from_slice(s.as_bytes());
            }
        };
        if id == b"TXXX" {
            append(&mut frame, key);
            frame.extend_from_slice(if utf16 { &[0, 0] } else { &[0] });
        }
        if id == b"COMM" {
            frame.extend_from_slice(b"eng");
            append(&mut frame, "");
            frame.extend_from_slice(if utf16 { &[0, 0] } else { &[0] });
        }
        append(&mut frame, value);
        body.extend_from_slice(id);
        body.extend_from_slice(&if version == 4 {
            synchsafe(frame.len())?
        } else {
            u32::try_from(frame.len()).map_err(bad)?.to_be_bytes()
        });
        body.extend_from_slice(&[0; 2]);
        body.extend(frame);
    }
    if body.is_empty() {
        return Ok(body);
    }
    let mut tag = vec![b'I', b'D', b'3', version, 0, 0];
    tag.extend_from_slice(&synchsafe(body.len())?);
    tag.extend(body);
    Ok(tag)
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("one MP3 track required"));
        };
        if self.track.is_some() || t.codec_id != CodecId::Mp3 {
            return Err(bad("expected one MP3 track"));
        }
        let tags = id3(&h.metadata, &t.metadata, self.version)?;
        if !tags.is_empty() {
            self.sink.write_all(&tags).map_err(io)?;
        }
        self.track = Some(t.id);
        let audio = t.params.audio().ok_or_else(|| bad("expected audio"))?;
        self.skip = if let Some((_, edit)) = t.single_media_edit() {
            u32::try_from(rescale_q(
                edit.media_time.raw(),
                edit.time_base,
                Rational::new(1, audio.sample_rate as i32),
            ))
            .map_err(bad)?
        } else {
            audio.initial_padding
        };
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if Some(p.track_id) != self.track {
            return Err(bad("unknown output track"));
        }
        let data = p.data.data();
        let h = parse(data)?;
        if data.len() != h.frame_size() {
            return Err(bad("invalid MP3 access unit length"));
        }
        if self.first_rate == 0 {
            self.first_rate = h.bitrate_kbps;
            if self.xing && self.sink.is_seekable() {
                let header = lametag::tag_header(&h);
                self.tag_offset = self.sink.seek(SeekFrom::Current(0)).map_err(io)?;
                self.sink
                    .write_all(&vec![0; header.frame_size()])
                    .map_err(io)?;
                let stats = TagStats::new(header.frame_size());
                self.tag = Some((header, stats));
            }
        }
        self.vbr |= h.bitrate_kbps != self.first_rate;
        if let Some((_, stats)) = &mut self.tag {
            stats.add_frame(data);
        }
        let (start, end) = super::decoder::extract_sample_trim(p);
        if self.skip == 0 && start > 0 {
            self.skip = start as u32;
        }
        self.tail = if end > 0 {
            self.tail.saturating_add(end as u32)
        } else {
            0
        };
        self.sink.write_all(data).map_err(io)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        if let Some((h, stats)) = self.tag.take() {
            let info = TagInfo {
                vbr: self.vbr,
                delay: (self.skip as usize).saturating_sub(lametag::DECODER_DELAY),
                padding: self.tail as usize + lametag::DECODER_DELAY,
            };
            let mut tag = lametag::tag_frame(&h, &stats, &info);
            // A source without gapless metadata can carry audible PCM from
            // the very first coded sample. A LAME extension implies at least
            // 529 discarded samples, even when its encoder delay field is zero.
            if self.skip == 0 && self.tail == 0 {
                let extension = 4 + h.side_info_len() + 120;
                tag[extension..].fill(0);
            }
            self.sink
                .seek(SeekFrom::Start(self.tag_offset))
                .map_err(io)?;
            self.sink.write_all(&tag).map_err(io)?;
            self.sink.seek(SeekFrom::End(0)).map_err(io)?;
        }
        self.sink.flush().map_err(io)
    }
}

// An unindexed CBR file has no authoritative sample length. Symphonia can
// round its size estimate down by a full packet and use it as an EOS trim.
// Read every syncframe instead, keeping Symphonia's Xing/VBRI indexed reader.
impl super::raw_audio::FrameInfo for FrameHeader {
    const CODEC: CodecId = CodecId::Mp3;
    const CLOCK: Rational = Rational::new(1, 14112000);
    fn samples(&self) -> i64 {
        self.version.samples_per_frame() as i64
    }
    fn parse(data: &[u8]) -> Result<Self> {
        parse(data)
    }
    fn bytes(&self) -> usize {
        self.frame_size()
    }
    fn rate(&self) -> u32 {
        self.sample_rate
    }
    fn bitrate(&self) -> u32 {
        self.bitrate_kbps * 1000
    }
    fn params(&self) -> AudioStreamParams {
        let mut a = AudioStreamParams::new(
            self.sample_rate,
            SampleFormat::F32,
            ChannelLayout::default_for_count(self.channel_mode.channels() as u32),
        );
        a.frame_size = self.samples() as u32;
        a.bit_rate = i64::from(self.bitrate());
        a
    }
    fn same_signal(&self, other: &Self) -> bool {
        self.sample_rate == other.sample_rate
            && self.channel_mode.channels() == other.channel_mode.channels()
    }
}
pub(crate) struct Input {
    pub indexed: bool,
}
impl DemuxerFactory for Input {
    fn descriptor(&self) -> &DemuxerDescriptor {
        const RAW: DemuxerDescriptor = DemuxerDescriptor {
            name: "mp3_raw",
            long_name: "Raw MPEG Audio Layer III",
            extensions: &["mp3"],
            mime_types: &["audio/mpeg"],
        };
        const INDEXED: DemuxerDescriptor = DemuxerDescriptor {
            name: "mp3_indexed",
            long_name: "Indexed MPEG Audio Layer III",
            ..RAW
        };
        if self.indexed { &INDEXED } else { &RAW }
    }
    fn probe(&self, mut b: &[u8], _: Option<&str>) -> u8 {
        if let Some(n) = super::raw_audio::id3_body(b) {
            b = b.get(10 + n..).unwrap_or_default();
        }
        let Ok(h) = parse(b) else {
            return 0;
        };
        let Some(first) = b.get(..h.frame_size()) else {
            return 0;
        };
        let offset = 4 + h.side_info_len();
        let indexed = [offset, offset + 2, 36]
            .iter()
            .any(|&n| matches!(first.get(n..n + 4), Some(b"Xing" | b"Info" | b"VBRI")));
        if indexed != self.indexed {
            return 0;
        }
        if b.len() == first.len()
            || b.get(first.len()..)
                .is_some_and(|n| parse(n).is_ok() || n.starts_with(b"TAG"))
        {
            100
        } else {
            65
        }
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
        if self.indexed {
            super::demuxer::SymphoniaDemuxerFactory::open_report(source, policy, true)
        } else {
            self.open(source, policy)
        }
    }
    fn open_for_probe(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        if self.indexed {
            super::demuxer::SymphoniaDemuxerFactory::open_report(source, policy, false)
        } else {
            self.open(source, policy)
        }
    }
    fn open(&self, s: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        if self.indexed {
            return Ok(Box::new(super::demuxer::SymphoniaDemuxer::open(s, policy)?));
        }
        Ok(Box::new(super::raw_audio::Reader::<FrameHeader>::open(s)?))
    }
}

/// Symphonia locates the first audio byte after ID3/Xing/VBRI and supplies the
/// gapless metadata. Read Layer III frames at that cursor to expose file positions.
pub(crate) struct PacketReader {
    pending: Option<Packet>,
    sample_rate: u32,
    source: BufByteSource,
    start_offset: u64,
    header: ContainerHeader,
    health: StreamHealth,
    samples: i64,
    samples_to_keep: Option<(i64, i64)>,
    skip: u32,
}

struct ProbedStream(symphonia::core::io::MediaSourceStream, u64);
impl std::io::Read for ProbedStream {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        std::io::Read::read(&mut self.0, dst)
    }
}
impl ByteSource for ProbedStream {
    fn is_seekable(&self) -> bool {
        symphonia::core::io::MediaSource::is_seekable(&self.0)
    }
    fn size_hint(&self) -> Option<u64> {
        symphonia::core::io::MediaSource::byte_len(&self.0)?.checked_sub(self.1)
    }
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        use std::io::{ErrorKind, Seek};
        let physical = match from {
            SeekFrom::Start(n) => {
                SeekFrom::Start(n.checked_add(self.1).ok_or(ErrorKind::InvalidInput)?)
            }
            other => other,
        };
        self.0
            .seek(physical)?
            .checked_sub(self.1)
            .ok_or(ErrorKind::InvalidInput.into())
    }
}
/// mp3dec ignores the Xing frame count if a byte-size declaration describes
/// only an earlier part of the input. Its AVIO size is also unknown on stdin.
/// Inspect the bounded, already-buffered index frame without consuming audio.
fn xing_extent_usable(source: &mut symphonia::core::io::MediaSourceStream) -> Result<bool> {
    use symphonia::core::io::{MediaSource, ReadBytes, SeekBuffered};
    let end = source.pos();
    // The largest Layer III frame is 1441 bytes (including its padding byte).
    let n = source.read_buffer_len().min(1441);
    let start = source.seek_buffered(end.saturating_sub(n as u64));
    let mut index = vec![0; (end - start) as usize];
    std::io::Read::read_exact(source, &mut index).map_err(|e| Error::io("mp3/index", &e))?;
    for (i, raw) in index.windows(4).enumerate() {
        let Ok(h) = FrameHeader::parse(raw.try_into().unwrap()) else {
            continue;
        };
        if h.frame_size() != index.len() - i {
            continue;
        }
        for at in [i + 4 + h.side_info_len(), i + 6 + h.side_info_len()] {
            if !matches!(index.get(at..at + 4), Some(b"Xing" | b"Info")) {
                continue;
            }
            let Some(bits) = index.get(at + 4..at + 8) else {
                continue;
            };
            let flags = u32::from_be_bytes(bits.try_into().unwrap());
            if flags & 2 == 0 {
                return Ok(true);
            }
            let field = at + 8 + 4 * (flags & 1) as usize;
            let Some(bytes) = index.get(field..field + 4) else {
                continue;
            };
            let declared = u64::from(u32::from_be_bytes(bytes.try_into().unwrap()));
            if declared == 0 {
                return Ok(true);
            }
            let actual = source
                .byte_len()
                .map(|n| n.saturating_sub(start + i as u64 + 4));
            return Ok(actual.is_some_and(|n| n <= declared.saturating_add(declared / 16)));
        }
    }
    Ok(true)
}

impl PacketReader {
    pub(crate) fn new(
        mut source: symphonia::core::io::MediaSourceStream,
        mut header: ContainerHeader,
        copy_seek: bool,
    ) -> Result<Self> {
        header.format_name = "mp3";
        let track = &mut header.tracks[0];
        let audio = track
            .params
            .audio()
            .ok_or_else(|| bad("missing audio parameters"))?;
        let skip = audio.initial_padding;
        let sample_rate = audio.sample_rate;
        let usable = !copy_seek || xing_extent_usable(&mut source)?;
        let samples_to_keep = (usable && audio.trailing_padding > 0 && track.duration > 0)
            .then_some((
                track.duration + i64::from(skip),
                i64::from(audio.trailing_padding),
            ));
        let tb = Rational::new(1, 14_112_000);
        track.duration = rescale_q(track.duration, track.time_base, tb);
        track.start_time = Timestamp::new(rescale_q(i64::from(skip), track.time_base, tb));
        track.time_base = tb;
        header.duration = (track.duration > 0).then(|| rescale_q(track.duration, tb, TIME_BASE_Q));
        header.start_time = track.start_time.rescale(tb, TIME_BASE_Q, Rounding::NearInf);
        let start_offset = symphonia::core::io::ReadBytes::pos(&source);
        Ok(Self {
            start_offset,
            pending: None,
            sample_rate,
            source: BufByteSource::new(Box::new(ProbedStream(source, start_offset))),
            header,
            health: StreamHealth::new(),
            samples: 0,
            samples_to_keep,
            skip,
        })
    }
}

impl Demuxer for PacketReader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn seek(&mut self, _: SeekTarget) -> Result<()> {
        Err(Error::not_seekable("mp3/probe", "sequential packet reader"))
    }
    fn indexed_decode_seek(&self) -> bool {
        true
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        let tb = self.header.tracks[0].time_base;
        let target = rescale_q(movie_us, TIME_BASE_Q, tb);
        let cursor = self.pending.as_ref().map_or_else(
            || rescale_q(self.samples, Rational::new(1, self.sample_rate as i32), tb),
            |p| p.dts.raw(),
        );
        if self.samples != 0 && target < cursor {
            if !self.source.is_seekable() {
                return Ok(false);
            }
            self.source
                .seek_abs(0)
                .map_err(|e| Error::io("mp3/seek", &e))?;
            self.samples = 0;
            self.pending = None;
        }
        self.pending = super::raw_audio::copy_anchor(movie_us, || match self.read_packet()? {
            RecvStatus::Ready(p) => Ok(Some(p)),
            _ => Ok(None),
        })?;
        Ok(true)
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if let Some(p) = self.pending.take() {
            return Ok(RecvStatus::Ready(p));
        }
        let Some((frame, mut pkt)) =
            super::raw_audio::read_frame::<FrameHeader>(&mut self.source, None)?
        else {
            return Ok(RecvStatus::Eof);
        };
        pkt.pos = pkt.pos.and_then(|p| p.checked_add(self.start_offset));
        let spf = frame.version.samples_per_frame() as i64;
        let sample_tb = Rational::new(1, frame.sample_rate as i32);
        pkt.pts = Timestamp::new(rescale_q(self.samples, sample_tb, pkt.time_base));
        pkt.dts = pkt.pts;
        pkt.duration = rescale_q(spf, sample_tb, pkt.time_base);
        pkt.flags = PacketFlags::KEY;
        let skip_start = if self.samples == 0 { self.skip } else { 0 };
        self.samples += spf;
        let skip_end = self
            .samples_to_keep
            .filter(|(end, padding)| self.samples - spf < end.saturating_add(*padding))
            .map_or(0, |(end, _)| (self.samples - end).clamp(0, spf) as u32);
        if skip_start != 0 || skip_end != 0 {
            pkt.side_data.push(SideData::SampleTrim {
                skip_start,
                skip_end,
            });
        }
        Ok(RecvStatus::Ready(pkt))
    }
}
