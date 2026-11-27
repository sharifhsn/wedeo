//! MPEG Audio Layer II. OxideAV supplies the filterbank, scalefactors, quantizers
//! and bitstream tables. The allocator and fractional padding follow FFmpeg's
//! mpegaudioenc.c and mpegaudiotab.h (Fabrice Bellard, LGPL-2.1-or-later).
use oxideav_core::bits::BitWriter;
use oxideav_mp2 as mp;
use std::collections::VecDeque;
use wedeo_core::*;

pub const RATES: [u32; 6] = [44100, 48000, 32000, 22050, 24000, 16000];
const SAMPLES: usize = mp::PCM_SAMPLES_PER_CHANNEL;
const DELAY: i64 = 481;
const MASK_DB10: [i16; 32] = [
    300, 170, 160, 100, 30, 120, 80, 25, 50, 50, 60, 60, 50, 60, 100, 60, -40, -100, -210, -300,
    -420, -550, -680, -750, -750, -750, -750, -750, -910, -1070, -1100, -1080,
];

fn bad(e: impl std::fmt::Display) -> Error {
    Error::invalid_data("mp2", e.to_string())
}

fn header(a: &AudioStreamParams) -> Result<(mp::FrameHeader, [u8; 4])> {
    let ch = a.channel_layout.nb_channels;
    if !(1..=2).contains(&ch) || !RATES.contains(&a.sample_rate) {
        return Err(bad(
            "expected a Layer II sampling rate and one or two channels",
        ));
    }
    let lsf = a.sample_rate < 32000;
    let rate = u32::try_from(a.bit_rate).map_err(bad)?;
    let (br, sr) = if lsf {
        (
            mp::encode_bitrate_lsf(rate),
            mp::encode_sampling_frequency_lsf(a.sample_rate),
        )
    } else {
        (
            mp::encode_bitrate(rate),
            mp::encode_sampling_frequency(a.sample_rate),
        )
    };
    let h = mp::FrameHeader {
        lsf,
        protection_bit: true,
        bit_rate: rate,
        sample_rate: a.sample_rate,
        padding: false,
        private_bit: false,
        mode: if ch == 1 {
            mp::Mode::SingleChannel
        } else {
            mp::Mode::Stereo
        },
        mode_extension: mp::ModeExtension::Bound4,
        copyright: false,
        original: true,
        emphasis: mp::Emphasis::None,
    };
    // FFmpeg accepts every indexed bitrate for either channel mode, including
    // MPEG-1's nonrecommended combinations (e.g. its default 384 kb/s mono).
    let bits = [
        255,
        if lsf { 0xf5 } else { 0xfd },
        br.map_err(bad)? << 4 | sr.map_err(bad)? << 2,
        if ch == 1 { 0xc4 } else { 4 },
    ];
    Ok((h, bits))
}

pub fn configure(a: &mut AudioStreamParams, bitrate: i64) -> Result<()> {
    a.bit_rate = if bitrate == 0 {
        if a.sample_rate < 32000 {
            160000
        } else {
            384000
        }
    } else {
        if bitrate < 1000 {
            return Err(bad("invalid MP2 bitrate"));
        }
        bitrate / 1000 * 1000
    };
    header(a)?;
    a.frame_size = SAMPLES as u32;
    a.initial_padding = DELAY as u32;
    Ok(())
}
pub(crate) struct Factory;
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Mp2,
            name: "mp2",
            long_name: "MPEG Audio Layer II",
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
        if !matches!(pass, PassMode::Single) || a.format != SampleFormat::S16 {
            return Err(bad("expected single-pass S16"));
        }
        let bitrate = a.bit_rate;
        configure(&mut a, bitrate)?;
        let (head, bits) = header(&a)?;
        let ch = head.channels();
        let bytes = 144.0 * head.bit_rate as f64 / head.sample_rate as f64;
        Ok(Box::new(Stream {
            head,
            bits,
            filters: (0..ch).map(|_| mp::AnalysisFilterbank::new()).collect(),
            samples: Vec::with_capacity(SAMPLES * ch),
            frac: 0,
            increment: ((bytes as f32).fract() * 65536.) as u32,
            id: t.id,
            tb: Rational::new(1, a.sample_rate as i32),
            start: Timestamp::NONE,
            queue: VecDeque::new(),
            done: false,
        }))
    }
}
struct Stream {
    head: mp::FrameHeader,
    bits: [u8; 4],
    filters: Vec<mp::AnalysisFilterbank>,
    samples: Vec<i16>,
    frac: u32,
    increment: u32,
    id: TrackId,
    tb: Rational,
    start: Timestamp,
    queue: VecDeque<Packet>,
    done: bool,
}
type Bands = [[f64; 36]; 32];

fn allocate(h: &mp::FrameHeader, bands: &[Bands]) -> Result<mp::AudioData> {
    let table = mp::select_table(h).ok_or_else(|| bad("missing allocation table"))?;
    let limit = table.sblimit();
    let mut audio = mp::AudioData {
        table,
        sblimit: limit,
        bound: limit,
        channels: h.channels(),
        nb_steps: [[0; 32]; 2],
        scfsi: [[mp::Scfsi::ThreePerGranule; 32]; 2],
        scalefactor: [[[0; 3]; 32]; 2],
    };
    let mut spare = (h.frame_size_bytes() * 8) as u32 - 32;
    let mut scores = [MASK_DB10; 2];
    let mut indices = [[0u32; 32]; 2];
    for (ch, channel) in bands.iter().enumerate() {
        let scales = mp::compute_scalefactors(channel, limit);
        for sb in 0..limit {
            spare -= table.nbal(sb);
            let select = mp::select_scfsi([scales[0][sb], scales[1][sb], scales[2][sb]]);
            audio.scfsi[ch][sb] = select.scfsi;
            audio.scalefactor[ch][sb] = select.used;
        }
    }
    // Advance the most audible band by one quantizer class. Charge actual
    // scalefactors on first allocation; shared scalefactors free bits for PCM.
    loop {
        let mut best = None;
        let mut max = i16::MIN;
        for (ch, row) in scores[..bands.len()].iter().enumerate() {
            for (sb, &score) in row[..limit].iter().enumerate() {
                if score > max {
                    max = score;
                    best = Some((ch, sb));
                }
            }
        }
        let Some((ch, sb)) = best else { break };
        let old = audio.nb_steps[ch][sb];
        let next = indices[ch][sb] + 1;
        scores[ch][sb] = i16::MIN;
        let Some(steps) = table.nb_steps(sb, next) else {
            continue;
        };
        let mut cost = mp::sample_bits_for(steps) - mp::sample_bits_for(old);
        if old == 0 {
            cost += 2 + 6 * audio.scfsi[ch][sb].parts_on_wire() as u32;
        }
        if cost <= spare {
            spare -= cost;
            audio.nb_steps[ch][sb] = steps;
            indices[ch][sb] = next;
            scores[ch][sb] = MASK_DB10[sb]
                - (mp::snr_db(steps).ok_or_else(|| bad("invalid quantizer"))? * 10.).round() as i16;
        }
    }
    Ok(audio)
}
impl Stream {
    fn finish(&mut self) -> Result<()> {
        let ch = self.head.channels();
        let used = self.samples.len() / ch;
        self.samples.resize(SAMPLES * ch, 0);
        let mut bands = vec![[[0.; 36]; 32]; ch];
        for (time, block) in self.samples.chunks_exact(32 * ch).enumerate() {
            for (index, filter) in self.filters.iter_mut().enumerate() {
                let input = std::array::from_fn(|i| f64::from(block[i * ch + index]) / 32768.);
                let mut out = [0.; 32];
                filter.push_audio(&input, &mut out);
                for (band, &v) in bands[index].iter_mut().zip(&out) {
                    band[time] = v;
                }
            }
        }
        self.frac += self.increment;
        self.head.padding = self.frac >= 65536;
        self.frac %= 65536;
        let size = self.head.frame_size_bytes();
        let mut bits = self.bits;
        bits[2] |= u8::from(self.head.padding) << 1;
        let mut writer = BitWriter::with_capacity(size);
        writer.write_bytes(&bits);
        let audio = allocate(&self.head, &bands)?;
        mp::write_audio_data(&self.head, &audio, &mut writer).map_err(bad)?;
        for group in 0..12 {
            for sb in 0..audio.sblimit {
                for (index, channel) in bands.iter().enumerate() {
                    let steps = audio.nb_steps[index][sb];
                    if steps != 0 {
                        let class = mp::class_of_quantization(steps)
                            .ok_or_else(|| bad("invalid quantizer"))?;
                        let values = std::array::from_fn(|i| channel[sb][3 * group + i]);
                        mp::write_triplet_scaled(
                            &class,
                            audio.scalefactor[index][sb][group / 4],
                            &values,
                            &mut writer,
                        )
                        .map_err(bad)?;
                    }
                }
            }
        }
        let mut bytes = writer.into_bytes();
        if bytes.len() > size {
            return Err(bad("Layer II frame exceeded its bit budget"));
        }
        bytes.resize(size, 0);
        let mut p = Packet::new(Buffer::from_slice(&bytes), self.id, self.tb);
        p.pts = self.start.checked_add(-DELAY).unwrap_or(Timestamp::NONE);
        p.dts = p.pts;
        // Match the encoder drain in libavcodec/encode.c. Only the unused
        // part after accounting for the 481-sample filter delay is discardable.
        p.duration = (used as i64 + DELAY).min(SAMPLES as i64);
        if p.duration < SAMPLES as i64 {
            p.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: (SAMPLES as i64 - p.duration) as u32,
            });
        }
        p.flags |= PacketFlags::KEY;
        self.queue.push_back(p);
        self.samples.clear();
        Ok(())
    }
}
impl Encoder for Stream {
    fn gapless_for_input(&self, samples: u64) -> Option<AudioGapless> {
        AudioGapless::for_encode(samples, SAMPLES as u32, DELAY as u32, 0)
    }
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(u) = unit else {
            if !self.samples.is_empty() {
                self.finish()?;
            }
            self.done = true;
            return Ok(SendStatus::Accepted);
        };
        let a = u
            .as_audio()
            .ok_or_else(|| Error::invalid_argument("mp2", "expected PCM"))?;
        if self.done
            || a.format != SampleFormat::S16
            || a.sample_rate != self.tb.den as u32
            || a.channel_layout.nb_channels as usize != self.head.channels()
            || a.planes.len() != 1
        {
            return Err(Error::invalid_argument("mp2", "incompatible PCM block"));
        }
        let stride = self.head.channels() * 2;
        let n = (a.nb_samples as usize)
            .checked_mul(stride)
            .ok_or_else(|| Error::invalid_data("mp2", "PCM size overflow"))?;
        let mut raw = a.planes[0]
            .data()
            .get(..n)
            .ok_or_else(|| Error::invalid_data("mp2", "short PCM block"))?;
        let pts = a.pts.rescale(a.time_base, self.tb, Rounding::NearInf);
        while !raw.is_empty() {
            if self.samples.is_empty() {
                self.start = pts
                    .checked_add(((n - raw.len()) / stride) as i64)
                    .unwrap_or(Timestamp::NONE);
            }
            let left = SAMPLES * self.head.channels() - self.samples.len();
            let (chunk, rest) = raw.split_at(raw.len().min(left * 2));
            raw = rest;
            self.samples.extend(
                chunk
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| i16::from_ne_bytes(*v)),
            );
            if self.samples.len() == SAMPLES * self.head.channels() {
                self.finish()?;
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
        self.done = false;
        self.queue.clear();
        self.samples.clear();
        self.frac = 0;
        self.filters
            .iter_mut()
            .for_each(mp::AnalysisFilterbank::reset);
    }
}
struct Writer(Box<dyn ByteSink>, Option<TrackId>);
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "mp2",
            long_name: "MPEG Audio Layer II elementary stream",
            extensions: &["mp2", "m2a", "mpa"],
            mime_types: &["audio/mpeg"],
            default_audio: CodecId::Mp2,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer(sink, None)))
    }
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("one audio track required"));
        };
        if self.1.is_some() || t.codec_id != CodecId::Mp2 {
            return Err(bad("expected one MP2 track"));
        }
        self.1 = Some(t.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let header = mp::FrameHeader::parse_tolerant(p.data.data()).map_err(bad)?;
        if self.1 != Some(p.track_id) || header.frame_size_bytes() != p.len() {
            return Err(bad("invalid MP2 access unit"));
        }
        self.0
            .write_all(p.data.data())
            .map_err(|e| Error::io("mp2", &e))
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.0.flush().map_err(|e| Error::io("mp2", &e))
    }
}
impl super::raw_audio::FrameInfo for mp::FrameHeader {
    const CODEC: CodecId = CodecId::Mp2;
    const CLOCK: Rational = Rational::new(1, 14112000);
    fn samples(&self) -> i64 {
        SAMPLES as i64
    }
    fn parse(b: &[u8]) -> Result<Self> {
        Self::parse_tolerant(b).map_err(bad)
    }
    fn bytes(&self) -> usize {
        self.frame_size_bytes()
    }
    fn rate(&self) -> u32 {
        self.sample_rate
    }
    fn bitrate(&self) -> u32 {
        self.bit_rate
    }
    fn params(&self) -> AudioStreamParams {
        let mut a = AudioStreamParams::new(
            self.sample_rate,
            SampleFormat::F32,
            ChannelLayout::default_for_count(self.channels() as u32),
        );
        a.frame_size = SAMPLES as u32;
        a.bit_rate = i64::from(self.bit_rate);
        a
    }
    fn same_signal(&self, other: &Self) -> bool {
        self.channels() == other.channels() && self.sample_rate == other.sample_rate
    }
}
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "mp2",
            long_name: "MPEG Audio Layer II",
            extensions: &["mp2", "m2a", "mpa"],
            mime_types: &["audio/mpeg"],
        }
    }
    fn probe(&self, mut b: &[u8], _: Option<&str>) -> u8 {
        if let Some(size) = super::raw_audio::id3_body(b) {
            b = b.get(10 + size..).unwrap_or_default();
        }
        let Ok(h) = mp::FrameHeader::parse_tolerant(b) else {
            return 0;
        };
        let size = h.frame_size_bytes();
        if b.len() == size
            || b.get(size..).is_some_and(|next| {
                mp::FrameHeader::parse_tolerant(next).is_ok() || next.starts_with(b"TAG")
            })
        {
            95
        } else if b.len() >= size {
            65
        } else {
            0
        }
    }
    fn open(&self, src: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(super::raw_audio::Reader::<mp::FrameHeader>::open(
            src,
        )?))
    }
}
pub(crate) struct Decode {
    state: rusty_mp3::layer12::Layer12Decode,
    rate: u32,
    layout: ChannelLayout,
}
impl Decode {
    pub fn new(rate: u32, layout: ChannelLayout) -> Self {
        Self {
            state: Default::default(),
            rate,
            layout,
        }
    }
    pub fn decode(
        &mut self,
        bytes: &[u8],
        pool: &std::sync::Arc<BufferPool>,
    ) -> symphonia::core::errors::Result<AudioBlock> {
        use rusty_mp3::layer12::{Layer, Layer12Header};
        use symphonia::core::errors::{Error, decode_error};
        let word = bytes
            .first_chunk::<4>()
            .ok_or(Error::DecodeError("short MP2 header"))?;
        let h =
            Layer12Header::parse(*word).map_err(|_| Error::DecodeError("invalid MP2 header"))?;
        if h.layer != Layer::II || h.frame_size() != Some(bytes.len()) {
            return decode_error("invalid MP2 access unit");
        }
        if h.sample_rate != self.rate || h.channels() != self.layout.nb_channels as usize {
            return decode_error("MP2 audio geometry changed");
        }
        if h.crc_protected {
            // Layer II covers the allocation and scfsi bits, ending at a
            // possibly unaligned bit boundary before the scalefactor values.
            let header = mp::FrameHeader::parse_tolerant(bytes)
                .map_err(|_| Error::DecodeError("invalid protected MP2 header"))?;
            let mut bits = oxideav_core::bits::BitReader::new(&bytes[6..]);
            let table = mp::select_table(&header)
                .ok_or(Error::DecodeError("invalid MP2 allocation table"))?;
            let mut scfsi = 0;
            for band in 0..table.sblimit() {
                let allocations = if band < h.bound() { h.channels() } else { 1 };
                for _ in 0..allocations {
                    if bits
                        .read_u32(table.nbal(band))
                        .map_err(|_| Error::DecodeError("short MP2 allocation"))?
                        != 0
                    {
                        scfsi += 2 * (h.channels() / allocations);
                    }
                }
            }
            let covered = bits.bit_position() as usize + scfsi;
            if covered > (bytes.len() - 6) * 8
                || mp::frame::layer2_crc(*word, &bytes[6..], covered)
                    != u16::from_be_bytes([bytes[4], bytes[5]])
            {
                return decode_error("MP2 frame CRC mismatch");
            }
        }
        let pcm = self
            .state
            .try_decode_frame(&h, bytes)
            .map_err(|_| Error::DecodeError("invalid MP2 coded frame"))?;
        super::sample_format::packed_f32_block(
            &pcm,
            SAMPLES,
            h.sample_rate,
            self.layout.clone(),
            pool,
        )
    }
    pub fn reset(&mut self) {
        self.state.reset();
    }
}
