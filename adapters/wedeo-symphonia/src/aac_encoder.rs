//! Streaming AAC-LC encoder. Packet timestamps include the MDCT overlap (aacenc.c).
mod bands;
mod high_rate;
mod lfe;
mod program;
mod quality;
mod quant;
use program::{Added, Config, ElementBudget};
use rusty_aac::{AacEncoder, AacEncoderConfig, AacTuning};
use wedeo_core::*;

#[derive(Clone, Copy)]
pub struct Factory {
    cutoff: Option<u32>,
    quality: Option<quality::Quality>,
    adts: bool,
    force_pce: bool,
    pns: bool,
}

impl Default for Factory {
    fn default() -> Self {
        Self {
            cutoff: None,
            quality: None,
            adts: false,
            force_pce: false,
            pns: true,
        }
    }
}

impl Factory {
    pub fn from_options(options: &[(String, String)], ordinal: usize) -> Result<Self> {
        Self::from_stream_options(options, ordinal, ordinal)
    }

    pub fn from_stream_options(
        options: &[(String, String)],
        stream: usize,
        ordinal: usize,
    ) -> Result<Self> {
        // FFmpeg applies the last matching output-stream option.
        let option = |key: &str| {
            options.iter().rev().find_map(|(name, value)| {
                let (base, selector) = name.split_once(':').unwrap_or((name, ""));
                let matches = matches!(selector, "" | "a")
                    || selector.parse::<usize>().ok() == Some(stream)
                    || selector
                        .strip_prefix("a:")
                        .and_then(|s| s.parse::<usize>().ok())
                        == Some(ordinal);
                (base == key && matches).then_some(value.as_str())
            })
        };
        let boolean = |key, default| match option(key) {
            None => Ok(default),
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "false" | "n" | "no" | "disable" | "disabled" | "off" => Ok(false),
                "auto" | "true" | "y" | "yes" | "enable" | "enabled" | "on" => Ok(true),
                _ => v
                    .parse::<i32>()
                    .ok()
                    .filter(|n| (-1..=1).contains(n))
                    .map(|n| n != 0)
                    .ok_or_else(|| {
                        Error::invalid_argument("aac", format!("invalid {key} value '{v}'"))
                    }),
            },
        };
        let mpeg2 = match option("profile") {
            None | Some("aac_low" | "1" | "-99") => false,
            Some("mpeg2_aac_low" | "128") => true,
            Some(v) => {
                return Err(Error::unsupported(
                    "aac",
                    format!("unsupported AAC encoder profile '{v}'"),
                ));
            }
        };
        let cutoff = option("cutoff")
            .map(parse_cutoff)
            .transpose()?
            .filter(|&hz| hz != 0);
        let quality = option("q")
            .map(quality::Quality::parse)
            .transpose()?
            .flatten();
        Ok(Self {
            cutoff,
            quality,
            adts: false,
            force_pce: boolean("aac_pce", false)?,
            pns: boolean("aac_pns", true)? && !mpeg2,
        })
    }

    /// Select ADTS packet-size limits before the encoder opens.
    pub fn with_adts(mut self, adts: bool) -> Self {
        self.adts = adts;
        self
    }

    pub fn configure(&self, a: &mut AudioStreamParams, requested: i64) -> Result<()> {
        a.bit_rate =
            i64::from(Config::new(a.sample_rate, &a.channel_layout, requested, *self)?.bitrate);
        a.frame_size = 1024;
        a.initial_padding = 1024;
        Ok(())
    }
}

impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Aac,
            name: "aac",
            long_name: "AAC Low Complexity",
            media_type: MediaType::Audio,
        }
    }

    fn open(
        &self,
        track: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let a = track
            .params
            .audio()
            .ok_or_else(|| Error::invalid_argument("aac", "expected audio"))?;
        if !matches!(pass, PassMode::Single) || a.format != SampleFormat::F32 {
            return Err(Error::unsupported(
                "aac",
                "expected single-pass interleaved float PCM",
            ));
        }
        let channels = a.channel_layout.nb_channels;
        let rate = a.sample_rate;
        let config = Config::new(rate, &a.channel_layout, a.bit_rate, *self)?;
        Ok(Box::new(Stream {
            backend: Elements::new(&config, *self, channels as usize, rate),
            factory: *self,
            channels: channels as u16,
            rate,
            id: track.id,
            config,
            layout: a.channel_layout.clone(),
            clock: Default::default(),
            eos: false,
            drain: false,
        }))
    }
}

fn parse_cutoff(s: &str) -> Result<u32> {
    let hz = quality::number(s)
        .filter(|v| (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(v))
        .ok_or_else(|| Error::invalid_argument("aac", format!("invalid cutoff frequency {s}")))?;
    Ok(hz.round_ties_even().max(0.) as u32)
}

/// Interpolate FFmpeg's AAC NMR bandwidth table using the complete program rate.
fn high_bandwidth(bitrate: u32, channels: usize, rate: u32) -> u32 {
    let share = bitrate / channels as u32;
    let points = [
        (24000, 14000),
        (32000, 14000),
        (48000, 15000),
        (64000, 16000),
        (96000, 19500),
        (192000, 22000),
    ];
    let hz = points
        .windows(2)
        .find(|p| share <= p[1].0)
        .map_or(22000, |p| {
            let ((a, x), (b, y)) = (p[0], p[1]);
            x + ((u64::from(share.saturating_sub(a)) * u64::from(y - x)) / u64::from(b - a)) as u32
        });
    hz.min(rate / 2)
}

fn long_sine() -> &'static [f32; rusty_aac::encode::LONG_N] {
    use std::sync::OnceLock;
    const N: usize = rusty_aac::encode::LONG_N;
    static WINDOW: OnceLock<[f32; N]> = OnceLock::new();
    WINDOW.get_or_init(|| {
        std::array::from_fn(|n| ((n as f64 + 0.5) * std::f64::consts::PI / N as f64).sin() as f32)
    })
}

enum Full {
    Default(Box<AacEncoder>),
    High(Box<high_rate::Encoder>),
}
impl Full {
    fn push_pcm(&mut self, pcm: &[f32], channels: u16, rate: u32) -> rusty_aac::Result<()> {
        match self {
            Self::Default(backend) => backend.push_pcm(pcm, channels, rate),
            Self::High(backend) => {
                backend.push(pcm);
                Ok(())
            }
        }
    }
    fn finish(&mut self) {
        match self {
            Self::Default(backend) => backend.finish(),
            Self::High(backend) => backend.finish(),
        }
    }
    fn next_packet(&mut self) -> rusty_aac::Result<rusty_aac::encode::EncodedPacket> {
        match self {
            Self::Default(backend) => backend.next_packet(),
            Self::High(backend) => backend.next(),
        }
    }
}
fn streaming_encoder(
    budget: ElementBudget,
    factory: Factory,
    channels: usize,
    rate: u32,
    high_cutoff: u32,
    model: Option<quality::Model>,
) -> Full {
    // rusty_aac switches to its fixed 18 dB mask at 96 kb/s per channel.
    // With that many bits, allocate quantizer steps against coded error directly.
    let bitrate_bps = budget.bitrate.max(1);
    if model.is_some() || budget.max_bits.is_some() || bitrate_bps / channels as u32 >= 96_000 {
        return Full::High(Box::new(high_rate::Encoder::new(
            rate,
            channels,
            bitrate_bps,
            high_cutoff,
            budget.max_bits,
            model,
        )));
    }
    // Preserve precision in loud tonal bands when the frame budget is tight.
    // The backend applies this target only below 96 kb/s/channel in mono/stereo.
    let mut tuning = AacTuning::default();
    tuning.mask_smr_db = 36.0;
    if let Some(hz) = factory.cutoff {
        tuning.bandwidth = rusty_aac::Bandwidth::Hz(hz);
    }
    let config = AacEncoderConfig {
        bitrate_bps,
        pns: factory.pns,
        ..Default::default()
    };
    let mut encoder = AacEncoder::with_tuning(config, tuning);
    encoder.set_streaming(true);
    Full::Default(Box::new(encoder))
}

// All elements use the same 1024-sample hop and own their channel state and overlap.
enum Coder {
    Full(Full),
    Lfe(lfe::Lfe),
}

struct Lane {
    coder: Coder,
    part: Added,
    pcm: Vec<f32>,
}

struct Elements {
    bed: Full,
    bed_channels: Vec<usize>,
    bed_pcm: Vec<f32>,
    lanes: Vec<Lane>,
}
impl Elements {
    fn new(config: &Config, factory: Factory, channels: usize, rate: u32) -> Self {
        let high_cutoff = factory.cutoff.unwrap_or_else(|| {
            high_bandwidth(
                factory.quality.map_or(config.bitrate, |q| {
                    q.bandwidth_rate.saturating_mul(channels as u32)
                }),
                channels,
                rate,
            )
        });
        // In QSCALE mode aacpsy.c uses half the complete program's nominal
        // bitrate as the reference for its band masking parameters.
        let model = |ch| {
            factory
                .quality
                .map(|q| quality::Model::new(q, rate, config.bitrate / 2, high_cutoff, ch))
        };
        let full =
            |budget, ch| streaming_encoder(budget, factory, ch, rate, high_cutoff, model(ch));
        let lanes: Vec<_> = config
            .added
            .iter()
            .map(|&(part, share)| {
                let coder = match part {
                    Added::Lfe(_) => Coder::Lfe(lfe::Lfe::new(rate, share, model(1))),
                    _ => Coder::Full(full(share, part.inputs().len())),
                };
                Lane {
                    coder,
                    part,
                    pcm: Vec::new(),
                }
            })
            .collect();
        let bed_channels: Vec<_> = (0..channels)
            .filter(|c| !lanes.iter().any(|lane| lane.part.inputs().contains(c)))
            .collect();
        Self {
            bed: full(config.bed, bed_channels.len()),
            bed_channels,
            bed_pcm: Vec::new(),
            lanes,
        }
    }
    fn push(&mut self, bytes: &[u8], channels: u16, rate: u32) -> Result<()> {
        let samples = bytes.as_chunks::<4>().0;
        self.bed_pcm.clear();
        for lane in &mut self.lanes {
            lane.pcm.clear();
        }
        if self.lanes.is_empty() {
            self.bed_pcm
                .extend(samples.iter().copied().map(f32::from_ne_bytes));
        } else {
            for frame in samples.chunks_exact(usize::from(channels)) {
                self.bed_pcm.extend(
                    self.bed_channels
                        .iter()
                        .map(|&i| f32::from_ne_bytes(frame[i])),
                );
                for lane in &mut self.lanes {
                    lane.pcm.extend(
                        lane.part
                            .inputs()
                            .iter()
                            .map(|&i| f32::from_ne_bytes(frame[i])),
                    );
                }
            }
        }
        self.bed
            .push_pcm(&self.bed_pcm, self.bed_channels.len() as u16, rate)
            .map_err(|e| Error::invalid_data("aac", e.to_string()))?;
        for lane in &mut self.lanes {
            match &mut lane.coder {
                Coder::Full(enc) => enc
                    .push_pcm(&lane.pcm, lane.part.inputs().len() as u16, rate)
                    .map_err(|e| Error::invalid_data("aac", e.to_string()))?,
                Coder::Lfe(enc) => enc.push(&lane.pcm),
            }
        }
        Ok(())
    }
    fn finish(&mut self) {
        self.bed.finish();
        for lane in &mut self.lanes {
            match &mut lane.coder {
                Coder::Full(enc) => enc.finish(),
                Coder::Lfe(enc) => enc.finish(),
            }
        }
    }
    fn next(&mut self) -> Result<RecvStatus<rusty_aac::encode::EncodedPacket>> {
        let mut bed = match self.bed.next_packet() {
            Ok(p) => p,
            Err(rusty_aac::Error::Again) => return Ok(RecvStatus::NeedMore),
            Err(rusty_aac::Error::Eof) => {
                for lane in &mut self.lanes {
                    let drained = match &mut lane.coder {
                        Coder::Full(enc) => matches!(enc.next_packet(), Err(rusty_aac::Error::Eof)),
                        Coder::Lfe(enc) => enc.is_drained(),
                    };
                    if !drained {
                        return Err(Error::internal("aac", "undrained channel element at EOF"));
                    }
                }
                return Ok(RecvStatus::Eof);
            }
            Err(e) => return Err(Error::invalid_data("aac", e.to_string())),
        };
        if !self.lanes.is_empty() {
            let mut out = rusty_aac::encode::BitWriter::new();
            copy_elements(&mut out, &bed.data, None)?;
            for (i, lane) in self.lanes.iter_mut().enumerate() {
                let tag = 1 + i as u8;
                match &mut lane.coder {
                    Coder::Lfe(enc) => enc.element(tag, &mut out)?,
                    Coder::Full(enc) => {
                        let other = enc
                            .next_packet()
                            .map_err(|e| Error::internal("aac", e.to_string()))?;
                        if other.pts != bed.pts || other.duration != bed.duration {
                            return Err(Error::internal(
                                "aac",
                                "element encoders lost frame synchronization",
                            ));
                        }
                        copy_elements(
                            &mut out,
                            &other.data,
                            Some((u8::from(lane.part.inputs().len() == 2), tag)),
                        )?;
                    }
                }
            }
            out.write(7, 3);
            bed.data = out.into_bytes();
        }
        Ok(RecvStatus::Ready(bed))
    }
}

fn copy_elements(
    out: &mut rusty_aac::encode::BitWriter,
    data: &[u8],
    retag: Option<(u8, u8)>,
) -> Result<()> {
    let last = data
        .last()
        .copied()
        .filter(|&b| b != 0)
        .ok_or_else(|| Error::internal("aac", "missing element terminator"))?;
    let mut bits = (data.len() * 8)
        .checked_sub(last.trailing_zeros() as usize + 3)
        .ok_or_else(|| Error::internal("aac", "short element terminator"))?;
    let mut input = BitReader::new(data);
    if let Some((kind, tag)) = retag {
        let id = if kind == 1 { 0x10 } else { 0 };
        if bits < 7 || input.read_bits(7)? != id {
            return Err(Error::internal(
                "aac",
                "unexpected additional channel element or tag",
            ));
        }
        out.write((u32::from(kind) << 4) | u32::from(tag), 7);
        bits -= 7;
    }
    while bits > 0 {
        let n = bits.min(32) as u32;
        out.write(input.read_bits(n)?, n);
        bits -= n as usize;
    }
    if input.read_bits(3)? != 7 {
        return Err(Error::internal("aac", "invalid element terminator"));
    }
    Ok(())
}
struct Stream {
    backend: Elements,
    factory: Factory,
    channels: u16,
    rate: u32,
    id: TrackId,
    config: Config,
    layout: ChannelLayout,
    clock: crate::encoder_clock::EncoderClock,
    eos: bool,
    drain: bool,
}

impl Encoder for Stream {
    fn extradata(&self) -> &[u8] {
        &self.config.header
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if self.drain {
            return Ok(SendStatus::Full);
        }
        if let Some(unit) = unit {
            let a = unit
                .as_audio()
                .ok_or_else(|| Error::invalid_argument("aac", "expected PCM"))?;
            if self.eos
                || a.format != SampleFormat::F32
                || a.planes.len() != 1
                || a.sample_rate != self.rate
                || a.channel_layout != self.layout
            {
                return Err(Error::invalid_argument(
                    "aac",
                    "incompatible input block or encoder at EOF",
                ));
            }
            let n = (a.nb_samples as usize)
                .checked_mul(usize::from(self.channels) * 4)
                .ok_or_else(|| Error::invalid_data("aac", "PCM size overflow"))?;
            let bytes = a.planes[0]
                .data()
                .get(..n)
                .ok_or_else(|| Error::invalid_data("aac", "truncated PCM"))?;
            if !bytes.is_empty() {
                self.backend.push(bytes, self.channels, self.rate)?;
                self.clock.submit(a)?;
                self.drain = true;
            }
        } else if !self.eos {
            self.backend.finish();
            self.eos = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let coded = match self.backend.next()? {
            RecvStatus::Ready(p) => p,
            RecvStatus::NeedMore => {
                self.drain = false;
                return Ok(RecvStatus::NeedMore);
            }
            RecvStatus::Eof => return Ok(RecvStatus::Eof),
        };
        let delay = rusty_aac::encode::FRAME_LEN as u32;
        let offset = coded.pts - i64::from(delay);
        let tb = Rational::new(1, self.rate as i32);
        let mut p = Packet::new(Buffer::from_slice(&coded.data), self.id, tb);
        p.pts = self.clock.pts(offset);
        p.dts = p.pts;
        p.flags |= PacketFlags::KEY;
        p.duration = i64::from(coded.duration);
        let end = if self.eos {
            (offset + p.duration - self.clock.samples).max(0) as u32
        } else {
            0
        };
        p.duration -= i64::from(end);
        if coded.pts == 0 || end != 0 {
            p.side_data.push(SideData::SampleTrim {
                skip_start: if coded.pts == 0 { delay } else { 0 },
                skip_end: end,
            });
        }
        Ok(RecvStatus::Ready(p))
    }
    fn flush(&mut self) {
        self.backend = Elements::new(
            &self.config,
            self.factory,
            usize::from(self.channels),
            self.rate,
        );
        self.clock = Default::default();
        self.eos = false;
        self.drain = false;
    }
}
