//! Opus encoder adapter. Timing and header conventions follow FFmpeg libopusenc.c.
use opus1::{
    Application, Bitrate, InbandFec, SampleRate,
    multistream::{ChannelLayout as OpusLayout, MultistreamEncoder},
};
use std::{collections::VecDeque, num::NonZeroU32};
use wedeo_core::*;

pub(crate) const MASKS: [u32; 8] = [4, 3, 7, 0x33, 0x37, 0x3f, 0x70f, 0x63f];
pub const RATES: [u32; 5] = [48000, 24000, 16000, 12000, 8000];
pub struct Config {
    frame_ticks: u32,
    application: Application,
    complexity: u8,
    vbr: u8,
    family: i16,
    loss: u8,
    fec: bool,
    dtx: bool,
    phase: bool,
    bandwidth: Option<opus1::Bandwidth>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            frame_ticks: 960,
            application: Application::Audio,
            complexity: 10,
            vbr: 1,
            family: -1,
            loss: 0,
            fec: false,
            dtx: false,
            phase: true,
            bandwidth: None,
        }
    }
}
fn bad(msg: impl Into<String>) -> Error {
    Error::invalid_argument("opus", msg.into())
}
fn backend(e: opus1::Error) -> Error {
    Error::invalid_data("opus", e.to_string())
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
        let mut c = Self::default();
        let mut seen = std::collections::BTreeSet::new();
        for (k, v) in crate::audio_options(opts, stream, ordinal).rev() {
            if !seen.insert(k) {
                continue;
            }
            let fail = || Error::invalid_argument("ffmpeg/codec", format!("invalid {k}: {v}"));
            let flag = || parse_bool_option(v).ok_or_else(fail);
            match k {
                "frame_duration" => {
                    let ticks = v.parse::<f64>().map_err(|_| fail())? * 48.0;
                    if ![120, 240, 480, 960, 1920, 2880, 3840, 4800, 5760]
                        .iter()
                        .any(|&x| f64::from(x) == ticks)
                    {
                        return Err(fail());
                    }
                    c.frame_ticks = ticks as u32;
                }
                "application" => {
                    c.application = match v {
                        "audio" | "2049" => Application::Audio,
                        "voip" | "2048" => Application::Voip,
                        "lowdelay" | "2051" => Application::RestrictedLowDelay,
                        _ => return Err(fail()),
                    }
                }
                "vbr" => {
                    c.vbr = match v {
                        "off" | "0" => 0,
                        "on" | "1" => 1,
                        "constrained" | "2" => 2,
                        _ => return Err(fail()),
                    }
                }
                "compression_level" => {
                    c.complexity = v.parse().map_err(|_| fail())?;
                    if c.complexity > 10 {
                        return Err(fail());
                    }
                }
                "mapping_family" => {
                    c.family = v.parse().map_err(|_| fail())?;
                    if !matches!(c.family, -1..=1 | 255) {
                        return Err(Error::unsupported(
                            "opus",
                            "supported mapping families are auto, 0, 1 and 255",
                        ));
                    }
                }
                "packet_loss" => {
                    c.loss = v.parse().map_err(|_| fail())?;
                    if c.loss > 100 {
                        return Err(fail());
                    }
                }
                "cutoff" => {
                    c.bandwidth = match v.parse::<u32>().map_err(|_| fail())? {
                        4000 => Some(opus1::Bandwidth::Narrowband),
                        6000 => Some(opus1::Bandwidth::Mediumband),
                        8000 => Some(opus1::Bandwidth::Wideband),
                        12000 => Some(opus1::Bandwidth::Superwideband),
                        20000 => Some(opus1::Bandwidth::Fullband),
                        _ => None,
                    }
                }
                "apply_phase_inv" => c.phase = flag()?,
                "fec" => c.fec = flag()?,
                "dtx" => c.dtx = flag()?,
                _ => {}
            }
        }
        if c.frame_ticks < 480 {
            c.application = Application::RestrictedLowDelay;
        }
        Ok(c)
    }
    pub fn configure(&self, a: &mut AudioStreamParams, bitrate: i64) -> Result<()> {
        let ch = a.channel_layout.nb_channels as usize;
        if self.family == 255 {
            if !(1..=254).contains(&ch) {
                return Err(bad("mapping family 255 requires 1–254 channels"));
            }
        } else if !(1..=8).contains(&ch)
            || (a.channel_layout.order != ChannelOrder::Unspec
                && a.channel_layout.wav_channel_mask() != Some(MASKS[ch - 1]))
            || (self.family == 0 && ch > 2)
        {
            return Err(Error::unsupported(
                "opus",
                "unsupported speaker layout or mapping family",
            ));
        }
        if !RATES.contains(&a.sample_rate) {
            return Err(bad("unsupported Opus sampling rate"));
        }
        let coupled = if self.family == 255 {
            0
        } else {
            [0, 1, 1, 2, 2, 2, 2, 3][ch - 1]
        };
        a.bit_rate = if bitrate == 0 {
            64000 * (ch as i64 - coupled) + 32000 * coupled
        } else {
            bitrate
        };
        if !(500..=256000 * ch as i64).contains(&a.bit_rate) {
            return Err(bad("bitrate outside the Opus range"));
        }
        a.frame_size = self.frame_ticks * a.sample_rate / 48000;
        a.initial_padding = if self.application == Application::RestrictedLowDelay {
            120
        } else {
            312
        } * a.sample_rate
            / 48000;
        Ok(())
    }
}
impl EncoderFactory for Config {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Opus,
            name: "opus",
            long_name: "Opus (opus1)",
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
        if !matches!(pass, PassMode::Single)
            || !matches!(a.format, SampleFormat::S16 | SampleFormat::F32)
        {
            return Err(bad("expected single-pass interleaved S16 or F32"));
        }
        let bitrate = a.bit_rate;
        self.configure(&mut a, bitrate)?;
        let ch = a.channel_layout.nb_channels as usize;
        let rate = SampleRate::try_from(a.sample_rate).map_err(backend)?;
        let family = if self.family < 0 {
            u8::from(ch > 2)
        } else {
            self.family as u8
        };
        let (table, _, _) = OpusLayout::surround(ch, family).map_err(backend)?;
        let mut enc = if self.family == 1 || self.family == 255 {
            MultistreamEncoder::new_surround(rate, ch, family, self.application)
        } else {
            let map: Vec<_> = super::opus::VORBIS_ORDER[ch - 1]
                .iter()
                .map(|&i| table.mapping()[i])
                .collect();
            MultistreamEncoder::new(
                rate,
                ch,
                table.streams(),
                table.coupled_streams(),
                &map,
                self.application,
            )
        }
        .map_err(backend)?;
        enc.set_bitrate(Bitrate::BitsPerSecond(
            NonZeroU32::new(a.bit_rate as u32).unwrap(),
        ));
        enc.set_complexity(self.complexity).map_err(backend)?;
        enc.set_vbr(self.vbr != 0);
        enc.set_vbr_constraint(self.vbr == 2);
        enc.set_packet_loss_perc(self.loss).map_err(backend)?;
        enc.set_inband_fec(if self.fec {
            InbandFec::On
        } else {
            InbandFec::Off
        });
        enc.set_dtx(self.dtx);
        if let Some(bw) = self.bandwidth {
            enc.set_max_bandwidth(bw);
        }
        enc.set_phase_inversion_disabled(!self.phase);
        let delay = enc.lookahead() as i64;
        let mut head = b"OpusHead".to_vec();
        head.extend([1, ch as u8]);
        head.extend(((delay * 48000 / i64::from(a.sample_rate)) as u16).to_le_bytes());
        head.extend(a.sample_rate.to_le_bytes());
        head.extend([0, 0, family]);
        if family != 0 {
            head.extend([table.streams() as u8, table.coupled_streams() as u8]);
            head.extend(table.mapping());
        }
        Ok(Box::new(Stream {
            enc,
            config: head,
            ch,
            layout: a.channel_layout.clone(),
            rate: a.sample_rate,
            size: a.frame_size as usize,
            format: a.format,
            reorder: self.family == 1 && ch > 2,
            delay,
            id: t.id,
            origin: None,
            total: 0,
            coded: 0,
            samples: Vec::with_capacity(a.frame_size as usize * ch * a.format.bytes_per_sample()),
            output: vec![0; (1275 * 6 + 7) * table.streams()],
            queue: VecDeque::new(),
            eos: false,
        }))
    }
}
struct Stream {
    enc: MultistreamEncoder,
    config: Vec<u8>,
    ch: usize,
    layout: ChannelLayout,
    rate: u32,
    size: usize,
    format: SampleFormat,
    reorder: bool,
    delay: i64,
    id: TrackId,
    origin: Option<i64>,
    total: i64,
    coded: i64,
    samples: Vec<u8>,

    output: Vec<u8>,
    queue: VecDeque<Packet>,
    eos: bool,
}
impl Stream {
    fn emit(&mut self, tail: bool) -> Result<()> {
        self.samples
            .resize(self.size * self.ch * self.format.bytes_per_sample(), 0);
        let bytes = if self.format == SampleFormat::S16 {
            let pcm: Vec<_> = self
                .samples
                .as_chunks::<2>()
                .0
                .iter()
                .map(|w| i16::from_ne_bytes(*w))
                .collect();
            self.enc.encode_i16(&pcm, self.size, &mut self.output)
        } else {
            let pcm: Vec<_> = self
                .samples
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_ne_bytes(*w))
                .collect();
            self.enc.encode(&pcm, self.size, &mut self.output)
        }
        .map_err(backend)?;
        let tb = Rational::new(1, self.rate as i32);
        let mut p = Packet::new(Buffer::from_slice(&self.output[..bytes]), self.id, tb);
        p.pts = Timestamp::new(
            self.origin
                .unwrap_or(0)
                .saturating_add(self.coded - self.delay),
        );
        p.dts = p.pts;
        let end = if tail {
            (self.coded + self.size as i64 - self.delay - self.total).max(0)
        } else {
            0
        };
        p.duration = self.size as i64 - end;
        p.flags |= PacketFlags::KEY;
        if self.coded == 0 || end > 0 {
            p.side_data.push(SideData::SampleTrim {
                skip_start: if self.coded == 0 {
                    self.delay as u32
                } else {
                    0
                },
                skip_end: end as u32,
            });
        }
        self.coded += self.size as i64;
        self.samples.clear();
        self.queue.push_back(p);
        Ok(())
    }
}
impl Encoder for Stream {
    fn gapless_for_input(&self, samples: u64) -> Option<AudioGapless> {
        AudioGapless::for_encode(
            samples,
            self.size as u32,
            self.delay as u32,
            self.delay as u32,
        )
    }

    fn extradata(&self) -> &[u8] {
        &self.config
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(u) = unit else {
            while self.total > 0 && self.coded < self.total + self.delay {
                self.emit(true)?;
            }
            self.eos = true;
            return Ok(SendStatus::Accepted);
        };
        let a = u.as_audio().ok_or_else(|| bad("expected PCM"))?;
        if self.eos
            || a.sample_rate != self.rate
            || a.channel_layout != self.layout
            || a.planes.len() != 1
            || a.format != self.format
        {
            return Err(bad("incompatible PCM block"));
        }
        let width = self.format.bytes_per_sample();
        let stride = self.ch * width;
        let n = (a.nb_samples as usize)
            .checked_mul(stride)
            .ok_or_else(|| bad("PCM size overflow"))?;
        let raw = a.planes[0]
            .data()
            .get(..n)
            .ok_or_else(|| bad("truncated PCM"))?;
        if !raw.is_empty() {
            self.origin.get_or_insert_with(|| {
                a.pts
                    .rescale(
                        a.time_base,
                        Rational::new(1, self.rate as i32),
                        Rounding::NearInf,
                    )
                    .get()
                    .unwrap_or(0)
            });
        }
        self.total = self
            .total
            .checked_add(i64::from(a.nb_samples))
            .ok_or_else(|| bad("PCM stream too long"))?;
        let mut remaining = raw;
        while !remaining.is_empty() {
            let wanted = self.size * stride - self.samples.len();
            let (part, rest) = remaining.split_at(wanted.min(remaining.len()));
            remaining = rest;
            if self.reorder {
                for frame in part.chunks_exact(stride) {
                    let base = self.samples.len();
                    self.samples.resize(base + stride, 0);
                    for (c, word) in frame.chunks_exact(width).enumerate() {
                        let dst = base + super::opus::VORBIS_ORDER[self.ch - 1][c] * width;
                        self.samples[dst..dst + width].copy_from_slice(word);
                    }
                }
            } else {
                self.samples.extend_from_slice(part);
            }
            if self.samples.len() == self.size * stride {
                self.emit(false)?;
            }
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.queue.pop_front() {
            RecvStatus::Ready(p)
        } else if self.eos {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.enc.reset_state();
        self.origin = None;
        self.total = 0;
        self.coded = 0;
        self.samples.clear();
        self.queue.clear();
        self.eos = false;
    }
}
