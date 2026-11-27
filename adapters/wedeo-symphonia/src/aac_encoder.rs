//! Streaming AAC-LC encoder. Packet timestamps include the MDCT overlap (aacenc.c).
mod program;
use program::Config;
use rusty_aac::{AacEncoder, AacEncoderConfig, AacTuning};
use wedeo_core::*;

pub(crate) struct Factory;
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
        let config = Config::new(rate, &a.channel_layout, a.bit_rate)?;
        Ok(Box::new(Stream {
            backend: Elements::new(&config),
            channels: channels as u16,
            rate,
            id: track.id,
            config,
            layout: a.channel_layout.clone(),
            origin: None,
            samples: 0,
            eos: false,
            drain: false,
        }))
    }
}

/// Configure the encoded track using the actual speaker layout and element budget.
pub fn configure(a: &mut AudioStreamParams, requested: i64) -> Result<()> {
    a.bit_rate = i64::from(Config::new(a.sample_rate, &a.channel_layout, requested)?.bitrate);
    a.frame_size = 1024;
    a.initial_padding = 1024;
    Ok(())
}

fn streaming_encoder(bitrate_bps: u32) -> AacEncoder {
    // Preserve precision in loud tonal bands when the frame budget is tight.
    // The backend applies this target only below 96 kb/s/channel in mono/stereo.
    let mut tuning = AacTuning::default();
    tuning.mask_smr_db = 36.0;
    let config = AacEncoderConfig {
        bitrate_bps,
        ..Default::default()
    };
    let mut encoder = AacEncoder::with_tuning(config, tuning);
    encoder.set_streaming(true);
    encoder
}

// Encode the bed and optional SCE/CPE on the same overlap and sample clock.
struct Elements {
    bed: AacEncoder,
    extra: Option<AacEncoder>,
    bed_pcm: Vec<f32>,
    extra_pcm: Vec<f32>,
}

impl Elements {
    fn new(config: &Config) -> Self {
        Self {
            bed: streaming_encoder(config.bitrate - config.extra_rate),
            extra: (!config.extra.is_empty()).then(|| streaming_encoder(config.extra_rate.max(1))),
            bed_pcm: Vec::new(),
            extra_pcm: Vec::new(),
        }
    }

    fn push(&mut self, bytes: &[u8], channels: u16, rate: u32, config: &Config) -> Result<()> {
        let samples = bytes.as_chunks::<4>().0;
        let append = |dst: &mut Vec<f32>, src: &[[u8; 4]]| {
            dst.extend(src.iter().copied().map(f32::from_ne_bytes));
        };
        let encode = |enc: &mut AacEncoder, pcm: &[f32], n| {
            enc.push_pcm(pcm, n, rate)
                .map_err(|e| Error::invalid_data("aac", e.to_string()))
        };
        self.bed_pcm.clear();
        if let Some(enc) = &mut self.extra {
            self.extra_pcm.clear();
            for frame in samples.chunks_exact(usize::from(channels)) {
                append(&mut self.bed_pcm, &frame[..config.extra.start]);
                append(&mut self.extra_pcm, &frame[config.extra.clone()]);
                append(&mut self.bed_pcm, &frame[config.extra.end..]);
            }
            let added = config.extra.len() as u16;
            encode(&mut self.bed, &self.bed_pcm, channels - added)?;
            encode(enc, &self.extra_pcm, added)
        } else {
            append(&mut self.bed_pcm, samples);
            encode(&mut self.bed, &self.bed_pcm, channels)
        }
    }

    fn next(&mut self, config: &Config) -> Result<RecvStatus<rusty_aac::encode::EncodedPacket>> {
        let pull = |enc: &mut AacEncoder| match enc.next_packet() {
            Ok(p) => Ok(RecvStatus::Ready(p)),
            Err(rusty_aac::Error::Again) => Ok(RecvStatus::NeedMore),
            Err(rusty_aac::Error::Eof) => Ok(RecvStatus::Eof),
            Err(e) => Err(Error::invalid_data("aac", e.to_string())),
        };
        let bed = pull(&mut self.bed)?;
        let Some(extra) = &mut self.extra else {
            return Ok(bed);
        };
        match (bed, pull(extra)?) {
            (RecvStatus::Ready(mut a), RecvStatus::Ready(b))
                if a.pts == b.pts && a.duration == b.duration =>
            {
                a.data = append_element(&a.data, &b.data, config.extra.len() == 2)?;
                Ok(RecvStatus::Ready(a))
            }
            (RecvStatus::NeedMore, RecvStatus::NeedMore) => Ok(RecvStatus::NeedMore),
            (RecvStatus::Eof, RecvStatus::Eof) => Ok(RecvStatus::Eof),
            _ => Err(Error::internal(
                "aac",
                "element encoders lost frame synchronization",
            )),
        }
    }
}

// Only accepts the local encoder's element sequence followed by ID_END and
// zero byte alignment. Both payloads become one raw_data_block with one END.
fn append_element(bed: &[u8], extra: &[u8], paired: bool) -> Result<Vec<u8>> {
    let mut out = BitWriter::new();
    for (data, retag) in [(bed, false), (extra, true)] {
        let last = data
            .last()
            .copied()
            .filter(|&b| b != 0)
            .ok_or_else(|| Error::internal("aac", "missing element terminator"))?;
        let payload = (data.len() * 8)
            .checked_sub(last.trailing_zeros() as usize + 3)
            .ok_or_else(|| Error::internal("aac", "short element terminator"))?;
        let mut input = BitReader::new(data);
        let mut bits = payload;
        if retag {
            let id = if paired { 0x10 } else { 0 };
            if bits < 7 || input.read_bits(7)? != id {
                return Err(Error::internal(
                    "aac",
                    "unexpected additional channel element or tag",
                ));
            }
            out.write_bits(id | 4, 7);
            bits -= 7;
        }
        while bits > 0 {
            let n = bits.min(32) as u32;
            out.write_bits(input.read_bits(n)?, n);
            bits -= n as usize;
        }
        if input.read_bits(3)? != 7 {
            return Err(Error::internal("aac", "invalid element terminator"));
        }
    }
    out.write_bits(7, 3);
    Ok(out.finish())
}

struct Stream {
    backend: Elements,
    channels: u16,
    rate: u32,
    id: TrackId,
    config: Config,
    layout: ChannelLayout,
    origin: Option<i64>,
    samples: i64,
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
                self.backend
                    .push(bytes, self.channels, self.rate, &self.config)?;
                self.samples = self
                    .samples
                    .checked_add(i64::from(a.nb_samples))
                    .ok_or_else(|| Error::invalid_data("aac", "stream too long"))?;
                self.drain = true;
            }
        } else if !self.eos {
            self.backend.bed.finish();
            if let Some(extra) = &mut self.backend.extra {
                extra.finish();
            }
            self.eos = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let coded = match self.backend.next(&self.config)? {
            RecvStatus::Ready(p) => p,
            RecvStatus::NeedMore => {
                self.drain = false;
                return Ok(RecvStatus::NeedMore);
            }
            RecvStatus::Eof => return Ok(RecvStatus::Eof),
        };
        let delay = self.backend.bed.priming_samples();
        let offset = coded.pts - i64::from(delay);
        let tb = Rational::new(1, self.rate as i32);
        let mut p = Packet::new(Buffer::from_slice(&coded.data), self.id, tb);
        p.pts = Timestamp::new(self.origin.unwrap_or(0).saturating_add(offset));
        p.dts = p.pts;
        p.flags |= PacketFlags::KEY;
        p.duration = i64::from(coded.duration);
        let end = if self.eos {
            (offset + p.duration - self.samples).max(0) as u32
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
        self.backend = Elements::new(&self.config);
        self.origin = None;
        self.samples = 0;
        self.eos = false;
        self.drain = false;
    }
}
