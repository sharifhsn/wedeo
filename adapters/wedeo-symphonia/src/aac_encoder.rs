//! Streaming AAC-LC encoder. Packet timestamps include the MDCT overlap (aacenc.c).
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
        let bitrate = wedeo_syntax::aac::encoder_bitrate(rate, channels, a.bit_rate)?;
        let mut config = encoder_config(rate, &a.channel_layout)?;
        // put_audio_specific_config in aacenc.c appends the sync extension
        // 0x2b7, AOT_SBR (5), sbrPresentFlag=0. Our LC encoder also knows
        // this at header time. Readers can skip probing the first packet.
        config.extend_from_slice(&[0x56, 0xe5, 0x00]);
        Ok(Box::new(Stream {
            backend: Elements::new(channels as u16, bitrate),
            bitrate,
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

/// The side and back variants share rusty_aac's coded element plan. Use a
/// program config to place its tagged elements at their actual speaker positions.
fn encoder_config(rate: u32, layout: &ChannelLayout) -> Result<Vec<u8>> {
    let channels = layout.nb_channels as u8;
    if channels <= 6
        && layout.channels == wedeo_syntax::aac::channel_layout_from_config(channels).channels
    {
        return Ok(rusty_aac::audio_specific_config_bytes(
            rate,
            u16::from(channels),
        ));
    }
    // Each CPE has its pair flag in bit 4. Tags 0..3 come from the
    // core encoder; tag 4 names the extra pair in a seven-speaker bed.
    let (front, side, back, lfe): (&[u8], &[u8], &[u8], &[u8]) = match layout.wav_channel_mask() {
        Some(0x103) => (&[0x11], &[], &[0], &[]),
        Some(0x607) => (&[0, 0x11], &[0x12], &[], &[]),
        Some(0x60f) => (&[0, 0x11], &[0x12], &[], &[3]),
        Some(0x637) => (&[0, 0x11], &[0x14], &[0x12], &[]),
        Some(0x63f) => (&[0, 0x11], &[0x14], &[0x12], &[3]),
        _ => {
            return Err(Error::unsupported(
                "aac",
                "speaker assignments require an unsupported AAC program configuration",
            ));
        }
    };
    let index = u32::from(
        rusty_aac::sf_index_for_rate(rate)
            .ok_or_else(|| Error::unsupported("aac", "nonindexed sample rate"))?,
    );
    let mut b = BitWriter::new();
    b.write_bits(2, 5); // AAC-LC
    b.write_bits(index, 4);
    b.write_bits(0, 7); // channel config and GASpecificConfig flags
    b.write_bits(0, 4); // PCE instance tag
    b.write_bits(1, 2); // AAC-LC profile
    b.write_bits(index, 4);
    for group in [front, side, back] {
        b.write_bits(group.len() as u32, 4);
    }
    b.write_bits(lfe.len() as u32, 2);
    b.write_bits(0, 10); // data, coupling and mixdown flags
    for &tag in front.iter().chain(side).chain(back) {
        b.write_bits(u32::from(tag), 5);
    }
    for &tag in lfe {
        b.write_bits(u32::from(tag), 4);
    }
    b.write_bits(0, ((8 - b.bit_len() % 8) % 8) as u32);
    b.write_bits(0, 8); // comment length
    Ok(b.finish())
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

// rusty_aac encodes up to a 5.1 bed. An additional stereo encoder
// supplies the side CPE on the same 1024-sample overlap and clock.
struct Elements {
    bed: AacEncoder,
    pair: Option<AacEncoder>,
}

impl Elements {
    fn new(channels: u16, bitrate: u32) -> Self {
        let pair_rate = if channels > 6 {
            // FFmpeg's default budget is 128 kb/s per pair and 16 kb/s for LFE.
            (u64::from(bitrate) * 128 / if channels == 8 { 469 } else { 453 }) as u32
        } else {
            0
        };
        Self {
            bed: streaming_encoder(bitrate - pair_rate),
            pair: (channels > 6).then(|| streaming_encoder(pair_rate.max(1))),
        }
    }

    fn push(&mut self, pcm: &[f32], channels: u16, rate: u32) -> Result<()> {
        let encode = |enc: &mut AacEncoder, samples: &[f32], n| {
            enc.push_pcm(samples, n, rate)
                .map_err(|e| Error::invalid_data("aac", e.to_string()))
        };
        if let Some(pair) = &mut self.pair {
            let n = usize::from(channels);
            let mut bed = Vec::with_capacity(pcm.len() / n * (n - 2));
            let mut sides = Vec::with_capacity(pcm.len() / n * 2);
            for sample in pcm.chunks_exact(n) {
                bed.extend_from_slice(&sample[..n - 2]);
                sides.extend_from_slice(&sample[n - 2..]);
            }
            encode(&mut self.bed, &bed, channels - 2)?;
            encode(pair, &sides, 2)
        } else {
            encode(&mut self.bed, pcm, channels)
        }
    }

    fn next(&mut self) -> Result<RecvStatus<rusty_aac::encode::EncodedPacket>> {
        let pull = |enc: &mut AacEncoder| match enc.next_packet() {
            Ok(p) => Ok(RecvStatus::Ready(p)),
            Err(rusty_aac::Error::Again) => Ok(RecvStatus::NeedMore),
            Err(rusty_aac::Error::Eof) => Ok(RecvStatus::Eof),
            Err(e) => Err(Error::invalid_data("aac", e.to_string())),
        };
        let bed = pull(&mut self.bed)?;
        let Some(pair) = &mut self.pair else {
            return Ok(bed);
        };
        match (bed, pull(pair)?) {
            (RecvStatus::Ready(mut a), RecvStatus::Ready(b))
                if a.pts == b.pts && a.duration == b.duration =>
            {
                a.data = append_pair(&a.data, &b.data)?;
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
fn append_pair(bed: &[u8], pair: &[u8]) -> Result<Vec<u8>> {
    let mut out = BitWriter::new();
    for (data, retag) in [(bed, false), (pair, true)] {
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
            if bits < 7 || input.read_bits(7)? != 0x10 {
                return Err(Error::internal("aac", "expected a stereo CPE tagged zero"));
            }
            out.write_bits(0x14, 7);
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
    bitrate: u32,
    channels: u16,
    rate: u32,
    id: TrackId,
    config: Vec<u8>,
    layout: ChannelLayout,
    origin: Option<i64>,
    samples: i64,
    eos: bool,
    drain: bool,
}

impl Encoder for Stream {
    fn extradata(&self) -> &[u8] {
        &self.config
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
                let samples: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_ne_bytes(*v))
                    .collect();
                self.backend.push(&samples, self.channels, self.rate)?;
                self.samples = self
                    .samples
                    .checked_add(i64::from(a.nb_samples))
                    .ok_or_else(|| Error::invalid_data("aac", "stream too long"))?;
                self.drain = true;
            }
        } else if !self.eos {
            self.backend.bed.finish();
            if let Some(pair) = &mut self.backend.pair {
                pair.finish();
            }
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
        self.backend = Elements::new(self.channels, self.bitrate);
        self.origin = None;
        self.samples = 0;
        self.eos = false;
        self.drain = false;
    }
}
