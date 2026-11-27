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
            backend: streaming_encoder(bitrate),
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
    if layout.channels == wedeo_syntax::aac::channel_layout_from_config(channels).channels {
        return Ok(rusty_aac::audio_specific_config_bytes(
            rate,
            u16::from(channels),
        ));
    }
    let (back_center, lfe) = match layout.wav_channel_mask() {
        Some(0x103) => (true, false),  // front pair + back centre
        Some(0x607) => (false, false), // 5.0(side)
        Some(0x60f) => (false, true),  // 5.1(side)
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
    b.write_bits(if back_center { 1 } else { 2 }, 4); // front elements
    b.write_bits(u32::from(!back_center), 4); // side
    b.write_bits(u32::from(back_center), 4); // back
    b.write_bits(u32::from(lfe), 2);
    b.write_bits(0, 10); // data, coupling and mixdown flags
    if !back_center {
        b.write_bits(0, 5);
    } // front SCE tag 0
    b.write_bits(0x11, 5); // front CPE tag 1
    b.write_bits(if back_center { 0 } else { 0x12 }, 5); // back SCE 0 or side CPE 2
    if lfe {
        b.write_bits(3, 4);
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

struct Stream {
    backend: AacEncoder,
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
                self.backend
                    .push_pcm(&samples, self.channels, self.rate)
                    .map_err(|e| Error::invalid_data("aac", e.to_string()))?;
                self.samples = self
                    .samples
                    .checked_add(i64::from(a.nb_samples))
                    .ok_or_else(|| Error::invalid_data("aac", "stream too long"))?;
                self.drain = true;
            }
        } else if !self.eos {
            self.backend.finish();
            self.eos = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let coded = match self.backend.next_packet() {
            Ok(p) => p,
            Err(rusty_aac::Error::Again) => {
                self.drain = false;
                return Ok(RecvStatus::NeedMore);
            }
            Err(rusty_aac::Error::Eof) => return Ok(RecvStatus::Eof),
            Err(e) => return Err(Error::invalid_data("aac", e.to_string())),
        };
        let delay = self.backend.priming_samples();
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
        self.backend = streaming_encoder(self.bitrate);
        self.origin = None;
        self.samples = 0;
        self.eos = false;
        self.drain = false;
    }
}
