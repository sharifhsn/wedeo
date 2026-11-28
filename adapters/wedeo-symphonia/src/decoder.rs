use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::Arc;

use symphonia::core::codecs::DecoderOptions as SymphoniaDecoderOptions;
use symphonia::core::formats::Packet as SymphoniaPacket;

use wedeo_core::{
    AudioBlock, ChannelLayout, CodecContext, CodecId, Decoder, DecoderDescriptor, DecoderFactory,
    EditSegment, Error, ErrorPolicy, HealthEvent, HealthIssue, MediaType, MediaUnit, OptionSchema,
    Packet, Rational, RecvStatus, Registry, Result, SendStatus, SideData, StreamHealth, Timestamp,
    TrackDescriptor, TrackId, rescale_q,
};

use crate::codec_map::{default_bits_for_codec, wedeo_to_symphonia};
use crate::error::from_symphonia;
use crate::sample_format::audio_buffer_to_block;

const COMPONENT: &str = "symphonia/decoder";
static SYMPHONIA_DECODER_OPTIONS: &[OptionSchema] = &[];

/// Check if a codec ID is a PCM or ADPCM variant (these require
/// `max_frames_per_packet` to be set on symphonia's `CodecParameters`).
fn is_pcm_or_adpcm(id: CodecId) -> bool {
    matches!(
        id,
        CodecId::PcmS8
            | CodecId::PcmS16le
            | CodecId::PcmS16be
            | CodecId::PcmS24le
            | CodecId::PcmS24be
            | CodecId::PcmS32le
            | CodecId::PcmS32be
            | CodecId::PcmU8
            | CodecId::PcmU16le
            | CodecId::PcmU16be
            | CodecId::PcmU24le
            | CodecId::PcmU24be
            | CodecId::PcmU32le
            | CodecId::PcmU32be
            | CodecId::PcmF32le
            | CodecId::PcmF32be
            | CodecId::PcmF64le
            | CodecId::PcmF64be
            | CodecId::PcmAlaw
            | CodecId::PcmMulaw
            | CodecId::AdpcmMs
            | CodecId::AdpcmImaWav
    )
}

/// Extract cumulative `(skip_start, skip_end)` sample counts from `Packet::side_data`.
pub(crate) fn extract_sample_trim(pkt: &Packet) -> (usize, usize) {
    let mut skip_start = 0usize;
    let mut skip_end = 0usize;
    for sd in &pkt.side_data {
        if let SideData::SampleTrim {
            skip_start: s,
            skip_end: e,
        } = *sd
        {
            skip_start = skip_start.saturating_add(s as usize);
            skip_end = skip_end.saturating_add(e as usize);
        }
    }
    (skip_start, skip_end)
}

/// Copy non-`SampleTrim` side data entries from a packet onto a decoded `AudioBlock`.
pub(crate) fn propagate_non_trim_side_data(pkt: &Packet, block: &mut AudioBlock) {
    for sd in &pkt.side_data {
        if !matches!(
            sd,
            SideData::SampleTrim { .. }
                | SideData::NewExtradata(_)
                | SideData::OriginalLoasFrame { .. }
                | SideData::MpegTsStreamId(_)
                | SideData::AacRawBlocks(_)
                | SideData::OriginalAdtsFrame(_)
                | SideData::OggPage { .. }
                | SideData::OggLink { .. }
        ) {
            block.side_data.push(sd.clone());
        }
    }
}

/// Trim samples from the start and/or end of an `AudioBlock` for gapless playback.
///
/// Uses zero-copy `Buffer::subslice` views over the block's plane buffers.
pub(crate) fn trim_audio_block(block: &mut AudioBlock, trim_start: usize, trim_end: usize) {
    let nb_channels = block.channel_layout.nb_channels.max(1) as usize;
    let bytes_per_sample = block.format.bytes_per_sample();
    let total_samples = block.nb_samples as usize;

    let new_start = trim_start.min(total_samples);
    let new_end = total_samples.saturating_sub(trim_end).max(new_start);
    let new_nb_samples = new_end - new_start;

    if new_nb_samples == 0 {
        block.nb_samples = 0;
        block.planes.clear();
        block.duration = 0;
        return;
    }

    let sample_stride = if block.format.is_planar() {
        bytes_per_sample
    } else {
        nb_channels * bytes_per_sample
    };
    let start_byte = new_start * sample_stride;
    let end_byte = new_end * sample_stride;

    for plane in &mut block.planes {
        let actual_end = end_byte.min(plane.len());
        let actual_start = start_byte.min(actual_end);
        if let Some(sub) = plane.subslice(actual_start..actual_end) {
            *plane = sub;
        }
    }

    block.nb_samples = new_nb_samples as u32;
    block.duration = new_nb_samples as i64;
}

/// Symphonia decoder wrapper implementing `wedeo_core::Decoder`.
pub struct SymphoniaDecoderWrapper {
    inner: Backend,
    adpcm: Option<wedeo_syntax::adpcm::WavBlock>,
    pending_packets: VecDeque<Packet>,
    pending_aac_blocks: VecDeque<AudioBlock>,
    flac_checks: Option<u64>,
    drained: bool,
    pending_skip: usize,
    restart_aac: bool,
    alac_reorder: bool,
    vorbis: bool,
    sample_rate: u32,
    channel_layout: ChannelLayout,
    track_id: TrackId,
    track_time_base: Rational,
    presentation_start: Timestamp,
    media_edit: Option<(i64, EditSegment)>,
    ctx: CodecContext,
    health: StreamHealth,
}

enum DecodedPcm<'a> {
    Planes(symphonia::core::audio::AudioBufferRef<'a>),
    Packed(AudioBlock),
}

enum Backend {
    Mp2(Box<crate::mp2::Decode>),
    Mp3(Box<crate::mp3::Decode>),
    Vorbis(Box<crate::vorbis_decoder::Multi>),
    Aac(Box<crate::aac_decoder::AacDecoder>),
    Symphonia(Box<dyn symphonia::core::codecs::Decoder>),
    Ima(crate::ima::ImaWav),
    ImaQt(crate::ima::ImaQt),
}

impl SymphoniaDecoderWrapper {
    pub fn new(track: &TrackDescriptor, ctx: CodecContext) -> Result<Self> {
        let Some(audio) = track.params.audio() else {
            return Err(Error::invalid_argument(
                COMPONENT,
                "track does not carry AudioStreamParams",
            ));
        };

        let symphonia_codec = wedeo_to_symphonia(track.codec_id);
        if symphonia_codec == symphonia::core::codecs::CODEC_TYPE_NULL {
            return Err(Error::unsupported(
                COMPONENT,
                format!("unsupported codec {:?}", track.codec_id),
            ));
        }

        let mut sp = symphonia::core::codecs::CodecParameters::new();
        sp.for_codec(symphonia_codec);
        if audio.sample_rate > 0 {
            sp.with_sample_rate(audio.sample_rate);
        }

        if audio.channel_layout.nb_channels > 0 {
            let channels = crate::channel_layout::layout_to_channels(&audio.channel_layout);
            if !channels.is_empty() {
                sp.with_channels(channels);
            }
        }

        if track.codec_id == CodecId::Vorbis {
            let cfg = wedeo_syntax::vorbis::Headers::parse(&audio.extradata)?;
            sp.with_extra_data(cfg.symphonia_config().into_boxed_slice());
        } else if !audio.extradata.is_empty() {
            let config = if track.codec_id == CodecId::Flac {
                wedeo_syntax::flac::streaminfo(&audio.extradata)?
            } else if track.codec_id == CodecId::Alac {
                wedeo_syntax::alac::magic_cookie(&audio.extradata)?
            } else {
                &audio.extradata
            };
            sp.with_extra_data(config.into());
        }

        let bits = if audio.bits_per_coded_sample > 0 {
            audio.bits_per_coded_sample
        } else {
            default_bits_for_codec(track.codec_id)
        };
        if bits > 0 {
            sp.with_bits_per_coded_sample(bits);
            sp.with_bits_per_sample(bits);
        }

        let adpcm = wedeo_syntax::adpcm::WavBlock::from_audio(track.codec_id, audio)?;
        if let Some(block) = adpcm {
            sp.with_frames_per_block(block.frames_per_block() as u64);
            sp.with_max_frames_per_packet(block.frames_per_block() as u64);
        } else if audio.frame_size > 0 {
            sp.with_max_frames_per_packet(audio.frame_size as u64);
        } else if is_pcm_or_adpcm(track.codec_id) {
            sp.with_max_frames_per_packet(1152);
        }

        let opts = SymphoniaDecoderOptions::default();
        let registry = symphonia::default::get_codecs();
        let inner = if track.codec_id == CodecId::Mp3 {
            Backend::Mp3(Box::default())
        } else if track.codec_id == CodecId::Mp2 {
            Backend::Mp2(Box::new(crate::mp2::Decode::new(
                audio.sample_rate,
                audio.channel_layout.clone(),
            )))
        } else if track.codec_id == CodecId::Vorbis
            && (3..=8).contains(&audio.channel_layout.nb_channels)
        {
            let channels = sp
                .channels
                .ok_or_else(|| Error::invalid_data("vorbis", "missing speakers"))?;
            Backend::Vorbis(Box::new(crate::vorbis_decoder::Multi::new(
                &audio.extradata,
                symphonia::core::audio::SignalSpec::new(audio.sample_rate, channels),
            )?))
        } else if track.codec_id == CodecId::Aac
            && let Ok(asc) = wedeo_syntax::aac::parse_audio_specific_config(&audio.extradata)
            && crate::aac_decoder::AacDecoder::handles(&asc)
        {
            Backend::Aac(Box::new(crate::aac_decoder::AacDecoder::new(
                &audio.extradata,
                audio.sample_rate,
                audio.channel_layout.clone(),
            )?))
        } else if track.codec_id == CodecId::AdpcmImaQt {
            let channels = sp
                .channels
                .filter(|c| (1..=2).contains(&c.count()))
                .ok_or_else(|| Error::unsupported(COMPONENT, "IMA4 requires mono or stereo"))?;
            Backend::ImaQt(crate::ima::ImaQt::new(
                symphonia::core::audio::SignalSpec::new(audio.sample_rate, channels),
            ))
        } else if let Some(block) = adpcm
            && track.codec_id == CodecId::AdpcmImaWav
        {
            let channels = sp
                .channels
                .ok_or_else(|| Error::invalid_data(COMPONENT, "IMA WAV channel layout missing"))?;
            Backend::Ima(crate::ima::ImaWav::new(
                block,
                bits,
                symphonia::core::audio::SignalSpec::new(audio.sample_rate, channels),
            ))
        } else {
            Backend::Symphonia(
                registry
                    .make(&sp, &opts)
                    .map_err(|e| from_symphonia(COMPONENT, e))?,
            )
        };

        let track_time_base = if track.time_base.is_valid() {
            track.time_base
        } else if audio.sample_rate > 0 {
            Rational::new(1, audio.sample_rate as i32)
        } else {
            Rational::new(1, 48_000)
        };

        Ok(Self {
            inner,
            adpcm,
            pending_packets: VecDeque::new(),
            pending_aac_blocks: VecDeque::new(),
            flac_checks: (track.codec_id == CodecId::Flac).then_some(0),
            drained: false,
            pending_skip: 0,
            restart_aac: false,
            vorbis: track.codec_id == CodecId::Vorbis,
            alac_reorder: track.codec_id == CodecId::Alac && audio.channel_layout.nb_channels >= 7,
            sample_rate: audio.sample_rate,
            channel_layout: audio.channel_layout.clone(),
            track_id: track.id,
            track_time_base,
            presentation_start: track.start_time,
            media_edit: if matches!(
                track.codec_id,
                CodecId::Aac
                    | CodecId::Mp3
                    | CodecId::Mp2
                    | CodecId::Flac
                    | CodecId::Alac
                    | CodecId::AdpcmImaQt
            ) {
                track.single_media_edit()
            } else {
                None
            },
            ctx,
            health: StreamHealth::new(),
        })
    }
}

impl Decoder for SymphoniaDecoderWrapper {
    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<SendStatus> {
        match pkt {
            Some(p) => {
                self.pending_packets.push_back(p.clone());
                Ok(SendStatus::Accepted)
            }
            None => {
                self.drained = true;
                Ok(SendStatus::Accepted)
            }
        }
    }

    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(block) = self.pending_aac_blocks.pop_front() {
            return Ok(RecvStatus::Ready(MediaUnit::Audio(block)));
        }
        while let Some(pkt) = self.pending_packets.pop_front() {
            if self.restart_aac
                && let Backend::Symphonia(inner) = &mut self.inner
            {
                // Symphonia's AAC reset clears overlap, but retains the channel
                // pair's noise generator. A new decode epoch needs both reset.
                *inner = symphonia::default::get_codecs()
                    .make(inner.codec_params(), &SymphoniaDecoderOptions::default())
                    .map_err(|e| from_symphonia(COMPONENT, e))?;
                self.restart_aac = false;
            }
            if let Some(track) = pkt.side_data.iter().find_map(|s| match s {
                SideData::OggLink { header, .. } => header.tracks.first(),
                _ => None,
            }) {
                let fresh = Self::new(track, self.ctx.clone())?;
                self.inner = fresh.inner;
                self.pending_skip = 0;
            }
            if let Some(count) = self.flac_checks.as_mut() {
                let checked = pkt
                    .data
                    .data()
                    .split_last_chunk::<2>()
                    .map(|(body, end)| (u16::from_be_bytes(*end), crate::flac::crc16(body)));
                if !checked.is_some_and(|(stored, actual)| stored == actual) {
                    self.health.record(HealthEvent {
                        track: pkt.track_id,
                        pts: pkt.pts,
                        byte_offset: pkt.pos,
                        kind: HealthIssue::CorruptSyntax,
                        detail: "invalid FLAC frame CRC-16",
                    });
                    if self.ctx.error_policy == ErrorPolicy::Strict {
                        return Err(Error::corrupt("flac",checked.map_or_else(||"missing FLAC frame CRC-16".into(),|(stored,actual)|format!("FLAC frame CRC-16 mismatch: stored {stored:04x}, calculated {actual:04x}"))));
                    }
                    continue;
                }
                *count += 1;
            }
            let raw_ts = pkt.pts.get().unwrap_or(0).max(0) as u64;
            let mut raw_dur = pkt.duration.max(0) as u64;
            let mut data = Cow::Borrowed(pkt.data.data());
            let mut pad_frames = 0;
            if let Some(block) = self.adpcm {
                let valid = block.packet_frames(data.len() as u64);
                let tail = block.trailing_bytes(data.len());
                if data.is_empty() || tail > 0 {
                    if self.ctx.error_policy == ErrorPolicy::Strict {
                        return Err(Error::corrupt(
                            COMPONENT,
                            "incomplete WAV ADPCM header or channel group",
                        ));
                    }
                    self.health.record(HealthEvent {
                        track: pkt.track_id,
                        pts: pkt.pts,
                        byte_offset: pkt.pos,
                        kind: HealthIssue::TruncatedPacket,
                        detail: "incomplete WAV ADPCM header or channel group",
                    });
                    data = Cow::Borrowed(&pkt.data.data()[..data.len() - tail]);
                    if data.is_empty() {
                        continue;
                    }
                }
                let blocks = data.len().div_ceil(block.block_bytes());
                raw_dur = (blocks * block.frames_per_block()) as u64;
                // Symphonia expects complete fixed-size blocks. Only emit frames
                // backed by the bytes supplied in the last partial block.
                pad_frames = (raw_dur - valid) as usize;
                if data.len() != blocks * block.block_bytes() {
                    data.to_mut().resize(blocks * block.block_bytes(), 0);
                }
                if let Backend::Symphonia(inner) = &mut self.inner
                    && inner.codec_params().max_frames_per_packet.unwrap_or(0) < raw_dur
                {
                    let mut params = inner.codec_params().clone();
                    params.with_max_frames_per_packet(raw_dur);
                    *inner = symphonia::default::get_codecs()
                        .make(&params, &SymphoniaDecoderOptions::default())
                        .map_err(|e| from_symphonia(COMPONENT, e))?;
                }
            }
            // Matroska can carry Layer II frames under A_MPEG/L3 after an
            // MP4 packet copy. Like mpegaudiodec_template.c, select the layer
            // from the coded header. Keep the container's track identifier.
            if matches!(self.inner, Backend::Mp2(_) | Backend::Mp3(_))
                && let Some([0xff, flags, _, _]) = data.first_chunk::<4>()
                && flags & 0xe0 == 0xe0
            {
                use crate::raw_audio::FrameInfo;
                match (&self.inner, (flags >> 1) & 3) {
                    (Backend::Mp3(_), 2)
                        if <oxideav_mp2::FrameHeader as FrameInfo>::parse(&data)
                            .is_ok_and(|h| h.bytes() == data.len()) =>
                    {
                        self.inner = Backend::Mp2(Box::new(crate::mp2::Decode::new(
                            self.sample_rate,
                            self.channel_layout.clone(),
                        )));
                    }
                    (Backend::Mp2(_), 1)
                        if <rusty_mp3::header::FrameHeader as FrameInfo>::parse(&data)
                            .is_ok_and(|h| h.bytes() == data.len()) =>
                    {
                        self.inner = Backend::Mp3(Box::default());
                    }
                    _ => {}
                }
            }
            let extended_aac = matches!(self.inner, Backend::Aac(_));
            let decoded = match &mut self.inner {
                Backend::Mp3(decoder) => decoder
                    .frame(
                        &data,
                        self.sample_rate,
                        &self.channel_layout,
                        &self.ctx.pool,
                        self.ctx.error_policy == ErrorPolicy::Strict,
                    )
                    .map(|(block, missing)| {
                        if missing {
                            self.health.record(HealthEvent {
                                track: pkt.track_id,
                                pts: pkt.pts,
                                byte_offset: pkt.pos,
                                kind: HealthIssue::MissingRef,
                                detail: "MP3 reservoir preroll missing",
                            });
                        }
                        DecodedPcm::Packed(block)
                    }),
                Backend::Mp2(decoder) => decoder
                    .decode(&data, &self.ctx.pool)
                    .map(DecodedPcm::Packed),
                Backend::Vorbis(decoder) => decoder.decode(&data).map(DecodedPcm::Planes),
                Backend::Aac(decoder) => decoder
                    .decode(
                        &data,
                        wedeo_syntax::aac::declared_raw_blocks(&pkt),
                        &self.ctx.pool,
                    )
                    .map(DecodedPcm::Packed),
                Backend::ImaQt(decoder) => decoder.decode(&data).map(DecodedPcm::Planes),
                Backend::Ima(decoder) => decoder.decode(&data).map(DecodedPcm::Planes),
                Backend::Symphonia(decoder) => {
                    let packet = SymphoniaPacket::new_from_boxed_slice(
                        self.track_id.0,
                        raw_ts,
                        raw_dur,
                        data.into_owned().into_boxed_slice(),
                    );
                    decoder.decode(&packet).map(DecodedPcm::Planes)
                }
            };
            let decoded = match decoded {
                Ok(buf) => buf,
                Err(symphonia::core::errors::Error::Unsupported(why)) if extended_aac => {
                    return Err(Error::unsupported("aac", why));
                }
                Err(e) => {
                    if self.ctx.error_policy == ErrorPolicy::Strict {
                        return Err(Error::corrupt(
                            COMPONENT,
                            format!("symphonia decode error: {e}"),
                        ));
                    }
                    self.health.record(HealthEvent {
                        track: pkt.track_id,
                        pts: pkt.pts,
                        byte_offset: pkt.pos,
                        kind: HealthIssue::CorruptSyntax,
                        detail: "symphonia audio decode error",
                    });
                    continue;
                }
            };

            let effective_tb = if pkt.time_base.is_valid() {
                pkt.time_base
            } else {
                self.track_time_base
            };

            let mut block = match decoded {
                DecodedPcm::Packed(mut audio) => {
                    crate::sample_format::set_packet_time(
                        &mut audio,
                        pkt.pts,
                        pkt.duration,
                        effective_tb,
                    );
                    audio
                }
                DecodedPcm::Planes(decoded) => {
                    let spec = decoded.spec();
                    // Strict verification must not retag the decoder's sample rate or
                    // duplicate/drop channels to reconcile contradictory track metadata.
                    if self.ctx.error_policy == ErrorPolicy::Strict
                        && ((self.sample_rate != 0 && self.sample_rate != spec.rate)
                            || (self.channel_layout.nb_channels != 0
                                && self.channel_layout.nb_channels as usize
                                    != spec.channels.count()))
                    {
                        return Err(Error::invalid_data(
                            COMPONENT,
                            format!(
                                "decoded {} Hz / {} channels conflicts with track {} Hz / {} channels",
                                spec.rate,
                                spec.channels.count(),
                                self.sample_rate,
                                self.channel_layout.nb_channels
                            ),
                        ));
                    }
                    if self.channel_layout.nb_channels == 0 && spec.channels.count() > 0 {
                        self.channel_layout = crate::channel_layout::channels_to_layout(
                            spec.channels,
                            spec.channels.count(),
                        );
                    }
                    let effective_sr = if self.sample_rate > 0 {
                        self.sample_rate
                    } else {
                        spec.rate
                    };
                    audio_buffer_to_block(
                        &decoded,
                        effective_sr,
                        self.channel_layout.clone(),
                        pkt.pts,
                        pkt.duration,
                        effective_tb,
                        &self.ctx.pool,
                    )?
                }
            };
            let raw_samples = block.nb_samples as usize;
            let effective_sr = block.sample_rate;
            if self.alac_reorder && block.nb_samples != 0 {
                // Symphonia names ALAC surrounds as side speakers. At 7/8
                // channels its packed order also differs from alac_data.c.
                let channels = block.channel_layout.nb_channels as usize;
                let pcm = block.planes[0]
                    .try_data_mut()
                    .ok_or_else(|| Error::internal("alac", "decoded plane is shared"))?;
                for f in pcm.chunks_exact_mut(4 * channels) {
                    f[16..].rotate_left(4 * (channels - 6));
                }
            }
            if pkt.flags.contains(wedeo_core::PacketFlags::DISCARD) {
                continue;
            }
            let (mut trim_start, trim_end) = extract_sample_trim(&pkt);
            trim_start = trim_start.saturating_add(self.pending_skip);
            self.pending_skip = trim_start.saturating_sub(block.nb_samples as usize);
            if (pkt
                .side_data
                .iter()
                .any(|s| matches!(s, SideData::MpegTsStreamId(_)))
                || self.media_edit.is_none()
                    && self
                        .presentation_start
                        .get()
                        .zip(pkt.pts.get())
                        .is_some_and(|(origin, pts)| {
                            pts < rescale_q(origin, self.track_time_base, effective_tb)
                        })
                || self.vorbis
                || matches!(
                    self.inner,
                    Backend::ImaQt(_) | Backend::Mp2(_) | Backend::Mp3(_)
                ))
                && trim_start != 0
            {
                let ticks = rescale_q(
                    trim_start.min(block.nb_samples as usize) as i64,
                    Rational::new(1, effective_sr as i32),
                    effective_tb,
                );
                block.pts = block.pts.checked_add(ticks).unwrap_or(Timestamp::NONE);
            }
            // decode.c ignores an EOS discard larger than the decoder's final
            // window (possible when the first Vorbis audio page is also EOS).
            let trim_end = if trim_end > block.nb_samples as usize && self.vorbis {
                0
            } else {
                trim_end
            };
            let trim_end = trim_end.saturating_add(pad_frames);
            // Decode preroll to establish the AAC overlap state. Empty edits
            // shift presentation time without inserting silent PCM into this track.
            if let (Some((delay, edit)), Some(pts)) = (self.media_edit, pkt.pts.get()) {
                let Some((skip, presented)) =
                    edit.audio_preroll(delay, pts, effective_tb, effective_sr)
                else {
                    continue;
                };
                trim_start = trim_start.max(skip.min(i64::from(block.nb_samples)) as usize);
                block.pts = presented;
            }
            if trim_start > 0 || trim_end > 0 {
                trim_audio_block(&mut block, trim_start, trim_end);
                if block.nb_samples == 0 {
                    continue;
                }
                block.duration = rescale_q(
                    i64::from(block.nb_samples),
                    Rational::new(1, effective_sr as i32),
                    effective_tb,
                );
            }
            if self.adpcm.is_some() {
                block.duration = rescale_q(
                    i64::from(block.nb_samples),
                    Rational::new(1, effective_sr as i32),
                    effective_tb,
                );
            }
            propagate_non_trim_side_data(&pkt, &mut block);
            if pkt.time_base == wedeo_syntax::aac::ELEMENTARY_TIME_BASE
                && let Some(count) = wedeo_syntax::aac::declared_raw_blocks(&pkt).filter(|&n| n > 1)
            {
                // Each indexed ADTS packet has one timestamp, even when it
                // contains several decoder frames. Filters and encoders apply
                // their recording deadlines at each raw block boundary.
                let width = raw_samples / usize::from(count);
                if width == 0 || !raw_samples.is_multiple_of(usize::from(count)) {
                    return Err(Error::invalid_data(
                        "aac",
                        "inconsistent raw block sample count",
                    ));
                }
                let total = block.nb_samples as usize;
                let first = (width - trim_start % width).min(total);
                let tb = Rational::new(1, effective_sr as i32);
                for start in (first..total).step_by(width) {
                    let length = width.min(total - start);
                    let mut next = block.clone();
                    trim_audio_block(&mut next, start, total - start - length);
                    next.pts = block
                        .pts
                        .checked_add(rescale_q(start as i64, tb, effective_tb))
                        .unwrap_or(Timestamp::NONE);
                    next.duration = rescale_q(length as i64, tb, effective_tb);
                    self.pending_aac_blocks.push_back(next);
                }
                trim_audio_block(&mut block, 0, total - first);
                block.duration = rescale_q(first as i64, tb, effective_tb);
            }

            return Ok(RecvStatus::Ready(MediaUnit::Audio(block)));
        }

        if self.drained {
            Ok(RecvStatus::Eof)
        } else {
            Ok(RecvStatus::NeedMore)
        }
    }

    fn flush(&mut self) {
        self.pending_aac_blocks.clear();
        if let Backend::Mp3(decoder) = &mut self.inner {
            **decoder = Default::default();
        }
        if let Backend::Mp2(decoder) = &mut self.inner {
            decoder.reset();
        }
        if let Backend::Vorbis(decoder) = &mut self.inner {
            decoder.reset();
        }
        if let Backend::Aac(decoder) = &mut self.inner {
            decoder.reset();
        }
        if let Backend::ImaQt(decoder) = &mut self.inner {
            decoder.reset();
        }
        if let Backend::Symphonia(decoder) = &mut self.inner {
            self.restart_aac =
                decoder.codec_params().codec == symphonia::core::codecs::CODEC_TYPE_AAC;
            decoder.reset();
        }
        self.pending_packets.clear();
        self.drained = false;
        self.pending_skip = 0;
    }

    fn verified_frame_crcs(&self) -> u64 {
        self.flac_checks.unwrap_or(0)
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}

const fn audio_desc(
    codec_id: CodecId,
    name: &'static str,
    long_name: &'static str,
) -> DecoderDescriptor {
    DecoderDescriptor {
        codec_id,
        name,
        long_name,
        media_type: MediaType::Audio,
    }
}

static SYMPHONIA_DECODER_DESCRIPTORS: &[DecoderDescriptor] = &[
    audio_desc(CodecId::Ac3, "ac3", "Dolby Digital [OxideAV]"),
    audio_desc(CodecId::Eac3, "eac3", "Enhanced AC-3 [OxideAV]"),
    // Compressed & lossless codecs
    audio_desc(
        CodecId::Aac,
        "aac_symphonia",
        "AAC (Advanced Audio Coding) [symphonia]",
    ),
    audio_desc(
        CodecId::Alac,
        "alac_symphonia",
        "ALAC (Apple Lossless Audio Codec) [symphonia]",
    ),
    audio_desc(
        CodecId::Flac,
        "flac_symphonia",
        "FLAC (Free Lossless Audio Codec) [symphonia]",
    ),
    audio_desc(CodecId::WavPack, "wavpack_symphonia", "WavPack [OxideAV]"),
    audio_desc(
        CodecId::Mp1,
        "mp1_symphonia",
        "MP1 (MPEG audio layer 1) [symphonia]",
    ),
    audio_desc(
        CodecId::Mp2,
        "mp2_symphonia",
        "MP2 (MPEG audio layer 2) [symphonia]",
    ),
    audio_desc(
        CodecId::Mp3,
        "mp3_symphonia",
        "MP3 (MPEG audio layer 3) [rusty_mp3]",
    ),
    audio_desc(CodecId::Vorbis, "vorbis_symphonia", "Vorbis [symphonia]"),
    // ADPCM codecs
    audio_desc(CodecId::AdpcmImaQt, "adpcm_ima_qt", "QuickTime IMA ADPCM"),
    audio_desc(
        CodecId::AdpcmImaWav,
        "adpcm_ima_wav_symphonia",
        "ADPCM IMA WAV (2–5 bit, FFmpeg 9.1 arithmetic)",
    ),
    audio_desc(
        CodecId::AdpcmMs,
        "adpcm_ms_symphonia",
        "ADPCM Microsoft [symphonia]",
    ),
    // PCM codecs
    audio_desc(
        CodecId::PcmS8,
        "pcm_s8_symphonia",
        "PCM signed 8-bit [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU8,
        "pcm_u8_symphonia",
        "PCM unsigned 8-bit [symphonia]",
    ),
    audio_desc(
        CodecId::PcmS16le,
        "pcm_s16le_symphonia",
        "PCM signed 16-bit little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmS16be,
        "pcm_s16be_symphonia",
        "PCM signed 16-bit big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU16le,
        "pcm_u16le_symphonia",
        "PCM unsigned 16-bit little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU16be,
        "pcm_u16be_symphonia",
        "PCM unsigned 16-bit big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmS24le,
        "pcm_s24le_symphonia",
        "PCM signed 24-bit little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmS24be,
        "pcm_s24be_symphonia",
        "PCM signed 24-bit big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU24le,
        "pcm_u24le_symphonia",
        "PCM unsigned 24-bit little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU24be,
        "pcm_u24be_symphonia",
        "PCM unsigned 24-bit big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmS32le,
        "pcm_s32le_symphonia",
        "PCM signed 32-bit little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmS32be,
        "pcm_s32be_symphonia",
        "PCM signed 32-bit big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU32le,
        "pcm_u32le_symphonia",
        "PCM unsigned 32-bit little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmU32be,
        "pcm_u32be_symphonia",
        "PCM unsigned 32-bit big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmF32le,
        "pcm_f32le_symphonia",
        "PCM 32-bit float little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmF32be,
        "pcm_f32be_symphonia",
        "PCM 32-bit float big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmF64le,
        "pcm_f64le_symphonia",
        "PCM 64-bit float little-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmF64be,
        "pcm_f64be_symphonia",
        "PCM 64-bit float big-endian [symphonia]",
    ),
    audio_desc(
        CodecId::PcmAlaw,
        "pcm_alaw_symphonia",
        "PCM A-law [symphonia]",
    ),
    audio_desc(
        CodecId::PcmMulaw,
        "pcm_mulaw_symphonia",
        "PCM mu-law [symphonia]",
    ),
];

struct SymphoniaDecoderFactory {
    descriptor: &'static DecoderDescriptor,
}

impl DecoderFactory for SymphoniaDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        self.descriptor
    }

    fn open(&self, track: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        if track.codec_id == CodecId::Flac
            && let Some(ap) = track.params.audio()
            && wedeo_syntax::flac::geometry(&ap.extradata)?.2 > 24
        {
            return Ok(Box::new(crate::flac::decoder::FullWidth::new(track, ctx)?));
        }
        if matches!(track.codec_id, CodecId::Ac3 | CodecId::Eac3) {
            return Ok(Box::new(crate::ac3::Ac3Decoder::new(track, ctx)));
        }
        if track.codec_id == CodecId::WavPack {
            return Ok(Box::new(crate::wavpack::WvDecoder::new(track, ctx)?));
        }
        Ok(Box::new(SymphoniaDecoderWrapper::new(track, ctx)?))
    }

    fn open_ffmpeg(&self, track: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        if track.codec_id != CodecId::Aac {
            return self.open(track, ctx);
        }
        let mut decoder = SymphoniaDecoderWrapper::new(track, ctx)?;
        if let Backend::Aac(aac) = &mut decoder.inner {
            aac.use_ffmpeg_compatibility();
        }
        Ok(Box::new(decoder))
    }

    fn options(&self) -> &'static [OptionSchema] {
        SYMPHONIA_DECODER_OPTIONS
    }
}

pub(crate) fn register_decoders(reg: &mut Registry) {
    for desc in SYMPHONIA_DECODER_DESCRIPTORS {
        reg.register_decoder(Arc::new(SymphoniaDecoderFactory { descriptor: desc }));
    }
}
