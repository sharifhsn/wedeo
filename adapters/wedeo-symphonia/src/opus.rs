use std::collections::VecDeque;
use std::sync::Arc;

use opus1::multistream::{ChannelMappingTable, MultistreamDecoder};

use wedeo_core::{
    AudioBlock, ChannelLayout, CodecContext, CodecId, Decoder, DecoderDescriptor, DecoderFactory,
    Error, ErrorPolicy, HealthEvent, HealthIssue, MediaType, MediaUnit, OptionSchema, Packet,
    Rational, RecvStatus, Registry, Result, SampleFormat, SendStatus, StreamHealth, Timestamp,
    TrackDescriptor, rescale_q,
};

use crate::decoder::{extract_sample_trim, propagate_non_trim_side_data, trim_audio_block};

const COMPONENT: &str = "symphonia/opus";

static OPUS_DECODER_DESCRIPTOR: DecoderDescriptor = DecoderDescriptor {
    codec_id: CodecId::Opus,
    name: "opus_symphonia",
    long_name: "Opus audio decoder [opus1 pure-Rust]",
    media_type: MediaType::Audio,
};

static OPUS_DECODER_OPTIONS: &[OptionSchema] = &[OptionSchema {
    name: "apply_phase_inv",
    kind: wedeo_core::OptionKind::Bool,
    default: "true",
    help: "Apply CELT intensity stereo phase inversion",
}];

/// Maximum Opus packet duration is 120 ms (5760 samples/ch at 48 kHz).
const MAX_OPUS_FRAME_SAMPLES: usize = 5760;

/// Opus decoder wrapper using the pure-Rust `opus1` crate (libopus 1.x port).
///
/// Opus always decodes at 8/12/16/24/48 kHz internally. We decode to
/// `SampleFormat::F32` at the nearest valid Opus output rate (48 kHz by default).
pub struct OpusDecoderWrapper {
    inner: OpusStreams,
    timeline: Option<super::opus_silk::Timeline>,
    ffmpeg_phase_inversion: Option<bool>,
    pending_packets: VecDeque<Packet>,
    drained: bool,
    sample_rate: u32,
    channels: usize,
    channel_layout: ChannelLayout,
    track_time_base: Rational,
    edit: Option<(i64, wedeo_core::EditSegment)>,
    header_skip: usize,
    skip_left: Option<usize>,
    first_packet: Option<(Option<u64>, Timestamp)>,
    ctx: CodecContext,
    health: StreamHealth,
    /// Reusable decode buffer (`f32`, interleaved, max 120 ms frame).
    decode_buf: Vec<f32>,
}

pub(super) enum OpusStreams {
    Single(opus1::OpusDecoder),
    Mapped(Box<MultistreamDecoder>),
}

// Indices into the Opus family-1 (Vorbis order) map for each native PCM
// channel, in FFmpeg's ff_vorbis_channel_layout_offsets order.
pub(crate) const VORBIS_ORDER: [&[usize]; 8] = [
    &[0],
    &[0, 1],
    &[0, 2, 1],
    &[0, 1, 2, 3],
    &[0, 2, 1, 3, 4],
    &[0, 2, 1, 5, 3, 4],
    &[0, 2, 1, 6, 5, 3, 4],
    &[0, 2, 1, 7, 5, 6, 3, 4],
];

impl OpusDecoderWrapper {
    pub fn new(track: &TrackDescriptor, ctx: CodecContext) -> Result<Self> {
        Self::with_compatibility(track, ctx, None)
    }

    fn with_compatibility(
        track: &TrackDescriptor,
        ctx: CodecContext,
        ffmpeg_phase_inversion: Option<bool>,
    ) -> Result<Self> {
        let Some(audio) = track.params.audio() else {
            return Err(Error::invalid_argument(
                COMPONENT,
                "track does not carry AudioStreamParams",
            ));
        };

        let head = audio.extradata.strip_prefix(b"OpusHead");
        if head.is_some_and(|h| h.len() < 11 || h[0] > 15 || h[1] == 0) {
            return Err(Error::invalid_data(COMPONENT, "invalid OpusHead"));
        }
        let channels = head.map_or_else(
            || match audio.channel_layout.nb_channels {
                0 => 2,
                n => n as usize,
            },
            |h| usize::from(h[1]),
        );
        let (opus_rate, sample_rate) = match audio.sample_rate {
            8_000 => (opus1::SampleRate::Hz8000, 8_000),
            12_000 => (opus1::SampleRate::Hz12000, 12_000),
            16_000 => (opus1::SampleRate::Hz16000, 16_000),
            24_000 => (opus1::SampleRate::Hz24000, 24_000),
            _ => (opus1::SampleRate::Hz48000, 48_000),
        };

        let gain = head.map_or(0, |h| i16::from_le_bytes([h[8], h[9]]));
        let family = head.map_or(0, |h| h[10]);
        let init_error = |e| Error::invalid_data(COMPONENT, format!("Opus decoder: {e}"));
        let (inner, channel_layout) = match (family, head) {
            (0, _) if channels <= 2 => {
                let count = if channels == 1 {
                    opus1::Channels::Mono
                } else {
                    opus1::Channels::Stereo
                };
                let mut dec = opus1::OpusDecoder::new(opus_rate, count).map_err(init_error)?;
                dec.set_gain(gain);
                if let Some(enabled) = ffmpeg_phase_inversion {
                    dec.set_channel_first_anticollapse(true);
                    dec.set_phase_inversion_disabled(!enabled);
                    dec.enable_silk_layers();
                }
                (
                    OpusStreams::Single(dec),
                    ChannelLayout::default_for_count(channels as u32),
                )
            }
            (1 | 255, Some(header)) if family == 255 || channels <= 8 => {
                let mut table = ChannelMappingTable::parse(family, channels as u8, &header[11..])
                    .ok_or_else(|| {
                    Error::invalid_data(COMPONENT, "truncated Opus channel mapping table")
                })?;
                if family == 1 {
                    table.mapping = VORBIS_ORDER[channels - 1]
                        .iter()
                        .map(|&i| table.mapping[i])
                        .collect();
                }
                let mut dec = MultistreamDecoder::from_mapping_table(opus_rate, &table)
                    .map_err(init_error)?;
                dec.set_gain(gain);
                if let Some(enabled) = ffmpeg_phase_inversion {
                    for i in 0..dec.layout().streams() {
                        let stream = dec.stream_decoder_mut(i).unwrap();
                        stream.set_channel_first_anticollapse(true);
                        stream.set_phase_inversion_disabled(!enabled);
                        stream.enable_silk_layers();
                    }
                }
                // RFC 7845 family 1 has a fixed speaker assignment for each count.
                let layout = if family == 255 {
                    ChannelLayout::unspec(channels as u32)
                } else {
                    wedeo_syntax::vorbis::layout(channels as u32)
                };
                (OpusStreams::Mapped(Box::new(dec)), layout)
            }
            _ => {
                return Err(Error::unsupported(
                    COMPONENT,
                    format!("Opus mapping family {family} with {channels} channels"),
                ));
            }
        };
        let max_frame = MAX_OPUS_FRAME_SAMPLES * channels;

        let track_time_base = if track.time_base.is_valid() {
            track.time_base
        } else {
            Rational::new(1, sample_rate as i32)
        };

        Ok(Self {
            inner,
            timeline: None,
            ffmpeg_phase_inversion,
            pending_packets: VecDeque::new(),
            drained: false,
            sample_rate,
            channels,
            channel_layout,
            track_time_base,
            edit: track.single_media_edit(),
            header_skip: head.map_or(0, |h| {
                rescale_q(
                    i64::from(u16::from_le_bytes([h[2], h[3]])),
                    Rational::new(1, 48000),
                    Rational::new(1, sample_rate as i32),
                ) as usize
            }),
            skip_left: None,
            first_packet: None,
            ctx,
            health: StreamHealth::new(),
            decode_buf: vec![0.0f32; max_frame],
        })
    }
}

impl OpusDecoderWrapper {
    fn decode_next(&mut self) -> Result<Option<(Packet, usize)>> {
        loop {
            if let Some(timeline) = self.timeline.as_mut() {
                let boundary = self.pending_packets.front().is_some_and(|pkt| {
                    pkt.side_data
                        .iter()
                        .any(|s| matches!(s, wedeo_core::SideData::OggLink { .. }))
                });
                if boundary || (self.drained && self.pending_packets.is_empty()) {
                    let tail = timeline.finish(&mut self.decode_buf)?;
                    self.timeline = None;
                    if tail.is_some() {
                        return Ok(tail);
                    }
                } else if !timeline.active() {
                    self.timeline = None;
                }
            }
            let Some(pkt) = self.pending_packets.pop_front() else {
                return Ok(None);
            };
            if let Some(track) = pkt.side_data.iter().find_map(|s| match s {
                wedeo_core::SideData::OggLink { header, .. } => header.tracks.first(),
                _ => None,
            }) {
                let fresh =
                    Self::with_compatibility(track, self.ctx.clone(), self.ffmpeg_phase_inversion)?;
                self.inner = fresh.inner;
                self.header_skip = fresh.header_skip;
                self.skip_left = None;
                self.first_packet = None;
            }

            let data = pkt.data.data();

            let result = match &mut self.inner {
                OpusStreams::Single(dec) => {
                    dec.decode(data, MAX_OPUS_FRAME_SAMPLES, &mut self.decode_buf)
                }
                OpusStreams::Mapped(dec) => {
                    dec.decode(data, MAX_OPUS_FRAME_SAMPLES, &mut self.decode_buf)
                }
            };
            let samples_per_channel = match result {
                Ok(n) => n,
                Err(e) => {
                    if self.ctx.error_policy == ErrorPolicy::Strict {
                        return Err(Error::corrupt(COMPONENT, format!("opus decode: {e}")));
                    }
                    self.health.record(HealthEvent {
                        track: pkt.track_id,
                        pts: pkt.pts,
                        byte_offset: pkt.pos,
                        kind: HealthIssue::CorruptSyntax,
                        detail: "opus audio decode error",
                    });
                    continue;
                }
            };

            let n = samples_per_channel;
            if self.ffmpeg_phase_inversion.is_some() {
                let split = match &self.inner {
                    OpusStreams::Single(d) => d.has_silk_layers(),
                    OpusStreams::Mapped(d) => (0..d.layout().streams())
                        .any(|i| d.stream_decoder(i).is_some_and(|s| s.has_silk_layers())),
                };
                if split || self.timeline.is_some() {
                    let timeline = self.timeline.get_or_insert_with(|| {
                        super::opus_silk::Timeline::new(&self.inner, self.channels)
                    });
                    let count = timeline.push(&pkt, &mut self.decode_buf, n, &mut self.inner)?;
                    if count == 0 {
                        continue;
                    }
                    return Ok(Some((pkt, count)));
                }
            }
            return Ok(Some((pkt, n)));
        }
    }
}

impl Decoder for OpusDecoderWrapper {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        match packet {
            Some(pkt) => {
                self.pending_packets.push_back(pkt.clone());
                Ok(SendStatus::Accepted)
            }
            None => {
                self.drained = true;
                Ok(SendStatus::Accepted)
            }
        }
    }

    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        while let Some((pkt, samples_per_channel)) = self.decode_next()? {
            let total_samples = samples_per_channel * self.channels;
            let mut plane = self.ctx.pool.acquire_reused(total_samples * 4);
            let bytes = plane
                .try_data_mut()
                .ok_or_else(|| Error::internal(COMPONENT, "pooled Opus buffer is not writable"))?;
            for (dst, sample) in bytes
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&self.decode_buf[..total_samples])
            {
                dst.copy_from_slice(&sample.to_ne_bytes());
            }
            let mut block = AudioBlock::new(
                vec![plane],
                samples_per_channel as u32,
                SampleFormat::F32,
                self.sample_rate,
                self.channel_layout.clone(),
            );
            block.time_base = if pkt.time_base.is_valid() {
                pkt.time_base
            } else {
                self.track_time_base
            };
            let sample_tb = Rational::new(1, self.sample_rate as i32);
            block.pts = pkt.pts;
            block.duration = if pkt.duration > 0 {
                pkt.duration
            } else {
                rescale_q(samples_per_channel as i64, sample_tb, block.time_base)
            };

            let key = (pkt.pos, pkt.pts);
            let first = *self.first_packet.get_or_insert(key) == key;
            let (packet_skip, trim_end) = extract_sample_trim(&pkt);
            let trim_end =
                if self.ffmpeg_phase_inversion.is_some() && trim_end > samples_per_channel {
                    0
                } else {
                    trim_end
                };
            let mut skip = self
                .skip_left
                .unwrap_or(if first { self.header_skip } else { 0 });
            // FFmpeg's discard_samples replaces outstanding decoder delay with
            // explicit packet skip side data. The same priming is applied once.
            if packet_skip > 0 {
                skip = packet_skip;
            }
            let mut edit_skip = 0usize;
            if let (Some((delay, edit)), Some(pts)) = (self.edit, pkt.pts.get()) {
                let Some((preroll, presented)) =
                    edit.audio_preroll(delay, pts, block.time_base, self.sample_rate)
                else {
                    continue;
                };
                edit_skip = preroll as usize;
                skip = skip.max(edit_skip);
                block.pts = presented;
            }
            let trim_start = skip.min(samples_per_channel);
            self.skip_left = Some(skip - trim_start);
            if trim_start > 0 || trim_end > 0 {
                let advance = rescale_q(trim_start as i64, sample_tb, block.time_base);
                let original_duration = block.duration;
                trim_audio_block(&mut block, trim_start, trim_end);
                if block.nb_samples == 0 {
                    continue;
                }
                if let Some(pts) = block.pts.get() {
                    let extra = rescale_q(
                        trim_start.saturating_sub(edit_skip) as i64,
                        sample_tb,
                        block.time_base,
                    );
                    block.pts = Timestamp::new(pts.saturating_add(extra));
                }
                block.duration = if trim_end > 0 {
                    rescale_q(i64::from(block.nb_samples), sample_tb, block.time_base)
                } else {
                    original_duration.saturating_sub(advance).max(0)
                };
            }
            if pkt.flags.contains(wedeo_core::PacketFlags::DISCARD) {
                continue;
            }
            propagate_non_trim_side_data(&pkt, &mut block);

            return Ok(RecvStatus::Ready(MediaUnit::Audio(block)));
        }

        if self.drained {
            Ok(RecvStatus::Eof)
        } else {
            Ok(RecvStatus::NeedMore)
        }
    }

    fn flush(&mut self) {
        self.timeline = None;
        match &mut self.inner {
            OpusStreams::Single(dec) => dec.reset_state(),
            OpusStreams::Mapped(dec) => dec.reset_state(),
        }
        self.skip_left = None;
        self.pending_packets.clear();
        self.drained = false;
    }

    fn health(&self) -> &StreamHealth {
        &self.health
    }
}

pub struct OpusDecoderFactory;

/// Open the native Opus decoder with FFmpeg reconstruction and the selected CELT intensity stereo mode.
pub fn open_ffmpeg(
    track: &TrackDescriptor,
    ctx: CodecContext,
    apply_phase_inversion: bool,
) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(OpusDecoderWrapper::with_compatibility(
        track,
        ctx,
        Some(apply_phase_inversion),
    )?))
}

impl DecoderFactory for OpusDecoderFactory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &OPUS_DECODER_DESCRIPTOR
    }

    fn open(&self, track: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(OpusDecoderWrapper::new(track, ctx)?))
    }

    fn open_ffmpeg(&self, track: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        open_ffmpeg(track, ctx, true)
    }

    fn options(&self) -> &'static [OptionSchema] {
        OPUS_DECODER_OPTIONS
    }
}

pub(crate) fn register_opus_decoder(reg: &mut Registry) {
    reg.register_decoder(Arc::new(OpusDecoderFactory));
}

#[cfg(test)]
mod tests {
    use super::*;
    use wedeo_core::{AudioStreamParams, Buffer, ErrorKind, StreamParams, Timestamp, TrackId};

    #[test]
    fn opus_decoder_open_and_error_policy() {
        let mut audio = AudioStreamParams::new(48_000, SampleFormat::F32, ChannelLayout::unspec(0));
        // Extradata with OpusHead specifying 2 channels
        let mut head = b"OpusHead\x01\x02".to_vec();
        head.extend_from_slice(&[0u8; 9]);
        audio.extradata = head;

        let track = TrackDescriptor::new(
            TrackId(0),
            CodecId::Opus,
            Rational::new(1, 48_000),
            StreamParams::Audio(audio),
        );

        // Resilient mode records health event on empty/invalid opus packet
        let mut dec = OpusDecoderWrapper::new(&track, CodecContext::default()).unwrap();
        assert_eq!(dec.channel_layout, ChannelLayout::stereo());

        let empty_pkt = Packet::new(
            Buffer::from_slice(&[0x03]),
            TrackId(0),
            Rational::new(1, 48_000),
        );
        dec.send_packet(Some(&empty_pkt)).unwrap();
        assert!(matches!(dec.receive().unwrap(), RecvStatus::NeedMore));
        assert_eq!(dec.health().corrupt_packets, 1);

        // Strict mode returns CorruptStream on invalid packet
        let strict_ctx = CodecContext {
            error_policy: ErrorPolicy::Strict,
            ..Default::default()
        };
        let mut strict_dec = OpusDecoderWrapper::new(&track, strict_ctx).unwrap();
        let mut bad_pkt = Packet::new(
            Buffer::from_slice(&[0x03]),
            TrackId(0),
            Rational::new(1, 48_000),
        );
        bad_pkt.pts = Timestamp::new(0);
        strict_dec.send_packet(Some(&bad_pkt)).unwrap();
        assert_eq!(
            strict_dec.receive().unwrap_err().kind,
            ErrorKind::CorruptStream
        );
    }
}
