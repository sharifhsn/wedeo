//! Raw AC-3 syncframes, sample-domain decoding and standalone packet copy.
mod blocks;
mod encoder;
mod noise;
use crate::raw_audio::{Reader, id3_body};
use std::{io, sync::Arc};
use wedeo_core::*;
use wedeo_syntax::ac3::Header;

fn bad(reason: &'static str) -> Error {
    Error::invalid_data("ac3", reason)
}
fn io_error(err: io::Error) -> Error {
    Error::io("ac3", &err)
}
pub(crate) struct Ac3Decoder {
    enhanced: bool,
    dependent_states: Vec<oxideav_ac3::audblk::Ac3State>,
    negotiated: Option<(u32, ChannelLayout)>,
    edit: Option<(i64, EditSegment)>,
    state: Box<oxideav_ac3::audblk::Ac3State>,
    noise: noise::Dither,
    ctx: CodecContext,
    pending: Option<Packet>,
    eos: bool,
    health: StreamHealth,
}
impl Ac3Decoder {
    pub fn new(track: &TrackDescriptor, ctx: CodecContext) -> Self {
        Self {
            negotiated: track
                .params
                .audio()
                .map(|a| (a.sample_rate, a.channel_layout.clone())),
            dependent_states: Vec::new(),
            enhanced: track.codec_id == CodecId::Eac3,
            edit: track.single_media_edit(),
            state: Box::default(),
            noise: noise::Dither::default(),
            ctx,
            pending: None,
            eos: false,
            health: StreamHealth::new(),
        }
    }
    fn plane(&self, pcm: &[f32], channels: usize, src: usize) -> Result<Buffer> {
        let mut plane = self.ctx.pool.acquire_reused(4 * (pcm.len() / channels));
        let bytes = plane
            .try_data_mut()
            .ok_or_else(|| Error::internal("ac3", "unwritable output"))?;
        for (dest, frame) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(pcm.chunks_exact(channels))
        {
            *dest = frame[src].to_ne_bytes();
        }
        Ok(plane)
    }
    fn enhanced_planes(&mut self, data: &[u8]) -> Result<(Vec<Buffer>, ChannelLayout, u32, usize)> {
        use wedeo_syntax::ac3::EnhancedHeader;
        let first = EnhancedHeader::parse(data)?;
        let canonical = first.canonical_unit(data)?;
        let mut rest = canonical.as_ref();
        let n = first.blocks * 256;
        // Validate all CRCs before advancing any of the substream histories.
        while !rest.is_empty() {
            let h = EnhancedHeader::parse(rest)?;
            let (raw, tail) = rest.split_at(h.bytes);
            if !oxideav_ac3::crc::verify_eac3_syncframe(raw, raw.len()).all_ok() {
                return Err(Error::corrupt("eac3", "syncframe CRC mismatch"));
            }
            rest = tail;
        }
        let mut planes = std::collections::BTreeMap::new();
        let mut rest = canonical.as_ref();
        let mut part = 0;
        while !rest.is_empty() {
            let h = EnhancedHeader::parse(rest)?;
            let (raw, tail) = rest.split_at(h.bytes);
            let speakers = h.speaker_bits(raw)?;
            let ch = speakers.len();
            let state = if part == 0 {
                self.state.as_mut()
            } else {
                if self.dependent_states.len() < part {
                    self.dependent_states.push(Default::default());
                }
                &mut self.dependent_states[part - 1]
            };
            let mut pcm = vec![0.; n * ch];
            blocks::decode_enhanced(state, &mut self.noise, raw, &mut pcm).map_err(
                |e| match e {
                    oxideav_core::Error::Unsupported(msg) => Error::unsupported("eac3", msg),
                    other => Error::invalid_data("eac3", other.to_string()),
                },
            )?;
            for (i, speaker) in speakers.into_iter().enumerate() {
                planes.insert(speaker, self.plane(&pcm, ch, i)?);
            }
            rest = tail;
            part += 1;
        }
        let mask = planes.keys().fold(0, |mask, bit| mask | bit);
        let layout = ChannelLayout::from_wav_channel_mask(mask);
        if self
            .negotiated
            .as_ref()
            .is_some_and(|(rate, expected)| *rate != first.rate || expected != &layout)
        {
            return Err(Error::unsupported(
                "eac3",
                "signal changed after track negotiation",
            ));
        }
        Ok((planes.into_values().collect(), layout, first.rate, n))
    }
    fn decode(&mut self, p: &Packet) -> Result<AudioBlock> {
        let data = p.data.data();
        let (planes, layout, rate, n) = if self.enhanced {
            self.enhanced_planes(data)?
        } else {
            let h = Header::parse(data)?;
            if data.len() != h.bytes {
                return Err(bad("expected one complete AC-3 syncframe"));
            }
            let raw = h.canonical(data)?;
            if !oxideav_ac3::crc::verify_ac3_syncframe(&raw, raw.len()).all_ok() {
                return Err(Error::corrupt("ac3", "syncframe CRC mismatch"));
            }
            let si = oxideav_ac3::syncinfo::parse(&raw)
                .map_err(|e| Error::invalid_data("ac3", e.to_string()))?;
            let bsi = oxideav_ac3::bsi::parse(&raw[5..])
                .map_err(|e| Error::invalid_data("ac3", e.to_string()))?;
            let layout = h.config.layout();
            let ch = layout.nb_channels as usize;
            let mut decoded = vec![0f32; 1536 * ch];
            blocks::decode_frame(
                &mut self.state,
                &mut self.noise,
                &si,
                &bsi,
                &raw,
                &mut decoded,
            )
            .map_err(|e| Error::invalid_data("ac3", e.to_string()))?;
            let mut planes = Vec::with_capacity(ch);
            let map = oxideav_ac3::wave_order::wave_to_bitstream_map(bsi.acmod, bsi.lfeon);
            for &src in &map[..ch] {
                planes.push(self.plane(&decoded, ch, usize::from(src))?);
            }
            (planes, layout, h.config.rate(), 1536)
        };
        let mut out = AudioBlock::new(planes, n as u32, SampleFormat::F32Planar, rate, layout);
        out.pts = p.pts;
        out.time_base = p.time_base;
        out.duration = p.duration;
        let (mut start, mut end) = crate::decoder::extract_sample_trim(p);
        let samples = Rational::new(1, rate as i32);
        if let (Some((delay, edit)), Some(pts)) = (self.edit, p.pts.get()) {
            let first = rescale_q(edit.media_time.raw(), edit.time_base, p.time_base);
            let stop = rescale_q(
                edit.media_time.raw().saturating_add(edit.duration),
                edit.time_base,
                p.time_base,
            );
            start = start.max(
                rescale_q(first.saturating_sub(pts), p.time_base, samples).clamp(0, n as i64)
                    as usize,
            );
            // For a leading empty edit the MP4 demuxer resolves the
            // terminal discard in presentation ticks (as in mov.c).
            if (!self.enhanced || p.duration > 0)
                && edit.duration > 0
                && (delay == 0 || pts >= stop)
            {
                end = end.max(
                    n - rescale_q(stop.saturating_sub(pts), p.time_base, samples).clamp(0, n as i64)
                        as usize,
                );
            }
            out.pts = Timestamp::new(pts.saturating_sub(first).saturating_add(rescale_q(
                delay,
                edit.time_base,
                p.time_base,
            )));
        }
        if start != 0
            && let Some(pts) = out.pts.get()
        {
            out.pts = Timestamp::new(pts.saturating_add(rescale_q(
                start.min(n) as i64,
                samples,
                p.time_base,
            )));
        }
        if start != 0 || end != 0 {
            crate::decoder::trim_audio_block(&mut out, start, end);
            out.duration = rescale_q(
                i64::from(out.nb_samples),
                Rational::new(1, rate as i32),
                p.time_base,
            );
        }
        crate::decoder::propagate_non_trim_side_data(p, &mut out);
        Ok(out)
    }
}
impl Decoder for Ac3Decoder {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.pending.is_some() {
            return Ok(SendStatus::Full);
        }
        self.pending = p.cloned();
        self.eos = p.is_none();
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(p) = self.pending.take() {
            match self.decode(&p) {
                Ok(b)
                    if b.nb_samples > 0 && !p.flags.contains(wedeo_core::PacketFlags::DISCARD) =>
                {
                    return Ok(RecvStatus::Ready(MediaUnit::Audio(b)));
                }
                Ok(_) => {}
                Err(e) => {
                    *self.state = Default::default();
                    self.dependent_states.clear();
                    self.noise = noise::Dither::default();
                    self.health.record(HealthEvent {
                        track: p.track_id,
                        pts: p.pts,
                        byte_offset: p.pos,
                        kind: HealthIssue::CorruptSyntax,
                        detail: "invalid AC-3 syncframe",
                    });
                    if self.ctx.error_policy == ErrorPolicy::Strict
                        || e.kind == ErrorKind::Unsupported
                    {
                        return Err(e);
                    }
                }
            }
        }
        Ok(if self.eos {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        *self.state = Default::default();
        self.dependent_states.clear();
        self.noise = noise::Dither::default();
        self.eos = false;
        self.pending = None;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "ac3",
            long_name: "Raw Dolby Digital",
            extensions: &["ac3"],
            mime_types: &["audio/ac3"],
        }
    }
    fn probe(&self, b: &[u8], ext: Option<&str>) -> u8 {
        let b = if let Some(n) = id3_body(b) {
            match b.get(10 + n..) {
                Some(tail) => tail,
                None if ext == Some("ac3") => return 65,
                None => return 0,
            }
        } else {
            b
        };
        let Ok(h) = Header::parse(b) else {
            return 0;
        };
        if b.get(h.bytes..)
            .is_some_and(|tail| Header::parse(tail).is_ok())
        {
            return 95;
        }
        if b.len() >= h.bytes || ext == Some("ac3") {
            70
        } else {
            15
        }
    }
    fn open(&self, src: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::<Header>::open(src)?))
    }
}
struct Writer {
    sink: Box<dyn ByteSink>,
    id: Option<TrackId>,
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("one AC-3 track required"));
        };
        if self.id.is_some() || t.codec_id != CodecId::Ac3 {
            return Err(bad("expected one AC-3 track"));
        }
        self.id = Some(t.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.id != Some(p.track_id) || Header::parse(p.data.data())?.bytes != p.len() {
            return Err(bad("invalid output syncframe"));
        }
        self.sink.write_all(p.data.data()).map_err(io_error)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(io_error)
    }
}
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "ac3",
            long_name: "Raw Dolby Digital",
            extensions: &["ac3"],
            mime_types: &["audio/ac3"],
            default_audio: CodecId::Ac3,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer { sink, id: None }))
    }
}
pub(crate) fn register(r: &mut Registry) {
    r.register_demuxer(Arc::new(Factory));
    for codec in [CodecId::Ac3, CodecId::Eac3] {
        r.register_encoder(Arc::new(encoder::Factory(codec)));
    }
    super::eac3::register(r);
    r.register_muxer(Arc::new(Factory));
}
