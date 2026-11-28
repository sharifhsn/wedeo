//! Full-width FLAC, including the 33-bit stereo side channel used by RFC 9639.
use super::{backend_error, bad};
use oxideav_flac::metadata::StreamInfo;
use wedeo_core::*;

pub(crate) struct FullWidth {
    media_edit: Option<(i64, EditSegment)>,
    presentation_start: Timestamp,
    info: StreamInfo,
    layout: ChannelLayout,
    ctx: CodecContext,
    packet: Option<Packet>,
    eos: bool,
    health: StreamHealth,
    verified: u64,
}
impl FullWidth {
    pub fn new(track: &TrackDescriptor, ctx: CodecContext) -> Result<Self> {
        let a = track.params.audio().ok_or_else(|| bad("expected audio"))?;
        let info = StreamInfo::parse(wedeo_syntax::flac::streaminfo(&a.extradata)?)
            .map_err(backend_error)?;
        let layout = if a.channel_layout.nb_channels == 0 {
            wedeo_syntax::flac::layout(&a.extradata)?
        } else {
            a.channel_layout.clone()
        };
        if layout.nb_channels != u32::from(info.channels)
            || (a.sample_rate != 0 && a.sample_rate != info.sample_rate)
        {
            return Err(bad("FLAC track parameters conflict with STREAMINFO"));
        }
        Ok(Self {
            media_edit: track.single_media_edit(),
            presentation_start: track.start_time.rescale(
                track.time_base,
                Rational::new(1, info.sample_rate as i32),
                Rounding::NearInf,
            ),
            info,
            ctx,
            layout,
            packet: None,
            eos: false,
            health: StreamHealth::new(),
            verified: 0,
        })
    }
    fn decode(&mut self, p: &Packet) -> Result<AudioBlock> {
        if let Some(track) = p.side_data.iter().find_map(|s| match s {
            SideData::OggLink { header, .. } => header.tracks.first(),
            _ => None,
        }) {
            self.info = Self::new(track, self.ctx.clone())?.info;
        }
        let head = oxideav_flac::frame::parse_frame_header(p.data.data()).map_err(backend_error)?;
        if head.sample_rate != 0 && head.sample_rate != self.info.sample_rate {
            return Err(bad("coded FLAC sample rate differs from STREAMINFO"));
        }
        let frame = oxideav_flac::decoder::decode_frame_channels(p.data.data(), &self.info)
            .map_err(backend_error)?;
        if frame.frame_byte_len != p.len()
            || frame.channels.len() != self.layout.nb_channels as usize
            || frame.bits_per_sample != u32::from(self.info.bits_per_sample)
        {
            return Err(bad("FLAC frame shape disagrees with STREAMINFO"));
        }
        let frames = frame.channels[0].len();
        let mut data = self
            .ctx
            .pool
            .acquire_reused(frames * frame.channels.len() * 4);
        let dst = data
            .try_data_mut()
            .ok_or_else(|| Error::internal("flac", "output buffer unavailable"))?;
        for (i, group) in dst.chunks_exact_mut(frame.channels.len() * 4).enumerate() {
            for (word, chan) in group.as_chunks_mut::<4>().0.iter_mut().zip(&frame.channels) {
                *word = (chan[i] << (32 - frame.bits_per_sample)).to_ne_bytes();
            }
        }
        let samples = Rational::new(1, self.info.sample_rate as i32);
        let mut a = AudioBlock::new(
            vec![data],
            frames as u32,
            SampleFormat::S32,
            self.info.sample_rate,
            self.layout.clone(),
        );
        a.pts = p.pts;
        a.time_base = p.time_base;
        let (mut start, end) = crate::decoder::extract_sample_trim(p);
        if let (Some((delay, edit)), Some(pts)) = (self.media_edit, p.pts.get()) {
            if let Some((skip, presented)) =
                edit.audio_preroll(delay, pts, p.time_base, self.info.sample_rate)
            {
                start = start.max(skip.min(i64::from(a.nb_samples)) as usize);
                a.pts = presented;
            } else {
                start = a.nb_samples as usize;
            }
        } else if start > 0
            && let (Some(pts), Some(origin)) = (p.pts.get(), self.presentation_start.get())
            && pts < rescale_q(origin, samples, p.time_base)
        {
            // A projected edit leaves the preroll PTS on the packet. Its
            // first emitted sample has advanced by the applied leading skip.
            a.pts = p
                .pts
                .checked_add(rescale_q(start.min(frames) as i64, samples, p.time_base))
                .unwrap_or(Timestamp::NONE);
        }
        if start != 0 || end != 0 {
            crate::decoder::trim_audio_block(&mut a, start, end);
        }
        a.duration = rescale_q(i64::from(a.nb_samples), samples, p.time_base);
        crate::decoder::propagate_non_trim_side_data(p, &mut a);
        self.verified += 1;
        Ok(a)
    }
}
impl Decoder for FullWidth {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.packet.is_some() {
            return Ok(SendStatus::Full);
        }
        self.packet = p.cloned();
        self.eos = p.is_none();
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(p) = self.packet.take() {
            match self.decode(&p) {
                Ok(a)
                    if a.nb_samples > 0 && !p.flags.contains(wedeo_core::PacketFlags::DISCARD) =>
                {
                    return Ok(RecvStatus::Ready(MediaUnit::Audio(a)));
                }
                Ok(_) => {}
                Err(e) => {
                    self.health.record(HealthEvent {
                        kind: HealthIssue::CorruptSyntax,
                        track: p.track_id,
                        pts: p.pts,
                        byte_offset: p.pos,
                        detail: "invalid FLAC frame or CRC-16",
                    });
                    if self.ctx.error_policy == ErrorPolicy::Strict {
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
        self.packet = None;
        self.eos = false;
    }
    fn verified_frame_crcs(&self) -> u64 {
        self.verified
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
