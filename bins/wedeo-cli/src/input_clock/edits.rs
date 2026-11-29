use wedeo::core::*;

/// Decoder settings and original media edits bound to one physical input track.
#[derive(Clone, Default)]
pub(crate) struct SourceAudio {
    edit: Option<(i64, EditSegment)>,
    opus_phase_inversion: Option<String>,
    pub copy_padding: Option<u32>,
}

impl SourceAudio {
    pub fn for_input(
        header: &ContainerHeader,
        output: &str,
        visible: usize,
        clock: Option<&super::InputClock>,
    ) -> Result<Vec<Self>> {
        let mut tracks = if clock.is_some() && header.format_name == "mp4" {
            header
                .tracks
                .iter()
                .map(|track| Self::from_movie(track, output))
                .collect()
        } else {
            vec![Self::default(); header.tracks.len()]
        };
        if let Some(clock) = clock.filter(|c| !c.opus_phase_options.is_empty()) {
            for (rule, value) in &clock.opus_phase_options {
                let matches = rule.matching_ports(&header.tracks[..visible]);
                let mut used = false;
                for port in matches {
                    if header.tracks[port].codec_id == CodecId::Opus {
                        tracks[port].opus_phase_inversion = Some(value.clone());
                        used = true;
                    }
                }
                if !used {
                    return Err(Error::invalid_argument(
                        "ffmpeg/codec",
                        "apply_phase_inv does not select an Opus input",
                    ));
                }
            }
        }
        Ok(tracks)
    }

    fn from_movie(track: &TrackDescriptor, output: &str) -> Self {
        let Some((audio, (delay, mut media))) = track.params.audio().zip(track.single_media_edit())
        else {
            return Self::default();
        };
        // With no initial sample index mov_fix_index cannot establish a skip.
        // A lone open edit shifts these fragment timestamps. A preceding empty
        // edit carries an independent delay on a gapless transfer.
        if delay == 0
            && track.nb_frames.is_none()
            && matches!(track.audio_extent, Some(AudioExtent::OpenEdit))
            && track.indexed_gapless().is_none()
            && matches!(
                track.codec_id,
                CodecId::Mp2 | CodecId::Mp3 | CodecId::Ac3 | CodecId::Eac3
            )
        {
            media.media_time = Timestamp::new(0);
        }
        let copy_padding = (matches!(output, "mkv" | "matroska" | "webm")
            && matches!(
                track.codec_id,
                CodecId::Aac
                    | CodecId::Mp2
                    | CodecId::Mp3
                    | CodecId::Ac3
                    | CodecId::Eac3
                    | CodecId::Opus
            ))
        .then(|| {
            rescale_q(
                media.media_time.raw(),
                media.time_base,
                Rational::new(1, audio.sample_rate.max(1) as i32),
            )
            .clamp(0, i64::from(u32::MAX)) as u32
        });
        Self {
            edit: Some((delay, media)),
            copy_padding,
            ..Default::default()
        }
    }

    pub fn open_decoder(
        &self,
        factory: &dyn DecoderFactory,
        track: &TrackDescriptor,
        ctx: CodecContext,
    ) -> Result<Box<dyn Decoder>> {
        let open = |track: &TrackDescriptor, ctx| match &self.opus_phase_inversion {
            Some(value) => {
                let enabled = parse_bool_option(value).ok_or_else(|| {
                    Error::invalid_argument(
                        "ffmpeg/codec",
                        format!("invalid apply_phase_inv: {value}"),
                    )
                })?;
                wedeo::codecs::symphonia::opus::open_ffmpeg(track, ctx, enabled)
            }
            None => factory.open_ffmpeg(track, ctx),
        };
        let Some(((delay, media), (presentation, shifted))) =
            self.edit.zip(track.single_media_edit())
        else {
            return open(track, ctx);
        };
        let offset = presentation.saturating_sub(delay).saturating_add(
            media
                .media_time
                .raw()
                .saturating_sub(shifted.media_time.raw()),
        );
        if presentation == delay && media.media_time == shifted.media_time {
            return open(track, ctx);
        }
        // Packet copies express the input shift in a movie edit. A decoder
        // must apply the source edit, then shift the frames that it emits.
        let mut source = track.clone();
        source.edit_list.clear();
        if delay > 0 {
            source.edit_list.push(EditSegment {
                media_time: Timestamp::NONE,
                duration: delay,
                ..media
            });
        }
        source.edit_list.push(media);
        let inner = open(&source, ctx)?;
        if offset == 0 {
            return Ok(inner);
        }
        Ok(Box::new(ShiftedOutput {
            inner,
            offset,
            time_base: media.time_base,
        }))
    }
}

/// A decoded video export writes a fresh track without the input MOV edit list.
/// Transfer its simple media-time offset to the output pictures.
pub(crate) fn movie_video_output(
    inner: Box<dyn Decoder>,
    track: &TrackDescriptor,
) -> Box<dyn Decoder> {
    if let Some((delay, edit)) = track.single_media_edit() {
        let offset = delay.saturating_sub(edit.media_time.raw());
        if offset != 0 {
            return Box::new(ShiftedOutput {
                inner,
                offset,
                time_base: edit.time_base,
            });
        }
    }
    inner
}

struct ShiftedOutput {
    inner: Box<dyn Decoder>,
    offset: i64,
    time_base: Rational,
}
impl Decoder for ShiftedOutput {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        self.inner.send_packet(packet)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        let mut result = self.inner.receive()?;
        if let RecvStatus::Ready(unit) = &mut result {
            let (pts, base) = match unit {
                MediaUnit::Audio(b) => (&mut b.pts, b.time_base),
                MediaUnit::Video(f) => (&mut f.pts, f.time_base),
                _ => return Ok(result),
            };
            *pts = pts
                .checked_add(rescale_q(self.offset, self.time_base, base))
                .unwrap_or(Timestamp::NONE);
        }
        Ok(result)
    }
    fn flush(&mut self) {
        self.inner.flush();
    }
    fn verified_frame_crcs(&self) -> u64 {
        self.inner.verified_frame_crcs()
    }
    fn health(&self) -> &StreamHealth {
        self.inner.health()
    }
}
