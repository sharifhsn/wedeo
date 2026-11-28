use wedeo::core::*;

/// A movie edit describes the source samples to present. Offsetting their
/// timestamps must not move the decoder's media in-point into that audio.
#[derive(Clone, Copy, Default)]
pub(crate) struct SourceTiming {
    edit: Option<(i64, EditSegment)>,
    pub copy_padding: Option<u32>,
}

impl SourceTiming {
    pub fn for_input(header: &ContainerHeader, output: &str, ffmpeg: bool) -> Vec<Self> {
        if !ffmpeg || header.format_name != "mp4" {
            return vec![Self::default(); header.tracks.len()];
        }
        header
            .tracks
            .iter()
            .map(|track| Self::from_movie(track, output))
            .collect()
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
        }
    }

    pub fn open_decoder(
        self,
        factory: &dyn DecoderFactory,
        track: &TrackDescriptor,
        ctx: CodecContext,
    ) -> Result<Box<dyn Decoder>> {
        let Some(((delay, media), (presentation, shifted))) =
            self.edit.zip(track.single_media_edit())
        else {
            return factory.open_ffmpeg(track, ctx);
        };
        let offset = presentation.saturating_sub(delay).saturating_add(
            media
                .media_time
                .raw()
                .saturating_sub(shifted.media_time.raw()),
        );
        if presentation == delay && media.media_time == shifted.media_time {
            return factory.open_ffmpeg(track, ctx);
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
        let inner = factory.open_ffmpeg(&source, ctx)?;
        if offset == 0 {
            return Ok(inner);
        }
        Ok(Box::new(ShiftedAudio {
            inner,
            offset,
            time_base: media.time_base,
        }))
    }
}

struct ShiftedAudio {
    inner: Box<dyn Decoder>,
    offset: i64,
    time_base: Rational,
}
impl Decoder for ShiftedAudio {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        self.inner.send_packet(packet)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        let mut result = self.inner.receive()?;
        if let RecvStatus::Ready(MediaUnit::Audio(block)) = &mut result {
            block.pts = block
                .pts
                .checked_add(rescale_q(self.offset, self.time_base, block.time_base))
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
