//! Apply FFmpeg's per-file timestamp offset once, before stream selection.
use wedeo::core::*;

use wedeo::formats::wav::raw_pcm::RawPcm;

pub(crate) fn reordered_dts(pending: &mut Vec<Option<i64>>, pts: Option<i64>) -> Option<i64> {
    pending.push(pts);
    pending.sort_unstable();
    pending.remove(0)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct InputClock {
    pub raw: Option<RawInput>,
    pub keep_origin: bool,
    pub copy_ts: bool,
    pub seek_us: Option<i64>,
    pub offset_us: i64,
}

#[derive(Clone, Debug)]
pub(crate) enum RawInput {
    Pcm {
        format: RawPcm,
        rate: Option<u32>,
        layout: ChannelLayout,
    },
    Elementary(&'static str),
}

impl RawInput {
    pub fn resolve(
        name: Option<&str>,
        path: &str,
        rate: Option<u32>,
        channels: Option<u32>,
        layout: Option<&ChannelLayout>,
    ) -> Option<Self> {
        let format = match name {
            Some("mpegts") => return Some(Self::Elementary("mpegts")),
            Some("loas") => return Some(Self::Elementary("loas")),
            Some("aac") => return Some(Self::Elementary("aac")),
            Some(name) => RawPcm::named(name)?,
            None if rate.is_some() || channels.is_some() || layout.is_some() => {
                RawPcm::extension(std::path::Path::new(path).extension()?.to_str()?)?
            }
            None => return None,
        };
        Some(Self::Pcm {
            format,
            rate,
            layout: if name.is_some() {
                layout
                    .cloned()
                    .unwrap_or_else(|| ChannelLayout::default_for_count(channels.unwrap_or(1)))
            } else {
                // FFmpeg passes layout options to a raw demuxer only for an explicit -f.
                ChannelLayout::mono()
            },
        })
    }
    pub fn open(
        &self,
        reg: &Registry,
        path: &str,
        source: Option<Box<dyn ByteSource>>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
    ) -> Result<Box<dyn Demuxer>> {
        let source = match source {
            Some(s) => s,
            None => Box::new(FileSource::open(path)?),
        };
        match self {
            Self::Pcm {
                format,
                rate,
                layout,
            } => format.open(source, *rate, layout.clone(), policy),
            Self::Elementary(name) => {
                let factory = reg.find_demuxer_by_name(name).ok_or_else(|| {
                    Error::not_found("input", format!("missing demuxer '{name}'"))
                })?;
                factory.open_with_purpose(source, policy, purpose)
            }
        }
    }
}

pub(crate) fn stdin_source(path: &str) -> Option<Box<dyn ByteSource>> {
    matches!(path, "-" | "pipe:0" | "pipe:")
        .then(|| Box::new(std::io::stdin()) as Box<dyn ByteSource>)
}

pub(crate) fn open_input(
    raw: Option<&RawInput>,
    reg: &Registry,
    path: &str,
    source: Option<Box<dyn ByteSource>>,
    policy: ErrorPolicy,
    purpose: DemuxPurpose,
) -> Result<Box<dyn Demuxer>> {
    if let Some(raw) = raw {
        raw.open(reg, path, source, policy, purpose)
    } else if let Some(input) = source {
        wedeo::open_demuxer_with_purpose(reg, input, None, policy, purpose)
    } else {
        crate::ops::open_demuxer_path_for(reg, path, policy, purpose)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RecordingDuration {
    Input,
    Output,
}

/// FFmpeg's duration-only atrim starts counting at its first decoded sample.
/// Keep its PTS for the encoder, including any gap before that first sample.
pub(crate) fn recording_trim(
    range: wedeo::graph::ClipRange,
    duration: Option<RecordingDuration>,
) -> impl wedeo::graph::filter::AudioFilter {
    use wedeo::graph::filter::{AudioFilter, TrimFilter, on_sample_clock};
    struct RecordingTrim {
        trim: TrimFilter,
        from_first: bool,
        encoder_end: Option<(Timestamp, Rational)>,
        finished: Option<bool>,
    }
    impl AudioFilter for RecordingTrim {
        fn input_finished(&self) -> Option<bool> {
            self.finished
        }
        fn process(&mut self, block: AudioBlock, pool: &BufferPool) -> Result<Option<AudioBlock>> {
            // ffmpeg_enc.c also refuses a new frame whose starting PTS
            // reaches the output deadline. A crossing frame can still pass.
            if let Some((end, tb)) = self.encoder_end
                && let Some(pts) = block.pts.get()
                && pts >= rescale_q_rnd(end.raw(), tb, block.time_base, Rounding::Up, false)
            {
                self.finished = Some(true);
                return Ok(None);
            }
            if self.from_first
                && block.nb_samples > 0
                && let Some(pts) = block.pts.get()
            {
                let duration = self.trim.range.rescale(block.time_base).end.raw();
                self.trim.range = wedeo::graph::ClipRange::from_ticks(
                    pts,
                    pts.saturating_add(duration),
                    block.time_base,
                );
                self.from_first = false;
            }
            if self.finished.is_some()
                && let Some(pts) = block.pts.get()
                && pts >= self.trim.range.rescale(block.time_base).end.raw()
            {
                self.finished = Some(true);
                return Ok(None);
            }
            self.trim.process(block, pool)
        }
    }
    on_sample_clock(RecordingTrim {
        trim: TrimFilter::new(range, duration.is_none()),
        from_first: duration.is_some(),
        finished: duration.map(|_| false),
        encoder_end: matches!(duration, Some(RecordingDuration::Output))
            .then_some((range.end, range.time_base)),
    })
}

impl InputClock {
    pub(crate) fn decoder_origin_us(&self) -> i64 {
        if self.copy_ts {
            0
        } else {
            self.seek_us.unwrap_or(0)
        }
    }

    pub(crate) fn seek_copy(
        &self,
        demux: &mut dyn Demuxer,
        input: wedeo::graph::ClipRange,
    ) -> Result<Option<wedeo::graph::ClipRange>> {
        let h = demux.header();
        let origin = h
            .start_time
            .rescale(h.time_base, TIME_BASE_Q, Rounding::NearInf)
            .get()
            .unwrap_or(0);
        let Some(start) = self.seek_us else {
            return Ok(None);
        };
        let positioned = demux.seek_for_packet_copy(start.saturating_add(origin))?;
        Ok(positioned.then(|| {
            wedeo::graph::ClipRange::from_ticks(
                if self.copy_ts { 0 } else { start },
                input
                    .end
                    .raw()
                    .saturating_add(start.saturating_sub(input.start.raw()))
                    .saturating_add(if self.keep_origin { origin } else { 0 }),
                TIME_BASE_Q,
            )
        }))
    }

    pub(crate) fn apply(&self, demux: Box<dyn Demuxer>) -> Result<Box<dyn Demuxer>> {
        let source = demux.header();
        let origin = source
            .start_time
            .rescale(source.time_base, TIME_BASE_Q, Rounding::NearInf)
            .get()
            .unwrap_or(0);
        let offset = self
            .offset_us
            .checked_sub(if self.keep_origin { 0 } else { origin })
            .ok_or_else(|| {
                Error::invalid_argument("input clock", "offset exceeds timestamp range")
            })?;

        let mut header = source.clone();
        let mut shifts = Vec::new();
        for track in &mut header.tracks {
            let mut shift = rescale_q(offset, TIME_BASE_Q, track.time_base);
            if let Some((delay, mut media)) = track.single_media_edit() {
                if delay > 0
                    && media.media_time.get() == Some(0)
                    && track.params.audio().is_some()
                    && !matches!(track.audio_extent, Some(AudioExtent::StoredMedia(_)))
                {
                    // Outside an edit-preserving copy, an empty edit with no preroll is a pure
                    // presentation delay. The demuxer already puts terminal
                    // discard on the corresponding packet.
                    shift = shift.saturating_add(delay);
                    track.edit_list.clear();
                } else if shift != 0 {
                    let delay = delay.saturating_add(shift);
                    track.edit_list.clear();
                    if delay > 0 {
                        track.edit_list.push(EditSegment {
                            media_time: Timestamp::NONE,
                            duration: delay,
                            time_base: track.time_base,
                            rate: Rational::new(1, 1),
                        });
                    } else if delay < 0 {
                        media.media_time = media
                            .media_time
                            .checked_sub(delay)
                            .ok_or_else(|| Error::invalid_data("input clock", "edit overflow"))?;
                        media.duration = media.duration.saturating_add(delay).max(0);
                    }
                    track.edit_list.push(media);
                    shift = 0;
                }
            } else if !track.edit_list.is_empty() && shift != 0 {
                if track.params.audio().is_none()
                    || track
                        .edit_list
                        .iter()
                        .any(|e| e.rate != Rational::new(1, 1))
                {
                    return Err(Error::unsupported(
                        "input clock",
                        "cannot shift this multi-segment presentation edit",
                    ));
                }
                let first = track
                    .edit_list
                    .iter()
                    .position(|e| e.media_time.is_known())
                    .unwrap_or(track.edit_list.len());
                let delay = track.edit_list[..first]
                    .iter()
                    .try_fold(shift, |sum, e| {
                        sum.checked_add(rescale_q(e.duration, e.time_base, track.time_base))
                    })
                    .ok_or_else(|| {
                        Error::invalid_argument("input clock", "edit duration overflow")
                    })?;
                if delay < 0 {
                    return Err(Error::unsupported(
                        "input clock",
                        "offset crosses the first presentation edit",
                    ));
                }
                track.edit_list.drain(..first);
                if delay > 0 {
                    track.edit_list.insert(
                        0,
                        EditSegment {
                            media_time: Timestamp::NONE,
                            duration: delay,
                            time_base: track.time_base,
                            rate: Rational::new(1, 1),
                        },
                    );
                }
                shift = 0;
            }
            track.start_time = track
                .start_time
                .checked_add(rescale_q(offset, TIME_BASE_Q, track.time_base))
                .unwrap_or(Timestamp::NONE);
            if shift != 0 {
                shifts.push((track.id, shift, track.time_base));
            }
        }
        if offset == 0 && shifts.is_empty() {
            return Ok(demux);
        }
        header.start_time = header
            .start_time
            .checked_add(rescale_q(offset, TIME_BASE_Q, header.time_base))
            .unwrap_or(Timestamp::NONE);
        for chapter in &mut header.chapters {
            let shift = rescale_q(offset, TIME_BASE_Q, chapter.time_base);
            chapter.start = chapter.start.checked_add(shift).unwrap_or(Timestamp::NONE);
            chapter.end = chapter.end.checked_add(shift).unwrap_or(Timestamp::NONE);
        }
        Ok(Box::new(Shifted {
            demux,
            header,
            offset,
            shifts,
        }))
    }
}
struct Shifted {
    demux: Box<dyn Demuxer>,
    header: ContainerHeader,
    offset: i64,
    shifts: Vec<(TrackId, i64, Rational)>,
}
impl Demuxer for Shifted {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        DemuxItem::next_packet(self)
    }
    fn read_item(&mut self) -> Result<RecvStatus<DemuxItem>> {
        let mut status = self.demux.read_item()?;
        if let RecvStatus::Ready(DemuxItem::EmptyOggLink(link)) = &mut status
            && let Some(&(_, ticks, tb)) =
                self.shifts.iter().find(|(id, _, _)| *id == link.track_id)
        {
            link.origin = link
                .origin
                .checked_add(rescale_q(ticks, tb, link.time_base))
                .ok_or_else(|| Error::invalid_data("input clock", "link timestamp overflow"))?;
        }
        if let RecvStatus::Ready(DemuxItem::Packet(p)) = &mut status
            && let Some(&(_, ticks, tb)) = self.shifts.iter().find(|(id, _, _)| *id == p.track_id)
        {
            let shift = rescale_q(ticks, tb, p.time_base);
            for side in &mut p.side_data {
                if let SideData::OggPage {
                    end_granule: Some(granule),
                } = side
                    && let Some(a) = self.header.track(p.track_id).and_then(|t| t.params.audio())
                {
                    let samples =
                        rescale_q(shift, p.time_base, Rational::new(1, a.sample_rate as i32));
                    *granule = granule.saturating_add_signed(samples);
                }
            }
            for value in [&mut p.pts, &mut p.dts] {
                if value.get().is_some() {
                    *value = value.checked_add(shift).ok_or_else(|| {
                        Error::invalid_data("input clock", "packet timestamp overflow")
                    })?;
                }
            }
        }
        Ok(status)
    }
    fn seek(&mut self, mut target: SeekTarget) -> Result<()> {
        let ticks = if let Some(track) = target.track {
            self.shifts
                .iter()
                .find(|(id, _, _)| *id == track)
                .map_or(0, |&(_, shift, tb)| rescale_q(shift, tb, target.time_base))
        } else {
            rescale_q(self.offset, TIME_BASE_Q, target.time_base)
        };
        target.timestamp = target
            .timestamp
            .checked_sub(ticks)
            .unwrap_or(Timestamp::NONE);
        self.demux.seek(target)
    }
    fn health(&self) -> &StreamHealth {
        self.demux.health()
    }
}
