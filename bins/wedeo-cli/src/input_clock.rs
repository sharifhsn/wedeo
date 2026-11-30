//! Apply FFmpeg's per-file timestamp offset once, before stream selection.
mod edits;
pub(crate) mod hevc;
pub(crate) mod image_sequence;
pub(crate) mod video_probe;
pub(crate) use edits::movie_video_output;
mod transport;
pub(crate) use edits::SourceAudio;
use wedeo::core::*;

use wedeo::formats::wav::raw_pcm::RawPcm;

pub(crate) fn reordered_dts(pending: &mut Vec<Option<i64>>, pts: Option<i64>) -> Option<i64> {
    pending.push(pts);
    pending.sort_unstable();
    pending.remove(0)
}

/// Parse FFmpeg duration syntax on the integer AV_TIME_BASE clock. As in
/// av_parse_time, digits below one microsecond do not round into the next tick.
pub(crate) fn duration_us(text: &str) -> Result<i64> {
    let invalid = || Error::invalid_argument("ffmpeg", format!("invalid duration '{text}'"));
    let text = text.trim();
    let negative = text.starts_with('-');
    let value = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (value, digits) = if let Some(v) = value.strip_suffix("ms") {
        (v, 3)
    } else if let Some(v) = value.strip_suffix("us") {
        (v, 0)
    } else {
        (value.strip_suffix('s').unwrap_or(value), 6)
    };
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    if !fraction.bytes().all(|b| b.is_ascii_digit()) || whole.is_empty() && fraction.is_empty() {
        return Err(invalid());
    }
    let mut seconds = 0i64;
    if !whole.is_empty() {
        for (i, field) in whole.split(':').enumerate() {
            if i > 2 || field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid());
            }
            let n: i64 = field.parse().map_err(|_| invalid())?;
            seconds = seconds
                .checked_mul(60)
                .and_then(|v| v.checked_add(n))
                .ok_or_else(invalid)?;
        }
    }
    let mut ticks = seconds;
    let mut decimals = fraction.bytes();
    for _ in 0..digits {
        let decimal = i64::from(decimals.next().unwrap_or(b'0') - b'0');
        ticks = ticks
            .checked_mul(10)
            .and_then(|v| v.checked_add(decimal))
            .ok_or_else(invalid)?;
    }
    Ok(if negative { -ticks } else { ticks })
}

#[derive(Clone, Debug, Default)]
pub(crate) struct InputClock {
    pub opus_phase_options: Vec<(crate::stream_map::Rule, String)>,
    pub raw: Option<RawInput>,
    pub demux_options: DemuxOptions,
    pub keep_origin: bool,
    pub copy_ts: bool,
    pub seek_us: Option<i64>,
    pub offset_us: i64,
    pub dts_delta_threshold_us: Option<i64>,
}

#[derive(Clone, Debug)]
pub(crate) enum RawInput {
    Video {
        size: (u32, u32),
        layout: PixelLayout,
        fps: Rational,
    },
    Pcm {
        format: RawPcm,
        rate: Option<u32>,
        layout: ChannelLayout,
    },
    Elementary(&'static str),
    Jpeg2000(Rational),
    WebpSequence(Rational),
    Numbered(image_sequence::Pattern, image_sequence::Options, Rational),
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
            Some("webp_anim") => return Some(Self::Elementary("webp_anim")),
            Some("apng") => return Some(Self::Elementary("apng")),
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
    pub fn is_raw_video(name: Option<&str>, path: &str, size: Option<(u32, u32)>) -> bool {
        name == Some("rawvideo")
            || (name.is_none()
                && size.is_some()
                && std::path::Path::new(path)
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| matches!(s, "yuv" | "rgb" | "cif" | "qcif")))
    }

    pub fn video(
        size: Option<(u32, u32)>,
        layout: Option<PixelLayout>,
        rate: Option<&str>,
    ) -> Result<Self> {
        let size = size.ok_or_else(|| {
            Error::invalid_argument("rawvideo", "specify input dimensions using -video_size WxH")
        })?;
        let fps = Self::picture_rate(rate)?;
        Ok(Self::Video {
            size,
            layout: layout.unwrap_or(PixelLayout::YUV420P),
            fps,
        })
    }

    pub fn is_webp_sequence(name: Option<&str>, path: &str, rate: Option<&str>) -> bool {
        name == Some("webp_pipe")
            || (name.is_none()
                && rate.is_some()
                && std::path::Path::new(path)
                    .extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("webp")))
    }
    pub fn is_jpeg2000(name: Option<&str>, path: &str, rate: Option<&str>) -> bool {
        name == Some("j2k_pipe")
            || (name.is_none()
                && rate.is_some()
                && std::path::Path::new(path)
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| {
                        matches!(
                            s.to_ascii_lowercase().as_str(),
                            "j2k" | "jp2" | "jpc" | "j2c" | "jph"
                        )
                    }))
    }
    pub fn picture_rate(rate: Option<&str>) -> Result<Rational> {
        let fps = match rate.unwrap_or("25") {
            "ntsc" => Rational::new(30000, 1001),
            "ntsc-film" => Rational::new(24000, 1001),
            "pal" => Rational::new(25, 1),
            "film" => Rational::new(24, 1),
            v => {
                let bad = || Error::invalid_argument("video", "invalid rational frame rate");
                let (num, den) = if let Some((n, d)) = v.split_once('/') {
                    (n.parse().map_err(|_| bad())?, d.parse().map_err(|_| bad())?)
                } else if let Some((n, f)) = v.split_once('.') {
                    if n.starts_with('-')
                        || f.is_empty()
                        || f.len() > 6
                        || !f.bytes().all(|b| b.is_ascii_digit())
                    {
                        return Err(bad());
                    }
                    let den = 10i32.pow(f.len() as u32);
                    let num = n
                        .parse::<i32>()
                        .ok()
                        .and_then(|n| n.checked_mul(den))
                        .and_then(|n| n.checked_add(f.parse().unwrap_or(0)))
                        .ok_or_else(bad)?;
                    (num, den)
                } else {
                    (v.parse().map_err(|_| bad())?, 1)
                };
                if num <= 0 || den <= 0 {
                    return Err(bad());
                }
                {
                    let mut fps = Rational::new(num, den);
                    fps.reduce(i32::MAX as i64);
                    fps
                }
            }
        };
        Ok(fps)
    }

    pub fn open(
        &self,
        reg: &Registry,
        path: &str,
        source: Option<Box<dyn ByteSource>>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
    ) -> Result<Box<dyn Demuxer>> {
        if let Self::Numbered(pattern, options, fps) = self {
            return image_sequence::open(reg, pattern, options, *fps, policy);
        }
        let source = match source {
            Some(s) => s,
            None => Box::new(FileSource::open(path)?),
        };
        match self {
            Self::Numbered(..) => unreachable!("opened numbered files above"),
            Self::WebpSequence(fps) => wedeo::open_webp_sequence(source, *fps),
            Self::Jpeg2000(fps) => wedeo::jpeg2000::open_sequence(source, *fps),
            Self::Video { size, layout, fps } => {
                wedeo::raw_video::open(source, *size, *layout, *fps)
            }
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
    options: DemuxOptions,
) -> Result<Box<dyn Demuxer>> {
    if let Some(raw) = raw {
        options.check_non_movie_options()?;
        if let RawInput::Elementary(name @ ("apng" | "webp_anim")) = raw {
            options.check_animation_format(name)?;
            let input = match source {
                Some(s) => s,
                None => Box::new(FileSource::open(path)?),
            };
            return reg
                .find_demuxer_by_name(name)
                .ok_or_else(|| Error::not_found("input", "missing animated image demuxer"))?
                .open_with_options(input, policy, purpose, options);
        }
        options.check_animation_format("raw")?;
        raw.open(reg, path, source, policy, purpose)
    } else if let Some(input) = source {
        wedeo::open_demuxer_with_options(reg, input, None, policy, purpose, options)
    } else {
        crate::ops::open_demuxer_path_for(reg, path, policy, purpose, options)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) enum TrimMode {
    #[default]
    Rebase,
    Preserve,
    InputDuration,
    OutputDuration,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct InputTrimClock {
    pub decoder_origin_us: i64,
    origin_us: i64,
    mode: TrimMode,
}

impl InputTrimClock {
    pub fn filter(self, mut range: wedeo::graph::ClipRange) -> impl wedeo::graph::AudioFilter {
        // The FFmpeg input timestamp offset also applies before time zero.
        // Keep the signed origin when rebasing a negative input-side seek.
        let origin = self.origin_us.saturating_add(self.decoder_origin_us.min(0));
        let shift = rescale_q(origin, TIME_BASE_Q, range.time_base);
        range.start = Timestamp::new(range.start.raw().saturating_add(shift));
        range.end = Timestamp::new(range.end.raw().saturating_add(shift));
        recording_trim(range, self.mode, Default::default())
    }
}

#[derive(Default)]
pub(crate) struct EncoderBlockSize {
    pub configured: u32,
    pub first_block: Option<std::sync::Arc<std::sync::OnceLock<u32>>>,
}

impl EncoderBlockSize {
    pub(crate) fn samples(&self) -> Option<i64> {
        let n = match &self.first_block {
            Some(selected) => *selected.get()?,
            None => self.configured,
        };
        (n > 0).then_some(i64::from(n))
    }
}

/// FFmpeg's duration-only atrim starts counting at its first decoded sample.
/// Keep its PTS for the encoder, including any gap before that first sample.
pub(crate) fn recording_trim(
    range: wedeo::graph::ClipRange,
    mode: TrimMode,
    encoder_block: EncoderBlockSize,
) -> impl wedeo::graph::filter::AudioFilter {
    use wedeo::graph::filter::{AudioFilter, TrimFilter, on_sample_clock};
    struct RecordingTrim {
        trim: TrimFilter,
        from_first: bool,
        encoder_end: Option<(Timestamp, Rational)>,
        encoder_block: EncoderBlockSize,
        finished: Option<bool>,
    }
    impl AudioFilter for RecordingTrim {
        fn input_finished(&self) -> Option<bool> {
            self.finished
        }
        fn process(&mut self, block: AudioBlock, pool: &BufferPool) -> Result<Option<AudioBlock>> {
            if block.nb_samples == 0 {
                return Ok(None);
            }
            if self.from_first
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
            if let Some((end, tb)) = self.encoder_end
                && let Some(pts) = block.pts.get()
            {
                let deadline = rescale_q_rnd(end.raw(), tb, block.time_base, Rounding::Up, false);
                if let Some(size) = self.encoder_block.samples() {
                    // check_recording_time runs on encoder frames. The frame
                    // crossing the deadline may contain several decoder blocks.
                    let first = self.trim.range.start.raw();
                    let span = deadline.saturating_sub(first).max(0);
                    let frames = span / size + i64::from(span % size != 0);
                    let stop = first.saturating_add(frames.saturating_mul(size));
                    self.trim.range.end = Timestamp::new(self.trim.range.end.raw().min(stop));
                    self.encoder_end = None;
                } else if pts >= deadline {
                    self.finished = Some(true);
                    return Ok(None);
                }
            }
            if self.finished.is_some()
                && let Some(pts) = block.pts.get()
                && pts >= self.trim.range.rescale(block.time_base).end.raw()
            {
                self.finished = Some(true);
                return Ok(None);
            }
            if self.finished.is_some()
                && let Some(pts) = block.pts.get()
                && pts < self.trim.range.rescale(block.time_base).start.raw()
            {
                // Duration-only atrim has an upper bound relative to the
                // first sample. A later backwards timestamp has no lower bound.
                let mut until = self.trim.clone();
                until.range = until.range.rescale(block.time_base);
                until.range.start = Timestamp::new(pts);
                return until.process(block, pool);
            }
            self.trim.process(block, pool)
        }
    }
    let from_first = matches!(mode, TrimMode::InputDuration | TrimMode::OutputDuration);
    on_sample_clock(RecordingTrim {
        trim: TrimFilter::new(range, matches!(mode, TrimMode::Rebase)),
        from_first,
        encoder_block,
        finished: from_first.then_some(false),
        encoder_end: matches!(mode, TrimMode::OutputDuration)
            .then_some((range.end, range.time_base)),
    })
}

impl InputClock {
    pub fn trim_clock(&self, source: &ContainerHeader) -> InputTrimClock {
        let mode = if self.seek_us.is_none() {
            TrimMode::InputDuration
        } else if self.copy_ts {
            TrimMode::Preserve
        } else {
            TrimMode::Rebase
        };
        // ffmpeg_demux sets trim_start_us on the original file clock for
        // -copyts, or the zero-origin movie clock for -start_at_zero.
        let origin_us = if self.copy_ts && self.keep_origin && self.seek_us.is_some() {
            source
                .start_time
                .rescale(source.time_base, TIME_BASE_Q, Rounding::NearInf)
                .get()
                .unwrap_or(0)
        } else {
            0
        };
        InputTrimClock {
            decoder_origin_us: self.decoder_origin_us(),
            origin_us,
            mode,
        }
    }

    pub(crate) fn decoder_origin_us(&self) -> i64 {
        if self.copy_ts {
            0
        } else {
            self.seek_us.unwrap_or(0)
        }
    }

    pub(crate) fn position_input(
        &self,
        demux: &mut dyn Demuxer,
        input: wedeo::graph::ClipRange,
        copy_only: bool,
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
        let target = start.saturating_add(origin);
        let positioned = if copy_only || demux.indexed_decode_seek() {
            demux.seek_for_packet_copy(target)?
        } else {
            false
        };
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

    pub(crate) fn apply(
        &self,
        demux: Box<dyn Demuxer>,
        selected: impl Iterator<Item = usize>,
        copy_only: bool,
    ) -> Result<Box<dyn Demuxer>> {
        let source = demux.header();
        let origin = source
            .start_time
            .rescale(source.time_base, TIME_BASE_Q, Rounding::NearInf)
            .get()
            .unwrap_or(0);
        // ffmpeg_opt.c:correct_input_start_times uses enabled streams for
        // discontinuous inputs. The physical seek still uses the file origin.
        let transport = (source.format_name == "mpegts"
            || source.format_name == "ogg" && self.seek_us.is_some())
        .then(|| {
            transport::TransportClock::new(
                source,
                selected,
                self.dts_delta_threshold_us.unwrap_or(10_000_000),
                self.copy_ts,
                self.decoder_origin_us(),
                copy_only,
            )
        });
        let selected_start = transport
            .as_ref()
            .and_then(|clock| clock.start_us)
            .unwrap_or(origin);
        let base = if self.keep_origin {
            0
        } else if self.copy_ts {
            selected_start
        } else if selected_start != origin {
            origin.max(selected_start.saturating_sub(self.seek_us.unwrap_or(0)))
        } else {
            origin
        };
        let offset = self.offset_us.checked_sub(base).ok_or_else(|| {
            Error::invalid_argument("input clock", "offset exceeds timestamp range")
        })?;

        let mut header = source.clone();
        let mut shifts = Vec::new();
        for track in &mut header.tracks {
            // FFmpeg adds the file offset and subtracts the input seek before
            // rounding into packet ticks. The clip stage subtracts its origin
            // later, so restore that origin on the same clock here.
            let seek = self.decoder_origin_us();
            let origin_ticks = rescale_q(seek, TIME_BASE_Q, track.time_base);
            let input_shift = rescale_q(offset.saturating_sub(seek), TIME_BASE_Q, track.time_base)
                .saturating_add(origin_ticks);
            let mut shift = input_shift;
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
                .checked_add(input_shift)
                .unwrap_or(Timestamp::NONE);
            if shift != 0 {
                shifts.push((track.id, shift, track.time_base));
            }
        }
        // FFmpeg injects CodecDelay after demuxing the packet. It replaces a
        // preexisting Skip Samples side datum on that packet (demux.c).
        let injected_skip = source.format_name == "matroska"
            && source
                .tracks
                .iter()
                .any(|t| t.params.audio().is_some_and(|a| a.initial_padding != 0));
        if offset == 0 && shifts.is_empty() && transport.is_none() && !injected_skip {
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
            transport,
            injected_skip,
        }))
    }
}
struct Shifted {
    injected_skip: bool,
    transport: Option<transport::TransportClock>,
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
        if self.injected_skip
            && let RecvStatus::Ready(DemuxItem::Packet(p)) = &mut status
            && p.side_data
                .iter()
                .any(|s| matches!(s, SideData::SampleTrim { skip_start, .. } if *skip_start > 0))
        {
            p.side_data.retain(
                |s| !matches!(s, SideData::SampleTrim { skip_start: 0, skip_end } if *skip_end > 0),
            );
        }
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
        if let (Some(clock), RecvStatus::Ready(DemuxItem::Packet(p))) =
            (&mut self.transport, &mut status)
        {
            clock.observe(p)?;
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
        self.demux.seek(target)?;
        if let Some(clock) = &mut self.transport {
            clock.reset();
        }
        Ok(())
    }
    fn health(&self) -> &StreamHealth {
        self.demux.health()
    }
}

/// MPEG program streams carry a 90 kHz transport clock. For an accurate input
/// seek the CLI encodes kept pictures on their nominal picture clock, then
/// applies the output duration on that clock (ffmpeg_filter/ffmpeg_enc).
pub(crate) struct ProgramVideoTrim {
    pub trim: wedeo::graph::TrimFilter,
    pub picture_tick: Rational,
}

impl wedeo::graph::VideoFilter for ProgramVideoTrim {
    fn process(&mut self, frame: VideoFrame, pool: &BufferPool) -> Result<Option<VideoFrame>> {
        let Some(mut frame) = self.trim.process(frame, pool)? else {
            return Ok(None);
        };
        let tick = frame
            .pts
            .rescale(frame.time_base, self.picture_tick, Rounding::NearInf);
        if let (Some(end), Some(pts)) = (self.trim.range.duration(), tick.get())
            && rescale_q(pts, self.picture_tick, self.trim.range.time_base) >= end
        {
            return Ok(None);
        }
        frame.pts = tick.rescale(self.picture_tick, frame.time_base, Rounding::NearInf);
        Ok(Some(frame))
    }
}
