//! MOV's edited audio sample index. Ranges reference the stored entries so a
//! repeated region costs one range, regardless of its size.
use crate::demuxer::SampleEntry;
use wedeo_core::{
    Error, Packet, PacketFlags, Rational, Result, SideData, TrackDescriptor, rescale_q,
};

struct Range {
    first: usize,
    output_first: usize,
    output_end: usize,
    audible: usize,
    shift: i64,
    start: i64,
    silent_pts: Option<i64>,
    timeline_end: i64,
}

pub(super) struct AudioSequence {
    ranges: Vec<Range>,
    grouped: bool,
    pub original_edits: Vec<wedeo_core::EditSegment>,
    pub original_duration: i64,
    pub duration: i64,
    pub delay: i64,
    pub min_corrected_pts: i64,
}

impl AudioSequence {
    pub fn compile(
        track: &TrackDescriptor,
        samples: &[SampleEntry],
        grouped: bool,
    ) -> Result<Option<Self>> {
        if track.edit_list.is_empty() {
            return Ok(None);
        }
        if track.codec_id != wedeo_core::CodecId::Vorbis
            && let Some((_, edit)) = track.single_media_edit()
        {
            // Most single edits can use the stored packet clock directly.
            // mov_fix_index uses the edit duration for its last index interval.
            // If that changes whether preroll crosses the in-point, the entire
            // index needs the same timestamp projection as a sequence of edits.
            let needs_projection = samples.len() > 1
                && edit.duration > 0
                && samples.last().is_some_and(|last| {
                    let at = edit.media_time.raw().saturating_sub(last.dts);
                    at > 0
                        && ((at < edit.duration) != (at < i64::from(last.duration))
                            || grouped && at >= i64::from(last.duration))
                });
            if !needs_projection {
                return Ok(None);
            }
        }
        let mut seen_media = false;
        let mut ranges = Vec::new();
        let mut duration = 0_i64;
        let mut delay = 0;
        let mut count = 0_usize;
        let mut min_pts: Option<i64> = None;
        let limit = samples.len().saturating_mul(16).saturating_add(1 << 16);
        for edit in &track.edit_list {
            if edit.rate != Rational::new(1, 1) {
                return Err(Error::unsupported("mp4/edits", "non-unit audio edit rate"));
            }
            let length = rescale_q(edit.duration, edit.time_base, track.time_base);
            let output = duration;
            duration = duration
                .checked_add(length)
                .filter(|_| length >= 0)
                .ok_or_else(|| Error::invalid_data("mp4/edits", "invalid edit duration"))?;
            let Some(start) = edit.media_time.get() else {
                if !seen_media {
                    delay = duration;
                }
                continue;
            };
            let is_first = !seen_media;
            seen_media = true;
            if length == 0 {
                continue;
            }
            let start = rescale_q(start, edit.time_base, track.time_base);
            let end = start
                .checked_add(length)
                .ok_or_else(|| Error::invalid_data("mp4/edits", "media time overflow"))?;
            let stop = samples.partition_point(|s| s.dts < end);
            let target = start.saturating_sub(i64::from(track.time_base.den));
            let before = samples[..stop].partition_point(|s| s.dts <= target);
            let first = samples[..before]
                .iter()
                .rposition(|s| s.is_keyframe)
                .unwrap_or(before.saturating_sub(1));
            if stop <= first {
                continue;
            }
            // Only the first edit can begin part-way through an audio packet
            // (mov_fix_index). Later edits discard whole leading packets.
            let trim_first = is_first && track.codec_id != wedeo_core::CodecId::Vorbis;
            let full = samples[..stop].partition_point(|s| s.dts < start);
            let audible = if trim_first && full > 0 {
                let previous = full - 1;
                let at = samples[previous].dts;
                let interval = samples
                    .get(full)
                    .map_or(length, |next| next.dts.saturating_sub(at));
                if start < at.saturating_add(interval) {
                    previous
                } else {
                    full
                }
            } else {
                full
            };
            let origin = if trim_first {
                start
            } else {
                samples.get(audible).map_or(end, |s| s.dts)
            };
            let output_end = count
                .checked_add(stop - first)
                .filter(|&n| n <= limit)
                .ok_or_else(|| {
                    Error::invalid_data("mp4/edits", "expanded edit list exceeds sample limit")
                })?;
            // mov_fix_index takes the minimum projected timestamp of a
            // sample beginning inside a media edit. The first crossing audio
            // packet contributes skip samples, but not min_corrected_pts.
            if let Some(entry) = samples[..stop].get(full) {
                let pts = entry.dts.saturating_add(output.saturating_sub(origin));
                min_pts = Some(min_pts.map_or(pts, |old| old.min(pts)));
            }
            ranges.push(Range {
                first,
                output_first: count,
                output_end,
                audible,
                shift: output.saturating_sub(origin),
                start: if trim_first && audible == stop && stop == samples.len() {
                    samples[stop - 1].dts.saturating_add(length)
                } else {
                    start
                },
                timeline_end: duration,
                silent_pts: (audible == stop).then_some(output),
            });
            count = output_end;
        }
        Ok(Some(Self {
            original_edits: track.edit_list.clone(),
            original_duration: track.duration,
            min_corrected_pts: min_pts.unwrap_or(-1).saturating_sub(delay),
            ranges,
            grouped,
            duration: if track.duration > 0 {
                track.duration.min(duration)
            } else {
                duration
            },
            delay,
        }))
    }

    pub fn describe(&self, track: &mut TrackDescriptor) {
        track.edit_list.clear();
        track.duration = if track.duration > 0 {
            track.duration.min(self.duration)
        } else {
            self.duration
        };
        track.start_time = wedeo_core::Timestamp::new(self.delay);
    }
    fn range(&self, i: usize) -> Option<&Range> {
        self.ranges
            .get(self.ranges.partition_point(|r| r.output_end <= i))
    }
    pub fn len(&self) -> usize {
        self.ranges.last().map_or(0, |r| r.output_end)
    }
    pub(super) fn source_entry(&self, samples: &[SampleEntry], i: usize) -> Option<SampleEntry> {
        let r = self.range(i)?;
        let mut entry = *samples.get(r.first + (i - r.output_first))?;
        entry.dts = r
            .silent_pts
            .unwrap_or_else(|| entry.dts.saturating_add(r.shift));
        Some(entry)
    }
    pub fn entry(&self, samples: &[SampleEntry], i: usize) -> Option<SampleEntry> {
        let mut entry = self.source_entry(samples, i)?;
        // mov_merge_tts_data expands STTS to one entry per original sample.
        // Its cursor runs continuously across edits, independently of byte offset.
        let duration = if !self.grouped
            && let Some(tts) = samples.get(i)
        {
            tts.duration
        } else {
            let next = self
                .source_entry(samples, i + 1)
                .map_or(self.duration, |s| s.dts);
            let d = next.saturating_sub(entry.dts);
            if d > 0 {
                d.min(i64::from(u32::MAX)) as u32
            } else {
                entry.duration
            }
        };
        entry.duration = duration;
        Some(entry)
    }
    pub(super) fn discarded(&self, i: usize) -> bool {
        self.range(i)
            .is_some_and(|r| r.first + (i - r.output_first) < r.audible)
    }
    /// An E-AC-3 conversion group can split into several reported packets.
    /// Its last syncframe receives the next input's flags from the parser.
    pub fn project_ec3(
        &self,
        samples: &[SampleEntry],
        i: usize,
        track: &TrackDescriptor,
        group: &Packet,
        units: &mut std::collections::VecDeque<Packet>,
        report: bool,
    ) {
        let Some(range) = self.range(i) else { return };
        let index = range.first + (i - range.output_first);
        let raw = samples[index].dts;
        let rate = track.params.audio().unwrap().sample_rate;
        let sample_tb = Rational::new(1, rate as i32);
        let eof_group = i + 1 == self.len();
        let single = self.len() == 1 && units.len() == 1;
        // The next group can finalize MOV's discard boundary before the
        // parser releases the preceding syncframe.
        let terminal = if i + 2 >= self.len() {
            self.entry(samples, self.len() - 1)
        } else {
            None
        };
        let last = units.len().saturating_sub(1);
        for (n, unit) in units.iter_mut().enumerate() {
            unit.flags.set(
                PacketFlags::DISCARD,
                self.discarded(if n == last { i + 1 } else { i }),
            );
            unit.side_data
                .retain(|sd| !matches!(sd, SideData::SampleTrim { .. }));
            let offset = unit.pts.raw().saturating_sub(group.pts.raw());
            let skip = if report && i == 0 && n == 0 {
                range.start.saturating_sub(raw)
            } else if !report && range.output_first == 0 {
                rescale_q(
                    range
                        .start
                        .saturating_sub(raw.saturating_add(offset))
                        .min(unit.duration),
                    track.time_base,
                    sample_tb,
                )
            } else {
                0
            };
            let tail = if !single
                && (eof_group || n == last)
                && unit.pts.raw() < track.duration
                && let Some(final_group) = terminal
            {
                let end = final_group
                    .dts
                    .saturating_add(i64::from(final_group.duration))
                    .min(track.duration);
                rescale_q(
                    unit.pts
                        .raw()
                        .saturating_add(unit.duration)
                        .saturating_sub(end)
                        .clamp(0, unit.duration),
                    track.time_base,
                    sample_tb,
                )
            } else {
                0
            };
            add_trim(unit, skip, tail);
            if single {
                unit.duration = 0;
            }
        }
    }
    pub fn project(
        &self,
        samples: &[SampleEntry],
        i: usize,
        track: &TrackDescriptor,
        pkt: &mut Packet,
        report: bool,
        grouped: bool,
    ) {
        let Some(r) = self.range(i) else { return };
        let j = r.first + (i - r.output_first);
        let physical = &samples[j];
        let sample_tb = Rational::new(1, track.params.audio().unwrap().sample_rate as i32);
        // The AC-3 parser validates the next sync word before releasing the
        // preceding syncframe; parse_packet copies discard from that input.
        let flags_index = if track.codec_id == wedeo_core::CodecId::Ac3 {
            i + 1
        } else {
            i
        };
        if self.discarded(flags_index) {
            pkt.flags.insert(PacketFlags::DISCARD);
        }
        let skip = if track.codec_id == wedeo_core::CodecId::Vorbis {
            0
        } else if report && i == 0 {
            r.start.saturating_sub(physical.dts)
        } else if !report && r.output_first == 0 {
            r.start
                .saturating_sub(physical.dts)
                .min(i64::from(physical.duration))
        } else {
            0
        };
        let skip = if report {
            skip
        } else {
            rescale_q(skip, track.time_base, sample_tb)
        };
        // MOV retains the crossing packet of each edit. Only the final
        // output packet receives a terminal duration / discard adjustment.
        let audio = track.params.audio().unwrap();
        if track.codec_id == wedeo_core::CodecId::Ac3 {
            pkt.duration = rescale_q(1536, sample_tb, track.time_base);
        }
        let mut tail = 0;
        if !grouped
            && (i + 1 == self.len() || flags_index + 1 == self.len())
            && pkt.pts.raw() < track.duration
            && let Some(last) = self.entry(samples, self.len() - 1)
        {
            let end = last
                .dts
                .saturating_add(i64::from(last.duration))
                .min(track.duration);
            let keep = end.saturating_sub(pkt.pts.raw()).clamp(0, pkt.duration);
            let frame = rescale_q(pkt.duration, track.time_base, sample_tb).max(
                if track.codec_id == wedeo_core::CodecId::AdpcmImaQt {
                    0
                } else {
                    i64::from(audio.frame_size)
                },
            );
            tail = frame
                .saturating_sub(rescale_q(keep, track.time_base, sample_tb))
                .max(0);
        }
        add_trim(pkt, skip, tail);
    }
    pub fn seek_index(&self, samples: &[SampleEntry], ts: i64) -> usize {
        // Search the presentation ranges before searching a physical index:
        // preroll DTS can jump backwards at every edit boundary.
        let index = self.ranges.partition_point(|r| r.timeline_end <= ts);
        let Some(r) = self.ranges[index..].iter().find(|r| r.silent_pts.is_none()) else {
            return self.len();
        };
        let stop = r.first + r.output_end - r.output_first;
        let before =
            samples[r.audible..stop].partition_point(|s| s.dts.saturating_add(r.shift) <= ts);
        r.output_first + r.audible - r.first + before.saturating_sub(1)
    }
}

fn add_trim(pkt: &mut Packet, skip: i64, tail: i64) {
    if skip > 0 || tail > 0 {
        pkt.side_data.push(SideData::SampleTrim {
            skip_start: skip.clamp(0, u32::MAX as i64) as u32,
            skip_end: tail.clamp(0, u32::MAX as i64) as u32,
        });
    }
}
