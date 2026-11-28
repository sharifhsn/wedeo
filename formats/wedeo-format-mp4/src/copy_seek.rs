//! MOV's presentation index for packet-copy seeking (mov_seek_stream and
//! ff_index_search_timestamp). Sample-accurate PCM seeking uses its own cursor.
use super::{Mp4Demuxer, Mp4TrackState};
use wedeo_core::{Rational, Result, TIME_BASE_Q, TrackDescriptor, TrackDisposition, rescale_q};

impl Mp4TrackState {
    fn copy_anchor(
        &self,
        desc: &TrackDescriptor,
        requested: i64,
        fragmented: bool,
    ) -> Option<(usize, i64)> {
        let seq = self.sequence.as_ref().filter(|_| self.present_sequence);
        let count = seq.map_or(self.samples.len(), |s| s.len());
        if count == 0 {
            return None;
        }
        let prefix = if fragmented {
            &self.samples[..(desc.nb_frames.unwrap_or(0) as usize).min(self.samples.len())]
        } else {
            &self.samples
        };
        let (shift, correction, start) =
            desc.single_media_edit().map_or((0, 0, 0), |(delay, e)| {
                let start = e.media_time.raw();
                let shift = delay.saturating_sub(start);
                // Empty initialization uses the media in-point directly. For a
                // populated stts, mov_fix_index measures min_corrected_pts only
                // from the initial index, before adding samples from moof.
                let correction = if prefix.is_empty() {
                    start
                } else if self.is_video {
                    prefix
                        .iter()
                        .map(|s| s.dts.saturating_add(i64::from(s.cts_offset)))
                        .filter(|&pts| pts >= start)
                        .min()
                        .unwrap_or((-1i64).saturating_sub(delay))
                } else {
                    let i = prefix.partition_point(|s| s.dts < start);
                    prefix.get(i).map_or((-1i64).saturating_sub(delay), |s| {
                        s.dts.saturating_sub(start)
                    })
                };
                (shift, correction, start)
            });
        let time = |i: usize| {
            self.entry_at(i)
                .unwrap()
                .dts
                .saturating_add(shift)
                .saturating_sub(self.indexed_dts_shift)
        };
        let discard = |i: usize| {
            seq.map_or_else(
                || {
                    let s = &self.samples[i];
                    if self.is_video {
                        s.dts.saturating_add(i64::from(s.cts_offset)) < start
                    } else {
                        s.dts.saturating_add(i64::from(s.duration)) <= start
                    }
                },
                |s| s.discarded(i),
            )
        };
        let target = requested
            .saturating_sub(correction)
            .saturating_sub(self.indexed_dts_shift);
        let mut lo: isize = -1;
        let mut hi = count as isize;
        if time(count - 1) < target {
            lo = hi - 1;
        }
        while hi - lo > 1 {
            let mut mid = ((hi + lo) / 2) as usize;
            while (mid as isize) < hi && mid + 1 < count && discard(mid) {
                mid += 1;
                if mid as isize == hi && time(mid) >= target {
                    mid -= 1;
                    break;
                }
            }
            let ts = time(mid);
            if ts >= target {
                hi = mid as isize;
            }
            if ts <= target {
                lo = mid as isize;
            }
        }
        let mut i = lo.max(0) as usize;
        while i > 0 && !self.entry_at(i)?.is_keyframe {
            i -= 1;
        }
        Some((i, time(i)))
    }
}

impl Mp4Demuxer {
    pub(super) fn position_copy(&mut self, movie_us: i64) -> Result<bool> {
        let seekable = self.io.is_seekable();
        if !seekable
            && (self.copy_seek_active
                || self.tracks.iter().map(|t| t.current_sample).sum::<usize>() != self.replay.len())
        {
            return Ok(false);
        }
        if self.is_fragmented && seekable {
            while self
                .tracks
                .iter()
                .zip(&self.header.tracks)
                .any(|(t, desc)| {
                    let shift = desc
                        .single_media_edit()
                        .map_or(0, |(d, e)| d.saturating_sub(e.media_time.raw()));
                    t.samples.last().is_none_or(|s| {
                        s.dts.saturating_add(shift)
                            < rescale_q(movie_us, TIME_BASE_Q, desc.time_base)
                    })
                })
                && self.load_next_fragment()?
            {}
        }
        if self.is_fragmented && !seekable {
            // An unindexed pipe only exposes the fragments encountered during
            // stream discovery. Retain that bounded prefix, including any
            // audio interleaved with the video rate probe.
            let mut bytes = self.replay.iter().map(|p| p.len()).sum::<usize>();
            while self.replay.len() < 128
                && bytes < 8 * 1024 * 1024
                && self
                    .tracks
                    .iter()
                    .zip(&self.header.tracks)
                    .any(|(t, desc)| {
                        t.samples.is_empty()
                            || t.is_video
                                && desc.nb_frames.is_none()
                                && t.current_sample < if t.timescale < 2000 { 41 } else { 21 }
                                && t.samples.last().is_some_and(|s| {
                                    s.dts < rescale_q(movie_us, TIME_BASE_Q, desc.time_base)
                                })
                    })
            {
                let wedeo_core::RecvStatus::Ready(packet) =
                    self.read_indexed_packet(8 * 1024 * 1024 - bytes)?
                else {
                    break;
                };
                bytes += packet.len();
                self.replay.push_back(packet);
            }
        }
        let Some((best, _)) = self.header.tracks.iter().enumerate().max_by_key(|(i, t)| {
            let score = if t.disposition.contains(TrackDisposition::ATTACHED_PIC) {
                0
            } else if t.params.video().is_some() {
                3
            } else if t.params.audio().is_some() {
                2
            } else {
                1
            };
            (score, std::cmp::Reverse(*i))
        }) else {
            return Ok(false);
        };
        let tb = Rational::new(1, self.tracks[best].timescale as i32);
        let Some((first, anchor)) = self.tracks[best].copy_anchor(
            &self.header.tracks[best],
            rescale_q(movie_us, TIME_BASE_Q, tb),
            self.is_fragmented,
        ) else {
            return Ok(false);
        };
        let mut probed = vec![0usize; self.tracks.len()];
        for (i, (t, desc)) in self.tracks.iter_mut().zip(&self.header.tracks).enumerate() {
            let idx = if i == best {
                first
            } else {
                t.copy_anchor(
                    desc,
                    rescale_q(anchor, tb, desc.time_base),
                    self.is_fragmented,
                )
                .map_or(0, |v| v.0)
            };
            if !seekable {
                // On a pipe, probe packets already passed the physical cursor.
                // Keep the selected suffix in replay and advance later offsets
                // without seeking backwards or trimming a PCM packet in half.
                probed[i] = idx.min(t.current_sample);
                if idx < t.current_sample {
                    continue;
                }
            }
            t.set_position(idx, i64::MIN);
        }
        if seekable {
            self.replay.clear();
        } else {
            self.replay.retain(|p| {
                let remaining = &mut probed[p.track_id.0 as usize];
                if *remaining == 0 {
                    true
                } else {
                    *remaining -= 1;
                    false
                }
            });
        }
        for p in &mut self.replay {
            if p.dts.is_known() {
                p.dts = wedeo_core::Timestamp::new(
                    p.dts
                        .raw()
                        .saturating_sub(self.tracks[p.track_id.0 as usize].indexed_dts_shift),
                );
            }
        }
        self.copy_seek_active = true;
        self.ec3_units.clear();
        self.eof = false;
        Ok(true)
    }
}
