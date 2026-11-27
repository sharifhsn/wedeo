//! Timing of freshly encoded fixed-size AAC and MPEG audio access units.
use super::{FragmentTrackData, TrackState};
use crate::demuxer::gapless::valid_padding;
use wedeo_core::{
    AudioGapless, CodecId, EditSegment, Error, Packet, Rational, Result, SideData, Timestamp,
    rescale_q,
};

fn invalid(message: &'static str) -> Error {
    Error::invalid_data("mp4/gapless", message)
}

impl TrackState {
    pub(super) fn packet_duration(
        &mut self,
        pkt: &Packet,
        dts: &mut i64,
        duration: u32,
    ) -> Result<u32> {
        let end = pkt
            .side_data
            .iter()
            .filter_map(|s| match s {
                SideData::SampleTrim { skip_end, .. } => Some(*skip_end),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let frame = self.audio_frame_samples;
        if end > frame {
            return Err(invalid("discard exceeds coded frame"));
        }
        self.trailing_media_ticks = if end == frame {
            self.trailing_media_ticks.saturating_add(i64::from(end))
        } else {
            i64::from(end)
        };
        if self.codec_id == CodecId::Mp3
            && end == frame
            && let Some(prev) = self.last_dts
        {
            *dts = (*dts).max(prev.saturating_add(i64::from(frame)));
        }
        Ok(if end > 0 { frame - end } else { duration })
    }

    /// An empty edit before positively timestamped sound also participates
    /// in mov.c's last-packet duration calculation. Keep the complete coded
    /// AU if its presentation PTS is already beyond the reported extent.
    pub(super) fn finish_delayed_audio(&self, frag: &mut FragmentTrackData) {
        let first = self.first_dts.unwrap_or(0);
        if !self.packet_trim || first <= 0 || frag.samples.is_empty() {
            return;
        }
        let coded = self.duration_ts;
        let frame = u64::from(self.audio_frame_samples);
        let Some(end) = coded
            .checked_sub(self.trailing_media_ticks as u64)
            .filter(|&n| n > 0)
        else {
            return;
        };
        let last = (end - 1) / frame;
        let from_back = coded / frame - last;
        if let Some(i) = frag.samples.len().checked_sub(from_back as usize) {
            let pts = (first as u64).saturating_add(last * frame);
            let extent = coded.min((first as u64).saturating_add(end));
            frag.samples[i].duration = if pts >= extent {
                self.audio_frame_samples
            } else {
                frame.min(extent - pts) as u32
            };
        }
    }

    /// Use the first fragment's actual decode origin and actual packet trims.
    /// On EOS the bounded fragment is already a complete index. For a longer
    /// unmeasured input the zero-duration media edit remains open to EOF.
    pub(super) fn prepare_fragment_edit(
        &mut self,
        frag: &mut FragmentTrackData,
        origin: Option<(i64, Rational)>,
        single_audio: bool,
        eof: bool,
    ) -> Result<()> {
        let predicted = match self.audio_extent {
            Some(wedeo_core::AudioExtent::Encoded(g)) => Some(g),
            _ => None,
        };
        if eof && frag.samples.is_empty() {
            if predicted.is_some() {
                return Err(invalid("no encoded packets for declared PCM extent"));
            }
            return Ok(());
        }
        let tb = Rational::new(1, self.timescale as i32);
        let offset = origin.map_or(0, |(at, src)| rescale_q(at.saturating_neg(), src, tb));
        let first = self.first_dts.unwrap_or(0);
        let skip = first.saturating_neg().max(0);
        let media = first
            .checked_add(offset)
            .and_then(|x| x.checked_add(skip))
            .ok_or_else(|| invalid("fragment edit overflow"))?;
        // tfdt stays relative to the track's first coded AU. The empty edit
        // carries the common presentation offset, independently of priming.
        self.fragment_media_origin = self.first_dts;
        let frame = self.audio_frame_samples;
        let uniform = frag
            .samples
            .iter()
            .all(|s| s.cts_offset == 0 && s.duration <= frame);
        let standard = single_audio && uniform && skip == media && skip < 16384;
        let kept = frag
            .samples
            .iter()
            .map(|s| u64::from(s.duration))
            .sum::<u64>();
        let observed = || -> Option<AudioGapless> {
            let padding = u32::try_from(self.trailing_media_ticks).ok()?;
            if self.duration_ts.checked_sub(kept)? != u64::from(padding) {
                return None;
            }
            Some(AudioGapless {
                priming: skip as u32,
                padding,
                presentation: kept.checked_sub(skip as u64)?,
            })
        };
        let gap = if standard {
            predicted
                .and_then(|g| {
                    let presentation =
                        g.coded()?.checked_sub(skip as u64 + u64::from(g.padding))?;
                    Some(AudioGapless {
                        priming: skip as u32,
                        padding: g.padding,
                        presentation,
                    })
                })
                .or_else(|| eof.then(observed).flatten())
                .filter(|g| {
                    i64::from(g.priming) == skip
                        && g.presentation > 0
                        && valid_padding(self.codec_id, frame, g.padding)
                        && g.coded().is_some_and(|n| {
                            n <= i64::MAX as u64 && n.is_multiple_of(u64::from(frame))
                        })
                })
        } else {
            None
        };
        let extent = if let Some(g) = gap {
            g.presentation as i64
        } else if eof {
            i64::try_from(kept)
                .map_err(|_| invalid("fragment duration overflow"))?
                .saturating_sub(skip)
                .max(0)
        } else {
            0
        };
        if eof
            && let Some(g) = gap
            && (g.coded() != Some(self.duration_ts)
                || i64::from(g.padding) != self.trailing_media_ticks
                || kept.checked_sub(skip as u64) != Some(g.presentation))
        {
            return Err(invalid("encoded samples differ from declared PCM extent"));
        }
        let edit = |media_time, duration| EditSegment {
            media_time,
            duration,
            time_base: tb,
            rate: Rational::new(1, 1),
        };
        if media > 0 {
            self.edit_list.push(edit(Timestamp::NONE, media));
        }
        self.edit_list.push(edit(Timestamp::new(skip), extent));
        if let Some(g) = gap {
            self.indexed_gapless = Some(g);
            for s in &mut frag.samples {
                s.duration = frame;
            }
        }
        Ok(())
    }

    pub(super) fn commit_fragment_duration(&mut self, dts: i64, duration: u32) -> Result<u32> {
        if !self.packet_trim && self.indexed_gapless.is_none() {
            return Ok(duration);
        }
        let frame = self.audio_frame_samples;
        let first = if self.packet_trim {
            self.first_dts.unwrap_or(0)
        } else {
            0
        };
        let next = self
            .duration_ts
            .checked_add(u64::from(frame))
            .ok_or_else(|| invalid("encoded sample count overflow"))?;
        if let Some(gap) = self.indexed_gapless
            && (frame == 0
                || dts.checked_sub(first).and_then(|n| u64::try_from(n).ok())
                    != Some(self.duration_ts)
                || gap.coded().is_none_or(|n| next > n))
        {
            return Err(invalid("packet differs from declared audio clock"));
        }
        self.duration_ts = next;
        Ok(if self.indexed_gapless.is_some() {
            frame
        } else {
            duration
        })
    }
}
