//! Presentation timing for coded audio windows in fragmented MP4.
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
    /// mov_write_edts_tag keeps the first composition offset on the media
    /// clock and rounds a positive presentation delay down on the movie clock.
    pub(super) fn prepare_delayed_edit(&mut self, first_dts: i64, cts: i64, movie_timescale: u32) {
        let track_tb = Rational::new(1, self.timescale as i32);
        let movie_tb = Rational::new(1, movie_timescale as i32);
        let delay = wedeo_core::rescale_q_rnd(
            first_dts.saturating_add(cts),
            track_tb,
            movie_tb,
            wedeo_core::Rounding::Down,
            false,
        );
        let start = if delay > 0 {
            self.edit_list.push(EditSegment {
                media_time: Timestamp::NONE,
                duration: delay,
                time_base: movie_tb,
                rate: Rational::new(1, 1),
            });
            cts
        } else {
            first_dts.saturating_neg().max(0)
        };
        self.edit_list.push(EditSegment {
            media_time: Timestamp::new(start),
            duration: 0,
            time_base: track_tb,
            rate: Rational::new(1, 1),
        });
    }

    pub(super) fn packet_duration(
        &mut self,
        pkt: &Packet,
        dts: &mut i64,
        duration: u32,
        frame: u32,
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
        let end = u32::try_from(rescale_q(
            i64::from(end),
            Rational::new(1, self.sample_rate as i32),
            Rational::new(1, self.timescale as i32),
        ))
        .map_err(|_| invalid("audio discard exceeds track timebase"))?;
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
    pub(super) fn finish_delayed_audio<P>(&self, frag: &mut FragmentTrackData<P>) {
        let first = self.first_dts.unwrap_or(0);
        if !self.packet_trim || first <= 0 || self.codec_id == CodecId::Eac3 {
            return;
        }
        let coded = self.duration_ts;
        let Some(end) = coded
            .checked_sub(self.trailing_media_ticks as u64)
            .filter(|&n| n > 0)
        else {
            return;
        };
        let extent = coded.min((first as u64).saturating_add(end));
        let mut cursor = coded;
        for (sample, &coded) in frag.samples.iter_mut().zip(&self.fragment_windows).rev() {
            let frame = u64::from(coded);
            let Some(start) = cursor.checked_sub(frame) else {
                return;
            };
            if start < end {
                let pts = (first as u64).saturating_add(start);
                sample.duration = if pts >= extent {
                    coded
                } else {
                    frame.min(extent - pts) as u32
                };
                break;
            }
            cursor = start;
        }
    }

    /// Use the first fragment's actual decode origin and actual packet trims.
    /// On EOS the bounded fragment is already a complete index. For a longer
    /// unmeasured input the zero-duration media edit remains open to EOF.
    pub(super) fn prepare_fragment_edit<P>(
        &mut self,
        frag: &mut FragmentTrackData<P>,
        origin: Option<(i64, Rational)>,
        single_audio: bool,
        eof: bool,
    ) -> Result<()> {
        let predicted = match self.audio_extent {
            Some(wedeo_core::AudioExtent::Encoded(g)) => {
                // Opus accepts five PCM rates; dOps and the MP4 media clock
                // always use 48 kHz. All permitted ratios are integral.
                let scale = self
                    .timescale
                    .checked_div(self.sample_rate)
                    .filter(|&s| s != 0 && self.timescale.is_multiple_of(self.sample_rate));
                scale.and_then(|s| {
                    Some(AudioGapless {
                        priming: g.priming.checked_mul(s)?,
                        padding: g.padding.checked_mul(s)?,
                        presentation: g.presentation.checked_mul(u64::from(s))?,
                    })
                })
            }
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
            .zip(&self.fragment_windows)
            .all(|(s, &coded)| s.cts_offset == 0 && s.duration <= coded);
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
                            crate::demuxer::gapless::valid_coded(self.codec_id, n, frame)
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
            for (s, &coded) in frag.samples.iter_mut().zip(&self.fragment_windows) {
                s.duration = coded;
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
