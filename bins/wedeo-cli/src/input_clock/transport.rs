//! Packet timestamp correction for FFmpeg inputs with discontinuous clocks.
//! The file offset is shared across PIDs; each enabled stream predicts its own DTS.
use std::collections::BTreeMap;
use wedeo::core::*;

struct Stream {
    last: Option<i64>,
    next: Option<i64>,
    audio_step: Option<i64>,
    missing_ticks: Option<i64>,
    video_step: i64,
}

pub(super) struct TransportClock {
    streams: BTreeMap<u32, Stream>,
    pub start_us: Option<i64>,
    wrap_33bit: bool,
    copy_only: bool,
    previous: i64,
    seek_us: i64,
    offset: i64,
    threshold: i64,
    copy_ts: bool,
}

impl TransportClock {
    pub fn new(
        header: &ContainerHeader,
        ports: impl Iterator<Item = usize>,
        threshold: i64,
        copy_ts: bool,
        seek_us: i64,
        copy_only: bool,
    ) -> Self {
        let mut streams = BTreeMap::new();
        let mut start_us: Option<i64> = None;
        for i in ports {
            let t = &header.tracks[i];
            if let Some(start) = t
                .start_time
                .rescale(t.time_base, TIME_BASE_Q, Rounding::NearInf)
                .get()
            {
                start_us = Some(start_us.map_or(start, |old| old.min(start)));
            }
            let audio_step = t.params.audio().filter(|a| a.sample_rate > 0).map(|a| {
                // FFmpeg's Dolby transport parsers set packet duration but
                // leave codecpar.frame_size zero in ist_dts_update.
                if matches!(t.codec_id, CodecId::Ac3 | CodecId::Eac3) {
                    0
                } else {
                    i64::from(a.frame_size) * 1_000_000 / i64::from(a.sample_rate)
                }
            });
            let video_step = t
                .params
                .video()
                .filter(|v| v.avg_frame_rate.is_valid())
                .map_or(0, |v| {
                    rescale_q(
                        1,
                        Rational::new(v.avg_frame_rate.den, v.avg_frame_rate.num),
                        TIME_BASE_Q,
                    )
                });
            streams.insert(
                t.id.0,
                Stream {
                    last: None,
                    missing_ticks: None,
                    next: None,
                    audio_step,
                    video_step,
                },
            );
        }
        Self {
            streams,
            start_us,
            wrap_33bit: header.format_name == "mpegts",
            copy_only,
            previous: 0,
            seek_us,
            offset: 0,
            threshold,
            copy_ts,
        }
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.previous = 0;
        for s in self.streams.values_mut() {
            s.last = None;
            s.next = None;
            s.missing_ticks = None;
        }
    }

    fn shift(p: &mut Packet, ticks: i64) -> Result<()> {
        if ticks != 0 {
            for ts in [&mut p.pts, &mut p.dts] {
                if ts.is_known() {
                    *ts = ts.checked_add(ticks).ok_or_else(|| {
                        Error::invalid_data("input clock", "timestamp discontinuity overflow")
                    })?;
                }
            }
        }
        Ok(())
    }

    pub fn observe(&mut self, p: &mut Packet) -> Result<()> {
        Self::shift(p, rescale_q(self.offset, TIME_BASE_Q, p.time_base))?;
        let Some(s) = self.streams.get_mut(&p.track_id.0) else {
            return Ok(());
        };
        let tb = p.time_base;
        let seek = rescale_q(self.seek_us, TIME_BASE_Q, tb);
        let micros = |ticks: i64| rescale_q(ticks.saturating_sub(seek), tb, TIME_BASE_Q);
        let mut current = p.dts.get().map(micros);
        if let (Some(dts), Some(now)) = (p.dts.get(), current) {
            // ffmpeg's file clock starts at zero in the rebased time domain.
            let expected = s.next.unwrap_or(self.previous);
            let delta = now.saturating_sub(expected);
            let wrapped = self.wrap_33bit
                && s.next.is_some()
                && self.copy_ts
                && micros(dts.saturating_add(1i64 << 33)).abs_diff(expected)
                    < delta.unsigned_abs() / 10;
            let exceeds = self.threshold < 0 || delta.unsigned_abs() > self.threshold as u64;
            let backwards = s
                .last
                .is_some_and(|last| now.saturating_add(100_000) < last);
            if (!self.copy_ts || wrapped) && (exceeds || backwards) {
                self.offset = self.offset.checked_sub(delta).ok_or_else(|| {
                    Error::invalid_data("input clock", "discontinuity offset overflow")
                })?;
                Self::shift(p, rescale_q(delta, TIME_BASE_Q, tb).saturating_neg())?;
                current = p.dts.get().map(micros);
            }
            self.previous = current.unwrap_or(now);
        }
        let current = current
            .or(s.next)
            .or_else(|| p.pts.get().map(micros))
            .unwrap_or(0);
        let step = s.audio_step.unwrap_or_else(|| {
            if p.duration != 0 {
                rescale_q(p.duration, p.time_base, TIME_BASE_Q)
            } else {
                s.video_step
            }
        });
        s.last = Some(current);
        s.next = Some(current.saturating_add(step));
        if !self.wrap_33bit && !p.pts.is_known() && !p.dts.is_known() {
            // A reset Ogg reader can emit a page without a granule anchor.
            // ffmpeg starts those packets at output time zero. A decoder
            // advances its sample clock; stream copy uses ist_dts_update.
            let origin = seek;
            let ticks = s.missing_ticks.unwrap_or(origin);
            p.pts = Timestamp::new(ticks);
            p.dts = p.pts;
            s.missing_ticks = Some(ticks.saturating_add(if self.copy_only {
                rescale_q(step, TIME_BASE_Q, tb)
            } else {
                p.duration
            }));
        } else {
            s.missing_ticks = None;
        }
        Ok(())
    }
}
