//! Media time examined by avformat_find_stream_info, measured independently per stream.
use wedeo_core::{
    MediaType, Packet, Rational, Rounding, TIME_BASE_Q, TrackDescriptor, rescale_q, rescale_q_rnd,
};

#[derive(Clone, Default)]
pub(super) struct Stream {
    packets: i64,
    duration: i64,
    first_dts: Option<(i64, i64)>,
    last_dts: Option<(i64, i64)>,
}

impl Stream {
    pub fn reached(&mut self, packet: &Packet, track: &TrackDescriptor, limit_us: i64) -> bool {
        // FFmpeg reads the candidate packet before testing the time already
        // analyzed, and starts adding packet durations after its first two.
        if self.packets > 1 {
            if let Some(dts) = packet.dts.get() {
                if let Some(((first, first_index), (last, last_index))) =
                    self.first_dts.zip(self.last_dts)
                {
                    let count = last_index - first_index;
                    if dts <= last
                        || (count > 0
                            && dts.saturating_sub(last) / 1000 > last.saturating_sub(first) / count)
                    {
                        self.first_dts = None;
                    }
                }
                self.first_dts.get_or_insert((dts, self.packets));
                self.last_dts = Some((dts, self.packets));
            }
            let mut elapsed = rescale_q(self.duration, packet.time_base, TIME_BASE_Q);
            if let Some(video) = track.params.video().filter(|v| v.avg_frame_rate.is_valid()) {
                let rate = video.avg_frame_rate;
                elapsed = elapsed.max(rescale_q(
                    self.packets,
                    Rational::new(rate.den, rate.num),
                    TIME_BASE_Q,
                ));
            }
            if elapsed == 0
                && self.packets > 30
                && let Some(((start, _), (end, _))) = self.first_dts.zip(self.last_dts)
            {
                elapsed = rescale_q(end.saturating_sub(start), packet.time_base, TIME_BASE_Q);
            }
            let subtitle = track.params.media_type() == MediaType::Subtitle;
            let limit_us = match (limit_us, subtitle) {
                (0, true) => 30_000_000,
                (0, false) => 5_000_000,
                _ => limit_us,
            };
            if elapsed >= limit_us {
                return true;
            }
            let mut duration = packet.duration;
            if duration == 0
                && let Some(width) = track.codec_id.pcm_coded_bytes()
                && let Some(audio) = track
                    .params
                    .audio()
                    .filter(|a| a.sample_rate > 0 && a.channel_layout.nb_channels > 0)
            {
                let samples = packet.len() as i64
                    / (width as i64 * i64::from(audio.channel_layout.nb_channels));
                duration = rescale_q_rnd(
                    samples,
                    Rational::new(1, audio.sample_rate as i32),
                    packet.time_base,
                    Rounding::Down,
                    false,
                );
            }
            if duration > 0 {
                self.duration = self.duration.saturating_add(duration);
                if subtitle
                    && let Some((pts, start)) = packet.pts.get().zip(track.start_time.get())
                    && pts >= start
                {
                    self.duration = self.duration.min(pts.saturating_sub(start));
                }
            }
        }
        self.packets += 1;
        false
    }
}
