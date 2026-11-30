//! Bounded discovery of a video encoder's nominal frame rate. Retain probed
//! packets for both files and pipes and keep their original media timestamps.
use super::*;
use std::collections::VecDeque;

struct PacketPrefix {
    source: Box<dyn Demuxer>,
    header: ContainerHeader,
    packets: VecDeque<Packet>,
    hevc_report_end: Option<u64>,
}
pub(super) fn replay(
    source: Box<dyn Demuxer>,
    header: ContainerHeader,
    packets: VecDeque<Packet>,
    hevc_report_end: Option<u64>,
) -> Box<dyn Demuxer> {
    Box::new(PacketPrefix {
        source,
        header,
        packets,
        hevc_report_end,
    })
}
impl Demuxer for PacketPrefix {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if let Some(p) = self.packets.pop_front() {
            return Ok(RecvStatus::Ready(p));
        }
        let mut result = self.source.read_packet()?;
        if let (Some(end), RecvStatus::Ready(p)) = (self.hevc_report_end, &mut result) {
            super::hevc::post_probe(p, end);
        }
        Ok(result)
    }
    fn indexed_decode_seek(&self) -> bool {
        self.source.indexed_decode_seek()
    }
    fn seek_for_packet_copy(&mut self, us: i64) -> Result<bool> {
        let moved = self.source.seek_for_packet_copy(us)?;
        if moved {
            self.packets.clear();
        }
        Ok(moved)
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        self.source.seek(target)?;
        self.packets.clear();
        Ok(())
    }
    fn health(&self) -> &StreamHealth {
        self.source.health()
    }
}

pub(crate) fn transcode_input(
    mut source: Box<dyn Demuxer>,
    request: &crate::ops::TranscodeReq,
    limits: Option<ProbeLimits>,
    output_format: &str,
) -> Result<Box<dyn Demuxer>> {
    if request.no_video || request.video_codec.as_deref() == Some("copy") {
        return Ok(source);
    }
    let limits = limits.unwrap_or_default();
    if source.header().format_name == "hevc" {
        return super::hevc::probe_rate(source, limits, None);
    }
    // FFV1 has no codec-level frame rate. Matroska may omit DefaultDuration.
    // Do not hold a frame-limited pipe open just to discover a nominal cadence.
    if !matches!(output_format, "matroska" | "webm" | "mp4" | "mov" | "ivf")
        || request.duration_sec.is_some()
    {
        return Ok(source);
    }
    let [track] = source.header().tracks.as_slice() else {
        return Ok(source);
    };
    if source.header().format_name != "matroska"
        || track.codec_id != CodecId::Ffv1
        || !track
            .params
            .video()
            .is_some_and(|v| !v.avg_frame_rate.is_valid())
        || request.frames_video.is_some()
        || request
            .codec_options
            .iter()
            .any(|(k, _)| k.split(':').next() == Some("frames"))
    {
        return Ok(source);
    }
    let tb = track.time_base;
    if !tb.is_valid() {
        return Ok(source);
    }
    let max_us = if limits.duration_us <= 0 {
        5_000_000
    } else {
        limits.duration_us
    };
    let mut prefix = VecDeque::new();
    let mut times = Vec::new();
    let mut bytes = 0u64;
    let count = if tb.to_f64() > 0.0005 { 41 } else { 21 };
    while prefix.len() < count && bytes < limits.bytes {
        let RecvStatus::Ready(p) = source.read_packet()? else {
            break;
        };
        bytes = bytes.saturating_add(p.len() as u64);
        let stamp = p.dts.get().or(p.pts.get());
        prefix.push_back(p);
        let Some(stamp) = stamp else { break };
        times.push(stamp);
        if rescale_q(stamp.saturating_sub(times[0]), tb, TIME_BASE_Q) >= max_us {
            break;
        }
    }
    let mut header = source.header().clone();
    if times.len() == prefix.len()
        && let Some(rate) = nominal_rate(&times, tb)
        && let StreamParams::Video(v) = &mut header.tracks[0].params
    {
        v.avg_frame_rate = rate;
    }
    Ok(replay(source, header, prefix, None))
}

fn standard_rates() -> impl Iterator<Item = i32> {
    // Units of 1/12012 fps, as in libavformat/demux.c:get_std_framerate.
    (1..=360)
        .map(|n| n * 1001)
        .chain((31..=60).chain([80, 120, 240]).map(|n| n * 12012))
        .chain([24, 30, 60, 12, 15, 48].map(|n| n * 12000))
}
fn nominal_rate(times: &[i64], tb: Rational) -> Option<Rational> {
    if times.len() < 3 || times.windows(2).any(|p| p[1] <= p[0]) {
        return None;
    }
    let span = times.last()?.checked_sub(times[0])?;
    let n = times.len() - 1;
    let unit = tb.to_f64();
    let common = times
        .windows(2)
        .skip(3)
        .fold(0, |g, p| gcd(g, (p[1] - p[0]) as u64));
    let rate = if n > 15 && common > (i64::from(tb.den) / (500 * i64::from(tb.num))).max(1) as u64 {
        let (a, b, _) = reduce(
            i64::from(tb.den),
            i64::from(tb.num).checked_mul(common as i64)?,
            i32::MAX.into(),
        );
        Rational::new(a, b)
    } else {
        let mean = span as f64 * unit / n as f64;
        let mut best = 0.01;
        let mut candidate = None;
        for freq in standard_rates() {
            let rate = f64::from(freq) / 12012.0;
            if rate < 1.0 || rate >= 1.01 / unit || mean < 0.8 / rate {
                continue;
            }
            for phase in [0.0, 0.5] {
                let (mut sum, mut squares) = (0., 0.);
                for &t in &times[1..] {
                    let v = t as f64 * unit * rate + phase;
                    let e = v - v.round_ties_even();
                    sum += e;
                    squares += e * e;
                }
                let error = squares / n as f64 - (sum / n as f64).powi(2);
                if error < best && best > 1e-9 {
                    best = error;
                    candidate = Some(freq);
                }
            }
        }
        let mut q = Rational::new(candidate?, 12012);
        q.reduce(i32::MAX.into());
        q
    };
    // Only publish an inferred encoder grid when all observed presentations
    // round-trip to their original tick. Retain genuinely irregular clocks.
    let base = rate.invert();
    times
        .iter()
        .all(|&t| {
            let dt = t - times[0];
            rescale_q(rescale_q(dt, tb, base), base, tb) == dt
        })
        .then_some(rate)
}
