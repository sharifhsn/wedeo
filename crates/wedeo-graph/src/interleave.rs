//! Merge independently produced MP4 tracks in decode-time order before the
//! muxer groups physically adjacent samples into chunks.
use std::cmp::Ordering;
use std::collections::VecDeque;
use wedeo_core::{
    ContainerHeader, Error, Muxer, Packet, Rational, Result, TIME_BASE_Q, TrackId, rescale_q,
};

struct TimedPacket {
    adjusted_dts: i64,
    time_base: Rational,
    packet: Packet,
}
impl TimedPacket {
    fn compare(&self, other: &Self) -> Ordering {
        let a = self.time_base;
        let b = other.time_base;
        let left = i128::from(self.adjusted_dts) * i128::from(a.num) * i128::from(b.den);
        let right = i128::from(other.adjusted_dts) * i128::from(b.num) * i128::from(a.den);
        left.cmp(&right)
    }
    fn micros(&self) -> i64 {
        rescale_q(self.adjusted_dts, self.time_base, TIME_BASE_Q)
    }
}
struct Stream {
    id: TrackId,
    delay: i64,
    time_base: Rational,
    queue: VecDeque<TimedPacket>,
}
pub(crate) struct Interleaver {
    streams: Vec<Stream>,
    output_clock: Option<Rational>,
    bytes: usize,
    count: usize,
}
impl Interleaver {
    pub fn for_header(header: &ContainerHeader, requested: bool) -> Option<Self> {
        if header.tracks.len() < 2
            || !requested && !matches!(header.format_name, "mp4" | "mov" | "mpegts")
        {
            return None;
        }
        let streams = header
            .tracks
            .iter()
            .map(|track| Stream {
                id: track.id,
                delay: track.single_media_edit().map_or(0, |(delay, edit)| {
                    delay.saturating_sub(edit.media_time.raw())
                }),
                time_base: track.time_base,
                queue: VecDeque::new(),
            })
            .collect();
        Some(Self {
            streams,
            output_clock: (requested && matches!(header.format_name, "matroska" | "mkv" | "webm"))
                .then_some(Rational::new(1, 1000)),
            bytes: 0,
            count: 0,
        })
    }

    pub fn push(&mut self, packet: Packet, muxer: &mut dyn Muxer) -> Result<u64> {
        let Some(ts) = packet
            .dts
            .get()
            .or(packet.pts.get())
            .filter(|_| packet.time_base.is_valid())
        else {
            let n = self.drain(muxer, true)?;
            muxer.write_packet(&packet)?;
            return Ok(n + 1);
        };
        let stream = self
            .streams
            .iter_mut()
            .find(|s| s.id == packet.track_id)
            .ok_or_else(|| Error::not_found("muxer_node", "unknown packet track"))?;
        let delta = rescale_q(stream.delay, stream.time_base, packet.time_base);
        self.bytes += packet.len();
        self.count += 1;
        let time_base = self.output_clock.unwrap_or(packet.time_base);
        stream.queue.push_back(TimedPacket {
            adjusted_dts: rescale_q(ts.saturating_add(delta), packet.time_base, time_base),
            time_base,
            packet,
        });
        self.drain(muxer, false)
    }

    pub fn drain(&mut self, muxer: &mut dyn Muxer, end: bool) -> Result<u64> {
        let mut written = 0;
        while let Some((port, first)) = self
            .streams
            .iter()
            .enumerate()
            .filter_map(|(i, s)| Some((i, s.queue.front()?)))
            .min_by(|(i, a), (j, b)| a.compare(b).then(i.cmp(j)))
        {
            // ff_interleave_packet_per_dts allows ten seconds of skew.
            // Bound queues with missing track data or repeated timestamps too.
            if !end
                && self.bytes < 8 * 1024 * 1024
                && self.count < 8192
                && self.streams.iter().any(|s| s.queue.is_empty())
            {
                let deadline = first.micros().saturating_add(10_000_000);
                if self
                    .streams
                    .iter()
                    .filter_map(|s| s.queue.back())
                    .all(|p| p.micros() <= deadline)
                {
                    break;
                }
            }
            let p = self.streams[port].queue.pop_front().unwrap().packet;
            self.bytes -= p.len();
            self.count -= 1;
            let mut queued = self
                .streams
                .iter()
                .flat_map(|s| s.queue.iter().map(|q| &q.packet));
            muxer.write_interleaved_packet(&p, &mut queued)?;
            written += 1;
        }
        Ok(written)
    }
}
