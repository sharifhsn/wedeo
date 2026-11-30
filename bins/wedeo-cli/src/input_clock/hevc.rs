//! FFmpeg discovers the output rate over a bounded prefix of raw HEVC.
//! Each picture still advances at the active decoder cadence, including across EOS.
use super::*;
use std::collections::VecDeque;

fn timing(packet: &Packet) -> (Option<Rational>, Option<u64>) {
    for side in &packet.side_data {
        if let SideData::ElementaryPictureTiming { rate, lookahead } = side {
            let end = packet
                .pos
                .zip(*lookahead)
                .map(|(pos, n)| pos + packet.len() as u64 + u64::from(n));
            return (*rate, end);
        }
    }
    (None, None)
}

pub(crate) fn probe_rate(
    mut demuxer: Box<dyn Demuxer>,
    limits: ProbeLimits,
    report_packets: Option<u64>,
) -> Result<Box<dyn Demuxer>> {
    if demuxer.header().format_name != "hevc" {
        return Ok(demuxer);
    }
    // libavformat also analyzes 20 frames for rate discovery, after the first two.
    let packets = report_packets.unwrap_or(50).max(22);
    let mut header = demuxer.header().clone();
    let mut prefix = VecDeque::new();
    let mut bytes = 0u64;
    let mut elapsed = 0i64;
    let mut read_through = 0;
    let duration_us = if limits.duration_us > 0 {
        limits.duration_us
    } else {
        5_000_000
    };
    // Default max_ts_probe in avformat_find_stream_info. Raw HEVC carries no DTS.
    while (prefix.len() as u64) < packets && bytes < limits.bytes {
        let RecvStatus::Ready(packet) = demuxer.read_packet()? else {
            break;
        };
        // find_stream_info has already parsed this packet when it checks the
        // elapsed analysis time, using both known durations and the raw 25 fps default.
        let at_limit = prefix.len() > 1
            && rescale_q(elapsed, packet.time_base, TIME_BASE_Q).max(prefix.len() as i64 * 40_000)
                >= duration_us;
        if let Some(end) = timing(&packet).1 {
            // ff_raw_read_partial_packet feeds 1024-byte blocks into the parser.
            read_through = end.next_multiple_of(1024);
        }
        bytes = bytes.saturating_add(packet.data.len() as u64);
        if prefix.len() > 1 {
            elapsed = elapsed.saturating_add(packet.duration);
        }
        if let StreamParams::Video(first) = &mut header.tracks[0].params
            && let Some(rate) = timing(&packet).0
        {
            first.avg_frame_rate = rate;
        }
        prefix.push_back(packet);
        if at_limit {
            break;
        }
    }
    Ok(super::video_probe::replay(
        demuxer,
        header,
        prefix,
        report_packets.map(|_| read_through),
    ))
}

// libavformat uses the inverse time base after probing an elementary stream
// with no signaled rate, once queued parser output from the last read is spent.
pub(super) fn post_probe(packet: &mut Packet, end: u64) {
    let (rate, needed) = timing(packet);
    if rate.is_none() && needed.is_none_or(|at| at > end) {
        packet.duration = 1;
    }
}

pub(crate) struct PresentationClock {
    decoder: Box<dyn Decoder>,
    next: i64,
    interval: i64,
    initial: Rational,
}
impl PresentationClock {
    pub(crate) fn wrap(decoder: Box<dyn Decoder>, initial: Rational) -> Box<dyn Decoder> {
        Box::new(Self {
            decoder,
            next: 0,
            interval: 0,
            initial,
        })
    }
}
impl Decoder for PresentationClock {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        let status = self.decoder.send_packet(packet)?;
        if matches!(status, SendStatus::Accepted)
            && let Some(p) = packet
        {
            let rate = timing(p).0.unwrap_or(self.initial);
            self.interval = if rate.is_valid() {
                rescale_q(1, rate.invert(), p.time_base)
            } else {
                p.duration
            };
        }
        Ok(status)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        let mut status = self.decoder.receive()?;
        if let RecvStatus::Ready(MediaUnit::Video(frame)) = &mut status {
            if !frame.pts.is_known() {
                frame.pts = Timestamp::new(self.next);
            }
            self.next = frame
                .pts
                .raw()
                .checked_add(self.interval)
                .ok_or_else(|| Error::invalid_data("hevc", "elementary timestamp overflow"))?;
        }
        Ok(status)
    }
    fn flush(&mut self) {
        self.next = 0;
        self.interval = 0;
        self.decoder.flush();
    }
    fn health(&self) -> &StreamHealth {
        self.decoder.health()
    }
}
