//! FFmpeg's mpegts_get_dts selects a PES file position on the reference PID.
//! An access unit inside that PES does not have a separate transport position.
use super::*;

#[derive(Clone, Copy)]
struct Entry {
    packet: u64,
    dts: i64,
}

impl Reader {
    fn next_timestamp(
        &mut self,
        start: u64,
        end: u64,
        packets: u64,
        pid: u16,
        clock: i64,
    ) -> Result<Option<Entry>> {
        let stride = self.layout.stride;
        self.source
            .seek_abs(start * stride as u64)
            .map_err(io_error)?;
        let mut raw = [0u8; 204];
        let mut probe = pes::TimestampProbe::default();
        for index in start..packets {
            // The PES may start inside this search interval while its
            // timestamp field continues in the next transport packet.
            if index >= end && probe.start.is_none() {
                break;
            }
            self.source
                .read_exact(&mut raw[..stride])
                .map_err(io_error)?;
            let data = &raw[self.layout.prefix..self.layout.prefix + 188];
            let p = TsPacket::try_new(data).ok_or_else(|| bad("lost TS packet sync"))?;
            if u16::from(p.pid()) != pid {
                continue;
            }
            let Some(payload) = p.payload() else { continue };
            let start = p.payload_unit_start_indicator();
            if start && index >= end {
                break;
            }
            if let Some((packet, _, dts)) = probe.observe(start, index, payload) {
                return Ok(Some(Entry {
                    packet,
                    dts: pes::indexed_clock(dts, clock),
                }));
            }
        }
        Ok(None)
    }

    fn transport_anchor(
        &mut self,
        pid: u16,
        target: i64,
        packets: u64,
        origin: i64,
    ) -> Result<Option<Entry>> {
        let Some(mut first) = self.next_timestamp(0, packets, packets, pid, origin)? else {
            return Ok(None);
        };
        let mut limit = packets;
        while first.dts < target && limit - first.packet > 1 {
            let mid = first.packet.midpoint(limit);
            if let Some(hit) = self.next_timestamp(mid, limit, packets, pid, origin)?
                && hit.dts <= target
            {
                first = hit;
            } else {
                limit = mid;
            }
        }
        Ok(Some(first))
    }

    pub(super) fn seek_transport(&mut self, movie_us: i64) -> Result<bool> {
        if !self.source.is_seekable() {
            // FFmpeg rebases the input even if binary seeking fails on a
            // pipe. The initial PES packets remain available for stream-copy
            // preroll; decoded output still trims to its requested in-point.
            return Ok(std::mem::take(&mut self.unread));
        }
        let Some(size) = self.source.size_hint() else {
            return Ok(false);
        };
        let Some(reference) = self.header.seek_reference_track() else {
            return Ok(false);
        };
        let pid = self.header.tracks[reference].id.0 as u16;
        // ffmpeg_demux.c uses DTS preroll for reordered input without AVFMT_SEEK_TO_PTS.
        let reordered = self.header.tracks.iter().any(|t| {
            t.params.video().is_some_and(|v| {
                t.codec_id == CodecId::H264
                    && wedeo_syntax::h264::avcc_reorder_delay(&v.extradata) != 0
            })
        });
        let seek = movie_us.saturating_sub(if reordered { 3_000_000 / 23 } else { 0 });
        let target = rescale_q(seek, TIME_BASE_Q, CLOCK);
        let saved = self.source.tell();
        let origin = self.header.tracks[reference].start_time.get().unwrap_or(0);
        let result = self.transport_anchor(pid, target, size / self.layout.stride as u64, origin);
        let first = match result {
            Ok(Some(entry)) => entry,
            other => {
                self.source.seek_abs(saved).map_err(io_error)?;
                return other.map(|_| false);
            }
        };
        let pos = first.packet * self.layout.stride as u64;
        self.reset_transport(pos, Some(first.dts))?;
        // A PES header timestamps the first access unit starting in that
        // PES. Its payload can begin with the tail of an earlier frame.
        // Try the direct anchor first. On a split unit, rebuild packet
        // boundaries with the ordinary parser, retaining only the suffix.
        if !self.prime_seek() {
            self.reset_transport(0, None)?;
            let cut = if self.report {
                pos.saturating_sub((self.layout.stride - self.layout.prefix - 188) as u64)
            } else {
                pos
            };
            for track in &mut self.tracks {
                track.output_from(cut);
            }
        }
        if self.eof {
            // With only one E-AC-3 unit after a seek, the reference parser
            // reaches EOF before a second sync header establishes duration.
            for t in &self.header.tracks {
                if t.codec_id == CodecId::Eac3 {
                    let mut packets = self.queue.iter_mut().filter(|p| p.track_id == t.id);
                    if let Some(first) = packets.next()
                        && packets.next().is_none()
                    {
                        first.duration = 0;
                    }
                }
            }
        }
        Ok(true)
    }
    fn prime_seek(&mut self) -> bool {
        let start = self.pos;
        while !self.eof && self.tracks.iter().any(|t| t.batches_seen == 0) {
            if self.pos.saturating_sub(start) >= 8 * 1024 * 1024 {
                return false;
            }
            if self.step().is_err() {
                return false;
            }
        }
        true
    }

    pub(super) fn reset_transport(&mut self, pos: u64, clock: Option<i64>) -> Result<()> {
        self.source.seek_abs(pos).map_err(io_error)?;
        self.pos = pos;
        self.prefix = Cursor::default();
        self.eof = false;
        self.queue.clear();
        self.previous.clear();
        self.seek_targets.clear();
        for section in self.sections.values_mut() {
            section.reset();
        }
        for track in &mut self.tracks {
            if let Some(ts) = clock {
                track.restart_at(ts);
            } else {
                *track = pes::PesStream::new(track.stream.clone(), self.report)?.0;
            }
        }
        Ok(())
    }
}
