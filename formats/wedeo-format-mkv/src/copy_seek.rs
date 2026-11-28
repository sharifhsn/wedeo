//! Cue and cluster selection for FFmpeg-compatible Matroska stream copies.
use super::{MkvDemuxer, MkvTrackState};
use std::collections::VecDeque;
use wedeo_core::{CodecId, Demuxer, Error, Packet, PacketFlags, RecvStatus, Result, rescale_q};

/// The forward-input header probe can already hold packets from the first
/// clusters. Restore their logical cursor together with the retained bytes.
struct PipeCheckpoint {
    position: u64,
    in_cluster: bool,
    cluster_end: Option<u64>,
    cluster_time: i64,
    cluster_offset: u64,
    tracks: Vec<MkvTrackState>,
    pending: VecDeque<Packet>,
    retention: wedeo_core::io::ReplayRetention,
}
impl PipeCheckpoint {
    #[cfg(not(target_arch = "wasm32"))]
    fn capture(m: &mut MkvDemuxer) -> Option<Self> {
        Some(Self {
            position: m.io.tell(),
            in_cluster: m.in_cluster,
            cluster_end: m.cluster_end,
            cluster_time: m.cluster_timecode,
            cluster_offset: m.cluster_offset,
            tracks: m.tracks.clone(),
            pending: m.pending_packets.clone(),
            retention: m
                .io
                .retain_for_replay(tempfile::spooled_tempfile(1024 * 1024)),
        })
    }
    #[cfg(target_arch = "wasm32")]
    fn capture(_: &mut MkvDemuxer) -> Option<Self> {
        None
    }
}
impl Drop for PipeCheckpoint {
    fn drop(&mut self) {
        self.retention.release();
    }
}
impl MkvDemuxer {
    fn rewind_copy(&mut self, pos: u64, checkpoint: Option<&PipeCheckpoint>) -> Result<()> {
        if let Some(c) = checkpoint.filter(|c| pos < c.position) {
            self.io
                .seek_abs(c.position)
                .map_err(|e| Error::io("mkv/seek", &e))?;
            self.in_cluster = c.in_cluster;
            self.cluster_end = c.cluster_end;
            self.cluster_timecode = c.cluster_time;
            self.cluster_offset = c.cluster_offset;
            self.tracks.clone_from(&c.tracks);
            self.pending_packets.clone_from(&c.pending);
            Ok(())
        } else {
            self.restart_cluster(pos)
        }
    }

    pub(super) fn position_copy(&mut self, movie_us: i64) -> Result<bool> {
        if !self.io.is_seekable() && !self.initial_pipe {
            return Ok(false);
        }
        let Some(index) = self.header.seek_reference_track() else {
            return Ok(false);
        };
        let desc = &self.header.tracks[index];
        let reordered = self.header.tracks.iter().any(|t| {
            t.codec_id == CodecId::H264
                && t.params
                    .video()
                    .is_some_and(|v| wedeo_syntax::h264::avcc_reorder_delay(&v.extradata) > 0)
        });
        // Matroska seeks by DTS. The FFmpeg front end leaves decoder preroll
        // for reordered video before performing the keyframe-index lookup.
        let target = rescale_q(
            movie_us.saturating_sub(if reordered { 3_000_000 / 23 } else { 0 }),
            wedeo_core::TIME_BASE_Q,
            self.segment_time_base,
        );
        let id = desc.id;
        let number = self.tracks[index].track_number;
        let origin = self
            .first_cluster_offset
            .ok_or_else(|| Error::not_found("mkv/seek", "no cluster for packet seek"))?;
        let checkpoint = if self.initial_pipe {
            let Some(checkpoint) = PipeCheckpoint::capture(self) else {
                return Ok(false);
            };
            Some(checkpoint)
        } else {
            None
        };
        let mut anchor = None;
        let mut bracketed = false;
        if self.cues.len() >= 2 {
            for cue in self.cues.iter().filter(|c| c.track_number == number) {
                if cue.timestamp > target {
                    bracketed = anchor.is_some();
                    break;
                }
                anchor = Some((
                    cue.timestamp,
                    self.segment_data_start
                        .saturating_add(cue.cluster_rel_offset),
                ));
            }
        }
        if !bracketed {
            self.rewind_copy(anchor.map_or(origin, |(_, off)| off), checkpoint.as_ref())?;
            while let RecvStatus::Ready(p) = self.read_packet()? {
                if p.track_id != id || !p.flags.contains(PacketFlags::KEY) {
                    continue;
                }
                let Some(ts) = p.pts.get() else {
                    continue;
                };
                if ts > target && anchor.is_some() {
                    break;
                }
                // FFmpeg keeps both cue and packet index entries. CodecDelay
                // can put the first block PTS before its cluster's cue.
                if anchor.is_none_or(|(indexed, _)| ts >= indexed) {
                    anchor = Some((ts, self.cluster_offset));
                }
                if ts >= target {
                    break;
                }
            }
        }
        let (cut, pos) = anchor.unwrap_or((i64::MIN, origin));
        self.rewind_copy(pos, checkpoint.as_ref())?;
        if Some(pos) == self.first_cluster_offset {
            // ff_read_frame_flush clears the discovery-time CodecDelay skip.
            // Matroska does not reinject it when seeking to the first cluster.
            // On a pipe that side datum may already be on the replayed packet.
            for (track, desc) in self.tracks.iter_mut().zip(&self.header.tracks) {
                let Some(pad) = desc
                    .params
                    .audio()
                    .map(|a| a.initial_padding)
                    .filter(|&n| n != 0)
                else {
                    continue;
                };
                let side = self
                    .pending_packets
                    .iter_mut()
                    .find(|p| p.track_id == desc.id)
                    .map_or(&mut track.pending_side_data, |p| &mut p.side_data);
                if let Some(i) = side.iter().position(|item| matches!(item, wedeo_core::SideData::SampleTrim { skip_start, skip_end: 0 } if *skip_start == pad)) {
                    side.remove(i);
                }
            }
        }
        while let RecvStatus::Ready(p) = self.read_packet()? {
            if p.pts.get().is_none_or(|ts| ts >= cut) {
                self.pending_packets.push_front(p);
                break;
            }
        }
        Ok(true)
    }
}
