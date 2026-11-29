//! File-fed MPEG transport stream demuxer. The transport tables map PIDs to
//! elementary readers; the coded AAC packets use the existing Wedeo framers.
#![forbid(unsafe_code)]

mod dolby;
mod framing;
mod mpa;
mod pes;
pub mod program;
mod psi;
mod seek;
pub mod write;

use mpeg2ts_reader::packet::Packet as TsPacket;
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Cursor, Read};
use wedeo_core::*;

const CLOCK: Rational = Rational::new(1, 90000);
fn bad(reason: impl Into<String>) -> Error {
    Error::invalid_data("mpegts", reason.into())
}
fn unsupported(reason: impl Into<String>) -> Error {
    Error::unsupported("mpegts", reason.into())
}
fn io_error(e: io::Error) -> Error {
    Error::io("mpegts", &e)
}

#[derive(Clone, Copy)]
struct Layout {
    stride: usize,
    prefix: usize,
}
impl Layout {
    fn detect(buf: &[u8]) -> Option<Self> {
        [(188, 0), (192, 4), (204, 0)]
            .into_iter()
            .find_map(|(stride, prefix)| {
                let plausible = (0..3).all(|i| {
                    buf.get(i * stride + prefix..i * stride + prefix + 4)
                        .is_some_and(|h| h[0] == 0x47 && h[3] & 0x30 != 0)
                });
                plausible.then_some(Self { stride, prefix })
            })
    }
}
pub struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "mpegts",
            long_name: "MPEG transport stream",
            extensions: &["ts", "m2ts", "mts"],
            mime_types: &["video/mp2t"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if Layout::detect(b).is_some() { 100 } else { 0 }
    }
    fn open_for_probe(
        &self,
        s: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::open(s, true, policy)?))
    }
    fn open(&self, s: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::open(s, false, policy)?))
    }
}

struct Reader {
    policy: ErrorPolicy,
    source: BufByteSource,
    prefix: Cursor<Vec<u8>>,
    layout: Layout,
    pos: u64,
    header: ContainerHeader,
    health: StreamHealth,
    sections: BTreeMap<u16, psi::Sections>,
    programs: BTreeMap<u16, u16>,
    pat: psi::Pat,
    maps: BTreeMap<u16, Vec<psi::Stream>>,
    indices: BTreeMap<u16, usize>,
    tracks: Vec<pes::PesStream>,
    queue: VecDeque<Packet>,
    previous: BTreeMap<u16, [u8; 188]>,
    eof: bool,
    unread: bool,
    sealed: bool,
    report: bool,
    seek_targets: BTreeMap<u32, SeekTarget>,
}
impl Reader {
    fn open(source: Box<dyn ByteSource>, report: bool, policy: ErrorPolicy) -> Result<Self> {
        let mut source = BufByteSource::new(source);
        let mut prefix = vec![0; 412];
        source.read_exact(&mut prefix).map_err(io_error)?;
        let layout = Layout::detect(&prefix)
            .ok_or_else(|| bad("expected aligned 188, 192 or 204-byte TS packets"))?;
        let mut r = Self {
            policy,
            source,
            prefix: Cursor::new(prefix),
            layout,
            pos: 0,
            header: ContainerHeader::new("mpegts"),
            health: StreamHealth::new(),
            sections: BTreeMap::from([(0, psi::Sections::default())]),
            programs: BTreeMap::new(),
            pat: psi::Pat::default(),
            maps: BTreeMap::new(),
            indices: BTreeMap::new(),
            tracks: Vec::new(),
            queue: VecDeque::new(),
            previous: BTreeMap::new(),
            eof: false,
            unread: true,
            sealed: false,
            report,
            seek_targets: BTreeMap::new(),
        };
        while !r.ready() {
            if r.pos >= 8 * 1024 * 1024 {
                return Err(bad(
                    "8 MiB discovery limit before all announced tracks were ready",
                ));
            }
            if r.eof {
                return Err(bad("no complete program and access units before EOF"));
            }
            r.step()?;
        }
        r.header.update_start_from_tracks();
        if report {
            if r.source.is_seekable() {
                r.estimate_duration()?;
            } else {
                r.initial_probe_clocks()?;
            }
            r.backfill_mpeg_audio_clocks()?;
        }
        r.sealed = true;
        Ok(r)
    }
    // A recording can begin with MPEG audio bytes before the first timestamp.
    // FFmpeg's update_initial_timestamps walks the continuous packet durations
    // back from the first dated frame. Restrict discovery to the undated prefix.
    fn backfill_mpeg_audio_clocks(&mut self) -> Result<()> {
        let tracks: Vec<_> = self
            .header
            .tracks
            .iter()
            .filter(|t| matches!(t.codec_id, CodecId::Mp2 | CodecId::Mp3))
            .map(|t| t.id)
            .filter(|id| {
                self.queue
                    .iter()
                    .find(|p| p.track_id == *id)
                    .is_some_and(|p| p.pts.is_none() && p.dts.is_none() && p.duration > 0)
            })
            .collect();
        if tracks.is_empty() {
            return Ok(());
        }
        let start = self.pos;
        let mut waiting: Vec<_> = tracks
            .iter()
            .copied()
            .filter(|id| {
                !self
                    .queue
                    .iter()
                    .any(|p| p.track_id == *id && p.pts.is_known() && p.dts.is_known())
            })
            .collect();
        while !waiting.is_empty() && !self.eof && self.pos.saturating_sub(start) < 8 * 1024 * 1024 {
            let before = self.queue.len();
            self.step()?;
            for p in self.queue.range(before..) {
                if p.pts.is_known() && p.dts.is_known() {
                    waiting.retain(|id| *id != p.track_id);
                }
            }
        }
        for id in tracks {
            let mut span = 0i64;
            let mut clock = None;
            for p in self.queue.iter().filter(|p| p.track_id == id) {
                if p.pts.is_known() || p.dts.is_known() {
                    clock = p.pts.checked_add(-span).zip(p.dts.checked_add(-span));
                    break;
                }
                if p.duration <= 0 {
                    break;
                }
                let Some(end) = span.checked_add(p.duration) else {
                    break;
                };
                span = end;
            }
            if let Some((mut pts, mut dts)) = clock {
                self.header.tracks[self.indices[&(id.0 as u16)]].start_time = pts;
                for p in self.queue.iter_mut().filter(|p| p.track_id == id) {
                    if p.pts.is_known() || p.dts.is_known() {
                        break;
                    }
                    p.pts = pts;
                    p.dts = dts;
                    pts = pts.checked_add(p.duration).unwrap_or(Timestamp::NONE);
                    dts = dts.checked_add(p.duration).unwrap_or(Timestamp::NONE);
                }
            }
        }
        self.header.update_start_from_tracks();
        Ok(())
    }
    fn initial_probe_clocks(&mut self) -> Result<()> {
        // demux.c:update_initial_durations can backfill the first parsed PES
        // only after a subsequent batch supplies the codec's packet duration.
        // Restrict this lookahead to FFprobe; playback uses sample timing immediately.
        while !self.eof
            && self.pos < 8 * 1024 * 1024
            && self
                .tracks
                .iter()
                .any(|t| !matches!(t.stream.codec_kind, 1 | 2 | 0x1b) && t.batches_seen < 2)
        {
            self.step()?;
        }
        let mut state = vec![(0u32, Timestamp::NONE, Timestamp::NONE); self.tracks.len()];
        for packet in &mut self.queue {
            let i = self.indices[&(packet.track_id.0 as u16)];
            let track = &self.tracks[i];
            if matches!(track.stream.codec_kind, 1 | 2 | 0x1b) {
                continue;
            }
            let (count, pts, dts) = &mut state[i];
            if packet.pos.is_some() {
                *count += 1;
                *pts = packet.pts;
                *dts = packet.dts;
            }
            if *count != 1 {
                continue;
            }
            if self.eof && track.batches_seen == 1 {
                packet.duration = 0;
                if packet.pos.is_none() {
                    packet.pts = Timestamp::NONE;
                    packet.dts = Timestamp::NONE;
                }
            } else {
                packet.pts = *pts;
                packet.dts = *dts;
                *pts = pts.checked_add(packet.duration).unwrap_or(Timestamp::NONE);
                *dts = dts.checked_add(packet.duration).unwrap_or(Timestamp::NONE);
            }
        }
        Ok(())
    }
    fn estimate_duration(&mut self) -> Result<()> {
        // FFmpeg's MPEG-TS duration estimate uses the timestamp of the last
        // PES plus one parsed frame duration, even when the PES contains many AUs.
        let Some(size) = self
            .source
            .size_hint()
            .filter(|_| self.source.is_seekable())
        else {
            return Ok(());
        };
        let stride = self.layout.stride as u64;
        let saved = self.source.tell();
        let mut window = 250_000;
        let mut ends = BTreeMap::new();
        loop {
            let first = size.saturating_sub(window).div_ceil(stride) * stride;
            self.source.seek_abs(first).map_err(io_error)?;
            let mut tail = vec![0; (size - first) as usize];
            self.source.read_exact(&mut tail).map_err(io_error)?;
            let mut partial = BTreeMap::<u16, pes::TimestampProbe>::new();
            let mut counts = BTreeMap::new();
            for raw in tail.chunks_exact(self.layout.stride) {
                let Some(p) = TsPacket::try_new(&raw[self.layout.prefix..self.layout.prefix + 188])
                else {
                    continue;
                };
                let pid = u16::from(p.pid());
                let Some(&index) = self.indices.get(&pid) else {
                    continue;
                };
                let track = &self.header.tracks[index];
                let Some(start) = track.start_time.get() else {
                    continue;
                };
                let Some(data) = p.payload() else {
                    continue;
                };
                if let Some((_, pts, _)) = partial.entry(pid).or_default().observe(
                    p.payload_unit_start_indicator(),
                    0,
                    data,
                ) {
                    let time = pes::unwrap_clock(pts, Some(start));
                    ends.entry(index)
                        .and_modify(|v: &mut i64| *v = (*v).max(time))
                        .or_insert(time);
                    *counts.entry(index).or_insert(0usize) += 1;
                }
            }
            // Seek farther back for sparse PIDs and reordered pictures whose
            // highest presentation time can precede the final PES in file order.
            if first == 0
                || window >= 4 * 1024 * 1024
                || self.header.tracks.iter().enumerate().all(|(i, t)| {
                    counts.get(&i).copied().unwrap_or(0)
                        >= if t.params.video().is_some() { 16 } else { 1 }
                })
            {
                break;
            }
            window = (window * 2).min(4 * 1024 * 1024);
        }
        self.source.seek_abs(saved).map_err(io_error)?;
        let mut end_us = None;
        for (index, stamp) in ends {
            let t = &mut self.header.tracks[index];
            let duration = match &t.params {
                StreamParams::Audio(a) => rescale_q_rnd(
                    i64::from(a.frame_size),
                    Rational::new(1, a.sample_rate as i32),
                    CLOCK,
                    Rounding::Down,
                    false,
                ),
                StreamParams::Video(v) if v.avg_frame_rate.num > 0 => rescale_q(
                    i64::from(v.avg_frame_rate.den),
                    Rational::new(1, v.avg_frame_rate.num),
                    CLOCK,
                ),
                _ => 0,
            };
            if let Some(start) = t.start_time.get() {
                let end = stamp + duration;
                if end >= start {
                    t.duration = end - start;
                    let us = rescale_q(end, CLOCK, TIME_BASE_Q);
                    end_us = Some(end_us.map_or(us, |v: i64| v.max(us)));
                }
            }
        }
        if let (Some(end), Some(start)) = (end_us, self.header.start_time.get()) {
            self.header.duration = Some(end - start);
        }
        Ok(())
    }
    fn ready(&self) -> bool {
        self.pat.complete
            && !self.tracks.is_empty()
            && self.programs.keys().all(|k| self.maps.contains_key(k))
            && self.header.tracks.iter().all(|t| match &t.params {
                StreamParams::Audio(a) => a.sample_rate > 0 && a.channel_layout.nb_channels > 0,
                StreamParams::Video(v)
                    if matches!(t.codec_id, CodecId::Mpeg1video | CodecId::Mpeg2video) =>
                {
                    v.width > 0 && v.height > 0
                }
                StreamParams::Video(v) => !v.extradata.is_empty(),
                _ => false,
            })
    }
    fn table(&mut self, pid: u16, b: &[u8]) -> Result<()> {
        if b[5] & 1 == 0 {
            return Ok(());
        }
        if pid == 0 {
            if b[0] != 0 {
                return Err(bad("invalid PAT table id"));
            }
            self.pat.observe(b, &mut self.programs, self.sealed)?;
            for pmt in self.programs.keys() {
                self.sections.entry(*pmt).or_default();
            }
        } else {
            if b[6] != 0 || b[7] != 0 {
                return Err(bad("PMT must have section number zero"));
            }
            if b[0] != 2 || self.programs.get(&pid) != Some(&u16::from_be_bytes([b[3], b[4]])) {
                return Err(bad("PMT does not match PAT"));
            }
            let streams = psi::streams(b)?;
            if let Some(known) = self.maps.get(&pid) {
                if known != &streams {
                    return Err(unsupported("program map changed during input"));
                }
                return Ok(());
            }
            for stream in &streams {
                if !(0x10..0x1fff).contains(&stream.pid) || self.sections.contains_key(&stream.pid)
                {
                    return Err(bad("elementary PID overlaps a table PID"));
                }
                if let Some(&i) = self.indices.get(&stream.pid) {
                    if self.tracks[i].stream != *stream {
                        return Err(bad("conflicting descriptions of shared PID"));
                    }
                } else {
                    if self.sealed {
                        return Err(unsupported("new track after discovery"));
                    }
                    let (audio, track) = pes::PesStream::new(stream.clone(), self.report)?;
                    self.indices.insert(stream.pid, self.tracks.len());
                    self.tracks.push(audio);
                    self.header.tracks.push(track);
                }
            }
            self.maps.insert(pid, streams);
        }
        Ok(())
    }
    fn step(&mut self) -> Result<()> {
        let mut raw = [0u8; 204];
        let mut input = (&mut self.prefix).chain(&mut self.source);
        let mut used = 0;
        while used < self.layout.stride {
            match input.read(&mut raw[used..self.layout.stride]) {
                Ok(0) => break,
                Ok(n) => used += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_error(e)),
            }
        }
        if used < self.layout.stride {
            if used != 0 {
                if self.policy == ErrorPolicy::Strict {
                    return Err(bad("truncated transport packet at EOF"));
                }
                self.health.dropped_bytes = self.health.dropped_bytes.saturating_add(used as u64);
                self.health.record(HealthEvent {
                    track: TrackId(0),
                    pts: Timestamp::NONE,
                    byte_offset: Some(self.pos),
                    kind: HealthIssue::TruncatedPacket,
                    detail: "truncated transport packet at EOF",
                });
            }
            if !self.pat.complete || self.sections.values().any(psi::Sections::unfinished) {
                return Err(bad("incomplete PAT/PMT section at EOF"));
            }
            for (a, t) in self.tracks.iter_mut().zip(&mut self.header.tracks) {
                if a.finish(t, &mut self.queue, self.policy)? {
                    self.health.record(HealthEvent {
                        track: t.id,
                        pts: Timestamp::NONE,
                        byte_offset: Some(self.pos),
                        kind: HealthIssue::TruncatedPacket,
                        detail: "incomplete final transport PES",
                    });
                }
            }
            self.eof = true;
            return Ok(());
        }
        let pos = if self.report {
            // avio_tell after reading 188 bytes minus the physical packet stride.
            self.pos
                .saturating_sub((self.layout.stride - self.layout.prefix - 188) as u64)
        } else {
            self.pos
        };
        self.pos += self.layout.stride as u64;
        let data = &raw[self.layout.prefix..self.layout.prefix + 188];
        let p = TsPacket::try_new(data).ok_or_else(|| bad("lost TS packet sync"))?;
        let pid = u16::from(p.pid());
        if !self.sections.contains_key(&pid) && !self.indices.contains_key(&pid) {
            return Ok(());
        }
        let adaptation = (data[3] >> 4) & 3;
        if adaptation == 0
            || (adaptation == 2 && data[4] != 183)
            || (adaptation == 3 && data[4] > 182)
        {
            return Err(bad("invalid adaptation field control or length"));
        }
        if p.transport_error_indicator() || p.transport_scrambling_control().is_scrambled() {
            return Err(bad("damaged or scrambled TS packet"));
        }
        if p.adaptation_control().has_payload()
            && self
                .previous
                .get(&pid)
                .is_some_and(|last| last.as_slice() == data)
        {
            return Ok(());
        }
        if p.adaptation_field()
            .is_some_and(|a| a.discontinuity_indicator())
        {
            self.previous.remove(&pid);
            if let Some(&i) = self.indices.get(&pid) {
                self.tracks[i].discontinuity(&mut self.header.tracks[i], &mut self.queue)?;
            }
            if let Some(s) = self.sections.get_mut(&pid) {
                s.reset();
            }
        }
        if !p.adaptation_control().has_payload() {
            return Ok(());
        }
        let payload = p
            .payload()
            .ok_or_else(|| bad("invalid adaptation field or missing payload"))?;
        if let Some(previous) = self.previous.get(&pid) {
            let cc = p.continuity_counter().count();
            let last = previous[3] & 15;
            if cc != (last + 1) & 15 {
                return Err(bad(format!("continuity error on PID {pid}")));
            }
        }
        self.previous.insert(pid, data.try_into().unwrap());
        let start = p.payload_unit_start_indicator();
        if let Some(s) = self.sections.get_mut(&pid) {
            for b in s.push(start, payload)? {
                self.table(pid, &b)?;
            }
        } else if let Some(&i) = self.indices.get(&pid) {
            self.tracks[i].push(
                start,
                payload,
                pos,
                &mut self.header.tracks[i],
                &mut self.queue,
            )?;
        }
        Ok(())
    }
}
impl Demuxer for Reader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn reported_codec_name(&self, id: TrackId) -> Option<&'static str> {
        let pid = u16::try_from(id.0).ok()?;
        self.tracks[*self.indices.get(&pid)?].report_codec()
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        self.unread = false;
        loop {
            if let Some(mut p) = self.queue.pop_front() {
                if let Some(target) = self.seek_targets.get(&p.track_id.0)
                    && let Some(a) = self.header.track(p.track_id).and_then(|t| t.params.audio())
                    && let Some(pts) = p.pts.get()
                {
                    let sample_tb = Rational::new(1, a.sample_rate as i32);
                    let at = target
                        .timestamp
                        .rescale(target.time_base, sample_tb, Rounding::NearInf)
                        .raw();
                    let start = rescale_q(pts, CLOCK, sample_tb);
                    let skip = at.saturating_sub(start).clamp(0, i64::from(a.frame_size)) as u32;
                    if skip == a.frame_size && skip > 0 {
                        p.flags |= PacketFlags::DISCARD;
                    } else {
                        self.seek_targets.remove(&p.track_id.0);
                        if skip > 0 {
                            p.side_data.push(SideData::SampleTrim {
                                skip_start: skip,
                                skip_end: 0,
                            });
                        }
                    }
                }
                return Ok(RecvStatus::Ready(p));
            }
            if self.eof {
                return Ok(RecvStatus::Eof);
            }
            self.step()?;
        }
    }
    fn indexed_decode_seek(&self) -> bool {
        self.source.is_seekable() || self.unread
    }

    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        self.seek_transport(movie_us)
    }

    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.source.is_seekable() {
            return Err(Error::not_seekable("mpegts", "forward-only input"));
        }
        if target.timestamp.is_none()
            || !target.time_base.is_valid()
            || target
                .track
                .is_some_and(|id| self.header.track(id).is_none())
        {
            return Err(bad("invalid transport seek target"));
        }
        if self
            .header
            .tracks
            .iter()
            .any(|t| t.params.video().is_some() && target.track.is_none_or(|id| id == t.id))
        {
            return Err(unsupported("video random access in MPEG-TS"));
        }
        // Decode from the start to rebuild codec overlap and implicit SBR, then
        // trim the actual decoded samples. Streaming reads need no seek index.
        self.reset_transport(0, None)?;
        self.seek_targets = self
            .header
            .tracks
            .iter()
            .filter(|t| t.params.audio().is_some() && target.track.is_none_or(|id| id == t.id))
            .map(|t| (t.id.0, target))
            .collect();
        Ok(())
    }
}
