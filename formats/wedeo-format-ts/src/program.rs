//! Incremental MPEG system/program stream demuxing. Pack framing follows
//! ISO/IEC 11172-1 and 13818-1; the elementary framers are shared with TS.
mod seek;
use super::{CLOCK, pes::PesStream, psi::Stream};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use wedeo_core::*;

fn bad(why: &'static str) -> Error {
    Error::invalid_data("mpeg/ps", why)
}
fn ioe(e: std::io::Error) -> Error {
    Error::io("mpeg/ps", &e)
}
/// FFmpeg's unparsed MPEG-1 video duration probe falls back to its field-rate
/// clock. Parsed access units still span complete pictures.
pub fn probe_rate(track: &TrackDescriptor) -> Option<Rational> {
    let rate = track.params.video()?.avg_frame_rate;
    if rate.num <= 0 || rate.den <= 0 {
        return None;
    }
    Some(if track.codec_id == CodecId::Mpeg1video {
        rate * Rational::new(2, 1)
    } else {
        rate
    })
}
fn dvd_navigation(data: &[u8]) -> bool {
    let time = match (data.len(), data.first()) {
        (980, Some(0)) => {
            let start = u32::from_be_bytes(data[13..17].try_into().unwrap());
            let end = u32::from_be_bytes(data[17..21].try_into().unwrap());
            if end < start {
                return false;
            }
            &data[25..28]
        }
        (1018, Some(1)) => &data[29..32],
        _ => return false,
    };
    time.iter()
        .zip([23, 59, 59])
        .all(|(&b, max)| b & 15 < 10 && 10 * (b >> 4) + (b & 15) <= max)
}
pub struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "mpeg",
            long_name: "MPEG system / program stream",
            extensions: &["mpg", "mpeg", "vob", "vcd"],
            mime_types: &["video/mpeg"],
        }
    }
    fn probe(&self, data: &[u8], _: Option<&str>) -> u8 {
        if crate::Layout::detect(data).is_some() {
            return 0;
        }
        for (offset, start) in data.windows(4).take(512).enumerate() {
            if start != [0, 0, 1, 0xba] {
                continue;
            }
            let pack = &data[offset + 4..];
            // A length field in an ISO movie can itself read 00 00 01 ba.
            // Require the complete system clock markers and another system code
            // at the indicated boundary, including any MPEG-2 stuffing.
            let len = if pack.len() >= 10
                && pack[0] & 0xc4 == 0x44
                && pack[2] & 4 != 0
                && pack[4] & 4 != 0
                && pack[5] & 1 != 0
                && pack[8] & 3 == 3
            {
                10 + usize::from(pack[9] & 7)
            } else if pack.len() >= 8
                && pack[0] & 0xf1 == 0x21
                && pack[2] & 1 != 0
                && pack[4] & 1 != 0
                && pack[5] & 0x80 != 0
                && pack[7] & 1 != 0
            {
                8
            } else {
                continue;
            };
            if let Some(next) = pack.get(len..len + 4)
                && next[..3] == [0, 0, 1]
                && next[3] >= 0xb9
            {
                return if offset == 0 { 100 } else { 65 };
            }
        }
        0
    }
    fn open(&self, src: Box<dyn ByteSource>, p: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::open(src, p, false)?))
    }
    fn open_for_decode_seek(
        &self,
        src: Box<dyn ByteSource>,
        p: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        let mut r = Reader::open(src, p, false)?;
        r.seek_decode = true;
        Ok(Box::new(r))
    }
    fn open_for_probe(&self, src: Box<dyn ByteSource>, p: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::open(src, p, true)?))
    }
}

fn timestamp(b: &[u8], kind: u8) -> Result<u64> {
    let b = b.get(..5).ok_or_else(|| bad("truncated PES timestamp"))?;
    if b[0] >> 4 != kind || b[0] & 1 == 0 || b[2] & 1 == 0 || b[4] & 1 == 0 {
        return Err(bad("invalid PES timestamp markers"));
    }
    Ok((u64::from(b[0] & 14) << 29)
        | (u64::from(b[1]) << 22)
        | (u64::from(b[2] & 254) << 14)
        | (u64::from(b[3]) << 7)
        | u64::from(b[4] >> 1))
}
struct Payload<'a> {
    bytes: &'a [u8],
    pts: Option<u64>,
    dts: Option<u64>,
}
fn unpack(b: &[u8]) -> Result<Payload<'_>> {
    let mut i = 0;
    let first = *b.first().ok_or_else(|| bad("missing PES header"))?;
    let (pts, dts) = if first & 0xc0 == 0x80 {
        let h = b.get(..3).ok_or_else(|| bad("short MPEG-2 PES header"))?;
        i = 3 + usize::from(h[2]);
        let fields = b
            .get(3..i)
            .ok_or_else(|| bad("short optional PES fields"))?;
        match h[1] >> 6 {
            0 => (None, None),
            2 => {
                let t = timestamp(fields, 2)?;
                (Some(t), Some(t))
            }
            3 => (
                Some(timestamp(fields, 3)?),
                Some(timestamp(fields.get(5..).unwrap_or_default(), 1)?),
            ),
            _ => return Err(bad("DTS without PTS")),
        }
    } else {
        while b.get(i) == Some(&0xff) {
            i += 1;
        }
        if b.get(i).is_some_and(|x| x & 0xc0 == 0x40) {
            i += 2;
        }
        let h = b
            .get(i..)
            .filter(|h| !h.is_empty())
            .ok_or_else(|| bad("short MPEG-1 PES header"))?;
        match h[0] >> 4 {
            2 => {
                let t = timestamp(h, 2)?;
                i += 5;
                (Some(t), Some(t))
            }
            3 => {
                let pts = timestamp(h, 3)?;
                let dts = timestamp(&h[5..], 1)?;
                i += 10;
                (Some(pts), Some(dts))
            }
            _ if h[0] == 0x0f => {
                i += 1;
                (None, None)
            }
            _ => return Err(bad("invalid MPEG-1 PES header")),
        }
    };
    Ok(Payload {
        bytes: &b[i..],
        pts,
        dts,
    })
}

struct Reader {
    src: BufByteSource,
    policy: ErrorPolicy,
    report: bool,
    reordered: bool,
    seek_decode: bool,
    header: ContainerHeader,
    health: StreamHealth,
    tracks: Vec<Option<PesStream>>,
    indices: BTreeMap<u16, usize>,
    direct_clocks: BTreeMap<u16, (Timestamp, Timestamp)>,
    declared: BTreeSet<u8>,
    mapping: BTreeMap<u8, u8>,
    packets: VecDeque<Packet>,
    eof: bool,
    sealed: bool,
}
impl Reader {
    fn open(src: Box<dyn ByteSource>, policy: ErrorPolicy, report: bool) -> Result<Self> {
        let mut r = Self {
            src: BufByteSource::new(src),
            policy,
            report,
            reordered: false,
            seek_decode: false,
            header: ContainerHeader::new("mpeg"),
            health: StreamHealth::new(),
            tracks: Vec::new(),
            indices: BTreeMap::new(),
            direct_clocks: BTreeMap::new(),
            declared: BTreeSet::new(),
            mapping: BTreeMap::new(),
            packets: VecDeque::new(),
            eof: false,
            sealed: false,
        };
        r.discover()?;
        if r.src.is_seekable() {
            r.estimate_duration()?;
        }
        Ok(r)
    }
    fn discover(&mut self) -> Result<()> {
        while !self.eof {
            let ready = !self.tracks.is_empty()
                && self.header.tracks.iter().all(|t| match &t.params {
                    StreamParams::Video(v) => v.width > 0 && v.height > 0,
                    StreamParams::Audio(a) => a.sample_rate > 0 && a.channel_layout.nb_channels > 0,
                    StreamParams::Data(_) => true,
                    _ => false,
                });
            let announced = !self.declared.is_empty()
                && self.declared.iter().all(|id| match *id {
                    0xb8 => self
                        .header
                        .tracks
                        .iter()
                        .any(|t| t.params.audio().is_some()),
                    0xb9 => self
                        .header
                        .tracks
                        .iter()
                        .any(|t| t.params.video().is_some()),
                    0xbd => {
                        self.indices.keys().any(|&k| k < 256) || self.indices.contains_key(&0x1bd)
                    }
                    _ => self.indices.contains_key(&(0x100 | u16::from(*id))),
                });
            // Without an informative system header, allow ordinary probe depth
            // to discover interleaved streams rather than closing after the first PES.
            if ready && (announced || self.src.tell() >= 5_000_000) {
                break;
            }
            if self.src.tell() >= 8 * 1024 * 1024 {
                return Err(bad(
                    "discovery exceeds 8 MiB before track parameters are available",
                ));
            }
            self.step()?;
        }
        if self
            .header
            .tracks
            .iter()
            .all(|t| t.params.media_type() == MediaType::Data)
        {
            return Err(bad("no supported PES tracks"));
        }
        self.header.update_start_from_tracks();
        self.sealed = true;
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        for (t, d) in self.tracks.iter_mut().zip(&mut self.header.tracks) {
            if let Some(t) = t
                && t.finish(d, &mut self.packets, self.policy)?
            {
                self.health.record(HealthEvent {
                    track: d.id,
                    pts: Timestamp::NONE,
                    byte_offset: Some(self.src.tell()),
                    kind: HealthIssue::TruncatedPacket,
                    detail: "incomplete final program-stream unit",
                });
            }
        }
        self.eof = true;
        Ok(())
    }
    fn payload(&mut self, n: usize) -> Result<Vec<u8>> {
        if n > 0 {
            let mut data = vec![0; n];
            self.src.read_exact_bytes(&mut data).map_err(ioe)?;
            return Ok(data);
        }
        let mut data = Vec::new();
        loop {
            let b = self.src.peek_prefix(2048).map_err(ioe)?;
            let boundary = b
                .windows(4)
                .position(|p| p[..3] == [0, 0, 1] && p[3] >= 0xb9);
            let take =
                boundary.unwrap_or_else(|| if b.len() < 2048 { b.len() } else { b.len() - 3 });
            let stop = boundary.is_some() || b.len() < 2048;
            data.extend_from_slice(&b[..take]);
            self.src.skip(take as u64).map_err(ioe)?;
            if stop {
                break;
            }
            if data.len() > 32 * 1024 * 1024 {
                return Err(bad("unbounded PES exceeds 32 MiB"));
            }
        }
        Ok(data)
    }
    fn system_header(&mut self, b: &[u8]) -> Result<()> {
        let entries = b.get(6..).ok_or_else(|| bad("short system header"))?;
        for e in entries.as_chunks::<3>().0 {
            if matches!(e[0], 0xb8 | 0xb9 | 0xbd | 0xbf) || (0xc0..=0xef).contains(&e[0]) {
                self.declared.insert(e[0]);
            }
        }
        Ok(())
    }
    fn program_map(&mut self, b: &[u8]) -> Result<()> {
        if b.len() < 10 {
            return Err(bad("short program stream map"));
        }
        if b[0] & 0x80 == 0 {
            return Ok(());
        }
        let i = 4 + usize::from(u16::from_be_bytes([b[2], b[3]]));
        let size = b
            .get(i..i + 2)
            .ok_or_else(|| bad("invalid program descriptors"))?;
        let size = usize::from(u16::from_be_bytes([size[0], size[1]]));
        let mut entries = b
            .get(i + 2..i + 2 + size)
            .ok_or_else(|| bad("short elementary stream map"))?;
        while !entries.is_empty() {
            let h = entries.get(..4).ok_or_else(|| bad("truncated map entry"))?;
            self.mapping.insert(h[1], h[0]);
            self.declared.insert(h[1]);
            entries = entries
                .get(4 + usize::from(u16::from_be_bytes([h[2], h[3]]))..)
                .ok_or_else(|| bad("invalid elementary stream descriptors"))?;
        }
        Ok(())
    }
    fn skip_declared(&mut self, mut bytes: usize) -> Result<()> {
        while bytes != 0 {
            let chunk = bytes.min(4096);
            if self.src.peek_prefix(chunk).map_err(ioe)?.len() < chunk {
                return Err(bad("truncated declared payload"));
            }
            self.src.skip(chunk as u64).map_err(ioe)?;
            bytes -= chunk;
        }
        Ok(())
    }
    fn step(&mut self) -> Result<()> {
        let pos = self.src.tell();
        let start = self.src.peek_prefix(4).map_err(ioe)?;
        if start.is_empty() {
            return self.finish();
        }
        if start.len() != 4 {
            return Err(bad("truncated system start code"));
        }
        if start[..3] != [0, 0, 1] {
            self.src.skip(1).map_err(ioe)?;
            return Ok(());
        }
        let id = start[3];
        self.src.skip(4).map_err(ioe)?;
        match id {
            0xb9 => return self.finish(),
            0xba => {
                let first = self.src.read_u8().map_err(ioe)?;
                if first & 0xc4 == 0x44 {
                    let mut tail = [0; 9];
                    self.src.read_exact_bytes(&mut tail).map_err(ioe)?;
                    self.skip_declared(usize::from(tail[8] & 7))?;
                } else if first & 0xf1 == 0x21 {
                    self.skip_declared(7)?
                } else {
                    return Err(bad("invalid pack header"));
                }
                return Ok(());
            }
            0xbb..=0xff => {}
            _ => return Err(bad("unexpected elementary start code at pack boundary")),
        }
        let len = usize::from(self.src.read_u16be().map_err(ioe)?);
        if !matches!(id, 0xbb | 0xbc | 0xbd | 0xbf | 0xc0..=0xef) {
            self.skip_declared(len)?;
            return Ok(());
        }
        if len == 0 && !(0xe0..=0xef).contains(&id) {
            return Err(bad("zero packet length outside video PES"));
        }
        let data = self.payload(len)?;
        if id == 0xbf {
            if dvd_navigation(&data) {
                let id = TrackId(0x1bf);
                let desc = TrackDescriptor::new(
                    id,
                    CodecId::DvdNav,
                    CLOCK,
                    StreamParams::Data(DataStreamParams {
                        schema_tag: "DVD navigation".into(),
                        extradata: Vec::new(),
                    }),
                );
                self.direct_packet(desc, &data, pos, None, None, 0)?;
            }
            return Ok(());
        }
        if id == 0xbb {
            return self.system_header(&data);
        }
        if id == 0xbc {
            return self.program_map(&data);
        }
        let payload = unpack(&data)?;
        if (0xe0..=0xef).contains(&id) && payload.pts.zip(payload.dts).is_some_and(|(p, d)| p != d)
        {
            self.reordered = true;
        }
        let (mut pid, mut bytes) = (0x100 | u16::from(id), payload.bytes);
        if bytes.is_empty() {
            return Ok(());
        }
        let kind = if id == 0xbd && !self.mapping.contains_key(&id) {
            let sub = bytes[0];
            pid = u16::from(sub);
            bytes = bytes
                .get(4..)
                .ok_or_else(|| bad("short DVD substream header"))?;
            if (0xa0..=0xaf).contains(&sub) {
                if !self.indices.contains_key(&pid) && bytes.get(2) != Some(&0x80) {
                    return Err(Error::unsupported(
                        "mpeg/ps",
                        "DVD-Audio LPCM or MLP private substream",
                    ));
                }
                let h = wedeo_syntax::dvd_pcm::Header::parse(bytes)?;
                let frames = h.report_frames(bytes.len() - 3);
                let duration = rescale_q_rnd(
                    frames as i64,
                    Rational::new(1, h.rate as i32),
                    CLOCK,
                    Rounding::Down,
                    false,
                );
                let desc = TrackDescriptor::new(
                    TrackId(u32::from(pid)),
                    CodecId::PcmDvd,
                    CLOCK,
                    StreamParams::Audio(h.params()),
                );
                return self.direct_packet(desc, bytes, pos, payload.pts, payload.dts, duration);
            }
            if !(0x80..=0x87).contains(&sub) {
                return Err(Error::unsupported(
                    "mpeg/ps",
                    format!("private substream 0x{sub:02x}"),
                ));
            }
            0x81
        } else {
            self.mapping
                .get(&id)
                .copied()
                .unwrap_or(if id >= 0xe0 { 2 } else { 3 })
        };
        let i = if let Some(&i) = self.indices.get(&pid) {
            i
        } else {
            if self.sealed {
                return Err(bad("new track after program discovery"));
            }
            let i = self.tracks.len();
            let (t, mut desc) = PesStream::new(
                Stream {
                    pid,
                    kind,
                    codec_kind: kind,
                    language: None,
                },
                self.report,
            )?;
            desc.codec_tag = 0;
            self.header.tracks.push(desc);
            self.tracks.push(Some(t));
            self.indices.insert(pid, i);
            i
        };
        self.tracks[i]
            .as_mut()
            .ok_or_else(|| bad("PES changed stream kind"))?
            .program_payload(
                bytes,
                pos,
                payload.pts,
                payload.dts,
                &mut self.header.tracks[i],
                &mut self.packets,
            )
    }
    fn direct_packet(
        &mut self,
        mut desc: TrackDescriptor,
        bytes: &[u8],
        pos: u64,
        pts: Option<u64>,
        dts: Option<u64>,
        duration: i64,
    ) -> Result<()> {
        let pid = desc.id.0 as u16;
        let i = if let Some(&i) = self.indices.get(&pid) {
            i
        } else {
            if self.sealed {
                return Err(bad("new track after program discovery"));
            }
            let i = self.tracks.len();
            desc.start_time =
                Timestamp::from_option(pts.map(|v| super::pes::unwrap_clock(v, None)));
            self.header.tracks.push(desc);
            self.tracks.push(None);
            self.indices.insert(pid, i);
            i
        };
        let track = &self.header.tracks[i];
        let clocks = self
            .direct_clocks
            .entry(pid)
            .or_insert((Timestamp::NONE, Timestamp::NONE));
        let mut p = Packet::new(Buffer::from_slice(bytes), track.id, CLOCK);
        p.pos = Some(pos);
        p.duration = duration;
        p.flags.insert(PacketFlags::KEY);
        p.pts = pts.map_or(clocks.0, |v| {
            Timestamp::new(super::pes::unwrap_clock(v, clocks.0.get()))
        });
        p.dts = dts.map_or(clocks.1, |v| {
            Timestamp::new(super::pes::unwrap_clock(v, clocks.1.get()))
        });
        *clocks = (
            p.pts.checked_add(duration).unwrap_or(Timestamp::NONE),
            p.dts.checked_add(duration).unwrap_or(Timestamp::NONE),
        );
        self.packets.push_back(p);
        Ok(())
    }
    // As in FFmpeg's estimate_timings_from_pts, inspect timestamps of raw PES
    // packets near the end. Preserve the live parser cursor and pending access units.
    fn estimate_duration(&mut self) -> Result<()> {
        let Some(size) = self.src.size_hint() else {
            return Ok(());
        };
        let saved = self.src.tell();
        let mut window = 250_000u64;
        let mut ends = BTreeMap::<u16, i64>::new();
        loop {
            let first = size.saturating_sub(window);
            self.src.seek_abs(first).map_err(ioe)?;
            let mut tail = vec![0; (size - first) as usize];
            self.src.read_exact_bytes(&mut tail).map_err(ioe)?;
            let mut i = 0usize;
            while i + 6 <= tail.len() {
                if tail[i..i + 3] != [0, 0, 1] {
                    i += 1;
                    continue;
                }
                let id = tail[i + 3];
                if !(matches!(id, 0xbd | 0xc0..=0xef)) {
                    i += 4;
                    continue;
                }
                let n = usize::from(u16::from_be_bytes([tail[i + 4], tail[i + 5]]));
                let Some(b) = tail.get(i + 6..i + 6 + n) else {
                    i += 4;
                    continue;
                };
                let Ok(payload) = unpack(b) else {
                    i += 4;
                    continue;
                };
                i += 6 + n;
                let Some(raw) = payload.pts else { continue };
                let pid = if id == 0xbd && !self.mapping.contains_key(&id) {
                    let Some(sub) = payload.bytes.first() else {
                        continue;
                    };
                    u16::from(*sub)
                } else {
                    0x100 | u16::from(id)
                };
                let Some(&idx) = self.indices.get(&pid) else {
                    continue;
                };
                let t = &self.header.tracks[idx];
                let delta = match &t.params {
                    StreamParams::Video(_) => probe_rate(t)
                        .map_or(0, |r| rescale(i64::from(r.den), 90_000, i64::from(r.num))),
                    StreamParams::Audio(a) if a.sample_rate > 0 => {
                        let frames = if t.codec_id == CodecId::PcmDvd {
                            payload
                                .bytes
                                .get(4..)
                                .and_then(|w| {
                                    wedeo_syntax::dvd_pcm::Header::parse(w)
                                        .ok()
                                        .map(|h| h.report_frames(w.len() - 3))
                                })
                                .unwrap_or(0) as i64
                        } else {
                            i64::from(a.frame_size)
                        };
                        rescale_q_rnd(
                            frames,
                            Rational::new(1, a.sample_rate as i32),
                            CLOCK,
                            Rounding::Down,
                            false,
                        )
                    }
                    _ => 0,
                };
                let end = super::pes::unwrap_clock(raw, t.start_time.get()).saturating_add(delta);
                ends.entry(pid)
                    .and_modify(|old| *old = (*old).max(end))
                    .or_insert(end);
            }
            if first == 0
                || window >= 4_000_000
                || self.header.tracks.iter().all(|t| {
                    t.params.media_type() == MediaType::Data || ends.contains_key(&(t.id.0 as u16))
                })
            {
                break;
            }
            window *= 2;
        }
        self.src.seek_abs(saved).map_err(ioe)?;
        let mut last = None;
        for t in &mut self.header.tracks {
            if let Some((&end, start)) = ends.get(&(t.id.0 as u16)).zip(t.start_time.get()) {
                t.duration = end.saturating_sub(start).max(0);
                last = Some(last.map_or(end, |e: i64| e.max(end)));
            }
        }
        if let (Some(end), Some(start)) = (last, self.header.start_time.get()) {
            let end = rescale_q(end, CLOCK, self.header.time_base);
            self.header.duration = Some(end.saturating_sub(start).max(0));
            for t in &mut self.header.tracks {
                if t.codec_id == CodecId::DvdNav && t.start_time.is_none() {
                    t.start_time = Timestamp::new(rescale_q(start, self.header.time_base, CLOCK));
                    t.duration = rescale_q(
                        end.saturating_sub(start).max(0),
                        self.header.time_base,
                        CLOCK,
                    );
                }
            }
        }
        Ok(())
    }
    fn restart(&mut self) -> Result<()> {
        let previous = self.header.clone();
        self.src.seek_abs(0).map_err(ioe)?;
        self.tracks.clear();
        self.indices.clear();
        self.direct_clocks.clear();
        self.declared.clear();
        self.mapping.clear();
        self.packets.clear();
        self.eof = false;
        self.sealed = false;
        self.header = ContainerHeader::new("mpeg");
        self.health = StreamHealth::new();
        self.discover()?;
        self.header.duration = previous.duration;
        for t in &mut self.header.tracks {
            if let Some(old) = previous.tracks.iter().find(|o| o.id == t.id) {
                t.duration = old.duration;
                t.start_time = old.start_time;
            }
        }
        Ok(())
    }
}
impl Demuxer for Reader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        loop {
            if let Some(p) = self.packets.pop_front() {
                return Ok(RecvStatus::Ready(p));
            }
            if self.eof {
                return Ok(RecvStatus::Eof);
            }
            self.step()?;
        }
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.src.is_seekable() {
            return Err(Error::not_seekable("mpeg/ps", "forward-only input"));
        }
        let id = target
            .track
            .or_else(|| {
                self.header
                    .seek_reference_track()
                    .map(|i| self.header.tracks[i].id)
            })
            .ok_or_else(|| bad("missing reference track"))?;
        if !self.indices.contains_key(&(id.0 as u16)) {
            return Err(bad("unknown seek reference track"));
        }
        let wanted = rescale_q(target.timestamp.raw(), target.time_base, CLOCK);
        self.restart()?;
        let mut index = 0;
        let mut chosen = None;
        while let RecvStatus::Ready(p) = self.read_packet()? {
            if p.track_id == id
                && p.flags.contains(PacketFlags::KEY)
                && let Some(pts) = p.pts.get()
            {
                if pts >= wanted {
                    if !target.backward || pts == wanted || chosen.is_none() {
                        chosen = Some(index);
                    }
                    break;
                }
                if target.backward {
                    chosen = Some(index);
                }
            }
            index += 1;
        }
        let start = chosen.unwrap_or(index);
        self.restart()?;
        for _ in 0..start {
            if matches!(self.read_packet()?, RecvStatus::Eof) {
                break;
            }
        }
        Ok(())
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        self.position_at_pes(movie_us)
    }
    fn indexed_decode_seek(&self) -> bool {
        self.src.is_seekable()
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
