//! The indexed reader uses OxideAV's AVI 1.0/OpenDML index. A pipe shares the
//! same RIFF stream-header parser and emits movi chunks without seeking to EOF.
use ox::Demuxer as _;
use oxideav_avi::demuxer::{AviDemuxer, open_avi_lenient};
use oxideav_core as ox;
use std::collections::VecDeque;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use wedeo_core::*;

mod avc_clock;
mod header;
#[cfg(feature = "hevc")]
mod hevc_clock;
pub mod muxer;
mod picture_clock;
mod pipe;
use header::{Tags, streams};
use pipe::Pipe;

fn bad(s: impl ToString) -> Error {
    Error::invalid_data("avi", s.to_string())
}
fn ioerr(e: io::Error) -> Error {
    Error::io("avi", &e)
}
pub fn signature(b: &[u8]) -> bool {
    b.starts_with(b"RIFF") && b.get(8..12) == Some(b"AVI ")
}
pub fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(Factory));
    reg.register_muxer(Arc::new(muxer::Factory));
}
struct Factory;
/// Check outer segment sizes without reading their payloads. An interrupted
/// OpenDML capture can have a complete primary RIFF and a partial AVIX tail.
fn validate_segments(reader: &mut BufByteSource) -> Result<()> {
    let size = reader.size_hint();
    let mut offset = 0;
    loop {
        let bytes = reader.peek_prefix(12).map_err(ioerr)?;
        if offset == 0 && !signature(bytes) {
            return Err(bad("invalid RIFF AVI header"));
        }
        if bytes.len() < 12 || &bytes[..4] != b"RIFF" {
            break;
        }
        let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if len == 0 || len == u32::MAX {
            break;
        }
        if len < 4 {
            return Err(bad("invalid AVI segment length"));
        }
        let end = offset + 8 + u64::from(len);
        if size.is_some_and(|s| end > s) {
            return Err(bad("truncated RIFF AVI"));
        }
        offset = end + u64::from(len & 1);
        if size.is_none_or(|s| offset >= s) {
            break;
        }
        reader.seek_abs(offset).map_err(ioerr)?;
    }
    reader.seek_abs(0).map_err(ioerr)?;
    Ok(())
}
struct IndexedIo {
    reader: BufByteSource,
    pos: Arc<AtomicU64>,
}
impl Read for IndexedIo {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(buf)?;
        self.pos.store(self.reader.tell(), Ordering::Relaxed);
        Ok(n)
    }
}
impl Seek for IndexedIo {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let n = ByteSource::seek(&mut self.reader, pos)?;
        self.pos.store(n, Ordering::Relaxed);
        Ok(n)
    }
    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.reader.tell())
    }
}

struct Stream {
    sample_size: u32,
    seek_anchor: Option<(u64, i64)>,
    bias: i64,
    next: i64,
    reorder: bool,
}
enum Input {
    File(Box<AviDemuxer>, Arc<AtomicU64>),
    Pipe(Pipe),
}
struct Movie {
    picture_clocks: std::collections::BTreeMap<TrackId, picture_clock::Clock>,
    presented: VecDeque<Packet>,
    packet_report: bool,
    pending: VecDeque<Packet>,
    input: Input,
    header: ContainerHeader,
    streams: Vec<Stream>,
    health: StreamHealth,
}
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "avi",
            long_name: "Audio Video Interleave",
            extensions: &["avi"],
            mime_types: &["video/x-msvideo"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if signature(b) { 100 } else { 0 }
    }
    fn open(&self, source: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Movie::open(source, false)?))
    }
    fn open_for_probe(
        &self,
        source: Box<dyn ByteSource>,
        _: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Movie::open(source, true)?))
    }
}
impl Movie {
    fn open(source: Box<dyn ByteSource>, packet_report: bool) -> Result<Movie> {
        let mut reader = BufByteSource::new(source);
        let tags = Tags::default();
        let (input, header, streams) = if reader.is_seekable() {
            validate_segments(&mut reader)?;
            let pos = Arc::new(AtomicU64::new(0));
            let avi = open_avi_lenient(
                Box::new(IndexedIo {
                    reader,
                    pos: pos.clone(),
                }),
                &tags,
            )
            .map_err(bad)?;
            let (h, s) = streams(&avi, tags)?;
            (Input::File(Box::new(avi), pos), h, s)
        } else {
            let (header, pipe) = Pipe::open(reader)?;
            let avi = open_avi_lenient(Box::new(Cursor::new(header)), &tags).map_err(bad)?;
            let (h, s) = streams(&avi, tags)?;
            (Input::Pipe(pipe), h, s)
        };
        let mut movie = Movie {
            picture_clocks: Default::default(),
            presented: VecDeque::new(),
            packet_report,
            input,
            header,
            streams,
            pending: VecDeque::new(),
            health: StreamHealth::new(),
        };
        movie.discover_pictures()?;
        Ok(movie)
    }
}
struct Chunk {
    index: usize,
    data: Vec<u8>,
    pos: u64,
    key: Option<bool>,
    counter: Option<i64>,
}
struct MediaBytes(Vec<u8>);
impl ExternalCpuBuffer for MediaBytes {
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl Movie {
    fn wire_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if let Some(p) = self.pending.pop_front() {
            return Ok(RecvStatus::Ready(p));
        }
        loop {
            let chunk = match &mut self.input {
                Input::File(avi, pos) => match avi.next_packet() {
                    Ok(p) => Chunk {
                        index: p.stream_index as usize,
                        pos: pos
                            .load(Ordering::Relaxed)
                            .saturating_sub((p.data.len() as u64 + 1) & !1),
                        key: Some(p.flags.keyframe),
                        counter: p.dts,
                        data: p.data,
                    },
                    Err(ox::Error::Eof) => return Ok(RecvStatus::Eof),
                    Err(e) => return Err(bad(e)),
                },
                Input::Pipe(pipe) => match pipe.next()? {
                    Some(p) => p,
                    None => return Ok(RecvStatus::Eof),
                },
            };
            let Some(track) = self.header.tracks.get(chunk.index) else {
                continue;
            };
            let state = &mut self.streams[chunk.index];
            let start = track.start_time.get().unwrap_or(0);
            if let Some((offset, anchor)) = state.seek_anchor {
                if chunk.pos < offset {
                    continue;
                }
                if let Some(counter) = chunk.counter {
                    state.bias = anchor - counter;
                }
                state.seek_anchor = None;
            }
            let dts = chunk.counter.map_or(state.next, |c| start + c + state.bias);
            let span = if state.sample_size != 0 {
                i64::try_from(chunk.data.len().div_ceil(state.sample_size as usize)).map_err(bad)?
            } else {
                1
            };
            state.next = dts
                .checked_add(span)
                .ok_or_else(|| bad("AVI packet clock overflow"))?;
            if chunk.data.is_empty() {
                continue;
            }
            let mut pts = Some(dts);
            let mut key = chunk.key.unwrap_or(true);
            if track.codec_id == CodecId::Mpeg4 {
                let kind = wedeo_syntax::mpeg4::picture_type(&chunk.data);
                if let Some(low) = wedeo_syntax::mpeg4::low_delay(&chunk.data) {
                    state.reorder = !low;
                }
                state.reorder |= kind == Some(2);
                if state.reorder && kind != Some(2) {
                    pts = None;
                }
                if let Some(kind) = kind {
                    key = kind == 0;
                }
            } else if matches!(track.codec_id, CodecId::H264 | CodecId::Hevc) {
                if self.packet_report {
                    pts = None;
                }
                if chunk.key.is_none() {
                    key = wedeo_syntax::inspect_packet(track.codec_id, &chunk.data)
                        .is_ok_and(|r| r.is_key);
                }
            } else if chunk.key.is_none() {
                key = match track.codec_id {
                    CodecId::Vp8 => self.packet_report || chunk.data[0] & 1 == 0,
                    CodecId::Vp9 | CodecId::Hevc => {
                        wedeo_syntax::inspect_packet(track.codec_id, &chunk.data)
                            .map(|r| r.is_key)
                            .unwrap_or(false)
                    }
                    CodecId::Mpeg1video | CodecId::Mpeg2video => {
                        wedeo_syntax::mpeg12::units(&chunk.data)
                            .find(|(_, u)| u.first() == Some(&0))
                            .and_then(|(_, u)| u.get(2))
                            .is_some_and(|v| (v >> 3) & 7 == 1)
                    }
                    _ => key,
                };
            }
            let mut p = Packet::new(
                Buffer::from_external(Box::new(MediaBytes(chunk.data))),
                track.id,
                track.time_base,
            );
            p.pos = Some(chunk.pos);
            p.dts = Timestamp::new(dts);
            p.pts = Timestamp::from_option(pts);
            p.duration = span;
            if key {
                p.flags.insert(PacketFlags::KEY);
            }
            return Ok(RecvStatus::Ready(p));
        }
    }
}
impl Movie {
    fn discover_pictures(&mut self) -> Result<()> {
        let mut waiting = self
            .header
            .tracks
            .iter()
            .filter(|t| {
                matches!(
                    t.codec_id,
                    CodecId::H264
                        | CodecId::Hevc
                        | CodecId::Mpeg4
                        | CodecId::Jpeg2000
                        | CodecId::Prores
                        | CodecId::Vp9
                        | CodecId::Mpeg1video
                        | CodecId::Mpeg2video
                ) || cfg!(feature = "mjpeg") && t.codec_id == CodecId::Mjpeg
                    || t.codec_id == CodecId::Ffv1
                        && t.params.video().is_some_and(|v| v.extradata.is_empty())
            })
            .map(|t| t.id)
            .collect::<Vec<_>>();
        let mut buffered = VecDeque::new();
        let mut bytes = 0;
        while !waiting.is_empty() && buffered.len() < 128 && bytes < 8 * 1024 * 1024 {
            let RecvStatus::Ready(packet) = self.wire_packet()? else {
                break;
            };
            if let Some(i) = waiting.iter().position(|t| *t == packet.track_id) {
                waiting.swap_remove(i);
                let track = &mut self.header.tracks[packet.track_id.0 as usize];
                if let StreamParams::Video(v) = &mut track.params {
                    match track.codec_id {
                        CodecId::H264 => {
                            if v.extradata.is_empty() {
                                for item in wedeo_syntax::h264::iter_annexb_nals(packet.data.data())
                                {
                                    let n = item?;
                                    if matches!(
                                        n.header.nal_unit_type,
                                        wedeo_syntax::h264::NalUnitType::Sps
                                            | wedeo_syntax::h264::NalUnitType::Pps
                                    ) {
                                        v.extradata.extend_from_slice(&[0, 0, 0, 1]);
                                        v.extradata.extend_from_slice(n.raw);
                                    }
                                }
                            }
                            for unit in wedeo_syntax::h264::iter_annexb_nals(&v.extradata)
                                .chain(wedeo_syntax::h264::iter_annexb_nals(packet.data.data()))
                                .flatten()
                            {
                                if unit.header.nal_unit_type == wedeo_syntax::h264::NalUnitType::Sps
                                    && let Ok(s) = wedeo_syntax::h264::Sps::parse_nal(unit.raw)
                                {
                                    v.layout = s.pixel_layout();
                                    v.color = s.vui.color;
                                    if !self.packet_report {
                                        if s.is_8bit_420() && !s.qpprime_y_zero_transform_bypass {
                                            v.width = s.coded_width();
                                            v.height = s.coded_height();
                                            v.crop = s.crop;
                                        } else {
                                            let display = s.to_video_stream_params();
                                            v.width = display.width;
                                            v.height = display.height;
                                            v.crop = display.crop;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                        #[cfg(feature = "hevc")]
                        CodecId::Hevc => {
                            if v.extradata.is_empty() {
                                for unit in wedeo_syntax::hevc::iter_annexb_nals(packet.data.data())
                                {
                                    let n = unit?;
                                    if matches!(n.header.nal_unit_type.code(), 32..=34) {
                                        v.extradata.extend_from_slice(&[0, 0, 0, 1]);
                                        v.extradata.extend_from_slice(n.raw);
                                    }
                                }
                            }
                            if let Some(s) = wedeo_syntax::hevc::annexb_video_params(&v.extradata) {
                                v.width = s.width;
                                v.height = s.height;
                                v.color = s.color;
                                v.layout = s.layout;
                            }
                        }
                        CodecId::Mpeg4 if v.extradata.is_empty() => {
                            let bytes = packet.data.data();
                            if let Some((end, _)) =
                                wedeo_syntax::mpeg12::units(bytes).find(|(_, u)| u[0] == 0xb6)
                                && wedeo_syntax::mpeg12::units(&bytes[..end])
                                    .any(|(_, u)| (0x20..=0x2f).contains(&u[0]))
                            {
                                v.extradata.extend_from_slice(&bytes[..end]);
                            }
                        }
                        CodecId::Jpeg2000 => wedeo_syntax::jpeg2000::refine(v, packet.data.data()),
                        #[cfg(feature = "mjpeg")]
                        CodecId::Mjpeg => wedeo_syntax::mjpeg::refine(v, packet.data.data()),
                        CodecId::Prores => {
                            if let Some((l, c)) = wedeo_syntax::prores::picture_signal(
                                packet.data.data(),
                                track.codec_tag,
                            ) {
                                v.layout = l;
                                v.color = c;
                            }
                        }
                        #[cfg(feature = "ffv1")]
                        CodecId::Ffv1 => {
                            v.layout = wedeo_syntax::ffv1::layout(packet.data.data(), true)?
                        }
                        CodecId::Vp9 => {
                            wedeo_syntax::vp9::refine_video_params(v, packet.data.data())
                        }
                        CodecId::Mpeg1video | CodecId::Mpeg2video => {
                            wedeo_syntax::mpeg12::SequenceSignal::refine(v, packet.data.data())
                        }
                        _ => (),
                    }
                }
            }
            bytes += packet.data.len();
            buffered.push_back(packet);
        }
        self.pending = buffered;
        Ok(())
    }
}
fn index_seek(avi: &mut AviDemuxer, stream: u32, tick: i64) -> Result<i64> {
    if avi.movi_segment_count() > 1 && !avi.std_index_base_offsets(stream).is_empty() {
        avi.seek_to_keyframe_strict_via_std_index(stream, tick)
            .map(|r| r.landed_pts)
            .map_err(bad)
    } else {
        avi.seek_to(stream, tick).map_err(bad)
    }
}

impl Demuxer for Movie {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if !self.packet_report {
            loop {
                if let Some(p) = self.presented.pop_front() {
                    return Ok(RecvStatus::Ready(p));
                }
                match self.wire_packet()? {
                    RecvStatus::Ready(p)
                        if self.header.tracks[p.track_id.0 as usize].codec_id == CodecId::H264
                            || (cfg!(feature = "hevc")
                                && self.header.tracks[p.track_id.0 as usize].codec_id
                                    == CodecId::Hevc) =>
                    {
                        let clock = match self.picture_clocks.entry(p.track_id) {
                            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::btree_map::Entry::Vacant(e) => {
                                let v = self.header.tracks[p.track_id.0 as usize]
                                    .params
                                    .video()
                                    .ok_or_else(|| bad("expected video parameters"))?;
                                e.insert(picture_clock::Clock::new(
                                    self.header.tracks[p.track_id.0 as usize].codec_id,
                                    &v.extradata,
                                )?)
                            }
                        };
                        clock.push(p, &mut self.presented)?;
                    }
                    RecvStatus::Eof => {
                        for clock in self.picture_clocks.values_mut() {
                            clock.drain(&mut self.presented)?;
                        }
                        return Ok(self
                            .presented
                            .pop_front()
                            .map_or(RecvStatus::Eof, RecvStatus::Ready));
                    }
                    status => return Ok(status),
                }
            }
        }
        self.wire_packet()
    }

    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        let Input::File(avi, pos) = &mut self.input else {
            return Err(Error::not_seekable("avi", "forward-only AVI input"));
        };
        let i = target
            .track
            .map(|t| t.0 as usize)
            .or_else(|| self.header.seek_reference_track())
            .ok_or_else(|| bad("no seek track"))?;
        let t = self
            .header
            .tracks
            .get(i)
            .ok_or_else(|| bad("unknown seek track"))?;
        let requested = target
            .timestamp
            .rescale(target.time_base, t.time_base, Rounding::NearInf)
            .get()
            .unwrap_or(0)
            - t.start_time.get().unwrap_or(0);
        let tick = index_seek(avi, i as u32, requested.max(0))?;
        let mut earliest = (pos.load(Ordering::Relaxed), i, tick);
        // AVI audio may be stored before the video keyframe it overlaps.
        // Land at the earliest indexed stream and seed each clock at its own
        // indexed payload. A previous chunk's start is one chunk too early.
        for (j, desc) in self.header.tracks.iter().enumerate() {
            let local = rescale_q(tick, t.time_base, desc.time_base).max(0);
            let landed = index_seek(avi, j as u32, local)?;
            let offset = pos.load(Ordering::Relaxed);
            self.streams[j].seek_anchor = Some((offset + 8, landed));
            self.streams[j].bias = 0;
            if offset < earliest.0 {
                earliest = (offset, j, landed);
            }
        }
        index_seek(avi, earliest.1 as u32, earliest.2)?;
        self.pending.clear();
        self.presented.clear();
        self.picture_clocks.clear();
        Ok(())
    }
    fn indexed_decode_seek(&self) -> bool {
        match &self.input {
            Input::File(avi, _) => self
                .header
                .seek_reference_track()
                .is_some_and(|i| avi.keyframe_indexed_packet_count(i as u32) > 0),
            Input::Pipe(_) => false,
        }
    }
    fn seek_for_packet_copy(&mut self, us: i64) -> Result<bool> {
        if !self.indexed_decode_seek() {
            return Ok(false);
        }
        let preroll = if self.streams.iter().any(|s| s.reorder) {
            3_000_000 / 23
        } else {
            0
        };
        self.seek(SeekTarget {
            track: None,
            timestamp: Timestamp::new(us.saturating_sub(preroll)),
            time_base: TIME_BASE_Q,
            backward: true,
        })?;
        Ok(true)
    }
}
