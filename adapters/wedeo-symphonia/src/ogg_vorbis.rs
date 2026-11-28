//! Page-backed Ogg audio packetization, stream headers, clocks and seek preroll.
mod copy_seek;
mod forward_seek;
use ::ogg::reading::{BasePacketReader, PageParser};
use std::{
    collections::{BTreeMap, VecDeque},
    io::{Read, SeekFrom},
};
use wedeo_core::*;
use wedeo_syntax::vorbis::{Headers, PacketClock};
fn bad(e: impl std::fmt::Display) -> Error {
    Error::invalid_data("ogg/audio", e.to_string())
}
struct SeekIo<'a>(&'a mut BufByteSource);
impl Read for SeekIo<'_> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(b)
    }
}
impl std::io::Seek for SeekIo<'_> {
    fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(p)
    }
}
pub(super) fn open_pages(
    src: Box<dyn ByteSource>,
    policy: ErrorPolicy,
    replacement_pts: Option<i64>,
    seek_window: Option<super::ogg_chain::SeekWindow>,
) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(Reader::new(
        src,
        policy,
        replacement_pts,
        seek_window,
    )?))
}
pub(crate) struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "ogg_vorbis",
            long_name: "Ogg Vorbis, Opus and FLAC",
            extensions: &["ogg", "oga"],
            mime_types: &["audio/ogg"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        // Retain Symphonia’s indexed reader for ordinary single-stream Opus.
        let mut pos = 0;
        let mut seen = false;
        let mut streams = 0;
        while let Some(h) = b.get(pos..).and_then(|p| p.get(..27)) {
            if &h[..5] != b"OggS\0" {
                return 0;
            }
            if h[5] & 2 == 0 {
                let n = usize::from(h[26]);
                let start = pos + 27;
                let only_tags = b.get(start..start + n).is_some_and(|laces| {
                    let body = start + n;
                    let end = body + laces.iter().map(|&v| usize::from(v)).sum::<usize>();
                    let empty_tail = b.get(end..).is_some_and(|tail| {
                        tail.is_empty()
                            || (tail.len() == 27 && &tail[..6] == b"OggS\0\x04" && tail[26] == 0)
                    });
                    b.get(body..body + 8) == Some(b"OpusTags") && empty_tail
                });
                return if seen || streams > 1 || only_tags {
                    100
                } else {
                    0
                };
            }
            let start = pos + 27;
            let Some(laces) = b.get(start..start + usize::from(h[26])) else {
                return 0;
            };
            let body = start + laces.len();
            let len: usize = laces.iter().map(|&x| usize::from(x)).sum();
            streams += 1;
            if b.get(body..body + 5) == Some(super::ogg_flac::MAGIC)
                || b.get(body..body + 7) == Some(b"\x01vorbis")
                || (b.get(body..body + 8) == Some(b"OpusHead") && b.get(body + 18) == Some(&255))
            {
                seen = true;
            } else if b.get(body..body + 8) != Some(b"OpusHead") {
                return 0;
            }
            pos = body + len;
        }
        0
    }
    fn probe_for_report(&self, b: &[u8], ext: Option<&str>) -> u8 {
        // The page reader retains the file position, including with single-stream Opus.
        if b.starts_with(b"OggS\0")
            && b.get(5).is_some_and(|flags| flags & 2 != 0)
            && let Some(&n) = b.get(26)
            && b.get(27 + n as usize..35 + n as usize) == Some(b"OpusHead")
        {
            100
        } else {
            self.probe(b, ext)
        }
    }
    fn open_for_decode_seek(
        &self,
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        super::ogg_chain::open(src, super::ogg_chain::Backend::InputSeek, policy)
    }
    fn open_for_packet_copy_seek(
        &self,
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        super::ogg_chain::open(src, super::ogg_chain::Backend::InputSeek, policy)
    }
    fn open_for_probe(
        &self,
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        super::ogg_chain::open(src, super::ogg_chain::Backend::PacketReport, policy)
    }
    fn open_for_verify(
        &self,
        src: Box<dyn ByteSource>,
        _: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        super::ogg_chain::open(src, super::ogg_chain::Backend::Pages, ErrorPolicy::Strict)
    }
    fn open(&self, src: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        super::ogg_chain::open(src, super::ogg_chain::Backend::Pages, policy)
    }
}
struct Track {
    index: usize,
    ident: Vec<u8>,
    tags: Option<Vec<u8>>,
    clock: Option<PacketClock>,
    next: i64,
    previous_granule: i64,
    first: bool,
    ready: bool,
    opus_remaining: i64,
    flac_headers_left: Option<u16>,
    eos: bool,
    next_sequence: Option<u32>,
}
#[derive(Default)]
struct PartialPacket {
    bytes: usize,
    start: u64,
}
struct Reader {
    src: BufByteSource,
    split: BasePacketReader,
    tracks: BTreeMap<u32, Track>,
    header: ContainerHeader,
    health: StreamHealth,
    pending: VecDeque<Packet>,
    sealed: bool,
    unread: bool,
    seek_window: Option<super::ogg_chain::SeekWindow>,
    partial: BTreeMap<u32, PartialPacket>,
    policy: ErrorPolicy,
    replacement_pts: Option<i64>,
}
impl Reader {
    fn new(
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        replacement_pts: Option<i64>,
        seek_window: Option<super::ogg_chain::SeekWindow>,
    ) -> Result<Self> {
        let mut r = Self {
            src: BufByteSource::new(src),
            split: BasePacketReader::new(),
            tracks: BTreeMap::new(),
            header: ContainerHeader::new("ogg"),
            health: StreamHealth::new(),
            pending: VecDeque::new(),
            sealed: false,
            unread: true,
            seek_window,
            partial: BTreeMap::new(),
            replacement_pts,
            policy,
        };
        r.headers()?;
        r.lengths()?;
        Ok(r)
    }
    fn headers(&mut self) -> Result<()> {
        while self.tracks.is_empty() || self.tracks.values().any(|t| !t.ready) {
            if !self.page()? {
                return Err(bad("incomplete Vorbis headers"));
            }
        }
        self.sealed = true;
        Ok(())
    }
    fn rewind(&mut self) -> Result<()> {
        let header = self.header.clone();
        self.src.seek_abs(0).map_err(bad)?;
        self.split = BasePacketReader::new();
        self.pending.clear();
        self.tracks.clear();
        self.sealed = false;
        self.partial.clear();
        self.header = ContainerHeader::new("ogg");
        self.headers()?;
        self.header = header;
        Ok(())
    }
    fn reset_at_page(&mut self, serial: u32, pts: i64) {
        self.pending.clear();
        self.split.update_after_seek();
        self.partial.clear();
        let t = self.tracks.get_mut(&serial).unwrap();
        t.previous_granule = pts;
        t.next_sequence = None;
        t.eos = false;
        t.next = pts;
        t.first = false;
        t.opus_remaining = 0;
        if let Some(c) = &mut t.clock {
            c.reset();
        }
    }
    fn position_before(&mut self, tick: i64, rate: i64, opus: bool) -> Result<bool> {
        // Bisect by granule on long single-stream files. Discard one whole
        // anchor page to reestablish clock and previous-mode state. EOS alone
        // cannot supply the previous granule needed to determine tail trim.
        let mut anchored = false;
        self.pending.clear();
        if self.tracks.len() == 1 && tick > 2 * rate {
            let serial = *self.tracks.keys().next().unwrap();
            let mut index = ::ogg::reading::PacketReader::new(SeekIo(&mut self.src));
            if index
                .seek_absgp(Some(serial), (tick - 2 * rate) as u64)
                .unwrap_or(false)
            {
                self.reset_at_page(serial, 0);
                if self.page().is_ok() {
                    let t = self.tracks.get_mut(&serial).unwrap();
                    if t.previous_granule > 0 && t.previous_granule < tick - 8192 {
                        t.next = t.previous_granule
                            - if opus {
                                i64::from(u16::from_le_bytes([t.ident[10], t.ident[11]]))
                            } else {
                                0
                            };
                        anchored = true;
                    }
                }
                self.pending.clear();
            }
        }
        if !anchored {
            self.rewind()?;
        }
        Ok(anchored)
    }
    fn lengths(&mut self) -> Result<()> {
        if !self.src.is_seekable() {
            return Ok(());
        }
        let Some(size) = self.src.size_hint() else {
            return Ok(());
        };
        let saved = self.src.tell();
        let n = size.min(2 * super::ogg_chain::MAX_PAGE_BYTES as u64) as usize;
        self.src.seek_abs(size - n as u64).map_err(bad)?;
        let mut tail = vec![0; n];
        self.src.read_exact(&mut tail).map_err(bad)?;
        self.src.seek_abs(saved).map_err(bad)?;
        for (i, magic) in tail.windows(5).enumerate() {
            if magic != b"OggS\0" {
                continue;
            }
            let Some(h) = tail.get(i..i + 27) else {
                continue;
            };
            if h[5] & 4 == 0 {
                continue;
            }
            let id = u32::from_le_bytes(h[14..18].try_into().unwrap());
            let Some(t) = self.tracks.get(&id) else {
                continue;
            };
            if checked_page_size(&tail[i..]).is_some() {
                let desc = &mut self.header.tracks[t.index];
                desc.duration = i64::from_le_bytes(h[6..14].try_into().unwrap()).max(0);
                self.header.duration = Some(self.header.duration.unwrap_or(0).max(rescale_q(
                    desc.duration,
                    desc.time_base,
                    TIME_BASE_Q,
                )));
            }
        }
        Ok(())
    }
    fn page(&mut self) -> Result<bool> {
        let pos = self.src.tell();
        let mut h = [0; 27];
        if self.src.read(&mut h[..1]).map_err(bad)? == 0 {
            if self.policy == ErrorPolicy::Strict
                && self
                    .tracks
                    .iter()
                    .any(|(_, t)| !t.eos && self.header.tracks[t.index].codec_id == CodecId::Flac)
            {
                return Err(bad("incomplete Ogg FLAC logical stream at EOF"));
            }
            return Ok(false);
        }
        self.src.read_exact(&mut h[1..]).map_err(bad)?;
        let serial = u32::from_le_bytes(h[14..18].try_into().unwrap());
        let gp = i64::from_le_bytes(h[6..14].try_into().unwrap());
        let sequence = u32::from_le_bytes(h[18..22].try_into().unwrap());
        if self.policy == ErrorPolicy::Strict
            && let Some(t) = self.tracks.get(&serial)
            && self.header.tracks[t.index].codec_id == CodecId::Flac
            && (t.eos || t.next_sequence.is_some_and(|n| n != sequence))
        {
            return Err(bad("Ogg FLAC page sequence discontinuity"));
        }
        let (mut parser, n) = PageParser::new(h).map_err(bad)?;
        let mut laces = vec![0; n];
        self.src.read_exact(&mut laces).map_err(bad)?;
        let partial = self.partial.entry(serial).or_default();
        if h[5] & 1 == 0 {
            partial.bytes = 0;
        }
        let mut packet_start = if partial.bytes == 0 {
            pos
        } else {
            partial.start
        };
        for &lace in &laces {
            if partial.bytes == 0 {
                partial.start = pos;
            }
            partial.bytes += usize::from(lace);
            if partial.bytes > 16 * 1024 * 1024 {
                return Err(bad("Ogg packet exceeds 16 MiB"));
            }
            if lace < 255 {
                partial.bytes = 0;
            }
        }
        let ends_on_boundary = partial.bytes == 0;
        let mut body = vec![0; parser.parse_segments(laces)];
        self.src.read_exact(&mut body).map_err(bad)?;
        self.split
            .push_page(parser.parse_packet_data(body).map_err(bad)?)
            .map_err(bad)?;
        let mut page_dur = 0i64;
        while let Some(p) = self.split.read_packet() {
            let start_pos = std::mem::replace(&mut packet_start, pos);
            if p.first_in_stream() {
                if self.sealed {
                    return Err(Error::unsupported(
                        "ogg",
                        "chained logical stream after header negotiation",
                    ));
                }
                let flac = if p.data.starts_with(super::ogg_flac::MAGIC) {
                    if !p.last_in_page() || n != 1 || gp != 0 || !ends_on_boundary {
                        return Err(bad("FLAC identification must occupy its own BOS page"));
                    }
                    Some(super::ogg_flac::identification(&p.data)?)
                } else {
                    None
                };
                let (codec, rate, ch, skip) = if let Some((a, _)) = &flac {
                    (
                        CodecId::Flac,
                        a.sample_rate,
                        a.channel_layout.nb_channels as usize,
                        0,
                    )
                } else if p.data.starts_with(b"OpusHead") && p.data.len() >= 19 {
                    (
                        CodecId::Opus,
                        48000,
                        usize::from(p.data[9]),
                        i64::from(u16::from_le_bytes([p.data[10], p.data[11]])),
                    )
                } else if p.data.starts_with(b"\x01vorbis") && p.data.len() == 30 {
                    (
                        CodecId::Vorbis,
                        u32::from_le_bytes(p.data[12..16].try_into().unwrap()),
                        usize::from(p.data[11]),
                        0,
                    )
                } else {
                    return Err(bad("unknown Ogg audio identification"));
                };
                if rate == 0 || rate > i32::MAX as u32 || ch == 0 {
                    return Err(bad("invalid Ogg audio geometry"));
                }
                let layout = if codec == CodecId::Opus && p.data[18] == 255 {
                    ChannelLayout::unspec(ch as u32)
                } else {
                    wedeo_syntax::vorbis::layout(ch as u32)
                };
                let index = self.header.tracks.len();
                let (mut a, flac_headers_left) = flac.unwrap_or_else(|| {
                    (
                        AudioStreamParams::new(rate, SampleFormat::F32, layout),
                        None,
                    )
                });
                if codec == CodecId::Opus {
                    a.extradata = p.data.clone();
                    a.initial_padding = skip as u32;
                }
                self.header.tracks.push(TrackDescriptor::new(
                    TrackId(index as u32),
                    codec,
                    Rational::new(1, rate as i32),
                    StreamParams::Audio(a),
                ));
                self.tracks.insert(
                    serial,
                    Track {
                        index,
                        ident: p.data,
                        tags: None,
                        clock: None,
                        next: -skip,
                        ready: false,
                        opus_remaining: skip,
                        flac_headers_left,
                        eos: false,
                        next_sequence: None,
                        previous_granule: 0,
                        first: true,
                    },
                );
                continue;
            }
            let t = self
                .tracks
                .get_mut(&serial)
                .ok_or_else(|| bad("unknown logical stream"))?;
            let desc = &mut self.header.tracks[t.index];
            if !t.ready && desc.codec_id == CodecId::Flac {
                t.ready = super::ogg_flac::metadata(
                    &p.data,
                    desc,
                    &mut t.flac_headers_left,
                    &mut self.header.attachments,
                )?;
                if gp != 0 && gp != -1 || t.ready && (!p.last_in_page() || !ends_on_boundary) {
                    return Err(bad("invalid Ogg FLAC header page boundary"));
                }

                continue;
            }
            if !t.ready && desc.codec_id == CodecId::Opus {
                let tags = p
                    .data
                    .strip_prefix(b"OpusTags")
                    .ok_or_else(|| bad("missing OpusTags"))?;
                read_comments(tags, &mut desc.metadata)?;
                desc.language = desc.metadata.get("language").map(str::to_owned);
                t.ready = true;
                continue;
            }
            if !t.ready {
                if p.data.starts_with(b"\x03vorbis") {
                    read_comments(&p.data[7..], &mut desc.metadata)?;
                    desc.language = desc.metadata.get("language").map(str::to_owned);
                    for (k, v) in desc.metadata.iter() {
                        if self.header.metadata.get(k).is_none() {
                            self.header.metadata.set(k, v);
                        }
                    }
                    t.tags = Some(p.data);
                    continue;
                }
                let h = Headers {
                    ident: &t.ident,
                    comment: t.tags.as_deref(),
                    setup: &p.data,
                };
                if !p.data.starts_with(b"\x05vorbis") || h.comment.is_none() {
                    return Err(bad("missing Vorbis setup or comment"));
                }
                t.clock = Some(PacketClock::new(&h)?);
                t.ready = true;
                if let StreamParams::Audio(a) = &mut desc.params {
                    a.extradata = h.xiph_config();
                }
                continue;
            }
            let duration = if desc.codec_id == CodecId::Flac {
                i64::from(wedeo_syntax::flac::frame_samples(&p.data)?)
            } else if let Some(clock) = &mut t.clock {
                clock.duration(&p.data)?
            } else {
                opus1::packet::nb_samples(&p.data, opus1::SampleRate::Hz48000).map_err(bad)? as i64
            };
            if t.first && desc.codec_id == CodecId::Vorbis {
                t.next = -duration;
            }
            t.first = false;
            let mut pkt = Packet::new(Buffer::from_slice(&p.data), desc.id, desc.time_base);
            pkt.pts = Timestamp::new(t.next);
            pkt.dts = pkt.pts;
            pkt.duration = duration;
            pkt.flags |= PacketFlags::KEY;
            pkt.pos = Some(start_pos);
            t.next = t.next.saturating_add(duration);
            page_dur += duration;
            let mut skip_end = 0;
            if desc.codec_id == CodecId::Opus && h[5] & 4 != 0 && gp >= 0 {
                // Every completed packet on an EOS page is bounded by the same
                // terminal granule, including packets entirely past that bound.
                skip_end = page_dur
                    .saturating_sub(gp.saturating_sub(t.previous_granule))
                    .clamp(0, duration);
                if skip_end > 0 {
                    pkt.duration = (duration - skip_end).max(1);
                    t.next = pkt.pts.get().unwrap().saturating_add(pkt.duration);
                }
            }
            if p.last_in_page() && gp >= 0 {
                if p.last_in_stream() && desc.codec_id == CodecId::Vorbis {
                    skip_end =
                        (page_dur.saturating_sub(gp.saturating_sub(t.previous_granule))).max(0);
                }
                t.previous_granule = gp;
                if desc.codec_id == CodecId::Flac {
                    t.next = gp;
                }
            }
            let skip_start = t.opus_remaining.min(duration);
            t.opus_remaining -= skip_start;
            if skip_start != 0 || skip_end != 0 {
                pkt.side_data.push(SideData::SampleTrim {
                    skip_start: skip_start as u32,
                    skip_end: u32::try_from(skip_end).map_err(bad)?,
                });
            }
            pkt.side_data.push(SideData::OggPage {
                end_granule: (p.last_in_page() && gp >= 0).then_some(gp as u64),
            });
            // ogg_read_packet clears the first timestamp after stream replacement.
            // FFprobe continues from the preceding packet until the parser can
            // anchor to this link. Opus can anchor within a non-terminal page.
            if let Some(pts) = self.replacement_pts {
                pkt.pts = Timestamp::new(pts);
                pkt.dts = pkt.pts;
                self.replacement_pts =
                    if p.last_in_page() || (desc.codec_id == CodecId::Opus && h[5] & 4 == 0) {
                        None
                    } else {
                        Some(pts.saturating_add(pkt.duration))
                    };
            }
            self.pending.push_back(pkt);
        }
        if let Some(t) = self.tracks.get_mut(&serial) {
            t.eos = h[5] & 4 != 0;
            t.next_sequence = Some(sequence.wrapping_add(1));
        }
        Ok(true)
    }
}
pub(super) fn read_comments(mut b: &[u8], meta: &mut Metadata) -> Result<()> {
    fn word(b: &mut &[u8]) -> Result<usize> {
        let (h, t) = b
            .split_at_checked(4)
            .ok_or_else(|| bad("short comment length"))?;
        *b = t;
        Ok(u32::from_le_bytes(h.try_into().unwrap()) as usize)
    }
    fn field<'a>(b: &mut &'a [u8]) -> Result<&'a [u8]> {
        let n = word(b)?;
        let (h, t) = b.split_at_checked(n).ok_or_else(|| bad("short comment"))?;
        *b = t;
        Ok(h)
    }
    field(&mut b)?;
    let n = word(&mut b)?;
    for _ in 0..n {
        let v = String::from_utf8_lossy(field(&mut b)?);
        if let Some((k, v)) = v.split_once('=') {
            meta.set(k, v);
        }
    }
    Ok(())
}
/// Validate one complete page candidate found while scanning the tail.
pub(super) fn checked_page_size(data: &[u8]) -> Option<usize> {
    let (mut parser, count) = PageParser::new(data.get(..27)?.try_into().ok()?).ok()?;
    let start = 27 + count;
    let end = start + parser.parse_segments(data.get(27..start)?.to_vec());
    parser
        .parse_packet_data(data.get(start..end)?.to_vec())
        .ok()?;
    Some(end)
}

impl Demuxer for Reader {
    fn indexed_decode_seek(&self) -> bool {
        true
    }

    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        self.unread = false;
        loop {
            if let Some(p) = self.pending.pop_front() {
                return Ok(RecvStatus::Ready(p));
            }
            if !self.page()? {
                return Ok(RecvStatus::Eof);
            }
        }
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        self.copy_seek(movie_us)
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.src.is_seekable() {
            return Err(Error::not_seekable("ogg", "stream is forward only"));
        }
        let id = target.track.unwrap_or(TrackId(0));
        let desc = self
            .header
            .tracks
            .iter()
            .find(|t| t.id == id)
            .ok_or_else(|| bad("unknown track"))?;
        let tick = target
            .timestamp
            .rescale(target.time_base, desc.time_base, Rounding::NearInf)
            .get()
            .unwrap_or(0);
        let rate = i64::from(desc.time_base.den);
        let opus = desc.codec_id == CodecId::Opus;
        let vorbis = desc.codec_id == CodecId::Vorbis;
        let flac = desc.codec_id == CodecId::Flac;
        self.position_before(tick, rate, opus)?;
        let mut warm = VecDeque::new();
        while let RecvStatus::Ready(mut p) = self.read_packet()? {
            if p.track_id != id {
                continue;
            }
            let start = p.pts.raw();
            if start.saturating_add(p.duration) > tick {
                if start < tick {
                    if flac {
                        p.pts = Timestamp::new(tick);
                        p.dts = p.pts;
                        p.duration -= tick - start;
                    }
                    p.side_data.push(SideData::SampleTrim {
                        skip_start: (tick - start) as u32,
                        skip_end: 0,
                    });
                }
                self.pending.push_front(p);
                for prev in warm.into_iter().rev() {
                    self.pending.push_front(prev);
                }
                break;
            }
            if opus {
                if start + p.duration > tick - 3840 {
                    p.side_data
                        .retain(|s| !matches!(s, SideData::SampleTrim { .. }));
                    p.side_data.push(SideData::SampleTrim {
                        skip_start: p.duration as u32,
                        skip_end: 0,
                    });
                    warm.push_back(p);
                }
            } else if vorbis {
                warm.clear();
                warm.push_back(p);
            }
        }
        Ok(())
    }
}
