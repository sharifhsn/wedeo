//! Delimit physical Ogg links before handing bytes to each codec's ordinary
//! single-link demuxer. Its parser sees real EOF at each EOS, including on pipes.
use std::{
    collections::BTreeSet,
    io::{self, Read, SeekFrom},
    sync::{Arc, Mutex},
};
use wedeo_core::*;

fn bad(msg: &'static str) -> Error {
    Error::invalid_data("ogg/chain", msg)
}
type Shared<T> = Arc<Mutex<T>>;
fn lock<T>(s: &Shared<T>) -> std::sync::MutexGuard<'_, T> {
    s.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(super) const MAX_PAGE_BYTES: usize = 27 + 255 + 255 * 255;
pub(super) type SeekWindow = Arc<std::sync::atomic::AtomicU64>;

#[derive(Clone, Copy)]
pub(super) enum Backend {
    Pages,
    InputSeek,
    PacketReport,
    Symphonia,
}
impl Backend {
    fn open(
        &self,
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        replacement_pts: Option<i64>,
        window: Option<SeekWindow>,
    ) -> Result<Box<dyn Demuxer>> {
        match self {
            Self::Pages | Self::PacketReport => {
                super::ogg_vorbis::open_pages(src, policy, replacement_pts, None)
            }
            Self::InputSeek => super::ogg_vorbis::open_pages(src, policy, replacement_pts, window),
            Self::Symphonia => Ok(Box::new(super::demuxer::SymphoniaDemuxer::open(
                src, policy,
            )?)),
        }
    }
}

struct PageHeader {
    bytes: Vec<u8>,
    size: usize,
    flags: u8,
    serial: u32,
}
fn header(input: &mut BufByteSource) -> io::Result<Option<PageHeader>> {
    let mut buf = [0; 27];
    if input.read(&mut buf[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut buf[1..])?;
    if &buf[..5] != b"OggS\0" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected Ogg page",
        ));
    }
    let mut bytes = buf.to_vec();
    bytes.resize(27 + usize::from(buf[26]), 0);
    input.read_exact(&mut bytes[27..])?;
    let size = bytes[27..].iter().map(|&b| usize::from(b)).sum();
    Ok(Some(PageHeader {
        bytes,
        size,
        flags: buf[5],
        serial: u32::from_le_bytes(buf[14..18].try_into().unwrap()),
    }))
}
fn advance(serials: &mut BTreeSet<u32>, p: &PageHeader) {
    if p.flags & 2 != 0 {
        serials.insert(p.serial);
    }
    if p.flags & 4 != 0 {
        serials.remove(&p.serial);
    }
}

#[derive(Clone, Copy)]
struct Span {
    pos: u64,
    len: u64,
}
struct Section {
    source: Shared<BufByteSource>,
    span: Span,
    pos: u64,
}
impl Read for Section {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len().min(
            self.span
                .len
                .saturating_sub(self.pos)
                .try_into()
                .unwrap_or(usize::MAX),
        );
        if n == 0 {
            return Ok(0);
        }
        let mut src = lock(&self.source);
        let at = self.span.pos + self.pos;
        if src.tell() != at {
            src.seek_abs(at)?;
        }
        let n = src.read(&mut buf[..n])?;
        self.pos += n as u64;
        Ok(n)
    }
}
impl ByteSource for Section {
    fn is_seekable(&self) -> bool {
        true
    }
    fn size_hint(&self) -> Option<u64> {
        Some(self.span.len)
    }
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.pos = match pos {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.span.len.checked_add_signed(d),
        }
        .filter(|&p| p <= self.span.len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek outside Ogg link"))?;
        Ok(self.pos)
    }
}

// Preserve incremental input: only a page header and lacing table are retained.
// The final page's payload is delivered before EOF becomes visible to the inner reader.
struct Pipe {
    seek_window: Option<std::sync::Weak<std::sync::atomic::AtomicU64>>,
    input: BufByteSource,
    active: BTreeSet<u32>,
    prefix: std::io::Cursor<Vec<u8>>,
    body: usize,
    ended: bool,
}
impl Pipe {
    fn next_page(&mut self) -> io::Result<bool> {
        if let Some(window) = self.seek_window.as_ref().and_then(std::sync::Weak::upgrade) {
            // ogg_read_page asks AVIO to retain a full maximum-length page
            // immediately after its capture pattern. Retain the resulting
            // lower seek bound, measured on this pipe's actual buffered read.
            let start = self.input.tell();
            let available = self.input.buffered_len()?;
            if available < MAX_PAGE_BYTES + 4 {
                window.fetch_max(start + 4, std::sync::atomic::Ordering::Relaxed);
            } else if available == 64 * 1024 {
                window.fetch_max(start, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            self.seek_window = None;
        }
        let Some(h) = header(&mut self.input)? else {
            return Ok(false);
        };
        if self.active.is_empty() && h.flags & 2 == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected Ogg BOS",
            ));
        }
        advance(&mut self.active, &h);
        self.ended = h.flags & 4 != 0 && self.active.is_empty();
        self.body = h.size;
        self.prefix = std::io::Cursor::new(h.bytes);
        Ok(true)
    }
}
impl Read for Pipe {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        if b.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.prefix.read(b)?;
            if n > 0 {
                return Ok(n);
            }
            if self.body > 0 {
                let limit = b.len().min(self.body);
                let n = self.input.read(&mut b[..limit])?;
                if n == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                self.body -= n;
                return Ok(n);
            }
            if self.ended || !self.next_page()? {
                return Ok(0);
            }
        }
    }
}
struct PipeSection(Shared<Pipe>);
impl Read for PipeSection {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        lock(&self.0).read(b)
    }
}
impl ByteSource for PipeSection {}

enum Source {
    File {
        input: Shared<BufByteSource>,
        spans: Vec<Span>,
    },
    Pipe(Shared<Pipe>),
}
impl Source {
    fn section(&self, i: usize) -> Option<Box<dyn ByteSource>> {
        match self {
            Self::File { input, spans } => Some(Box::new(Section {
                source: Arc::clone(input),
                span: *spans.get(i)?,
                pos: 0,
            })),
            Self::Pipe(src) => Some(Box::new(PipeSection(Arc::clone(src)))),
        }
    }
    fn next(&self, i: usize) -> Result<Option<Box<dyn ByteSource>>> {
        if let Self::Pipe(s) = self {
            let mut pipe = lock(s);
            // Some format readers finish on their last audio packet.
            // Consume any bytes they left on the current EOS page.
            io::copy(&mut *pipe, &mut io::sink()).map_err(|e| Error::io("ogg/chain", &e))?;
            if !pipe.ended {
                return Ok(None);
            }
            pipe.ended = false;
            if !pipe.next_page().map_err(|e| Error::io("ogg/chain", &e))? {
                return Ok(None);
            }
        }
        Ok(self.section(i))
    }
    fn offset(&self, i: usize) -> u64 {
        match self {
            Self::File { spans, .. } => spans[i].pos,
            Self::Pipe(s) => {
                let p = lock(s);
                p.input.tell() - p.prefix.get_ref().len() as u64
            }
        }
    }
}
fn index(input: &mut BufByteSource, size: u64) -> Result<Vec<Span>> {
    let mut spans = Vec::new();
    let mut live = BTreeSet::new();
    let mut start = 0;
    while input.tell() < size {
        let h = header(input)
            .map_err(|e| Error::io("ogg/chain", &e))?
            .ok_or_else(|| bad("missing page"))?;
        if live.is_empty() && h.flags & 2 == 0 {
            return Err(bad("expected BOS at start of link"));
        }
        let end = input
            .tell()
            .checked_add(h.size as u64)
            .filter(|&n| n <= size)
            .ok_or_else(|| bad("truncated page"))?;
        input
            .seek_abs(end)
            .map_err(|e| Error::io("ogg/chain", &e))?;
        advance(&mut live, &h);
        if h.flags & 4 != 0 && live.is_empty() {
            spans.push(Span {
                pos: start,
                len: end - start,
            });
            start = end;
        }
    }
    if start < size {
        spans.push(Span {
            pos: start,
            len: size - start,
        });
    }
    if spans.is_empty() {
        return Err(bad("empty input"));
    }
    Ok(spans)
}

// A valid final page of the initial logical stream proves that an ordinary
// single-stream file needs no link index. Avoid scanning its audio payload.
fn terminal_page(input: &mut BufByteSource, size: u64) -> Result<Option<(bool, Option<i64>)>> {
    let first = header(input)
        .map_err(|e| Error::io("ogg/chain", &e))?
        .ok_or_else(|| bad("empty input"))?;
    let start = size.saturating_sub(MAX_PAGE_BYTES as u64);
    input
        .seek_abs(start)
        .map_err(|e| Error::io("ogg/chain", &e))?;
    let mut tail = vec![0; (size - start) as usize];
    input
        .read_exact(&mut tail)
        .map_err(|e| Error::io("ogg/chain", &e))?;
    input.seek_abs(0).map_err(|e| Error::io("ogg/chain", &e))?;
    for (at, magic) in tail.windows(5).enumerate().rev() {
        if magic != b"OggS\0" {
            continue;
        }
        let Some(h) = tail.get(at..at + 27) else {
            continue;
        };
        if h[5] & 4 == 0 {
            continue;
        }
        if super::ogg_vorbis::checked_page_size(&tail[at..]) == Some(tail.len() - at) {
            let serial = u32::from_le_bytes(h[14..18].try_into().unwrap());
            let granule = i64::from_le_bytes(h[6..14].try_into().unwrap());
            if serial == first.serial {
                return Ok(Some((true, Some(granule))));
            }
            // A tail probe starting inside an unfamiliar logical stream cannot
            // identify its codec until BOS. FFmpeg stops that duration probe.
            let identifiable = tail
                .windows(5)
                .enumerate()
                .find_map(|(off, magic)| {
                    if magic != b"OggS\0"
                        || super::ogg_vorbis::checked_page_size(&tail[off..]).is_none()
                    {
                        return None;
                    }
                    let page = &tail[off..];
                    Some(page[5] & 2 != 0 || page[14..18] == first.serial.to_le_bytes())
                })
                .unwrap_or(false);
            return Ok(Some((
                false,
                (identifiable && granule > 0).then_some(granule),
            )));
        }
    }
    Ok(None)
}

pub(super) fn open(
    src: Box<dyn ByteSource>,
    backend: Backend,
    policy: ErrorPolicy,
) -> Result<Box<dyn Demuxer>> {
    let (mut input, window) = if !src.is_seekable() && matches!(backend, Backend::InputSeek) {
        (
            BufByteSource::with_capacity(src, 64 * 1024),
            Some(Arc::default()),
        )
    } else {
        (BufByteSource::new(src), None)
    };
    let mut report_ticks = None;
    let source = if input.is_seekable()
        && let Some(size) = input.size_hint()
    {
        if let Some((single, granule)) = terminal_page(&mut input, size)? {
            if single {
                return backend.open(Box::new(input), policy, None, None);
            }
            // libavformat/oggdec.c:ogg_get_length uses the last physical
            // granule for reporting. It is not the decoded length of a chain.
            if matches!(backend, Backend::PacketReport) {
                report_ticks = granule;
            }
        }
        let spans = index(&mut input, size)?;
        input.seek_abs(0).map_err(|e| Error::io("ogg/chain", &e))?;
        if spans.len() == 1 {
            return backend.open(Box::new(input), policy, None, None);
        }
        Source::File {
            input: Arc::new(Mutex::new(input)),
            spans,
        }
    } else {
        Source::Pipe(Arc::new(Mutex::new(Pipe {
            seek_window: window.as_ref().map(Arc::downgrade),
            input,
            active: BTreeSet::new(),
            prefix: std::io::Cursor::default(),
            body: 0,
            ended: false,
        })))
    };
    // Symphonia requires an audio packet while opening an Opus link. The
    // page reader also accepts a complete OpusHead/OpusTags stream with no
    // coded packets. Seekable standalone Opus keeps its ordinary indexed reader.
    let backend = match backend {
        Backend::Symphonia => Backend::Pages,
        other => other,
    };
    let first = backend.open(source.section(0).unwrap(), policy, None, window)?;
    let mut header = first.header().clone();
    if matches!(source, Source::File { .. }) {
        header.duration = None;
        for t in &mut header.tracks {
            t.duration = 0;
        }
        if let ([track], Some(ticks)) = (header.tracks.as_mut_slice(), report_ticks) {
            track.duration = ticks;
            header.duration = Some(rescale_q(ticks, track.time_base, TIME_BASE_Q));
        }
    }
    Ok(Box::new(Chain {
        source,
        backend,
        policy,
        inner: first,
        header,
        link: 0,
        base: 0,
        end: 0,
        pos: 0,
        mark: None,
        completed: Vec::new(),
        health: StreamHealth::new(),
        done: false,
    }))
}

struct Chain {
    source: Source,
    backend: Backend,
    policy: ErrorPolicy,
    inner: Box<dyn Demuxer>,
    header: ContainerHeader,
    link: usize,
    base: i64,
    end: i64,
    pos: u64,
    mark: Option<Arc<ContainerHeader>>,
    completed: Vec<i64>,
    health: StreamHealth,
    done: bool,
}
impl Chain {
    fn install(
        &mut self,
        src: Box<dyn ByteSource>,
        link: usize,
        base: i64,
        pos: u64,
    ) -> Result<()> {
        let reporting = matches!(self.backend, Backend::PacketReport);
        // A replacement link has its own header and origin. It is already
        // positioned; the initial physical input probe belongs to link zero.
        let inner = self.backend.open(
            src,
            self.policy,
            (reporting && link > 0).then_some(base),
            None,
        )?;
        let [new] = inner.header().tracks.as_slice() else {
            return Err(Error::unsupported(
                "ogg/chain",
                "changing multiplexed Ogg links",
            ));
        };
        let [old] = self.header.tracks.as_slice() else {
            return Err(Error::unsupported(
                "ogg/chain",
                "changing multiplexed Ogg links",
            ));
        };
        let (Some(a), Some(b)) = (old.params.audio(), new.params.audio()) else {
            return Err(bad("expected audio link"));
        };
        if old.codec_id != new.codec_id
            || a.sample_rate != b.sample_rate
            || a.channel_layout != b.channel_layout
            || (old.codec_id == CodecId::Flac && a.bits_per_coded_sample != b.bits_per_coded_sample)
        {
            return Err(Error::unsupported(
                "ogg/chain",
                "link changes codec, sample rate, speaker layout or FLAC precision",
            ));
        }
        self.mark = Some(Arc::new(inner.header().clone()));
        self.inner = inner;
        self.link = link;
        self.base = base;
        self.end = base;
        self.pos = pos;
        self.done = false;
        Ok(())
    }
}
pub(super) fn presented_end(p: &Packet, codec: CodecId) -> Option<i64> {
    let trim = if codec == CodecId::Vorbis {
        p.side_data
            .iter()
            .filter_map(|s| match s {
                SideData::SampleTrim { skip_end, .. } if i64::from(*skip_end) <= p.duration => {
                    Some(i64::from(*skip_end))
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    p.pts
        .get()
        .map(|pts| pts.saturating_add(p.duration).saturating_sub(trim))
}

impl Demuxer for Chain {
    fn indexed_decode_seek(&self) -> bool {
        true
    }

    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        if self.done {
            &self.health
        } else {
            self.inner.health()
        }
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        DemuxItem::next_packet(self)
    }
    fn read_item(&mut self) -> Result<RecvStatus<DemuxItem>> {
        if self.done {
            return Ok(RecvStatus::Eof);
        }
        loop {
            match self.inner.read_packet()? {
                RecvStatus::Ready(mut p) => {
                    let reporting = matches!(self.backend, Backend::PacketReport);
                    if reporting {
                        if let Some(start) = p.pts.get() {
                            self.end = start.saturating_add(p.duration);
                        }
                    } else if let Some(end) = presented_end(&p, self.header.tracks[0].codec_id) {
                        self.end = self.end.max(self.base.saturating_add(end));
                    }
                    if !reporting && self.base != 0 {
                        p.pts = p.pts.checked_add(self.base).unwrap_or(Timestamp::NONE);
                        p.dts = p.dts.checked_add(self.base).unwrap_or(Timestamp::NONE);
                    }
                    p.pos = p.pos.and_then(|n| n.checked_add(self.pos));
                    if let Some(header) = self.mark.take() {
                        p.side_data.push(SideData::OggLink {
                            header,
                            origin: self.base,
                        });
                    }
                    return Ok(RecvStatus::Ready(DemuxItem::Packet(p)));
                }
                RecvStatus::NeedMore => return Ok(RecvStatus::NeedMore),
                RecvStatus::Eof => {
                    if let Some(header) = self.mark.take() {
                        let track = &self.header.tracks[0];
                        return Ok(RecvStatus::Ready(DemuxItem::EmptyOggLink(EmptyOggLink {
                            header,
                            track_id: track.id,
                            origin: self.base,
                            time_base: track.time_base,
                        })));
                    }
                    self.health.merge(self.inner.health());
                    if matches!(self.source, Source::File { .. })
                        && self.link == self.completed.len()
                    {
                        self.completed.push(self.end);
                    }
                    let Some(src) = self.source.next(self.link + 1)? else {
                        self.done = true;
                        if self.link > 0 && !matches!(self.backend, Backend::PacketReport) {
                            self.header.tracks[0].duration = self.end;
                            self.header.duration = Some(rescale_q(
                                self.end,
                                self.header.tracks[0].time_base,
                                TIME_BASE_Q,
                            ));
                        }
                        return Ok(RecvStatus::Eof);
                    };
                    let pos = self.source.offset(self.link + 1);
                    self.install(src, self.link + 1, self.end, pos)?;
                }
            }
        }
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        let [track] = self.header.tracks.as_slice() else {
            return Ok(false);
        };
        if self.link != 0 || self.done {
            return Ok(false);
        }
        let tb = track.time_base;
        let tick = rescale_q(movie_us, TIME_BASE_Q, tb);
        loop {
            let local = tick.saturating_sub(self.base);
            if !self
                .inner
                .seek_for_packet_copy(rescale_q(local, tb, TIME_BASE_Q))?
            {
                return Ok(false);
            }
            let h = self.inner.header();
            let track = &h.tracks[0];
            let mut length = track.duration;
            if matches!(self.source, Source::File { .. }) && track.codec_id == CodecId::Opus {
                // A file's final granule includes Opus pre-skip. Forward
                // readers derive the presented length from the final packet.
                length = length
                    .saturating_sub(i64::from(track.params.audio().unwrap().initial_padding))
                    .max(0);
            }
            if h.duration.is_none() || local < length {
                return Ok(true);
            }
            // The selected time reaches past this link's EOS. Only now
            // consume the next BOS. Its headers describe the first output
            // packet, even when a preceding link is empty.
            let end = self.base.saturating_add(length);
            let Some(src) = self.source.next(self.link + 1)? else {
                return Ok(true);
            };
            self.install(src, self.link + 1, end, self.source.offset(self.link + 1))?;
            self.header = self.inner.header().clone();
            self.mark = None;
        }
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if matches!(self.source, Source::Pipe(_)) {
            return Err(Error::not_seekable("ogg/chain", "forward-only input"));
        }
        let tb = self.header.tracks[0].time_base;
        let tick = target
            .timestamp
            .rescale(target.time_base, tb, Rounding::NearInf)
            .get()
            .ok_or_else(|| bad("invalid seek target"))?
            .max(0);
        // Learn exact presented link ends from packets, including codec trim.
        // Subsequent seeks use the cached ends and the inner reader's index.
        while self.completed.last().copied().unwrap_or(0) <= tick && !self.done {
            if let RecvStatus::Eof = self.read_packet()? {
                break;
            }
            if self.base <= tick && self.end > tick {
                break;
            }
        }
        let link = self.completed.partition_point(|&end| end <= tick);
        let Some(src) = self.source.section(link) else {
            self.done = true;
            return Ok(());
        };
        let base = link.checked_sub(1).map_or(0, |n| self.completed[n]);
        self.install(src, link, base, self.source.offset(link))?;
        self.inner.seek(SeekTarget {
            track: target.track,
            timestamp: Timestamp::new(tick - base),
            time_base: tb,
            backward: target.backward,
        })
    }
}

pub(super) struct OpusFactory;
impl DemuxerFactory for OpusFactory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "ogg_opus",
            long_name: "Ogg Opus audio",
            extensions: &["opus"],
            mime_types: &["audio/ogg"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if b.starts_with(b"OggS\0")
            && b.get(5).is_some_and(|f| f & 2 != 0)
            && b.get(26)
                .is_some_and(|&n| b.get(27 + n as usize..35 + n as usize) == Some(b"OpusHead"))
        {
            95
        } else {
            0
        }
    }
    fn open(&self, s: Box<dyn ByteSource>, p: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        open(s, Backend::Symphonia, p)
    }
    fn open_for_decode_seek(
        &self,
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        open(src, Backend::InputSeek, policy)
    }
    fn open_for_packet_copy_seek(
        &self,
        src: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        open(src, Backend::InputSeek, policy)
    }
}
