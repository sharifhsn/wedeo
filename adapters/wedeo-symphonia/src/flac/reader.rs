use super::{backend_error, bad, io_error};
use oxideav_flac::frame::{ChannelAssignment, FrameHeader};
use std::io::Read;
use wedeo_core::*;
use wedeo_syntax::flac as syntax;

pub(super) struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "flac",
            long_name: "Native FLAC",
            extensions: &["flac", "fla"],
            mime_types: &["audio/flac"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if b.starts_with(b"fLaC") { 100 } else { 0 }
    }
    fn open(&self, s: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::open(s, policy)?))
    }
}

struct Reader {
    src: BufByteSource,
    header: ContainerHeader,
    policy: ErrorPolicy,
    health: StreamHealth,
    bits: u32,
    channels: u32,
    rate: u32,
    block: u32,
    first: u64,
    index: Vec<(i64, u64)>,
    pending: Option<Packet>,
    data: Vec<u8>,
    cursor: usize,
    next_pos: u64,
    size_hint: usize,
    eof: bool,
}
impl Reader {
    fn open(s: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Self> {
        let mut src = BufByteSource::new(s);
        let mut magic = [0; 4];
        src.read_exact_bytes(&mut magic).map_err(io_error)?;
        if &magic != b"fLaC" {
            return Err(bad("missing FLAC marker"));
        }
        let mut config = Vec::new();
        let mut seektable = Vec::new();
        let mut cuesheet = None;
        let mut meta = ContainerHeader::new("flac");
        loop {
            let mut head = [0; 4];
            src.read_exact_bytes(&mut head).map_err(io_error)?;
            let typ = head[0] & 127;
            let n = u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize;
            if config.is_empty() && (typ != 0 || n != 34)
                || !config.is_empty() && typ == 0
                || typ == 127
            {
                return Err(bad("invalid FLAC metadata block"));
            }
            if typ == 3 {
                if !n.is_multiple_of(18) {
                    return Err(bad("invalid FLAC seek table length"));
                }
                let mut payload = vec![0; n];
                src.read_exact_bytes(&mut payload).map_err(io_error)?;
                seektable = oxideav_flac::metadata::parse_seektable(&payload);
            } else if typ == 1 {
                src.skip(n as u64).map_err(io_error)?;
            } else {
                let offset = config.len();
                if offset + n > 64 * 1024 * 1024 {
                    return Err(Error::unsupported(
                        "flac",
                        "retained metadata exceeds 64 MiB",
                    ));
                }
                config.extend([typ, head[1], head[2], head[3]]);
                config.resize(offset + 4 + n, 0);
                let data = &mut config[offset + 4..];
                src.read_exact_bytes(data).map_err(io_error)?;
                if typ == 4 {
                    let comments = oxideav_flac::metadata::parse_vorbis_comment(data)
                        .map_err(backend_error)?;
                    for (k, v) in comments.comments {
                        meta.metadata.set(k, v);
                    }
                } else if typ == 5 {
                    cuesheet =
                        Some(oxideav_flac::metadata::parse_cuesheet(data).map_err(backend_error)?);
                } else if typ == 6 {
                    let pic = oxideav_flac::metadata::parse_picture(data).map_err(backend_error)?;
                    meta.attachments.push(Attachment {
                        name: pic.description,
                        mime_type: pic.mime_type,
                        data: Buffer::from_slice(&pic.data),
                    });
                }
            }
            if head[0] & 128 != 0 {
                break;
            }
        }
        // Skipped PADDING and SEEKTABLE blocks are not copied into codec parameters.
        let mut i = 0;
        loop {
            let size =
                u32::from_be_bytes([0, config[i + 1], config[i + 2], config[i + 3]]) as usize;
            if i + 4 + size == config.len() {
                config[i] |= 128;
                break;
            }
            i += 4 + size;
        }
        let (rate, channels, bits) = syntax::geometry(&config)?;
        let info = syntax::streaminfo(&config)?;
        let block = u32::from(u16::from_be_bytes([info[2], info[3]]));
        let size_hint = u32::from_be_bytes([0, info[7], info[8], info[9]]) as usize;
        let count = u64::from_be_bytes(info[10..18].try_into().unwrap()) & ((1u64 << 36) - 1);
        let layout = syntax::layout(&config)?;
        let tb = Rational::new(1, rate as i32);
        let mut a = AudioStreamParams::new(rate, SampleFormat::S32, layout);
        a.bits_per_coded_sample = bits;
        a.extradata = b"fLaC".to_vec();
        a.extradata.extend(config);
        let mut track = TrackDescriptor::new(TrackId(0), CodecId::Flac, tb, StreamParams::Audio(a));
        if count != 0 {
            track.duration = count as i64;
            meta.duration = Some(rescale_q(count as i64, tb, TIME_BASE_Q));
        }
        meta.start_time = Timestamp::new(0);
        meta.tracks.push(track);
        if let Some(sheet) = cuesheet {
            for pair in sheet.tracks.windows(2) {
                meta.chapters.push(Chapter {
                    id: i64::from(pair[0].number),
                    start: Timestamp::new(pair[0].offset_samples as i64),
                    end: Timestamp::new(pair[1].offset_samples as i64),
                    time_base: tb,
                    metadata: Metadata::new(),
                });
            }
        }
        let first = src.tell();
        let mut index = vec![(0, first)];
        if src.is_seekable() {
            for point in seektable {
                if point.sample_number == u64::MAX {
                    continue;
                }
                let Some(pos) = first.checked_add(point.offset) else {
                    continue;
                };
                if let Ok(ts) = i64::try_from(point.sample_number)
                    && src.size_hint().is_none_or(|end| pos < end)
                    && index.last().is_some_and(|&(t, p)| ts > t && pos > p)
                {
                    index.push((ts, pos));
                }
            }
        }
        Ok(Self {
            src,
            header: meta,
            policy,
            health: StreamHealth::new(),
            bits,
            channels,
            rate,
            block,
            first,
            index,
            pending: None,
            data: Vec::new(),
            cursor: 0,
            next_pos: first,
            size_hint,
            eof: false,
        })
    }
    fn next(&mut self) -> Result<Option<Packet>> {
        if let Some(p) = self.pending.take() {
            return Ok(Some(p));
        }
        let pos = self.next_pos;
        let mut threshold = if self.src.is_seekable() && !self.eof {
            self.size_hint.min(131072)
        } else {
            0
        };
        let (header, size) = loop {
            let unread = &self.data[self.cursor..];
            if unread.is_empty() && self.eof {
                return Ok(None);
            }
            if !unread.is_empty() && unread.len() >= threshold {
                match oxideav_flac::frame::parse_frame_header(unread) {
                    Ok(header) => {
                        if u32::from(header.channels.channel_count()) != self.channels
                            || (header.sample_rate != 0 && header.sample_rate != self.rate)
                            || (header.bits_per_sample != 0
                                && u32::from(header.bits_per_sample) != self.bits)
                        {
                            return Err(bad("FLAC frame disagrees with STREAMINFO"));
                        }
                        match body_length(&unread[header.header_byte_len..], &header, self.bits) {
                            Ok(length) => break (header.clone(), header.header_byte_len + length),
                            Err(Scan::Invalid(reason)) => return Err(bad(reason)),
                            Err(Scan::NeedMore) => {}
                        }
                    }
                    Err(_) if unread.len() >= 16 => {
                        return Err(bad("invalid FLAC frame header or CRC-8"));
                    }
                    Err(_) => {}
                }
                if self.eof {
                    return Err(bad("truncated FLAC frame"));
                }
                if unread.len() >= 0xffffff {
                    return Err(bad("FLAC frame exceeds 24-bit size"));
                }
                threshold = (unread.len() * 2).min(0xffffff);
            }
            if self.cursor != 0 {
                self.data.drain(..self.cursor);
                self.cursor = 0;
            }
            let old = self.data.len();
            self.data.resize(old + 32768, 0);
            let n = self.src.read(&mut self.data[old..]).map_err(io_error)?;
            self.data.truncate(old + n);
            if n == 0 {
                self.eof = true;
                threshold = 0;
            }
            // On a pipe any short read can contain a complete frame.
            if n != 32768 || !self.src.is_seekable() {
                threshold = 0;
            }
        };
        if size > 0xffffff {
            return Err(bad("FLAC frame exceeds 24-bit size"));
        }
        let raw = &self.data[self.cursor..self.cursor + size];
        self.cursor += size;
        self.next_pos += size as u64;
        let pts = header.first_sample(self.block) as i64;
        let crc = if self.policy == ErrorPolicy::Strict {
            super::crc16(raw)
        } else {
            0
        };
        if crc != 0 {
            self.health.record(HealthEvent {
                kind: HealthIssue::CorruptSyntax,
                track: TrackId(0),
                pts: Timestamp::new(pts),
                byte_offset: Some(pos),
                detail: "FLAC frame CRC-16 mismatch",
            });
            if self.policy == ErrorPolicy::Strict {
                return Err(Error::corrupt("flac", "frame CRC-16 mismatch"));
            }
        }
        let mut p = Packet::new(
            Buffer::from_slice(raw),
            TrackId(0),
            self.header.tracks[0].time_base,
        );
        p.pts = Timestamp::new(pts);
        p.dts = p.pts;
        p.duration = i64::from(header.block_size);
        p.pos = Some(pos);
        p.flags |= PacketFlags::KEY;
        if crc != 0 {
            p.flags |= PacketFlags::CORRUPT;
        }
        if self.src.is_seekable() && self.index.last().is_none_or(|&(t, _)| pts > t) {
            self.index.push((pts, pos));
        }
        Ok(Some(p))
    }
}
impl Demuxer for Reader {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(self.next()?.map_or(RecvStatus::Eof, RecvStatus::Ready))
    }
    fn indexed_decode_seek(&self) -> bool {
        true
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        let tb = self.header.tracks[0].time_base;
        let tick = rescale_q(movie_us, TIME_BASE_Q, tb);
        if self.src.is_seekable() {
            self.seek(SeekTarget {
                track: None,
                timestamp: Timestamp::new(tick),
                time_base: tb,
                backward: true,
            })?;
        } else {
            while let Some(p) = self.next()? {
                if p.pts.raw().saturating_add(p.duration) > tick {
                    self.pending = Some(p);
                    break;
                }
            }
        }
        Ok(true)
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.src.is_seekable() {
            return Err(Error::not_seekable("flac", "forward-only FLAC input"));
        }
        let wanted = target
            .timestamp
            .get()
            .ok_or_else(|| bad("missing seek timestamp"))?;
        let t = if target.time_base.is_valid() {
            rescale_q(wanted, target.time_base, self.header.tracks[0].time_base)
        } else {
            wanted
        };
        let idx = self.index.partition_point(|&(ts, _)| ts <= t);
        let pos = idx.checked_sub(1).map_or(self.first, |i| self.index[i].1);
        self.src.seek_abs(pos).map_err(io_error)?;
        self.pending = None;
        self.data.clear();
        self.cursor = 0;
        self.eof = false;
        self.next_pos = pos;
        while let Some(p) = self.next()? {
            let ts = p.pts.raw();
            if ts >= t || (target.backward && ts + p.duration > t) {
                self.pending = Some(p);
                break;
            }
        }
        Ok(())
    }
}

// Parse subframe lengths without materializing PCM or reading into the next
// packet. A VERBATIM payload may contain any sync word and any CRC-8 suffix.
enum Scan {
    NeedMore,
    Invalid(&'static str),
}
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Cursor<'_> {
    fn skip(&mut self, n: u32) -> std::result::Result<(), Scan> {
        self.pos += n as usize;
        if self.pos > self.data.len() * 8 {
            Err(Scan::NeedMore)
        } else {
            Ok(())
        }
    }
    fn read_bit(&mut self) -> std::result::Result<bool, Scan> {
        Ok(self.read_u32(1)? != 0)
    }
    // Header and residual parameter fields are at most eight bits.
    fn read_u32(&mut self, n: u32) -> std::result::Result<u32, Scan> {
        let pos = self.pos;
        self.skip(n)?;
        if n == 0 {
            return Ok(0);
        }
        let byte = pos / 8;
        let pair = u16::from_be_bytes([
            self.data[byte],
            self.data.get(byte + 1).copied().unwrap_or(0),
        ]);
        Ok(u32::from(pair) >> (16 - pos % 8 - n as usize) & ((1 << n) - 1))
    }
    fn read_unary(&mut self) -> std::result::Result<u32, Scan> {
        let start = self.pos;
        self.skip_rice(1, 0)?;
        Ok((self.pos - start - 1) as u32)
    }
    fn skip_rice(&mut self, mut count: u32, k: u32) -> std::result::Result<(), Scan> {
        // Mantissa bits need no interpretation for packet framing. Handle all
        // unary terminators in a word before fetching more bytes.
        while count != 0 {
            let offset = self.pos / 8;
            let tail = self.data.get(offset..).ok_or(Scan::NeedMore)?;
            let available = tail.len().min(8);
            let mut bits = (available * 8).saturating_sub(self.pos % 8) as u32;
            if bits == 0 {
                return Err(Scan::NeedMore);
            }
            let mut word = if let Some((bytes, _)) = tail.split_first_chunk::<8>() {
                u64::from_be_bytes(*bytes)
            } else {
                let mut end = [0; 8];
                end[..available].copy_from_slice(tail);
                u64::from_be_bytes(end)
            } << (self.pos % 8);
            loop {
                let zeros = word.leading_zeros();
                if zeros >= bits {
                    self.pos += bits as usize;
                    break;
                }
                let len = zeros + 1 + k;
                self.pos += len as usize;
                count -= 1;
                if count == 0 || len >= bits {
                    break;
                }
                bits -= len;
                word <<= len;
            }
        }
        if self.pos > self.data.len() * 8 {
            Err(Scan::NeedMore)
        } else {
            Ok(())
        }
    }
}
fn body_length(data: &[u8], h: &FrameHeader, bits: u32) -> std::result::Result<usize, Scan> {
    let mut b = Cursor { data, pos: 0 };
    for ch in 0..h.channels.channel_count() {
        if b.read_bit()? {
            return Err(Scan::Invalid("invalid FLAC subframe padding"));
        }
        let kind = b.read_u32(6)?;
        let side = matches!(
            (h.channels, ch),
            (ChannelAssignment::LeftSide | ChannelAssignment::MidSide, 1)
                | (ChannelAssignment::RightSide, 0)
        );
        let mut width = bits + u32::from(side);
        if b.read_bit()? {
            width = width
                .checked_sub(1 + b.read_unary()?)
                .filter(|&x| x > 0)
                .ok_or(Scan::Invalid("invalid wasted bits"))?;
        }
        let n = h.block_size;
        match kind {
            0 => b.skip(width)?,
            1 => b.skip(n * width)?,
            8..=12 | 32..=63 => {
                let order = if kind >= 32 { kind - 31 } else { kind - 8 };
                if order > n {
                    return Err(Scan::Invalid("invalid predictor order"));
                }
                b.skip(order * width)?;
                if kind >= 32 {
                    let precision = b.read_u32(4)? + 1;
                    if precision == 16 {
                        return Err(Scan::Invalid("reserved LPC precision"));
                    }
                    b.skip(5 + precision * order)?;
                }
                let method = b.read_u32(2)?;
                if method > 1 {
                    return Err(Scan::Invalid("reserved FLAC residual method"));
                }
                let rice_width = 4 + method;
                let partitions = 1u32 << b.read_u32(4)?;
                if !n.is_multiple_of(partitions) || n / partitions < order {
                    return Err(Scan::Invalid("invalid residual partition"));
                }
                for part in 0..partitions {
                    let count = n / partitions - if part == 0 { order } else { 0 };
                    let rice = b.read_u32(rice_width)?;
                    if rice == (1 << rice_width) - 1 {
                        let width = b.read_u32(5)?;
                        b.skip(count * width)?;
                    } else {
                        b.skip_rice(count, rice)?;
                    }
                }
            }
            _ => return Err(Scan::Invalid("reserved FLAC subframe")),
        }
    }
    let pad = (8 - b.pos % 8) % 8;
    if pad != 0 && b.read_u32(pad as u32)? != 0 {
        return Err(Scan::Invalid("nonzero FLAC frame padding"));
    }
    b.skip(16)?;
    Ok(b.pos / 8)
}
