//! SMPTE MXF material-package timeline over indexed picture and PCM essence.
use std::cell::RefCell;
use std::io::{self, Read, SeekFrom};
use std::sync::Arc;
use veloce_mxf::{self as mxf, ByteSource as _};
use wedeo_core::*;

fn bad(s: impl ToString) -> Error {
    Error::invalid_data("mxf", s.to_string())
}
fn ioerr(e: io::Error) -> Error {
    Error::io("mxf", &e)
}
mod color;
mod muxer;
pub fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(Factory));
    muxer::register(reg);
}
// Veloce reads index keys through its own 64 KiB window. Buffering that
// window again reads past requested payloads at every noncontiguous offset.
struct Positioned {
    input: Box<dyn ByteSource>,
    pos: Option<u64>,
}
struct Source {
    io: RefCell<Positioned>,
    len: u64,
}
impl Source {
    fn open(mut src: Box<dyn ByteSource>) -> Result<Self> {
        if !src.is_seekable() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mut f = tempfile::tempfile().map_err(ioerr)?;
                io::copy(&mut src, &mut f).map_err(ioerr)?;
                std::io::Seek::rewind(&mut f).map_err(ioerr)?;
                src = Box::new(FileSource::from_file(f));
            }
            #[cfg(target_arch = "wasm32")]
            return Err(Error::not_seekable(
                "mxf",
                "indexed MXF needs seekable input on wasm",
            ));
        }
        let len = match src.size_hint() {
            Some(n) => n,
            None => {
                let n = src.seek(SeekFrom::End(0)).map_err(ioerr)?;
                src.seek(SeekFrom::Start(0)).map_err(ioerr)?;
                n
            }
        };
        Ok(Self {
            io: RefCell::new(Positioned {
                input: src,
                pos: None,
            }),
            len,
        })
    }
    fn buffer(&self, offset: u64, len: usize) -> Result<Buffer> {
        if len > 256 * 1024 * 1024
            || offset
                .checked_add(len as u64)
                .is_none_or(|end| end > self.len)
        {
            return Err(bad("invalid or truncated MXF essence extent"));
        }
        let mut buffer = Buffer::new(len);
        self.read_at(
            offset,
            buffer
                .try_data_mut()
                .ok_or_else(|| bad("missing CPU packet buffer"))?,
        )
        .map_err(ioerr)?;
        Ok(buffer)
    }
    fn packet(&self, row: Row) -> Result<(u64, Buffer)> {
        if !row.frame_klv {
            return Ok((row.offset, self.buffer(row.offset, row.len)?));
        }
        if row.len > 256 * 1024 * 1024 {
            return Err(bad("MXF picture exceeds packet limit"));
        }
        // Read the variable-length KLV header together with its payload. The
        // logical packet still starts on the allocation's next 64-byte boundary.
        let n = row.offset.min(25) as usize;
        let mut full = Buffer::new(64 + row.len);
        let bytes = full
            .try_data_mut()
            .ok_or_else(|| bad("missing CPU packet buffer"))?;
        self.read_at(row.offset - n as u64, &mut bytes[64 - n..])
            .map_err(ioerr)?;
        let pos = Self::key_position(&bytes[64 - n..64], row.offset, row.len as u64)?;
        let data = full
            .subslice(64..64 + row.len)
            .ok_or_else(|| bad("invalid packet extent"))?;
        Ok((pos, data))
    }
    // FFmpeg reports the KLV key for frame wrapping and data offsets for clip wrapping.
    fn key_position(buf: &[u8], offset: u64, size: u64) -> Result<u64> {
        let n = buf.len();
        for i in 0..n.saturating_sub(16) {
            let k = &buf[i..n];
            if !k.starts_with(&[6, 14, 43, 52]) {
                continue;
            }
            let len = if k[16] < 128 {
                if k.len() != 17 {
                    continue;
                }
                u64::from(k[16])
            } else {
                let count = (k[16] & 127) as usize;
                if count == 0 || count > 8 || k.len() != 17 + count {
                    continue;
                }
                k[17..].iter().fold(0u64, |v, &b| v << 8 | u64::from(b))
            };
            if len == size {
                return Ok(offset - (n - i) as u64);
            }
        }
        Err(bad("missing MXF essence KLV key"))
    }
}
impl mxf::ByteSource for Source {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, offset: u64, b: &mut [u8]) -> io::Result<()> {
        if offset
            .checked_add(b.len() as u64)
            .is_none_or(|n| n > self.len)
        {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let mut io = self.io.borrow_mut();
        if io.pos != Some(offset) {
            io.input.seek(SeekFrom::Start(offset))?;
        }
        io.pos = None;
        io.input.read_exact(b)?;
        io.pos = Some(offset + b.len() as u64);
        Ok(())
    }
}
struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "mxf",
            long_name: "Material eXchange Format",
            extensions: &["mxf"],
            mime_types: &["application/mxf"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if mxf::sniff(b) { 100 } else { 0 }
    }
    fn open(&self, input: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        let source = Source::open(input)?;
        let file = mxf::open(&source).map_err(bad)?;
        if let Some(problem) = file.warnings.iter().find(|w| {
            w.starts_with("file truncated:")
                || w.starts_with("bad KLV length")
                || w.starts_with("lost KLV sync")
        }) {
            return Err(bad(problem));
        }
        let mut header = ContainerHeader::new("mxf");
        let mut tracks = Vec::new();
        if let Some(tc) = file.timecode {
            header.metadata.set("timecode", tc.format());
        }
        if let Some(name) = file.material_package_name {
            header.metadata.set("material_package_name", name);
        }
        for t in &file.tracks {
            let (mut desc, rows) = track(&source, t, TrackId(tracks.len() as u32))?;
            if let Some(name) = &t.name {
                desc.metadata.set("title", name);
            }
            header.duration = Some(header.duration.unwrap_or(0).max(rescale_q(
                desc.duration,
                desc.time_base,
                TIME_BASE_Q,
            )));
            let mut sync = Vec::new();
            if desc.codec_id == CodecId::Mpeg2video {
                sync.extend(
                    rows.iter()
                        .enumerate()
                        .filter(|(_, r)| r.key)
                        .map(|(i, r)| (r.pts, i)),
                );
                sync.sort_unstable();
            }
            header.tracks.push(desc);
            tracks.push(Track {
                sync,
                rows,
                cursor: 0,
                edit: Rational::new(t.edit_rate.den, t.edit_rate.num),
                frame_sound: t.sound.is_some() && t.wrapping == mxf::Wrapping::Frame,
            });
        }
        if tracks.is_empty() {
            return Err(bad("no internal MXF essence tracks"));
        }
        Ok(Box::new(Movie {
            source,
            header,
            tracks,
            health: StreamHealth::new(),
        }))
    }
}
#[derive(Clone, Copy)]
struct Row {
    offset: u64,
    len: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    key: bool,
    frame_klv: bool,
}
struct Track {
    sync: Vec<(i64, usize)>,
    edit: Rational,
    frame_sound: bool,
    rows: Vec<Row>,
    cursor: usize,
}
struct Movie {
    source: Source,
    header: ContainerHeader,
    tracks: Vec<Track>,
    health: StreamHealth,
}
fn track(
    source: &Source,
    t: &mxf::EssenceTrack,
    id: TrackId,
) -> Result<(TrackDescriptor, Vec<Row>)> {
    if !t.edit_rate.is_valid() {
        return Err(bad("invalid MXF edit rate"));
    }
    let edit = Rational::new(t.edit_rate.den, t.edit_rate.num);
    let start = t.first_edit_unit();
    let frame_klv = t.wrapping == mxf::Wrapping::Frame;
    let mut rows = Vec::new();
    let (codec, params, tb, duration) = match t.codec {
        mxf::Codec::Jpeg2000 | mxf::Codec::Mpeg2 | mxf::Codec::ProRes { .. } => {
            let available = (t.samples.len() as i64)
                .checked_sub(start)
                .filter(|&n| n >= 0)
                .ok_or_else(|| bad("invalid source clip start"))?;
            let duration = t.duration.filter(|&d| d >= 0).unwrap_or(available);
            if duration > available {
                return Err(bad("missing declared MXF picture edit units"));
            }
            let samples = &t.samples[start as usize..(start + duration) as usize];
            let first = samples
                .first()
                .ok_or_else(|| bad("missing first MXF picture"))?;
            let prefix = source.buffer(first.offset, (first.size as usize).min(1024 * 1024))?;
            let (codec, mut video) = match t.codec {
                mxf::Codec::Jpeg2000 => {
                    let s = wedeo_syntax::jpeg2000::signal(prefix.data())?;
                    (
                        CodecId::Jpeg2000,
                        VideoStreamParams::new(s.width, s.height, s.layout),
                    )
                }
                mxf::Codec::Mpeg2 => {
                    let d = t
                        .picture
                        .as_ref()
                        .ok_or_else(|| bad("missing MPEG-2 picture descriptor"))?;
                    let mut v = VideoStreamParams::new(
                        d.stored_width,
                        d.frame_height(),
                        PixelLayout::YUV420P,
                    );
                    if wedeo_syntax::mpeg12::coded_codec(prefix.data()) != Some(CodecId::Mpeg2video)
                    {
                        return Err(bad("missing MPEG-2 sequence extension at clip start"));
                    }
                    wedeo_syntax::mpeg12::SequenceSignal::refine(&mut v, prefix.data());
                    (CodecId::Mpeg2video, v)
                }
                mxf::Codec::ProRes { profile } => {
                    let d = t
                        .picture
                        .as_ref()
                        .ok_or_else(|| bad("missing ProRes picture descriptor"))?;
                    let tag = prores_tag(profile)?;
                    let (layout, color) = wedeo_syntax::prores::picture_signal(prefix.data(), tag)
                        .ok_or_else(|| bad("invalid ProRes header"))?;
                    let mut v = VideoStreamParams::new(d.stored_width, d.frame_height(), layout);
                    v.color = color;
                    (CodecId::Prores, v)
                }
                _ => unreachable!(),
            };
            if let Some(d) = &t.picture
                && d.aspect_ratio.is_valid()
            {
                let (n, den, _) = reduce(
                    i64::from(d.aspect_ratio.num) * i64::from(video.height),
                    i64::from(d.aspect_ratio.den) * i64::from(video.width),
                    i64::from(i32::MAX),
                );
                video.sar = Rational::new(n, den);
            }
            if let Some(d) = &t.picture {
                color::refine(&mut video.color, d);
            }
            video.avg_frame_rate = edit.invert();
            let delay = if codec == CodecId::Mpeg2video {
                if t.needs_reorder {
                    return Err(Error::unsupported(
                        "mxf",
                        "MPEG-2 B pictures without a presentation index",
                    ));
                }
                // FFmpeg's mxfdec inverts the TemporalOffset table and chooses
                // minus its largest positive offset as the first DTS. MPEG-2
                // without low_delay also has one reference-picture delay.
                let low_delay = wedeo_syntax::mpeg12::units(prefix.data())
                    .find_map(|(_, u)| {
                        (u.first() == Some(&0xb5) && u.get(1).is_some_and(|b| b >> 4 == 1))
                            .then(|| u.get(6).map(|b| b & 0x80 != 0))
                            .flatten()
                    })
                    .unwrap_or(false);
                t.samples
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (i as i64).saturating_sub(s.pts))
                    .max()
                    .unwrap_or(0)
                    .max(i64::from(!low_delay))
            } else {
                0
            };
            for (i, s) in samples.iter().enumerate() {
                rows.push(Row {
                    offset: s.offset,
                    len: s.size as usize,
                    pts: s
                        .pts
                        .checked_sub(start)
                        .ok_or_else(|| bad("invalid picture PTS"))?,
                    dts: i as i64 - delay,
                    duration: 1,
                    key: s.key,
                    frame_klv,
                });
            }
            (codec, StreamParams::Video(video), edit, duration)
        }
        mxf::Codec::Pcm if t.sound_format == mxf::SoundFormat::Pcm => {
            let s = t
                .sound
                .as_ref()
                .ok_or_else(|| bad("missing MXF sound descriptor"))?;
            if !s.sample_rate.is_valid()
                || s.sample_rate.num % s.sample_rate.den != 0
                || !(1..=64).contains(&s.channels)
            {
                return Err(bad("invalid PCM geometry"));
            }
            let rate = s.sample_rate.num / s.sample_rate.den;
            let codec = match s.bits {
                16 => CodecId::PcmS16le,
                24 => CodecId::PcmS24le,
                32 => CodecId::PcmS32le,
                _ => return Err(bad("unsupported MXF PCM depth")),
            };
            let align = s.frame_bytes();
            if align != (s.channels * s.bits / 8) as usize {
                return Err(bad("unsupported MXF block alignment"));
            }
            let tb = Rational::new(1, rate);
            let from = rescale_q(start, edit, tb);
            let stored = i64::try_from(t.stored_sample_frames()).map_err(bad)?;
            let end = if let Some(d) = t.duration.filter(|&d| d >= 0) {
                rescale_q(
                    start
                        .checked_add(d)
                        .ok_or_else(|| bad("invalid material duration"))?,
                    edit,
                    tb,
                )
            } else {
                stored
            };
            if end < from || end > stored {
                return Err(bad("missing declared MXF PCM samples"));
            }
            for c in &t.chunks {
                if c.samples.checked_mul(align as u64) != Some(c.size) {
                    return Err(bad("partial MXF PCM chunk"));
                }
                let base = i64::try_from(c.first_sample).map_err(bad)?;
                let lo = from.max(base);
                let hi = end.min(
                    base.checked_add(i64::try_from(c.samples).map_err(bad)?)
                        .ok_or_else(|| bad("PCM clock overflow"))?,
                );
                let mut at = lo;
                while at < hi {
                    let samples = if frame_klv {
                        hi - at
                    } else {
                        (hi - at).min(i64::from(rate / 25).max(1))
                    };
                    let offset = c
                        .offset
                        .checked_add((at - base) as u64 * align as u64)
                        .ok_or_else(|| bad("PCM range overflow"))?;
                    rows.push(Row {
                        offset,
                        len: usize::try_from(samples).map_err(bad)? * align,
                        pts: at - from,
                        dts: at - from,
                        duration: samples,
                        key: true,
                        frame_klv: frame_klv && at == base && samples as u64 == c.samples,
                    });
                    at += samples;
                }
            }
            let mut p = AudioStreamParams::new(
                rate as u32,
                codec
                    .pcm_sample_format()
                    .ok_or_else(|| bad("missing PCM format"))?,
                ChannelLayout::default_for_count(s.channels),
            );
            p.channel_layout_is_guess = true;
            p.bits_per_coded_sample = s.bits;
            p.block_align = align as u32;
            p.bit_rate = i64::from(rate) * align as i64 * 8;
            (codec, StreamParams::Audio(p), tb, end - from)
        }
        _ => {
            return Err(Error::unsupported(
                "mxf",
                format!("unsupported MXF essence {:?}", t.codec),
            ));
        }
    };
    for r in &rows {
        if r.offset
            .checked_add(r.len as u64)
            .is_none_or(|n| n > source.len)
        {
            return Err(bad("truncated MXF essence"));
        }
    }
    let mut desc = TrackDescriptor::new(id, codec, tb, params);
    desc.duration = duration;
    desc.start_time = Timestamp::new(0);
    if let mxf::Codec::ProRes { profile } = t.codec {
        desc.codec_tag = prores_tag(profile)?;
    }
    Ok((desc, rows))
}
fn prores_tag(profile: Option<u8>) -> Result<u32> {
    Ok(u32::from_be_bytes(*match profile {
        Some(1) => b"apco",
        Some(2) => b"apcs",
        Some(3) => b"apcn",
        Some(4) => b"apch",
        Some(5) => b"ap4h",
        Some(6) => b"ap4x",
        _ => return Err(bad("unspecified ProRes profile")),
    }))
}
impl Demuxer for Movie {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let Some((i, row)) = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| Some((i, *t.rows.get(t.cursor)?)))
            .min_by_key(|(_, r)| r.offset)
        else {
            return Ok(RecvStatus::Eof);
        };
        let (pos, bytes) = self.source.packet(row)?;
        let desc = &self.header.tracks[i];
        let mut p = Packet::new(bytes, desc.id, desc.time_base);
        p.pts = Timestamp::new(row.pts);
        p.dts = Timestamp::new(row.dts);
        p.duration = row.duration;
        p.pos = Some(pos);
        // An open GOP may have no random-access bit in MXF's index even
        // though the elementary picture is intra. Keep conservative index
        // anchors for seeking; attach the coded picture type to the packet.
        let key = if desc.codec_id == CodecId::Mpeg2video {
            wedeo_syntax::mpeg12::units(p.data.data())
                .find_map(|(_, u)| {
                    (u.first() == Some(&0))
                        .then(|| u.get(2).map(|b| (b >> 3) & 7 == 1))
                        .flatten()
                })
                .unwrap_or(row.key)
        } else {
            row.key
        };
        if key {
            p.flags.insert(PacketFlags::KEY);
        }
        self.tracks[i].cursor += 1;
        Ok(RecvStatus::Ready(p))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        for (t, desc) in self.tracks.iter_mut().zip(&self.header.tracks) {
            // mxf_read_seek resolves the file-package edit unit before audio
            // trimming. At 30000/1001 the stored PCM cadence alternates by one sample.
            let tick = target
                .timestamp
                .rescale(target.time_base, t.edit, Rounding::NearInf)
                .rescale(t.edit, desc.time_base, Rounding::NearInf)
                .get()
                .unwrap_or(0);
            t.cursor = t
                .rows
                .partition_point(|r| r.dts.saturating_add(r.duration) <= tick);
            if !t.sync.is_empty() && tick < desc.duration {
                let k = t.sync.partition_point(|&(pts, _)| pts <= tick);
                t.cursor = t.sync[k.saturating_sub(1)].1;
            }
            if t.frame_sound
                && t.rows
                    .get(t.cursor + 1)
                    .is_some_and(|r| r.dts == tick.saturating_add(1))
            {
                t.cursor += 1;
            }
        }
        Ok(())
    }
    fn indexed_decode_seek(&self) -> bool {
        true
    }
    fn seek_for_packet_copy(&mut self, us: i64) -> Result<bool> {
        self.seek(SeekTarget {
            track: None,
            timestamp: Timestamp::new(us),
            time_base: TIME_BASE_Q,
            backward: true,
        })?;
        Ok(true)
    }
}
