//! Raw AC-3 syncframes, sample-domain decoding and standalone packet copy.
mod blocks;
mod encoder;
mod noise;
use std::{
    io::{self, Read},
    sync::Arc,
};
use wedeo_core::*;
use wedeo_syntax::ac3::{Config, Header};

const CLOCK: Rational = Rational::new(1, 90000);
fn bad(reason: &'static str) -> Error {
    Error::invalid_data("ac3", reason)
}
fn io_error(err: io::Error) -> Error {
    Error::io("ac3", &err)
}
// ID3v2 sizes are synchsafe: the high bit of every size octet is zero.
fn id3_body(tag: &[u8]) -> Option<usize> {
    let head = tag.get(..10)?;
    if &head[..3] != b"ID3"
        || !(2..=4).contains(&head[3])
        || head[6..10].iter().any(|b| b & 128 != 0)
    {
        return None;
    }
    let n = head[6..10]
        .iter()
        .fold(0usize, |n, b| (n << 7) | usize::from(*b));
    Some(
        n + if head[3] == 4 && head[5] & 16 != 0 {
            10
        } else {
            0
        },
    )
}
fn read_frame(src: &mut BufByteSource) -> Result<Option<(Header, Packet)>> {
    let (pos, head) = loop {
        let pos = src.tell();
        let mut head = [0; 8];
        if src.read(&mut head[..1]).map_err(io_error)? == 0 {
            return Ok(None);
        }
        src.read_exact(&mut head[1..]).map_err(io_error)?;
        if head.starts_with(b"ID3") {
            let mut tag = [0; 10];
            tag[..8].copy_from_slice(&head);
            src.read_exact(&mut tag[8..]).map_err(io_error)?;
            src.skip(id3_body(&tag).ok_or_else(|| bad("invalid ID3 tag size"))? as u64)
                .map_err(io_error)?;
            continue;
        }
        if head.starts_with(b"TAG") && src.size_hint() == Some(pos + 128) {
            return Ok(None);
        }
        break (pos, head);
    };
    let h = Header::parse(&head)?;
    let mut data = vec![0; h.bytes];
    data[..8].copy_from_slice(&head);
    src.read_exact(&mut data[8..]).map_err(io_error)?;
    let mut p = Packet::new(Buffer::from_slice(&data), TrackId(0), CLOCK);
    p.pos = Some(pos);
    p.duration = 1536 * 90000 / i64::from(h.config.rate());
    p.flags |= PacketFlags::KEY;
    Ok(Some((h, p)))
}
struct Reader {
    source: BufByteSource,
    header: ContainerHeader,
    config: Config,
    first: Option<Packet>,
    index: Vec<(i64, u64)>,
    next_dts: i64,
    health: StreamHealth,
}
impl Reader {
    fn open(source: Box<dyn ByteSource>) -> Result<Self> {
        let mut source = BufByteSource::new(source);
        let (h, first) = read_frame(&mut source)?.ok_or_else(|| bad("empty AC-3 source"))?;
        let mut header = ContainerHeader::new("ac3");
        let mut track = TrackDescriptor::new(
            TrackId(0),
            CodecId::Ac3,
            CLOCK,
            StreamParams::Audio(h.config.params()),
        );
        header.start_time = Timestamp::new(0);
        let start = first.pos.unwrap_or(0);
        if let Some(size) = source
            .size_hint()
            .and_then(|s| s.checked_sub(start))
            .and_then(|s| i64::try_from(s).ok())
        {
            track.duration =
                wedeo_core::time::rescale(size, 8 * 90000, i64::from(h.config.bitrate()));
            header.duration = Some(rescale_q(track.duration, CLOCK, TIME_BASE_Q));
        }
        header.tracks.push(track);
        Ok(Self {
            source,
            header,
            config: h.config,
            first: Some(first),
            index: vec![(0, start)],
            next_dts: 0,
            health: StreamHealth::new(),
        })
    }
    fn next_packet(&mut self) -> Result<Option<Packet>> {
        let mut pkt = if let Some(pkt) = self.first.take() {
            pkt
        } else {
            let Some((h, p)) = read_frame(&mut self.source)? else {
                return Ok(None);
            };
            if h.config.rate() != self.config.rate()
                || h.config.mode != self.config.mode
                || h.config.lfe != self.config.lfe
            {
                return Err(Error::unsupported(
                    "ac3",
                    "stream signal parameters changed",
                ));
            }
            p
        };
        if self.source.is_seekable() && self.index.last().is_none_or(|v| v.0 < self.next_dts) {
            self.index.push((self.next_dts, pkt.pos.unwrap()));
        }
        pkt.pts = Timestamp::new(self.next_dts);
        pkt.dts = pkt.pts;
        self.next_dts += pkt.duration;
        Ok(Some(pkt))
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
        Ok(self
            .next_packet()?
            .map_or(RecvStatus::Eof, RecvStatus::Ready))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.source.is_seekable() {
            return Err(Error::not_seekable("ac3", "forward-only stream"));
        }
        let wanted = target
            .timestamp
            .get()
            .ok_or_else(|| bad("missing seek timestamp"))?;
        let wanted = if target.time_base.is_valid() {
            rescale_q(wanted, target.time_base, CLOCK)
        } else {
            wanted
        };
        let i = self
            .index
            .partition_point(|&(ts, _)| ts <= wanted)
            .saturating_sub(1);
        let (start, pos) = self.index[i];
        self.source.seek_abs(pos).map_err(io_error)?;
        self.next_dts = start;
        self.first = None;
        while let Some(pkt) = self.next_packet()? {
            let pts = pkt.pts.raw();
            if pts >= wanted || (target.backward && pts + pkt.duration > wanted) {
                self.next_dts = pts;
                self.first = Some(pkt);
                break;
            }
        }
        Ok(())
    }
}
pub(crate) struct Ac3Decoder {
    edit: Option<(i64, EditSegment)>,
    state: Box<oxideav_ac3::audblk::Ac3State>,
    noise: noise::Dither,
    ctx: CodecContext,
    pending: Option<Packet>,
    eos: bool,
    health: StreamHealth,
}
impl Ac3Decoder {
    pub fn new(track: &TrackDescriptor, ctx: CodecContext) -> Self {
        Self {
            edit: track.single_media_edit(),
            state: Box::default(),
            noise: noise::Dither::default(),
            ctx,
            pending: None,
            eos: false,
            health: StreamHealth::new(),
        }
    }
    fn decode(&mut self, p: &Packet) -> Result<AudioBlock> {
        let data = p.data.data();
        let h = Header::parse(data)?;
        if data.len() != h.bytes {
            return Err(bad("expected one complete AC-3 syncframe"));
        }
        let raw = h.canonical(data)?;
        if !oxideav_ac3::crc::verify_ac3_syncframe(&raw, raw.len()).all_ok() {
            return Err(Error::corrupt("ac3", "syncframe CRC mismatch"));
        }
        let si = oxideav_ac3::syncinfo::parse(&raw)
            .map_err(|e| Error::invalid_data("ac3", e.to_string()))?;
        let bsi = oxideav_ac3::bsi::parse(&raw[5..])
            .map_err(|e| Error::invalid_data("ac3", e.to_string()))?;
        let layout = h.config.layout();
        let ch = layout.nb_channels as usize;
        let mut decoded = vec![0f32; 1536 * ch];
        blocks::decode_frame(
            &mut self.state,
            &mut self.noise,
            &si,
            &bsi,
            &raw,
            &mut decoded,
        )
        .map_err(|e| Error::invalid_data("ac3", e.to_string()))?;
        let map = oxideav_ac3::wave_order::wave_to_bitstream_map(bsi.acmod, bsi.lfeon);
        let mut planes = Vec::with_capacity(ch);
        for &src in &map[..ch] {
            let mut plane = self.ctx.pool.acquire_reused(1536 * 4);
            let bytes = plane
                .try_data_mut()
                .ok_or_else(|| Error::internal("ac3", "unwritable output"))?;
            for (sample, frame) in bytes
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(decoded.chunks_exact(ch))
            {
                *sample = frame[src as usize].to_ne_bytes();
            }
            planes.push(plane);
        }
        let mut out = AudioBlock::new(
            planes,
            1536,
            SampleFormat::F32Planar,
            h.config.rate(),
            layout,
        );
        out.pts = p.pts;
        out.time_base = p.time_base;
        out.duration = p.duration;
        let (mut start, mut end) = crate::decoder::extract_sample_trim(p);
        let samples = Rational::new(1, h.config.rate() as i32);
        if let (Some((delay, edit)), Some(pts)) = (self.edit, p.pts.get()) {
            let first = rescale_q(edit.media_time.raw(), edit.time_base, p.time_base);
            let stop = rescale_q(
                edit.media_time.raw().saturating_add(edit.duration),
                edit.time_base,
                p.time_base,
            );
            start = start.max(
                rescale_q(first.saturating_sub(pts), p.time_base, samples).clamp(0, 1536) as usize,
            );
            // For a leading empty edit the MP4 demuxer resolves the
            // terminal discard in presentation ticks (as in mov.c).
            if delay == 0 || pts >= stop {
                end = end.max(
                    1536 - rescale_q(stop.saturating_sub(pts), p.time_base, samples).clamp(0, 1536)
                        as usize,
                );
            }
            out.pts = Timestamp::new(pts.saturating_sub(first).saturating_add(rescale_q(
                delay,
                edit.time_base,
                p.time_base,
            )));
        }
        if start != 0
            && let Some(pts) = out.pts.get()
        {
            out.pts = Timestamp::new(pts.saturating_add(rescale_q(
                start.min(1536) as i64,
                samples,
                p.time_base,
            )));
        }
        if start != 0 || end != 0 {
            crate::decoder::trim_audio_block(&mut out, start, end);
            out.duration = rescale_q(
                i64::from(out.nb_samples),
                Rational::new(1, h.config.rate() as i32),
                p.time_base,
            );
        }
        crate::decoder::propagate_non_trim_side_data(p, &mut out);
        Ok(out)
    }
}
impl Decoder for Ac3Decoder {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.pending.is_some() {
            return Ok(SendStatus::Full);
        }
        self.pending = p.cloned();
        self.eos = p.is_none();
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(p) = self.pending.take() {
            match self.decode(&p) {
                Ok(b) if b.nb_samples > 0 => return Ok(RecvStatus::Ready(MediaUnit::Audio(b))),
                Ok(_) => {}
                Err(e) => {
                    *self.state = Default::default();
                    self.noise = noise::Dither::default();
                    self.health.record(HealthEvent {
                        track: p.track_id,
                        pts: p.pts,
                        byte_offset: p.pos,
                        kind: HealthIssue::CorruptSyntax,
                        detail: "invalid AC-3 syncframe",
                    });
                    if self.ctx.error_policy == ErrorPolicy::Strict {
                        return Err(e);
                    }
                }
            }
        }
        Ok(if self.eos {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        *self.state = Default::default();
        self.noise = noise::Dither::default();
        self.eos = false;
        self.pending = None;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
struct Factory;
impl DemuxerFactory for Factory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "ac3",
            long_name: "Raw Dolby Digital",
            extensions: &["ac3"],
            mime_types: &["audio/ac3"],
        }
    }
    fn probe(&self, b: &[u8], ext: Option<&str>) -> u8 {
        let b = if let Some(n) = id3_body(b) {
            match b.get(10 + n..) {
                Some(tail) => tail,
                None if ext == Some("ac3") => return 65,
                None => return 0,
            }
        } else {
            b
        };
        let Ok(h) = Header::parse(b) else {
            return 0;
        };
        if b.get(h.bytes..)
            .is_some_and(|tail| Header::parse(tail).is_ok())
        {
            return 95;
        }
        if b.len() >= h.bytes || ext == Some("ac3") {
            70
        } else {
            15
        }
    }
    fn open(&self, src: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::open(src)?))
    }
}
struct Writer {
    sink: Box<dyn ByteSink>,
    id: Option<TrackId>,
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("one AC-3 track required"));
        };
        if self.id.is_some() || t.codec_id != CodecId::Ac3 {
            return Err(bad("expected one AC-3 track"));
        }
        self.id = Some(t.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.id != Some(p.track_id) || Header::parse(p.data.data())?.bytes != p.len() {
            return Err(bad("invalid output syncframe"));
        }
        self.sink.write_all(p.data.data()).map_err(io_error)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(io_error)
    }
}
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "ac3",
            long_name: "Raw Dolby Digital",
            extensions: &["ac3"],
            mime_types: &["audio/ac3"],
            default_audio: CodecId::Ac3,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer { sink, id: None }))
    }
}
pub(crate) fn register(r: &mut Registry) {
    r.register_demuxer(Arc::new(Factory));
    r.register_encoder(Arc::new(encoder::Factory));
    r.register_muxer(Arc::new(Factory));
}
