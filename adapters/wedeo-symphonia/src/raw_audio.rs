//! Indexed access to self-framing audio. Keep the container clock independent
//! of decoded sampling rate for FFmpeg-compatible elementary stream timestamps.
use std::io::Read;
use wedeo_core::*;
pub(crate) trait FrameInfo: Sized + Send {
    const CODEC: CodecId;
    const CLOCK: Rational;
    fn samples(&self) -> i64;
    fn parse(data: &[u8]) -> Result<Self>;
    fn bytes(&self) -> usize;
    fn rate(&self) -> u32;
    fn bitrate(&self) -> u32;
    fn params(&self) -> AudioStreamParams;
    fn same_signal(&self, other: &Self) -> bool;
    fn dependent(&self) -> bool {
        false
    }
    fn unit_params(&self, _: &Packet) -> Result<AudioStreamParams> {
        Ok(self.params())
    }
}
impl FrameInfo for wedeo_syntax::ac3::Header {
    const CODEC: CodecId = CodecId::Ac3;
    const CLOCK: Rational = Rational::new(1, 90000);
    fn samples(&self) -> i64 {
        1536
    }
    fn parse(d: &[u8]) -> Result<Self> {
        Self::parse(d)
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn rate(&self) -> u32 {
        self.config.rate()
    }
    fn bitrate(&self) -> u32 {
        self.config.bitrate()
    }
    fn params(&self) -> AudioStreamParams {
        self.config.params()
    }
    fn same_signal(&self, h: &Self) -> bool {
        self.rate() == h.rate()
            && self.config.mode == h.config.mode
            && self.config.lfe == h.config.lfe
    }
}
// ID3v2 sizes are synchsafe: the high bit of every size octet is zero.
pub(crate) fn id3_body(tag: &[u8]) -> Option<usize> {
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
pub(crate) fn read_frame<H: FrameInfo>(
    src: &mut BufByteSource,
    mut metadata: Option<&mut Metadata>,
) -> Result<Option<(H, Packet)>> {
    let (pos, head) = loop {
        let pos = src.tell();
        let mut head = [0; 8];
        if src
            .read(&mut head[..1])
            .map_err(|e| Error::io(H::CODEC.name(), &e))?
            == 0
        {
            return Ok(None);
        }
        src.read_exact(&mut head[1..])
            .map_err(|e| Error::io(H::CODEC.name(), &e))?;
        if head.starts_with(b"ID3") {
            let mut tag = [0; 10];
            tag[..8].copy_from_slice(&head);
            src.read_exact(&mut tag[8..])
                .map_err(|e| Error::io(H::CODEC.name(), &e))?;
            let size = id3_body(&tag)
                .ok_or_else(|| Error::invalid_data(H::CODEC.name(), "invalid ID3 size"))?;
            if matches!(H::CODEC, CodecId::Mp2 | CodecId::Mp3)
                && let Some(meta) = metadata.as_deref_mut()
                && size <= 16 * 1024 * 1024
            {
                let mut bytes = tag.to_vec();
                bytes.resize(10 + size, 0);
                src.read_exact(&mut bytes[10..])
                    .map_err(|e| Error::io(H::CODEC.name(), &e))?;
                let mut builder = symphonia::core::meta::MetadataBuilder::new();
                symphonia_metadata::id3v2::read_id3v2(
                    &mut symphonia::core::io::BufReader::new(&bytes),
                    &mut builder,
                )
                .map_err(|e| Error::invalid_data(H::CODEC.name(), e.to_string()))?;
                for (key, value) in crate::metadata::convert_metadata(&builder.metadata()).iter() {
                    meta.set(key, value);
                }
            } else {
                src.skip(size as u64)
                    .map_err(|e| Error::io(H::CODEC.name(), &e))?;
            }
            continue;
        }
        if head.starts_with(b"TAG") {
            // ID3v1 has fixed size, including on a pipe with no length hint.
            // Read the rest so that a partial tag remains distinguishable
            // from clean EOF, and allow a following MPEG stream to continue.
            let mut trailer = [0; 120];
            src.read_exact(&mut trailer)
                .map_err(|e| Error::io(H::CODEC.name(), &e))?;
            continue;
        }
        break (pos, head);
    };
    let h = H::parse(&head)?;
    let mut data = vec![0; h.bytes()];
    data[..8].copy_from_slice(&head);
    src.read_exact(&mut data[8..])
        .map_err(|e| Error::io(H::CODEC.name(), &e))?;
    let mut p = Packet::new(Buffer::from_slice(&data), TrackId(0), H::CLOCK);
    p.pos = Some(pos);
    p.duration = h.samples() * i64::from(H::CLOCK.den) / i64::from(h.rate());
    p.flags |= PacketFlags::KEY;
    Ok(Some((h, p)))
}
fn read_unit<H: FrameInfo>(
    src: &mut BufByteSource,
    pending: &mut Option<(H, Packet)>,
    meta: Option<&mut Metadata>,
) -> Result<Option<(H, Packet)>> {
    let part = if let Some(v) = pending.take() {
        Some(v)
    } else {
        read_frame::<H>(src, meta)?
    };
    let Some((h, mut first)) = part else {
        return Ok(None);
    };
    if H::CODEC != CodecId::Eac3 {
        return Ok(Some((h, first)));
    }
    if h.dependent() {
        return Err(Error::invalid_data("eac3", "orphan dependent substream"));
    }
    let mut joined = Vec::new();
    let mut count = 0;
    while let Some((next, p)) = read_frame::<H>(src, None)? {
        if !next.dependent() {
            *pending = Some((next, p));
            break;
        }
        if next.rate() != h.rate() || next.samples() != h.samples() || count == 8 {
            return Err(Error::invalid_data(
                "eac3",
                "inconsistent dependent substream",
            ));
        }
        if joined.is_empty() {
            joined.extend_from_slice(first.data.data());
        }
        joined.extend_from_slice(p.data.data());
        count += 1;
    }
    if !joined.is_empty() {
        first.data = Buffer::from_slice(&joined);
    }
    Ok(Some((h, first)))
}
/// Follow the default MPEG packet index, retaining the last complete frame
/// at or before the request. Decoder reservoir preroll is a playback concern.
pub(super) fn copy_anchor(
    movie_us: i64,
    mut next: impl FnMut() -> Result<Option<Packet>>,
) -> Result<Option<Packet>> {
    let Some(mut p) = next()? else {
        return Ok(None);
    };
    while p.dts.raw().saturating_add(p.duration) <= rescale_q(movie_us, TIME_BASE_Q, p.time_base) {
        let Some(following) = next()? else { break };
        p = following;
    }
    Ok(Some(p))
}
pub(crate) struct Reader<H: FrameInfo> {
    source: BufByteSource,
    header: ContainerHeader,
    config: H,
    lookahead: Option<(H, Packet)>,
    first: Option<Packet>,
    index: Vec<(i64, u64)>,
    next_dts: i64,
    trim_until: Option<i64>,
    health: StreamHealth,
}
impl<H: FrameInfo> Reader<H> {
    pub(crate) fn open(source: Box<dyn ByteSource>) -> Result<Self> {
        let mut source = BufByteSource::new(source);
        let mut metadata = Metadata::new();
        let mut lookahead = None;
        let (h, first) = read_unit::<H>(&mut source, &mut lookahead, Some(&mut metadata))?
            .ok_or_else(|| Error::invalid_data(H::CODEC.name(), "empty audio source"))?;
        let mut header = ContainerHeader::new(H::CODEC.name());
        header.metadata = metadata;
        let mut track = TrackDescriptor::new(
            TrackId(0),
            H::CODEC,
            H::CLOCK,
            StreamParams::Audio(h.unit_params(&first)?),
        );
        header.start_time = Timestamp::new(0);
        let start = first.pos.unwrap_or(0);
        if let Some(size) = source
            .size_hint()
            .and_then(|s| s.checked_sub(start))
            .and_then(|s| i64::try_from(s).ok())
        {
            track.duration = wedeo_core::time::rescale(
                size,
                8 * i64::from(H::CLOCK.den),
                track
                    .params
                    .audio()
                    .map_or(i64::from(h.bitrate()), |a| a.bit_rate.max(1)),
            );
            header.duration = Some(rescale_q(track.duration, H::CLOCK, TIME_BASE_Q));
        }
        header.tracks.push(track);
        Ok(Self {
            source,
            header,
            config: h,
            lookahead,
            first: Some(first),
            index: vec![(0, start)],
            next_dts: 0,
            trim_until: None,
            health: StreamHealth::new(),
        })
    }
    fn next_packet(&mut self) -> Result<Option<Packet>> {
        let mut pkt = if let Some(pkt) = self.first.take() {
            pkt
        } else {
            let Some((h, p)) = read_unit::<H>(&mut self.source, &mut self.lookahead, None)? else {
                return Ok(None);
            };
            if !h.same_signal(&self.config) {
                return Err(Error::unsupported(
                    H::CODEC.name(),
                    "stream signal parameters changed",
                ));
            }
            p
        };
        if self.source.is_seekable() && self.index.last().is_none_or(|v| v.0 < self.next_dts) {
            self.index.push((self.next_dts, pkt.pos.unwrap()));
        }
        if let Some(target) = self.trim_until {
            let n = rescale_q(
                (target - self.next_dts).clamp(0, pkt.duration),
                H::CLOCK,
                Rational::new(1, self.config.rate() as i32),
            );
            if n > 0 {
                pkt.side_data.push(SideData::SampleTrim {
                    skip_start: n as u32,
                    skip_end: 0,
                });
            }
            if target < self.next_dts.saturating_add(pkt.duration) {
                self.trim_until = None;
            }
        }
        pkt.pts = Timestamp::new(self.next_dts);
        pkt.dts = pkt.pts;
        self.next_dts += pkt.duration;
        Ok(Some(pkt))
    }
}
impl<H: FrameInfo> Demuxer for Reader<H> {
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
    fn indexed_decode_seek(&self) -> bool {
        true
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        let target = rescale_q(movie_us, TIME_BASE_Q, H::CLOCK);
        if target < self.next_dts {
            if !self.source.is_seekable() {
                return Ok(false);
            }
            let i = self
                .index
                .partition_point(|&(ts, _)| ts <= target)
                .saturating_sub(1);
            let (pts, pos) = self.index[i];
            self.source
                .seek_abs(pos)
                .map_err(|e| Error::io(H::CODEC.name(), &e))?;
            self.next_dts = pts;
            self.first = None;
            self.lookahead = None;
        }
        self.trim_until = None;
        let Some(selected) = copy_anchor(movie_us, || self.next_packet())? else {
            return Ok(true);
        };
        self.next_dts = selected.dts.raw();
        self.first = Some(selected);
        Ok(true)
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.source.is_seekable() {
            return Err(Error::not_seekable(H::CODEC.name(), "forward-only stream"));
        }
        let wanted = target
            .timestamp
            .get()
            .ok_or_else(|| Error::invalid_argument(H::CODEC.name(), "missing seek timestamp"))?;
        let wanted = if target.time_base.is_valid() {
            rescale_q(wanted, target.time_base, H::CLOCK)
        } else {
            wanted
        };
        self.trim_until = None;
        let primer = matches!(H::CODEC, CodecId::Mp2 | CodecId::Mp3) && target.backward;
        let preroll_frames = if H::CODEC == CodecId::Mp3 { 32 } else { 1 };
        let seek_tick = if primer {
            wanted
                .saturating_sub(
                    preroll_frames * self.config.samples() * i64::from(H::CLOCK.den)
                        / i64::from(self.config.rate()),
                )
                .max(0)
        } else {
            wanted
        };
        let i = self
            .index
            .partition_point(|&(ts, _)| ts <= seek_tick)
            .saturating_sub(1);
        let (start, pos) = self.index[i];
        self.source
            .seek_abs(pos)
            .map_err(|e| Error::io(H::CODEC.name(), &e))?;
        self.next_dts = start;
        self.first = None;
        self.lookahead = None;
        while let Some(pkt) = self.next_packet()? {
            let pts = pkt.pts.raw();
            if pts >= seek_tick || (target.backward && pts + pkt.duration > seek_tick) {
                self.next_dts = pts;
                self.first = Some(pkt);
                if primer {
                    self.trim_until = Some(wanted.max(0));
                }
                break;
            }
        }
        Ok(())
    }
}
