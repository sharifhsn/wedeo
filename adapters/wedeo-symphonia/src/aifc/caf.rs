use super::*;

// CAF AppleIMA4 has fixed-size packets. Symphonia 0.5 identifies it as IMA
// WAV and counts its 64-sample packets as single PCM frames.
pub(super) struct CafIma4;
impl DemuxerFactory for CafIma4 {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "caf_ima4",
            long_name: "Core Audio Format (Apple IMA4)",
            extensions: &["caf"],
            mime_types: &["audio/x-caf"],
        }
    }
    fn probe(&self, bytes: &[u8], _: Option<&str>) -> u8 {
        if bytes.starts_with(b"caff\x00\x01")
            && bytes.get(8..20) == Some(b"desc\0\0\0\0\0\0\0\x20")
            && bytes.get(28..32) == Some(b"ima4")
        {
            100
        } else {
            0
        }
    }
    fn open(&self, source: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        let mut source = BufByteSource::new(source);
        let mut desc = [0; 52];
        source.read_exact(&mut desc).map_err(io_error)?;
        if self.probe(&desc, None) == 0 {
            return Err(invalid("invalid CAF description"));
        }
        let word = |i: usize| u32::from_be_bytes(desc[i..i + 4].try_into().unwrap());
        let rate = f64::from_be_bytes(desc[20..28].try_into().unwrap());
        let channels = word(44);
        let align = word(36);
        if !(1.0..=f64::from(i32::MAX)).contains(&rate)
            || !(1..=2).contains(&channels)
            || align != 34 * channels
            || word(40) != 64
        {
            return Err(invalid("invalid CAF IMA4 description"));
        }
        let rate = rate as u32;
        let mut header = ContainerHeader::new("caf");
        let mut data = None;
        let mut table_groups = None;
        let (mut priming, mut remainder) = (0, 0);
        loop {
            let mut tag = [0; 4];
            if source.read(&mut tag[..1]).map_err(io_error)? == 0 {
                break;
            }
            source.read_exact(&mut tag[1..]).map_err(io_error)?;
            let len = source.read_u64be().map_err(io_error)?;
            if len > i64::MAX as u64 && !(tag == *b"data" && len == u64::MAX) {
                return Err(invalid("invalid CAF chunk size"));
            }
            let begin = source.tell();
            match &tag {
                b"data" => {
                    if len < 4 || data.is_some() {
                        return Err(invalid("invalid CAF data chunk"));
                    }
                    source.read_u32be().map_err(io_error)?;
                    let end = if len == u64::MAX {
                        source.size_hint()
                    } else {
                        Some(
                            begin
                                .checked_add(len)
                                .ok_or_else(|| invalid("CAF chunk size overflow"))?,
                        )
                    };
                    data = Some((source.tell(), end));
                    if !source.is_seekable() || len == u64::MAX {
                        break;
                    }
                }
                b"pakt" if len >= 24 => {
                    table_groups = Some(source.read_u64be().map_err(io_error)?);
                    let _valid_frames = source.read_u64be().map_err(io_error)?;
                    priming = source.read_u32be().map_err(io_error)?;
                    remainder = source.read_u32be().map_err(io_error)?;
                    if remainder >= 64 {
                        return Err(Error::unsupported("caf", "invalid IMA4 packet remainder"));
                    }
                }
                b"info" if (4..=1024 * 1024).contains(&len) => {
                    let count = source.read_u32be().map_err(io_error)?;
                    let mut buf = vec![0; len as usize - 4];
                    source.read_exact(&mut buf).map_err(io_error)?;
                    let mut fields = buf.split(|&b| b == 0);
                    for _ in 0..count {
                        let (Some(key), Some(value)) = (fields.next(), fields.next()) else {
                            return Err(invalid("incomplete CAF metadata"));
                        };
                        if !key.is_empty() {
                            header
                                .metadata
                                .set(String::from_utf8_lossy(key), String::from_utf8_lossy(value));
                        }
                    }
                }
                b"pakt" => return Err(invalid("short CAF packet table")),
                _ => {}
            }
            let end = begin
                .checked_add(len)
                .ok_or_else(|| invalid("CAF chunk size overflow"))?;
            source.skip(end - source.tell()).map_err(io_error)?;
        }
        let (start, mut end) = data.ok_or_else(|| invalid("missing CAF data chunk"))?;
        if let Some(count) = table_groups.filter(|&g| g != 0) {
            let tab_end = count
                .checked_mul(u64::from(align))
                .and_then(|n| start.checked_add(n))
                .ok_or_else(|| invalid("CAF packet table size overflow"))?;
            if end.is_some_and(|e| e != tab_end) {
                return Err(invalid("CAF data size disagrees with packet table"));
            }
            end = Some(tab_end);
        }
        if source.is_seekable() {
            source.seek_abs(start).map_err(io_error)?;
        }
        let tb = Rational::new(1, rate as i32);
        let mut ap = AudioStreamParams::new(
            rate,
            SampleFormat::S16,
            ChannelLayout::default_for_count(channels),
        );
        ap.bits_per_coded_sample = 4;
        ap.frame_size = 64;
        ap.block_align = align;
        ap.initial_padding = priming;
        ap.trailing_padding = remainder;
        ap.bit_rate = i64::from(rate) * i64::from(align) * 8 / 64;
        let mut track =
            TrackDescriptor::new(TrackId(0), CodecId::AdpcmImaQt, tb, StreamParams::Audio(ap));
        track.codec_tag = u32::from_be_bytes(*b"ima4");
        if let Some(end) = end {
            let groups = end
                .checked_sub(start)
                .ok_or_else(|| invalid("invalid CAF data size"))?
                / u64::from(align);
            let frames = groups
                .checked_mul(64)
                .and_then(|n| n.checked_sub(u64::from(priming) + u64::from(remainder)))
                .and_then(|n| i64::try_from(n).ok())
                .ok_or_else(|| invalid("invalid CAF sample count"))?;
            track.nb_frames = Some(groups * 64);
            track.duration = frames;
            header.duration = Some(rescale_q(frames, tb, TIME_BASE_Q));
        }
        header.start_time = Timestamp::new(0);
        header.tracks.push(track);
        Ok(Box::new(Reader {
            source,
            header,
            start,
            end,
            align,
            frames: 64,
            priming,
            remainder,
            packet_size: align as usize,
            health: StreamHealth::new(),
        }))
    }
}
