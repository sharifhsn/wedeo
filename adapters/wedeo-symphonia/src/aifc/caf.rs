use super::*;

// Fixed-size CAF audio packets. Symphonia 0.5 identifies it as IMA
// WAV and counts its 64-sample packets as single PCM frames.
pub(super) struct CafIma4;
impl DemuxerFactory for CafIma4 {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "caf_ima4",
            long_name: "Core Audio Format (PCM and ADPCM)",
            extensions: &["caf"],
            mime_types: &["audio/x-caf"],
        }
    }
    fn probe(&self, bytes: &[u8], _: Option<&str>) -> u8 {
        let word = |i| {
            bytes
                .get(i..i + 4)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_be_bytes)
        };
        let pcm = bytes.get(28..32) == Some(b"lpcm")
            && word(40) == Some(1)
            && matches!(word(44), Some(1..=64))
            && matches!(
                (word(32), word(48)),
                (Some(0 | 2), Some(8 | 16 | 24 | 32)) | (Some(1 | 3), Some(32 | 64))
            );
        if bytes.starts_with(b"caff\x00\x01")
            && bytes.get(8..20) == Some(b"desc\0\0\0\0\0\0\0\x20")
            && (pcm
                || matches!(
                    bytes.get(28..32),
                    Some(b"ima4" | b"ms\x00\x02" | b"ms\x00\x11")
                ))
        {
            100
        } else {
            0
        }
    }
    fn open(&self, source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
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
        let (codec, frames, bits, format, expected_align) = match &desc[28..32] {
            b"ima4" => (
                CodecId::AdpcmImaQt,
                64,
                4,
                SampleFormat::S16,
                34 * channels.min(2),
            ),
            b"ms\x00\x02" | b"ms\x00\x11" => {
                let id = if desc[31] == 2 {
                    CodecId::AdpcmMs
                } else {
                    CodecId::AdpcmImaWav
                };
                let mut a = AudioStreamParams::new(
                    rate as u32,
                    SampleFormat::S32,
                    ChannelLayout::default_for_count(channels),
                );
                a.bits_per_coded_sample = word(48);
                a.block_align = align;
                let block = wedeo_syntax::adpcm::WavBlock::from_audio(id, &a)?.unwrap();
                (
                    id,
                    block.frames_per_block() as u32,
                    word(48),
                    SampleFormat::S32,
                    align,
                )
            }
            b"lpcm" => {
                let bits = word(48);
                let (id, fmt) = match (bits, word(32)) {
                    (8, 0 | 2) => (CodecId::PcmS8, SampleFormat::U8),
                    (16, 0) => (CodecId::PcmS16be, SampleFormat::S16),
                    (16, 2) => (CodecId::PcmS16le, SampleFormat::S16),
                    (24, 0) => (CodecId::PcmS24be, SampleFormat::S32),
                    (24, 2) => (CodecId::PcmS24le, SampleFormat::S32),
                    (32, 0) => (CodecId::PcmS32be, SampleFormat::S32),
                    (32, 2) => (CodecId::PcmS32le, SampleFormat::S32),
                    (32, 1) => (CodecId::PcmF32be, SampleFormat::F32),
                    (32, 3) => (CodecId::PcmF32le, SampleFormat::F32),
                    (64, 1) => (CodecId::PcmF64be, SampleFormat::F64),
                    (64, 3) => (CodecId::PcmF64le, SampleFormat::F64),
                    _ => return Err(invalid("invalid CAF PCM description")),
                };
                (
                    id,
                    1,
                    bits,
                    fmt,
                    channels
                        .checked_mul(bits / 8)
                        .ok_or_else(|| invalid("CAF PCM block size overflow"))?,
                )
            }
            _ => return Err(invalid("unsupported fixed-size CAF codec")),
        };
        if !(1.0..=f64::from(i32::MAX)).contains(&rate)
            || !(1..=64).contains(&channels)
            || (frames > 1 && channels > 2)
            || align != expected_align
            || word(40) != frames
        {
            return Err(invalid("invalid fixed-size CAF description"));
        }
        let mut layout = ChannelLayout::default_for_count(channels);
        let mut inferred_layout = true;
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
                    let payload_start = source.tell();
                    data = Some((payload_start, end));
                    // A finite pipe may put its trim table after all media.
                    // Recover it before PCM emission. Keep original offsets
                    // via a sparse prefix; live unknown-length CAF has no trailer.
                    #[cfg(not(target_arch = "wasm32"))]
                    if frames > 1
                        && !source.is_seekable()
                        && table_groups.is_none()
                        && len != u64::MAX
                    {
                        let mut tmp = tempfile::tempfile().map_err(io_error)?;
                        tmp.seek(SeekFrom::Start(payload_start)).map_err(io_error)?;
                        io::copy(&mut source, &mut tmp).map_err(io_error)?;
                        tmp.rewind().map_err(io_error)?;
                        source =
                            BufByteSource::new(Box::new(wedeo_core::FileSource::from_file(tmp)));
                        source.seek_abs(payload_start).map_err(io_error)?;
                    }
                    if !source.is_seekable() || len == u64::MAX {
                        break;
                    }
                }
                b"pakt" if len >= 24 => {
                    table_groups = Some(source.read_u64be().map_err(io_error)?);
                    let _valid_frames = source.read_u64be().map_err(io_error)?;
                    priming = source.read_u32be().map_err(io_error)?;
                    remainder = source.read_u32be().map_err(io_error)?;
                    if remainder >= frames {
                        return Err(Error::unsupported("caf", "invalid CAF packet remainder"));
                    }
                }
                b"chan" if (12..=12 + 20 * u64::from(channels)).contains(&len) => {
                    let mut data = vec![0; len as usize];
                    source.read_exact(&mut data).map_err(io_error)?;
                    if let Some(declared) = wedeo_syntax::apple_channels::read(&data, channels) {
                        layout = declared;
                        inferred_layout = false;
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
        if source.is_seekable() && &desc[28..32] == b"lpcm" && codec != CodecId::PcmS8 {
            source.seek_abs(0).map_err(io_error)?;
            let mut demux = crate::demuxer::SymphoniaDemuxer::open(Box::new(source), policy)?;
            demux.set_container_layout((!inferred_layout).then_some(layout));
            return Ok(Box::new(demux));
        }
        let tb = Rational::new(1, rate as i32);
        let mut ap = AudioStreamParams::new(rate, format, layout);
        ap.channel_layout_is_guess = inferred_layout;
        ap.bits_per_coded_sample = bits;
        ap.frame_size = frames;
        ap.block_align = align;
        ap.initial_padding = priming;
        ap.trailing_padding = remainder;
        ap.bit_rate = i64::from(rate) * i64::from(align) * 8 / i64::from(frames);
        let mut track = TrackDescriptor::new(TrackId(0), codec, tb, StreamParams::Audio(ap));
        track.codec_tag = word(28);
        if let Some(end) = end {
            let groups = end
                .checked_sub(start)
                .ok_or_else(|| invalid("invalid CAF data size"))?
                / u64::from(align);
            let duration = groups
                .checked_mul(u64::from(frames))
                .and_then(|n| n.checked_sub(u64::from(priming) + u64::from(remainder)))
                .and_then(|n| i64::try_from(n).ok())
                .ok_or_else(|| invalid("invalid CAF sample count"))?;
            track.nb_frames = Some(groups * u64::from(frames));
            track.duration = duration;
            header.duration = Some(rescale_q(duration, tb, TIME_BASE_Q));
        }
        header.start_time = Timestamp::new(0);
        header.tracks.push(track);
        Ok(Box::new(Reader {
            source,
            header,
            start,
            end,
            align,
            frames,
            priming,
            remainder,
            packet_size: if frames > 1 {
                align as usize
            } else {
                (4096 / align).max(1) as usize * align as usize
            },
            health: StreamHealth::new(),
        }))
    }
}
