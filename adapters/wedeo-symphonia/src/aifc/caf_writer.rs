//! CAF writes packet sizes in a trailing pakt chunk (libavformat/cafenc.c).
use std::io::SeekFrom;
use wedeo_core::*;
pub(super) struct Factory;
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "caf",
            long_name: "Core Audio Format",
            extensions: &["caf"],
            mime_types: &["audio/x-caf"],
            default_audio: CodecId::PcmS16be,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer { sink, state: None }))
    }
}
struct State {
    id: TrackId,
    codec: CodecId,
    block: u32,
    align: u32,
    rate: u32,
    start: u64,
    fixed_table: Option<u64>,
    bytes: u64,
    packets: u64,
    frames: u64,
    sizes: Vec<u8>,
    priming: u32,
    remainder: u32,
}
struct Writer {
    sink: Box<dyn ByteSink>,
    state: Option<State>,
}
fn io(e: std::io::Error) -> Error {
    Error::io("caf", &e)
}
fn bad(s: &'static str) -> Error {
    Error::invalid_data("caf", s)
}
fn variable(out: &mut Vec<u8>, value: u32) {
    for shift in [28, 21, 14, 7] {
        if value >> shift != 0 {
            out.push((value >> shift) as u8 | 128);
        }
    }
    out.push((value & 127) as u8);
}
fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend(tag);
    out.extend((data.len() as u64).to_be_bytes());
    out.extend(data);
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("expected one audio track"));
        };
        let a = t.params.audio().ok_or_else(|| bad("expected audio"))?;
        let ch = a.channel_layout.nb_channels;
        if self.state.is_some() || a.sample_rate == 0 || ch == 0 || ch > 64 {
            return Err(bad("invalid signal or duplicate header"));
        }
        use CodecId as C;
        let (tag, flags, align, block, bits) = match t.codec_id {
            C::Alac => {
                if !self.sink.is_seekable() {
                    return Err(Error::not_seekable(
                        "caf",
                        "variable-size ALAC packets need a seekable CAF output",
                    ));
                }
                let c = wedeo_syntax::alac::magic_cookie(&a.extradata)?;
                (
                    b"alac",
                    0,
                    0,
                    u32::from_be_bytes(c[..4].try_into().unwrap()),
                    0,
                )
            }
            C::AdpcmMs | C::AdpcmImaWav => {
                let b = wedeo_syntax::adpcm::WavBlock::from_audio(t.codec_id, a)?.unwrap();
                (
                    if t.codec_id == C::AdpcmMs {
                        b"ms\x00\x02"
                    } else {
                        b"ms\x00\x11"
                    },
                    0,
                    b.block_bytes() as u32,
                    b.frames_per_block() as u32,
                    a.bits_per_coded_sample,
                )
            }
            C::AdpcmImaQt => (b"ima4", 0, 34 * ch, 64, 4),
            C::PcmAlaw => (b"alaw", 0, ch, 1, 8),
            C::PcmMulaw => (b"ulaw", 0, ch, 1, 8),
            id => {
                let (width, float, little) = match id {
                    C::PcmS8 => (1, false, false),
                    C::PcmS16be => (2, false, false),
                    C::PcmS16le => (2, false, true),
                    C::PcmS24be => (3, false, false),
                    C::PcmS24le => (3, false, true),
                    C::PcmS32be => (4, false, false),
                    C::PcmS32le => (4, false, true),
                    C::PcmF32be => (4, true, false),
                    C::PcmF32le => (4, true, true),
                    C::PcmF64be => (8, true, false),
                    C::PcmF64le => (8, true, true),
                    _ => return Err(Error::unsupported("caf", "unsupported CAF audio codec")),
                };
                (
                    b"lpcm",
                    u32::from(float) | u32::from(little) << 1,
                    width * ch,
                    1,
                    width * 8,
                )
            }
        };
        if block == 0 {
            return Err(bad("invalid packet frame count"));
        }
        let mut header = b"caff\0\x01\0\0".to_vec();
        let mut desc = f64::from(a.sample_rate).to_be_bytes().to_vec();
        desc.extend(tag);
        for v in [
            flags,
            align,
            if t.codec_id == C::Alac { 0 } else { block },
            ch,
            bits,
        ] {
            desc.extend(v.to_be_bytes());
        }
        chunk(&mut header, b"desc", &desc);
        if let Some(mask) = a.channel_layout.wav_channel_mask() {
            let mut chan = 0x1_0000u32.to_be_bytes().to_vec();
            chan.extend(mask.to_be_bytes());
            chan.extend([0; 4]);
            chunk(&mut header, b"chan", &chan);
        }
        if t.codec_id == C::Alac {
            let cfg = wedeo_syntax::alac::magic_cookie(&a.extradata)?;
            let mut cookie = b"\0\0\0\x0cfrmaalac".to_vec();
            cookie.extend(((cfg.len() + 12) as u32).to_be_bytes());
            cookie.extend(b"alac\0\0\0\0");
            cookie.extend(cfg);
            chunk(&mut header, b"kuki", &cookie);
        }
        let count = h.metadata.iter().count();
        if count != 0 {
            let mut info = (count as u32).to_be_bytes().to_vec();
            for (k, v) in h.metadata.iter() {
                for field in [k, v] {
                    if field.as_bytes().contains(&0) {
                        return Err(bad("NUL in metadata"));
                    }
                    info.extend(field.as_bytes());
                    info.push(0);
                }
            }
            chunk(&mut header, b"info", &info);
        }
        // Fixed-size ADPCM has a 24-byte packet table regardless of length.
        // Reserve it before the samples so subsequent pipe readers can
        // negotiate priming and tail trim without consuming the entire file.
        let fixed_table = if align > 0 && block > 1 && self.sink.is_seekable() {
            let offset = header.len() as u64;
            chunk(&mut header, b"pakt", &[0; 24]);
            Some(offset)
        } else {
            None
        };
        header.extend(b"data");
        let start = header.len() as u64;
        header.extend((-1i64).to_be_bytes());
        header.extend([0; 4]);
        self.sink.write_all(&header).map_err(io)?;
        self.state = Some(State {
            id: t.id,
            codec: t.codec_id,
            block,
            align,
            rate: a.sample_rate,
            start,
            fixed_table,
            bytes: 0,
            packets: 0,
            frames: 0,
            sizes: vec![],
            priming: a.initial_padding,
            remainder: 0,
        });
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let s = self
            .state
            .as_mut()
            .ok_or_else(|| bad("missing CAF description"))?;
        if p.track_id != s.id || p.is_empty() {
            return Err(bad("invalid CAF packet"));
        }
        let size = u32::try_from(p.len()).map_err(|_| bad("packet too large"))?;
        let (groups, frames) = if s.codec == CodecId::Alac {
            let frames = wedeo_syntax::alac::packet_frames(p.data.data(), s.block)?;
            // ALAC packets can encode their actual short length. Put it in
            // pakt instead of making a decoder discard that tail a second time.
            variable(&mut s.sizes, size);
            variable(&mut s.sizes, frames);
            (1, frames)
        } else {
            if !size.is_multiple_of(s.align) {
                return Err(bad("misaligned CAF packet"));
            }
            let groups = size / s.align;
            let frames = groups
                .checked_mul(s.block)
                .ok_or_else(|| bad("sample count overflow"))?;
            s.remainder = p
                .side_data
                .iter()
                .find_map(|sd| match sd {
                    SideData::SampleTrim { skip_end, .. } => Some(*skip_end),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    if matches!(s.codec, CodecId::AdpcmImaWav | CodecId::AdpcmMs)
                        && p.time_base == Rational::new(1, s.rate as i32)
                        && p.duration > 0
                    {
                        i64::from(frames)
                            .saturating_sub(p.duration)
                            .clamp(0, i64::from(frames)) as u32
                    } else {
                        0
                    }
                });
            (groups, frames)
        };
        self.sink.write_all(p.data.data()).map_err(io)?;
        s.packets += u64::from(groups);
        s.frames += u64::from(frames);
        s.bytes += u64::from(size);
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        let s = self
            .state
            .take()
            .ok_or_else(|| bad("missing CAF description"))?;
        if self.sink.is_seekable() {
            self.sink.seek(SeekFrom::Start(s.start)).map_err(io)?;
            self.sink
                .write_all(&(s.bytes + 4).to_be_bytes())
                .map_err(io)?;
            self.sink
                .seek(SeekFrom::Start(s.start + 12 + s.bytes))
                .map_err(io)?;
            if s.fixed_table.is_some() || s.align == 0 || s.priming != 0 || s.remainder != 0 {
                if let Some(pos) = s.fixed_table {
                    self.sink.seek(SeekFrom::Start(pos)).map_err(io)?;
                }
                let valid = s
                    .frames
                    .checked_sub(u64::from(s.priming) + u64::from(s.remainder))
                    .ok_or_else(|| bad("invalid sample trim"))?;
                let mut table = b"pakt".to_vec();
                table.extend((24 + s.sizes.len() as u64).to_be_bytes());
                table.extend(s.packets.to_be_bytes());
                table.extend(valid.to_be_bytes());
                table.extend(s.priming.to_be_bytes());
                table.extend(s.remainder.to_be_bytes());
                self.sink.write_all(&table).map_err(io)?;
                self.sink.write_all(&s.sizes).map_err(io)?;
                if s.fixed_table.is_some() {
                    self.sink
                        .seek(SeekFrom::Start(s.start + 12 + s.bytes))
                        .map_err(io)?;
                }
            }
        }
        self.sink.flush().map_err(io)
    }
}
