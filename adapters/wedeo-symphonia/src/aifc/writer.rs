use super::*;

struct Sink(Box<dyn ByteSink>);
impl io::Write for Sink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.0.write(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}
impl Seek for Sink {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.0.seek(pos)
    }
}
struct Writer {
    sink: Option<Sink>,
    inner: Option<aifc::AifcWriter<Sink>>,
    align: usize,
    groups: u32,
    id: TrackId,
}
impl Muxer for Writer {
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        let [track] = header.tracks.as_slice() else {
            return Err(invalid("expected one audio track"));
        };
        let a = track
            .params
            .audio()
            .ok_or_else(|| invalid("expected audio"))?;
        use CodecId as C;
        use FileFormat as F;
        let (format, bytes) = match track.codec_id {
            C::AdpcmImaQt => (F::CompressedIma4, 34),
            C::PcmU8 => (F::U8, 1),
            C::PcmS8 => (F::I8, 1),
            C::PcmS16be => (F::I16, 2),
            C::PcmS16le => (F::I16LE, 2),
            C::PcmS24be => (F::I24, 3),
            C::PcmS32be => (F::I32, 4),
            C::PcmF32be => (F::F32, 4),
            C::PcmF64be => (F::F64, 8),
            C::PcmAlaw => (F::CompressedAlaw, 1),
            C::PcmMulaw => (F::CompressedUlaw, 1),
            _ => return Err(Error::unsupported("aiff", "unsupported output codec")),
        };
        let channels = i16::try_from(a.channel_layout.nb_channels)
            .ok()
            .filter(|&ch| ch > 0)
            .ok_or_else(|| invalid("invalid channel count"))?;
        if a.sample_rate == 0 {
            return Err(invalid("invalid sample rate"));
        }
        let classic = matches!(format, F::I8 | F::I16 | F::I24 | F::I32);
        let info = aifc::AifcWriteInfo {
            file_format: if classic {
                aifc::FileFormat::Aiff
            } else {
                aifc::FileFormat::Aifc
            },
            sample_rate: f64::from(a.sample_rate),
            channels,
            sample_format: format,
        };
        let mut sink = self
            .sink
            .take()
            .ok_or_else(|| invalid("duplicate header"))?;
        let header_start = sink.stream_position().map_err(io_error)?;
        let mut inner = aifc::AifcWriter::new(sink, &info).map_err(aiff_error)?;
        if matches!(
            format,
            F::CompressedIma4 | F::CompressedAlaw | F::CompressedUlaw
        ) {
            // aifc 0.7 emits zero here for compressed audio. FFmpeg's AIFF
            // muxer records the coded width in COMM, after FORM and FVER.
            let bits: u16 = if format == F::CompressedIma4 { 4 } else { 8 };
            let sink = inner.get_mut();
            let end = sink.stream_position().map_err(io_error)?;
            sink.seek(SeekFrom::Start(header_start + 12 + 12 + 8 + 6))
                .map_err(io_error)?;
            io::Write::write_all(sink, &bits.to_be_bytes()).map_err(io_error)?;
            sink.seek(SeekFrom::Start(end)).map_err(io_error)?;
        }
        if channels > 2
            && let Some(data) = wedeo_syntax::apple_channels::write(&a.channel_layout)
        {
            inner.write_chunk(b"CHAN", &data).map_err(aiff_error)?;
        }
        for (key, tag) in [
            ("title", b"NAME"),
            ("author", b"AUTH"),
            ("copyright", b"(c) "),
            ("comment", b"ANNO"),
        ] {
            if let Some(text) = header.metadata.get(key) {
                inner
                    .write_chunk(tag, text.as_bytes())
                    .map_err(aiff_error)?;
            }
        }
        self.inner = Some(inner);
        self.align = bytes * channels as usize;
        self.id = track.id;
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let w = self
            .inner
            .as_mut()
            .ok_or_else(|| invalid("missing header"))?;
        if p.track_id != self.id || !p.len().is_multiple_of(self.align) {
            return Err(invalid("incomplete audio group or wrong track"));
        }
        let n = u32::try_from(p.len() / self.align).map_err(|_| invalid("too many blocks"))?;
        self.groups = self
            .groups
            .checked_add(n)
            .ok_or_else(|| invalid("FORM frame count exceeds 32 bits"))?;
        w.write_samples_raw(p.data.data(), self.groups)
            .map_err(aiff_error)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        let w = self
            .inner
            .as_mut()
            .ok_or_else(|| invalid("missing header"))?;
        if self.groups == 0 {
            w.write_chunk(b"SSND", &[0; 8]).map_err(aiff_error)?;
        }
        w.finalize().map_err(aiff_error)
    }
}
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "aiff",
            long_name: "Audio Interchange File Format",
            extensions: &["aif", "aiff", "aifc", "afc"],
            mime_types: &["audio/aiff"],
            default_audio: CodecId::PcmS16be,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        if !sink.is_seekable() {
            return Err(Error::not_seekable(
                "aiff",
                "output requires backpatching the FORM and SSND sizes",
            ));
        }
        Ok(Box::new(Writer {
            sink: Some(Sink(sink)),
            inner: None,
            align: 0,
            groups: 0,
            id: TrackId(0),
        }))
    }
}
