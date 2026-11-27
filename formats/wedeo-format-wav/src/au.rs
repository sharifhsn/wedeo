//! Sun/NeXT AU containers for linear PCM and G.711 (libavformat/au.c).

use std::io::{self, BufRead, BufReader, Read, SeekFrom};
use std::sync::Arc;
use wedeo_core::{
    AudioStreamParams, BufByteSource, ByteSink, ByteSource, ChannelLayout, CodecId,
    ContainerHeader, Demuxer, DemuxerDescriptor, DemuxerFactory, Error, ErrorPolicy, Muxer,
    MuxerDescriptor, MuxerFactory, Packet, Rational, Registry, Result, SampleFormat, StreamParams,
    TrackDescriptor, TrackId,
};

const TAGS: &[(u32, CodecId, u32, SampleFormat)] = &[
    (1, CodecId::PcmMulaw, 1, SampleFormat::S16),
    (2, CodecId::PcmS8, 1, SampleFormat::U8),
    (3, CodecId::PcmS16be, 2, SampleFormat::S16),
    (4, CodecId::PcmS24be, 3, SampleFormat::S32),
    (5, CodecId::PcmS32be, 4, SampleFormat::S32),
    (6, CodecId::PcmF32be, 4, SampleFormat::F32),
    (7, CodecId::PcmF64be, 8, SampleFormat::F64),
    (27, CodecId::PcmAlaw, 1, SampleFormat::S16),
];
const KEYS: [&str; 5] = ["Title", "Artist", "Album", "Track", "Genre"];
fn io_error(e: io::Error) -> Error {
    Error::io("au", &e)
}

fn open(input: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<super::raw_pcm::PcmReader> {
    let mut source = BufByteSource::new(input);
    if source.read_tag().map_err(io_error)? != *b".snd" {
        return Err(Error::invalid_data("au", "missing .snd header"));
    }
    let offset = u64::from(source.read_u32be().map_err(io_error)?);
    let size = source.read_u32be().map_err(io_error)?;
    if offset < 24 || offset > i32::MAX as u64 || (size > i32::MAX as u32 && size != u32::MAX) {
        return Err(Error::invalid_data(
            "au",
            "invalid AU header or data length",
        ));
    }
    let tag = source.read_u32be().map_err(io_error)?;
    let &(_, codec, width, format) = TAGS
        .iter()
        .find(|t| t.0 == tag)
        .ok_or_else(|| Error::unsupported("au", format!("unsupported encoding tag {tag}")))?;
    let rate = source.read_u32be().map_err(io_error)?;
    let channels = source.read_u32be().map_err(io_error)?;
    let align = super::raw_pcm::alignment("au", channels, rate, width)?;
    let mut header = ContainerHeader::new("au");
    if offset > 24 {
        let mut annotation = BufReader::new(source.by_ref().take(offset - 24));
        let mut text = Vec::new();
        let n = annotation.read_until(0, &mut text).map_err(io_error)?;
        if n as u64 + io::copy(&mut annotation, &mut io::sink()).map_err(io_error)? != offset - 24 {
            return Err(Error::invalid_data("au", "truncated AU annotation"));
        }
        for line in text.split_inclusive(|&c| c == 0 || c == b'\n') {
            if !matches!(line.last(), Some(0 | b'\n')) {
                continue;
            }
            let Some(split) = line.iter().position(|&c| c == b'=') else {
                continue;
            };
            if let Some(key) = KEYS
                .iter()
                .find(|k| line[..split].eq_ignore_ascii_case(k.as_bytes()))
            {
                header.metadata.set(
                    key.to_ascii_lowercase(),
                    String::from_utf8_lossy(&line[split + 1..line.len() - 1]),
                );
            }
        }
    }
    let declared = (size != u32::MAX).then_some(u64::from(size));
    let tb = Rational::new(1, rate as i32);
    let mut params =
        AudioStreamParams::new(rate, format, ChannelLayout::default_for_count(channels));
    params.channel_layout_is_guess = true;
    params.block_align = align;
    params.bits_per_coded_sample = 8 * width;
    params.bit_rate = i64::from(rate) * i64::from(align) * 8;
    let mut track = TrackDescriptor::new(TrackId(0), codec, tb, StreamParams::Audio(params));
    track.codec_tag = tag;
    Ok(super::raw_pcm::PcmReader::new(
        source, header, track, align, declared, policy,
    ))
}

struct AuWriter {
    sink: Box<dyn ByteSink>,
    header: Option<(u64, TrackId)>,
    size: u64,
}
impl Muxer for AuWriter {
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        if self.header.is_some() {
            return Err(Error::invalid_argument("au", "header already written"));
        }
        let [track] = header.tracks.as_slice() else {
            return Err(Error::invalid_argument("au", "AU requires one audio track"));
        };
        let params = track
            .params
            .audio()
            .ok_or_else(|| Error::invalid_argument("au", "expected audio"))?;
        let &(tag, _, width, _) = TAGS
            .iter()
            .find(|t| t.1 == track.codec_id)
            .ok_or_else(|| Error::unsupported("au", "unsupported AU codec"))?;
        let channels = params.channel_layout.nb_channels;
        super::raw_pcm::alignment("au", channels, params.sample_rate, width)?;
        let mut annotation = Vec::new();
        for key in KEYS {
            if let Some(value) = header.metadata.get(key) {
                if !annotation.is_empty() {
                    annotation.push(b'\n');
                }
                annotation.extend(key.bytes());
                annotation.push(b'=');
                annotation.extend(value.bytes());
            }
        }
        let padded = annotation
            .len()
            .checked_add(8)
            .map(|n| n & !7)
            .filter(|&n| n <= i32::MAX as usize - 24)
            .ok_or_else(|| Error::invalid_argument("au", "annotation too long"))?;
        annotation.resize(padded, 0);
        let start = 24 + padded as u32;
        self.sink.write_all(b".snd").map_err(io_error)?;
        for value in [start, u32::MAX, tag, params.sample_rate, channels] {
            self.sink
                .write_all(&value.to_be_bytes())
                .map_err(io_error)?;
        }
        self.sink.write_all(&annotation).map_err(io_error)?;
        self.header = Some((u64::from(start), track.id));
        Ok(())
    }
    fn write_packet(&mut self, pkt: &Packet) -> Result<()> {
        let Some((_, track)) = self.header else {
            return Err(Error::invalid_argument("au", "write packet before header"));
        };
        if pkt.track_id != track {
            return Err(Error::invalid_argument(
                "au",
                "packet does not belong to the AU audio track",
            ));
        }
        self.sink.write_all(pkt.data.data()).map_err(io_error)?;
        self.size += pkt.len() as u64;
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        if let Some((start, _)) = self.header
            && self.sink.is_seekable()
            && start + self.size < i32::MAX as u64
        {
            self.sink.seek(SeekFrom::Start(8)).map_err(io_error)?;
            self.sink
                .write_all(&(self.size as u32).to_be_bytes())
                .map_err(io_error)?;
            self.sink
                .seek(SeekFrom::Start(start + self.size))
                .map_err(io_error)?;
        }
        self.sink.flush().map_err(io_error)
    }
}

struct AuFactory;
impl DemuxerFactory for AuFactory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "au",
            long_name: "Sun AU",
            extensions: &["au", "snd"],
            mime_types: &["audio/basic"],
        }
    }
    fn probe(&self, head: &[u8], _ext: Option<&str>) -> u8 {
        if head.len() >= 24 && head.starts_with(b".snd") {
            100
        } else {
            0
        }
    }
    fn open(&self, source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(open(source, policy)?))
    }
}
impl MuxerFactory for AuFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "au",
            long_name: "Sun AU",
            extensions: &["au", "snd"],
            mime_types: &["audio/basic"],
            default_audio: CodecId::PcmS16be,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AuWriter {
            sink,
            header: None,
            size: 0,
        }))
    }
}
pub fn register_au(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(AuFactory));
    reg.register_muxer(Arc::new(AuFactory));
}
