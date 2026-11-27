//! FLAC access units use a bare STREAMINFO internally. Muxers wrap it for
//! their container; the encoder publishes the final sample count and MD5 at EOS.
pub(crate) mod decoder;
pub mod encoder;
mod reader;
mod wide;
use std::{io::SeekFrom, sync::Arc};
use wedeo_core::*;
use wedeo_syntax::flac as syntax;
pub(crate) fn crc16(bytes: &[u8]) -> u16 {
    use symphonia::core::{checksum::Crc16Ansi, io::Monitor};
    let mut crc = Crc16Ansi::new(0);
    crc.process_buf_bytes(bytes);
    crc.crc()
}
fn bad(s: &'static str) -> Error {
    Error::invalid_data("flac", s)
}
fn backend_error(e: oxideav_core::Error) -> Error {
    Error::invalid_data("flac", e.to_string())
}
fn io_error(e: std::io::Error) -> Error {
    Error::io("flac", &e)
}

struct Factory;
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "flac",
            long_name: "Native FLAC",
            extensions: &["flac", "fla"],
            mime_types: &["audio/flac"],
            default_audio: CodecId::Flac,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer { sink, track: None }))
    }
}
struct Writer {
    sink: Box<dyn ByteSink>,
    track: Option<(TrackId, OutputInfo)>,
}

/// STREAMINFO tracks the actual packets written. A clipped stream must not
/// inherit sample count or PCM digest from its original recording.
pub(super) struct OutputInfo {
    info: [u8; 34],
    samples: u64,
    min_bytes: u32,
    max_bytes: u32,
    contiguous: bool,
}
impl OutputInfo {
    pub fn new(extra: &[u8]) -> Result<Self> {
        syntax::geometry(extra)?;
        Ok(Self {
            info: syntax::streaminfo(extra)?.try_into().unwrap(),
            samples: 0,
            min_bytes: u32::MAX,
            max_bytes: 0,
            contiguous: true,
        })
    }
    pub fn provisional(&self) -> [u8; 34] {
        let mut info = self.info;
        info[4..10].fill(0);
        info[13] &= 0xf0;
        info[14..].fill(0);
        info
    }
    pub fn observe(&mut self, p: &Packet) -> Result<u32> {
        let header =
            oxideav_flac::frame::parse_frame_header(p.data.data()).map_err(backend_error)?;
        let block = u32::from(u16::from_be_bytes([self.info[2], self.info[3]]));
        self.contiguous &= header.first_sample(block) == self.samples;
        self.samples = self
            .samples
            .checked_add(u64::from(header.block_size))
            .filter(|&v| v < 1u64 << 36)
            .ok_or_else(|| bad("FLAC sample count overflow"))?;
        let len = u32::try_from(p.len())
            .ok()
            .filter(|&n| n <= 0xffffff)
            .ok_or_else(|| bad("FLAC frame too large"))?;
        self.min_bytes = self.min_bytes.min(len);
        self.max_bytes = self.max_bytes.max(len);
        for side in &p.side_data {
            if let SideData::NewExtradata(info) = side {
                let updated = syntax::streaminfo(info.data())?;
                if syntax::geometry(updated)? != syntax::geometry(&self.info)? {
                    return Err(bad("final STREAMINFO changed signal geometry"));
                }
                self.info.copy_from_slice(updated);
            }
        }
        Ok(header.block_size)
    }
    pub fn final_info(&self) -> [u8; 34] {
        let mut info = self.info;
        let packed = u64::from_be_bytes(info[10..18].try_into().unwrap());
        let mask = (1u64 << 36) - 1;
        if !self.contiguous || packed & mask != self.samples {
            info[18..].fill(0);
        }
        info[10..18].copy_from_slice(&((packed & !mask) | self.samples).to_be_bytes());
        if self.samples != 0 {
            info[4..7].copy_from_slice(&self.min_bytes.to_be_bytes()[1..]);
            info[7..10].copy_from_slice(&self.max_bytes.to_be_bytes()[1..]);
        } else {
            info[18..].copy_from_slice(&[
                0xd4, 0x1d, 0x8c, 0xd9, 0x8f, 0, 0xb2, 0x04, 0xe9, 0x80, 0x09, 0x98, 0xec, 0xf8,
                0x42, 0x7e,
            ]);
        }
        info
    }
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("one audio track required"));
        };
        if self.track.is_some() || t.codec_id != CodecId::Flac {
            return Err(bad("one FLAC track required"));
        }
        let a = t.params.audio().ok_or_else(|| bad("expected audio"))?;
        let stats = OutputInfo::new(&a.extradata)?;
        let mut tags = h.metadata.clone();
        for (k, v) in t.metadata.iter() {
            tags.set(k, v);
        }
        let comment = layout_comment(a, tags)?;
        self.sink.write_all(b"fLaC\0\0\0\x22").map_err(io_error)?;
        self.sink
            .write_all(&stats.provisional())
            .map_err(io_error)?;
        extra_blocks(a, &h.attachments, |kind, body| {
            self.sink.write_all(&[kind]).map_err(io_error)?;
            self.sink
                .write_all(&(body.len() as u32).to_be_bytes()[1..])
                .map_err(io_error)?;
            self.sink.write_all(body).map_err(io_error)
        })?;
        self.sink.write_all(&[0x84]).map_err(io_error)?;
        self.sink
            .write_all(&(comment.len() as u32).to_be_bytes()[1..])
            .map_err(io_error)?;
        self.sink.write_all(&comment).map_err(io_error)?;
        self.track = Some((t.id, stats));
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let (_, stats) = self
            .track
            .as_mut()
            .filter(|(id, _)| *id == p.track_id)
            .ok_or_else(|| bad("invalid FLAC output track"))?;
        stats.observe(p)?;
        self.sink.write_all(p.data.data()).map_err(io_error)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        if let Some((_, stats)) = &self.track
            && self.sink.is_seekable()
        {
            let end = self.sink.seek(SeekFrom::Current(0)).map_err(io_error)?;
            self.sink.seek(SeekFrom::Start(8)).map_err(io_error)?;
            self.sink.write_all(&stats.final_info()).map_err(io_error)?;
            self.sink.seek(SeekFrom::Start(end)).map_err(io_error)?;
        }
        self.sink.flush().map_err(io_error)
    }
}
pub(super) fn layout_comment(a: &AudioStreamParams, mut tags: Metadata) -> Result<Vec<u8>> {
    // A source tag can survive a downmix; derive this technical field
    // from the output layout rather than copying a stale speaker mask.
    tags.remove("WAVEFORMATEXTENSIBLE_CHANNEL_MASK");
    if let Some(mask) = a.channel_layout.wav_channel_mask()
        && a.channel_layout != syntax::native_layout(a.channel_layout.nb_channels)
    {
        tags.set("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", format!("0x{mask:x}"));
    }
    syntax::comment(tags.iter())
}

pub(super) fn extra_blocks(
    a: &AudioStreamParams,
    attachments: &[Attachment],
    mut emit: impl FnMut(u8, &[u8]) -> Result<()>,
) -> Result<()> {
    let blocks = syntax::blocks(&a.extradata)?;
    let mut rest = blocks.as_slice();
    let mut covers = Vec::new();
    while !rest.is_empty() {
        let typ = rest[0] & 127;
        let n = u32::from_be_bytes([0, rest[1], rest[2], rest[3]]) as usize;
        let (block, tail) = rest.split_at(4 + n);
        if !matches!(typ, 0 | 1 | 3 | 4) {
            emit(typ, &block[4..])?;
            if typ == 6 && !attachments.is_empty() {
                covers.push(
                    oxideav_flac::metadata::parse_picture(&block[4..])
                        .map_err(backend_error)?
                        .data,
                );
            }
        }
        rest = tail;
    }
    for attachment in attachments {
        if !attachment.mime_type.starts_with("image/")
            || covers.iter().any(|p| p == attachment.data.data())
        {
            continue;
        }
        let pic = oxideav_flac::metadata::Picture {
            picture_type: 3,
            mime_type: attachment.mime_type.clone(),
            description: attachment.name.clone(),
            width: 0,
            height: 0,
            depth: 0,
            colour_count: 0,
            data: attachment.data.data().to_vec(),
        };
        let body = oxideav_flac::metadata::write_picture(&pic).map_err(backend_error)?;
        if body.len() > 0xffffff {
            return Err(bad("FLAC picture too large"));
        }
        emit(6, &body)?;
    }
    Ok(())
}
pub(super) fn register(reg: &mut Registry) {
    reg.register_demuxer(Arc::new(reader::Factory));
    reg.register_encoder(Arc::new(encoder::Factory::default()));
    reg.register_muxer(Arc::new(Factory));
}
