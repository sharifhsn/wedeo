//! Enhanced AC-3 elementary streams. The transport clock follows ac3dec.c.
use crate::raw_audio::{FrameInfo, Reader, id3_body};
use std::sync::Arc;
use wedeo_core::*;
use wedeo_syntax::ac3::EnhancedHeader;
impl FrameInfo for EnhancedHeader {
    const CODEC: CodecId = CodecId::Eac3;
    const CLOCK: Rational = Rational::new(1, 90000);
    fn samples(&self) -> i64 {
        self.blocks as i64 * 256
    }
    fn parse(b: &[u8]) -> Result<Self> {
        let h = Self::parse(b)?;
        if h.stream_type != 1 && h.substream != 0 {
            return Err(Error::unsupported(
                "eac3",
                "dependent or alternate elementary substream",
            ));
        }
        Ok(h)
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn rate(&self) -> u32 {
        self.rate
    }
    fn bitrate(&self) -> u32 {
        self.params().bit_rate as u32
    }
    fn params(&self) -> AudioStreamParams {
        (*self).params()
    }
    fn dependent(&self) -> bool {
        self.stream_type == 1
    }
    fn unit_params(&self, p: &Packet) -> Result<AudioStreamParams> {
        self.params_for_unit(p.data.data())
    }
    fn same_signal(&self, h: &Self) -> bool {
        self.rate == h.rate && self.mode == h.mode && self.lfe == h.lfe
    }
}
struct Format;
impl DemuxerFactory for Format {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "eac3",
            long_name: "Enhanced AC-3",
            extensions: &["eac3", "ec3"],
            mime_types: &["audio/eac3"],
        }
    }
    fn probe(&self, mut b: &[u8], ext: Option<&str>) -> u8 {
        if let Some(size) = id3_body(b) {
            b = b.get(10 + size..).unwrap_or_default();
        }
        let Ok(h) = EnhancedHeader::parse(b) else {
            return 0;
        };
        if b.get(h.bytes..)
            .is_some_and(|p| EnhancedHeader::parse(p).is_ok())
        {
            100
        } else if b.len() == h.bytes {
            // An isolated enhanced syncframe can also resemble low-overhead
            // AV1 OBUs. The complete frame and its footer identify the audio.
            let verified = h
                .canonical(b)
                .is_ok_and(|raw| oxideav_ac3::crc::verify_eac3_syncframe(&raw, h.bytes).all_ok());
            if verified { 100 } else { 96 }
        } else if b.len() >= h.bytes || ext == Some("eac3") {
            75
        } else {
            15
        }
    }
    fn open(&self, s: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Reader::<EnhancedHeader>::open(s)?))
    }
}
struct Writer(Box<dyn ByteSink>, Option<TrackId>);
impl MuxerFactory for Format {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "eac3",
            long_name: "Enhanced AC-3",
            extensions: &["eac3", "ec3"],
            mime_types: &["audio/eac3"],
            default_audio: CodecId::Eac3,
            default_video: CodecId::None,
        }
    }
    fn create(&self, s: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer(s, None)))
    }
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(Error::invalid_argument("eac3", "expected one audio track"));
        };
        if self.1.is_some() || t.codec_id != CodecId::Eac3 {
            return Err(Error::invalid_argument("eac3", "expected one E-AC-3 track"));
        }
        self.1 = Some(t.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let h = EnhancedHeader::parse(p.data.data())?;
        if self.1 != Some(p.track_id) || p.len() != h.unit_bytes(p.data.data())? {
            return Err(Error::invalid_data("eac3", "expected complete syncframe"));
        }
        self.0
            .write_all(p.data.data())
            .map_err(|e| Error::io("eac3", &e))
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.0.flush().map_err(|e| Error::io("eac3", &e))
    }
}
pub(crate) fn register(r: &mut Registry) {
    r.register_muxer(Arc::new(Format));
    r.register_demuxer(Arc::new(Format));
}
