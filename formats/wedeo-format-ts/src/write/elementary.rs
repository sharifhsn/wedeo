//! Reuse the standalone AAC transport writers, including their PCE, SBR and
//! configuration-repeat handling. Collect just one access unit per call.
use super::bad;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use wedeo_core::*;
use wedeo_syntax::{
    aac::{AdtsMuxerFactory, LatmMuxerFactory},
    h264,
};

#[derive(Clone, Default)]
struct FrameSink(Arc<Mutex<Vec<u8>>>);
impl Write for FrameSink {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl ByteSink for FrameSink {}

pub(super) enum Framer {
    Aac(Aac),
    Avc(Option<h264::AvcDecoderConfig>),
    MpegAudio(CodecId),
    MpegVideo(Vec<u8>),
    Dolby(CodecId),
}
pub(super) struct Aac {
    writer: Box<dyn Muxer>,
    frame: FrameSink,
}
impl Framer {
    pub fn new(t: &TrackDescriptor, latm: bool) -> Result<(Self, u8)> {
        match t.codec_id {
            CodecId::Aac => {
                let frame = FrameSink::default();
                let mut writer = if latm {
                    LatmMuxerFactory.create(Box::new(frame.clone()))?
                } else {
                    AdtsMuxerFactory.create(Box::new(frame.clone()))?
                };
                let mut h = ContainerHeader::new(if latm { "latm" } else { "adts" });
                h.tracks.push(t.clone());
                writer.write_header(&h)?;
                Ok((
                    Self::Aac(Aac { writer, frame }),
                    if latm { 0x11 } else { 0x0f },
                ))
            }
            CodecId::Mpeg1video | CodecId::Mpeg2video => {
                let v = t
                    .params
                    .video()
                    .ok_or_else(|| bad("invalid MPEG video track"))?;
                Ok((
                    Self::MpegVideo(v.extradata.clone()),
                    2, // FFmpeg signals both MPEG video codecs with PMT stream_type 2.
                ))
            }
            CodecId::H264 => {
                let a = &t
                    .params
                    .video()
                    .ok_or_else(|| bad("invalid AVC track"))?
                    .extradata;
                let config = if a.first() == Some(&1) {
                    Some(h264::parse_avcc(a)?)
                } else {
                    None
                };
                Ok((Self::Avc(config), 0x1b))
            }
            CodecId::Ac3 | CodecId::Eac3 => Ok((
                Self::Dolby(t.codec_id),
                if t.codec_id == CodecId::Ac3 {
                    0x81
                } else {
                    0x87
                },
            )),
            CodecId::Mp2 | CodecId::Mp3 => Ok((
                Self::MpegAudio(t.codec_id),
                if t.params.audio().is_some_and(|a| a.sample_rate < 32000) {
                    4
                } else {
                    3
                },
            )),
            _ => Err(crate::unsupported(format!(
                "{} in transport output",
                t.codec_id.name()
            ))),
        }
    }
    pub fn frame(&mut self, p: &Packet) -> Result<Vec<u8>> {
        match self {
            Self::Dolby(codec) => crate::dolby::canonical(*codec, p.data.data()),
            Self::MpegVideo(config) => {
                let data = p.data.data();
                let mut picture = false;
                let mut sequence = false;
                for (_, unit) in wedeo_syntax::mpeg12::units(data) {
                    picture |= unit[0] == 0;
                    sequence |= unit[0] == 0xb3;
                }
                if !picture {
                    return Err(bad("missing MPEG picture start code"));
                }
                if !sequence && !config.is_empty() && p.flags.contains(PacketFlags::KEY) {
                    let mut payload = config.clone();
                    payload.extend_from_slice(data);
                    Ok(payload)
                } else {
                    Ok(data.to_vec())
                }
            }
            Self::MpegAudio(codec) => {
                let data = p.data.data();
                let mut remaining = data;
                while !remaining.is_empty() {
                    let h = crate::mpa::header(remaining)?;
                    if h.codec != *codec || h.bytes < 4 || h.bytes > remaining.len() {
                        return Err(bad("inconsistent MPEG audio frame"));
                    }
                    remaining = &remaining[h.bytes..];
                }
                Ok(data.to_vec())
            }
            Self::Aac(a) => {
                a.writer.write_packet(p)?;
                Ok(std::mem::take(&mut *a.frame.0.lock().unwrap()))
            }
            Self::Avc(config) => avc(p, config.as_ref()),
        }
    }
}

fn avc(packet: &Packet, config: Option<&h264::AvcDecoderConfig>) -> Result<Vec<u8>> {
    let data = packet.data.data();
    let original = packet.side_data.iter().find_map(|s| match s {
        SideData::AvcStartCodes(widths) => Some(widths),
        _ => None,
    });
    let annex;
    let bytes = if let Some(c) = config {
        annex = h264::avcc_to_annexb(data, c.nal_length_size)?;
        &annex
    } else {
        data
    };
    let mut out = Vec::with_capacity(bytes.len() + 8);
    let mut inband_sps = false;
    let mut inband_pps = false;
    let mut has_aud = false;
    let mut picture = false;
    for n in h264::iter_annexb_nals(bytes) {
        let n = n?;
        match n.header.nal_unit_type {
            h264::NalUnitType::Aud => has_aud = true,
            h264::NalUnitType::Sps => inband_sps = true,
            h264::NalUnitType::Pps => inband_pps = true,
            h264::NalUnitType::Slice | h264::NalUnitType::IdrSlice => {
                picture = true;
                break;
            }
            _ => {}
        }
    }
    if !picture {
        return Err(bad("AVC access unit has no picture"));
    }
    if !has_aud {
        out.extend([0, 0, 0, 1, 9, 0xf0]);
    }
    let mut first = true;
    for (i, nal) in h264::iter_annexb_nals(bytes).enumerate() {
        let nal = nal?;
        let buffering_period = nal.header.nal_unit_type == h264::NalUnitType::Sei
            && nal.raw.get(1) == Some(&0)
            && !inband_sps
            && !inband_pps;
        if (nal.header.nal_unit_type == h264::NalUnitType::IdrSlice || buffering_period)
            && let Some(c) = config
        {
            if !inband_sps {
                for s in &c.sps {
                    out.extend([0, 0, 0, 1]);
                    out.extend(s);
                    first = false;
                }
                inband_sps = true;
            }
            if !inband_pps {
                for s in &c.pps {
                    out.extend([0, 0, 0, 1]);
                    out.extend(s);
                    first = false;
                }
                inband_pps = true;
            }
        }
        let four = if let Some(&len) = original.and_then(|v| v.get(i)) {
            len == 4
        } else if config.is_some() {
            first
                || matches!(
                    nal.header.nal_unit_type,
                    h264::NalUnitType::Sps | h264::NalUnitType::Pps
                )
        } else {
            nal.start_code_len == 4
        };
        if four {
            out.push(0);
        }
        out.extend([0, 0, 1]);
        out.extend(nal.raw);
        first = false;
    }
    Ok(out)
}
