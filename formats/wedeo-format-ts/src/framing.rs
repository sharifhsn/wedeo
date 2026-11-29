//! Split transport payloads into complete AAC access units or AVC pictures.
use crate::{CLOCK, bad, unsupported};
use wedeo_core::*;
use wedeo_syntax::h264::{self, H264AnnexBFramer, NalUnitType};
use wedeo_syntax::{
    aac::{AacAdtsFramer, LoasFramer, parse_adts_header},
    raw::{ElementaryFramer, FrameStep},
};

pub(crate) struct Unit {
    pub size: usize,
    pub packet: Packet,
    pub ticks: i64,
    pub time_base: Rational,
}
pub(crate) struct Framer {
    pub inner: Box<dyn ElementaryFramer>,
    report: bool,
    framing_identified: bool,
    avc: Option<h264::AvcDecoderConfig>,
}
impl Framer {
    pub fn new(kind: u8, pid: u16, report: bool) -> Result<Self> {
        let framer: Box<dyn ElementaryFramer> = match kind {
            0x0f => {
                let mut audio = AacAdtsFramer::new();
                audio.preserve_transport();
                Box::new(audio)
            }
            0x81 => Box::new(crate::dolby::Dolby::new(CodecId::Ac3)),
            0x87 => Box::new(crate::dolby::Dolby::new(CodecId::Eac3)),
            3 | 4 => Box::new(crate::mpa::MpegAudio::default()),
            1 => Box::new(wedeo_syntax::mpeg12::Elementary::<false>::default()),
            2 => Box::new(wedeo_syntax::mpeg12::Elementary::<true>::default()),
            0x1b => Box::new(H264AnnexBFramer::new()),
            0x11 => Box::new(LoasFramer::default()),
            _ => {
                return Err(unsupported(format!(
                    "PMT stream type 0x{:02x} on PID {} is not supported",
                    kind, pid
                )));
            }
        };
        Ok(Self {
            inner: framer,
            report,
            framing_identified: false,
            avc: None,
        })
    }
    pub fn next(
        &mut self,
        b: &[u8],
        desc: &mut TrackDescriptor,
        eof: bool,
    ) -> Result<Option<Unit>> {
        if matches!(desc.codec_id, CodecId::Mpeg1video | CodecId::Mpeg2video) {
            if b.is_empty() {
                return Ok(None);
            }
            if b.len() > 32 * 1024 * 1024 {
                return Err(bad("MPEG video access unit exceeds 32 MiB"));
            }
            return match self.inner.next_unit(b, eof)? {
                FrameStep::NeedMore => Ok(None),
                FrameStep::Skip(_) => Err(bad("invalid MPEG video access unit")),
                FrameStep::Emit {
                    range,
                    consume,
                    is_key,
                    params,
                } => {
                    let info = params.unwrap_or_default();
                    if let Some(codec) = wedeo_syntax::mpeg12::coded_codec(&b[range.clone()]) {
                        desc.codec_id = codec;
                    }
                    if let Some(p) = info.stream_params {
                        desc.params = p;
                    }
                    let mut packet = Packet::new(Buffer::from_slice(&b[range]), desc.id, CLOCK);
                    if is_key {
                        packet.flags.insert(PacketFlags::KEY);
                    }
                    Ok(Some(Unit {
                        size: consume,
                        packet,
                        ticks: info.duration.unwrap_or(0),
                        time_base: self.inner.default_time_base(),
                    }))
                }
            };
        }
        if desc.codec_id == CodecId::H264 {
            self.video(b, desc, eof)
        } else {
            self.audio(b, desc, eof)
        }
    }
    fn video(&mut self, b: &[u8], desc: &mut TrackDescriptor, eof: bool) -> Result<Option<Unit>> {
        if b.len() > 32 * 1024 * 1024 {
            return Err(bad("H.264 access unit exceeds 32 MiB"));
        }
        let (range, size, key) = match self.inner.next_unit(b, eof)? {
            FrameStep::NeedMore => return Ok(None),
            FrameStep::Skip(_) => return Err(bad("invalid Annex B access unit")),
            FrameStep::Emit {
                range,
                consume,
                is_key,
                ..
            } => (range, consume, is_key),
        };
        let frame = &b[range];
        let v = match &mut desc.params {
            StreamParams::Video(v) => v,
            _ => return Err(bad("invalid AVC track")),
        };
        if let Some(config) = &self.avc {
            for nal in h264::iter_annexb_nals(frame) {
                let nal = nal?;
                let known = match nal.header.nal_unit_type {
                    NalUnitType::Sps => &config.sps,
                    NalUnitType::Pps => &config.pps,
                    NalUnitType::SpsExt => &config.sps_ext,
                    _ => continue,
                };
                if !known.iter().any(|bytes| bytes.as_slice() == nal.raw) {
                    return Err(unsupported("AVC parameter set changed within transport"));
                }
            }
        } else {
            let bytes = h264::avcc_from_annexb(frame)?;
            let config = h264::parse_avcc(&bytes)?;
            *v = h264::Sps::parse_nal(&config.sps[0])?.to_video_stream_params();
            v.extradata = bytes;
            self.avc = Some(config);
        }
        let payload = if self.report {
            Buffer::from_slice(frame)
        } else {
            Buffer::from_slice(&h264::annexb_to_avcc(frame, 4)?)
        };
        let mut pkt = Packet::new(payload, desc.id, CLOCK);
        if !self.report {
            let widths = h264::iter_annexb_nals(frame)
                .map(|n| n.map(|n| n.start_code_len as u8))
                .collect::<Result<Vec<_>>>()?;
            pkt.side_data.push(SideData::AvcStartCodes(widths));
        }
        if key {
            pkt.flags = PacketFlags::KEY;
        }
        let rate = v.avg_frame_rate;
        let (n, tb) = if rate.is_valid() && rate.num > 0 {
            (i64::from(rate.den), Rational::new(1, rate.num))
        } else {
            (0, CLOCK)
        };
        Ok(Some(Unit {
            size,
            packet: pkt,
            ticks: n,
            time_base: tb,
        }))
    }
    fn audio(&mut self, b: &[u8], desc: &mut TrackDescriptor, eof: bool) -> Result<Option<Unit>> {
        if eof
            && self.report
            && self.inner.format_name() == "mpa"
            && b.len() >= 4
            && let Ok(h) = crate::mpa::header(b)
            && h.bytes > b.len()
        {
            let mut packet = Packet::new(Buffer::from_slice(b), desc.id, CLOCK);
            packet.flags = PacketFlags::KEY;
            return Ok(Some(Unit {
                size: b.len(),
                packet,
                ticks: i64::from(h.samples),
                time_base: Rational::new(1, h.rate as i32),
            }));
        }
        if matches!(self.inner.format_name(), "mpa" | "ac3" | "eac3") {
            let step = self.inner.next_unit(b, eof)?;
            let FrameStep::Emit {
                consume,
                params: Some(info),
                ..
            } = step
            else {
                return Ok(None);
            };
            desc.codec_id = self.inner.codec_id();
            if let Some(a) = info.stream_params {
                desc.params = a;
            }
            let mut p = Packet::new(Buffer::from_slice(&b[..consume]), desc.id, CLOCK);
            p.flags = PacketFlags::KEY;
            return Ok(Some(Unit {
                size: consume,
                packet: p,
                ticks: info
                    .duration
                    .ok_or_else(|| bad("missing MPEG audio duration"))?,
                time_base: info
                    .time_base
                    .ok_or_else(|| bad("missing MPEG audio rate"))?,
            }));
        }
        // mpegtsenc can signal stream_type 0x11 while forwarding an
        // already ADTS-framed input unchanged. Establish framing from
        // the first access unit, preserving the PMT codec tag separately.
        if !self.framing_identified {
            if b[0] == 0xff && b[1] & 0xf6 == 0xf0 && self.inner.format_name() != "aac" {
                let mut adts = AacAdtsFramer::new();
                adts.preserve_transport();
                self.inner = Box::new(adts);
            } else if b[0] == 0x56 && b[1] & 0xe0 == 0xe0 && self.inner.format_name() != "loas" {
                self.inner = Box::new(LoasFramer::default());
            }
        }
        let size = if self.inner.format_name() == "loas" {
            if b[0] != 0x56 || b[1] & 0xe0 != 0xe0 {
                return Err(bad("expected LOAS sync in PES"));
            }
            3 + usize::from(u16::from_be_bytes([b[1] & 31, b[2]]))
        } else {
            if b.len() < 7 {
                return Ok(None);
            }
            usize::from(parse_adts_header(b)?.frame_length)
        };
        if b.len() < size {
            return Ok(None);
        }
        let frame = &b[..size];
        let FrameStep::Emit {
            range,
            params: Some(info),
            ..
        } = self.inner.next_unit(frame, true)?
        else {
            return Err(bad("invalid AAC transport frame"));
        };
        self.framing_identified = true;
        let tb = info
            .time_base
            .ok_or_else(|| bad("missing AAC sample clock"))?;
        let n = if self.report && self.inner.format_name() == "aac" {
            // The AAC parser uses codec frame_size for FFprobe's reporting
            // clock. Playback advances by all blocks in the transport frame.
            1024
        } else {
            info.duration.ok_or_else(|| bad("missing AAC duration"))?
        };
        if let Some(params) = info.stream_params {
            desc.params = params;
        }
        let mut pkt = self.inner.packet(frame, range, CLOCK);
        pkt.track_id = desc.id;
        pkt.flags = PacketFlags::KEY;
        Ok(Some(Unit {
            size,
            packet: pkt,
            ticks: n,
            time_base: tb,
        }))
    }
}
