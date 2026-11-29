//! Fixed-geometry single-layer HEVC from hvcC-signalled MP4 and Matroska.
//! Keep native presentation timestamps in the track clock; the CLI applies container edits.
use oxideav_core as ox;
use oxideav_h265::{SeqParameterSet, hvcc};
use std::collections::VecDeque;
use wedeo_core::*;

fn invalid(d: impl ToString) -> Error {
    Error::invalid_data("hevc", d.to_string())
}
fn unsupported(d: &'static str) -> Error {
    Error::unsupported("hevc", d)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    width: u32,
    height: u32,
    layout: PixelLayout,
}
impl Geometry {
    fn from_sps(rbsp: &[u8]) -> Result<Self> {
        let s = SeqParameterSet::parse(rbsp).map_err(invalid)?;
        if s.chroma_format_idc != 1 || s.bit_depth_luma_minus8 != s.bit_depth_chroma_minus8 {
            return Err(unsupported("requires 4:2:0 and equal component depths"));
        }
        let layout = match s.bit_depth_luma_minus8 {
            0 => PixelLayout::YUV420P,
            2 => PixelLayout::YUV420P10LE,
            _ => return Err(unsupported("only 8-bit and 10-bit HEVC are qualified")),
        };
        if u64::from(s.pic_width_in_luma_samples) * u64::from(s.pic_height_in_luma_samples)
            > 32 * 1024 * 1024
        {
            return Err(unsupported("coded picture exceeds 32 megapixels"));
        }
        let crop = |size: u32, a: u32, b: u32| {
            a.checked_add(b)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| size.checked_sub(n))
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("invalid conformance window"))
        };
        let c = s.conformance_window;
        Ok(Self {
            width: crop(s.pic_width_in_luma_samples, c.left_offset, c.right_offset)?,
            height: crop(s.pic_height_in_luma_samples, c.top_offset, c.bottom_offset)?,
            layout,
        })
    }
}

pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Hevc,
            name: "hevc",
            long_name: "HEVC 8/10-bit 4:2:0, fixed hvcC track (OxideAV)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, track: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?;
        if v.extradata.first() != Some(&1) {
            return Err(unsupported("requires an hvcC track configuration"));
        }
        let (record, used) = hvcc::parse_hvcc_with_len(&v.extradata).map_err(invalid)?;
        if used != v.extradata.len() {
            return Err(unsupported("layered track configuration"));
        }
        let mut geometry = None;
        for n in &record.nal_units {
            if n.header.nuh_layer_id != 0 {
                return Err(unsupported("layered parameter sets"));
            }
            if n.header.nal_unit_type == 33 {
                let candidate = Geometry::from_sps(&n.rbsp)?;
                if geometry.is_some_and(|g| g != candidate) {
                    return Err(unsupported("changing sequence geometry"));
                }
                geometry = Some(candidate);
            }
        }
        let geometry = geometry.ok_or_else(|| invalid("missing sequence parameter set"))?;
        let mut params = ox::CodecParameters::video(ox::CodecId::new("hevc"));
        params.width = Some(geometry.width);
        params.height = Some(geometry.height);
        params.extradata.clone_from(&v.extradata);
        let decoder = Some(oxideav_h265::make_decoder(&params).map_err(invalid)?);
        Ok(Box::new(Pictures {
            geometry,
            color: v.color,
            params,
            decoder,
            length: record.length_size,
            time_base: track.time_base,
            clocks: VecDeque::new(),
            pending: false,
            draining: false,
            health: StreamHealth::new(),
        }))
    }
}

struct Clock {
    pts: Timestamp,
    dts: Timestamp,
    duration: i64,
    key: bool,
}
struct Pictures {
    geometry: Geometry,
    color: ColorDesc,
    params: ox::CodecParameters,
    decoder: Option<Box<dyn ox::Decoder>>,
    length: usize,
    time_base: Rational,
    clocks: VecDeque<Clock>,
    pending: bool,
    draining: bool,
    health: StreamHealth,
}
impl Pictures {
    // Check framing in place, parsing only replacement SPSs. No copies of slice payloads here.
    fn check_packet(&self, mut bytes: &[u8]) -> Result<bool> {
        let mut picture = false;
        while !bytes.is_empty() {
            let (prefix, rest) = bytes
                .split_at_checked(self.length)
                .ok_or_else(|| invalid("truncated NAL length"))?;
            let size = prefix
                .iter()
                .fold(0usize, |n, &b| (n << 8) | usize::from(b));
            let (nal, tail) = rest
                .split_at_checked(size)
                .ok_or_else(|| invalid("short NAL unit"))?;
            if nal.len() < 2 {
                return Err(invalid("missing HEVC NAL header"));
            }
            if (nal[0] & 1) != 0 || nal[1] >> 3 != 0 {
                return Err(unsupported("multiple HEVC layers"));
            }
            let kind = (nal[0] >> 1) & 63;
            if kind == 33 {
                let s = hvcc::nal_unit_from_coded(nal).map_err(invalid)?;
                if Geometry::from_sps(&s.rbsp)? != self.geometry {
                    return Err(unsupported("sequence geometry changed"));
                }
            }
            if kind < 32 {
                let start = nal.get(2).ok_or_else(|| invalid("empty coded slice"))? & 0x80 != 0;
                if start && picture {
                    return Err(unsupported("multiple pictures in one sample"));
                }
                picture |= start;
            }
            bytes = tail;
        }
        Ok(picture)
    }
    fn output(&mut self, p: ox::VideoFrame) -> Result<MediaUnit> {
        let g = self.geometry;
        if p.image_planes().len() != 3 {
            return Err(invalid("expected three image planes"));
        }
        let mut planes = Vec::with_capacity(3);
        for (i, src) in p.image_planes().iter().enumerate() {
            let (w, h) = g
                .layout
                .plane_dims(g.width, g.height, i)
                .ok_or_else(|| invalid("missing plane geometry"))?;
            if src.stride != w || src.data.len() != w * h {
                return Err(invalid("decoder picture differs from SPS geometry"));
            }
            planes.push(BorderedPlane::from_buffer(
                Buffer::from_slice(&src.data),
                0,
                w as isize,
                w,
                h,
            ));
        }
        let mut frame = VideoFrame::from_planes(g.width, g.height, g.layout, planes);
        frame.pts = p.pts.map_or(Timestamp::NONE, Timestamp::new);
        frame.time_base = self.time_base;
        frame.color = self.color;
        if let Some(i) = self.clocks.iter().position(|c| c.pts == frame.pts) {
            let c = self.clocks.remove(i).expect("index from same queue");
            frame.duration = c.duration;
            frame.pkt_dts = c.dts;
            if c.key {
                frame.flags.insert(FrameFlags::KEY);
            }
        }
        Ok(MediaUnit::Video(frame))
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        if self.pending {
            return Ok(SendStatus::Full);
        }
        if self.decoder.is_none() {
            self.decoder = Some(oxideav_h265::make_decoder(&self.params).map_err(invalid)?);
        }
        if let Some(p) = packet {
            if self.draining {
                return Err(invalid("packet after EOS"));
            }
            if p.time_base != self.time_base {
                return Err(unsupported("changing packet clock"));
            }
            if p.data.is_empty() {
                return Err(invalid("empty HEVC sample"));
            }
            let picture = self.check_packet(p.data.data())?;
            let base =
                ox::TimeBase::new(i64::from(self.time_base.num), i64::from(self.time_base.den));
            let mut coded = ox::Packet::new(p.track_id.0, base, p.data.data().to_vec());
            if picture {
                if self.clocks.len() >= 64 {
                    return Err(invalid("excess unmatched presentation timestamps"));
                }
                coded.pts = (!p.pts.is_none()).then(|| p.pts.raw());
                self.clocks.push_back(Clock {
                    pts: p.pts,
                    dts: p.dts,
                    duration: p.duration,
                    key: p.flags.contains(PacketFlags::KEY),
                });
            }
            self.decoder
                .as_mut()
                .unwrap()
                .send_packet(&coded)
                .map_err(invalid)?;
        } else if !self.draining {
            self.decoder.as_mut().unwrap().flush().map_err(invalid)?;
            self.draining = true;
        }
        self.pending = true;
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        let Some(decoder) = self.decoder.as_mut() else {
            return Ok(RecvStatus::NeedMore);
        };
        match decoder.receive_frame() {
            Ok(ox::Frame::Video(pic)) => Ok(RecvStatus::Ready(self.output(pic)?)),
            Ok(_) => Err(invalid("decoder emitted non-video data")),
            Err(ox::Error::NeedMore) if !self.draining => {
                self.pending = false;
                Ok(RecvStatus::NeedMore)
            }
            Err(ox::Error::Eof) if self.draining => {
                self.pending = false;
                Ok(RecvStatus::Eof)
            }
            Err(e) => Err(invalid(e)),
        }
    }
    fn flush(&mut self) {
        self.decoder = None;
        self.clocks.clear();
        self.pending = false;
        self.draining = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
