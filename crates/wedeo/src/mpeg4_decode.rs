//! MPEG-4 Visual VOP reconstruction. Keep a compressed sample's clock attached
//! across reference-picture reordering and expose only the visible rectangle.
use oxideav_mpeg4video::{DecodedFrame, Mpeg4VideoDecoder, VopCodingType};
use std::collections::{BTreeMap, VecDeque};
use wedeo_core::*;

fn invalid(msg: impl ToString) -> Error {
    Error::invalid_data("mpeg4", msg.to_string())
}

pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Mpeg4,
            name: "mpeg4",
            long_name: "MPEG-4 Part 2 Visual",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, track: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("expected video parameters"))?;
        if v.width == 0
            || v.height == 0
            || u64::from(v.width) * u64::from(v.height) > 32 * 1024 * 1024
        {
            return Err(invalid("unsupported visible geometry"));
        }
        Ok(Box::new(Pictures {
            params: v.clone(),
            backend: new_decoder(),
            initialized: false,
            serial: 0,
            first_anchor: None,
            packed: Default::default(),
            last_display: None,
            clocks: BTreeMap::new(),
            ready: VecDeque::new(),
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}

fn new_decoder() -> Mpeg4VideoDecoder {
    Mpeg4VideoDecoder::with_options(oxideav_mpeg4video::compat::DecodeOptions {
        transform: oxideav_mpeg4video::idct::BlockIdct::Simple,
        ..oxideav_mpeg4video::compat::DecodeOptions::ecosystem()
    })
}
#[derive(Clone, Copy)]
struct Clock {
    pts: Timestamp,
    dts: Timestamp,
    duration: i64,
    base: Rational,
    discard: bool,
    fields: FrameFlags,
}
struct Pictures {
    params: VideoStreamParams,
    backend: Mpeg4VideoDecoder,
    initialized: bool,
    serial: i64,
    first_anchor: Option<Timestamp>,
    clocks: BTreeMap<i64, Clock>,
    packed: wedeo_syntax::mpeg4::PackedVops,
    last_display: Option<Timestamp>,
    ready: VecDeque<(DecodedFrame, Timestamp)>,
    drained: bool,
    health: StreamHealth,
}
impl Pictures {
    fn units(&mut self, data: &[u8], clock: Option<Clock>) -> Result<()> {
        let mut starts = data
            .windows(3)
            .enumerate()
            .filter_map(|(i, b)| (b == [0, 0, 1]).then_some(i))
            .peekable();
        if starts.peek().is_none() {
            return Err(invalid("missing MPEG-4 Visual start code"));
        }
        let mut coded_picture = false;
        while let Some(start) = starts.next() {
            let unit = &data[start..starts.peek().copied().unwrap_or(data.len())];
            let code = *unit.get(3).ok_or_else(|| invalid("truncated start code"))?;
            if (0x20..=0x2f).contains(&code) {
                let vol = oxideav_mpeg4video::vol::parse_video_object_layer(
                    unit,
                    self.backend.profile_level(),
                )
                .map_err(invalid)?;
                if (u32::from(vol.width), u32::from(vol.height))
                    != (self.params.width, self.params.height)
                    || vol.bits_per_pixel != 8
                {
                    return Err(Error::unsupported(
                        "mpeg4",
                        "changed geometry or unsupported sample depth",
                    ));
                }
                if vol
                    .sprite_geometry
                    .is_some_and(|s| u64::from(s.width) * u64::from(s.height) > 32 * 1024 * 1024)
                {
                    return Err(invalid("oversized sprite"));
                }
            }
            let id = if code == 0xb6 {
                if coded_picture {
                    return Err(Error::unsupported(
                        "mpeg4",
                        "packed VOPs need individual packet clocks",
                    ));
                }
                let mut value =
                    clock.ok_or_else(|| invalid("unexpected picture in track configuration"))?;
                let kind = unit.get(4).ok_or_else(|| invalid("empty VOP header"))? >> 6;
                // A keyframe seek into an open GOP can expose leading B-VOPs
                // whose earlier anchor is outside the selected stream window.
                if kind == 2
                    && self.first_anchor.is_some_and(|a| {
                        a.is_none() || matches!((value.pts.get(),a.get()),(Some(p),Some(k)) if p<k)
                    })
                {
                    continue;
                }
                if kind != 2 {
                    self.first_anchor = (kind == 0 && self.serial == 0).then_some(value.pts);
                }
                if let Some(vol) = self.backend.vol()
                    && vol.interlaced
                {
                    let vop =
                        oxideav_mpeg4video::vop::VopHeader::from_vol(vol, unit).map_err(invalid)?;
                    value.fields.insert(FrameFlags::INTERLACED);
                    value
                        .fields
                        .set(FrameFlags::TOP_FIELD_FIRST, vop.top_field_first);
                }
                if self.clocks.len() > 32 {
                    return Err(invalid("unresolved picture reordering"));
                }
                self.serial = self
                    .serial
                    .checked_add(1)
                    .ok_or_else(|| invalid("picture count overflow"))?;
                self.clocks.insert(self.serial, value);
                coded_picture = true;
                Some(self.serial)
            } else {
                None
            };
            let frames = self.backend.decode_with_pts(unit, id).map_err(invalid)?;
            let release = clock.map_or(Timestamp::NONE, |c| c.dts);
            self.ready.extend(frames.into_iter().map(|f| (f, release)));
        }
        Ok(())
    }
    fn picture(&mut self, f: DecodedFrame, release: Timestamp) -> Result<VideoFrame> {
        let c = f
            .pts()
            .and_then(|id| self.clocks.remove(&id))
            .ok_or_else(|| invalid("lost MPEG-4 picture clock"))?;
        let (w, h) = (self.params.width, self.params.height);
        if f.width() != w.next_multiple_of(16) as usize
            || f.height() != h.next_multiple_of(16) as usize
        {
            return Err(invalid("VOL and reconstructed geometry disagree"));
        }
        let mut planes = Vec::with_capacity(3);
        for (i, samples) in [f.luma_samples(), f.cb_samples(), f.cr_samples()]
            .into_iter()
            .enumerate()
        {
            let stride = if i == 0 { f.width() } else { f.width() / 2 };
            let (width, rows) = PixelLayout::YUV420P
                .plane_dims(w, h, i)
                .ok_or_else(|| invalid("missing plane"))?;
            if samples.len() < rows * stride || width > stride {
                return Err(invalid("short decoded plane"));
            }
            planes.push(BorderedPlane::from_buffer(
                Buffer::from_slice(samples),
                0,
                stride as isize,
                width,
                rows,
            ));
        }
        let mut pic = VideoFrame::from_planes(w, h, PixelLayout::YUV420P, planes);
        pic.picture_type = match f.coding_type() {
            VopCodingType::I => PictureType::I,
            VopCodingType::P => PictureType::P,
            VopCodingType::B => PictureType::B,
            VopCodingType::S => PictureType::S,
        };
        pic.flags
            .set(FrameFlags::KEY, pic.picture_type == PictureType::I);
        pic.flags.set(FrameFlags::DISCARD, c.discard);
        pic.flags.insert(c.fields);
        pic.pts = if !c.pts.is_none() {
            c.pts
        } else if !release.is_none() {
            release
        } else {
            self.last_display.unwrap_or(Timestamp::NONE)
        };
        self.last_display = pic.pts.checked_add(c.duration);
        pic.pkt_dts = release;
        pic.duration = c.duration;
        pic.time_base = c.base;
        pic.sar = self.params.sar;
        pic.color = self.params.color;
        pic.crop = self.params.crop;
        Ok(pic)
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if !self.ready.is_empty() {
            return Ok(SendStatus::Full);
        }
        if !self.initialized {
            let extra = std::mem::take(&mut self.params.extradata);
            let res = if extra.is_empty() {
                Ok(())
            } else {
                self.units(&extra, None)
            };
            self.params.extradata = extra;
            res?;
            self.initialized = true;
        }
        if let Some(p) = p {
            if self.drained {
                return Err(invalid("packet after EOS"));
            }
            let data = self.packed.next(&p.data)?;
            self.units(
                data.data(),
                Some(Clock {
                    pts: p.pts,
                    dts: p.dts,
                    duration: p.duration,
                    base: p.time_base,
                    discard: p.flags.contains(PacketFlags::DISCARD),
                    fields: FrameFlags::empty(),
                }),
            )?;
        } else if !self.drained {
            self.packed.finish();
            self.ready.extend(
                self.backend
                    .flush()
                    .into_iter()
                    .map(|f| (f, Timestamp::NONE)),
            );
            self.drained = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some((f, release)) = self.ready.pop_front() {
            return Ok(RecvStatus::Ready(MediaUnit::Video(
                self.picture(f, release)?,
            )));
        }
        if self.drained && !self.clocks.is_empty() {
            return Err(invalid("incomplete picture at end of stream"));
        }
        Ok(if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.backend = new_decoder();
        self.initialized = false;
        self.clocks.clear();
        self.ready.clear();
        self.drained = false;
        self.serial = 0;
        self.first_anchor = None;
        self.packed = Default::default();
        self.last_display = None;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
