//! Packet-fed, native-plane Motion JPEG decode. Each packet is one picture.
use wedeo_core::*;
use wedeo_syntax::mjpeg::signal;

fn invalid(reason: impl ToString) -> Error {
    Error::invalid_data("mjpeg", reason.to_string())
}
pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Mjpeg,
            name: "mjpeg",
            long_name: "Motion JPEG (OxideAV)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, track: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let video = track
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?
            .clone();
        if video.width == 0
            || video.height == 0
            || u64::from(video.width) * u64::from(video.height) > 32 * 1024 * 1024
        {
            return Err(invalid("invalid MJPEG geometry"));
        }
        Ok(Box::new(Pictures {
            video,
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Pixels(Vec<u8>);
impl ExternalCpuBuffer for Pixels {
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}
struct Pictures {
    video: VideoStreamParams,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(invalid("packet after EOS"));
        }
        let bytes = p
            .data
            .as_slice()
            .ok_or_else(|| invalid("expected CPU packet"))?;
        let opts = oxideav_mjpeg::DecodeOptions::new()
            .with_max_width(Some(self.video.width))
            .with_max_height(Some(self.video.height))
            .with_max_pixels(Some(32 * 1024 * 1024))
            .with_max_bytes(Some(128 * 1024 * 1024))
            .with_strict(true);
        let img = oxideav_mjpeg::decode_with(bytes, &opts).map_err(invalid)?;
        if (img.width, img.height) != (self.video.width, self.video.height) {
            return Err(invalid("field pictures or changed MJPEG geometry"));
        }
        let (layout, color) = signal(bytes, img.format, img.precision, self.video.color)
            .ok_or_else(|| {
                Error::unsupported("mjpeg", "unsupported decoded pixel layout or precision")
            })?;
        if img.planes.len() != layout.plane_count() {
            return Err(invalid("wrong decoded plane count"));
        }
        let mut planes = Vec::with_capacity(img.planes.len());
        for (i, src) in img.planes.into_iter().enumerate() {
            let (w, h) = layout
                .plane_dims(img.width, img.height, i)
                .ok_or_else(|| invalid("invalid plane geometry"))?;
            if src.stride < w || src.stride.checked_mul(h).is_none_or(|n| src.data.len() < n) {
                return Err(invalid("short decoded image plane"));
            }
            // OxideAV expands equivalent non-unit sampling (e.g. 2x2,1x2,1x2)
            // by exact sample replication. Recover the coded chroma grid.
            let expanded = i > 0
                && img.format == oxideav_mjpeg::PixelFormat::YuvJ444P
                && layout != PixelLayout::YUV444P;
            let (data, stride) = if expanded {
                let full_w = img.width as usize;
                let full_h = img.height as usize;
                if src.stride < full_w
                    || src
                        .stride
                        .checked_mul(full_h)
                        .is_none_or(|n| n > src.data.len())
                {
                    return Err(invalid("short expanded chroma plane"));
                }
                let step_y = if layout == PixelLayout::YUV420P { 2 } else { 1 };
                let mut plane = Vec::with_capacity(w * h);
                for row in src
                    .data
                    .chunks_exact(src.stride)
                    .take(full_h)
                    .step_by(step_y)
                {
                    plane.extend(row[..full_w].iter().step_by(2).copied());
                }
                (plane, w)
            } else {
                (src.data, src.stride)
            };
            planes.push(BorderedPlane::from_buffer(
                Buffer::from_external(Box::new(Pixels(data))),
                0,
                stride as isize,
                w,
                h,
            ));
        }
        let mut f = VideoFrame::from_planes(img.width, img.height, layout, planes);
        f.color = color;
        f.crop = self.video.crop;
        f.sar = self.video.sar;
        f.pts = p.pts;
        f.pkt_dts = p.dts;
        f.duration = p.duration;
        f.time_base = p.time_base;
        f.picture_type = PictureType::I;
        f.flags.insert(FrameFlags::KEY);
        self.ready = Some(f);
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(f) = self.ready.take() {
            RecvStatus::Ready(MediaUnit::Video(f))
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.ready = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
