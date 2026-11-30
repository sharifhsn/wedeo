//! JPEG 2000 Part 1 movie decoder and shared bounded component decode.
use openjp2::{CoreImage, DecodeLimits, Decoder as J2k, DecoderSettings, Stream};
use wedeo_core::*;
use wedeo_syntax::jpeg2000::{Signal, signal};

mod encoder;
mod sequence;
pub use sequence::open_sequence;
pub(crate) fn register(reg: &mut Registry) {
    reg.register_encoder(std::sync::Arc::new(encoder::Factory));
    reg.register_muxer(std::sync::Arc::new(sequence::PipeFactory));
    reg.register_demuxer(std::sync::Arc::new(sequence::SequenceFactory));
    reg.register_decoder(std::sync::Arc::new(Factory));
}

fn invalid(reason: impl ToString) -> Error {
    Error::invalid_data("jpeg2000", reason.to_string())
}
pub fn decode_components(bytes: Vec<u8>, reduce: u32) -> Result<CoreImage> {
    if bytes.len() > 256 * 1024 * 1024 {
        return Err(invalid("encoded image exceeds 256 MiB"));
    }
    let mut decoder =
        J2k::new(openjp2::detect_format(&bytes).map_err(invalid)?).map_err(invalid)?;
    decoder
        .apply_settings(&DecoderSettings {
            reduce,
            ..Default::default()
        })
        .map_err(invalid)?;
    decoder.set_strict(true).map_err(invalid)?;
    decoder
        .set_limits(
            DecodeLimits::new()
                .max_tile_pixels(32 * 1024 * 1024)
                .max_mem_alloc(512 * 1024 * 1024)
                .max_metadata_len(16 * 1024 * 1024),
        )
        .map_err(invalid)?;
    let mut stream = Stream::from_bytes(bytes);
    let header = decoder.read_header(&mut stream).map_err(invalid)?;
    if header.width() == 0
        || header.height() == 0
        || u64::from(header.width()) * u64::from(header.height()) > 32 * 1024 * 1024
    {
        return Err(invalid("invalid JPEG 2000 image size"));
    }
    if !(1..=4).contains(&header.num_components()) {
        return Err(Error::unsupported(
            "jpeg2000",
            "expected one through four components",
        ));
    }
    let image = decoder.decode(&mut stream).map_err(invalid)?;
    decoder.end_decompress(&mut stream).map_err(invalid)?;
    Ok(image)
}
pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Jpeg2000,
            name: "jpeg2000",
            long_name: "JPEG 2000 (Rust OpenJPEG)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        let params = t
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?
            .clone();
        Ok(Box::new(Pictures {
            params,
            pool: ctx.pool,
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Pictures {
    params: VideoStreamParams,
    pool: std::sync::Arc<BufferPool>,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}

pub fn component_frame(
    signal: Signal,
    img: CoreImage,
    pool: &std::sync::Arc<BufferPool>,
) -> Result<VideoFrame> {
    let Signal {
        width,
        height,
        layout,
        order,
    } = signal;
    let packed = layout.packing == PlanePacking::Packed;
    let out_bits = if layout == PixelLayout::XYZ12LE {
        16
    } else {
        layout.depth.bits()
    };
    let bytes = layout.depth.bytes_per_sample();
    let mut planes = Vec::with_capacity(layout.plane_count());
    for i in 0..layout.plane_count() {
        let (w, h) = layout
            .plane_dims(width, height, i)
            .ok_or_else(|| invalid("unknown picture plane"))?;
        let mut plane = BorderedPlane::new_reused(pool, w, h, BorderPadding::NONE);
        let channels = if packed { img.comps.len() } else { 1 };
        for channel in 0..channels {
            let c = img
                .comps
                .get(order[if packed { channel } else { i }])
                .ok_or_else(|| invalid("missing decoded component"))?;
            if c.w as usize * channels * bytes != w
                || c.h as usize != h
                || c.data.len() != c.w as usize * h
                || !(1..=u32::from(out_bits)).contains(&c.prec)
            {
                return Err(invalid("decoded component disagrees with SIZ"));
            }
            let bias = if c.sgnd == 0 { 0 } else { 1 << (c.prec - 1) };
            let max = (1 << c.prec) - 1;
            let shift = u32::from(out_bits) - c.prec;
            for (y, src) in c.data.chunks_exact(c.w as usize).enumerate() {
                let row = plane
                    .row_mut(y)
                    .ok_or_else(|| invalid("missing output row"))?;
                for (&value, pixel) in src.iter().zip(row.chunks_exact_mut(bytes * channels)) {
                    let v = ((value.saturating_add(bias).clamp(0, max)) << shift) as u16;
                    let k = channel * bytes;
                    pixel[k..k + bytes].copy_from_slice(&v.to_le_bytes()[..bytes]);
                }
            }
        }
        planes.push(plane);
    }
    Ok(VideoFrame::from_planes(width, height, layout, planes))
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
            return Err(invalid("sample after EOS"));
        }
        let data = p
            .data
            .as_slice()
            .ok_or_else(|| invalid("expected CPU packet"))?;
        let info = signal(data)?;
        if (info.width, info.height) != (self.params.width, self.params.height) {
            return Err(invalid("JPEG 2000 movie geometry changed"));
        }
        let mut f = component_frame(info, decode_components(data.to_vec(), 0)?, &self.pool)?;
        f.color = self.params.color;
        f.sar = self.params.sar;
        f.crop = self.params.crop;
        f.picture_type = PictureType::I;
        f.flags.insert(FrameFlags::KEY);
        f.pts = p.pts;
        f.pkt_dts = p.dts;
        f.duration = p.duration;
        f.time_base = p.time_base;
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
