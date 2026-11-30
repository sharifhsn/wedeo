//! Intra-only JPEG 2000 movie output using per-picture component planes.
use super::invalid;
use openjp2::{ColorSpace, CoreImage, CoreImageComp, EncodeParameters, Image, ProgressionOrder};
use wedeo_core::*;

pub(super) struct Factory;
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Jpeg2000,
            name: "jpeg2000",
            long_name: "JPEG 2000 Part 1 (Rust OpenJPEG)",
            media_type: MediaType::Video,
        }
    }
    fn open(
        &self,
        track: &TrackDescriptor,
        ctx: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        self.open_with_options(track, ctx, pass, &[])
    }
    fn open_with_options(
        &self,
        track: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
        opts: &[(&str, &str)],
    ) -> Result<Box<dyn Encoder>> {
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("expected video stream"))?;
        if !matches!(pass, PassMode::Single) || v.bit_rate > 0 {
            return Err(invalid(
                "JPEG 2000 accepts single-pass explicit layer rates",
            ));
        }
        if v.width == 0
            || v.height == 0
            || u64::from(v.width) * u64::from(v.height) > 32 * 1024 * 1024
        {
            return Err(invalid("invalid JPEG 2000 frame size"));
        }
        let l = v.layout;
        let allowed = matches!(
            l,
            PixelLayout::RGB24
                | PixelLayout::RGBA8
                | PixelLayout::RGB48LE
                | PixelLayout::RGBA64LE
                | PixelLayout::GRAY8
                | PixelLayout::GRAY16LE
                | PixelLayout::GRAY10LE
                | PixelLayout::GRAY12LE
                | PixelLayout::YA8
                | PixelLayout::YA16LE
        ) || l.packing == PlanePacking::Planar
            && l.endian == Endian::Little
            && matches!(l.order, CompOrder::Yuv | CompOrder::Gbr)
            && matches!(
                l.subsampling,
                Subsampling::Cs420 | Subsampling::Cs422 | Subsampling::Cs444
            )
            && matches!(
                l.depth,
                SampleDepth::U8
                    | SampleDepth::U10
                    | SampleDepth::U12
                    | SampleDepth::U14
                    | SampleDepth::U16
            );
        if !allowed {
            return Err(invalid("unsupported JPEG 2000 encoder pixel layout"));
        }
        let (mut tw, mut th) = (256u32, 256u32);
        let mut boxed = true;
        let mut params = EncodeParameters::new().irreversible(true);
        for &(k, val) in opts {
            match k {
                "pred" => {
                    params = params.irreversible(match val {
                        "0" | "dwt97int" => true,
                        "1" | "dwt53" => false,
                        _ => return Err(invalid("unknown JPEG 2000 DWT")),
                    })
                }
                "format" => {
                    boxed = match val {
                        "jp2" | "1" => true,
                        "j2k" | "0" => false,
                        _ => return Err(invalid("unknown JPEG 2000 packaging")),
                    }
                }
                "prog" => {
                    params = params.progression_order(match val {
                        "0" | "lrcp" => ProgressionOrder::Lrcp,
                        "1" | "rlcp" => ProgressionOrder::Rlcp,
                        "2" | "rpcl" => ProgressionOrder::Rpcl,
                        "3" | "pcrl" => ProgressionOrder::Pcrl,
                        "4" | "cprl" => ProgressionOrder::Cprl,
                        _ => return Err(invalid("unknown JPEG 2000 progression")),
                    })
                }
                "tile_width" | "tile_height" => {
                    let n = val
                        .parse::<u32>()
                        .ok()
                        .filter(|n| (1..=1 << 30).contains(n))
                        .ok_or_else(|| invalid("invalid JPEG 2000 tile dimension"))?;
                    if k == "tile_width" { tw = n } else { th = n }
                }
                "layer_rates" => {
                    let n = val
                        .parse::<f32>()
                        .ok()
                        .filter(|n| n.is_finite() && *n >= 1.)
                        .ok_or_else(|| {
                            invalid("expected one finite layer compression ratio >= 1")
                        })?;
                    params = params.layer_rate(n);
                }
                _ => return Err(invalid(format!("unsupported JPEG 2000 encoder option {k}"))),
            }
        }
        tw = tw.min(v.width);
        th = th.min(v.height);
        // Tiny odd-origin edge tiles can degenerate at deep 9/7 levels.
        // Base the decomposition count on the smallest tile in either axis.
        let smallest = |extent: u32, tile: u32| match extent % tile {
            0 => tile,
            n => n,
        };
        let levels = smallest(v.width, tw)
            .min(smallest(v.height, th))
            .ilog2()
            .min(5)
            + 1;
        params = params.tile_size(tw, th).num_resolutions(levels);
        Ok(Box::new(Pictures {
            params,
            boxed,
            layout: l,
            w: v.width,
            h: v.height,
            track: track.id,
            ready: None,
            done: false,
        }))
    }
}
struct Pictures {
    params: EncodeParameters,
    boxed: bool,
    layout: PixelLayout,
    w: u32,
    h: u32,
    track: TrackId,
    ready: Option<Packet>,
    done: bool,
}
fn components(frame: &VideoFrame) -> Result<CoreImage> {
    let l = frame.layout;
    let w = frame.width;
    let h = frame.height;
    let alpha = l.alpha != AlphaMode::None;
    let count = if l.model == ColorModel::Gray { 1 } else { 3 } + usize::from(alpha);
    let color_space = match l.model {
        ColorModel::Gray => ColorSpace::Gray,
        ColorModel::Ycbcr => ColorSpace::Sycc,
        ColorModel::Rgb => ColorSpace::Srgb,
        _ => return Err(invalid("unsupported component colour space")),
    };
    let src = frame
        .planes()
        .ok_or_else(|| invalid("JPEG 2000 encoder expects CPU planes"))?;
    let packed = l.packing == PlanePacking::Packed;
    let bytes = l.depth.bytes_per_sample();
    let mut comps = Vec::with_capacity(count);
    for c in 0..count {
        let plane = if packed {
            0
        } else if l.order == CompOrder::Gbr {
            [2, 0, 1, 3][c]
        } else {
            c
        };
        let src = src
            .get(plane)
            .ok_or_else(|| invalid("missing input component plane"))?;
        let chroma = l.model == ColorModel::Ycbcr && matches!(c, 1 | 2);
        let (dx, dy) = if chroma {
            match l.subsampling {
                Subsampling::Cs420 => (2, 2),
                Subsampling::Cs422 => (2, 1),
                _ => (1, 1),
            }
        } else {
            (1, 1)
        };
        let (cw, ch) = (w.div_ceil(dx), h.div_ceil(dy));
        let step = if packed { count * bytes } else { bytes };
        let start = if packed { c * bytes } else { 0 };
        let mut values = Vec::with_capacity(cw as usize * ch as usize);
        let max = (1i32 << l.depth.bits()) - 1;
        for y in 0..ch as usize {
            let row = src
                .row(y)
                .and_then(|row| row.get(..cw as usize * step))
                .ok_or_else(|| invalid("short JPEG 2000 input row"))?;
            for px in row.chunks_exact(step) {
                let v = if bytes == 1 {
                    i32::from(px[start])
                } else {
                    i32::from(u16::from_le_bytes([px[start], px[start + 1]]))
                };
                if v > max {
                    return Err(invalid("source sample exceeds declared depth"));
                }
                values.push(v);
            }
        }
        comps.push(CoreImageComp {
            dx,
            dy,
            w: cw,
            h: ch,
            prec: l.depth.bits().into(),
            bpp: l.depth.bits().into(),
            alpha: u16::from(alpha && c == count - 1),
            data: values,
            ..Default::default()
        });
    }
    Ok(CoreImage {
        x1: w,
        y1: h,
        numcomps: count as u32,
        color_space,
        comps,
        ..Default::default()
    })
}
impl Encoder for Pictures {
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, hint: EncodeHint) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            self.done = true;
            return Ok(SendStatus::Accepted);
        };
        if self.done || hint.target_qp.is_some_and(|q| q != 0) {
            return Err(invalid("EOS or unsupported per-picture QP"));
        }
        let MediaUnit::Video(frame) = unit else {
            return Err(invalid("expected video picture"));
        };
        if (frame.width, frame.height, frame.layout) != (self.w, self.h, self.layout) {
            return Err(invalid("JPEG 2000 input geometry changed"));
        }
        let image = Image::from_core_image(components(frame)?);
        let data = if self.boxed {
            image.encode_jp2(self.params.clone())
        } else {
            image.encode(self.params.clone())
        }
        .map_err(invalid)?;
        let mut p = Packet::new(Buffer::from_slice(&data), self.track, frame.time_base);
        p.pts = frame.pts;
        p.dts = p.pts;
        p.duration = frame.duration;
        p.flags = PacketFlags::KEY;
        self.ready = Some(p);
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.ready.take() {
            RecvStatus::Ready(p)
        } else if self.done {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.ready = None;
        self.done = false;
    }
}
