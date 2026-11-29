//! SMPTE RDD 36 framing and entropy decoding through OxideAV. The integer
//! dequantization, shifts, block order and clipping follow FFmpeg n9.1
//! libavcodec/{proresdec,proresdsp,simple_idct_template}. LGPL-2.1-or-later.
use std::sync::Arc;

use oxideav_prores::{entropy, frame, quant, slice};
use wedeo_core::*;

fn invalid(d: impl ToString) -> Error {
    Error::invalid_data("prores", d.to_string())
}

pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Prores,
            name: "prores",
            long_name: "ProRes 422 and 4444",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = t
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?;
        let tag = t.codec_tag;
        Ok(Box::new(Pictures {
            tag,
            pool: ctx.pool,
            color: v.color,
            sar: v.sar,
            crop: v.crop,
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}

struct Pictures {
    tag: u32,
    pool: Arc<BufferPool>,
    color: ColorDesc,
    sar: Rational,
    crop: CropRect,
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
        let (header, mut body) = frame::parse_frame(p.data.data()).map_err(invalid)?;
        let w = u32::from(header.width);
        let h = u32::from(header.height);
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 32 * 1024 * 1024 {
            return Err(invalid("invalid picture dimensions"));
        }
        let (layout, mut color) = wedeo_syntax::prores::picture_signal(p.data.data(), self.tag)
            .ok_or_else(|| invalid("invalid ProRes picture header"))?;
        color.chroma_location = self.color.chroma_location;
        let mut planes = Vec::with_capacity(layout.plane_count());
        for i in 0..layout.plane_count() {
            let (width, height) = layout
                .plane_dims(w, h, i)
                .ok_or_else(|| invalid("bad plane geometry"))?;
            planes.push(BorderedPlane::new_reused(
                &self.pool,
                width,
                height,
                BorderPadding::NONE,
            ));
        }
        let fields: &[usize] = match header.interlace_mode {
            0 => &[0],
            1 => &[0, 1],
            2 => &[1, 0],
            _ => return Err(invalid("invalid interlace mode")),
        };
        for &field in fields {
            body = read_picture(
                &header,
                body,
                &mut planes,
                layout.depth == SampleDepth::U12,
                field,
                fields.len(),
            )?;
        }
        let mut f = VideoFrame::from_planes(w, h, layout, planes);
        f.pts = p.pts;
        f.pkt_dts = p.dts;
        f.duration = p.duration;
        f.time_base = p.time_base;
        f.color = color;
        if header.interlace_mode != 0 {
            f.flags.insert(FrameFlags::INTERLACED);
        }
        if header.interlace_mode == 1 {
            f.flags.insert(FrameFlags::TOP_FIELD_FIRST);
        }
        f.sar = self.sar;
        f.crop = self.crop;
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

fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = input
        .split_at_checked(n)
        .ok_or_else(|| invalid("truncated picture or slice"))?;
    *input = tail;
    Ok(head)
}

fn read_picture<'a>(
    fh: &frame::FrameHeader,
    data: &'a [u8],
    planes: &mut [BorderedPlane],
    deep: bool,
    field: usize,
    step: usize,
) -> Result<&'a [u8]> {
    let (ph, _) = frame::parse_picture_header(data).map_err(invalid)?;
    let (pic, rest) = data
        .split_at_checked(ph.picture_size as usize)
        .ok_or_else(|| invalid("truncated picture"))?;
    let mut cursor = pic
        .get(ph.picture_header_size as usize..)
        .ok_or_else(|| invalid("invalid picture header length"))?;
    let mbs_x = usize::from(fh.width).div_ceil(16);
    let height = (usize::from(fh.height) - field).div_ceil(step);
    let mbs_y = height.div_ceil(16);
    let widths = frame::compute_slice_sizes(mbs_x, ph.log2_desired_slice_size_in_mb);
    let mut table = take(&mut cursor, 2 * mbs_y * widths.len())?;
    let chroma_blocks = slice::chroma_blocks_per_mb(fh.chroma_format);
    let alpha = fh.alpha_channel_type;
    for my in 0..mbs_y {
        let mut mx = 0;
        for &nmb in &widths {
            let size = u16::from_be_bytes(take(&mut table, 2)?.try_into().unwrap());
            let bytes = take(&mut cursor, usize::from(size))?;
            let (sh, mut tail) = frame::parse_slice_header(bytes, alpha != 0).map_err(invalid)?;
            let y = take(&mut tail, sh.coded_size_of_y_data as usize)?;
            let cb = take(&mut tail, sh.coded_size_of_cb_data as usize)?;
            let cr_size = sh.coded_size_of_cr_data.map_or(tail.len(), usize::from);
            let cr = take(&mut tail, cr_size)?;
            let quant = sh
                .qscale()
                .ok_or_else(|| invalid("invalid quantizer index"))?;
            let scan = if step == 2 {
                &quant::INTERLACED_INV_SCAN
            } else {
                &quant::PROGRESSIVE_INV_SCAN
            };
            for (component, coded) in [y, cb, cr].into_iter().enumerate() {
                let n = if component == 0 { 4 } else { chroma_blocks };
                let block_count = n * nmb;
                // Some grayscale ProRes files carry no chroma coefficients. FFmpeg
                // reconstructs their zero blocks at the chroma midpoint.
                let scanned = if coded.is_empty() && component != 0 {
                    None
                } else {
                    Some(
                        entropy::decode_scanned_coefficients(coded, block_count).map_err(|e| {
                            invalid(format!("component {component} at MB ({mx},{my}): {e}"))
                        })?,
                    )
                };
                let weights = if component == 0 {
                    &fh.luma_qmat
                } else {
                    &fh.chroma_qmat
                };
                for block in 0..block_count {
                    let (mb, idx) = (block / n, block % n);
                    let (x, y) = if component == 0 {
                        ((mx + mb) * 16 + 8 * (idx % 2), my * 16 + 8 * (idx / 2))
                    } else {
                        (
                            (mx + mb) * chroma_blocks * 4 + 8 * (idx / 2),
                            my * 16 + 8 * (idx % 2),
                        )
                    };
                    let samples = if let Some(coefs) = &scanned {
                        let mut natural = [0i32; 64];
                        for (j, &position) in scan.iter().enumerate() {
                            natural[usize::from(position)] = coefs[j * block_count + block];
                        }
                        idct(&natural, weights, quant, deep)
                    } else {
                        [if deep { 2048 } else { 512 }; 64]
                    };
                    paste(&mut planes[component], x, y, field, step, &samples, 8);
                }
            }
            if alpha != 0 {
                // Only visible rows are required in the last slice. Files from Apple
                // can end the alpha run at the picture edge.
                let samples =
                    alpha_values(tail, nmb * 16 * (height - my * 16).min(16), alpha, deep)
                        .map_err(|e| invalid(format!("alpha at MB ({mx},{my}): {e}")))?;
                paste(
                    &mut planes[3],
                    mx * 16,
                    my * 16,
                    field,
                    step,
                    &samples,
                    nmb * 16,
                );
            }
            mx += nmb;
        }
    }
    Ok(rest)
}

// Decode alpha differences and repeat runs. A final difference can fill the
// slice by itself; FFmpeg does not require a run code after the last sample.
fn alpha_values(data: &[u8], count: usize, kind: u8, deep: bool) -> Result<Vec<u16>> {
    let bits = if kind == 1 { 8 } else { 16 };
    let depth = if deep { 12 } else { 10 };
    let mask = (1i32 << bits) - 1;
    let mut previous = mask;
    let mut reader = BitReader::new(data);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let delta = if reader.read_bool()? {
            reader.read_bits(bits)? as i32
        } else {
            let code = reader.read_bits(if bits == 16 { 7 } else { 4 })? as i32;
            let size = (code + 2) >> 1;
            if code & 1 != 0 { -size } else { size }
        };
        previous = (previous + delta) & mask;
        let a = previous as u16;
        let sample = if bits == 8 {
            (a << (depth - 8)) | (a >> (16 - depth))
        } else {
            a >> (16 - depth)
        };
        out.push(sample);
        if out.len() == count {
            break;
        }
        if reader.read_bool()? {
            continue;
        }
        let mut run = reader.read_bits(4)? as usize;
        if run == 0 {
            run = reader.read_bits(11)? as usize;
        }
        out.resize((out.len() + run).min(count), sample);
    }
    Ok(out)
}

fn paste(
    plane: &mut BorderedPlane,
    x: usize,
    y: usize,
    field: usize,
    step: usize,
    src: &[u16],
    stride: usize,
) {
    for (dy, row) in src.chunks_exact(stride).enumerate() {
        let Some(dest) = plane.row_mut((y + dy) * step + field) else {
            break;
        };
        if let Some(dst) = dest.get_mut(x * 2..) {
            for (slot, &sample) in dst.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                *slot = sample.to_le_bytes();
            }
        }
    }
}

// A separable 8-point inverse transform. Keep the signed 16-bit intermediate
// and signed 32-bit accumulator wrap used by FFmpeg's integer implementation.
fn transform(x: [i16; 8], w: [i64; 7], round: i64, shift: u32) -> [i16; 8] {
    let [a, b, c, d, e, f, g, h] = x.map(i64::from);
    let [w1, w2, w3, w4, w5, w6, w7] = w;
    let base = w4 * a + round;
    let even = [
        base + w2 * c + w4 * e + w6 * g,
        base + w6 * c - w4 * e - w2 * g,
        base - w6 * c - w4 * e + w2 * g,
        base - w2 * c + w4 * e - w6 * g,
    ];
    let odd = [
        w1 * b + w3 * d + w5 * f + w7 * h,
        w3 * b - w7 * d - w1 * f - w5 * h,
        w5 * b - w1 * d + w7 * f + w3 * h,
        w7 * b - w5 * d + w3 * f - w1 * h,
    ];
    let mut out = [0; 8];
    for i in 0..4 {
        out[i] = (((even[i] + odd[i]) as i32) >> shift) as i16;
        out[7 - i] = (((even[i] - odd[i]) as i32) >> shift) as i16;
    }
    out
}
fn idct(coeff: &[i32; 64], qmat: &[u8; 64], q: i32, deep: bool) -> [u16; 64] {
    let (weights, rs, cs, max) = if deep {
        (
            [45451, 42813, 38531, 32767, 25746, 17734, 9041],
            16,
            17,
            4091,
        )
    } else {
        (
            [22725, 21407, 19265, 16384, 12873, 8867, 4520],
            15,
            18,
            1019,
        )
    };
    let mut block = [0i16; 64];
    for (i, c) in block.iter_mut().enumerate() {
        *c = coeff[i].wrapping_mul(i32::from(qmat[i]) * q) as i16;
    }
    for row in block.as_chunks_mut::<8>().0 {
        *row = if row[1..].iter().all(|&v| v == 0) {
            [((i32::from(row[0]) + 1) >> 1) as i16; 8]
        } else {
            transform(*row, weights, 1 << (rs - 1), rs)
        };
    }
    let mut samples = [0u16; 64];
    for x in 0..8 {
        let mut col = std::array::from_fn(|y| block[y * 8 + x]);
        col[0] = col[0].wrapping_add(8192);
        let col = transform(
            col,
            weights,
            ((1 << (cs - 1)) / weights[3]) * weights[3],
            cs,
        );
        for (y, s) in col.into_iter().enumerate() {
            samples[8 * y + x] = s.clamp(4, max) as u16;
        }
    }
    samples
}

/// Select the coded profile tag and a compatible planar encoder input.
/// Like prores_ks, automatic selection uses HQ for subsampled video and
/// 4444 when the source needs full chroma resolution or alpha.
pub fn prores_output_format(
    layout: PixelLayout,
    name: Option<&str>,
    alpha: Option<&str>,
) -> Result<(u32, PixelLayout)> {
    use oxideav_prores::frame::Profile::*;
    let profile = match name {
        None | Some("auto" | "-1") => {
            if layout.alpha != AlphaMode::None
                || layout.model == ColorModel::Rgb
                || layout.subsampling == Subsampling::Cs444
            {
                Prores4444
            } else {
                Hq
            }
        }
        Some("proxy" | "0") => Proxy,
        Some("lt" | "1") => Lt,
        Some("standard" | "2") => Standard,
        Some("hq" | "3") => Hq,
        Some("4444" | "4") => Prores4444,
        Some("4444xq" | "xq" | "5") => Prores4444Xq,
        _ => return Err(invalid("unknown ProRes profile")),
    };
    let high = matches!(profile, Prores4444 | Prores4444Xq);
    let depth = if high && layout.depth.bits() > 10 {
        SampleDepth::U12
    } else {
        SampleDepth::U10
    };
    let use_alpha = match alpha {
        None | Some("8" | "16") => high && layout.alpha != AlphaMode::None,
        Some("0") => false,
        _ => {
            return Err(Error::unsupported(
                "prores encoder",
                "alpha_bits must be 0, 8 or 16",
            ));
        }
    };
    let surface = PixelLayout {
        depth,
        alpha: if use_alpha {
            AlphaMode::Straight
        } else {
            AlphaMode::None
        },
        ..if high {
            PixelLayout::YUV444P
        } else {
            PixelLayout::YUV422P
        }
    };
    Ok((u32::from_be_bytes(*profile.fourcc()), surface))
}

pub(crate) fn encode_config(
    t: &TrackDescriptor,
    v: &VideoStreamParams,
    opts: &[(&str, &str)],
) -> Result<oxideav_prores::encoder::EncoderConfig> {
    let requested = opts
        .iter()
        .rev()
        .find(|(k, _)| *k == "profile")
        .map(|(_, v)| *v);
    let (default_tag, _) = prores_output_format(v.layout, requested, None)?;
    if requested.is_some() && t.codec_tag != 0 && t.codec_tag != default_tag {
        return Err(invalid("track tag conflicts with requested ProRes profile"));
    }
    let tag = if t.codec_tag == 0 {
        default_tag
    } else {
        t.codec_tag
    };
    let profile = oxideav_prores::profile_for_fourcc(&tag.to_be_bytes())
        .ok_or_else(|| invalid("invalid ProRes tag"))?;
    let mut cfg = oxideav_prores::encoder::EncoderConfig {
        profile: Some(profile),
        alpha_channel_type: (v.layout.alpha != AlphaMode::None)
            .then_some(oxideav_prores::alpha::AlphaChannelType::Sixteen),
        quant_matrices: Some(quant::QuantMatrices::signature_for_profile(profile)),
        explicit_qmat_carriage: true,
        rate_control: v.bit_rate > 0,
        meta: Some(frame::FrameMeta {
            aspect_ratio_information: 0,
            frame_rate_code: frame::frame_rate_code_from_rational(oxideav_core::Rational::new(
                v.avg_frame_rate.num.into(),
                v.avg_frame_rate.den.into(),
            )),
            color_primaries: v.color.primaries as u8,
            transfer_characteristic: v.color.transfer as u8,
            matrix_coefficients: v.color.matrix as u8,
        }),
        ..Default::default()
    };
    if cfg.rate_control && !v.avg_frame_rate.is_valid() {
        return Err(invalid("target bitrate requires a known frame rate"));
    }
    if cfg.rate_control
        && (v.bit_rate as u64)
            .checked_mul(v.avg_frame_rate.den as u64)
            .is_none()
    {
        return Err(invalid(
            "target bitrate and frame rate exceed integer range",
        ));
    }
    if opts
        .iter()
        .any(|(key, v)| *key == "flags" && matches!(*v, "+ildct" | "ildct"))
    {
        cfg.interlace_mode = 2;
    }
    for &(key, value) in opts {
        match key {
            "q" => {
                cfg.quantization_index = Some(
                    value
                        .parse()
                        .map_err(|_| invalid("invalid quantization index"))?,
                )
            }
            "quant_mat" => {
                use frame::Profile::*;
                let m = match value {
                    "auto" | "-1" => continue,
                    "default" | "6" => {
                        cfg.quant_matrices = None;
                        cfg.explicit_qmat_carriage = false;
                        continue;
                    }
                    "proxy" | "0" => Proxy,
                    "lt" | "2" => Lt,
                    "standard" | "3" => Standard,
                    "hq" | "4" => Hq,
                    _ => return Err(invalid("unsupported quantization matrix")),
                };
                let mut q = quant::QuantMatrices::signature_for_profile(m);
                q.chroma = q.luma;
                cfg.quant_matrices = Some(q);
            }
            "alpha_bits" => match value {
                "8" if v.layout.alpha != AlphaMode::None => {
                    cfg.alpha_channel_type = Some(oxideav_prores::alpha::AlphaChannelType::Eight)
                }
                "0" | "8" | "16" => (),
                _ => return Err(invalid("invalid coded alpha depth")),
            },
            "mbs_per_slice" => {
                cfg.mbs_per_slice = Some(value.parse().map_err(|_| invalid("invalid slice width"))?)
            }
            "vendor" if value.len() == 4 => (),
            "profile" => (),
            "flags" if matches!(value, "ildct" | "+ildct" | "-ildct") => (),
            "top" => {
                return Err(Error::unsupported(
                    "prores encoder",
                    "use the setfield filter to set input field parity",
                ));
            }
            "field_order" => {
                cfg.interlace_mode = match value {
                    "progressive" => 0,
                    "tt" => 1,
                    "bb" => 2,
                    _ => return Err(invalid("expected progressive, tt or bb field order")),
                }
            }
            _ => {
                return Err(Error::unsupported(
                    "prores encoder",
                    format!("unsupported option '{key}'"),
                ));
            }
        }
    }
    Ok(cfg)
}
