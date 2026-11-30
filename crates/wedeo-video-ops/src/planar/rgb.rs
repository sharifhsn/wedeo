//! Fixed-point RGB input and output stages of FFmpeg's legacy CPU scaler.
//! Formulae follow n9.1 libswscale/input.c, output.c, utils.c and yuv2rgb.c.
use super::{Kernel, PlanarResize};
use crate::{CompiledSws, SwsBackend, SwsOpList, VideoContract};
use std::sync::Arc;
use wedeo_core::*;

fn unsupported(msg: &'static str) -> Error {
    Error::unsupported("RGB scale", msg)
}

#[derive(Clone, Copy)]
struct Packed {
    offsets: [usize; 4],
    step: usize,
}
impl Packed {
    fn for_layout(l: PixelLayout) -> Option<Self> {
        let (offsets, step) = match l {
            PixelLayout::RGB24 => ([0, 1, 2, 0], 3),
            PixelLayout::BGR24 => ([2, 1, 0, 0], 3),
            PixelLayout::RGBA8 => ([0, 1, 2, 3], 4),
            PixelLayout::BGRA8 => ([2, 1, 0, 3], 4),
            PixelLayout::ARGB8 => ([1, 2, 3, 0], 4),
            PixelLayout::ABGR8 => ([3, 2, 1, 0], 4),
            _ => return None,
        };
        Some(Self { offsets, step })
    }
}
/// Specialize the six channel orders once per picture. Fixed array lanes let
/// the compiler vectorize the row shuffle without alignment assumptions.
type ShuffleRow = fn(&[[u8; 4]], &mut [[u8; 4]]);
fn shuffle_row<const A: usize, const B: usize, const C: usize, const D: usize>(
    src: &[[u8; 4]],
    dst: &mut [[u8; 4]],
) {
    for (to, from) in dst.iter_mut().zip(src) {
        *to = [from[A], from[B], from[C], from[D]];
    }
}
fn packed_shuffle(src: Packed, dst: Packed) -> Option<ShuffleRow> {
    let mut order = [0; 4];
    for channel in 0..4 {
        order[dst.offsets[channel]] = src.offsets[channel];
    }
    match order {
        [0, 1, 2, 3] => None,
        [0, 3, 2, 1] => Some(shuffle_row::<0, 3, 2, 1>),
        [1, 2, 3, 0] => Some(shuffle_row::<1, 2, 3, 0>),
        [2, 1, 0, 3] => Some(shuffle_row::<2, 1, 0, 3>),
        [3, 0, 1, 2] => Some(shuffle_row::<3, 0, 1, 2>),
        [3, 2, 1, 0] => Some(shuffle_row::<3, 2, 1, 0>),
        _ => unreachable!("invalid packed RGB channel mapping"),
    }
}
mod wide;
pub fn supports(src: PixelLayout, dst: PixelLayout) -> bool {
    let rgb = |l: PixelLayout| {
        wide::planar_layout(l).is_some()
            || Packed::for_layout(l).is_some()
            || l.model == ColorModel::Rgb
                && l.packing == PlanePacking::Planar
                && l.order == CompOrder::Gbr
                && l.endian == Endian::Little
                && matches!(
                    l.depth,
                    SampleDepth::U8 | SampleDepth::U10 | SampleDepth::U12 | SampleDepth::U16
                )
    };
    (rgb(src) && (rgb(dst) || PlanarResize::supports(dst)))
        || (rgb(dst) && PlanarResize::supports(src))
}

/// Destination signaling follows the color model. A missing YUV matrix stays
/// unspecified in the container; the numerical transform defaults to BT.601.
pub fn output_color(src: PixelLayout, dst: PixelLayout, mut color: ColorDesc) -> ColorDesc {
    if dst.model == ColorModel::Rgb {
        color.matrix = MatrixCoefficients::Identity;
        color.range = ColorRange::Full;
        color.chroma_location = ChromaLocation::Unspecified;
    } else if src.model == ColorModel::Rgb && color.matrix == MatrixCoefficients::Identity {
        color.matrix = MatrixCoefficients::Unspecified;
    }
    color
}

fn table(m: MatrixCoefficients) -> Result<[i64; 4]> {
    Ok(match m {
        MatrixCoefficients::Identity
        | MatrixCoefficients::Unspecified
        | MatrixCoefficients::Bt470bg
        | MatrixCoefficients::Smpte170m => [104597, 132201, 25675, 53279],
        MatrixCoefficients::Bt709 => [117489, 138438, 13975, 34925],
        MatrixCoefficients::Fcc => [104448, 132798, 24759, 53109],
        MatrixCoefficients::Smpte240m => [117579, 136230, 16907, 35559],
        MatrixCoefficients::Bt2020Ncl => [110013, 140363, 12277, 42626],
        _ => return Err(unsupported("unsupported YUV conversion matrix")),
    })
}
fn rounded(n: i64, d: i64) -> i64 {
    (n + if n >= 0 { d / 2 } else { -(d / 2) }) / d
}
fn input_matrix(m: MatrixCoefficients) -> Result<[[i64; 3]; 3]> {
    let [vr, ub, ug, vg] = table(m)?;
    if vr == 104597 {
        let y = |v: f64| (v * 219.0 / 255.0 * 32768.0).round() as i64;
        let c = |v: f64| (v * 224.0 / 255.0 * 32768.0).round() as i64;
        return Ok([
            [y(0.299), y(0.587), y(0.114)],
            [c(-0.169), c(-0.331), c(0.5)],
            [c(0.5), c(-0.419), c(-0.081)],
        ]);
    }
    let one = 65536i64;
    let w = rounded(-one * one * ug, ub);
    let v = rounded(-one * one * vg, vr);
    let z = one * one - w - v;
    let cy = rounded((one * 255 / 219) * z, one);
    let cu = rounded(ub * z, one);
    let cv = rounded(vr * z, one);
    let q = 32768;
    Ok([
        [
            -rounded(q * v, cy),
            rounded(q * one * one, cy),
            -rounded(q * w, cy),
        ],
        [
            rounded(q * v, cu),
            -rounded(q * one * one, cu),
            rounded(q * (z + w), cu),
        ],
        [
            rounded(q * (v + z), cv),
            -rounded(q * one * one, cv),
            rounded(q * w, cv),
        ],
    ])
}

/// Integer YUV lookup used by FFmpeg for subsampled chroma and even-width packed output.
struct HalfChroma {
    cy: i64,
    base: i64,
    inc: [i64; 4],
}
impl HalfChroma {
    fn new(matrix: MatrixCoefficients, full: bool) -> Result<Self> {
        let [vr, ub, ug, vg] = table(matrix)?;
        let cy = if full { 65536 } else { 65536 * 255 / 219 };
        let inc = [vr, ub, -ug, -vg].map(|c| {
            let v = if full { c * 224 / 255 } else { c };
            (v * 65536 + 32768) / cy
        });
        let base = if full {
            0
        } else {
            326 * cy - (384 + 16) * 65536
        };
        Ok(Self { cy, base, inc })
    }
    fn gbr(&self, p: [i64; 3]) -> [u16; 3] {
        let [y, u, v] = p.map(|s| (s + (1 << 18)) >> 19);
        let adjust = |c: i64, x: i64| ((c * x.clamp(0, 255)) >> 16) - (c >> 9);
        let rgb =
            |bias: i64| ((self.base + (y + bias) * self.cy + 32768) >> 16).clamp(0, 255) as u16;
        let [vr, ub, ug, vg] = self.inc;
        [
            rgb(adjust(ug, u) + adjust(vg, v)),
            rgb(adjust(ub, u)),
            rgb(adjust(vr, v)),
        ]
    }
}

struct OutputMatrix {
    y: i64,
    offset: i64,
    vr: i64,
    ub: i64,
    ug: i64,
    vg: i64,
}
impl OutputMatrix {
    fn new(m: MatrixCoefficients, full: bool) -> Result<Self> {
        let [vr, ub, ug, vg] = table(m)?;
        let chroma = |v: i64| {
            let v = if full { v * 224 / 255 } else { v };
            (v + 4) >> 3
        };
        let cy = if full { 65536 } else { 65536 * 255 / 219 };
        Ok(Self {
            y: (cy + 4) >> 3,
            offset: if full { 0 } else { 8192 },
            vr: chroma(vr),
            ub: chroma(ub),
            ug: chroma(-ug),
            vg: chroma(-vg),
        })
    }
    fn gbr_q3(&self, y: i64, u: i64, v: i64) -> [u16; 3] {
        let l = ((y - (self.offset >> 6)) * self.y) >> 16;
        let (u, v) = (u - 1024, v - 1024);
        let clip = |c: i64| (l + c).clamp(0, 255) as u16;
        [
            clip(((u * self.ug) >> 16) + ((v * self.vg) >> 16)),
            clip((u * self.ub) >> 16),
            clip((v * self.vr) >> 16),
        ]
    }
    fn gbr(&self, s: [i64; 3], bits: u8, bias: i64, unsigned_chroma: bool) -> [u16; 3] {
        // The C kernels accumulate signed 32-bit lanes. In the 16-bit
        // path FFmpeg biases luma before adding chroma in 64-bit precision.
        if bits == 16 {
            let y = i64::from((s[0] - (1 << 30)) as i32 >> 14) + 65536 - self.offset;
            let y = i64::from((y * self.y + (1 << 13) - (1 << 29)) as i32);
            let chroma = |sum: i64| {
                let lane = (sum - (128 << 23)) as i32;
                if unsigned_chroma {
                    i64::from((lane as u32) >> 14)
                } else {
                    i64::from(lane >> 14)
                }
            };
            let u = chroma(s[1]);
            let v = chroma(s[2]);
            let clip = |c: i64| {
                let sum = y + i64::from(c as i32);
                let lane = if cfg!(target_arch = "x86_64") {
                    i64::from(sum as i32)
                } else {
                    sum
                };
                ((lane >> 14) + 32768).clamp(0, 65535) as u16
            };
            [
                clip(u * self.ug + v * self.vg),
                clip(u * self.ub),
                clip(v * self.vr),
            ]
        } else {
            let shift = 30 - bits;
            let y = i64::from((s[0] + bias) as i32 >> 10) - self.offset;
            let u = i64::from((s[1] + bias - (128 << 19)) as i32 >> 10);
            let v = i64::from((s[2] + bias - (128 << 19)) as i32 >> 10);
            let y = y * self.y + (1 << (shift - 1));
            let clip = |c: i64| (((y + c) as i32) >> shift).clamp(0, (1 << bits) - 1) as u16;
            [
                clip(u * self.ug + v * self.vg),
                clip(u * self.ub),
                clip(v * self.vr),
            ]
        }
    }
}

pub struct Backend {
    pub kernel: Kernel,
    pub accurate: bool,
    pub bitexact: bool,
    pub sar: Rational,
    pub input_range: ColorRange,
    pub input_matrix: MatrixCoefficients,
    pub input_location: ChromaLocation,
}
struct Scaler {
    filter: PlanarResize,
    src: VideoContract,
    dst: VideoContract,
    input: [[i64; 3]; 3],
    output: OutputMatrix,
    half_out: bool,
    packed_output16: bool,
    lookup: HalfChroma,
    packed_mmx: bool,
    semiplanar_input: bool,
    accurate: bool,
    sar: Rational,
}
fn yuv444(layout: PixelLayout, depth: SampleDepth) -> PixelLayout {
    PixelLayout {
        depth,
        ..if layout.alpha == AlphaMode::None {
            PixelLayout::YUV444P
        } else {
            PixelLayout::YUVA444P
        }
    }
}

impl SwsBackend for Backend {
    fn compile(&self, ops: &SwsOpList) -> Result<Box<dyn CompiledSws>> {
        self.compile_input(ops, false)
    }
}
/// RGB conversion after a native NV12/NV21 plane split.
pub struct SemiplanarInput(pub Backend);
impl SwsBackend for SemiplanarInput {
    fn compile(&self, ops: &SwsOpList) -> Result<Box<dyn CompiledSws>> {
        self.0.compile_input(ops, true)
    }
}
impl Backend {
    fn compile_input(
        &self,
        ops: &SwsOpList,
        semiplanar_input: bool,
    ) -> Result<Box<dyn CompiledSws>> {
        let mut src = ops.src.clone();
        let mut dst = ops.dst.clone();
        let input = wide::planar_layout(src.layout);
        let output = wide::planar_layout(dst.layout);
        if let Some(layout) = input {
            src.layout = layout;
        }
        if let Some(layout) = output {
            dst.layout = layout;
        }
        let inner = self.compile_planes(
            src,
            dst,
            input.is_some(),
            output.is_some(),
            semiplanar_input,
        )?;
        Ok(wide::wrap(inner, input, output.map(|_| ops.dst.layout)))
    }
}
impl Backend {
    fn compile_planes(
        &self,
        src: VideoContract,
        dst: VideoContract,
        packed_input16: bool,
        packed_output16: bool,
        semiplanar_input: bool,
    ) -> Result<Box<dyn CompiledSws>> {
        if !supports(src.layout, dst.layout) {
            return Err(unsupported("unsupported RGB layout"));
        }
        let mut input = src.clone();
        let mut output = dst.clone();
        input.color.chroma_location = self.input_location;
        input.color.range = self.input_range;
        if src.layout.model == ColorModel::Rgb {
            input.layout = yuv444(src.layout, SampleDepth::U16);
            input.color.range = ColorRange::Limited;
            input.color.chroma_location = ChromaLocation::Unspecified;
        }
        if dst.layout.model == ColorModel::Rgb {
            output.layout = yuv444(dst.layout, dst.layout.depth);
            output.color.range = input.color.range;
            output.color.chroma_location = ChromaLocation::Unspecified;
        }
        let half_out = (packed_output16 || Packed::for_layout(dst.layout).is_some())
            && dst.width.is_multiple_of(2)
            && src.layout.model == ColorModel::Ycbcr
            && matches!(
                src.layout.subsampling,
                Subsampling::Cs420 | Subsampling::Cs422 | Subsampling::Cs440
            );
        if half_out {
            output.layout.subsampling = Subsampling::Cs422;
        }
        let chroma_width = if matches!(
            output.layout.subsampling,
            Subsampling::Cs422 | Subsampling::Cs420
        ) {
            dst.width.div_ceil(2)
        } else {
            dst.width
        };
        if src.layout.model == ColorModel::Rgb
            && (src.layout.depth == SampleDepth::U8 || packed_input16)
            && src.width.is_multiple_of(2)
            && chroma_width <= src.width / 2
        {
            input.layout.subsampling = Subsampling::Cs422;
        }
        let mut filter =
            PlanarResize::convert(&input, &output, self.kernel, self.accurate, self.bitexact)?;
        for plane in &mut filter.planes {
            plane.unscaled_depth = None;
            plane.load_zero_taps = half_out && plane.y.taps <= 2 && plane.height > 1;
            plane.dither_input = src.layout.depth.bits() > 8;
        }
        let from = input_matrix(dst.color.matrix)?;
        let to = OutputMatrix::new(self.input_matrix, input.color.range == ColorRange::Full)?;
        let dst_layout = dst.layout;
        let dst_width = dst.width;
        Ok(Box::new(Scaler {
            filter,
            src,
            dst,
            input: from,
            output: to,
            packed_mmx: cfg!(target_arch = "x86_64")
                && half_out
                && !self.bitexact
                && dst_width >= 8
                && matches!(
                    dst_layout,
                    PixelLayout::RGBA8 | PixelLayout::BGRA8 | PixelLayout::BGR24
                ),
            accurate: self.accurate,
            half_out,
            packed_output16,
            semiplanar_input,
            lookup: HalfChroma::new(self.input_matrix, input.color.range == ColorRange::Full)?,
            sar: self.sar,
        }))
    }
}

fn alloc(pool: &Arc<BufferPool>, layout: PixelLayout, w: u32, h: u32) -> Vec<BorderedPlane> {
    (0..layout.plane_count())
        .map(|i| {
            let (bytes, rows) = layout.plane_dims(w, h, i).expect("valid plane");
            BorderedPlane::new_reused(pool, bytes, rows, BorderPadding::NONE)
        })
        .collect()
}

impl Scaler {
    /// The direct BGR24 to 4:2:0 converter averages each visible two-by-two
    /// block before matrix conversion, including the duplicated odd bottom row.
    fn bgr_to_420(&self, frame: &mut VideoFrame, pool: &Arc<BufferPool>) -> Result<bool> {
        if frame.layout != PixelLayout::BGR24
            || !matches!(
                self.dst.layout,
                PixelLayout::YUV420P | PixelLayout::YUVA420P
            )
            || self.accurate
            || !frame.width.is_multiple_of(2)
            || (frame.width, frame.height) != (self.dst.width, self.dst.height)
        {
            return Ok(false);
        }
        let src = frame
            .planes()
            .and_then(|p| p.first())
            .ok_or_else(|| unsupported("missing BGR plane"))?;
        let width = frame.width as usize;
        let height = frame.height as usize;
        let mut output = alloc(pool, self.dst.layout, frame.width, frame.height);
        for (plane, out) in output.iter_mut().enumerate() {
            let chroma = matches!(plane, 1 | 2);
            let rows = if chroma { height.div_ceil(2) } else { height };
            for y in 0..rows {
                let row = out.row_mut(y).expect("allocated output row");
                if plane == 3 {
                    row[..width].fill(255);
                    continue;
                }
                let iy = if chroma { 2 * y } else { y };
                let read = |y| {
                    src.row(y)
                        .and_then(|r| r.get(..width * 3))
                        .ok_or_else(|| unsupported("short BGR input row"))
                };
                let a = read(iy)?;
                let b = read((iy + 1).min(height - 1))?;
                let [kr, kg, kb] = self.input[plane];
                let cols = if chroma { width / 2 } else { width };
                for (x, value) in row[..cols].iter_mut().enumerate() {
                    let channel = |c: usize| -> i64 {
                        if !chroma {
                            return i64::from(a[3 * x + c]);
                        }
                        let offset = 6 * x + c;
                        let [p, q, r, s] =
                            [a[offset], b[offset], a[offset + 3], b[offset + 3]].map(i64::from);
                        (p + q + r + s) >> 2
                    };
                    let bg = kb * channel(0) + kg * channel(1);
                    let r = kr * channel(2);
                    let sample = (bg + r) >> 15;
                    *value = (sample + if chroma { 128 } else { 16 }).clamp(0, 255) as u8;
                }
            }
        }
        frame.layout = self.dst.layout;
        frame.storage = VideoStorage::Cpu(output);
        Ok(true)
    }
    fn unscaled_packed(&self, frame: &mut VideoFrame, pool: &Arc<BufferPool>) -> Result<bool> {
        if (frame.width, frame.height) != (self.dst.width, self.dst.height) {
            return Ok(false);
        }
        let source = Packed::for_layout(frame.layout);
        let subsampled = matches!(
            frame.layout,
            PixelLayout::YUV420P | PixelLayout::YUVA420P | PixelLayout::YUV422P
        ) && frame.height.is_multiple_of(2)
            && !self.accurate
            && !self.semiplanar_input;
        if self.packed_output16 && self.dst.layout == PixelLayout::GBRP16LE && subsampled {
            wide::unscaled_rgb48(frame, pool, &self.lookup)?;
            return Ok(true);
        }
        let Some(dst) = Packed::for_layout(self.dst.layout) else {
            return Ok(false);
        };
        if source.is_none() && !subsampled {
            return Ok(false);
        }
        let planes = frame
            .planes()
            .ok_or_else(|| unsupported("requires CPU picture"))?;
        if let Some(src) = source
            && src.step == 4
            && dst.step == 4
        {
            if let Some(shuffle) = packed_shuffle(src, dst) {
                let mut plane = BorderedPlane::new_reused(
                    pool,
                    frame.width as usize * 4,
                    frame.height as usize,
                    BorderPadding::NONE,
                );
                for y in 0..frame.height as usize {
                    let bytes = frame.width as usize * 4;
                    let source = planes
                        .first()
                        .and_then(|p| p.row(y))
                        .and_then(|r| r.get(..bytes))
                        .ok_or_else(|| unsupported("short packed RGB row"))?;
                    let dest = plane.row_mut(y).expect("allocated RGB row");
                    shuffle(
                        source.as_chunks::<4>().0,
                        dest[..bytes].as_chunks_mut::<4>().0,
                    );
                }
                frame.storage = VideoStorage::Cpu(vec![plane]);
            }
            frame.layout = self.dst.layout;
            return Ok(true);
        }
        let mut output = alloc(pool, self.dst.layout, frame.width, frame.height);
        let accelerated = cfg!(target_arch = "x86_64")
            && frame.width >= 16
            && matches!(
                self.dst.layout,
                PixelLayout::RGB24 | PixelLayout::BGR24 | PixelLayout::RGBA8 | PixelLayout::BGRA8
            );
        for y in 0..frame.height as usize {
            let row = output[0].row_mut(y).expect("allocated row");
            let input = planes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let iy = if matches!(i, 1 | 2) && frame.layout.subsampling == Subsampling::Cs420
                    {
                        y / 2
                    } else {
                        y
                    };
                    let length = frame
                        .layout
                        .plane_dims(frame.width, frame.height, i)
                        .ok_or_else(|| unsupported("invalid input plane"))?
                        .0;
                    p.row(iy)
                        .and_then(|r| r.get(..length))
                        .ok_or_else(|| unsupported("short input row"))
                })
                .collect::<Result<Vec<_>>>()?;
            for x in 0..frame.width as usize {
                let rgba = if let Some(src) = source {
                    let px = &input[0][src.step * x..src.step * (x + 1)];
                    [
                        px[src.offsets[0]],
                        px[src.offsets[1]],
                        px[src.offsets[2]],
                        if src.step == 4 {
                            px[src.offsets[3]]
                        } else {
                            255
                        },
                    ]
                } else {
                    let (l, u, v) = (
                        i64::from(input[0][x]),
                        i64::from(input[1][x / 2]),
                        i64::from(input[2][x / 2]),
                    );
                    let [g, b, r] = if accelerated {
                        self.output.gbr_q3(l * 8, u * 8, v * 8)
                    } else {
                        self.lookup.gbr([l << 19, u << 19, v << 19])
                    };
                    [
                        r as u8,
                        g as u8,
                        b as u8,
                        input.get(3).map_or(255, |p| p[x]),
                    ]
                };
                for (i, &v) in rgba[..dst.step].iter().enumerate() {
                    row[x * dst.step + dst.offsets[i]] = v;
                }
            }
        }
        frame.layout = self.dst.layout;
        frame.storage = VideoStorage::Cpu(output);
        Ok(true)
    }
    fn convert_input(&self, frame: &mut VideoFrame, pool: &Arc<BufferPool>) -> Result<()> {
        let bits = frame.layout.depth.bits();
        let layout = self.filter.layout;
        let mut out = alloc(pool, layout, frame.width, frame.height);
        let src = frame
            .planes()
            .ok_or_else(|| unsupported("requires CPU planes"))?;
        if src.len() != frame.layout.plane_count() {
            return Err(unsupported("incorrect RGB plane count"));
        }
        let packed = Packed::for_layout(frame.layout);
        for y in 0..frame.height as usize {
            let rows = src
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let bytes = frame
                        .layout
                        .plane_dims(frame.width, frame.height, i)
                        .ok_or_else(|| unsupported("invalid RGB plane"))?
                        .0;
                    p.row(y)
                        .and_then(|r| r.get(..bytes))
                        .ok_or_else(|| unsupported("short RGB row"))
                })
                .collect::<Result<Vec<_>>>()?;
            let read = |x: usize, i: usize| -> i64 {
                if let Some(p) = packed {
                    return i64::from(rows[0][x * p.step + p.offsets[i]]);
                }
                let row = rows[[2, 0, 1, 3][i]];
                if bits == 8 {
                    i64::from(row[x])
                } else {
                    i64::from(u16::from_le_bytes([row[2 * x], row[2 * x + 1]]))
                }
            };
            for (i, dest) in out.iter_mut().enumerate() {
                let bytes = layout.plane_dims(frame.width, frame.height, i).unwrap().0;
                let row = &mut dest.row_mut(y).expect("allocated row")[..bytes];
                let paired = matches!(i, 1 | 2) && layout.subsampling == Subsampling::Cs422;
                for (x, word) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let value = if i == 3 {
                        let a = read(x, 3);
                        if packed.is_some() {
                            (a << 8) | ((a >> 2) << 2)
                        } else {
                            a << (16 - bits)
                        }
                    } else {
                        let coeff = self.input[i];
                        let base = if paired { 2 * x } else { x };
                        let channel = |c| {
                            let first = read(base, c);
                            if !paired {
                                return first;
                            }
                            let sum = first + read(base + 1, c);
                            if bits == 16 { (sum + 1) >> 1 } else { sum }
                        };
                        // Packed 16-bit readers average each channel before the
                        // matrix; the 8-bit reader retains the extra bit in the sum.
                        let extra = u8::from(paired && bits != 16);
                        let bias = if i == 0 { 16i64 } else { 128i64 };
                        let shift = if bits == 16 { 15 } else { bits + 1 } + extra;
                        let sum = coeff[0] * channel(0)
                            + coeff[1] * channel(1)
                            + coeff[2] * channel(2)
                            + (bias << (bits + 7 + extra));
                        ((sum + (1 << (shift - 1))) >> shift) << if bits < 16 { 2 } else { 0 }
                    };
                    *word = (value as u16).to_le_bytes();
                }
            }
        }
        frame.layout = layout;
        frame.storage = VideoStorage::Cpu(out);
        Ok(())
    }

    fn convert_output(&mut self, frame: &mut VideoFrame, pool: &Arc<BufferPool>) -> Result<()> {
        let bits = self.dst.layout.depth.bits();
        let w = self.dst.width as usize;
        let mut out = alloc(pool, self.dst.layout, self.dst.width, self.dst.height);
        let src = frame
            .planes()
            .ok_or_else(|| unsupported("requires CPU planes"))?;
        for p in &mut self.filter.planes {
            p.tags.fill(usize::MAX);
        }
        for y in 0..self.dst.height as usize {
            for p in &mut self.filter.planes {
                p.prepare(p.input_plane.and_then(|i| src.get(i)), y)?;
            }
            let mut rows = out
                .iter_mut()
                .map(|p| p.row_mut(y).expect("allocated row"))
                .collect::<Vec<_>>();
            let luma = &self.filter.planes[0].y;
            let chroma = &self.filter.planes[1].y;
            let pair = |w: &[i16]| {
                w.len() == 2 && w[0] >= 0 && w[1] >= 0 && i32::from(w[0]) + i32::from(w[1]) == 4096
            };
            let single = luma.taps == 1 && (chroma.taps == 1 || pair(chroma.row(y)));
            let two = pair(luma.row(y)) && pair(chroma.row(y));
            // FFmpeg's one- and two-tap packed RGB writers truncate the vertical sum.
            let bias = if Packed::for_layout(self.dst.layout).is_some() && (single || two) {
                0
            } else {
                512
            };
            // yuv2rgba64_full_1_c_template uses unsigned interpolation
            // coefficients for two chroma rows before its 14-bit shift.
            let unsigned_chroma = self.packed_output16
                && !self.half_out
                && single
                && chroma.taps == 2
                && chroma.row(y)[1] != 0;
            let fast = self.packed_mmx
                && y + 2 < self.dst.height as usize
                && (self.dst.layout != PixelLayout::RGBA8 || (!single && !two && !self.accurate));
            for x in 0..w {
                let read = |i: usize| {
                    self.filter.planes[i].vertical_sum(
                        if self.half_out && matches!(i, 1 | 2) {
                            x / 2
                        } else {
                            x
                        },
                        y,
                    )
                };
                // Match the single-/two-tap packed writers and the signed
                // high-product arithmetic used by the general x86 writer.
                let lane = |i: usize| {
                    let p = &self.filter.planes[i];
                    let col = if matches!(i, 1 | 2) { x / 2 } else { x };
                    let start = p.y.starts[y];
                    let tap =
                        |j: usize| i64::from(p.ring[((start + j) % p.y.taps) * p.width + col]);
                    let weights = p.y.row(y);
                    if single {
                        if matches!(i, 1 | 2) && weights.len() == 2 && weights[1] >= 2048 {
                            return i64::from((tap(0) + tap(1)) as u16 >> 5);
                        }
                        return tap(0) >> 4;
                    }
                    if two {
                        let delta = (tap(0) - tap(1)) as i16;
                        return (tap(1) >> 4) + ((i64::from(delta) * i64::from(weights[0])) >> 16);
                    }
                    let filtered = if self.accurate {
                        // FFmpeg packs signed low/high coefficient pairs by
                        // addition. A negative low coefficient borrows one
                        // from the high word.
                        let correction = weights
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .enumerate()
                            .filter(|(_, w)| w[0] < 0)
                            .map(|(j, _)| tap(j * 2 + 1))
                            .sum::<i64>();
                        (read(i) - correction) >> 16
                    } else {
                        weights
                            .iter()
                            .enumerate()
                            .map(|(j, &w)| (tap(j) * i64::from(w)) >> 16)
                            .sum()
                    };
                    filtered + 4
                };
                let [g, b, r] = if fast {
                    self.output.gbr_q3(lane(0), lane(1), lane(2))
                } else if self.half_out && bits == 8 {
                    self.lookup.gbr([read(0), read(1), read(2)])
                } else {
                    self.output
                        .gbr([read(0), read(1), read(2)], bits, bias, unsigned_chroma)
                };
                let a = if self.dst.layout.alpha == AlphaMode::None || src.len() < 4 {
                    (1i64 << bits) - 1
                } else if fast {
                    (lane(3) >> 3).clamp(0, 255)
                } else if self.half_out
                    && bits == 8
                    && single
                    && (chroma.taps == 1 || chroma.row(y)[1] == 0)
                {
                    ((read(3) / 4096 * 255 + 16384) >> 15).clamp(0, 255)
                } else if bits == 16 {
                    ((read(3) + (1 << 14)) >> 15).clamp(0, 65535)
                } else {
                    ((read(3) + (1 << 18)) >> (27 - bits)).clamp(0, (1 << bits) - 1)
                };
                if let Some(p) = Packed::for_layout(self.dst.layout) {
                    let dst = &mut rows[0][x * p.step..(x + 1) * p.step];
                    let rgba = [r, g, b, a as u16];
                    for (i, &value) in rgba[..p.step].iter().enumerate() {
                        dst[p.offsets[i]] = value as u8;
                    }
                } else {
                    for (row, value) in rows.iter_mut().zip([g, b, r, a as u16]) {
                        if bits == 8 {
                            row[x] = value as u8;
                        } else {
                            row[2 * x..2 * x + 2].copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
        }
        frame.width = self.dst.width;
        frame.height = self.dst.height;
        frame.layout = self.dst.layout;
        frame.storage = VideoStorage::Cpu(out);
        Ok(())
    }
}
impl CompiledSws for Scaler {
    fn execute(&mut self, frame: &VideoFrame, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
        if frame.width != self.src.width
            || frame.height != self.src.height
            || frame.layout != self.src.layout
        {
            return Err(unsupported("RGB input contract changed"));
        }
        let mut f = frame.clone();
        if self.src.width == self.dst.width
            && self.src.height == self.dst.height
            && self.src.layout.model == ColorModel::Rgb
            && self.dst.layout.model == ColorModel::Rgb
            && self.src.layout.packing == PlanePacking::Planar
            && self.dst.layout.packing == PlanePacking::Planar
            && self.src.layout.depth == self.dst.layout.depth
        {
            let mut planes = f
                .planes()
                .ok_or_else(|| unsupported("expected RGB planes"))?
                .to_vec();
            planes.truncate(self.dst.layout.plane_count());
            if planes.len() == 3 && self.dst.layout.plane_count() == 4 {
                let bits = self.dst.layout.depth.bits();
                let (width, rows) = self.dst.layout.plane_dims(f.width, f.height, 3).unwrap();
                let mut alpha = BorderedPlane::new_reused(pool, width, rows, BorderPadding::NONE);
                for y in 0..rows {
                    let row = &mut alpha.row_mut(y).unwrap()[..width];
                    if bits == 8 {
                        row.fill(255);
                    } else {
                        for w in row.as_chunks_mut::<2>().0 {
                            *w = (((1u32 << bits) - 1) as u16).to_le_bytes();
                        }
                    }
                }
                planes.push(alpha);
            }
            f.storage = VideoStorage::Cpu(planes);
            f.layout = self.dst.layout;
            f.color = self.dst.color;
            f.sar = self.sar;
            return Ok(f);
        }
        if self.bgr_to_420(&mut f, pool)? || self.unscaled_packed(&mut f, pool)? {
            f.color = self.dst.color;
            f.sar = self.sar;
            return Ok(f);
        }
        if self.src.layout.model == ColorModel::Rgb {
            self.convert_input(&mut f, pool)?;
        }
        if self.dst.layout.model == ColorModel::Rgb {
            self.convert_output(&mut f, pool)?;
        } else {
            f = self.filter.execute(f, pool)?;
        }
        f.color = self.dst.color;
        f.sar = self.sar;
        Ok(f)
    }
    fn blend_overlay(
        &mut self,
        dst: &mut VideoFrame,
        overlays: &[PositionedPlane],
        pool: &Arc<BufferPool>,
    ) -> Result<()> {
        crate::cpu::blend_overlays_in_place(dst, overlays, pool)
    }
}
