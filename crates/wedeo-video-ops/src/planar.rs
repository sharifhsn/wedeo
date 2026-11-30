//! Separable planar integer resize. Coefficient generation and normalization
//! follow FFmpeg n9.1 libswscale/utils.c:initFilter (LGPL-2.1-or-later).
use crate::{SwsScaler, VideoContract};
use std::sync::Arc;
use wedeo_core::*;

mod axis;
pub mod rgb;
use axis::Axis;
pub use axis::Kernel;

// FFmpeg's ordered 7-bit dither for high-precision input to 8-bit output.
const DITHER: [[u8; 8]; 8] = [
    [36, 68, 60, 92, 34, 66, 58, 90],
    [100, 4, 124, 28, 98, 2, 122, 26],
    [52, 84, 44, 76, 50, 82, 42, 74],
    [116, 20, 108, 12, 114, 18, 106, 10],
    [32, 64, 56, 88, 38, 70, 62, 94],
    [96, 0, 120, 24, 102, 6, 126, 30],
    [48, 80, 40, 72, 54, 86, 46, 78],
    [112, 16, 104, 8, 118, 22, 110, 14],
];

// Map the endpoints in the horizontal intermediate precision, before the
// vertical pass (libswscale/swscale.c:solve_range_convert).
#[derive(Clone, Copy)]
struct RangeMap {
    coeff: i64,
    offset: i64,
    shift: u8,
    max: i64,
}
impl RangeMap {
    fn new(full_in: bool, full_out: bool, chroma: bool, depth: u8) -> Option<Self> {
        if full_in == full_out {
            return None;
        }
        let bits = if depth <= 14 { 15 } else { 19 };
        let shift = bits - 1;
        let extra = bits - depth;
        let full = (1i64 << depth) - 1;
        let lo = 16i64 << (depth - 8);
        let hi = (if chroma { 240i64 } else { 235 }) << (depth - 8);
        let (src_min, src_max, dst_min, dst_max) = if full_in {
            (0, full, lo, hi)
        } else {
            (lo, hi, 0, full)
        };
        let scaled = ((dst_max - dst_min) << (shift + extra)) / (src_max - src_min);
        let coeff = (scaled + (1i64 << extra) - 1) >> extra;
        let offset =
            (dst_max << (shift + extra)) - (src_max << extra) * coeff + (1i64 << (shift - 1));
        Some(Self {
            coeff,
            offset,
            shift,
            max: if full_out {
                (1i64 << bits) - 1
            } else {
                i64::MAX
            },
        })
    }
    fn map(self, v: i64) -> i64 {
        ((v * self.coeff + self.offset) >> self.shift).min(self.max)
    }
}
fn full_range(color: ColorDesc, layout: PixelLayout) -> bool {
    color.range == ColorRange::Full
        || (color.range == ColorRange::Unspecified && layout.model == ColorModel::Gray)
}

struct Plane {
    x: Axis,
    y: Axis,
    width: usize,
    src_width: usize,
    input_plane: Option<usize>,
    height: usize,
    ring: Vec<i32>,
    tags: Vec<usize>,
    vertical_sub: bool,
    src_depth: u8,
    dst_depth: u8,
    dither_offset: usize,
    packed_yuyv: bool,
    packed_bias: Option<i64>,
    dither_input: bool,
    load_zero_taps: bool,
    range: Option<RangeMap>,
    unscaled_depth: Option<bool>,
    accurate: bool,
}

impl Plane {
    fn render(
        &mut self,
        src: Option<&BorderedPlane>,
        dst: &mut BorderedPlane,
        full_height: u32,
    ) -> Result<()> {
        if let (Some(shift_only), Some(src)) = (self.unscaled_depth, src) {
            for y in 0..self.height {
                let input = src
                    .row(y)
                    .ok_or_else(|| Error::invalid_data("scale", "missing source row"))?;
                let output = dst
                    .row_mut(y)
                    .ok_or_else(|| Error::invalid_data("scale", "missing destination row"))?;
                let src_bytes = if self.src_depth > 8 { 2 } else { 1 };
                if input.len() < self.width * src_bytes {
                    return Err(Error::invalid_data("scale", "short source row"));
                }
                for x in 0..self.width {
                    let v = if self.src_depth > 8 {
                        u32::from(u16::from_le_bytes([input[2 * x], input[2 * x + 1]]))
                    } else {
                        u32::from(input[x])
                    };
                    let sample = if self.dst_depth > self.src_depth {
                        let shift = self.dst_depth - self.src_depth;
                        (v << shift)
                            | if shift_only {
                                0
                            } else {
                                v >> (self.src_depth - shift)
                            }
                    } else {
                        let shift = self.src_depth - self.dst_depth;
                        let dither = u32::from(DITHER[y & 7][x & 7]) >> 7u8.saturating_sub(shift);
                        if shift_only {
                            let q = (v + dither) >> shift;
                            q - (q >> self.dst_depth)
                        } else {
                            (v - (v >> self.dst_depth) + dither) >> shift
                        }
                    };
                    if self.dst_depth > 8 {
                        output[2 * x..2 * x + 2].copy_from_slice(&(sample as u16).to_le_bytes());
                    } else {
                        output[x] = sample as u8;
                    }
                }
            }
            return Ok(());
        }
        self.tags.fill(usize::MAX);
        let internal = if self.dst_depth == 16 { 19 } else { 15 };
        for dy in 0..self.height {
            self.prepare(src, dy)?;
            let sy = self.y.starts[dy];
            let weights = self.y.row(dy);
            let out = dst
                .row_mut(dy)
                .ok_or_else(|| Error::invalid_data("scale", "missing destination row"))?;
            let fast = cfg!(target_arch = "x86_64")
                && !self.accurate
                && self.dst_depth == 8
                && self.y.taps > 1
                && (dy << usize::from(self.vertical_sub)) + 2 < full_height as usize;
            for dx in 0..self.width {
                let output_shift = 12 + internal - self.dst_depth;
                // x86 swscale's even-width YUYV single-row writer shifts the
                // 15-bit intermediate without a bias, except on its scalar tail.
                let rounding = if let Some(bias) = self.packed_bias {
                    bias
                } else if self.packed_yuyv && self.y.taps == 1 && dy + 2 < full_height as usize {
                    0
                } else if self.dither_input && self.dst_depth == 8 {
                    i64::from(DITHER[dy & 7][(dx + self.dither_offset) & 7])
                } else {
                    64
                };
                let mut sum = if fast {
                    (rounding + (self.y.taps as i64 - 1) * 8) >> 4
                } else {
                    rounding << (output_shift - 7)
                };
                for (j, &c) in weights.iter().enumerate() {
                    let v = i64::from(self.ring[((sy + j) % self.y.taps) * self.width + dx])
                        * i64::from(c);
                    sum += if fast { v >> 16 } else { v };
                }
                let v = (sum >> if fast { 3 } else { output_shift })
                    .clamp(0, (1i64 << self.dst_depth) - 1) as u16;
                if self.dst_depth > 8 {
                    out[2 * dx..2 * dx + 2].copy_from_slice(&v.to_le_bytes());
                } else {
                    out[dx] = v as u8;
                }
            }
        }
        Ok(())
    }
    fn prepare(&mut self, src: Option<&BorderedPlane>, dy: usize) -> Result<()> {
        let deep = self.src_depth > 8;
        let internal = if self.dst_depth == 16 { 19 } else { 15 };
        let shift = 14 + self.src_depth - internal;
        let limit = (1i32 << internal) - 1;
        let sy = self.y.starts[dy];
        let weights = self.y.row(dy);
        for (j, &weight) in weights.iter().enumerate() {
            if weight == 0 && !self.load_zero_taps {
                continue;
            }
            let iy = sy + j;
            let slot = iy % self.y.taps;
            if self.tags[slot] == iy {
                continue;
            }
            let Some(src) = src else {
                // A gray input supplies neutral chroma in horizontal filter
                // precision. FFmpeg skips horizontal chroma conversion in this
                // case and still applies the vertical filter and dither.
                let neutral = 1i64 << (internal - 1);
                self.ring[slot * self.width..(slot + 1) * self.width].fill(neutral as i32);
                self.tags[slot] = iy;
                continue;
            };
            let line = src
                .row(iy)
                .ok_or_else(|| Error::invalid_data("scale", "missing source row"))?;
            let bytes = self.src_width * if deep { 2 } else { 1 };
            if line.len() < bytes {
                return Err(Error::invalid_data("scale", "short source row"));
            }
            for (dx, &ix) in self.x.starts.iter().enumerate() {
                let mut sum = 0i64;
                for (k, &c) in self.x.row(dx).iter().enumerate() {
                    if c == 0 {
                        continue;
                    }
                    let x = ix + k;
                    let pixel = if deep {
                        u16::from_le_bytes([line[x * 2], line[x * 2 + 1]])
                    } else {
                        u16::from(line[x])
                    };
                    // An exact crop may leave a deep chroma plane at a byte
                    // boundary inside a sample. FFmpeg's x86 horizontal
                    // convolution reads sub-16-bit input in signed word lanes.
                    let value = if cfg!(target_arch = "x86_64") && deep && self.src_depth < 16 {
                        i64::from(pixel as i16)
                    } else {
                        i64::from(pixel)
                    };
                    sum += value * i64::from(c);
                }
                let horizontal = (sum >> shift).clamp(
                    if internal == 15 { -32768 } else { i64::MIN },
                    i64::from(limit),
                );
                self.ring[slot * self.width + dx] =
                    self.range.map_or(horizontal, |r| r.map(horizontal)) as i32;
            }
            self.tags[slot] = iy;
        }
        Ok(())
    }
    fn vertical_sum(&self, x: usize, y: usize) -> i64 {
        let start = self.y.starts[y];
        self.y
            .row(y)
            .iter()
            .enumerate()
            .map(|(j, &c)| {
                i64::from(self.ring[((start + j) % self.y.taps) * self.width + x]) * i64::from(c)
            })
            .sum()
    }
}

/// Plane-preserving resize of integer CPU samples, without an RGB matrix round trip.
pub struct PlanarResize {
    planes: Vec<Plane>,
    width: u32,
    height: u32,
    src: (u32, u32),
    layout: PixelLayout,
    output_layout: PixelLayout,
}
impl PlanarResize {
    pub fn supports(layout: PixelLayout) -> bool {
        layout.packing == PlanePacking::Planar
            && matches!(layout.model, ColorModel::Ycbcr | ColorModel::Gray)
            && layout.endian == Endian::Little
            && matches!(
                layout.depth,
                SampleDepth::U8 | SampleDepth::U10 | SampleDepth::U12 | SampleDepth::U16
            )
    }
    pub fn new(
        src: (u32, u32),
        dst: (u32, u32),
        layout: PixelLayout,
        location: ChromaLocation,
        kernel: SwsScaler,
        accurate: bool,
        bitexact: bool,
    ) -> Result<Self> {
        let mut color = ColorDesc::UNSPECIFIED;
        color.chroma_location = location;
        Self::convert(
            &VideoContract::new(src.0, src.1, layout).with_color(color),
            &VideoContract::new(dst.0, dst.1, layout).with_color(color),
            kernel.into(),
            accurate,
            bitexact,
        )
    }

    pub fn can_convert(src: PixelLayout, dst: PixelLayout) -> bool {
        Self::supports(src)
            && Self::supports(dst)
            && (src.order == dst.order
                || src.model == ColorModel::Gray
                || dst.model == ColorModel::Gray)
            && !matches!(src.subsampling, Subsampling::Cs410 | Subsampling::Cs411)
            && !matches!(dst.subsampling, Subsampling::Cs410 | Subsampling::Cs411)
    }

    pub fn convert(
        input: &VideoContract,
        output: &VideoContract,
        kernel: Kernel,
        accurate: bool,
        bitexact: bool,
    ) -> Result<Self> {
        Self::convert_field(input, output, kernel, accurate, bitexact, None)
    }
    fn convert_field(
        input: &VideoContract,
        output: &VideoContract,
        kernel: Kernel,
        accurate: bool,
        bitexact: bool,
        parity: Option<usize>,
    ) -> Result<Self> {
        let src = (input.width, input.height);
        let dst = (output.width, output.height);
        let layout = input.layout;
        if !Self::can_convert(layout, output.layout)
            || [src.0, src.1, dst.0, dst.1]
                .iter()
                .any(|&d| d == 0 || d > 32768)
            || u64::from(dst.0) * u64::from(dst.1) > 64 * 1024 * 1024
        {
            return Err(Error::unsupported(
                "scale",
                "unsupported planar geometry or layout",
            ));
        }
        let mut planes = Vec::new();
        for i in 0..output.layout.plane_count() {
            let geometry = |c: &VideoContract| {
                let plane = if i >= c.layout.plane_count() || c.layout.model == ColorModel::Gray {
                    0
                } else {
                    i
                };
                let (w, h) = c.layout.plane_dims(c.width, c.height, plane).unwrap();
                let bytes = if c.layout.depth == SampleDepth::U8 {
                    1
                } else {
                    2
                };
                let chroma = c.layout.model == ColorModel::Ycbcr && matches!(i, 1 | 2);
                let hs = chroma
                    && matches!(
                        c.layout.subsampling,
                        Subsampling::Cs420 | Subsampling::Cs422
                    );
                let vs = chroma
                    && matches!(
                        c.layout.subsampling,
                        Subsampling::Cs420 | Subsampling::Cs440
                    );
                let loc = c.color.chroma_location;
                let x = if hs
                    && matches!(
                        loc,
                        ChromaLocation::Left | ChromaLocation::TopLeft | ChromaLocation::BottomLeft
                    ) {
                    64
                } else {
                    128
                };
                let y = if vs {
                    match loc {
                        ChromaLocation::TopLeft | ChromaLocation::Top => 64,
                        ChromaLocation::BottomLeft | ChromaLocation::Bottom => 192,
                        _ => 128,
                    }
                } else {
                    128
                };
                // swscale/format.c places field chroma on doubled luma rows.
                let y = if vs && let Some(p) = parity {
                    (y + if p == 0 { 64 } else { 192 }) / 2
                } else {
                    y
                };
                (w / bytes, h, x, y, vs)
            };
            let (sw, sh, sx, sy, _) = geometry(input);
            let (dw, dh, dx, dy, vsub) = geometry(output);
            let kernel = if kernel == Kernel::Bicublin {
                if layout.model == ColorModel::Ycbcr && matches!(i, 1 | 2) {
                    Kernel::Bilinear
                } else {
                    SwsScaler::Bicubic.into()
                }
            } else {
                kernel
            };
            let x = Axis::new(sw, dw, (sx, dx), kernel, true, accurate, bitexact)?;
            let y = Axis::new(sh, dh, (sy, dy), kernel, false, accurate, bitexact)?;
            let ring = vec![0; dw * y.taps];
            let tags = vec![usize::MAX; y.taps];
            planes.push(Plane {
                x,
                y,
                width: dw,
                height: dh,
                src_width: sw,
                input_plane: if i >= layout.plane_count()
                    || (layout.model == ColorModel::Gray && i != 0)
                {
                    None
                } else {
                    Some(i)
                },
                ring,
                tags,
                vertical_sub: vsub,
                src_depth: layout.depth.bits(),
                dst_depth: output.layout.depth.bits(),
                range: if i == 3 {
                    None
                } else {
                    RangeMap::new(
                        full_range(input.color, layout),
                        full_range(output.color, output.layout),
                        matches!(i, 1 | 2),
                        output.layout.depth.bits(),
                    )
                },
                unscaled_depth: (src == dst
                    && full_range(input.color, layout) == full_range(output.color, output.layout)
                    && layout.subsampling == output.layout.subsampling
                    && input.color.chroma_location == output.color.chroma_location
                    && layout.depth != output.layout.depth)
                    .then_some(
                        matches!(i, 1 | 2)
                            || (i == 0
                                && input.color.range != ColorRange::Full
                                && (layout.model == ColorModel::Ycbcr
                                    || input.color.range == ColorRange::Limited)),
                    ),
                load_zero_taps: false,
                packed_yuyv: false,
                packed_bias: None,
                dither_input: layout.depth.bits() > 8,
                dither_offset: if output.layout.model == ColorModel::Ycbcr && i == 2 {
                    3
                } else {
                    0
                },
                accurate: accurate || bitexact,
            });
        }
        Ok(Self {
            planes,
            output_layout: output.layout,
            width: dst.0,
            height: dst.1,
            src,
            layout,
        })
    }
    pub fn execute(&mut self, mut frame: VideoFrame, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
        if (frame.width, frame.height) != self.src || frame.layout != self.layout {
            return Err(Error::invalid_data("scale", "source geometry changed"));
        }
        let original = frame
            .planes()
            .ok_or_else(|| Error::unsupported("scale", "requires CPU planes"))?;
        if original.len() != self.layout.plane_count() {
            return Err(Error::invalid_data("scale", "incorrect plane count"));
        }
        let mut out = Vec::with_capacity(self.planes.len());
        for (i, plan) in self.planes.iter_mut().enumerate() {
            let (w, h) = self
                .output_layout
                .plane_dims(self.width, self.height, i)
                .unwrap();
            let mut dst = BorderedPlane::new_reused(pool, w, h, BorderPadding::NONE);
            if i == 3 && plan.input_plane.is_none() {
                let opaque = ((1u32 << plan.dst_depth) - 1) as u16;
                for y in 0..h {
                    let row = &mut dst.row_mut(y).expect("allocated row")[..w];
                    if plan.dst_depth == 8 {
                        row.fill(255);
                    } else {
                        for sample in row.as_chunks_mut::<2>().0 {
                            *sample = opaque.to_le_bytes();
                        }
                    }
                }
            } else {
                plan.render(
                    plan.input_plane.map(|index| &original[index]),
                    &mut dst,
                    self.height,
                )?;
            }
            out.push(dst);
        }
        frame.storage = VideoStorage::Cpu(out);
        frame.layout = self.output_layout;
        frame.width = self.width;
        frame.height = self.height;
        Ok(frame)
    }
}

/// CPU backend for explicitly requested plane-preserving scale operations.
pub struct PlanarBackend {
    pub input_range: ColorRange,
    pub input_location: ChromaLocation,
    pub kernel: Kernel,
    pub sar: Rational,
    pub accurate: bool,
    pub bitexact: bool,
}
struct Compiled {
    output_range: ColorRange,
    output_location: ChromaLocation,
    stages: Vec<PlanarResize>,
    sar: Rational,
}
impl PlanarBackend {
    fn stages(
        &self,
        src: &VideoContract,
        dst: &VideoContract,
        stages: &mut Vec<PlanarResize>,
        parity: Option<usize>,
    ) -> Result<()> {
        match PlanarResize::convert_field(
            src,
            dst,
            self.kernel,
            self.accurate,
            self.bitexact,
            parity,
        ) {
            Ok(scale) => {
                stages.push(scale);
                Ok(())
            }
            Err(e) if e.component == "scale/cascade" => {
                if u64::from(src.width) * u64::from(src.height)
                    <= 4 * u64::from(dst.width) * u64::from(dst.height)
                {
                    return Err(e);
                }
                let mid_w = (u64::from(src.width) * u64::from(dst.width)).isqrt() as u32;
                let mid_h = (u64::from(src.height) * u64::from(dst.height)).isqrt() as u32;
                let layout = if src.layout.alpha != AlphaMode::None {
                    PixelLayout::YUVA420P
                } else {
                    PixelLayout::YUV420P
                };
                let mut color = src.color;
                color.chroma_location = ChromaLocation::Unspecified;
                let mid = VideoContract::new(mid_w, mid_h, layout).with_color(color);
                // libswscale applies the outer range settings to its main
                // (first) stage. The second sees a limited-range YUV420
                // intermediate, even for a monochrome input.
                let mut first_dst = mid.clone();
                first_dst.color.range = dst.color.range;
                let mut next_src = mid;
                next_src.color.range = ColorRange::Limited;
                let mut next_dst = dst.clone();
                next_dst.color.range = if dst.layout.model == ColorModel::Gray {
                    ColorRange::Full
                } else {
                    ColorRange::Limited
                };
                self.stages(src, &first_dst, stages, parity)?;
                self.stages(&next_src, &next_dst, stages, parity)
            }
            Err(e) => Err(e),
        }
    }
}
/// Use the packed writer's rounding before the planar samples are interleaved.
pub struct PackedOutputBackend(pub PlanarBackend, pub PixelLayout);
impl crate::SwsBackend for PackedOutputBackend {
    fn compile(&self, ops: &crate::SwsOpList) -> Result<Box<dyn crate::CompiledSws>> {
        self.0.compile_output(ops, None, Some(self.1))
    }
}
impl crate::SwsBackend for PlanarBackend {
    fn compile(&self, ops: &crate::SwsOpList) -> Result<Box<dyn crate::CompiledSws>> {
        self.compile_field(ops, None)
    }
}
impl PlanarBackend {
    fn compile_field(
        &self,
        ops: &crate::SwsOpList,
        parity: Option<usize>,
    ) -> Result<Box<dyn crate::CompiledSws>> {
        self.compile_output(ops, parity, None)
    }
    fn compile_output(
        &self,
        ops: &crate::SwsOpList,
        parity: Option<usize>,
        packed: Option<PixelLayout>,
    ) -> Result<Box<dyn crate::CompiledSws>> {
        let mut input = ops.src.clone();
        input.color.chroma_location = self.input_location;
        input.color.range = self.input_range;
        let mut normalized = input.color;
        normalized.chroma_location = ops.dst.color.chroma_location;
        normalized.range = ops.dst.color.range;
        if input.domain != MemoryDomain::Cpu
            || ops.dst.domain != MemoryDomain::Cpu
            || input.crop != CropRect::ZERO
            || input.display_matrix != crate::IDENTITY_DISPLAY_MATRIX
            || normalized != ops.dst.color
            || ops.ops != crate::SwsOpList::build(&ops.src, &ops.dst, ops.options)?.ops
        {
            return Err(Error::unsupported(
                "scale",
                "plane resize cannot apply other pixel operations",
            ));
        }
        let mut stages = Vec::new();
        self.stages(&input, &ops.dst, &mut stages, parity)?;
        if let (Some(target), Some(last)) = (packed, stages.last_mut()) {
            let truncate = cfg!(target_arch = "x86_64")
                && target == PixelLayout::YUYV422
                && !self.bitexact
                && last.width >= 8
                && last.width.is_multiple_of(2);
            // vscale.c dispatches the packed writer using both luma and
            // chroma tap counts, even for gray-and-alpha output.
            let lum = last.planes[0].y.taps;
            let chr = last.planes.get(1).map_or(1, |p| p.y.taps);
            let general = !(lum == 1 && chr <= 2 || lum == 2 && chr == 2);
            for (i, plane) in last.planes.iter_mut().enumerate() {
                if target == PixelLayout::YA16LE && matches!(i, 0 | 3) {
                    plane.packed_bias = Some(if !general {
                        0
                    } else if i == 0 {
                        8 * 128
                    } else {
                        64
                    });
                    plane.unscaled_depth = None;
                }
                if target == PixelLayout::YA8 {
                    // The packed YA8 writer uses a full sum with constant rounding.
                    // Its two-row interpolation is the exception and truncates.
                    plane.accurate = true;
                    plane.unscaled_depth = None;
                    plane.packed_bias = Some(if lum == 2 && chr == 2 { 0 } else { 64 });
                }
                if matches!(target, PixelLayout::NV12 | PixelLayout::NV21) {
                    // The semiplanar output path sums before shifting, including
                    // luma: it does not select the planar-only MMX vertical filter.
                    plane.accurate = true;
                } else {
                    plane.dither_input = false;
                }
                plane.packed_yuyv = truncate && !general;
            }
        }
        Ok(Box::new(Compiled {
            output_location: ops.dst.color.chroma_location,
            output_range: ops.dst.color.range,
            stages,
            sar: self.sar,
        }))
    }
}
impl crate::CompiledSws for Compiled {
    fn execute(&mut self, frame: &VideoFrame, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
        let mut out = frame.clone();
        for stage in &mut self.stages {
            out = stage.execute(out, pool)?;
        }
        out.sar = self.sar;
        out.color.chroma_location = self.output_location;
        out.color.range = self.output_range;
        Ok(out)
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

mod fields;
pub use fields::FieldBackend;
