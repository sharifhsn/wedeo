//! Separable planar integer resize. Coefficient generation and normalization
//! follow FFmpeg n9.1 libswscale/utils.c:initFilter (LGPL-2.1-or-later).
use crate::{SwsScaler, VideoContract};
use std::sync::Arc;
use wedeo_core::*;

struct Axis {
    starts: Vec<usize>,
    coeff: Vec<i16>,
    taps: usize,
}

fn rounded_div(n: i64, d: i64) -> i64 {
    (n + if n >= 0 { d / 2 } else { -(d / 2) }) / d
}

fn coefficient(kernel: SwsScaler, d: i64, one: i64) -> i64 {
    const UNIT: i64 = 1 << 30;
    match kernel {
        SwsScaler::Bilinear => (UNIT - d).max(0) * (one >> 30),
        SwsScaler::Bicubic if d < 2 * UNIT => {
            const P: i64 = 1 << 24;
            const C: i64 = 10_066_329; // trunc(0.6 * 2^24)
            let dd = (d * d) >> 30;
            let cube = (dd * d) >> 30;
            let v = if d < UNIT {
                (12 * P - 6 * C) * cube + (-18 * P + 6 * C) * dd + 6 * P * UNIT
            } else {
                -6 * C * cube + 30 * C * dd - 48 * C * d + 24 * C * UNIT
            };
            v / ((1i64 << 54) / one)
        }
        SwsScaler::Lanczos => {
            let x = d as f64 / UNIT as f64;
            if x == 0.0 {
                one
            } else if x > 3.0 {
                0
            } else {
                let t = x * std::f64::consts::PI;
                ((t.sin() * (t / 3.0).sin() / (t * t / 3.0)) * one as f64) as i64
            }
        }
        _ => 0,
    }
}

impl Axis {
    fn new(
        src: usize,
        dst: usize,
        src_position: i64,
        dst_position: i64,
        kernel: SwsScaler,
        horizontal: bool,
        bitexact: bool,
    ) -> Result<Self> {
        let inc = (((src as i64) << 16) + (dst / 2) as i64) / dst as i64;
        let unit = if horizontal { 16384 } else { 4096 };
        if (inc - 65536).abs() < 10 && src_position == dst_position && src == dst {
            return Ok(Self {
                starts: (0..dst).collect(),
                coeff: vec![unit as i16; dst],
                taps: 1,
            });
        }
        if kernel == SwsScaler::Point {
            let first = ((dst_position * inc) >> 8) - src_position * 256;
            let starts = (0..dst)
                .map(|i| ((first + i as i64 * inc + 32768) >> 16).clamp(0, src as i64 - 1) as usize)
                .collect();
            return Ok(Self {
                starts,
                coeff: vec![unit as i16; dst],
                taps: 1,
            });
        }
        let support = match kernel {
            SwsScaler::Bilinear => 2,
            SwsScaler::Bicubic => 4,
            SwsScaler::Lanczos => 6,
            _ => unreachable!(),
        };
        let count = (1 + if inc <= 65536 {
            support
        } else {
            (support * src).div_ceil(dst)
        })
        .min(src.saturating_sub(2))
        .max(1);
        if count > 256 {
            return Err(Error::unsupported(
                "scale",
                "ratio requires a cascaded filter",
            ));
        }
        let one = 1i64 << (54 - (src / dst).max(1).ilog2().min(8));
        let mut positions = vec![0i64; dst];
        let mut rows = vec![0i64; count * dst];
        let mut max_taps = 1;
        for i in (0..dst).rev() {
            let row = &mut rows[i * count..(i + 1) * count];
            let center = ((dst_position * inc) >> 7) - src_position * 512 + 2 * i as i64 * inc;
            let mut start = (center - (count as i64 - 2) * 65536) / 131072;
            for (j, c) in row.iter_mut().enumerate() {
                let mut d = (((start + j as i64) * 131072 - center).abs()) << 13;
                if inc > 65536 {
                    d = (i128::from(d) * dst as i128 / src as i128) as i64;
                }
                *c = coefficient(kernel, d, one);
            }
            let mut left = 0;
            let mut dropped = 0i64;
            while left < count {
                dropped += row[left].abs();
                if dropped as f64 > 0.002 * one as f64 || (i + 1 < dst && start >= positions[i + 1])
                {
                    break;
                }
                left += 1;
                start += 1;
            }
            row.copy_within(left.., 0);
            row[count - left..].fill(0);
            positions[i] = start;
            dropped = 0;
            let mut n = count;
            while n > 1 {
                dropped += row[n - 1].abs();
                if dropped as f64 > 0.002 * one as f64 {
                    break;
                }
                n -= 1;
            }
            max_taps = max_taps.max(n);
        }
        let align = if horizontal {
            4
        } else if max_taps == 1 {
            1
        } else {
            2
        };
        let taps = max_taps.next_multiple_of(align);
        let mut starts = Vec::with_capacity(dst);
        let mut coeff = Vec::with_capacity(taps * dst);
        let mut folded = vec![0i64; taps];
        for (i, &position) in positions.iter().enumerate() {
            folded.fill(0);
            let start = position.clamp(0, src.saturating_sub(taps) as i64) as usize;
            starts.push(start);
            let end = count.min(if bitexact { max_taps } else { taps });
            for (j, &weight) in rows[i * count..i * count + end].iter().enumerate() {
                let pixel = (position + j as i64).clamp(0, src as i64 - 1) as usize;
                folded[pixel - start] += weight;
            }
            let norm = ((folded.iter().sum::<i64>() + unit / 2) / unit).max(1);
            let mut residual = 0;
            for &weight in &folded {
                let v = weight + residual;
                let q = rounded_div(v, norm);
                coeff.push(q as i16);
                residual = v - q * norm;
            }
        }
        Ok(Self {
            starts,
            coeff,
            taps,
        })
    }

    fn row(&self, i: usize) -> &[i16] {
        &self.coeff[i * self.taps..(i + 1) * self.taps]
    }
}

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

struct Plane {
    x: Axis,
    y: Axis,
    width: usize,
    src_width: usize,
    height: usize,
    ring: Vec<i32>,
    tags: Vec<usize>,
    vertical_sub: bool,
    src_depth: u8,
    dst_depth: u8,
    dither_offset: usize,
    accurate: bool,
}

impl Plane {
    fn render(
        &mut self,
        src: &BorderedPlane,
        dst: &mut BorderedPlane,
        full_height: u32,
    ) -> Result<()> {
        let deep = self.src_depth > 8;
        let internal = if self.dst_depth == 16 { 19 } else { 15 };
        let shift = 14 + self.src_depth - internal;
        let limit = (1i32 << internal) - 1;
        for dy in 0..self.height {
            let sy = self.y.starts[dy];
            let weights = self.y.row(dy);
            for (j, &weight) in weights.iter().enumerate() {
                if weight == 0 {
                    continue;
                }
                let iy = sy + j;
                let slot = iy % self.y.taps;
                if self.tags[slot] == iy {
                    continue;
                }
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
                        sum += i64::from(pixel) * i64::from(c);
                    }
                    self.ring[slot * self.width + dx] = (sum >> shift).clamp(
                        if internal == 15 { -32768 } else { i64::MIN },
                        i64::from(limit),
                    ) as i32;
                }
                self.tags[slot] = iy;
            }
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
                let rounding = if deep && self.dst_depth == 8 {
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
        self.tags.fill(usize::MAX);
        Ok(())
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
            kernel,
            accurate,
            bitexact,
        )
    }

    pub fn can_convert(src: PixelLayout, dst: PixelLayout) -> bool {
        Self::supports(src)
            && Self::supports(dst)
            && src.model == dst.model
            && src.order == dst.order
            && src.alpha == dst.alpha
            && !matches!(src.subsampling, Subsampling::Cs410 | Subsampling::Cs411)
            && !matches!(dst.subsampling, Subsampling::Cs410 | Subsampling::Cs411)
    }

    pub fn convert(
        input: &VideoContract,
        output: &VideoContract,
        kernel: SwsScaler,
        accurate: bool,
        bitexact: bool,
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
        for i in 0..layout.plane_count() {
            let geometry = |c: &VideoContract| {
                let (w, h) = c.layout.plane_dims(c.width, c.height, i).unwrap();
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
                let vs = chroma && c.layout.subsampling == Subsampling::Cs420;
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
                (w / bytes, h, x, y, vs)
            };
            let (sw, sh, sx, sy, _) = geometry(input);
            let (dw, dh, dx, dy, vsub) = geometry(output);
            let x = Axis::new(sw, dw, sx, dx, kernel, true, bitexact)?;
            let y = Axis::new(sh, dh, sy, dy, kernel, false, bitexact)?;
            let ring = vec![0; dw * y.taps];
            let tags = vec![usize::MAX; y.taps];
            planes.push(Plane {
                x,
                y,
                width: dw,
                height: dh,
                src_width: sw,
                ring,
                tags,
                vertical_sub: vsub,
                src_depth: layout.depth.bits(),
                dst_depth: output.layout.depth.bits(),
                dither_offset: if layout.model == ColorModel::Ycbcr && i == 2 {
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
        if original.len() != self.planes.len() {
            return Err(Error::invalid_data("scale", "incorrect plane count"));
        }
        let mut out = Vec::with_capacity(original.len());
        for (i, (src, plan)) in original.iter().zip(&mut self.planes).enumerate() {
            let (w, h) = self
                .output_layout
                .plane_dims(self.width, self.height, i)
                .unwrap();
            let mut dst = BorderedPlane::new_reused(pool, w, h, BorderPadding::NONE);
            plan.render(src, &mut dst, self.height)?;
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
    pub sar: Rational,
    pub accurate: bool,
    pub bitexact: bool,
}
struct Compiled {
    resize: PlanarResize,
    sar: Rational,
}
impl crate::SwsBackend for PlanarBackend {
    fn compile(&self, ops: &crate::SwsOpList) -> Result<Box<dyn crate::CompiledSws>> {
        let resize = PlanarResize::convert(
            &ops.src,
            &ops.dst,
            ops.options.scaler,
            self.accurate,
            self.bitexact,
        )?;
        Ok(Box::new(Compiled {
            resize,
            sar: self.sar,
        }))
    }
}
impl crate::CompiledSws for Compiled {
    fn execute(&mut self, frame: &VideoFrame, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
        let mut out = self.resize.execute(frame.clone(), pool)?;
        out.sar = self.sar;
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
