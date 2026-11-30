use super::{PadFilter, alloc_plane};
use wedeo_core::{
    AlphaMode, BorderPadding, ColorModel, ColorRange, CompOrder, Endian, Error, MatrixCoefficients,
    PixelLayout, PlanePacking, Result, SampleDepth, VideoFrame, VideoStorage,
};

fn bad() -> Error {
    Error::invalid_argument("pad", "invalid CPU picture layout or dimensions")
}

impl PadFilter {
    /// Fill the border from an RGBA color using FFmpeg's drawutils conversion
    /// to native-depth components in the input picture's matrix and range.
    pub fn paint_rgba(&self, frame: VideoFrame, rgba: [u8; 4]) -> Result<VideoFrame> {
        let l = frame.layout;
        if l.depth.bits() > 16 || l.endian != Endian::Little {
            return Err(bad());
        }
        let [mut r, mut g, mut b, a] = rgba.map(|v| f64::from(v) / 255.0);
        if l.alpha == AlphaMode::Premultiplied {
            r *= a;
            g *= a;
            b *= a;
        }
        let rgb = l.model == ColorModel::Rgb;
        // Gray filter links negotiate full range and the default luma matrix.
        let matrix = if l.model == ColorModel::Gray {
            MatrixCoefficients::Smpte170m
        } else {
            frame.color.matrix
        };
        let (mut c0, mut c1, mut c2) = if rgb {
            (r, g, b)
        } else if matrix == MatrixCoefficients::Ycgco {
            (
                0.25 * r + 0.5 * g + 0.25 * b,
                -0.25 * r + 0.5 * g - 0.25 * b,
                0.5 * r - 0.5 * b,
            )
        } else if matrix == MatrixCoefficients::Identity {
            (g, 0.5 * (b - g), 0.5 * (r - g))
        } else {
            let coeff = if matrix == MatrixCoefficients::Bt2020Cl {
                MatrixCoefficients::Bt2020Ncl
            } else {
                matrix
            };
            let (kr, kg, kb) = wedeo_video_ops::color::luma_coefficients(coeff)?;
            let cb = 0.5 / (kb - 1.0);
            let cr = 0.5 / (kr - 1.0);
            (
                kr * r + kg * g + kb * b,
                cb * kr * r + cb * kg * g + 0.5 * b,
                0.5 * r + cr * kg * g + cr * kb * b,
            )
        };
        let limited = l.model == ColorModel::Ycbcr && frame.color.range != ColorRange::Full;
        if limited {
            c0 = c0 * (219.0 / 255.0) + 16.0 / 255.0;
            let (span, offset) = if rgb { (219., 16.) } else { (224., 128.) };
            c1 = c1 * (span / 255.) + offset / 255.;
            c2 = c2 * (span / 255.) + offset / 255.;
        } else if !rgb {
            c1 += 0.5;
            c2 += 0.5;
        }
        let bits = if l == PixelLayout::P010 {
            16
        } else {
            l.depth.bits()
        };
        let full = f64::from((1u32 << bits) - 1);
        let color = [c0, c1, c2, a].map(|v| (v.clamp(0., 1.) * full + 0.5) as u16);
        // The right border is drawn after the copy, aligned down to a
        // complete chroma column even when the original luma width was odd.
        let (align, _) = l.subsampling.factors();
        let width = frame.width - frame.width % align;
        self.paint(frame, color, width)
    }

    pub(super) fn paint(
        &self,
        mut frame: VideoFrame,
        fill: [u16; 4],
        copy_width: u32,
    ) -> Result<VideoFrame> {
        if self
            .x
            .checked_add(frame.width)
            .is_none_or(|w| w > self.dst_width)
            || self
                .y
                .checked_add(frame.height)
                .is_none_or(|h| h > self.dst_height)
        {
            return Err(bad());
        }
        if (frame.width, frame.height) == (self.dst_width, self.dst_height) {
            return Ok(frame);
        }
        let layout = frame.layout;
        let planes = frame.planes().ok_or_else(bad)?;
        let mut output = Vec::with_capacity(layout.plane_count());
        for i in 0..layout.plane_count() {
            let src = planes.get(i).ok_or_else(bad)?;
            let (stride, rows) = layout
                .plane_dims(self.dst_width, self.dst_height, i)
                .ok_or_else(bad)?;
            let chroma = matches!(layout.packing, PlanePacking::Planar) && matches!(i, 1 | 2)
                || layout.packing == PlanePacking::SemiPlanar && i == 1;
            let (sx, sy) = if chroma {
                layout.subsampling.factors()
            } else {
                (1, 1)
            };
            let (left, top) = layout
                .plane_dims(self.x / sx * sx, self.y / sy * sy, i)
                .ok_or_else(bad)?;
            let (bytes, lines) = layout
                .plane_dims(copy_width, frame.height, i)
                .ok_or_else(bad)?;
            if left + bytes > stride || top + lines > rows {
                return Err(bad());
            }
            let mut dst = alloc_plane(stride, rows, BorderPadding::NONE);
            let mut pixel = [0u8; 16];
            let order: &[usize] = match layout.packing {
                PlanePacking::Packed => match layout.order {
                    CompOrder::Rgb => &[0, 1, 2],
                    CompOrder::Bgr => &[2, 1, 0],
                    CompOrder::Rgba => &[0, 1, 2, 3],
                    CompOrder::Bgra => &[2, 1, 0, 3],
                    CompOrder::Argb => &[3, 0, 1, 2],
                    CompOrder::Abgr => &[3, 2, 1, 0],
                    CompOrder::Gray if layout.alpha != AlphaMode::None => &[0, 3],
                    CompOrder::Gray => &[0],
                    CompOrder::Yuyv => &[0, 1, 0, 2],
                    CompOrder::Uyvy => &[1, 0, 2, 0],
                    _ => return Err(bad()),
                },
                PlanePacking::SemiPlanar if i == 1 => {
                    if layout.order == CompOrder::Yvu {
                        &[2, 1]
                    } else {
                        &[1, 2]
                    }
                }
                _ => match (layout.order, i) {
                    (CompOrder::Gbr, 0) => &[1],
                    (CompOrder::Gbr, 1) => &[2],
                    (CompOrder::Gbr, 2) => &[0],
                    (CompOrder::Yvu, 1) => &[2],
                    (CompOrder::Yvu, 2) => &[1],
                    (_, 0) => &[0],
                    (_, 1) => &[1],
                    (_, 2) => &[2],
                    (_, 3) => &[3],
                    _ => return Err(bad()),
                },
            };
            let bps = layout.depth.bytes_per_sample();
            for (chunk, &c) in pixel.chunks_exact_mut(bps).zip(order) {
                let value = u32::from(fill[c]);
                let bits = match layout.depth {
                    SampleDepth::F32 => (value as f32 / 65535.).to_bits(),
                    SampleDepth::F16 => {
                        u32::from(half::f16::from_f32(value as f32 / 65535.).to_bits())
                    }
                    _ => value,
                };
                let raw = bits.to_le_bytes();
                chunk.copy_from_slice(&raw[..bps]);
                if layout.endian == Endian::Big {
                    chunk.reverse();
                }
            }
            let unit = order.len() * bps;
            let pattern = &pixel[..unit];
            for y in 0..rows {
                let row = dst.row_mut(y).ok_or_else(bad)?;
                if y >= top && y - top < lines {
                    fill_pixels(&mut row[..left], pattern);
                    row[left..left + bytes].copy_from_slice(
                        src.row(y - top)
                            .and_then(|r| r.get(..bytes))
                            .ok_or_else(bad)?,
                    );
                    fill_pixels(&mut row[left + bytes..], pattern);
                } else {
                    fill_pixels(row, pattern);
                }
            }
            output.push(dst);
        }
        frame.storage = VideoStorage::Cpu(output);
        frame.width = self.dst_width;
        frame.height = self.dst_height;
        Ok(frame)
    }
}

fn fill_pixels(row: &mut [u8], pixel: &[u8]) {
    if row.is_empty() {
        return;
    }
    if pixel.iter().all(|b| *b == pixel[0]) {
        row.fill(pixel[0]);
        return;
    }
    row[..pixel.len()].copy_from_slice(pixel);
    let mut n = pixel.len();
    while n < row.len() {
        let copy = n.min(row.len() - n);
        row.copy_within(0..copy, n);
        n += copy;
    }
}
