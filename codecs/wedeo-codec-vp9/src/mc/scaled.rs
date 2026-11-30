//! VP9 inter prediction when a reference has a different coded size.
//! Coordinates and filter phases follow vp9recon.c and vp9_mc_template.c.
use super::{
    BWH_TAB, BlockInfo, BlockSize, FrameBuffer, RefFrame, VP9_SUBPEL_FILTERS, rounded_div_mv_x2,
    rounded_div_mv_x4,
};
use wedeo_core::{Error, Result};

#[derive(Clone, Copy)]
struct Axis {
    ratio: i64,
    limit: i64,
    subsampled: bool,
}

impl Axis {
    fn new(current: u32, reference: u32, subsampled: bool) -> Self {
        Self {
            ratio: (i64::from(reference) << 14) / i64::from(current),
            limit: i64::from(current.div_ceil(8)) * if subsampled { 4 } else { 8 },
            subsampled,
        }
    }

    // Return the sample position and increment in sixteenths of a reference pixel.
    fn coordinate(
        self,
        origin: usize,
        extent: usize,
        offset: usize,
        mv: i16,
        scaled: bool,
    ) -> (i64, i64) {
        let pos = (origin + offset) as i64;
        let units = if self.subsampled { 16 } else { 8 };
        if !scaled {
            return (16 * pos + i64::from(mv) * (16 / units), 16);
        }
        let motion = i64::from(mv).clamp(
            -(origin as i64 + extent as i64 + 4) * units,
            (self.limit - origin as i64 + 3) * units,
        );
        let scale = |v: i64| (v * self.ratio) >> 14;
        let base = scale(pos * 16);
        // For subsampled chroma, the integer position is in chroma pixels but
        // the fractional phase comes from luma (libvpx compatibility issue 820).
        let start = if self.subsampled {
            scale(motion) + (base & !15) + (scale(pos * 32) & 15)
        } else {
            scale(motion * 2) + base
        };
        (start, scale(16))
    }
}

struct Plane<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

#[allow(clippy::too_many_arguments)]
fn interpolate(
    dst: &mut [u8],
    stride: usize,
    src: &Plane<'_>,
    w: usize,
    h: usize,
    x: (i64, i64),
    y: (i64, i64),
    filter: usize,
    average: bool,
) {
    let table = &VP9_SUBPEL_FILTERS[filter];
    let first_row = (y.0 >> 4) - 3;
    let last_row = ((y.0 + (h as i64 - 1) * y.1) >> 4) + 4;
    // A 64-pixel block may read up to twice its height plus eight filter taps.
    let mut horizontal = [0u8; 64 * (2 * 64 + 8)];
    for (j, sy) in (first_row..=last_row).enumerate() {
        let sy = sy.clamp(0, src.height as i64 - 1) as usize;
        let row = &src.data[sy * src.stride..][..src.width];
        for dx in 0..w {
            let pos = x.0 + dx as i64 * x.1;
            let col = pos >> 4;
            let phase = (pos & 15) as usize;
            horizontal[j * w + dx] = if phase == 0 {
                row[col.clamp(0, src.width as i64 - 1) as usize]
            } else {
                let mut sum = 64;
                for (tap, &coef) in table[phase].iter().enumerate() {
                    let ix = (col + tap as i64 - 3).clamp(0, src.width as i64 - 1) as usize;
                    sum += i32::from(row[ix]) * i32::from(coef);
                }
                (sum >> 7).clamp(0, 255) as u8
            };
        }
    }
    for dy in 0..h {
        let pos = y.0 + dy as i64 * y.1;
        let row = ((pos >> 4) - 3 - first_row) as usize;
        let phase = (pos & 15) as usize;
        for dx in 0..w {
            let mut sum = 64;
            for (tap, &coef) in table[phase].iter().enumerate() {
                sum += i32::from(horizontal[(row + tap) * w + dx]) * i32::from(coef);
            }
            let predicted = (sum >> 7).clamp(0, 255) as u8;
            let out = &mut dst[dy * stride + dx];
            *out = if average {
                (u16::from(*out) + u16::from(predicted)).div_ceil(2) as u8
            } else {
                predicted
            };
        }
    }
}

fn sub_motion(block: &BlockInfo, ri: usize, x: usize, y: usize, sx: bool, sy: bool) -> [i16; 2] {
    let mv = |n: usize| block.mv[n][ri];
    match (sx, sy) {
        (true, true) => rounded_div_mv_x4(mv(0), mv(1), mv(2), mv(3)),
        (false, true) => rounded_div_mv_x2(mv(x), mv(x + 2)),
        (true, false) => {
            let pair = if y == 0 { (0, 1) } else { (1, 2) };
            rounded_div_mv_x2(mv(pair.0), mv(pair.1))
        }
        (false, false) => mv(2 * y + x),
    }
}

pub(super) fn predict(
    fb: &mut FrameBuffer,
    block: &BlockInfo,
    reference: &RefFrame,
    ri: usize,
    ss_h: bool,
    ss_v: bool,
) -> Result<()> {
    let (w, h) = (fb.width, fb.height);
    let (rw, rh) = (reference.width, reference.height);
    if rw > 2 * w || rh > 2 * h || w > 16 * rw || h > 16 * rh {
        return Err(Error::invalid_data(
            "vp9",
            "reference size outside VP9 scaling range",
        ));
    }
    let scaled = (w, h) != (rw, rh);
    let split = block.bs as usize > BlockSize::Bs8x8 as usize;
    let block_dims = BWH_TAB[1][block.bs as usize];
    for plane in 0..3 {
        let sx = plane != 0 && ss_h;
        let sy = plane != 0 && ss_v;
        let (src, src_stride, dst, stride) = match plane {
            0 => (
                &reference.fb.y,
                reference.fb.y_stride,
                &mut fb.y,
                fb.y_stride,
            ),
            1 => (
                &reference.fb.u,
                reference.fb.uv_stride,
                &mut fb.u,
                fb.uv_stride,
            ),
            _ => (
                &reference.fb.v,
                reference.fb.uv_stride,
                &mut fb.v,
                fb.uv_stride,
            ),
        };
        let src = Plane {
            data: src,
            stride: src_stride,
            width: (rw as usize).div_ceil(1 << usize::from(sx)),
            height: (rh as usize).div_ceil(1 << usize::from(sy)),
        };
        let ax = Axis::new(w, rw, sx);
        let ay = Axis::new(h, rh, sy);
        let x = block.col * 4 >> usize::from(sx);
        let y = block.row * 4 >> usize::from(sy);
        let bw = block_dims[0] as usize * 8 >> usize::from(sx);
        let bh = block_dims[1] as usize * 8 >> usize::from(sy);
        let (pw, ph) = if split { (4, 4) } else { (bw, bh) };
        for dy in (0..bh).step_by(ph) {
            for dx in (0..bw).step_by(pw) {
                let mv = if split {
                    sub_motion(block, ri, dx / 4, dy / 4, sx, sy)
                } else {
                    block.mv[0][ri]
                };
                interpolate(
                    &mut dst[(y + dy) * stride + x + dx..],
                    stride,
                    &src,
                    pw,
                    ph,
                    ax.coordinate(x, bw, dx, mv[0], scaled),
                    ay.coordinate(y, bh, dy, mv[1], scaled),
                    block.filter as usize,
                    ri != 0,
                );
            }
        }
    }
    Ok(())
}
