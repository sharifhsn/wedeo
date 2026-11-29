//! Fixed-point weights and chroma phase, following libswscale/utils.c:initFilter.
use crate::SwsScaler;
use wedeo_core::{Error, Result};

pub(super) struct Axis {
    pub(super) starts: Vec<usize>,
    coeff: Vec<i16>,
    pub(super) taps: usize,
}

fn rounded_div(n: i64, d: i64) -> i64 {
    (n + if n >= 0 { d / 2 } else { -(d / 2) }) / d
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    Point,
    Bilinear,
    Bicubic { b: f64, c: f64 },
    Lanczos { lobes: f64 },
    Area,
    Bicublin,
    Gaussian { power: f64 },
    Sinc,
    Spline,
    Experimental { power: f64 },
}
impl From<SwsScaler> for Kernel {
    fn from(k: SwsScaler) -> Self {
        match k {
            SwsScaler::Point => Self::Point,
            SwsScaler::Bilinear => Self::Bilinear,
            SwsScaler::Bicubic => Self::Bicubic { b: 0.0, c: 0.6 },
            SwsScaler::Lanczos => Self::Lanczos { lobes: 3.0 },
        }
    }
}
impl Kernel {
    pub fn generic(self) -> Option<SwsScaler> {
        match self {
            Self::Point => Some(SwsScaler::Point),
            Self::Bilinear => Some(SwsScaler::Bilinear),
            Self::Bicubic { b: 0.0, c: 0.6 } => Some(SwsScaler::Bicubic),
            Self::Lanczos { lobes: 3.0 } => Some(SwsScaler::Lanczos),
            _ => None,
        }
    }
    fn support(self) -> Result<usize> {
        Ok(match self {
            Self::Point | Self::Area => 1,
            Self::Bilinear => 2,
            Self::Bicubic { b, c } if b.abs() <= 2.0 && c.abs() <= 2.0 => 4,
            Self::Lanczos { lobes } if lobes > 0.0 && lobes <= 25.0 => {
                (2.0 * lobes).ceil() as usize
            }
            Self::Gaussian { power } | Self::Experimental { power }
                if power > 0.0 && power <= 100.0 =>
            {
                8
            }
            Self::Sinc | Self::Spline => 20,
            _ => return Err(Error::unsupported("scale", "unsupported kernel parameters")),
        })
    }
}

fn coefficient(kernel: Kernel, d: i64, one: i64, inc: i64) -> i64 {
    const UNIT: i64 = 1 << 30;
    let x = d as f64 / UNIT as f64;
    match kernel {
        Kernel::Bilinear => (UNIT - d).max(0) * (one >> 30),
        Kernel::Bicubic { b, c } if d < 2 * UNIT => {
            const P: i128 = 1 << 24;
            let (b, c) = ((b * P as f64) as i128, (c * P as f64) as i128);
            let d = i128::from(d);
            let dd = (d * d) >> 30;
            let cube = (dd * d) >> 30;
            let unit = i128::from(UNIT);
            let v = if d < unit {
                (12 * P - 9 * b - 6 * c) * cube
                    + (-18 * P + 12 * b + 6 * c) * dd
                    + (6 * P - 2 * b) * unit
            } else {
                (-b - 6 * c) * cube
                    + (6 * b + 30 * c) * dd
                    + (-12 * b - 48 * c) * d
                    + (8 * b + 24 * c) * unit
            };
            (v / i128::from((1i64 << 54) / one)) as i64
        }
        Kernel::Area => {
            let dist = (d - (1 << 29)) * inc;
            ((1i64 << 45) - dist).clamp(0, 1i64 << 46) * (one >> 46)
        }
        Kernel::Lanczos { .. } if x == 0.0 => one,
        Kernel::Lanczos { lobes } if x <= lobes => {
            let t = x * std::f64::consts::PI;
            ((t.sin() * (t / lobes).sin() / (t * t / lobes)) * one as f64) as i64
        }
        Kernel::Sinc => {
            let t = x * std::f64::consts::PI;
            (if d == 0 { 1.0 } else { t.sin() / t } * one as f64) as i64
        }
        Kernel::Gaussian { power } => ((-power * x * x).exp2() * one as f64) as i64,
        Kernel::Experimental { power } => {
            let c = if x < 1.0 {
                (x * std::f64::consts::PI).cos()
            } else {
                -1.0
            };
            ((0.5 + 0.5 * c.signum() * c.abs().powf(power)) * one as f64) as i64
        }
        Kernel::Spline => {
            let p = -2.196152422706632;
            let (mut a, mut b, mut c, mut d) = (1.0, 0.0, p, -p - 1.0);
            let mut t = x;
            while t > 1.0 {
                (a, b, c, d) = (
                    0.0,
                    b + 2.0 * c + 3.0 * d,
                    c + 3.0 * d,
                    -b - 3.0 * c - 6.0 * d,
                );
                t -= 1.0;
            }
            ((((d * t + c) * t + b) * t + a) * one as f64) as i64
        }
        _ => 0,
    }
}

impl Axis {
    pub(super) fn new(
        src: usize,
        dst: usize,
        (src_position, dst_position): (i64, i64),
        kernel: Kernel,
        horizontal: bool,
        accurate: bool,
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
        if kernel == Kernel::Point {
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
        let support = kernel.support()?;
        let linear_area = kernel == Kernel::Area && inc <= 65536;
        let count = if linear_area {
            2
        } else {
            (1 + if inc <= 65536 {
                support
            } else {
                (support * src).div_ceil(dst)
            })
            .min(src.saturating_sub(2))
            .max(1)
        };
        let one = 1i64 << (54 - (src / dst).max(1).ilog2().min(8));
        let mut positions = vec![0i64; dst];
        let mut rows = vec![0i64; count * dst];
        let mut max_taps = 1;
        for i in (0..dst).rev() {
            let row = &mut rows[i * count..(i + 1) * count];
            let center = ((dst_position * inc) >> 7) - src_position * 512 + 2 * i as i64 * inc;
            let pos16 = ((dst_position * inc) >> 8) - src_position * 256 + i as i64 * inc;
            let mut start = if linear_area {
                pos16 >> 16
            } else {
                (center - (count as i64 - 2) * 65536) / 131072
            };
            for (j, c) in row.iter_mut().enumerate() {
                let pos = start + j as i64;
                *c = if linear_area {
                    (one - (pos * 65536 - pos16).abs() * (one >> 16)).max(0)
                } else {
                    let mut d = (pos * 131072 - center).abs() << 13;
                    if inc > 65536 {
                        d = (i128::from(d) * dst as i128 / src as i128) as i64;
                    }
                    coefficient(kernel, d, one, inc)
                };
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
        let max = if cfg!(target_arch = "x86_64") && accurate {
            256 * 16 / 24
        } else {
            256
        };
        if taps >= max {
            return Err(Error::unsupported(
                "scale/cascade",
                "filter requires an intermediate picture",
            ));
        }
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

    pub(super) fn row(&self, i: usize) -> &[i16] {
        &self.coeff[i * self.taps..(i + 1) * self.taps]
    }
}
