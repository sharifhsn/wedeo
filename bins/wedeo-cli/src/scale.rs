//! FFmpeg output scaling. Evaluate dimensions against each selected video stream.
mod expression;
use std::sync::Arc;
use wedeo::core::*;
use wedeo::graph::{GraphBuilder, NodeId, VideoFilter};
use wedeo::video_ops::{
    IDENTITY_DISPLAY_MATRIX, SwsOpList, SwsOptions, SwsScaler, VideoContract, planar::PlanarResize,
};

fn bad(msg: impl Into<String>) -> Error {
    Error::invalid_argument("scale", msg.into())
}

#[derive(Clone, Copy)]
struct Flags {
    kernel: SwsScaler,
    accurate: bool,
    bitexact: bool,
}
impl Default for Flags {
    fn default() -> Self {
        Self {
            kernel: SwsScaler::Bicubic,
            accurate: false,
            bitexact: false,
        }
    }
}
impl Flags {
    fn parse(s: &str) -> Result<Self> {
        let mut flags = Self::default();
        let mut algorithm = None;
        for f in s.split('+').filter(|f| !f.is_empty()) {
            let k = match f {
                "neighbor" | "point" => SwsScaler::Point,
                "bilinear" => SwsScaler::Bilinear,
                "bicubic" => SwsScaler::Bicubic,
                "lanczos" => SwsScaler::Lanczos,
                "accurate_rnd" => {
                    flags.accurate = true;
                    continue;
                }
                "bitexact" => {
                    flags.bitexact = true;
                    continue;
                }
                _ => {
                    return Err(Error::unsupported(
                        "scale",
                        format!("unsupported scaler flag '{f}'"),
                    ));
                }
            };
            if algorithm.replace(k).is_some() {
                return Err(bad("multiple scale algorithms"));
            }
            flags.kernel = k;
        }
        Ok(flags)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Step {
    pub size: (u32, u32),
    flags: Flags,
    pub sar: Rational,
}

pub(crate) fn steps(
    expr: Option<&str>,
    size: Option<(u32, u32)>,
    global: Option<&str>,
    input: (u32, u32),
    sar: Rational,
) -> Result<Vec<Step>> {
    let defaults = global.map(Flags::parse).transpose()?.unwrap_or_default();
    let mut steps = Vec::new();
    let mut geometry = input;
    let mut sar = sar;
    if let Some(expr) = expr {
        // Commas inside function arguments belong to the dimension expression.
        let expr = expr.replace("\\,", ",");
        let mut depth = 0i32;
        for item in expr.split(|ch| match ch {
            '(' => {
                depth += 1;
                false
            }
            ')' => {
                depth -= 1;
                false
            }
            ',' => depth == 0,
            _ => false,
        }) {
            let item = item.trim();
            if item == "null" {
                continue;
            }
            let text = item.strip_prefix("scale=").ok_or_else(|| {
                Error::unsupported("video filter", format!("unsupported filter '{item}'"))
            })?;
            let mut spec = Dimensions::default();
            let mut flags = defaults;
            for (i, field) in text.split(':').enumerate() {
                match field.split_once('=') {
                    Some(("w" | "width", v)) => spec.w = v,
                    Some(("h" | "height", v)) => spec.h = v,
                    Some(("flags", v)) => flags = Flags::parse(v)?,
                    Some(("force_original_aspect_ratio", v)) => {
                        spec.force = match v {
                            "disable" | "0" => 0,
                            "decrease" | "1" => 1,
                            "increase" | "2" => 2,
                            _ => return Err(bad("invalid force_original_aspect_ratio")),
                        }
                    }
                    Some(("force_divisible_by", v)) => {
                        spec.factor = v
                            .parse()
                            .ok()
                            .filter(|n| (1..=256).contains(n))
                            .ok_or_else(|| bad("invalid force_divisible_by"))?
                    }
                    Some(("reset_sar", v)) => {
                        spec.square = match v {
                            "1" | "true" => true,
                            "0" | "false" => false,
                            _ => return Err(bad("invalid reset_sar")),
                        }
                    }
                    None if i == 0 => spec.w = field,
                    None if i == 1 => spec.h = field,
                    _ => return Err(bad(format!("unsupported scale field '{field}'"))),
                }
            }
            let dims = spec.resolve(geometry, sar)?;
            sar = if spec.square {
                Rational::new(1, 1)
            } else {
                output_sar(sar, geometry, dims)
            };
            steps.push(Step {
                size: dims,
                flags,
                sar,
            });
            geometry = dims;
        }
    }
    if let Some(size) = size {
        let size = validate(i64::from(size.0), i64::from(size.1))?;
        steps.push(Step {
            size,
            flags: defaults,
            sar: output_sar(sar, geometry, size),
        });
    }
    Ok(steps)
}

fn output_sar(sar: Rational, (w, h): (u32, u32), (ow, oh): (u32, u32)) -> Rational {
    if sar.num <= 0 || sar.den <= 0 {
        return sar;
    }
    sar * Rational::new(w as i32, ow as i32) * Rational::new(oh as i32, h as i32)
}
fn validate(w: i64, h: i64) -> Result<(u32, u32)> {
    if !(1..=32768).contains(&w) || !(1..=32768).contains(&h) || w * h > 64 * 1024 * 1024 {
        return Err(bad("unsupported output geometry"));
    }
    Ok((w as u32, h as u32))
}
struct Dimensions<'a> {
    w: &'a str,
    h: &'a str,
    force: u8,
    factor: i64,
    square: bool,
}
impl Default for Dimensions<'_> {
    fn default() -> Self {
        Self {
            w: "iw",
            h: "ih",
            force: 0,
            factor: 1,
            square: false,
        }
    }
}
impl Dimensions<'_> {
    fn resolve(&self, (iw, ih): (u32, u32), sar: Rational) -> Result<(u32, u32)> {
        let ratio = if sar.num > 0 && sar.den > 0 {
            f64::from(sar.num) / f64::from(sar.den)
        } else {
            1.0
        };
        let aspect = f64::from(iw) / f64::from(ih);
        let value = |text: &str, ow: f64, oh: f64, default: u32| -> Result<f64> {
            let v = expression::eval(text, &|k| {
                Some(match k {
                    "iw" | "in_w" => f64::from(iw),
                    "ih" | "in_h" => f64::from(ih),
                    "ow" | "out_w" => ow,
                    "oh" | "out_h" => oh,
                    "a" => aspect,
                    "sar" => ratio,
                    "dar" => aspect * ratio,
                    _ => return None,
                })
            })?
            .trunc();
            Ok(if v == 0.0 { f64::from(default) } else { v })
        };
        let w = value(self.w, f64::NAN, f64::NAN, iw)?;
        let h = value(self.h, w, f64::NAN, ih)?;
        let w = value(self.w, w, h, iw)?;
        if !w.is_finite() || !h.is_finite() || w.abs() > 32768.0 || h.abs() > 32768.0 {
            return Err(bad("invalid scale dimensions"));
        }
        let (mut w, mut h) = (w as i64, h as i64);
        let adjusted = if self.square {
            (f64::from(iw) * ratio) as i64
        } else {
            i64::from(iw)
        };
        let ih = i64::from(ih);
        if adjusted <= 0 {
            return Err(bad("invalid adjusted source width"));
        }
        let rescale = |v: i64, n: i64, d: i64| {
            ((i128::from(v) * i128::from(n) + i128::from(d / 2)) / i128::from(d)) as i64
        };
        if w < 0 && h < 0 {
            (w, h) = (adjusted, ih);
        }
        if w < 0 {
            w = rescale(h, adjusted, ih * (-w)) * (-w);
        }
        if h < 0 {
            h = rescale(w, ih, adjusted * (-h)) * (-h);
        }
        if self.force != 0 {
            let n = self.factor;
            let tw = rescale(h, adjusted, ih * n) * n;
            let th = rescale(w, ih, adjusted * n) * n;
            (w, h) = if self.force == 1 {
                (w.min(tw) / n * n, h.min(th) / n * n)
            } else {
                ((w.max(tw) + n - 1) / n * n, (h.max(th) + n - 1) / n * n)
            };
        }
        validate(w, h)
    }
}

struct PlaneFilter {
    resize: PlanarResize,
    pool: Arc<BufferPool>,
    dst: VideoContract,
    sar: Rational,
}
impl VideoFilter for PlaneFilter {
    fn negotiate(&mut self, _: &VideoContract) -> Result<VideoContract> {
        Ok(self.dst.clone())
    }
    fn process(&mut self, frame: VideoFrame, _: &BufferPool) -> Result<Option<VideoFrame>> {
        let mut out = self.resize.execute(frame, &self.pool)?;
        out.sar = self.sar;
        Ok(Some(out))
    }
}
pub(crate) fn attach(
    builder: &mut GraphBuilder,
    mut node: NodeId,
    mut src: VideoContract,
    steps: &[Step],
    gpu: bool,
    pool: &Arc<BufferPool>,
) -> Result<NodeId> {
    for s in steps {
        let dst = VideoContract::new(s.size.0, s.size.1, src.layout).with_color(src.color);
        if src == dst {
            continue;
        }
        let next = if !gpu
            && PlanarResize::supports(src.layout)
            && src.crop == CropRect::ZERO
            && src.display_matrix == IDENTITY_DISPLAY_MATRIX
        {
            let resize = PlanarResize::new(
                (src.width, src.height),
                s.size,
                src.layout,
                src.color.chroma_location,
                s.flags.kernel,
                s.flags.accurate,
                s.flags.bitexact,
            )?;
            builder.add_video_filter(
                "scale",
                src.clone(),
                PlaneFilter {
                    resize,
                    pool: Arc::clone(pool),
                    dst: dst.clone(),
                    sar: s.sar,
                },
            )?
        } else {
            builder.add_sws(SwsOpList::build(
                &src,
                &dst,
                SwsOptions {
                    scaler: s.flags.kernel,
                    ..Default::default()
                },
            )?)?
        };
        builder.connect(node, 0, next, 0)?;
        node = next;
        src = dst;
    }
    Ok(node)
}
