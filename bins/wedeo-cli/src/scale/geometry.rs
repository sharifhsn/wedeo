//! Sample-preserving crop, flips and quarter turns on CPU picture planes.
use super::{expression, output_sar};
mod canvas;
use wedeo::core::*;
use wedeo::graph::VideoFilter;
use wedeo::video_ops::VideoContract;

fn invalid(msg: &'static str) -> Error {
    Error::invalid_argument("video geometry", msg)
}

pub(super) fn accepted_layout(name: &str, layout: PixelLayout) -> bool {
    let (x, y) = layout.subsampling.factors();
    match name {
        "transpose" => x == y,
        "pad" | "crop" | "hflip" => !matches!(layout.order, CompOrder::Yuyv | CompOrder::Uyvy),
        _ => true,
    }
}

#[derive(Clone)]
enum Op {
    Crop(Box<Crop>),
    Pad(wedeo::graph::PadFilter),
    Aspect,
    HFlip,
    VFlip,
    Transpose(u8),
    Pass,
}
#[derive(Clone)]
pub(super) struct Filter {
    op: Op,
    pub(super) size: (u32, u32),
    pub(super) sar: Rational,
}

impl Filter {
    // vf_crop advertises keep_aspect on the filter link but leaves the input
    // frame SAR intact. Encoders observe the ratio on the delivered picture.
    pub(super) fn frame_sar(&self, sar: Rational) -> Rational {
        if matches!(self.op, Op::Aspect) {
            return self.sar;
        }
        if matches!(self.op, Op::Transpose(_)) && sar.is_valid() {
            sar.invert()
        } else {
            sar
        }
    }
    pub(super) fn parse(
        name: &str,
        args: Option<&str>,
        size: (u32, u32),
        layout: PixelLayout,
        sar: Rational,
    ) -> Result<Self> {
        let mut out = Self {
            op: Op::Pass,
            size,
            sar,
        };
        out.op = match name {
            "pad" => {
                let pad = canvas::padding(args.unwrap_or(""), size, layout, sar)?;
                out.size = (pad.dst_width, pad.dst_height);
                Op::Pad(pad)
            }
            "setsar" | "setdar" => {
                out.sar = canvas::aspect(name, args.unwrap_or(""), size, layout, sar)?;
                Op::Aspect
            }
            "crop" => {
                let (crop, dims, aspect) = Crop::parse(args.unwrap_or(""), size, layout, sar)?;
                out.size = dims;
                out.sar = aspect;
                Op::Crop(Box::new(crop))
            }
            "vflip" | "hflip" => {
                if args.is_some_and(|s| !s.is_empty()) {
                    return Err(invalid("flip does not take options"));
                }
                if name == "hflip" {
                    Op::HFlip
                } else {
                    Op::VFlip
                }
            }
            "transpose" => {
                let mut dir = 0;
                let mut passthrough = 0;
                for (i, arg) in args.into_iter().flat_map(|s| s.split(':')).enumerate() {
                    let (key, val) = match arg.split_once('=') {
                        Some(pair) => pair,
                        None if i == 0 => ("dir", arg),
                        None if i == 1 => ("passthrough", arg),
                        None => return Err(invalid("too many transpose options")),
                    };
                    match key {
                        "dir" => {
                            dir = match val {
                                "cclock_flip" => 0,
                                "clock" => 1,
                                "cclock" => 2,
                                "clock_flip" => 3,
                                _ => val
                                    .parse::<u8>()
                                    .ok()
                                    .filter(|&v| v < 8)
                                    .ok_or_else(|| invalid("invalid transpose direction"))?,
                            }
                        }
                        "passthrough" => {
                            passthrough = match val {
                                "none" | "0" => 0,
                                "landscape" | "1" => 1,
                                "portrait" | "2" => 2,
                                _ => return Err(invalid("invalid transpose passthrough")),
                            }
                        }
                        _ => return Err(invalid("unknown transpose option")),
                    }
                }
                if dir >= 4 {
                    dir &= 3;
                    passthrough = 1;
                }
                if passthrough == 2 && size.0 <= size.1 || passthrough == 1 && size.0 >= size.1 {
                    Op::Pass
                } else {
                    out.size = (size.1, size.0);
                    if sar.is_valid() {
                        out.sar = sar.invert();
                    }
                    Op::Transpose(dir)
                }
            }
            _ => return Err(invalid("unknown geometry operation")),
        };
        Ok(out)
    }
}

#[derive(Clone)]
struct Variables {
    source: (u32, u32),
    raw: (f64, f64),
    sar: Rational,
    align: (u32, u32),
    xy: (f64, f64),
    aspect: f64,
}
impl Variables {
    fn new(source: (u32, u32), layout: PixelLayout, sar: Rational) -> Self {
        Self {
            source,
            raw: (f64::NAN, f64::NAN),
            sar,
            align: layout.subsampling.factors(),
            xy: (f64::NAN, f64::NAN),
            aspect: f64::from(source.0) / f64::from(source.1),
        }
    }
    fn eval(&self, text: &str, clock: Option<(u64, f64)>) -> Result<f64> {
        let (w, h) = self.source;
        let sar = if self.sar.is_valid() {
            self.sar.to_f64()
        } else {
            1.0
        };
        expression::eval(text, &|key| {
            Some(match key {
                "iw" | "in_w" | "w" => f64::from(w),
                "ih" | "in_h" | "h" => f64::from(h),
                "ow" | "out_w" => self.raw.0,
                "oh" | "out_h" => self.raw.1,
                "x" => self.xy.0,
                "y" => self.xy.1,
                "a" => self.aspect,
                "sar" => sar,
                "dar" => sar * self.aspect,
                "hsub" => f64::from(self.align.0),
                "vsub" => f64::from(self.align.1),
                "n" => clock?.0 as f64,
                "t" => clock?.1,
                "PI" => std::f64::consts::PI,
                "E" => std::f64::consts::E,
                "PHI" => (1. + 5.0f64.sqrt()) / 2.,
                "NAN" => f64::NAN,
                _ => return None,
            })
        })
    }
}

fn options<'a, const N: usize>(
    text: &'a str,
    mut values: [&'a str; N],
    keys: [&[&str]; N],
) -> Result<[&'a str; N]> {
    for (position, field) in text.split(':').enumerate() {
        if field.is_empty() {
            continue;
        }
        let (index, value) = if let Some((k, v)) = field.split_once('=') {
            (
                keys.iter()
                    .position(|names| names.contains(&k))
                    .ok_or_else(|| invalid("unknown filter option"))?,
                v,
            )
        } else {
            (position, field)
        };
        *values
            .get_mut(index)
            .ok_or_else(|| invalid("too many filter options"))? = value;
    }
    Ok(values)
}

#[derive(Clone)]
struct Crop {
    vars: Variables,
    exact: bool,
    x_expr: String,
    y_expr: String,
    origin: (u32, u32),
    frame: u64,
}
impl Crop {
    fn eval(&self, text: &str, t: f64) -> Result<f64> {
        self.vars.eval(text, Some((self.frame, t)))
    }
    fn parse(
        args: &str,
        source: (u32, u32),
        layout: PixelLayout,
        sar: Rational,
    ) -> Result<(Self, (u32, u32), Rational)> {
        let options = options(
            args,
            ["iw", "ih", "(iw-ow)/2", "(ih-oh)/2", "0", "0"],
            [
                &["w", "out_w"],
                &["h", "out_h"],
                &["x"],
                &["y"],
                &["keep_aspect"],
                &["exact"],
            ],
        )?;
        let flag = |text: &str| match text {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(invalid("invalid boolean crop option")),
        };
        let mut vars = Variables::new(source, layout, sar);
        vars.aspect = f64::from(source.0 as f32 / source.1 as f32);
        let mut c = Self {
            vars,
            exact: flag(options[5])?,
            x_expr: options[2].into(),
            y_expr: options[3].into(),
            origin: (0, 0),
            frame: 0,
        };
        c.vars.raw.0 = c.eval(options[0], f64::NAN)?;
        c.vars.raw.1 = c.eval(options[1], f64::NAN)?;
        c.vars.raw.0 = c.eval(options[0], f64::NAN)?;
        let dim = |n: f64, max: u32, align: u32| -> Result<u32> {
            if !n.is_finite() || n < 0.0 || n > f64::from(i32::MAX) {
                return Err(invalid("invalid crop dimension"));
            }
            let mut v = n.round_ties_even() as u32;
            if !c.exact {
                v -= v % align;
            }
            if v == 0 || v > max {
                return Err(invalid("crop exceeds input dimensions"));
            }
            Ok(v)
        };
        let dims = (
            dim(c.vars.raw.0, source.0, c.vars.align.0)?,
            dim(c.vars.raw.1, source.1, c.vars.align.1)?,
        );
        c.origin = ((source.0 - dims.0) / 2, (source.1 - dims.1) / 2);
        c.eval(&c.x_expr, f64::NAN)?;
        c.eval(&c.y_expr, f64::NAN)?;
        Ok((
            c,
            dims,
            if flag(options[4])? {
                output_sar(sar, source, dims)
            } else {
                sar
            },
        ))
    }
    fn position(&mut self, size: (u32, u32), frame: &VideoFrame) -> Result<(u32, u32)> {
        let t = frame
            .pts
            .get()
            .map_or(f64::NAN, |p| p as f64 * frame.time_base.to_f64());
        self.vars.xy.0 = self.eval(&self.x_expr, t)?;
        self.vars.xy.1 = self.eval(&self.y_expr, t)?;
        self.vars.xy.0 = self.eval(&self.x_expr, t)?;
        let clamp = |v: f64, last: u32, max: u32, alignment: u32| {
            let v = if v.is_nan() {
                last
            } else {
                v.round_ties_even().clamp(0., max as f64) as u32
            };
            if self.exact { v } else { v - v % alignment }
        };
        self.origin = (
            clamp(
                self.vars.xy.0,
                self.origin.0,
                self.vars.source.0 - size.0,
                self.vars.align.0,
            ),
            clamp(
                self.vars.xy.1,
                self.origin.1,
                self.vars.source.1 - size.1,
                self.vars.align.1,
            ),
        );
        self.frame += 1;
        Ok(self.origin)
    }
}

impl VideoFilter for Filter {
    fn negotiate(&mut self, src: &VideoContract) -> Result<VideoContract> {
        Ok(VideoContract::new(self.size.0, self.size.1, src.layout).with_color(src.color))
    }
    fn process(&mut self, frame: VideoFrame, _: &BufferPool) -> Result<Option<VideoFrame>> {
        self.apply(frame, None).map(Some)
    }
}
impl Filter {
    pub(super) fn apply(
        &mut self,
        mut frame: VideoFrame,
        pool: Option<&std::sync::Arc<BufferPool>>,
    ) -> Result<VideoFrame> {
        if let Op::Pad(pad) = &self.op {
            return pad.paint_rgba(frame, pad.color);
        }
        let input = (frame.width, frame.height);
        let (w, h) = self.size;
        let origin = if let Op::Crop(c) = &mut self.op {
            c.position(self.size, &frame)?
        } else {
            (0, 0)
        };
        let layout = frame.layout;
        let planes = frame
            .planes_mut()
            .ok_or_else(|| invalid("geometry requires CPU picture planes"))?;
        for (i, plane) in planes.iter_mut().enumerate() {
            let (bytes, rows) = layout
                .plane_dims(w, h, i)
                .ok_or_else(|| invalid("missing plane geometry"))?;
            let unit = layout.plane_dims(1, 1, i).unwrap().0;
            match self.op {
                Op::Pass | Op::Aspect => {}
                Op::Pad(_) => unreachable!("padding handled above"),
                Op::Crop(_) => {
                    let (dx, dy) = if matches!(i, 1 | 2)
                        && (layout.packing == PlanePacking::Planar
                            || i == 1 && layout.packing == PlanePacking::SemiPlanar)
                    {
                        layout.subsampling.factors()
                    } else {
                        (1, 1)
                    };
                    let x = origin.0 as usize * unit / dx as usize;
                    let y = origin.1 as usize / dy as usize;
                    if x + bytes > plane.width_bytes || y + rows > plane.height {
                        return Err(invalid("crop exceeds plane storage"));
                    }
                    let pos = plane
                        .row_offset(y)
                        .and_then(|n| n.checked_add(x))
                        .ok_or_else(|| invalid("invalid crop origin"))?;
                    *plane = BorderedPlane::from_buffer(
                        plane.buffer.clone(),
                        pos,
                        plane.stride,
                        bytes,
                        rows,
                    );
                }
                Op::VFlip => {
                    let pos = plane
                        .row_offset(rows - 1)
                        .ok_or_else(|| invalid("invalid flip origin"))?;
                    *plane = BorderedPlane::from_buffer(
                        plane.buffer.clone(),
                        pos,
                        -plane.stride,
                        bytes,
                        rows,
                    );
                }
                Op::HFlip | Op::Transpose(_) => {
                    use wedeo::video_ops::DisplayTransform;
                    let transform = match self.op {
                        Op::Transpose(dir) => DisplayTransform {
                            a: 0,
                            b: if dir & 2 != 0 { -1 } else { 1 },
                            c: if dir & 1 != 0 { -1 } else { 1 },
                            d: 0,
                        },
                        _ => DisplayTransform {
                            a: -1,
                            b: 0,
                            c: 0,
                            d: 1,
                        },
                    };
                    let (row_bytes, height) = layout.plane_dims(input.0, input.1, i).unwrap();
                    *plane = wedeo::video_ops::oriented_plane(
                        plane,
                        (0, 0),
                        (row_bytes / unit, height),
                        unit,
                        transform,
                        pool,
                    )?;
                }
            }
        }
        frame.width = w;
        frame.height = h;
        frame.sar = self.frame_sar(frame.sar);
        frame.crop = CropRect::ZERO;
        Ok(frame)
    }
}
