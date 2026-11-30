//! FFmpeg output scaling. Evaluate dimensions against each selected video stream.
mod expression;
mod geometry;
mod packing;
mod packing_xyz;
use wedeo::core::*;
use wedeo::graph::{GraphBuilder, NodeId};
use wedeo::video_ops::planar::rgb;
use wedeo::video_ops::{
    IDENTITY_DISPLAY_MATRIX, SwsOpList, SwsOptions, SwsScaler, VideoContract,
    planar::{Kernel, PlanarBackend, PlanarResize},
};

fn bad(msg: impl Into<String>) -> Error {
    Error::invalid_argument("scale", msg.into())
}

#[derive(Clone, Copy)]
struct Flags {
    kernel: Kernel,
    accurate: bool,
    bitexact: bool,
}
impl Default for Flags {
    fn default() -> Self {
        Self {
            kernel: SwsScaler::Bicubic.into(),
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
                "neighbor" | "point" => Kernel::Point,
                "bilinear" => Kernel::Bilinear,
                "bicubic" => SwsScaler::Bicubic.into(),
                "lanczos" => SwsScaler::Lanczos.into(),
                "area" => Kernel::Area,
                "bicublin" => Kernel::Bicublin,
                "gauss" => Kernel::Gaussian { power: 3.0 },
                "sinc" => Kernel::Sinc,
                "spline" => Kernel::Spline,
                "experimental" => Kernel::Experimental { power: 1.0 },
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

#[derive(Clone)]
pub(crate) struct Step {
    interl: i8,
    field: Option<FieldMode>,
    geometry: Option<geometry::Filter>,
    pub size: (u32, u32),
    pub layout: PixelLayout,
    flags: Flags,
    pub sar: Rational,
    input_location: ChromaLocation,
    pub output_location: ChromaLocation,
    input_range: ColorRange,
    pub output_range: ColorRange,
    input_matrix: MatrixCoefficients,
    pub output_matrix: MatrixCoefficients,
}

pub(crate) fn frame_sar(steps: &[Step], initial: Rational) -> Rational {
    steps.iter().fold(initial, |sar, step| {
        if let Some(g) = &step.geometry {
            g.frame_sar(sar)
        } else if step.field.is_some() {
            sar
        } else {
            step.sar
        }
    })
}

fn filter_name(text: &str) -> &str {
    text.trim()
        .split_once('=')
        .map_or(text.trim(), |(name, _)| name)
}
fn layout_chain<'a>(filters: &'a [&'a str]) -> &'a [&'a str] {
    let n = filters
        .iter()
        .take_while(|f| {
            matches!(
                filter_name(f),
                "crop"
                    | "hflip"
                    | "vflip"
                    | "transpose"
                    | "pad"
                    | "setsar"
                    | "setdar"
                    | "null"
                    | "setfield"
            )
        })
        .count();
    &filters[..n]
}

fn split_filters(expr: &str) -> Vec<&str> {
    // Commas inside expression functions belong to their argument list.
    let mut depth = 0i32;
    expr.split(|ch| match ch {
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
    })
    .collect()
}

pub(crate) fn steps(
    expr: Option<&str>,
    size: Option<(u32, u32)>,
    global: Option<&str>,
    video: &VideoStreamParams,
    requested: Option<PixelLayout>,
    requested_range: Option<&str>,
) -> Result<Vec<Step>> {
    let defaults = global.map(Flags::parse).transpose()?.unwrap_or_default();
    let mut steps = Vec::new();
    let mut geometry = video.crop.display_size(video.width, video.height);
    let mut sar = video.sar;
    let mut current = video.layout;
    let mut current_matrix = video.color.matrix;
    let explicit_range = requested_range.map(range).transpose()?.flatten();
    let range_for = |from: PixelLayout, to: PixelLayout, prior: ColorRange| {
        if from.model == to.model {
            prior
        } else if to.model == ColorModel::Gray || to.model == ColorModel::Rgb {
            ColorRange::Full
        } else {
            ColorRange::Limited
        }
    };
    let mut loc = video.color.chroma_location;
    let chain_text = expr.unwrap_or("").replace("\\,", ",");
    let filters = if expr.is_some() {
        split_filters(&chain_text)
    } else {
        Vec::new()
    };
    let geometry_only = !filters.is_empty()
        && layout_chain(&filters).len() == filters.len()
        && size.is_none()
        && requested.is_none_or(|l| l == current)
        && requested_range.is_none();
    let active = !geometry_only
        && (expr.is_some() || size.is_some() || requested.is_some() || requested_range.is_some());
    let source_range = if active && video.color.range == ColorRange::Unspecified {
        if video.layout.model == ColorModel::Ycbcr {
            ColorRange::Limited
        } else {
            ColorRange::Full
        }
    } else {
        video.color.range
    };
    let mut current_range = source_range;
    if let Some(matrix) = video.display_matrix {
        let transform = wedeo::video_ops::DisplayTransform::from_matrix(&matrix)?;
        if !transform.is_identity() {
            geometry = transform.output_dims(geometry.0, geometry.1);
            if transform.swaps_axes() && sar.is_valid() {
                sar = sar.invert();
            }
            steps.push(Step {
                interl: 0,
                field: None,
                geometry: None,
                size: geometry,
                layout: current,
                flags: defaults,
                sar,
                input_location: loc,
                output_location: loc,
                input_range: current_range,
                output_range: current_range,
                input_matrix: current_matrix,
                output_matrix: current_matrix,
            });
        }
    }
    if !filters.is_empty() {
        for (index, item) in filters.iter().enumerate() {
            let item = item.trim();
            if matches!(item, "null" | "scale") {
                continue;
            }
            if item == "setfield" || item.starts_with("setfield=") {
                let text = item.strip_prefix("setfield=").unwrap_or("auto");
                let field = match text.strip_prefix("mode=").unwrap_or(text) {
                    "auto" | "-1" => continue,
                    "bff" | "0" => FieldMode::Bottom,
                    "tff" | "1" => FieldMode::Top,
                    "prog" | "2" => FieldMode::Progressive,
                    _ => return Err(bad("setfield expects auto, bff, tff or prog")),
                };
                steps.push(Step {
                    interl: 0,
                    field: Some(field),
                    geometry: None,
                    size: geometry,
                    layout: current,
                    flags: defaults,
                    sar,
                    input_location: loc,
                    output_location: loc,
                    input_range: current_range,
                    output_range: current_range,
                    input_matrix: current_matrix,
                    output_matrix: current_matrix,
                });
                continue;
            }
            let (name, args) = item
                .split_once('=')
                .map_or((item, None), |(k, v)| (k, Some(v)));
            if matches!(
                name,
                "crop" | "hflip" | "vflip" | "transpose" | "pad" | "setsar" | "setdar"
            ) {
                let mut template = Step {
                    interl: 0,
                    field: None,
                    geometry: None,
                    size: geometry,
                    layout: current,
                    flags: defaults,
                    sar,
                    input_location: loc,
                    output_location: loc,
                    input_range: current_range,
                    output_range: current_range,
                    input_matrix: current_matrix,
                    output_matrix: current_matrix,
                };
                if steps.iter().all(|s| s.field.is_some()) && video.crop != CropRect::ZERO {
                    steps.push(template.clone());
                }
                if !geometry::accepted_layout(name, current) {
                    let chain = layout_chain(&filters[index..]);
                    let accepted = |l| {
                        chain
                            .iter()
                            .all(|f| geometry::accepted_layout(filter_name(f), l))
                    };
                    let next = filters
                        .get(index + chain.len())
                        .and_then(|f| f.trim().strip_prefix("format="))
                        .map(|f| select_format(f, current, requested))
                        .transpose()?
                        .or_else(|| {
                            requested
                                .filter(|_| index + chain.len() == filters.len() && size.is_none())
                        });
                    let mut fallback = current;
                    fallback.packing = PlanePacking::Planar;
                    fallback.subsampling = if chain.iter().any(|f| filter_name(f) == "transpose") {
                        Subsampling::Cs444
                    } else {
                        current.subsampling
                    };
                    fallback.order = CompOrder::Yuv;
                    let target = next.filter(|&l| accepted(l)).unwrap_or(fallback);
                    let color = rgb::output_color(
                        current,
                        target,
                        ColorDesc {
                            matrix: current_matrix,
                            ..video.color
                        },
                    );
                    current_range = range_for(current, target, current_range);
                    template.layout = target;
                    template.output_range = current_range;
                    template.output_matrix = color.matrix;
                    steps.push(template.clone());
                    current = target;
                    current_matrix = color.matrix;
                    template.input_matrix = current_matrix;
                    template.input_range = current_range;
                }
                let filter = geometry::Filter::parse(name, args, geometry, current, sar)?;
                geometry = filter.size;
                sar = filter.sar;
                template.size = geometry;
                template.sar = sar;
                template.geometry = Some(filter);
                steps.push(template);
                continue;
            }
            if let Some(list) = item.strip_prefix("format=") {
                let selected = select_format(list, current, requested)?;
                let next_matrix = rgb::output_color(
                    current,
                    selected,
                    ColorDesc {
                        matrix: current_matrix,
                        ..video.color
                    },
                )
                .matrix;
                let next_range = if index + 1 == filters.len() && size.is_none() {
                    explicit_range
                } else {
                    None
                }
                .unwrap_or_else(|| range_for(current, selected, current_range));
                if selected != current || steps.is_empty() || next_range != current_range {
                    steps.push(Step {
                        interl: 0,
                        field: None,
                        geometry: None,
                        size: geometry,
                        layout: selected,
                        input_matrix: current_matrix,
                        output_matrix: next_matrix,
                        flags: defaults,
                        sar,
                        input_range: current_range,
                        output_range: next_range,
                        input_location: loc,
                        output_location: loc,
                    });
                }
                current_range = next_range;
                current_matrix = next_matrix;
                current = selected;
                continue;
            }
            let text = item.strip_prefix("scale=").ok_or_else(|| {
                Error::unsupported("video filter", format!("unsupported filter '{item}'"))
            })?;
            let mut spec = Dimensions::default();
            let mut interl = 0;
            let mut input_loc = None;
            let mut output_loc = None;
            let (mut in_matrix, mut out_matrix) = (None, None);
            let (mut in_range, mut out_range) = (None, None);
            let mut flags = defaults;
            let mut params = [None; 2];
            for (i, field) in text.split(':').enumerate() {
                match field.split_once('=') {
                    Some(("w" | "width", v)) => spec.w = v,
                    Some(("h" | "height", v)) => spec.h = v,
                    Some((k @ ("param0" | "param1"), v)) => {
                        let param = v
                            .parse::<f64>()
                            .map_err(|_| bad("invalid scale kernel parameter"))?;
                        if !param.is_finite() {
                            return Err(bad("nonfinite kernel parameter"));
                        }
                        params[usize::from(k == "param1")] = Some(param);
                    }
                    Some(("in_range", v)) => in_range = range(v)?,
                    Some(("out_range", v)) => out_range = range(v)?,
                    Some(("in_color_matrix", v)) => in_matrix = matrix(v)?,
                    Some(("out_color_matrix", v)) => out_matrix = matrix(v)?,
                    Some(("in_chroma_loc", v)) => input_loc = location(v)?,
                    Some(("out_chroma_loc", v)) => output_loc = location(v)?,
                    Some(("size" | "s", v)) => {
                        let (w, h) = v
                            .split_once('x')
                            .ok_or_else(|| bad("expected scale size WxH"))?;
                        spec.w = w;
                        spec.h = h;
                    }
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
                    Some(("interl", v)) => {
                        interl = match v {
                            "-1" | "auto" => -1,
                            "0" | "false" => 0,
                            "1" | "true" => 1,
                            _ => return Err(bad("interl requires -1, 0 or 1")),
                        };
                    }
                    Some(("reset_sar", v)) => {
                        spec.square = match v {
                            "1" | "true" => true,
                            "0" | "false" => false,
                            _ => return Err(bad("invalid reset_sar")),
                        }
                    }
                    None if i == 0
                        && field.split_once('x').is_some_and(|(w, h)| {
                            w.parse::<u32>().is_ok() && h.parse::<u32>().is_ok()
                        }) =>
                    {
                        let (w, h) = field.split_once('x').unwrap();
                        spec.w = w;
                        spec.h = h;
                    }
                    None if i == 0 => spec.w = field,
                    None if i == 1 => spec.h = field,
                    _ => return Err(bad(format!("unsupported scale field '{field}'"))),
                }
            }
            if params.iter().any(Option::is_some) {
                flags.kernel = match flags.kernel {
                    Kernel::Bicubic { b, c } => Kernel::Bicubic {
                        b: params[0].unwrap_or(b),
                        c: params[1].unwrap_or(c),
                    },
                    Kernel::Lanczos { lobes } if params[1].is_none() => Kernel::Lanczos {
                        lobes: params[0].unwrap_or(lobes),
                    },
                    Kernel::Gaussian { power } if params[1].is_none() => Kernel::Gaussian {
                        power: params[0].unwrap_or(power),
                    },
                    Kernel::Experimental { power } if params[1].is_none() => Kernel::Experimental {
                        power: params[0].unwrap_or(power),
                    },
                    _ => return Err(bad("parameters unsupported for this scale kernel")),
                };
            }
            // FFmpeg can negotiate the scaler output through following filters
            // that keep their input layout, before those filters touch pixels.
            let tail = &filters[index + 1..];
            let chain = layout_chain(tail);
            let n = chain.len();
            let candidate =
                if let Some(list) = tail.get(n).and_then(|s| s.trim().strip_prefix("format=")) {
                    Some(select_format(list, current, requested)?)
                } else if n == tail.len() && size.is_none() {
                    requested
                } else {
                    None
                };
            let layout = candidate
                .filter(|&l| {
                    chain
                        .iter()
                        .all(|s| geometry::accepted_layout(filter_name(s), l))
                })
                .unwrap_or(current);
            let dims = spec.resolve(geometry, sar, current, layout)?;
            let input_range = in_range.unwrap_or(current_range);
            let last_range = if index + 1 == filters.len() && size.is_none() {
                explicit_range
            } else {
                None
            };
            current_range = out_range
                .or(last_range)
                .unwrap_or_else(|| range_for(current, layout, current_range));
            let input_matrix = in_matrix.unwrap_or(current_matrix);
            let output_matrix = out_matrix.unwrap_or_else(|| {
                rgb::output_color(
                    current,
                    layout,
                    ColorDesc {
                        matrix: current_matrix,
                        ..video.color
                    },
                )
                .matrix
            });
            if input_matrix != output_matrix
                && current.model == ColorModel::Ycbcr
                && layout.model == ColorModel::Ycbcr
            {
                return Err(Error::unsupported(
                    "scale",
                    "YUV matrix conversion requires an RGB intermediate",
                ));
            }
            current_matrix = output_matrix;
            current = layout;
            let source_location = input_loc.unwrap_or(loc);
            loc = output_loc.unwrap_or(if loc == ChromaLocation::Unspecified {
                source_location
            } else {
                loc
            });
            sar = if spec.square {
                Rational::new(1, 1)
            } else {
                output_sar(sar, geometry, dims)
            };
            steps.push(Step {
                interl,
                field: None,
                geometry: None,
                size: dims,
                input_matrix,
                output_matrix,
                layout,
                flags,
                sar,
                input_range,
                output_range: current_range,
                input_location: source_location,
                output_location: loc,
            });
            geometry = dims;
        }
    }
    let output = requested.unwrap_or(current);
    if size.is_some()
        || (output != current
            && (PlanarResize::can_convert(current, output)
                || rgb::supports(current, output)
                || packing::working(output).is_some()
                || packing::working(current).is_some()))
    {
        let size = size.unwrap_or(geometry);
        let size = validate(i64::from(size.0), i64::from(size.1))?;
        let input_matrix = current_matrix;
        current_matrix = rgb::output_color(
            current,
            output,
            ColorDesc {
                matrix: input_matrix,
                ..video.color
            },
        )
        .matrix;
        let input_range = current_range;
        current_range = explicit_range.unwrap_or_else(|| range_for(current, output, current_range));
        steps.push(Step {
            interl: 0,
            field: None,
            geometry: None,
            size,
            input_matrix,
            output_matrix: current_matrix,
            input_range,
            output_range: current_range,
            layout: output,
            flags: defaults,
            input_location: loc,
            output_location: loc,
            sar: output_sar(sar, geometry, size),
        });
    }
    // The final format negotiation can add a range conversion after the
    // requested scale. Keep both rounding boundaries just as the CLI does.
    let negotiated =
        explicit_range.unwrap_or_else(|| range_for(video.layout, output, source_range));
    if current_range != negotiated {
        let (dims, aspect) = steps.last().map_or((geometry, sar), |s| (s.size, s.sar));
        steps.push(Step {
            interl: 0,
            field: None,
            geometry: None,
            size: dims,
            input_matrix: current_matrix,
            output_matrix: current_matrix,
            layout: output,
            flags: defaults,
            sar: aspect,
            input_location: loc,
            output_location: loc,
            input_range: current_range,
            output_range: negotiated,
        });
    }
    Ok(steps)
}

fn select_format(
    list: &str,
    current: PixelLayout,
    requested: Option<PixelLayout>,
) -> Result<PixelLayout> {
    let list = list.strip_prefix("pix_fmts=").unwrap_or(list);
    let formats = list
        .split('|')
        .map(|v| {
            crate::ops::parse_pixel_layout(v)
                .ok_or_else(|| bad(format!("unsupported pixel format '{v}'")))
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(wanted) = requested.filter(|f| formats.contains(f)) {
        return Ok(wanted);
    }
    if formats.contains(&current) {
        return Ok(current);
    }
    if let [format] = formats.as_slice() {
        return Ok(*format);
    }
    Err(Error::unsupported(
        "format",
        "cannot negotiate these alternative pixel formats",
    ))
}

fn matrix(name: &str) -> Result<Option<MatrixCoefficients>> {
    Ok(Some(match name {
        "auto" | "unknown" => return Ok(None),
        "bt601" | "bt470" | "bt470bg" => MatrixCoefficients::Bt470bg,
        "smpte170m" => MatrixCoefficients::Smpte170m,
        "bt709" => MatrixCoefficients::Bt709,
        "smpte240m" => MatrixCoefficients::Smpte240m,
        "fcc" => MatrixCoefficients::Fcc,
        "bt2020" | "bt2020nc" => MatrixCoefficients::Bt2020Ncl,
        _ => return Err(bad(format!("unsupported color matrix '{name}'"))),
    }))
}

fn range(v: &str) -> Result<Option<ColorRange>> {
    Ok(match v {
        "full" | "pc" | "jpeg" | "2" => Some(ColorRange::Full),
        "limited" | "tv" | "mpeg" | "1" => Some(ColorRange::Limited),
        "auto" | "unknown" | "0" => None,
        _ => return Err(bad("invalid color range")),
    })
}
fn location(v: &str) -> Result<Option<ChromaLocation>> {
    Ok(Some(match v {
        "unspecified" | "auto" | "0" => return Ok(None),
        "left" | "1" => ChromaLocation::Left,
        "center" | "2" => ChromaLocation::Center,
        "topleft" | "3" => ChromaLocation::TopLeft,
        "top" | "4" => ChromaLocation::Top,
        "bottomleft" | "5" => ChromaLocation::BottomLeft,
        "bottom" | "6" => ChromaLocation::Bottom,
        _ => return Err(bad("invalid chroma location")),
    }))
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
    fn resolve(
        &self,
        (iw, ih): (u32, u32),
        sar: Rational,
        src: PixelLayout,
        dst: PixelLayout,
    ) -> Result<(u32, u32)> {
        let ratio = if sar.num > 0 && sar.den > 0 {
            f64::from(sar.num) / f64::from(sar.den)
        } else {
            1.0
        };
        let subsampling = |layout: PixelLayout| match layout.subsampling {
            Subsampling::Cs420 => (2., 2.),
            Subsampling::Cs422 => (2., 1.),
            Subsampling::Cs440 => (1., 2.),
            Subsampling::Cs411 => (4., 1.),
            Subsampling::Cs410 => (4., 4.),
            _ => (1., 1.),
        };
        let (hsub, vsub) = subsampling(src);
        let (ohsub, ovsub) = subsampling(dst);
        let aspect = f64::from(iw) / f64::from(ih);
        let value = |text: &str, ow: f64, oh: f64, default: u32| -> Result<f64> {
            let v = expression::eval(text, &|k| {
                Some(match k {
                    "iw" | "in_w" => f64::from(iw),
                    "ih" | "in_h" => f64::from(ih),
                    "ow" | "out_w" => ow,
                    "oh" | "out_h" => oh,
                    "hsub" => hsub,
                    "vsub" => vsub,
                    "ohsub" => ohsub,
                    "ovsub" => ovsub,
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

#[derive(Clone, Copy)]
enum FieldMode {
    Bottom,
    Top,
    Progressive,
}
impl FieldMode {
    fn apply(self, frame: &mut VideoFrame) {
        frame
            .flags
            .set(FrameFlags::INTERLACED, !matches!(self, Self::Progressive));
        if !matches!(self, Self::Progressive) {
            frame
                .flags
                .set(FrameFlags::TOP_FIELD_FIRST, matches!(self, Self::Top));
        }
    }
}
impl wedeo::graph::VideoFilter for FieldMode {
    fn process(&mut self, mut frame: VideoFrame, _: &BufferPool) -> Result<Option<VideoFrame>> {
        self.apply(&mut frame);
        Ok(Some(frame))
    }
}

mod reconfigure;
pub(crate) use reconfigure::Request;

pub(crate) fn convert_still(
    frame: VideoFrame,
    video: &VideoStreamParams,
    output: PixelLayout,
) -> Result<VideoFrame> {
    use wedeo::graph::VideoFilter;
    let input = VideoContract::new(frame.width, frame.height, frame.layout)
        .with_color(video.color)
        .with_crop(video.crop)
        .with_display_matrix(video.display_matrix.unwrap_or(IDENTITY_DISPLAY_MATRIX));
    let plan = steps(None, None, None, video, Some(output), None)?;
    let mut chain = reconfigure::CpuChain::new(
        input,
        &plan,
        Request {
            expression: None,
            size: None,
            flags: None,
            range: None,
            strict: false,
            elementary_clock: None,
        },
    )?;
    chain
        .process(frame, &BufferPool::new())?
        .ok_or_else(|| bad("still image produced no output"))
}

type Operation = (
    VideoContract,
    SwsOpList,
    Option<Box<dyn wedeo::video_ops::SwsBackend>>,
);

fn operation(
    src: &VideoContract,
    s: &Step,
    gpu: bool,
    semiplanar_input: bool,
    packed: Option<PixelLayout>,
) -> Result<Option<Operation>> {
    let layout = s.layout;
    let mut color = src.color;
    color.chroma_location = s.output_location;
    color.range = s.output_range;
    color.matrix = s.output_matrix;
    let dst = VideoContract::new(s.size.0, s.size.1, layout)
        .with_color(rgb::output_color(src.layout, layout, color));
    if *src == dst && s.input_location == s.output_location && s.input_range == s.output_range {
        return Ok(None);
    }
    let opts = SwsOptions {
        scaler: s.flags.kernel.generic().unwrap_or(SwsScaler::Bicubic),
        ..Default::default()
    };
    let mut ops = SwsOpList::build(src, &dst, opts)?;
    if s.interl != 0
        && (gpu
            || !PlanarResize::can_convert(src.layout, dst.layout)
            || src.crop != CropRect::ZERO
            || src.display_matrix != IDENTITY_DISPLAY_MATRIX)
    {
        return Err(Error::unsupported(
            "scale",
            "field scaling requires planar CPU input and output without an unapplied display transform",
        ));
    }
    let backend: Option<Box<dyn wedeo::video_ops::SwsBackend>> = if s.interl == 0
        && !gpu
        && rgb::supports(src.layout, dst.layout)
        && src.crop == CropRect::ZERO
        && src.display_matrix == IDENTITY_DISPLAY_MATRIX
    {
        ops.src = src.clone();
        ops.dst = dst.clone();
        let backend = rgb::Backend {
            kernel: s.flags.kernel,
            accurate: s.flags.accurate,
            bitexact: s.flags.bitexact,
            sar: s.sar,
            input_range: s.input_range,
            input_matrix: s.input_matrix,
            input_location: s.input_location,
        };
        if semiplanar_input {
            Some(Box::new(rgb::SemiplanarInput(backend)))
        } else {
            Some(Box::new(backend))
        }
    } else if !gpu
        && PlanarResize::can_convert(src.layout, dst.layout)
        && src.crop == CropRect::ZERO
        && src.display_matrix == IDENTITY_DISPLAY_MATRIX
    {
        // Keep the original chroma-location tags: legacy swscale interprets
        // unspecified siting as centered for a plane-only conversion.
        ops.src = src.clone();
        ops.dst = dst.clone();
        let backend = PlanarBackend {
            kernel: s.flags.kernel,
            input_location: s.input_location,
            input_range: s.input_range,
            sar: s.sar,
            accurate: s.flags.accurate,
            bitexact: s.flags.bitexact,
        };
        if let Some(target) = packed.filter(|_| s.interl == 0) {
            Some(Box::new(wedeo::video_ops::planar::PackedOutputBackend(
                backend, target,
            )))
        } else if s.interl == 0 {
            Some(Box::new(backend))
        } else {
            Some(Box::new(wedeo::video_ops::planar::FieldBackend {
                planar: backend,
                force: s.interl == 1,
            }))
        }
    } else {
        if s.flags.kernel.generic().is_none() {
            return Err(Error::unsupported(
                "scale",
                "this kernel requires planar CPU input and output",
            ));
        }
        None
    };
    Ok(Some((dst, ops, backend)))
}

pub(crate) fn attach(
    builder: &mut GraphBuilder,
    mut node: NodeId,
    mut src: VideoContract,
    steps: &[Step],
    gpu: bool,
    request: Request,
) -> Result<NodeId> {
    if !gpu {
        let filter = reconfigure::CpuChain::new(src.clone(), steps, request)?;
        let name = if !wedeo::graph::VideoFilter::scaling_operations(&filter).is_empty() {
            "sws_op_list"
        } else if steps.iter().any(|s| s.field.is_some()) {
            "setfield"
        } else {
            "video_geometry"
        };
        let next = builder.add_video_filter(name, src, filter)?;
        builder.connect(node, 0, next, 0)?;
        return Ok(next);
    }
    for s in steps {
        let next = if let Some(mut filter) = s.geometry.clone() {
            use wedeo::graph::VideoFilter;
            let output = filter.negotiate(&src)?;
            let next = builder.add_video_filter("video_geometry", src.clone(), filter)?;
            src = output;
            next
        } else if let Some(mode) = s.field {
            builder.add_video_filter("setfield", src.clone(), mode)?
        } else if let Some((dst, ops, _)) = operation(&src, s, true, false, None)? {
            src = dst;
            builder.add_sws(ops)?
        } else {
            continue;
        };
        builder.connect(node, 0, next, 0)?;
        node = next;
    }
    Ok(node)
}
