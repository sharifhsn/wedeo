use super::{Variables, invalid, options};
use wedeo::core::{PixelLayout, Rational, Result, reduce, rescale};
use wedeo::graph::PadFilter;

fn ratio(value: f64, max: i64) -> Result<Rational> {
    if !value.is_finite() || value < 0.0 || value > f64::from(i32::MAX) {
        return Err(invalid("invalid aspect ratio"));
    }
    let power = value.max(1.0).log2().floor() as u32;
    let denom = 1i64 << (62 - power);
    let (num, den, _) = reduce((value * denom as f64 + 0.5).floor() as i64, denom, max);
    Ok(Rational::new(num, den))
}

pub(super) fn aspect(
    name: &str,
    text: &str,
    size: (u32, u32),
    layout: PixelLayout,
    sar: Rational,
) -> Result<Rational> {
    let [expr, max] = options(
        text,
        ["0", "100"],
        [
            &[if name == "setsar" { "sar" } else { "dar" }, "r", "ratio"],
            &["max"],
        ],
    )?;
    let max = max
        .parse::<i32>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("invalid aspect maximum"))?;
    let vars = Variables::new(size, layout, sar);
    let r = ratio(vars.eval(expr, None)?, i64::from(max))?;
    if name == "setdar" && r.num > 0 {
        Ok(r * Rational::new(size.1 as i32, size.0 as i32))
    } else {
        Ok(r)
    }
}

fn color(text: &str) -> Result<[u8; 4]> {
    let (name, alpha) = text
        .split_once('@')
        .map_or((text, None), |(n, a)| (n, Some(a)));
    let hex = name
        .strip_prefix('#')
        .or_else(|| name.strip_prefix("0x"))
        .unwrap_or(name);
    let mut rgba = if matches!(hex.len(), 6 | 8) && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        let n = u32::from_str_radix(hex, 16).map_err(|_| invalid("invalid color"))?;
        if hex.len() == 8 {
            n.to_be_bytes()
        } else {
            (n << 8 | 255).to_be_bytes()
        }
    } else {
        let name = name.to_ascii_lowercase();
        // Two historical av_parse_color entries differ from the CSS table.
        match name.as_str() {
            "mediumpurple" => [0x93, 0x70, 0xd8, 255],
            "palevioletred" => [0xd8, 0x70, 0x93, 255],
            _ => {
                let col =
                    palette::named::from_str(&name).ok_or_else(|| invalid("unknown color name"))?;
                [col.red, col.green, col.blue, 255]
            }
        }
    };
    if let Some(value) = alpha {
        rgba[3] = if let Some(hex) = value.strip_prefix("0x") {
            u8::from_str_radix(hex, 16).map_err(|_| invalid("invalid color alpha"))?
        } else {
            (value
                .parse::<f64>()
                .ok()
                .filter(|v| (0.0..=1.0).contains(v))
                .ok_or_else(|| invalid("invalid color alpha"))?
                * 255.0) as u8
        };
    }
    Ok(rgba)
}

pub(super) fn padding(
    text: &str,
    input: (u32, u32),
    layout: PixelLayout,
    sar: Rational,
) -> Result<PadFilter> {
    let [w, h, x, y, fill, eval, aspect] = options(
        text,
        ["iw", "ih", "0", "0", "black", "init", "0"],
        [
            &["w", "width"],
            &["h", "height"],
            &["x"],
            &["y"],
            &["color"],
            &["eval"],
            &["aspect"],
        ],
    )?;
    if !matches!(eval, "init" | "frame" | "0" | "1") {
        return Err(invalid("unknown pad evaluation mode"));
    }
    let mut v = Variables::new(input, layout, sar);
    v.raw.0 = v.eval(w, None)?;
    v.raw.1 = v.eval(h, None)?;
    if v.raw.1.trunc() == 0. {
        v.raw.1 = f64::from(input.1);
    }
    v.raw.0 = v.eval(w, None)?;
    if v.raw.0.trunc() == 0. {
        v.raw.0 = f64::from(input.0);
    }
    let integer = |n: f64| -> Result<i64> {
        if !n.is_finite() || n.abs() > f64::from(i32::MAX) {
            Err(invalid("invalid pad expression"))
        } else {
            Ok(n.trunc() as i64)
        }
    };
    let mut width = integer(v.raw.0)?;
    let mut height = integer(v.raw.1)?;
    let requested = ratio(v.eval(aspect, None)?, i64::from(i32::MAX))?;
    if requested.is_valid() {
        let adjusted = if sar.is_valid() {
            requested * sar.invert()
        } else {
            requested
        };
        let (a, b) = (i64::from(adjusted.num), i64::from(adjusted.den));
        if height < rescale(width, b, a) {
            height = rescale(width, b, a);
            v.raw.1 = height as f64;
        } else {
            width = rescale(height, a, b);
            v.raw.0 = width as f64;
        }
    }
    v.xy.0 = v.eval(x, None)?;
    v.xy.1 = v.eval(y, None)?;
    v.xy.0 = v.eval(x, None)?;
    let center = |n: i64, slack: i64| if n < 0 || n > slack { slack / 2 } else { n };
    let x = center(integer(v.xy.0)?, width - i64::from(input.0));
    let y = center(integer(v.xy.1)?, height - i64::from(input.1));
    let align = |n: i64, f: u32| n.div_euclid(i64::from(f)) * i64::from(f);
    let (w, h) = super::super::validate(align(width, v.align.0), align(height, v.align.1))?;
    if w < input.0 || h < input.1 {
        return Err(invalid("padded dimensions smaller than input"));
    }
    Ok(
        PadFilter::new(w, h, align(x, v.align.0) as u32, align(y, v.align.1) as u32)
            .with_color(color(fill)?),
    )
}
