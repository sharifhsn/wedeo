//! JPEG 2000 Part 1 picture layout, before a movie decoder negotiates its output.
//! SIZ sample grids use component spacing. A JP2 colr box disambiguates 4:4:4 YCbCr from RGB.
use wedeo_core::*;

#[derive(Clone, Copy)]
pub struct Signal {
    pub width: u32,
    pub height: u32,
    pub layout: PixelLayout,
    /// Source component indices in display order (Y,U,V,A or R,G,B,A).
    pub order: [usize; 4],
}
fn invalid(s: &'static str) -> Error {
    Error::invalid_data("jpeg2000", s)
}
fn unsupported(s: &'static str) -> Error {
    Error::unsupported("jpeg2000", s)
}
fn u32be(b: &[u8]) -> u32 {
    u32::from_be_bytes(b[..4].try_into().unwrap())
}
fn box_fields(bytes: &[u8]) -> Option<([u8; 4], usize, usize)> {
    let kind = bytes.get(4..8)?.try_into().ok()?;
    let (prefix, len) = match u32be(bytes) {
        0 => (8, bytes.len()),
        1 => (
            16,
            usize::try_from(u64::from_be_bytes(bytes.get(8..16)?.try_into().ok()?)).ok()?,
        ),
        n => (8, n as usize),
    };
    (len >= prefix).then_some((kind, prefix, len))
}
fn codestream(mut bytes: &[u8]) -> Result<(&[u8], Option<u32>)> {
    let mut color = None;
    if bytes.starts_with(&[0xff, 0x4f]) {
        return Ok((bytes, color));
    }
    while let Some((ty, start, end)) = box_fields(bytes) {
        if &ty == b"jp2c" {
            return Ok((&bytes[start..], color));
        }
        if &ty == b"jp2h" {
            let mut hdr = bytes
                .get(start..end)
                .ok_or_else(|| invalid("incomplete JP2 header"))?;
            while let Some((tag, a, b)) = box_fields(hdr) {
                let data = hdr
                    .get(a..b)
                    .ok_or_else(|| invalid("incomplete JP2 child box"))?;
                if &tag == b"pclr" {
                    return Err(unsupported("movie palette mapping"));
                }
                if &tag == b"colr" && color.is_none() && data.len() >= 7 && data[0] == 1 {
                    color = Some(u32be(&data[3..]));
                }
                hdr = &hdr[b..];
            }
        }
        bytes = bytes
            .get(end..)
            .ok_or_else(|| invalid("missing codestream"))?;
    }
    Err(invalid("missing JPEG 2000 SOC/SIZ"))
}
/// Complete Part 1 codestream for MXF essence, excluding a JP2 wrapper and
/// trailing JP2 metadata. Header probes may be partial; an output packet may not.
pub fn essence(mut bytes: &[u8]) -> Result<&[u8]> {
    if !bytes.starts_with(&[0xff, 0x4f]) {
        loop {
            let (tag, start, end) =
                box_fields(bytes).ok_or_else(|| invalid("missing JP2 codestream"))?;
            let payload = bytes
                .get(start..end)
                .ok_or_else(|| invalid("incomplete JP2 box"))?;
            if &tag == b"jp2c" {
                bytes = payload;
                break;
            }
            bytes = &bytes[end..];
        }
    }
    if !bytes.starts_with(&[0xff, 0x4f]) || !bytes.ends_with(&[0xff, 0xd9]) {
        return Err(invalid("incomplete JPEG 2000 codestream"));
    }
    Ok(bytes)
}
/// Complete SIZ payload from Rsiz through the final component sampling factors.
pub fn siz_payload(bytes: &[u8]) -> Result<&[u8]> {
    let (b, _) = codestream(bytes)?;
    Ok(&b[6..siz_end(b)?])
}
fn siz_end(b: &[u8]) -> Result<usize> {
    if b.len() < 42 || !b.starts_with(&[0xff, 0x4f, 0xff, 0x51]) {
        return Err(invalid("short or missing JPEG 2000 SIZ"));
    }
    let count = usize::from(u16::from_be_bytes([b[40], b[41]]));
    if !(1..=4).contains(&count) {
        return Err(unsupported("expected one through four components"));
    }
    let end = 42 + 3 * count;
    if usize::from(u16::from_be_bytes([b[4], b[5]])) != end - 4 || b.len() < end {
        return Err(invalid("bad JPEG 2000 SIZ length"));
    }
    Ok(end)
}
pub fn signal(bytes: &[u8]) -> Result<Signal> {
    let (b, color) = codestream(bytes)?;
    let end = siz_end(b)?;
    let count = (end - 42) / 3;
    let cs = &b[42..end];
    let mut depth = 0;
    let mut dx = [0u8; 4];
    let mut dy = [0u8; 4];
    for (i, c) in cs.as_chunks::<3>().0.iter().enumerate() {
        depth = depth.max((c[0] & 127) + 1);
        dx[i] = c[1];
        dy[i] = c[2];
    }
    if dx[..count].contains(&0) || dy[..count].contains(&0) || depth > 16 {
        return Err(unsupported("component sampling or precision"));
    }
    let min_x = *dx[..count].iter().min().unwrap();
    let min_y = *dy[..count].iter().min().unwrap();
    let extent = |size, origin, step: u8| {
        u32be(&b[size..])
            .checked_sub(u32be(&b[origin..]))
            .map(|v| v.div_ceil(step.into()))
            .ok_or_else(|| invalid("invalid reference grid"))
    };
    let width = extent(8, 16, min_x)?;
    let height = extent(12, 20, min_y)?;
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > 32 * 1024 * 1024 {
        return Err(invalid("invalid picture size"));
    }
    let full = |i: usize| dx[i] == min_x && dy[i] == min_y;
    let equal = (0..count).all(full);
    let mut order = [0, 1, 2, 3];
    let profile = u16::from_be_bytes([b[6], b[7]]);
    let layout = match count {
        1 => {
            if depth <= 8 {
                PixelLayout::GRAY8
            } else {
                PixelLayout::GRAY16LE
            }
        }
        2 if equal => {
            if depth <= 8 {
                PixelLayout::YA8
            } else {
                PixelLayout::YA16LE
            }
        }
        3 if matches!(profile, 3 | 4) && equal && depth == 12 => PixelLayout::XYZ12LE,
        3 | 4 if equal && color != Some(18) => match (depth <= 8, count) {
            (true, 3) => PixelLayout::RGB24,
            (true, _) => PixelLayout::RGBA8,
            (false, 3) => PixelLayout::RGB48LE,
            (false, _) => PixelLayout::RGBA64LE,
        },
        3 | 4 => {
            if count == 4 && full(0) && full(1) && !full(3) {
                order = [1, 2, 3, 0];
            }
            let [y, u, v, a] = order;
            if !full(y) || dx[u] != dx[v] || dy[u] != dy[v] || count == 4 && !full(a) {
                return Err(unsupported("asymmetric JPEG 2000 sampling"));
            }
            let sub = if full(u) {
                Subsampling::Cs444
            } else if u16::from(dx[u]) == 2 * u16::from(min_x) && dy[u] == min_y {
                Subsampling::Cs422
            } else if u16::from(dx[u]) == 2 * u16::from(min_x)
                && u16::from(dy[u]) == 2 * u16::from(min_y)
            {
                Subsampling::Cs420
            } else {
                return Err(unsupported("unsupported JPEG 2000 chroma grid"));
            };
            let depth = match depth {
                1..=8 => SampleDepth::U8,
                10 => SampleDepth::U10,
                12 => SampleDepth::U12,
                14 => SampleDepth::U14,
                16 => SampleDepth::U16,
                _ => return Err(unsupported("unsupported YUV precision")),
            };
            PixelLayout {
                subsampling: sub,
                depth,
                alpha: if count == 4 {
                    AlphaMode::Straight
                } else {
                    AlphaMode::None
                },
                ..PixelLayout::YUV420P
            }
        }
        _ => return Err(unsupported("unsupported component geometry")),
    };
    Ok(Signal {
        width,
        height,
        layout,
        order,
    })
}
pub fn refine(v: &mut VideoStreamParams, bytes: &[u8]) {
    if let Ok(s) = signal(bytes) {
        v.width = s.width;
        v.height = s.height;
        v.layout = s.layout;
    }
}
