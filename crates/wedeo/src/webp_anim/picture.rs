//! Reconstruct a subframe in its native sample domain before canvas composition.
use super::{Factory, MAX_PIXELS, Rectangle, Subframe, bad, le32};
use image_webp::WebPDecoder;
use oxideav_vp8::decode_vp8_with_max_pixels;
use std::io::Cursor;
use std::sync::Arc;
use wedeo_core::*;

pub(super) fn lossy_color() -> ColorDesc {
    ColorDesc {
        range: ColorRange::Limited,
        matrix: MatrixCoefficients::Bt470bg,
        ..ColorDesc::UNSPECIFIED
    }
}

// Decode a single VP8L payload using the Rust library's still reader. The
// animation reader would apply a different canvas and alpha rounding policy.
fn lossless(payload: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    if payload.len() < 5 || payload[0] != 0x2f {
        return Err(bad("invalid VP8L header"));
    }
    let dims = le32(&payload[1..]);
    if (dims & 0x3fff) + 1 != w || ((dims >> 14) & 0x3fff) + 1 != h {
        return Err(bad("VP8L rectangle dimensions disagree"));
    }
    let pad = payload.len() & 1;
    let mut file = Vec::with_capacity(20 + payload.len() + pad);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&((12 + payload.len() + pad) as u32).to_le_bytes());
    file.extend_from_slice(b"WEBPVP8L");
    file.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    file.extend_from_slice(payload);
    // The alpha-used flag is only a hint. Request all four components.
    file[24] |= 0x10;
    if pad != 0 {
        file.push(0);
    }
    let mut decoder = WebPDecoder::new(Cursor::new(file)).map_err(bad)?;
    if decoder.dimensions() != (w as u32, h as u32)
        || decoder.is_animated()
        || decoder.output_buffer_size() != Some(w * h * 4)
    {
        return Err(bad("unexpected VP8L raster"));
    }
    let mut out = vec![0; w * h * 4];
    decoder.read_image(&mut out).map_err(bad)?;
    Ok(out)
}
fn alpha(data: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let (&control, bytes) = data.split_first().ok_or_else(|| bad("empty ALPH"))?;
    let mut samples = match control & 3 {
        0 if bytes.len() == w * h => bytes.to_vec(),
        1 => {
            let bits = ((w - 1) | ((h - 1) << 14) | (1 << 28)) as u32;
            let mut wrapped = vec![0x2f];
            wrapped.extend_from_slice(&bits.to_le_bytes());
            wrapped.extend_from_slice(bytes);
            lossless(&wrapped, w, h)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p[1])
                .collect()
        }
        _ => return Err(bad("invalid WebP alpha compression or length")),
    };
    let filter = (control >> 2) & 3;
    if filter != 0 {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let pred = match (x, y, filter) {
                    (0, 0, _) => 0,
                    (0, _, _) => samples[i - w],
                    (_, 0, _) | (_, _, 1) => samples[i - 1],
                    (_, _, 2) => samples[i - w],
                    _ => (i32::from(samples[i - 1]) + i32::from(samples[i - w])
                        - i32::from(samples[i - w - 1]))
                    .clamp(0, 255) as u8,
                };
                samples[i] = samples[i].wrapping_add(pred);
            }
        }
    }
    Ok(samples)
}

#[derive(Clone, Copy)]
struct Background {
    argb: [u8; 4],
    yuva: [u8; 4],
}
impl Background {
    fn new(bgra: &[u8]) -> Result<Self> {
        let [b, g, r, a] = match bgra {
            [] => [0; 4],
            v => v
                .try_into()
                .map_err(|_| bad("invalid WebP background color"))?,
        };
        let (red, green, blue) = (i32::from(r), i32::from(g), i32::from(b));
        let y = (263 * red + 516 * green + 100 * blue + 512 + (16 << 10)) >> 10;
        let u = ((-152 * red - 298 * green + 450 * blue + 511) >> 10) + 128;
        let v = ((450 * red - 377 * green - 73 * blue + 511) >> 10) + 128;
        Ok(Self {
            argb: [a, r, g, b],
            yuva: [y as u8, u as u8, v as u8, a],
        })
    }
}
struct SharedSamples(Arc<Vec<u8>>);
impl ExternalCpuBuffer for SharedSamples {
    fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }
}

struct Raster {
    w: usize,
    h: usize,
    layout: PixelLayout,
    planes: Vec<Arc<Vec<u8>>>,
}
impl Raster {
    fn blank(w: usize, h: usize, layout: PixelLayout, bg: Background) -> Self {
        let planes = (0..layout.plane_count())
            .map(|i| {
                let (stride, rows) = layout.plane_dims(w as u32, h as u32, i).unwrap();
                if layout == PixelLayout::ARGB8 {
                    bg.argb.repeat(w * h)
                } else {
                    vec![bg.yuva[i]; stride * rows]
                }
            })
            .map(Arc::new)
            .collect();
        Self {
            w,
            h,
            layout,
            planes,
        }
    }
    fn decode(s: &Subframe<'_>, r: Rectangle) -> Result<Self> {
        let (w, h) = (r.w, r.h);
        if s.lossless {
            let mut rgba = lossless(s.data, w, h)?;
            for pixel in rgba.as_chunks_mut::<4>().0 {
                pixel.rotate_right(1);
            }
            return Ok(Self {
                w,
                h,
                layout: PixelLayout::ARGB8,
                planes: vec![Arc::new(rgba)],
            });
        }
        if s.data.len() < 10 || s.data[0] & 1 != 0 || s.data[3..6] != [0x9d, 0x01, 0x2a] {
            return Err(bad("WebP requires a VP8 key picture"));
        }
        let dims = |i| usize::from(u16::from_le_bytes([s.data[i], s.data[i + 1]]) & 0x3fff);
        if (dims(6), dims(8)) != (w, h) {
            return Err(bad("VP8 dimensions disagree with ANMF"));
        }
        let f = decode_vp8_with_max_pixels(s.data, MAX_PIXELS).map_err(bad)?;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        if f.y.len() != w * h || f.u.len() != cw * ch || f.v.len() != cw * ch {
            return Err(bad("invalid VP8 image planes"));
        }
        let a = match s.alpha {
            Some(data) => alpha(data, w, h)?,
            None => vec![255; w * h],
        };
        Ok(Self {
            w,
            h,
            layout: PixelLayout::YUVA420P,
            planes: vec![Arc::new(f.y), Arc::new(f.u), Arc::new(f.v), Arc::new(a)],
        })
    }
    fn frame(&self, p: &Packet, color: ColorDesc, layout: PixelLayout) -> VideoFrame {
        let planes = self
            .planes
            .iter()
            .take(layout.plane_count())
            .enumerate()
            .map(|(i, b)| {
                let (w, h) = layout.plane_dims(self.w as u32, self.h as u32, i).unwrap();
                BorderedPlane::from_buffer(
                    Buffer::from_external(Box::new(SharedSamples(Arc::clone(b)))),
                    0,
                    w as isize,
                    w,
                    h,
                )
            })
            .collect();
        let mut out = VideoFrame::from_planes(self.w as u32, self.h as u32, layout, planes);
        out.pts = p.pts;
        out.pkt_dts = p.dts;
        out.time_base = p.time_base;
        out.duration = p.duration;
        out.color = color;
        out
    }
    fn to_argb(&self) -> Self {
        let mut pixels = Vec::with_capacity(self.w * self.h * 4);
        let cw = self.w.div_ceil(2);
        for y in 0..self.h {
            for x in 0..self.w {
                let i = y * self.w + x;
                let ci = (y / 2) * cw + x / 2;
                let l = (i32::from(self.planes[0][i]) - 16) * 1192;
                let u = i32::from(self.planes[1][ci]) - 128;
                let v = i32::from(self.planes[2][ci]) - 128;
                let channel = |delta: i32| ((l + delta + 512) >> 10).clamp(0, 255) as u8;
                pixels.extend_from_slice(&[
                    self.planes[3][i],
                    channel(1634 * v),
                    channel(-401 * u - 832 * v),
                    channel(2066 * u),
                ]);
            }
        }
        Self {
            w: self.w,
            h: self.h,
            layout: PixelLayout::ARGB8,
            planes: vec![Arc::new(pixels)],
        }
    }
    fn clear(&mut self, r: Rectangle, bg: Background) {
        if self.layout == PixelLayout::ARGB8 {
            let plane = Arc::make_mut(&mut self.planes[0]);
            for y in r.y..r.y + r.h {
                let start = (y * self.w + r.x) * 4;
                for px in plane[start..start + 4 * r.w].as_chunks_mut::<4>().0 {
                    *px = bg.argb;
                }
            }
        } else {
            for (i, plane) in self.planes.iter_mut().enumerate() {
                let plane = Arc::make_mut(plane);
                let sub = if i == 1 || i == 2 { 2 } else { 1 };
                let stride = self.w.div_ceil(sub);
                for y in r.y / sub..r.y / sub + r.h.div_ceil(sub) {
                    let at = y * stride + r.x / sub;
                    plane[at..at + r.w.div_ceil(sub)].fill(bg.yuva[i]);
                }
            }
        }
    }
    fn draw(&mut self, r: Rectangle, src: &Raster, replace: bool) {
        if self.layout == PixelLayout::ARGB8 {
            let output = Arc::make_mut(&mut self.planes[0]);
            for y in 0..r.h {
                let at = ((r.y + y) * self.w + r.x) * 4;
                let dst = &mut output[at..at + r.w * 4];
                let line = &src.planes[0][y * r.w * 4..(y + 1) * r.w * 4];
                if replace {
                    dst.copy_from_slice(line);
                    continue;
                }
                for (d, s) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<4>().0)
                {
                    match s[0] {
                        0 => {}
                        255 => *d = *s,
                        fa => {
                            let mix = Blend::new(fa, d[0]);
                            for i in 1..4 {
                                d[i] = mix.sample(s[i], d[i]);
                            }
                            d[0] = mix.alpha;
                        }
                    }
                }
            }
            return;
        }
        let [y_plane, u_plane, v_plane, alpha_plane] = self.planes.as_mut_slice() else {
            unreachable!("four-plane YUVA canvas")
        };
        let y_plane = Arc::make_mut(y_plane);
        let mut chroma = [Arc::make_mut(u_plane), Arc::make_mut(v_plane)];
        let alpha_plane = Arc::make_mut(alpha_plane);
        // Chroma uses the ceiling mean alpha in its 2x2 tile, including
        // single-row/column edges. Read destination alpha before overwriting it.
        for cy in 0..r.h.div_ceil(2) {
            for cx in 0..r.w.div_ceil(2) {
                let si = cy * r.w.div_ceil(2) + cx;
                let di = (r.y / 2 + cy) * self.w.div_ceil(2) + r.x / 2 + cx;
                let mut fg = 0;
                let mut bg = 0;
                let mut count = 0;
                if !replace {
                    for y in cy * 2..(cy * 2 + 2).min(r.h) {
                        for x in cx * 2..(cx * 2 + 2).min(r.w) {
                            fg += u32::from(src.planes[3][y * r.w + x]);
                            bg += u32::from(alpha_plane[(r.y + y) * self.w + r.x + x]);
                            count += 1;
                        }
                    }
                }
                for (i, plane) in chroma.iter_mut().enumerate() {
                    let d = &mut plane[di];
                    let s = src.planes[i + 1][si];
                    if replace || fg == 255 * count {
                        *d = s;
                    } else if fg != 0 {
                        *d = Blend::new(fg.div_ceil(count) as u8, bg.div_ceil(count) as u8)
                            .sample(s, *d);
                    }
                }
            }
        }
        for y in 0..r.h {
            for x in 0..r.w {
                let si = y * r.w + x;
                let di = (r.y + y) * self.w + r.x + x;
                let fa = src.planes[3][si];
                if replace || fa == 255 {
                    y_plane[di] = src.planes[0][si];
                    alpha_plane[di] = fa;
                } else if fa != 0 {
                    let mix = Blend::new(fa, alpha_plane[di]);
                    y_plane[di] = mix.sample(src.planes[0][si], y_plane[di]);
                    alpha_plane[di] = mix.alpha;
                }
            }
        }
    }
}
struct Blend {
    fg: u32,
    bg: u32,
    alpha: u8,
    scale: u32,
}
impl Blend {
    fn new(fg: u8, bg: u8) -> Self {
        let fg = u32::from(fg);
        let bg = (u32::from(bg) * (256 - fg)) >> 8;
        let a = fg + bg;
        Self {
            fg,
            bg,
            alpha: a as u8,
            scale: (1 << 24) / a,
        }
    }
    fn sample(&self, f: u8, b: u8) -> u8 {
        (((u32::from(f) * self.fg + u32::from(b) * self.bg) * self.scale) >> 24) as u8
    }
}

pub(super) fn still_frame(
    sub: &Subframe<'_>,
    w: usize,
    h: usize,
    p: &Packet,
) -> Result<VideoFrame> {
    let r = Rectangle {
        x: 0,
        y: 0,
        w,
        h,
        delay: 0,
        flags: 2,
    };
    let decoded = Raster::decode(sub, r)?;
    let layout = if !sub.lossless && sub.alpha.is_none() {
        PixelLayout::YUV420P
    } else {
        decoded.layout
    };
    let mut f = decoded.frame(
        p,
        if sub.lossless {
            ColorDesc::UNSPECIFIED
        } else {
            lossy_color()
        },
        layout,
    );
    f.picture_type = PictureType::I;
    f.flags.insert(FrameFlags::KEY);
    Ok(f)
}

struct Pictures {
    bg: Background,
    w: usize,
    h: usize,
    canvas: Option<Raster>,
    previous: Option<Rectangle>,
    color: ColorDesc,
    ready: Option<VideoFrame>,
    drained: bool,
    health: StreamHealth,
}
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::WebpAnim,
            name: "webp_anim",
            long_name: "Animated WebP (Rust VP8 and VP8L)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = t
            .params
            .video()
            .ok_or_else(|| bad("missing WebP video parameters"))?;
        if v.width == 0 || v.height == 0 || u64::from(v.width) * u64::from(v.height) > MAX_PIXELS {
            return Err(bad("invalid WebP canvas"));
        }
        Ok(Box::new(Pictures {
            bg: Background::new(&v.extradata)?,
            w: v.width as usize,
            h: v.height as usize,
            canvas: None,
            previous: None,
            color: ColorDesc::UNSPECIFIED,
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
impl Pictures {
    fn render(&mut self, p: &Packet) -> Result<VideoFrame> {
        let b = p.data.data();
        let r = Rectangle::parse(b, self.w, self.h)?;
        let s = Subframe::parse(&b[16..])?;
        let tile = Raster::decode(&s, r)?;
        let key = p.flags.contains(PacketFlags::KEY);
        let replace = r.flags & 2 != 0 || !s.lossless && s.alpha.is_none();
        let full = (r.x, r.y, r.w, r.h) == (0, 0, self.w, self.h);
        if full && replace && (key || r.flags & 2 != 0) {
            self.canvas = Some(tile);
        } else {
            if key || r.flags & 2 != 0 && (r.x, r.y, r.w, r.h) == (0, 0, self.w, self.h) {
                self.canvas = None;
            }
            let canvas = if let Some(c) = self.canvas.as_mut() {
                if c.layout != PixelLayout::ARGB8 && tile.layout == PixelLayout::ARGB8 {
                    *c = c.to_argb();
                }
                if let Some(prev) = self.previous.filter(|v| v.flags & 1 != 0) {
                    c.clear(prev, self.bg);
                }
                c
            } else {
                self.canvas
                    .insert(Raster::blank(self.w, self.h, tile.layout, self.bg))
            };
            if canvas.layout == PixelLayout::ARGB8 && tile.layout != canvas.layout {
                canvas.draw(r, &tile.to_argb(), replace);
            } else {
                canvas.draw(r, &tile, replace);
            }
        }
        let canvas = self.canvas.as_ref().expect("rendered WebP canvas");
        self.previous = Some(r);
        if !s.lossless {
            self.color = lossy_color();
        }
        let mut out = canvas.frame(p, self.color, canvas.layout);
        out.picture_type = if key {
            out.flags.insert(FrameFlags::KEY);
            PictureType::I
        } else {
            PictureType::P
        };
        Ok(out)
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        if let Some(p) = p {
            if self.drained {
                return Err(bad("WebP packet after EOS"));
            }
            self.ready = Some(self.render(p)?);
        } else {
            self.drained = true;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(f) = self.ready.take() {
            RecvStatus::Ready(MediaUnit::Video(f))
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.ready = None;
        self.canvas = None;
        self.previous = None;
        self.color = ColorDesc::UNSPECIFIED;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
