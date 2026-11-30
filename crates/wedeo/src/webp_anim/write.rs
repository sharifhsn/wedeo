//! Lossless animated WebP export. Reuse original RIFF chunks for compressed copy.
use super::{Factory, MAX_PIXELS, Rectangle, Subframe, bad, io, le24, le32, signature};
use crate::animation::{Output, changed_rectangle};
use image_webp::{ColorType, WebPEncoder};
use std::io::{Seek, SeekFrom, Write};
use wedeo_core::*;

fn u24(value: usize) -> Result<[u8; 3]> {
    if value > 0xffffff {
        return Err(bad("value outside WebP 24-bit field"));
    }
    let b = (value as u32).to_le_bytes();
    Ok([b[0], b[1], b[2]])
}

impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::WebpAnim,
            name: "webp_anim",
            long_name: "Lossless animated WebP (Rust VP8L)",
            media_type: MediaType::Video,
        }
    }
    fn open_with_options(
        &self,
        t: &TrackDescriptor,
        c: CodecContext,
        p: PassMode,
        options: &[(&str, &str)],
    ) -> Result<Box<dyn Encoder>> {
        for &(k, v) in options {
            if !(k == "lossless" && matches!(v, "1" | "true")) {
                return Err(Error::unsupported(
                    "webp_anim",
                    "encoder supports lossless VP8L only",
                ));
            }
        }
        EncoderFactory::open(self, t, c, p)
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let v = t
            .params
            .video()
            .ok_or_else(|| bad("missing WebP encoder geometry"))?;
        if !matches!(pass, PassMode::Single) || v.layout != PixelLayout::RGBA8 {
            return Err(Error::unsupported(
                "webp_anim",
                "single-pass RGBA8 encoding required",
            ));
        }
        if v.width == 0
            || v.height == 0
            || v.width > 16384
            || v.height > 16384
            || u64::from(v.width) * u64::from(v.height) > MAX_PIXELS
        {
            return Err(bad("invalid VP8L encoder size"));
        }
        Ok(Box::new(EncoderState {
            animated: t.codec_id == CodecId::WebpAnim,
            w: v.width as usize,
            h: v.height as usize,
            id: t.id,
            previous: None,
            ready: None,
            drained: false,
        }))
    }
}
impl EncoderFactory for super::still::Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Webp,
            name: "webp",
            long_name: "Lossless WebP still (Rust VP8L)",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, t: &TrackDescriptor, c: CodecContext, p: PassMode) -> Result<Box<dyn Encoder>> {
        EncoderFactory::open(&Factory, t, c, p)
    }
    fn open_with_options(
        &self,
        t: &TrackDescriptor,
        c: CodecContext,
        p: PassMode,
        o: &[(&str, &str)],
    ) -> Result<Box<dyn Encoder>> {
        EncoderFactory::open_with_options(&Factory, t, c, p, o)
    }
}

struct EncoderState {
    animated: bool,
    w: usize,
    h: usize,
    id: TrackId,
    previous: Option<BorderedPlane>,
    ready: Option<Packet>,
    drained: bool,
}
impl Encoder for EncoderState {
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, hint: EncodeHint) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        let MediaUnit::Video(f) = unit else {
            return Err(bad("expected WebP video picture"));
        };
        if self.drained
            || f.layout != PixelLayout::RGBA8
            || (f.width as usize, f.height as usize) != (self.w, self.h)
        {
            return Err(bad("changed VP8L output parameters or frame after EOS"));
        }
        let plane = f
            .planes()
            .and_then(|p| p.first())
            .ok_or_else(|| bad("expected RGBA CPU plane"))?;
        let previous = if !self.animated || hint.force_keyframe {
            None
        } else {
            self.previous.as_ref()
        };
        let (left, top, width, height) = changed_rectangle(plane, previous, self.w, self.h, 4)?;
        // ANMF positions are stored in units of two pixels.
        let x = left & !1;
        let y = top & !1;
        let w = width + left - x;
        let h = height + top - y;
        let mut pixels = Vec::with_capacity(4 * w * h);
        for line in y..y + h {
            let row = plane
                .row(line)
                .and_then(|b| b.get(4 * x..4 * (x + w)))
                .ok_or_else(|| bad("short RGBA row"))?;
            pixels.extend_from_slice(row);
        }
        let mut webp = Vec::new();
        WebPEncoder::new(&mut webp)
            .encode(&pixels, w as u32, h as u32, ColorType::Rgba8)
            .map_err(bad)?;
        if webp.len() < 20 || &webp[..4] != b"RIFF" || &webp[8..16] != b"WEBPVP8L" {
            return Err(bad("unexpected VP8L encoder output"));
        }
        let payload = if self.animated {
            let mut payload = Vec::with_capacity(16 + webp.len() - 12);
            for value in [x / 2, y / 2, w - 1, h - 1, 0] {
                payload.extend_from_slice(&u24(value)?);
            }
            payload.push(2);
            payload.extend_from_slice(&webp[12..]);
            payload
        } else {
            webp
        };
        let mut p = Packet::new(Buffer::from_slice(&payload), self.id, f.time_base);
        p.pts = f.pts;
        p.dts = f.pts;
        p.duration = f.duration;
        if (w, h) == (self.w, self.h) {
            p.flags.insert(PacketFlags::KEY);
        }
        if self.animated {
            self.previous = Some(plane.clone());
        }
        self.ready = Some(p);
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(match self.ready.take() {
            Some(p) => RecvStatus::Ready(p),
            None if self.drained => RecvStatus::Eof,
            None => RecvStatus::NeedMore,
        })
    }
    fn flush(&mut self) {
        self.ready = None;
        self.previous = None;
        self.drained = false;
    }
}

impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "webp",
            long_name: "Animated WebP",
            extensions: &["webp"],
            mime_types: &["image/webp"],
            default_video: CodecId::WebpAnim,
            default_audio: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        create_webp_muxer(sink, &[])
    }
}
/// Create a WebP writer, optionally overriding the ANIM loop-count field.
pub fn create_webp_muxer(
    sink: Box<dyn ByteSink>,
    options: &[(String, String)],
) -> Result<Box<dyn Muxer>> {
    let requested = options
        .iter()
        .rev()
        .find(|(k, _)| k == "loop")
        .map(|(_, v)| v.parse::<u16>().map_err(bad))
        .transpose()?;
    Ok(Box::new(Mux {
        out: Output::new(sink)?,
        id: None,
        requested,
        plays: 1,
        bg: [0; 4],
        w: 0,
        h: 0,
        started: false,
        stills: false,
        generated_prefix: false,
        has_alpha: false,
        metadata: None,
        previous: None,
    }))
}
#[derive(PartialEq, Eq, Default)]
struct MetadataChunks {
    before: Vec<u8>,
    after: Vec<u8>,
    flags: u8,
}

/// Promote an independently coded still to a full, replacing frame. Metadata
/// in a sequence must be representable by one global RIFF header.
fn promote(wire: &[u8], w: usize, h: usize) -> Result<(MetadataChunks, Vec<u8>)> {
    let (_, actual_w, actual_h) = super::still::parts(wire)?;
    if (actual_w, actual_h) != (w, h) {
        return Err(bad("stream copy cannot change the WebP canvas size"));
    }
    let mut m = MetadataChunks::default();
    let mut frame = Vec::new();
    for v in [0, 0, w - 1, h - 1, 0] {
        frame.extend_from_slice(&u24(v)?);
    }
    frame.push(2);
    let mut at = 12;
    while at < wire.len() {
        let kind = &wire[at..at + 4];
        let size = le32(&wire[at + 4..]);
        let end = at + 8 + size + (size & 1);
        let c = &wire[at..end];
        match kind {
            b"VP8X" => {}
            b"VP8L" | b"VP8 " | b"ALPH" => frame.extend_from_slice(c),
            b"ICCP" => {
                m.flags |= 0x20;
                m.before.extend_from_slice(c);
            }
            _ => {
                m.flags |= match kind {
                    b"EXIF" => 8,
                    b"XMP " => 4,
                    _ => 0,
                };
                m.after.extend_from_slice(c);
            }
        }
        at = end;
    }
    Ok((m, frame))
}
struct Mux {
    stills: bool,
    generated_prefix: bool,
    has_alpha: bool,
    metadata: Option<MetadataChunks>,
    out: Output,
    id: Option<TrackId>,
    requested: Option<u16>,
    plays: u16,
    bg: [u8; 4],
    w: usize,
    h: usize,
    started: bool,
    previous: Option<Packet>,
}
impl Mux {
    fn prefix(&mut self, original: Option<&Buffer>) -> Result<()> {
        self.generated_prefix = original.is_none();
        let mut b = if let Some(prefix) = original {
            let b = prefix.data();
            if !signature(b) || (le24(&b[24..]) + 1, le24(&b[27..]) + 1) != (self.w, self.h) {
                return Err(bad("invalid source WebP header"));
            }
            b.to_vec()
        } else {
            let mut b = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\x12\0\0\0".to_vec();
            b.extend_from_slice(&u24(self.w - 1)?);
            b.extend_from_slice(&u24(self.h - 1)?);
            if let Some(meta) = &self.metadata {
                b[20] |= meta.flags;
                b.extend_from_slice(&meta.before);
            }
            b.extend_from_slice(b"ANIM\x06\0\0\0");
            b.extend_from_slice(&self.bg);
            b.extend_from_slice(&self.plays.to_le_bytes());
            b
        };
        if let Some(requested) = self.requested {
            let mut at = 12;
            while at < b.len() {
                let h = b.get(at..at + 8).ok_or_else(|| bad("short WebP prefix"))?;
                let n = le32(&h[4..]);
                if &h[..4] == b"ANIM" {
                    if n != 6 {
                        return Err(bad("bad ANIM size"));
                    }
                    b.get_mut(at + 12..at + 14)
                        .ok_or_else(|| bad("short ANIM control"))?
                        .copy_from_slice(&requested.to_le_bytes());
                    break;
                }
                at = at
                    .checked_add(8)
                    .and_then(|v| v.checked_add(n))
                    .and_then(|v| v.checked_add(n & 1))
                    .ok_or_else(|| bad("WebP prefix overflow"))?;
            }
        }
        self.out.write_all(&b).map_err(io)
    }
    fn emit(&mut self, p: Packet, next: Option<&Packet>) -> Result<()> {
        if self.stills && !self.started && next.is_none() {
            super::still::parts(p.data.data())?;
            self.out.write_all(p.data.data()).map_err(io)?;
            self.started = true;
            return Ok(());
        }
        let frame = if self.stills {
            let (meta, frame) = promote(p.data.data(), self.w, self.h)?;
            if self.metadata.as_ref().is_some_and(|m| *m != meta) {
                return Err(bad("conflicting WebP sequence metadata"));
            }
            self.metadata = Some(meta);
            Some(frame)
        } else {
            None
        };
        let b = frame.as_deref().unwrap_or_else(|| p.data.data());
        let r = Rectangle::parse(b, self.w, self.h)?;
        let sub = Subframe::parse(&b[16..])?;
        self.has_alpha |=
            sub.alpha.is_some() || sub.lossless && sub.data.get(4).is_some_and(|b| b & 0x10 != 0);
        let layout = p.side_data.iter().find_map(|s| match s {
            SideData::WebpRiffLayout { prefix, following } => Some((prefix, following)),
            _ => None,
        });
        if !self.started
            && next.is_none()
            && layout.is_none()
            && self.requested.is_none()
            && sub.lossless
            && (r.x, r.y, r.w, r.h) == (0, 0, self.w, self.h)
        {
            let form_size = u32::try_from(4 + b.len() - 16).map_err(bad)?;
            self.out
                .write_all(b"RIFF")
                .and_then(|_| self.out.write_all(&form_size.to_le_bytes()))
                .and_then(|_| self.out.write_all(b"WEBP"))
                .and_then(|_| self.out.write_all(&b[16..]))
                .map_err(io)?;
            self.started = true;
            return Ok(());
        }
        if !self.started {
            if !p.flags.contains(PacketFlags::KEY)
                && ((r.x, r.y, r.w, r.h) != (0, 0, self.w, self.h)
                    || r.flags & 2 == 0 && (sub.lossless || sub.alpha.is_some()))
            {
                return Err(bad("cannot copy from a dependent WebP rectangle"));
            }
            self.prefix(layout.map(|x| x.0))?;
            self.started = true;
        }
        self.out.write_all(b"ANMF").map_err(io)?;
        self.out
            .write_all(&u32::try_from(b.len()).map_err(bad)?.to_le_bytes())
            .map_err(io)?;
        if let Some((_, following)) = layout {
            self.out.write_all(b).map_err(io)?;
            self.out.write_all(following.data()).map_err(io)?;
        } else {
            let ts = |p: &Packet| {
                p.pts
                    .rescale(p.time_base, super::CLOCK, Rounding::NearInf)
                    .get()
            };
            let ms = match (next.and_then(ts), ts(&p)) {
                (Some(next), Some(current)) => next
                    .checked_sub(current)
                    .ok_or_else(|| bad("WebP delay overflow"))?,
                _ => rescale_q(p.duration, p.time_base, super::CLOCK),
            };
            let duration =
                u24(usize::try_from(ms).map_err(|_| bad("decreasing WebP timestamps"))?)?;
            self.out
                .write_all(&b[..12])
                .and_then(|_| self.out.write_all(&duration))
                .and_then(|_| self.out.write_all(&b[15..]))
                .map_err(io)?;
        }
        Ok(())
    }
}
impl Muxer for Mux {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("WebP requires one video track"));
        };
        self.stills = t.codec_id == CodecId::Webp;
        if !self.stills && t.codec_id != CodecId::WebpAnim {
            return Err(bad("WebP muxer needs ANMF packets"));
        }
        let v = t.params.video().ok_or_else(|| bad("missing canvas size"))?;
        self.w = v.width as usize;
        self.h = v.height as usize;
        if self.w == 0 || self.h == 0 || self.w as u64 * self.h as u64 > MAX_PIXELS {
            return Err(bad("invalid output canvas"));
        }
        self.id = Some(t.id);
        if let Some(s) = h.metadata.get("plays") {
            self.plays = s.parse().map_err(bad)?;
        }
        if let Some(s) = h.metadata.get("background_bgra") {
            self.bg = u32::from_str_radix(s, 16).map_err(bad)?.to_be_bytes();
        }
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if Some(p.track_id) != self.id {
            return Err(bad("unexpected WebP packet track"));
        }
        if let Some(prev) = self.previous.take() {
            self.emit(prev, Some(p))?;
        }
        self.previous = Some(p.clone());
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        let last = self
            .previous
            .take()
            .ok_or_else(|| bad("empty WebP timeline"))?;
        self.emit(last, None)?;
        if let Some(meta) = &self.metadata {
            self.out.write_all(&meta.after).map_err(io)?;
        }
        let size = self
            .out
            .stream_position()
            .map_err(io)?
            .checked_sub(8)
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| bad("WebP exceeds RIFF size"))?;
        if self.generated_prefix {
            let flags = 2
                | if self.has_alpha { 16 } else { 0 }
                | self.metadata.as_ref().map_or(0, |m| m.flags);
            self.out.seek(SeekFrom::Start(20)).map_err(io)?;
            self.out.write_all(&[flags]).map_err(io)?;
        }
        self.out.seek(SeekFrom::Start(4)).map_err(io)?;
        self.out.write_all(&size.to_le_bytes()).map_err(io)?;
        self.out.finish().map_err(io)
    }
}
