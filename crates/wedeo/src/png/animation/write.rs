//! APNG muxing keeps a single pending packet to derive VFR delays and patches
//! the animation count at EOS. For stdout the seekable staging file is private.
use super::{Factory, SIGNATURE, chunk, chunks, invalid, io, u32be};
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use wedeo_core::*;

impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Apng,
            name: "apng",
            long_name: "Animated Portable Network Graphics",
            media_type: MediaType::Video,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let v = t.params.video().ok_or_else(|| invalid("expected video"))?;
        if !matches!(pass, PassMode::Single)
            || !matches!(v.layout, PixelLayout::RGBA8 | PixelLayout::RGBA64LE)
        {
            return Err(Error::unsupported(
                "apng",
                "requires single-pass straight RGBA8 or RGBA64LE",
            ));
        }
        super::check_dimensions(v.width, v.height)?;
        let mut ihdr = v.width.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&v.height.to_be_bytes());
        ihdr.extend_from_slice(&[v.layout.depth.bits(), 6, 0, 0, 0]);
        let mut extra = Vec::new();
        chunk(&mut extra, b"IHDR", &ihdr);
        Ok(Box::new(EncoderState {
            params: v.clone(),
            id: t.id,
            previous: None,
            extra,
            ready: None,
            drained: false,
        }))
    }
}
struct EncoderState {
    previous: Option<BorderedPlane>,
    params: VideoStreamParams,
    id: TrackId,
    extra: Vec<u8>,
    ready: Option<Packet>,
    drained: bool,
}
fn visible_row(plane: &BorderedPlane, y: usize, bytes: usize) -> Result<&[u8]> {
    plane
        .row(y)
        .and_then(|r| r.get(..bytes))
        .ok_or_else(|| invalid("short APNG reference row"))
}
/// Keep the full presentation timeline while compressing only changed pixels.
/// Invisible RGB is part of the comparison for straight-alpha rasters.
fn changed_rectangle(
    current: &BorderedPlane,
    previous: Option<&BorderedPlane>,
    width: usize,
    height: usize,
    bpp: usize,
) -> Result<(usize, usize, usize, usize)> {
    let Some(previous) = previous else {
        return Ok((0, 0, width, height));
    };
    let (mut left, mut right, mut top, mut bottom) = (width, 0, height, 0);
    for y in 0..height {
        let a = visible_row(current, y, width * bpp)?;
        let b = visible_row(previous, y, width * bpp)?;
        if a == b {
            continue;
        }
        let mut changed = a
            .chunks_exact(bpp)
            .zip(b.chunks_exact(bpp))
            .enumerate()
            .filter(|(_, (x, y))| x != y);
        if let Some((first, _)) = changed.next() {
            left = left.min(first);
            right = right.max(changed.next_back().map_or(first, |(i, _)| i) + 1);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    if bottom == 0 {
        Ok((0, 0, 1, 1))
    } else {
        Ok((left, top, right - left, bottom - top))
    }
}
impl Encoder for EncoderState {
    fn extradata(&self) -> &[u8] {
        &self.extra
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
            return Err(invalid("expected video picture"));
        };
        if self.drained
            || (f.width, f.height, f.layout)
                != (self.params.width, self.params.height, self.params.layout)
        {
            return Err(invalid("changed APNG output geometry or frame after EOS"));
        }
        let wide = f.layout == PixelLayout::RGBA64LE;
        let plane = f
            .planes()
            .and_then(|p| p.first())
            .ok_or_else(|| invalid("APNG requires CPU pixels"))?;
        let bpp = if wide { 8 } else { 4 };
        let previous = if hint.force_keyframe {
            None
        } else {
            self.previous.as_ref()
        };
        let (x, y, w, h) =
            changed_rectangle(plane, previous, f.width as usize, f.height as usize, bpp)?;
        let mut pixels = Vec::with_capacity(w * h * bpp);
        for line in y..y + h {
            let r = plane
                .row(line)
                .and_then(|r| r.get(x * bpp..(x + w) * bpp))
                .ok_or_else(|| invalid("short APNG input row"))?;
            if wide {
                for pair in r.as_chunks::<2>().0 {
                    pixels.extend_from_slice(&[pair[1], pair[0]]);
                }
            } else {
                pixels.extend_from_slice(r);
            }
        }
        let mut png = Vec::new();
        let mut enc = png::Encoder::new(&mut png, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(if wide {
            png::BitDepth::Sixteen
        } else {
            png::BitDepth::Eight
        });
        {
            let mut writer = enc.write_header().map_err(invalid)?;
            writer.write_image_data(&pixels).map_err(invalid)?;
            writer.finish().map_err(invalid)?;
        }
        let mut bytes = Vec::new();
        let mut ctl = [0; 26];
        ctl[4..8].copy_from_slice(&(w as u32).to_be_bytes());
        ctl[8..12].copy_from_slice(&(h as u32).to_be_bytes());
        ctl[12..16].copy_from_slice(&(x as u32).to_be_bytes());
        ctl[16..20].copy_from_slice(&(y as u32).to_be_bytes());
        chunk(&mut bytes, b"fcTL", &ctl);
        for c in chunks(&png[8..]) {
            let (k, b) = c?;
            if &k == b"IDAT" {
                chunk(&mut bytes, &k, b);
            }
        }
        let mut p = Packet::new(Buffer::from_slice(&bytes), self.id, f.time_base);
        p.pts = f.pts;
        p.dts = f.pts;
        p.duration = f.duration;
        if w == f.width as usize && h == f.height as usize {
            p.flags.insert(PacketFlags::KEY);
        }
        self.previous = Some(plane.clone());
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
        self.previous = None;
        self.ready = None;
        self.drained = false;
    }
}

impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "apng",
            long_name: "Animated Portable Network Graphics",
            extensions: &["apng"],
            mime_types: &["image/apng"],
            default_video: CodecId::Apng,
            default_audio: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        create_apng_muxer(sink, &[], false)
    }
}

fn delay(value: &str) -> Result<Option<(u16, u16)>> {
    let (n, d) = if let Some((n, d)) = value.split_once('/') {
        (
            n.parse::<i64>().map_err(invalid)?,
            d.parse::<i64>().map_err(invalid)?,
        )
    } else {
        let seconds = value.parse::<f64>().map_err(invalid)?;
        if !seconds.is_finite() || !(0.0..=65535.0).contains(&seconds) {
            return Err(invalid("invalid APNG final delay"));
        }
        ((seconds * 1_000_000_000.0).round() as i64, 1_000_000_000)
    };
    if n < 0 || d <= 0 || i128::from(n) > 65535 * i128::from(d) {
        return Err(invalid("invalid APNG final delay"));
    }
    let (n, d, _) = reduce(n, d, 65535);
    Ok((n > 0).then_some((n as u16, d as u16)))
}

/// Create an APNG writer with animation play count and final-frame delay options.
pub fn create_apng_muxer(
    sink: Box<dyn ByteSink>,
    options: &[(String, String)],
    ffmpeg: bool,
) -> Result<Box<dyn Muxer>> {
    let mut plays = None;
    let mut final_delay = None;
    for (k, v) in options {
        match k.as_str() {
            "plays" => plays = Some(v.parse::<u16>().map_err(invalid)?),
            "final_delay" => final_delay = delay(v)?,
            _ => {}
        }
    }
    let spool = if sink.is_seekable() {
        None
    } else {
        Some(super::spool()?)
    };
    Ok(Box::new(Mux {
        sink,
        spool,
        id: None,
        patch: 0,
        count: 0,
        seq: 0,
        plays: 1,
        copy_delays: false,
        poster: false,
        requested_plays: plays,
        final_delay,
        ffmpeg,
        previous: None,
        last_delay: (1, 15),
        screen: (0, 0),
    }))
}

struct Mux {
    sink: Box<dyn ByteSink>,
    spool: Option<File>,
    id: Option<TrackId>,
    patch: u64,
    count: u32,
    seq: u32,
    plays: u32,
    copy_delays: bool,
    poster: bool,
    requested_plays: Option<u16>,
    final_delay: Option<(u16, u16)>,
    ffmpeg: bool,
    previous: Option<Packet>,
    last_delay: (u16, u16),
    screen: (usize, usize),
}
impl Mux {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        if let Some(f) = &mut self.spool {
            f.write_all(b)
        } else {
            self.sink.write_all(b)
        }
        .map_err(io)
    }
    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        if let Some(f) = &mut self.spool {
            f.seek(pos)
        } else {
            self.sink.seek(pos)
        }
        .map_err(io)
    }
    fn actl(&mut self) -> Result<()> {
        let mut data = self.count.to_be_bytes().to_vec();
        data.extend_from_slice(&self.plays.to_be_bytes());
        let mut buf = Vec::new();
        chunk(&mut buf, b"acTL", &data);
        self.put(&buf)
    }
    fn seq(&mut self) -> Result<[u8; 4]> {
        let n = self.seq;
        self.seq = n
            .checked_add(1)
            .ok_or_else(|| invalid("too many APNG chunks"))?;
        Ok(n.to_be_bytes())
    }
    fn emit(&mut self, p: Packet, next: Option<&Packet>) -> Result<()> {
        let mut parts = chunks(p.data.data());
        let (k, b) = parts.next().ok_or_else(|| invalid("empty APNG sample"))??;
        if &k != b"fcTL" {
            return Err(invalid("expected fcTL in APNG sample"));
        }
        let c = super::Control::parse(b, self.screen.0, self.screen.1)?;
        let full_canvas = (c.x, c.y, c.w, c.h) == (0, 0, self.screen.0, self.screen.1);
        if self.count == 0
            && ((!self.poster && !full_canvas) || (u32be(b) != 0 && (!full_canvas || c.blend != 0)))
        {
            return Err(invalid("cannot start APNG copy with a dependent picture"));
        }
        let mut ctl = b.to_vec();
        ctl[..4].copy_from_slice(&self.seq()?);
        if !self.copy_delays {
            let delta = next
                .and_then(|n| {
                    let a = p.pts.get()?;
                    n.pts
                        .rescale(n.time_base, p.time_base, Rounding::NearInf)
                        .get()?
                        .checked_sub(a)
                })
                .unwrap_or(if self.ffmpeg && self.count > 0 {
                    0
                } else {
                    p.duration
                });
            if delta < 0 {
                return Err(invalid("decreasing APNG picture timestamp"));
            }
            if delta > 0 && p.time_base.is_valid() {
                let ticks = delta
                    .checked_mul(i64::from(p.time_base.num))
                    .ok_or_else(|| invalid("APNG delay overflow"))?;
                let (n, d, _) = reduce(ticks, i64::from(p.time_base.den), 65535);
                if n <= 0 || d <= 0 {
                    return Err(invalid("unrepresentable APNG delay"));
                }
                self.last_delay = (n as u16, d as u16);
            }
            if next.is_none()
                && let Some(delay) = self.final_delay
            {
                self.last_delay = delay;
            }
            ctl[20..22].copy_from_slice(&self.last_delay.0.to_be_bytes());
            ctl[22..24].copy_from_slice(&self.last_delay.1.to_be_bytes());
        }
        let mut buf = Vec::new();
        chunk(&mut buf, b"fcTL", &ctl);
        self.put(&buf)?;
        let mut pixels = false;
        for part in parts {
            let (k, b) = part?;
            buf.clear();
            if matches!(&k, b"IDAT" | b"fdAT") {
                let data = if &k == b"fdAT" {
                    b.get(4..).ok_or_else(|| invalid("short fdAT"))?
                } else {
                    b
                };
                if self.count == 0 && !self.poster {
                    chunk(&mut buf, b"IDAT", data);
                } else {
                    let n = data
                        .len()
                        .checked_add(4)
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| invalid("oversized fdAT"))?;
                    let seq = self.seq()?;
                    let mut sum = crc32fast::Hasher::new();
                    sum.update(b"fdAT");
                    sum.update(&seq);
                    sum.update(data);
                    self.put(&n.to_be_bytes())?;
                    self.put(b"fdAT")?;
                    self.put(&seq)?;
                    self.put(data)?;
                    self.put(&sum.finalize().to_be_bytes())?;
                    pixels = true;
                    continue;
                }
                pixels = true;
            } else if k[0] & 32 != 0 || &k == b"PLTE" {
                chunk(&mut buf, &k, b);
            } else {
                return Err(invalid("unexpected APNG picture chunk"));
            }
            self.put(&buf)?;
        }
        if !pixels {
            return Err(invalid("APNG sample has no image data"));
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| invalid("too many APNG pictures"))?;
        Ok(())
    }
}
impl Muxer for Mux {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(invalid("APNG needs exactly one video track"));
        };
        if t.codec_id != CodecId::Apng {
            return Err(invalid("APNG container requires the APNG codec"));
        }
        let v = t
            .params
            .video()
            .ok_or_else(|| invalid("expected APNG parameters"))?;
        let mut it = chunks(&v.extradata);
        let (k, b) = it
            .next()
            .ok_or_else(|| invalid("missing APNG extradata"))??;
        if &k != b"IHDR" || b.len() != 13 {
            return Err(invalid("missing IHDR"));
        }
        self.screen = (u32be(b) as usize, u32be(&b[4..]) as usize);
        self.id = Some(t.id);
        let mut header = SIGNATURE.to_vec();
        chunk(&mut header, &k, b);
        self.put(&header)?;
        self.patch = header.len() as u64;
        self.actl()?;
        for part in it {
            let (k, b) = part?;
            if &k == b"acTL" {
                if b.len() != 8 {
                    return Err(invalid("short acTL"));
                }
                self.copy_delays = true;
                self.plays = u32be(&b[4..]);
            } else {
                self.poster |= &k == b"IDAT";
                header.clear();
                chunk(&mut header, &k, b);
                self.put(&header)?;
            }
        }
        if !self.copy_delays {
            if let Some(plays) = self.requested_plays {
                self.plays = u32::from(plays);
            } else if !self.ffmpeg
                && let Some(s) = h.metadata.get("plays")
            {
                self.plays = s.parse().map_err(invalid)?;
            }
        }
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.id != Some(p.track_id) {
            return Err(invalid("unknown APNG track"));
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
            .ok_or_else(|| invalid("cannot publish an empty APNG"))?;
        self.emit(last, None)?;
        let mut end = Vec::new();
        chunk(&mut end, b"IEND", &[]);
        self.put(&end)?;
        self.seek(SeekFrom::Start(self.patch))?;
        self.actl()?;
        if let Some(mut f) = self.spool.take() {
            f.rewind().map_err(io)?;
            std::io::copy(&mut f, &mut self.sink).map_err(io)?;
        } else {
            self.seek(SeekFrom::End(0))?;
        }
        self.sink.flush().map_err(io)
    }
}
