//! Local image2 numbered file input. Each compressed file is one key packet.
use std::{fs::File, io::Read, path::Path};
use wedeo::core::*;

mod clock {
    // Keep production Cargo independent of the verifier toolchain. Verus
    // expands the same definitions with their contracts and proof hints.
    macro_rules! contract {
        ($vis:vis fn $name:ident($($args:tt)*) -> ($r:ident: $ret:ty)
         [$($spec:tt)*] [$($proof:tt)*] $body:block) => {
            $vis fn $name($($args)*) -> $ret $body
        }
    }
    include!("image_sequence/clock.rs");
}

pub(crate) struct SeekTrim {
    base: Rational,
    start: i64,
    end: i64,
}

impl SeekTrim {
    pub(crate) fn new(range: wedeo::graph::ClipRange, base: Rational) -> Option<Self> {
        if base.num <= 0 || base.den <= 0 || range.time_base != TIME_BASE_Q {
            return None;
        }
        let ticks = |t: Timestamp| {
            Some(clock::tick(
                u64::try_from(t.get()?).ok()?,
                base.den as u32,
                base.num as u32,
                true,
            ))
        };
        Some(Self {
            base,
            start: ticks(range.start)?,
            end: ticks(range.end)?,
        })
    }
}

impl wedeo::graph::VideoFilter for SeekTrim {
    fn process(&mut self, mut frame: VideoFrame, _: &BufferPool) -> Result<Option<VideoFrame>> {
        if frame.time_base != self.base {
            return Err(invalid("numbered picture changed its source clock"));
        }
        let Some(pts) = frame
            .pts
            .get()
            .and_then(|pts| clock::rebase(pts, self.start, self.end))
        else {
            return Ok(None);
        };
        frame.pts = Timestamp::new(pts);
        frame.pkt_dts = frame
            .pkt_dts
            .checked_sub(self.start)
            .unwrap_or(frame.pkt_dts);
        Ok(Some(frame))
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::invalid_argument("image2", reason)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Options {
    start: Option<i32>,
    range: Option<u32>,
    literal: Option<bool>,
}

impl Options {
    pub(crate) fn configured(&self) -> bool {
        self.start.is_some() || self.range.is_some() || self.literal.is_some()
    }
    pub(crate) fn set(&mut self, name: &str, value: &str) -> Result<()> {
        match name {
            "-pattern_type" => {
                self.literal = Some(match value {
                    "none" | "3" => true,
                    "sequence" | "2" => false,
                    _ => return Err(invalid("supported image patterns are none and sequence")),
                })
            }
            "-start_number" => {
                self.start = Some(value.parse().map_err(|_| invalid("invalid start number"))?)
            }
            "-start_number_range" => {
                let range = value.parse().map_err(|_| invalid("invalid search range"))?;
                if !(1..=65536).contains(&range) {
                    return Err(invalid("search range must be 1..65536"));
                }
                self.range = Some(range);
            }
            _ => return Err(invalid("invalid numbered input option")),
        }
        Ok(())
    }
    pub(crate) fn input(
        self,
        format: Option<&str>,
        path: &str,
        rate: Option<&str>,
    ) -> Result<Option<super::RawInput>> {
        let file = Path::new(path);
        let ext = file.extension().and_then(|s| s.to_str()).unwrap_or("");
        let jpeg = ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg");
        let supported = jpeg || ext.eq_ignore_ascii_case("png");
        let literal_file = file.is_file();
        // Preserve the automatic PNG/APNG dispatcher for existing plain PNG
        // inputs. An explicit image2 request selects its still-picture clock.
        if supported
            && matches!(format, None | Some("image2"))
            && (jpeg
                || format.is_some()
                || self.configured()
                || path.contains('%') && !literal_file)
        {
            let pattern =
                if self.literal == Some(true) || literal_file && self.literal != Some(false) {
                    Pattern::Single(path.to_owned())
                } else {
                    Pattern::parse(path)?
                };
            return Ok(Some(super::RawInput::Numbered(
                pattern,
                self,
                super::RawInput::picture_rate(rate)?,
            )));
        }
        if self.start.is_some() || self.range.is_some() || self.literal.is_some() {
            return Err(invalid(
                "numbered input options require a numbered PNG or JPEG pattern",
            ));
        }
        Ok(None)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Pattern {
    Single(String),
    Number {
        prefix: String,
        suffix: String,
        width: usize,
    },
}
impl Pattern {
    fn parse(path: &str) -> Result<Self> {
        let mut literal = String::new();
        let mut field = None;
        let mut chars = path.chars().peekable();
        while let Some(c) = chars.next() {
            if c != '%' {
                literal.push(c);
                continue;
            }
            if chars.next_if_eq(&'%').is_some() {
                literal.push('%');
                continue;
            }
            let mut width = 0usize;
            while let Some(c) = chars.next_if(char::is_ascii_digit) {
                width = width * 10 + (c as usize - '0' as usize);
                if width > 4096 {
                    return Err(invalid("filename field exceeds path limit"));
                }
            }
            if chars.next() != Some('d') || field.is_some() {
                return Err(invalid("expected one decimal filename field"));
            }
            field = Some((std::mem::take(&mut literal), width));
        }
        let (prefix, width) = field.ok_or_else(|| invalid("missing decimal filename field"))?;
        Ok(Self::Number {
            prefix,
            suffix: literal,
            width,
        })
    }
    fn file(&self, index: i64) -> String {
        match self {
            Self::Single(path) => path.clone(),
            Self::Number {
                prefix,
                suffix,
                width,
            } => {
                let width = width + usize::from(index < 0);
                format!("{prefix}{index:0width$}{suffix}")
            }
        }
    }
    fn exists(&self, index: i64) -> bool {
        (index == 0 || !matches!(self, Self::Single(_))) && Path::new(&self.file(index)).is_file()
    }
}

fn read_image(path: &str) -> Result<Buffer> {
    let io = |e| Error::io("image2", &e);
    if !std::fs::metadata(path).map_err(io)?.is_file() {
        return Err(invalid("image sequence member must be a regular file"));
    }
    let mut file = File::open(path).map_err(io)?;
    let stat = file.metadata().map_err(io)?;
    if !stat.is_file() || !(1..=256 * 1024 * 1024).contains(&stat.len()) {
        return Err(invalid(
            "expected a nonempty regular image file up to 256 MiB",
        ));
    }
    let mut buffer = Buffer::new(stat.len() as usize);
    file.read_exact(buffer.try_data_mut().expect("new buffer"))
        .map_err(io)?;
    if file.read(&mut [0u8; 1]).map_err(io)? != 0 {
        return Err(invalid("image size changed during read"));
    }
    Ok(buffer)
}

pub(super) fn open(
    reg: &Registry,
    pattern: &Pattern,
    opts: &Options,
    fps: Rational,
    policy: ErrorPolicy,
) -> Result<Box<dyn Demuxer>> {
    let start = if matches!(pattern, Pattern::Single(_)) {
        0
    } else {
        i64::from(opts.start.unwrap_or(0))
    };
    let end = (start + i64::from(opts.range.unwrap_or(5))).min(i64::from(i32::MAX) + 1);
    let first = (start..end)
        .find(|&i| pattern.exists(i))
        .ok_or_else(|| invalid("no image found in the start-number range"))?;
    // FFmpeg probes successive powers of two, then restarts from the last hit.
    // A file missing inside the declared run is an error when it is read.
    let mut last = first;
    loop {
        let mut step = 1i64;
        while last + step <= i64::from(i32::MAX) && pattern.exists(last + step) {
            step *= 2;
        }
        if step == 1 {
            break;
        }
        last += step / 2;
    }
    let path = pattern.file(first);
    let is_png = Path::new(&path)
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("png"));
    let (codec, mut video, first_packet) = if is_png {
        let mut demux = reg
            .find_demuxer_by_name("png")
            .ok_or_else(|| invalid("PNG decoder unavailable"))?
            .open(Box::new(FileSource::open(&path)?), policy)?;
        if demux.header().format_name != "png" {
            return Err(invalid("numbered input requires single-picture PNGs"));
        }
        let video = demux.header().tracks[0]
            .params
            .video()
            .ok_or_else(|| invalid("missing PNG video parameters"))?
            .clone();
        let RecvStatus::Ready(packet) = demux.read_packet()? else {
            return Err(invalid("missing first PNG picture"));
        };
        (CodecId::Png, video, packet.data)
    } else {
        let bytes = read_image(&path)?;
        let video = wedeo::syntax::mjpeg::parameters(bytes.data())
            .ok_or_else(|| invalid("unsupported JPEG header"))?;
        (CodecId::Mjpeg, video, bytes)
    };
    video.avg_frame_rate = fps;
    let tb = fps.invert();
    let mut track = TrackDescriptor::new(TrackId(0), codec, tb, StreamParams::Video(video));
    track.duration = last - first + 1;
    track.start_time = Timestamp::new(0);
    let mut header = ContainerHeader::new("image2");
    header.start_time = track.start_time;
    header.duration = Some(rescale_q(track.duration, tb, TIME_BASE_Q));
    header.tracks.push(track);
    Ok(Box::new(Sequence {
        pattern: pattern.clone(),
        first,
        last,
        next: first,
        first_packet: Some(first_packet),
        header,
        health: StreamHealth::new(),
    }))
}
struct Sequence {
    pattern: Pattern,
    first: i64,
    last: i64,
    next: i64,
    first_packet: Option<Buffer>,
    header: ContainerHeader,
    health: StreamHealth,
}
impl Demuxer for Sequence {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if self.next > self.last {
            return Ok(RecvStatus::Eof);
        }
        let bytes = if self.next == self.first
            && let Some(first) = self.first_packet.take()
        {
            first
        } else {
            read_image(&self.pattern.file(self.next))?
        };
        let mut packet = Packet::new(bytes, TrackId(0), self.header.tracks[0].time_base);
        packet.pts = Timestamp::new(self.next - self.first);
        packet.dts = packet.pts;
        packet.duration = 1;
        packet.flags = PacketFlags::KEY;
        self.next += 1;
        Ok(RecvStatus::Ready(packet))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        let t = target
            .timestamp
            .get()
            .ok_or_else(|| invalid("missing seek time"))?;
        let base = self.header.tracks[0].time_base;
        let tick = if target.time_base == TIME_BASE_Q
            && target.backward
            && t >= 0
            && base.num > 0
            && base.den > 0
        {
            clock::tick(t as u64, base.den as u32, base.num as u32, false)
        } else {
            rescale_q_rnd(
                t,
                target.time_base,
                self.header.tracks[0].time_base,
                if target.backward {
                    Rounding::Down
                } else {
                    Rounding::Up
                },
                false,
            )
        };
        self.next = self.first + tick.clamp(0, self.last - self.first + 1);
        Ok(())
    }
    fn indexed_decode_seek(&self) -> bool {
        true
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        self.seek(SeekTarget {
            track: None,
            timestamp: Timestamp::new(movie_us),
            time_base: TIME_BASE_Q,
            backward: true,
        })?;
        Ok(true)
    }
}
