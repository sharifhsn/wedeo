//! Simple FFmpeg audio filterchains on the native streaming graph. Options
//! are consumed explicitly so an unknown transformation cannot silently pass PCM.
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use wedeo::audio_ops::AudioContract;
use wedeo::core::{
    AudioBlock, AudioStreamParams, BufferPool, Error, Rational, Result, SampleFormat, Timestamp,
};
use wedeo::graph::{
    AudioFilter, ClipRange, FadeFilter, FadeKind, GraphBuilder, NodeId, TrimFilter,
    filter::on_sample_clock,
};

fn invalid(msg: impl Into<String>) -> Error {
    Error::invalid_argument("audio filter", msg.into())
}
pub(crate) fn expression(opts: &[(String, String)], stream: usize) -> Option<&str> {
    opts.iter()
        .rev()
        .find(|(k, _)| {
            matches!(k.as_str(), "af" | "filter:a")
                || k.strip_prefix("filter:a:")
                    .and_then(|s| s.parse::<usize>().ok())
                    == Some(stream)
        })
        .map(|(_, v)| v.as_str())
}
pub(crate) fn samples(text: &str, rate: u32) -> Result<i64> {
    let (s, scale) = if let Some(s) = text.strip_suffix("ms") {
        (s, 0.001)
    } else if let Some(s) = text.strip_suffix("us") {
        (s, 0.000001)
    } else {
        (text.strip_suffix('s').unwrap_or(text), 1.)
    };
    let seconds = crate::ops::parse_timestamp_sec(s)? * scale;
    let n = (seconds * 1_000_000.).round() * f64::from(rate) / 1_000_000.;
    if !n.is_finite() || n.abs() >= i64::MAX as f64 {
        return Err(invalid("time outside sample range"));
    }
    Ok(n.round() as i64)
}
fn integer(s: &str) -> Result<i64> {
    s.parse::<i64>()
        .map_err(|_| invalid(format!("invalid sample count {s}")))
}
pub(crate) fn options<'a>(
    s: &'a str,
    positional: &[&'a str],
    allowed: &[&str],
) -> Result<BTreeMap<&'a str, &'a str>> {
    let mut map = BTreeMap::new();
    if s.is_empty() {
        return Ok(map);
    }
    let mut pos = positional.iter();
    for field in s.split(':') {
        let (name, value) = if let Some(pair) = field.split_once('=') {
            pair
        } else {
            (
                *pos.next()
                    .ok_or_else(|| invalid("unexpected positional filter option"))?,
                field,
            )
        };
        if !allowed.contains(&name) {
            return Err(invalid(format!("unsupported filter option {name}")));
        }
        map.insert(name, value);
    }
    Ok(map)
}
struct Gain(f64, Arc<BufferPool>);
impl AudioFilter for Gain {
    fn process(&mut self, mut b: AudioBlock, _pool: &BufferPool) -> Result<Option<AudioBlock>> {
        if self.0 == 1. {
            return Ok(Some(b));
        }
        for plane in &mut b.planes {
            let mut dest = self.1.acquire_reused(plane.len());
            let out = dest
                .try_data_mut()
                .ok_or_else(|| invalid("unwritable gain buffer"))?;
            match b.format.packed() {
                SampleFormat::F32 => {
                    let gain = self.0 as f32;
                    for (x, y) in plane
                        .data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<4>().0)
                    {
                        *y = (f32::from_ne_bytes(*x) * gain).to_ne_bytes();
                    }
                }
                SampleFormat::F64 => {
                    for (x, y) in plane
                        .data()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<8>().0)
                    {
                        *y = (f64::from_ne_bytes(*x) * self.0).to_ne_bytes();
                    }
                }
                SampleFormat::U8 | SampleFormat::S16 | SampleFormat::S32 => {
                    let width = b.format.bytes_per_sample();
                    let scale = ((self.0 * 256. + 0.5) as i32).max(0);
                    for (input, dest) in plane
                        .data()
                        .chunks_exact(width)
                        .zip(out.chunks_exact_mut(width))
                    {
                        let value = match width {
                            1 => i64::from(input[0]) - 128,
                            2 => i64::from(i16::from_ne_bytes(input.try_into().unwrap())),
                            _ => i64::from(i32::from_ne_bytes(input.try_into().unwrap())),
                        };
                        // FFmpeg's x86-64 S32 kernel uses binary64 and
                        // cvtpd2dq (ties to even). Its integer C path adds 128.
                        let scaled = if width == 4 && cfg!(target_arch = "x86_64") {
                            (value as f64 * (f64::from(scale) / 256.)).round_ties_even() as i64
                        } else {
                            (value * i64::from(scale) + 128) >> 8
                        };
                        match width {
                            1 => dest[0] = (scaled + 128).clamp(0, 255) as u8,
                            2 => dest.copy_from_slice(
                                &(scaled.clamp(-32768, 32767) as i16).to_ne_bytes(),
                            ),
                            _ => dest.copy_from_slice(
                                &(scaled.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
                                    .to_ne_bytes(),
                            ),
                        }
                    }
                }
                _ => return Err(invalid("unsupported PCM precision for volume")),
            }
            *plane = dest;
        }
        Ok(Some(b))
    }
}
#[derive(Default)]
struct Trim {
    start: Option<i64>,
    end: Option<i64>,
    duration: Option<i64>,
    start_sample: Option<i64>,
    end_sample: Option<i64>,
    received: i64,
    first: Option<i64>,
}
impl AudioFilter for Trim {
    fn process(&mut self, b: AudioBlock, pool: &BufferPool) -> Result<Option<AudioBlock>> {
        let pos = b.pts.raw();
        let sample = self.received;
        let length = i64::from(b.nb_samples);
        self.received = self.received.saturating_add(length);
        let begin = self
            .start
            .map(|s| s.saturating_sub(pos))
            .into_iter()
            .chain(self.start_sample.map(|s| s.saturating_sub(sample)))
            .min()
            .unwrap_or(0)
            .clamp(0, length);
        if begin == length {
            return Ok(None);
        }
        let first = *self.first.get_or_insert(pos.saturating_add(begin));
        let stop = self
            .end
            .map(|n| n.saturating_sub(pos))
            .into_iter()
            .chain(self.end_sample.map(|n| n.saturating_sub(sample)))
            .chain(
                self.duration
                    .map(|n| first.saturating_add(n).saturating_sub(pos)),
            )
            .max()
            .unwrap_or(length)
            .clamp(0, length);
        if stop <= begin {
            return Ok(None);
        }
        if begin == 0 && stop == length {
            return Ok(Some(b));
        }
        let range = ClipRange::from_ticks(
            pos.saturating_add(begin),
            pos.saturating_add(stop),
            b.time_base,
        );
        AudioFilter::process(&mut TrimFilter::new(range, false), b, pool)
    }
}
struct Silence {
    pool: Arc<BufferPool>,
    contract: AudioContract,
    count: i64,
    next_pts: i64,
    output_end: Option<i64>,
}
impl Silence {
    fn new(c: &AudioContract, pool: &Arc<BufferPool>, output_end: Option<i64>) -> Self {
        Self {
            contract: c.clone(),
            pool: Arc::clone(pool),
            count: 0,
            next_pts: 0,
            output_end,
        }
    }
    fn remaining_to_end(&self) -> i64 {
        self.output_end
            .map_or(i64::MAX, |end| end.saturating_sub(self.next_pts).max(0))
    }
    fn observe(&mut self, b: &AudioBlock) {
        self.count = self.count.saturating_add(i64::from(b.nb_samples));
        self.next_pts = b.pts.raw().saturating_add(i64::from(b.nb_samples));
    }
    fn block(&mut self, count: u32) -> Result<AudioBlock> {
        let c = &self.contract;
        let size = (count as usize)
            .checked_mul(c.channel_layout.nb_channels as usize)
            .and_then(|n| n.checked_mul(c.format.bytes_per_sample()))
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| invalid("audio packet too large"))?;
        let mut plane = self.pool.acquire_reused(size);
        plane
            .try_data_mut()
            .ok_or_else(|| invalid("unwritable silence buffer"))?
            .fill(if c.format == SampleFormat::U8 { 128 } else { 0 });
        let mut b = AudioBlock::new(
            vec![plane],
            count,
            c.format,
            c.sample_rate,
            c.channel_layout.clone(),
        );
        b.pts = Timestamp::new(self.next_pts);
        b.duration = i64::from(count);
        self.observe(&b);
        Ok(b)
    }
}
struct Pad {
    clock: Silence,
    additional: Option<i64>,
    minimum: i64,
    packet: u32,
}
impl AudioFilter for Pad {
    fn process(&mut self, b: AudioBlock, _: &BufferPool) -> Result<Option<AudioBlock>> {
        self.clock.observe(&b);
        Ok(Some(b))
    }
    fn flush(&mut self, _pool: &BufferPool) -> Result<Option<AudioBlock>> {
        if let Some(extra) = self.additional.take() {
            self.minimum = self.clock.count.saturating_add(extra);
        }
        let n = self
            .minimum
            .saturating_sub(self.clock.count)
            .clamp(0, i64::from(self.packet))
            .min(self.clock.remaining_to_end()) as u32;
        if n == 0 {
            Ok(None)
        } else {
            self.clock.block(n).map(Some)
        }
    }
}
struct Delay {
    clock: Silence,
    delays: Vec<i64>,
    lines: Vec<VecDeque<u8>>,
    remaining: i64,
    common: Option<VecDeque<u8>>,
}
impl Delay {
    fn shift(&mut self, mut b: AudioBlock, from: i64, input: bool) -> Result<AudioBlock> {
        let width = b.format.bytes_per_sample();
        let channels = self.delays.len();
        let size = b.nb_samples as usize * channels * width;
        let src = b
            .planes
            .first()
            .and_then(|p| p.data().get(..size))
            .ok_or_else(|| invalid("short delay input"))?;
        let mut plane = self.clock.pool.acquire_reused(size);
        let bytes = plane
            .try_data_mut()
            .ok_or_else(|| invalid("unwritable delay output"))?;
        let quiet = if b.format == SampleFormat::U8 { 128 } else { 0 };
        if let Some(line) = &mut self.common {
            let stride = width * channels;
            if input {
                line.extend(src.iter().copied());
            }
            let lead = (self.delays[0] - from).clamp(0, i64::from(b.nb_samples)) as usize * stride;
            bytes[..lead].fill(quiet);
            let available = (size - lead).min(line.len());
            let (first, second) = line.as_slices();
            let n = first.len().min(available);
            bytes[lead..lead + n].copy_from_slice(&first[..n]);
            bytes[lead + n..lead + available].copy_from_slice(&second[..available - n]);
            bytes[lead + available..].fill(quiet);
            line.drain(..available);
            b.planes[0] = plane;
            return Ok(b);
        }
        for (n, (frame, out)) in src
            .chunks_exact(channels * width)
            .zip(bytes.chunks_exact_mut(channels * width))
            .enumerate()
        {
            for (ch, (value, dest)) in frame
                .chunks_exact(width)
                .zip(out.chunks_exact_mut(width))
                .enumerate()
            {
                let line = &mut self.lines[ch];
                let delay = self.delays[ch];
                if delay == 0 {
                    dest.copy_from_slice(value);
                    continue;
                }
                if input {
                    line.extend(value);
                }
                if from.saturating_add(n as i64) >= delay && line.len() >= width {
                    for v in dest {
                        *v = line.pop_front().unwrap();
                    }
                } else {
                    dest.fill(quiet);
                }
            }
        }
        b.planes[0] = plane;
        Ok(b)
    }
}
impl AudioFilter for Delay {
    fn process(&mut self, b: AudioBlock, _pool: &BufferPool) -> Result<Option<AudioBlock>> {
        let from = self.clock.count;
        self.clock.observe(&b);
        self.shift(b, from, true).map(Some)
    }
    fn flush(&mut self, _pool: &BufferPool) -> Result<Option<AudioBlock>> {
        let n = self.remaining.min(2048).min(self.clock.remaining_to_end()) as u32;
        if n == 0 {
            return Ok(None);
        }
        let from = self.clock.count;
        self.remaining -= i64::from(n);
        let b = self.clock.block(n)?;
        self.shift(b, from, false).map(Some)
    }
}
/// Filters which preserve a decoder's declared PCM resolution.
pub(crate) fn preserves_sample_bits(text: &str) -> bool {
    text.split(',').all(|stage| {
        matches!(
            stage.trim().split('=').next(),
            Some("" | "anull" | "atrim" | "asetpts")
        )
    })
}

pub(crate) fn attach(
    builder: &mut GraphBuilder,
    mut node: NodeId,
    source: &AudioStreamParams,
    outputs: &[AudioContract],
    text: &str,
    limit: Option<f64>,
    pool: &Arc<BufferPool>,
) -> Result<(NodeId, AudioContract)> {
    let mut c = AudioContract::new(
        source.format,
        source.sample_rate,
        source.channel_layout.clone(),
    );
    let source_bits = source.bits_per_coded_sample;
    let mut stages = text.split(',').peekable();
    while let Some(stage) = stages.next() {
        let rate = c.sample_rate;
        let tb = Rational::new(1, rate as i32);
        let end = if stages.peek().is_none() {
            limit.map(|s| (s * f64::from(rate)).round() as i64)
        } else {
            None
        };
        let (name, args) = stage.trim().split_once('=').unwrap_or((stage.trim(), ""));
        let next = match name {
            "anull" if args.is_empty() => continue,
            "asetpts" if args == "PTS" => continue,
            "asetpts" if args == "PTS-STARTPTS" => builder.add_audio_filter(
                "asetpts",
                c.clone(),
                wedeo::graph::SetPtsFilter::new(wedeo::graph::SetPtsMode::ZeroStart),
            )?,
            "volume" => {
                let p = options(
                    args,
                    &["volume", "precision"],
                    &["volume", "precision", "eval"],
                )?;
                if p.get("eval").is_some_and(|v| *v != "once") {
                    return Err(invalid("time-varying volume expressions are unsupported"));
                }
                let v = p.get("volume").copied().unwrap_or("1");
                let gain = if let Some(db) = v.strip_suffix("dB") {
                    10f64.powf(
                        db.parse::<f64>()
                            .map_err(|_| invalid("invalid volume in dB"))?
                            / 20.,
                    )
                } else {
                    v.parse::<f64>()
                        .map_err(|_| invalid("expected a constant volume"))?
                };
                if !gain.is_finite() {
                    return Err(invalid("volume must be finite"));
                }
                let previous = c.format.packed();
                c.format = match p.get("precision").copied().unwrap_or("float") {
                    "fixed" | "0" => match c.format.packed() {
                        SampleFormat::U8 => SampleFormat::U8,
                        SampleFormat::S16 => SampleFormat::S16,
                        SampleFormat::S32 if (1..=16).contains(&source_bits) => SampleFormat::S16,
                        SampleFormat::F32 | SampleFormat::F64 => outputs
                            .iter()
                            .map(|o| o.format.packed())
                            .find(|f| {
                                matches!(
                                    f,
                                    SampleFormat::U8 | SampleFormat::S16 | SampleFormat::S32
                                )
                            })
                            .unwrap_or(SampleFormat::S32),
                        _ => SampleFormat::S32,
                    },
                    "float" | "1" => SampleFormat::F32,
                    "double" | "2" => SampleFormat::F64,
                    _ => return Err(invalid("unsupported volume precision")),
                };
                if previous != c.format
                    && stages.peek().is_none()
                    && let Some(out) = outputs.iter().find(|out| {
                        out.format.packed() == c.format && out.channel_layout == c.channel_layout
                    })
                {
                    c.sample_rate = out.sample_rate;
                }
                builder.add_audio_filter("volume", c.clone(), Gain(gain, Arc::clone(pool)))?
            }
            "atrim" => {
                let p = options(
                    args,
                    &["start", "end"],
                    &[
                        "start",
                        "end",
                        "start_pts",
                        "end_pts",
                        "duration",
                        "start_sample",
                        "end_sample",
                    ],
                )?;
                let mut trim = Trim::default();
                for (k, v) in p {
                    match k {
                        "start" | "start_pts" => {
                            let n = if k == "start" {
                                samples(v, rate)?
                            } else {
                                integer(v)?
                            };
                            trim.start = Some(trim.start.map_or(n, |x| x.min(n)));
                        }
                        "end" | "end_pts" => {
                            let n = if k == "end" {
                                samples(v, rate)?
                            } else {
                                integer(v)?
                            };
                            trim.end = Some(trim.end.map_or(n, |x| x.max(n)));
                        }
                        "start_sample" => trim.start_sample = Some(integer(v)?),
                        "end_sample" => trim.end_sample = Some(integer(v)?),
                        "duration" => {
                            let n = samples(v, rate)?;
                            if n < 0 {
                                return Err(invalid("negative trim duration"));
                            }
                            trim.duration = (n > 0).then_some(n);
                        }
                        _ => unreachable!(),
                    }
                }
                builder.add_audio_filter("atrim", c.clone(), on_sample_clock(trim))?
            }
            "afade" => {
                let p = options(
                    args,
                    &["type", "start_sample", "nb_samples"],
                    &[
                        "t",
                        "type",
                        "ss",
                        "start_sample",
                        "ns",
                        "nb_samples",
                        "st",
                        "start_time",
                        "d",
                        "duration",
                        "c",
                        "curve",
                        "silence",
                        "unity",
                    ],
                )?;
                let get = |a, b| p.get(a).or_else(|| p.get(b)).copied();
                let curve = get("c", "curve").unwrap_or("tri").parse()?;
                let silence = p
                    .get("silence")
                    .copied()
                    .unwrap_or("0")
                    .parse()
                    .map_err(|_| invalid("invalid fade silence gain"))?;
                let unity = p
                    .get("unity")
                    .copied()
                    .unwrap_or("1")
                    .parse()
                    .map_err(|_| invalid("invalid fade unity gain"))?;
                let kind = match get("t", "type").unwrap_or("in") {
                    "in" | "0" => FadeKind::In,
                    "out" | "1" => FadeKind::Out,
                    _ => return Err(invalid("unknown fade direction")),
                };
                let start = if let Some(s) = get("st", "start_time") {
                    samples(s, rate)?
                } else {
                    integer(get("ss", "start_sample").unwrap_or("0"))?
                };
                let n = if let Some(s) = get("d", "duration") {
                    samples(s, rate)?
                } else {
                    integer(get("ns", "nb_samples").unwrap_or("44100"))?
                };
                if start < 0 || n <= 0 {
                    return Err(invalid("invalid fade interval"));
                }
                if c.format.packed() == SampleFormat::S32 && (1..=16).contains(&source_bits) {
                    c.format = SampleFormat::S16;
                }
                if c.format.packed() == SampleFormat::U8 || c.format.packed() == SampleFormat::S64 {
                    c.format = SampleFormat::S16;
                }
                builder.add_audio_filter(
                    "afade",
                    c.clone(),
                    on_sample_clock(
                        FadeFilter::new(kind, Timestamp::new(start), n, tb)
                            .audio_shape(curve, silence, unity)?,
                    ),
                )?
            }
            "adelay" => {
                let p = options(args, &["delays", "all"], &["delays", "all"])?;
                let repeat = match p.get("all").copied().unwrap_or("0") {
                    "0" | "false" => false,
                    "1" | "true" => true,
                    _ => return Err(invalid("invalid all switch")),
                };
                let mut delays = Vec::new();
                for v in p.get("delays").copied().unwrap_or("0").split('|') {
                    let n = if let Some(s) = v.strip_suffix('S') {
                        integer(s)?
                    } else {
                        let (v, scale) = v.strip_suffix('s').map_or((v, 1000.), |s| (s, 1.));
                        let n = v
                            .parse::<f64>()
                            .map_err(|_| invalid("invalid channel delay"))?
                            * f64::from(rate)
                            / scale;
                        if !n.is_finite() || n < 0. || n >= i64::MAX as f64 {
                            return Err(invalid("invalid channel delay"));
                        }
                        n as i64
                    };
                    if n < 0 {
                        return Err(invalid("negative channel delay"));
                    }
                    delays.push(n);
                }
                let last = if repeat {
                    *delays.last().unwrap_or(&0)
                } else {
                    0
                };
                delays.resize(c.channel_layout.nb_channels as usize, last);
                let remaining = delays.iter().copied().max().unwrap_or(0);
                c.format = c.format.packed();
                let filter = Delay {
                    clock: Silence::new(&c, pool, end),
                    common: delays.iter().all(|&d| d == remaining).then(VecDeque::new),
                    lines: vec![VecDeque::new(); delays.len()],
                    delays,
                    remaining,
                };
                builder.add_audio_filter("adelay", c.clone(), on_sample_clock(filter))?
            }
            "apad" => {
                let p = options(
                    args,
                    &["packet_size", "pad_len", "whole_len"],
                    &[
                        "packet_size",
                        "pad_len",
                        "whole_len",
                        "pad_dur",
                        "whole_dur",
                    ],
                )?;
                let mut additional = None;
                let mut minimum = None;
                for (k, v) in &p {
                    let n = match *k {
                        "pad_len" | "whole_len" => integer(v)?,
                        "pad_dur" | "whole_dur" => samples(v, rate)?,
                        _ => continue,
                    };
                    if n < 0 {
                        return Err(invalid("negative padding length"));
                    }
                    if k.starts_with("pad_") {
                        additional = Some(n)
                    } else {
                        minimum = Some(n)
                    }
                }
                if additional.is_some() && minimum.is_some() {
                    return Err(invalid("pad and whole length are mutually exclusive"));
                }
                let packet = p
                    .get("packet_size")
                    .copied()
                    .unwrap_or("4096")
                    .parse::<u32>()
                    .map_err(|_| invalid("invalid pad packet size"))?;
                if packet == 0 {
                    return Err(invalid("zero pad packet size"));
                }
                if additional.is_none() && minimum.is_none() {
                    minimum = Some(
                        (limit
                            .ok_or_else(|| invalid("open-ended apad needs an output duration"))?
                            * f64::from(rate))
                        .round() as i64,
                    );
                }
                c.format = c.format.packed();
                let filter = Pad {
                    clock: Silence::new(&c, pool, end),
                    additional,
                    minimum: minimum.unwrap_or(0),
                    packet,
                };
                builder.add_audio_filter("apad", c.clone(), on_sample_clock(filter))?
            }
            other => {
                return Err(Error::unsupported(
                    "audio filter",
                    format!("unknown or unsupported filter '{other}'"),
                ));
            }
        };
        builder.connect(node, 0, next, 0)?;
        node = next;
    }
    Ok((node, c))
}
