//! File and pipe packet reporting following fftools/ffprobe.c.
use crate::audio_layout::LayoutOptions;
use crate::ffmpeg_compat::{ffmpeg_bsfs_text, ffmpeg_version_text, next_arg, strip_file_proto};
use crate::input_clock::{RawInput, stdin_source};
use crate::json::JsonValue;
use crate::ops::{InspectReport, InspectReq, inspect_open};
mod groups;
mod metadata;
mod packet;
mod writer;
use metadata::metadata_json;
use packet::ProbeClock;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use wedeo::core::*;
use writer::Style;

fn seconds(ts: i64, tb: Rational) -> JsonValue {
    JsonValue::Str(format!("{:.6}", ts as f64 * tb.to_f64()))
}

fn file_size(path: &str) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len())
}

// libavcodec/aac_ac3_parser.c updates a running bitrate estimate with integer
// division. The duration estimate is frozen when avformat_find_stream_info ends.
struct AdtsInfo {
    max_packets: u64,
    max_bytes: u64,
    max_us: u64,
    n: u64,
    bytes: u64,
    elapsed_us: i64,
    start: u64,
    rate: i64,
    sampled_rate: Option<i64>,
}
impl Default for AdtsInfo {
    fn default() -> Self {
        Self {
            max_packets: 50,
            max_bytes: 5_000_000,
            max_us: 5_000_000,
            n: 0,
            bytes: 0,
            elapsed_us: 0,
            start: 0,
            rate: 0,
            sampled_rate: None,
        }
    }
}
impl AdtsInfo {
    fn observe(&mut self, p: &Packet) {
        let Some(frame) = p.side_data.iter().find_map(|s| {
            if let SideData::OriginalAdtsFrame(b) = s {
                Some(b)
            } else {
                None
            }
        }) else {
            return;
        };
        let bytes = frame.data().len() as u64;
        if self.n == 0 {
            self.start = p
                .pos
                .unwrap_or(0)
                .saturating_sub(bytes.saturating_sub(p.len() as u64));
        }
        self.n += 1;
        self.bytes += bytes;
        let rate = bytes as i64 * 8 * i64::from(p.time_base.den) / p.duration;
        self.rate += (rate - self.rate) / self.n as i64;
        if self.n >= self.max_packets
            || self.bytes >= self.max_bytes
            || self.elapsed_us as u64 >= self.max_us
        {
            self.sampled_rate.get_or_insert(self.rate);
        }
        if self.n > 2 {
            self.elapsed_us += rescale_q(p.duration, p.time_base, TIME_BASE_Q);
        }
    }
}

#[derive(Default)]
struct Sections(BTreeMap<String, Option<BTreeSet<String>>>);

impl Sections {
    fn enable(&mut self, name: &str) {
        self.0.insert(name.into(), None);
        for child in match name {
            "packet" => &["packet_side_data", "packet_tags"][..],
            "stream" => &["stream_tags", "stream_side_data"][..],
            "stream_group" => &[
                "stream_group_components",
                "stream_group_stream",
                "stream_group_disposition",
                "stream_group_stream_tags",
                "stream_group_tags",
                "stream_group_side_data",
                "stream_group_stream_disposition",
                "stream_group_stream_side_data_list",
            ][..],
            "chapter" => &["chapter_tags"][..],
            "format" => &["format_tags"][..],
            _ => &[],
        } {
            self.0.insert((*child).into(), None);
        }
    }
    fn entries(&mut self, expression: &str) -> Result<()> {
        for part in expression.split(':').filter(|s| !s.is_empty()) {
            let (name, keys) = part
                .split_once('=')
                .map_or((part, None), |(s, k)| (s, Some(k)));
            if !matches!(
                name,
                "packet"
                    | "packet_side_data"
                    | "packet_tags"
                    | "stream"
                    | "stream_tags"
                    | "stream_side_data"
                    | "stream_group"
                    | "stream_group_components"
                    | "stream_group_stream"
                    | "stream_group_disposition"
                    | "stream_group_stream_tags"
                    | "stream_group_tags"
                    | "stream_group_side_data"
                    | "stream_group_stream_disposition"
                    | "stream_group_stream_side_data_list"
                    | "chapter"
                    | "chapter_tags"
                    | "format"
                    | "format_tags"
            ) {
                return Err(Error::unsupported(
                    "ffprobe",
                    format!("unknown or unsupported section '{name}'"),
                ));
            }
            if let Some(keys) = keys {
                // ffprobe retains a union of requested fields in repeated selectors.
                let selected = self
                    .0
                    .entry(name.to_owned())
                    .or_insert_with(|| Some(BTreeSet::new()));
                let fields = selected.get_or_insert_with(BTreeSet::new);
                fields.extend(keys.split(',').filter(|k| !k.is_empty()).map(str::to_owned));
            } else {
                self.enable(name);
            }
        }
        Ok(())
    }
    fn active(&self, section: &str) -> bool {
        self.0.iter().any(|(k, v)| {
            !(section == "stream" && k.starts_with("stream_group"))
                && (k == section || k.strip_prefix(section).is_some_and(|s| s.starts_with('_')))
                && v.as_ref().is_none_or(|s| !s.is_empty())
        })
    }
    fn fields(&self, name: &str, object: &mut JsonValue, json: bool) {
        let JsonValue::Obj(fields) = object else {
            return;
        };
        fields.retain_mut(|(key, value)| {
            if name == "stream_group_stream" && key == "disposition" {
                if !self.active("stream_group_stream_disposition") {
                    return false;
                }
                self.fields("stream_group_stream_disposition", value, json);
                return true;
            }
            if name == "stream_group" {
                match (key.as_str(), &mut *value) {
                    ("components", JsonValue::Arr(_)) => {
                        return self.active("stream_group_components");
                    }
                    ("streams", JsonValue::Arr(rows)) => {
                        for row in rows {
                            self.fields("stream_group_stream", row, json);
                        }
                        return true;
                    }
                    ("stream_groups", JsonValue::Arr(rows)) => {
                        for row in rows {
                            self.fields("stream_group", row, json);
                        }
                        return true;
                    }
                    ("disposition", obj) => {
                        if !self.active("stream_group_disposition") {
                            return false;
                        }
                        self.fields("stream_group_disposition", obj, json);
                        return true;
                    }
                    _ => {}
                }
            }
            if key == "side_data_list"
                && let JsonValue::Arr(rows) = value
            {
                for row in rows {
                    let child = match name {
                        "stream" => "stream_side_data",
                        "stream_group" => "stream_group_side_data",
                        "stream_group_stream" => "stream_group_stream_side_data_list",
                        _ => "packet_side_data",
                    };
                    self.fields(child, row, json);
                }
                return true;
            }
            if key == "tags" {
                self.fields(&format!("{name}_tags"), value, json);
                return value.as_obj().is_some_and(|v| !v.is_empty());
            }
            (!json || *value != JsonValue::Null)
                && self
                    .0
                    .get(name)
                    .is_some_and(|s| s.as_ref().is_none_or(|s| s.contains(key)))
        });
    }
}

fn io(e: std::io::Error) -> Error {
    Error::io("ffprobe", &e)
}

pub(crate) fn run(reg: &Registry, args: &[String], out: &mut dyn Write) -> Result<()> {
    const USAGE: &str = "Usage: ffprobe [-show_packets] [-show_streams] [-show_stream_groups] [-show_format] [-show_entries sections] [-of json] <input>";
    if args.is_empty() {
        return writeln!(out, "{USAGE}").map_err(io);
    }
    let (mut input, mut format, mut rate, mut codec_rate) = (None, None, None, None);
    let mut ignore_editlist = None;
    let mut apng = None;
    let mut webp = None;
    let mut ignore_animation_loop = None;
    let mut layout = LayoutOptions::default();
    let mut numbered = crate::input_clock::image_sequence::Options::default();
    let (mut raw_size, mut raw_layout, mut raw_rate) = (None, None, None);
    let mut sections = Sections::default();
    let mut style = Style::Default {
        wrappers: true,
        keys: true,
    };
    let mut select = None;
    let (mut count, mut hash, mut data) = (false, None, false);
    let mut info = AdtsInfo::default();
    let mut packet_limit = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-version" | "--version" => {
                return write!(out, "{}", ffmpeg_version_text("ffprobe")).map_err(io);
            }
            "-bsfs" => return write!(out, "{}", ffmpeg_bsfs_text("ffprobe")).map_err(io),
            "-layouts" => return write!(out, "{}", ChannelLayout::catalog()).map_err(io),
            "-h" | "-help" | "--help" => return writeln!(out, "{USAGE}").map_err(io),
            "-video_size" | "-s" => {
                raw_size = Some(crate::ops::parse_size(&next_arg(args, &mut i, arg)?)?)
            }
            "-start_number" | "-start_number_range" | "-pattern_type" => {
                numbered.set(arg, &next_arg(args, &mut i, arg)?)?;
            }
            "-framerate" => raw_rate = Some(next_arg(args, &mut i, arg)?),
            "-pixel_format" | "-pix_fmt" => {
                let name = next_arg(args, &mut i, arg)?;
                raw_layout = Some(crate::ops::parse_pixel_layout(&name).ok_or_else(|| {
                    Error::invalid_argument("rawvideo", format!("unknown pixel format '{name}'"))
                })?);
            }
            "-f" => format = Some(next_arg(args, &mut i, arg)?),
            "-ignore_loop" => {
                ignore_animation_loop = Some(crate::ffmpeg_compat::animation_bool(&next_arg(
                    args, &mut i, arg,
                )?)?)
            }
            "-min_delay" | "-max_webp_delay" | "-default_delay" | "-usebgcolor" => {
                crate::ffmpeg_compat::webp_input_option(
                    &mut webp,
                    arg,
                    &next_arg(args, &mut i, arg)?,
                )?;
            }
            "-default_fps" | "-max_fps" => {
                let value = next_arg(args, &mut i, arg)?;
                crate::ffmpeg_compat::apng_input_option(&mut apng, arg, &value)?;
            }
            "-ignore_editlist" => {
                ignore_editlist = Some(crate::ffmpeg_compat::parse_editlist_bool(&next_arg(
                    args, &mut i, arg,
                )?)?)
            }
            "-ar" | "-sample_rate" => {
                let hz = next_arg(args, &mut i, arg)?
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| Error::invalid_argument("ffprobe", "invalid sample rate"))?
                    as u32;
                if arg == "-ar" {
                    codec_rate = Some(hz)
                } else {
                    rate = Some(hz)
                }
            }
            "-ch_layout" | "-channel_layout" => {
                layout.set("ch_layout", "", &next_arg(args, &mut i, arg)?)?
            }
            "-read_intervals" => {
                let value = next_arg(args, &mut i, arg)?;
                packet_limit = Some(
                    value
                        .strip_prefix("%+#")
                        .and_then(|n| n.parse::<u64>().ok())
                        .ok_or_else(|| {
                            Error::unsupported("ffprobe", "supported interval is %+#[packet count]")
                        })?,
                );
            }
            "-show_packets" => sections.enable("packet"),
            "-show_streams" => sections.enable("stream"),
            "-show_stream_groups" => sections.enable("stream_group"),
            "-show_format" => sections.enable("format"),
            "-show_chapters" => sections.enable("chapter"),
            "-show_entries" => sections.entries(&next_arg(args, &mut i, arg)?)?,
            "-show_data" => data = true,
            "-show_data_hash" => {
                let alg = next_arg(args, &mut i, arg)?.to_ascii_uppercase();
                if !matches!(alg.as_str(), "SHA224" | "SHA256" | "SHA384" | "SHA512") {
                    return Err(Error::unsupported(
                        "ffprobe",
                        "unsupported packet digest algorithm",
                    ));
                }
                hash = Some(alg);
            }
            "-count_packets" => count = true,
            "-of" | "-print_format" | "-output_format" => {
                style = Style::parse(&next_arg(args, &mut i, arg)?)?
            }
            "-select_streams" => select = Some(next_arg(args, &mut i, arg)?),
            "-hide_banner" | "-show_error" => {}
            "-max_ts_probe" | "-probesize" | "-analyzeduration" => {
                let n = next_arg(args, &mut i, arg)?
                    .parse::<u64>()
                    .map_err(|_| Error::invalid_argument("ffprobe", "invalid probe limit"))?;
                match arg {
                    "-probesize" if n >= 32 => info.max_bytes = n,
                    "-max_ts_probe" => info.max_packets = n.max(1),
                    "-analyzeduration" => info.max_us = if n == 0 { 5_000_000 } else { n },
                    _ => {
                        return Err(Error::invalid_argument(
                            "ffprobe",
                            "probesize must be at least 32",
                        ));
                    }
                }
            }
            "-v" | "-loglevel" => {
                next_arg(args, &mut i, arg)?;
            }
            "-i" | "-" => {
                let path = if arg == "-i" {
                    next_arg(args, &mut i, arg)?
                } else {
                    "-".into()
                };
                if input.replace(strip_file_proto(&path)).is_some() {
                    return Err(Error::invalid_argument("ffprobe", "expected one input"));
                }
            }
            opt if opt.starts_with('-') => {
                return Err(Error::unsupported(
                    "ffprobe",
                    format!("unsupported option '{opt}'"),
                ));
            }
            path => {
                if input.replace(strip_file_proto(path)).is_some() {
                    return Err(Error::invalid_argument("ffprobe", "expected one input"));
                }
            }
        }
        i += 1;
    }
    let path =
        input.ok_or_else(|| Error::invalid_argument("ffprobe", "an input file is required"))?;
    let sequence = numbered.input(format.as_deref(), &path, raw_rate.as_deref())?;
    let raw = if sequence.is_some() {
        sequence
    } else if RawInput::is_webp_sequence(format.as_deref(), &path, raw_rate.as_deref()) {
        Some(RawInput::WebpSequence(RawInput::picture_rate(
            raw_rate.as_deref(),
        )?))
    } else if RawInput::is_jpeg2000(format.as_deref(), &path, raw_rate.as_deref()) {
        Some(RawInput::Jpeg2000(RawInput::picture_rate(
            raw_rate.as_deref(),
        )?))
    } else if RawInput::is_raw_video(format.as_deref(), &path, raw_size) {
        Some(RawInput::video(raw_size, raw_layout, raw_rate.as_deref())?)
    } else {
        RawInput::resolve(
            format.as_deref(),
            &path,
            codec_rate.or(rate),
            None,
            layout.selected(0, 0),
        )
    };
    let source = stdin_source(&path);
    let policy = ErrorPolicy::Resilient;
    let mut demux = crate::input_clock::open_input(
        raw.as_ref(),
        reg,
        &path,
        source,
        policy,
        wedeo::core::DemuxPurpose::PacketReport,
        DemuxOptions {
            apng,
            webp,
            ignore_animation_loop,
            ignore_editlist,
            ..Default::default()
        },
    )?;
    demux = crate::input_clock::hevc::probe_rate(
        demux,
        wedeo::core::ProbeLimits {
            bytes: info.max_bytes,
            duration_us: i64::try_from(info.max_us).unwrap_or(i64::MAX),
        },
        Some(info.max_packets),
    )?;
    let header = demux.header().clone();
    let extent = file_size(&path);
    let demux_rate = rate.or_else(|| {
        codec_rate.map(|_| {
            if header.format_name == "sln" {
                8000
            } else {
                44100
            }
        })
    });
    let mut clocks: Vec<_> = header
        .tracks
        .iter()
        .map(|track| ProbeClock::new(header.format_name, track, demux_rate, extent))
        .collect();
    let indices: BTreeMap<_, _> = header
        .tracks
        .iter()
        .enumerate()
        .map(|(i, t)| (t.id.0, i))
        .collect();
    let mut selected = vec![select.is_none(); header.tracks.len()];
    if let Some(sel) = select {
        let rule = crate::stream_map::Rule::parse(&format!("0:{sel}?"))?;
        for (_, _, index) in crate::stream_map::ordered(&[rule], [&header])?.unwrap_or_default() {
            selected[index] = true;
        }
    }
    if sections.0.is_empty() {
        sections.enable("stream");
        sections.enable("format");
    }
    let packets = sections.active("packet");
    let streams = sections.active("stream");
    let show_format = sections.active("format");
    let chapters = sections.active("chapter");
    let adts = header.format_name == "aac" && (streams || show_format);
    let mut rep = inspect_open(reg, &InspectReq::new(path), &mut *demux, false)?;
    for track in &mut rep.tracks {
        if let Some(name) = demux.reported_codec_name(wedeo::TrackId(track.id)) {
            track.codec = name.to_owned();
        }
    }
    if let [clock] = clocks.as_slice()
        && clock.raw
    {
        rep.duration_sec = clock.duration.map(|n| n as f64 * clock.output.to_f64());
        rep.start_sec = None;
    }
    let json = matches!(style, Style::Json { .. });
    if json {
        write!(out, "{{").map_err(io)?;
    }
    let mut counts = vec![0; header.tracks.len()];
    if packets && json {
        write!(out, "\"packets\":[").map_err(io)?;
    }
    if packets || count || adts {
        let mut emitted = 0;
        while packet_limit.is_none_or(|n| emitted < n)
            || (adts && (info.sampled_rate.is_none() || packet_limit.is_some_and(|n| info.n <= n)))
        {
            match demux.read_packet()? {
                RecvStatus::Ready(pkt) => {
                    let &index = indices.get(&pkt.track_id.0).ok_or_else(|| {
                        Error::invalid_data("ffprobe", "packet refers to an unknown stream")
                    })?;
                    if adts {
                        info.observe(&pkt);
                        if info.sampled_rate.is_some() && !packets && !count {
                            break;
                        }
                    }
                    if !selected[index] {
                        continue;
                    }
                    if packet_limit.is_some_and(|limit| emitted >= limit) {
                        continue;
                    }
                    emitted += 1;
                    counts[index] += 1;
                    if packets {
                        let mut fields = clocks[index].packet(
                            &pkt,
                            &header.tracks[index],
                            index,
                            hash.as_deref(),
                            data,
                        );
                        sections.fields("packet", &mut fields, json);
                        style
                            .record(out, "packet", &fields, emitted == 1)
                            .map_err(io)?;
                        out.flush().map_err(io)?;
                    }
                }
                RecvStatus::NeedMore => continue,
                RecvStatus::Eof => break,
            }
        }
    }
    if packets && json {
        write!(out, "\n]").map_err(io)?;
    }
    if adts && info.rate > 0 {
        rep.tracks[0].bit_rate = Some(info.rate);
        if let Some(bytes) = extent
            .and_then(|n| n.checked_sub(info.start))
            .and_then(|n| i64::try_from(n).ok())
        {
            let clock = &mut clocks[0];
            let ticks = rescale(
                bytes,
                8 * i64::from(clock.output.den),
                info.sampled_rate.unwrap_or(info.rate),
            );
            clock.duration = Some(ticks);
            rep.duration_sec =
                Some(rescale_q(ticks, clock.output, TIME_BASE_Q) as f64 / 1_000_000.0);
        }
    }
    let show_groups = sections.active("stream_group");
    let meta = metadata_json(
        &rep,
        streams || show_groups,
        show_format,
        chapters,
        &selected,
        &clocks,
        (count || packets).then_some(&counts),
    );
    let JsonValue::Obj(mut groups) = meta else {
        unreachable!()
    };
    if show_groups {
        let all = groups
            .iter()
            .find(|(k, _)| k == "streams")
            .and_then(|(_, v)| v.as_arr())
            .unwrap_or(&[]);
        let value = groups::report(&header, all);
        if !streams {
            groups.retain(|(k, _)| k != "streams");
        }
        groups.insert(0, ("stream_groups".into(), value));
    }
    let mut first_group = !packets;
    for (group, value) in groups {
        let name = group.trim_end_matches('s');
        let array = matches!(value, JsonValue::Arr(_));
        if json {
            if !first_group {
                write!(out, ",").map_err(io)?;
            }
            write!(out, "\n\"{group}\":{}", if array { "[" } else { "" }).map_err(io)?;
        }
        first_group = false;
        let mut rows = match value {
            JsonValue::Arr(v) => v,
            v => vec![v],
        };
        for (n, row) in rows.iter_mut().enumerate() {
            sections.fields(name, row, json);
            style.record(out, name, row, n == 0).map_err(io)?;
        }
        if json && array {
            write!(out, "\n]").map_err(io)?;
        }
    }
    if json {
        writeln!(out, "\n}}").map_err(io)?;
    }
    out.flush().map_err(io)
}
