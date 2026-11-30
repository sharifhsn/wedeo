//! Drop-in `ffmpeg` & `ffprobe` compatibility translator.
//!
//! Works both explicitly (`wedeo ffmpeg ...`, `wedeo ffprobe ...`) and as a
//! BusyBox-style multi-call binary when symlinked as `ffmpeg` / `ffprobe`
//! (e.g. via `wedeo install-shim <dir>` and `yt-dlp --ffmpeg-location <dir>`).
//!
//! Compiles order-sensitive FFmpeg CLI flags into Wedeo's typed operations
//! (`InspectReq`, `TranscodeReq`, `MuxReq`), stripping `file:` URI prefixes
//! and handling common post-processor flags (`-version`, `-map`, `-movflags`,
//! `-bsf:*`, `-metadata`, `-sn`/`-dn`/`-ignore_unknown`, `-to`, etc.).

use crate::audio_layout::LayoutOptions;
use crate::input_clock::{InputClock, RawInput};
use crate::stream_map::Rule;
use wedeo::formats::wav::raw_pcm::RawPcm;

use wedeo::core::Chapter;
use wedeo::{Error, Metadata, Rational, Registry, Result, Timestamp};

use crate::ops::{
    InspectReq, MuxReq, RunReport, TranscodeReq, format_codecs_table, format_decoders_table,
    format_encoders_table, format_formats_table, parse_pixel_layout, parse_size, run_cli_mux,
    run_cli_transcode as run_transcode, run_inspect,
};

#[derive(Debug, Clone)]
pub enum FfmpegAction {
    Usage,
    Version,
    ListBsfs,
    ListCodecs,
    ListFormats,
    ListLayouts,
    ListDecoders,
    ListEncoders,
    Inspect(Vec<InspectReq>),
    Transcode(Box<TranscodeReq>),
    Mux(Box<MuxReq>),
}

#[derive(Debug, Clone)]
pub struct FfmpegInputSpec {
    pub(crate) clock: crate::input_clock::InputClock,
    pub layouts: LayoutOptions,
    pub no_audio: bool,
    pub no_video: bool,
    pub path: String,
    pub ss: Option<f64>,
    pub t: Option<f64>,
    pub to: Option<f64>,
}

/// Strip FFmpeg's `file:` protocol prefix (`file:foo.mp4` -> `foo.mp4`) used by
/// tools like `yt-dlp` to prevent colons in filenames from being treated as schemes.
pub fn strip_file_proto(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("file://") {
        rest.to_string()
    } else if let Some(rest) = path.strip_prefix("file:") {
        rest.to_string()
    } else {
        path.to_string()
    }
}

/// Normalize FFmpeg muxer format aliases (e.g. `webm` -> `matroska`, `ipod` -> `mp4`).
fn normalize_format_alias(fmt: &str) -> String {
    match fmt.to_ascii_lowercase().as_str() {
        "webm" | "mkv" => "matroska".to_string(),
        "ipod" | "m4a" | "m4v" | "3gp" => "mp4".to_string(),
        other => other.to_string(),
    }
}

fn parse_ffmpeg_args(reg: &Registry, args: &[String]) -> Result<FfmpegAction> {
    if args.is_empty() {
        return Ok(FfmpegAction::Usage);
    }

    let mut inputs: Vec<FfmpegInputSpec> = Vec::new();
    let mut output: Option<String> = None;

    // Input-scoped pending options (before -i)
    let mut layouts = LayoutOptions::default();
    let mut offset_us = None;
    let mut probe = None;
    let mut ignore_editlist = None;
    let mut apng = None;
    let mut webp = None;
    let mut ignore_animation_loop = None;
    let mut dts_delta_threshold_us = None;
    let mut pcm_errors = crate::pcm_errors::PcmErrors::default();
    let mut copy_ts = false;
    let mut start_at_zero = false;
    let mut pending_in_ss: Option<f64> = None;
    let mut pending_in_t: Option<f64> = None;
    let mut pending_in_to: Option<f64> = None;

    // Output-scoped options
    let mut video_codec: Option<String> = None;
    let mut audio_codec: Option<String> = None;
    let mut format: Option<String> = None;
    let mut video_bitrate: Option<i64> = None;
    let mut audio_bitrate: Option<i64> = None;
    let mut frame_limited = false;
    let mut shortest = false;
    let mut shortest_buffer = None;
    let mut video_disabled = false;
    let mut audio_disabled = false;
    let mut overwrite = false;
    let mut strict = false;

    let mut size: Option<(u32, u32)> = None;
    let mut pixel_layout = None;
    let mut numbered = crate::input_clock::image_sequence::Options::default();
    let mut raw_video_rate = None;
    let mut input_rate_override = None;
    let mut sample_rate: Option<u32> = None;
    let mut channels: Option<u32> = None;
    let mut graph = None;
    let mut mapped_labels = Vec::new();
    let mut maps: Vec<Rule> = Vec::new();
    let mut tags: Vec<(String, String)> = Vec::new();
    let mut stream_tags = Vec::new();
    let mut chapters: Vec<Chapter> = Vec::new();
    let mut codec_options: Vec<(String, String)> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "-help" | "--help" => return Ok(FfmpegAction::Usage),
            "-version" | "--version" => return Ok(FfmpegAction::Version),
            "-bsfs" => return Ok(FfmpegAction::ListBsfs),
            "-codecs" => return Ok(FfmpegAction::ListCodecs),
            "-formats" => return Ok(FfmpegAction::ListFormats),
            "-layouts" => return Ok(FfmpegAction::ListLayouts),
            "-decoders" => return Ok(FfmpegAction::ListDecoders),
            "-encoders" => return Ok(FfmpegAction::ListEncoders),
            "-y" => overwrite = true,
            "-n" => overwrite = false,
            "-shortest" | "-noshortest" => shortest = arg == "-shortest",
            "-shortest_buf_duration" => {
                let value = next_arg(args, &mut i, arg)?;
                // ffmpeg_opt stores a float in seconds; the sync queue receives microseconds.
                let seconds = value
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .ok_or_else(|| {
                        Error::invalid_argument("ffmpeg", "invalid shortest buffer duration")
                    })?;
                shortest_buffer = Some((seconds * 1_000_000.0) as i64);
            }
            "-vn" | "-novn" => video_disabled = arg == "-vn",
            "-an" | "-noan" => audio_disabled = arg == "-an",
            // Common boolean (0-arg) flags passed by yt-dlp / FFmpeg scripts.
            "-hide_banner" | "-nostdin" | "-sn" | "-dn" | "-ignore_unknown" | "-stats"
            | "-nostats" | "-fix_sub_duration" | "-bitexact" | "-accurate_seek"
            | "-noaccurate_seek" | "-re" => {}
            "-copyinkf" | "-copyinkf:v" | "-nocopyinkf" | "-nocopyinkf:v" => {
                codec_options.push((
                    "copyinkf:v".into(),
                    u8::from(arg.starts_with("-copy")).to_string(),
                ));
            }
            flag if flag.starts_with('-')
                && matches!(
                    flag.trim_start_matches('-').split(':').next(),
                    Some("ch_layout" | "channel_layout" | "guess_layout_max")
                ) =>
            {
                let key = flag.trim_start_matches('-');
                let (name, selector) = key.split_once(':').unwrap_or((key, ""));
                layouts.set(name, selector, &next_arg(args, &mut i, flag)?)?;
            }
            "-xerror" => pcm_errors.exit_on_error = true,
            "-max_error_rate" => {
                pcm_errors.max_rate = next_arg(args, &mut i, arg)?
                    .parse::<f32>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        Error::invalid_argument("ffmpeg", "invalid maximum decode error rate")
                    })?;
            }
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
                ignore_editlist = Some(parse_editlist_bool(&next_arg(args, &mut i, arg)?)?);
            }
            "-probesize" | "-analyzeduration" => {
                let value = next_arg(args, &mut i, arg)?;
                let limit = probe.get_or_insert_with(wedeo::core::ProbeLimits::default);
                let minimum = if arg == "-probesize" { 32 } else { 0 };
                let n = parse_probe_value(&value, minimum).ok_or_else(|| {
                    Error::invalid_argument("ffmpeg", format!("invalid {arg}: {value}"))
                })?;
                if arg == "-probesize" {
                    limit.bytes = n as u64;
                } else {
                    limit.duration_us = n;
                }
            }
            "-dts_delta_threshold" => {
                let seconds = next_arg(args, &mut i, arg)?
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        Error::invalid_argument("ffmpeg", "invalid DTS discontinuity threshold")
                    })?;
                dts_delta_threshold_us = Some((f64::from(seconds) * 1_000_000.).floor() as i64);
            }
            "-copyts" => copy_ts = true,
            "-start_at_zero" => start_at_zero = true,
            "-itsoffset" => {
                let text = next_arg(args, &mut i, arg)?;
                offset_us = Some(crate::input_clock::duration_us(&text)?);
            }
            "-i" => {
                if shortest || shortest_buffer.is_some() {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        "shortest options belong after an input",
                    ));
                }
                if frame_limited {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        "frames is an output option",
                    ));
                }
                let raw = next_arg(args, &mut i, "-i")?;
                let input_rate = input_rate_override.take();
                if !stream_tags.is_empty() {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        "stream metadata belongs after the input",
                    ));
                }
                if let Some((key, _)) = codec_options.iter().find(|(k, _)| {
                    matches!(
                        k.split(':').next(),
                        Some("bits_per_raw_sample" | "frame_size" | "q" | "aac_rc")
                    )
                }) {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        format!("{key} belongs after the input"),
                    ));
                }
                codec_options
                    .retain(|(k, _)| !matches!(k.split(':').next(), Some("strict" | "sample_fmt")));
                let opus_phase_options = codec_options
                    .extract_if(.., |(key, _)| {
                        key.split(':').next() == Some("apply_phase_inv")
                    })
                    .map(|(key, value)| Ok((Rule::for_codec_option(&key)?, value)))
                    .collect::<Result<Vec<_>>>()?;
                let input_layouts = std::mem::take(&mut layouts);
                let offset = offset_us.take().unwrap_or(0);
                let path = strip_file_proto(&raw);
                // ffmpeg_demux.c takes the last -ar/-ac entry in this input group
                // when opening its demuxer, including stream-qualified entries.
                for (key, value) in &codec_options {
                    match key.split_once(':').map(|(key, _)| key) {
                        Some("ar") => {
                            sample_rate = Some(value.parse().map_err(|_| {
                                Error::invalid_argument("ffmpeg", "invalid input sample rate")
                            })?)
                        }
                        Some("ac") => {
                            channels = Some(value.parse().map_err(|_| {
                                Error::invalid_argument("ffmpeg", "invalid input channel count")
                            })?)
                        }
                        _ => {}
                    }
                }
                codec_options.retain(|(k, _)| !k.starts_with("ar:") && !k.starts_with("ac:"));
                let input_format = format.take();
                let forced_j2k = input_format.as_deref() == Some("image2pipe")
                    && video_codec.as_deref() == Some("jpeg2000");
                let forced_webp = matches!(input_format.as_deref(), Some("image2pipe" | "image2"))
                    && video_codec.as_deref() == Some("webp");
                let sequence = std::mem::take(&mut numbered).input(
                    input_format.as_deref(),
                    &path,
                    input_rate.as_deref().or(raw_video_rate.as_deref()),
                )?;
                let raw = if sequence.is_some() {
                    raw_video_rate = None;
                    sequence
                } else if forced_webp
                    || RawInput::is_webp_sequence(
                        input_format.as_deref(),
                        &path,
                        raw_video_rate.as_deref(),
                    )
                {
                    if video_codec.as_deref() == Some("webp") {
                        video_codec = None;
                    }
                    Some(RawInput::WebpSequence(RawInput::picture_rate(
                        input_rate.or(raw_video_rate.take()).as_deref(),
                    )?))
                } else if forced_j2k
                    || RawInput::is_jpeg2000(
                        input_format.as_deref(),
                        &path,
                        raw_video_rate.as_deref(),
                    )
                {
                    if video_codec.as_deref() == Some("jpeg2000") {
                        video_codec = None;
                    }
                    Some(RawInput::Jpeg2000(RawInput::picture_rate(
                        raw_video_rate.take().as_deref(),
                    )?))
                } else if RawInput::is_raw_video(input_format.as_deref(), &path, size) {
                    // FFmpeg's input -r overrides the demuxer's nominal raw cadence.
                    raw_video_rate = input_rate.or(raw_video_rate);
                    Some(RawInput::video(
                        size.take(),
                        pixel_layout.take(),
                        raw_video_rate.take().as_deref(),
                    )?)
                } else {
                    RawInput::resolve(
                        input_format.as_deref(),
                        &path,
                        sample_rate.take(),
                        channels.take(),
                        input_layouts.last_declared(),
                    )
                };
                let demux_options = wedeo::core::DemuxOptions {
                    apng: apng.take(),
                    webp: webp.take(),
                    ignore_animation_loop: ignore_animation_loop.take(),
                    probe: probe.take(),
                    ignore_editlist: ignore_editlist.take(),
                };
                let no_audio = std::mem::take(&mut audio_disabled);
                let no_video = std::mem::take(&mut video_disabled);
                if raw.is_none()
                    && let Some(meta) = try_parse_ffmetadata1(&path)
                {
                    demux_options.check_non_movie_options()?;
                    tags.extend(meta.tags);
                    chapters.extend(meta.chapters);
                } else {
                    inputs.push(FfmpegInputSpec {
                        layouts: input_layouts,
                        no_audio,
                        no_video,
                        clock: InputClock {
                            opus_phase_options,
                            raw,
                            demux_options,
                            keep_origin: false,
                            copy_ts: false,
                            seek_us: None,
                            offset_us: offset,
                            dts_delta_threshold_us: None,
                        },
                        path,
                        ss: pending_in_ss.take(),
                        t: pending_in_t.take(),
                        to: pending_in_to.take(),
                    });
                }
            }
            "-c:v" | "-vcodec" | "-codec:v" => {
                video_codec = Some(next_arg(args, &mut i, arg)?);
            }
            "-c:a" | "-acodec" | "-codec:a" => {
                audio_codec = Some(next_arg(args, &mut i, arg)?);
                codec_options.retain(|(k, _)| !k.starts_with("c:a:"));
            }
            "-c" | "-codec" => {
                let val = next_arg(args, &mut i, arg)?;
                video_codec = Some(val.clone());
                audio_codec = Some(val);
                codec_options.retain(|(k, _)| !k.starts_with("c:a:"));
            }
            s if s.starts_with("-c:v:") || s.starts_with("-codec:v:") => {
                video_codec = Some(next_arg(args, &mut i, s)?);
            }
            s if s.starts_with("-c:a:") || s.starts_with("-codec:a:") => {
                let ordinal = s
                    .rsplit(':')
                    .next()
                    .unwrap()
                    .parse::<usize>()
                    .map_err(|_| {
                        Error::invalid_argument("ffmpeg", "invalid output audio specifier")
                    })?;
                codec_options.push((format!("c:a:{ordinal}"), next_arg(args, &mut i, s)?));
            }
            s if s.starts_with("-c:s")
                || s.starts_with("-c:d")
                || s.starts_with("-c:t")
                || s == "-scodec" =>
            {
                let _ = next_arg(args, &mut i, s)?;
            }
            "-f" => {
                let val = next_arg(args, &mut i, "-f")?;
                format = Some(normalize_format_alias(&val));
            }
            "-filter_complex" => {
                if graph.replace(next_arg(args, &mut i, arg)?).is_some() {
                    return Err(Error::unsupported("ffmpeg", "multiple filtergraphs"));
                }
            }
            "-map" => {
                let spec = next_arg(args, &mut i, "-map")?;
                if let Some(label) = spec.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    mapped_labels.push((maps.len(), label.to_owned()));
                } else {
                    maps.push(Rule::parse(&spec)?);
                }
            }
            flag if flag == "-metadata:s" || flag.starts_with("-metadata:s:") => {
                let selector = flag.strip_prefix("-metadata:s:").unwrap_or("");
                let assignment = next_arg(args, &mut i, flag)?;
                stream_tags.push(crate::stream_map::StreamTag::parse(selector, &assignment)?);
            }
            "-timecode" => tags.push(("timecode".to_owned(), next_arg(args, &mut i, arg)?)),
            "-metadata" | "-metadata:g" => {
                let kv = next_arg(args, &mut i, "-metadata")?;
                if let Some((k, v)) = kv.split_once('=') {
                    tags.push((k.to_string(), v.to_string()));
                }
            }
            s if s.starts_with("-metadata:")
                || s.starts_with("-tag:")
                || s.starts_with("-map_metadata")
                || s.starts_with("-map_chapters") =>
            {
                let _ = next_arg(args, &mut i, s)?;
            }
            "-max_muxing_queue_size" | "-threads" | "-progress" | "-fflags" | "-muxpreload" => {
                let _ = next_arg(args, &mut i, arg)?;
            }
            "-b:v" | "-vb" => {
                let val = next_arg(args, &mut i, arg)?;
                video_bitrate = Some(parse_bitrate(&val)?);
            }
            "-b:a" | "-ab" => {
                let val = next_arg(args, &mut i, arg)?;
                audio_bitrate = Some(parse_bitrate(&val)?);
                codec_options.retain(|(k, _)| !k.starts_with("b:a:"));
            }
            flag if flag.starts_with("-b:a:")
                || flag.starts_with("-ar:a:")
                || flag.starts_with("-ac:a:") =>
            {
                let (key, index) = flag.trim_start_matches('-').rsplit_once(':').unwrap();
                let index = index
                    .parse::<usize>()
                    .map_err(|_| Error::invalid_argument("ffmpeg", "invalid output audio index"))?;
                let v = next_arg(args, &mut i, flag)?;
                let value = if key == "b:a" {
                    parse_bitrate(&v)?.to_string()
                } else {
                    v.parse::<u32>()
                        .map_err(|_| Error::invalid_argument("ffmpeg", "invalid audio geometry"))?
                        .to_string()
                };
                codec_options.push((format!("{key}:{index}"), value));
            }
            flag if matches!(flag, "-aframes" | "-vframes" | "-frames")
                || flag.starts_with("-frames:") =>
            {
                let key = match flag {
                    "-aframes" => "frames:a",
                    "-vframes" => "frames:v",
                    s => &s[1..],
                };
                if let Some((_, selector)) = key.split_once(':') {
                    let supported = matches!(selector, "a" | "v")
                        || selector.parse::<usize>().is_ok()
                        || selector.split_once(':').is_some_and(|(k, n)| {
                            matches!(k, "a" | "v") && n.parse::<usize>().is_ok()
                        });
                    if !supported {
                        return Err(Error::unsupported(
                            "ffmpeg",
                            format!("unsupported frame-count stream selector '{selector}'"),
                        ));
                    }
                }
                let count = next_arg(args, &mut i, flag)?;
                parse_frame_limit(&count)?;
                codec_options.push((key.into(), count));
                frame_limited = true;
            }
            "-ss" => {
                let val = next_arg(args, &mut i, "-ss")?;
                let sec = crate::input_clock::duration_us(&val)? as f64 / 1_000_000.;
                pending_in_ss = Some(sec);
            }
            "-t" => {
                let val = next_arg(args, &mut i, "-t")?;
                let sec = crate::input_clock::duration_us(&val)? as f64 / 1_000_000.;
                pending_in_t = Some(sec);
            }
            "-to" => {
                let val = next_arg(args, &mut i, "-to")?;
                let sec = crate::input_clock::duration_us(&val)? as f64 / 1_000_000.;
                pending_in_to = Some(sec);
            }
            "-vf" => {
                codec_options.push(("filter:v".into(), next_arg(args, &mut i, "-vf")?));
            }
            "-r" => input_rate_override = Some(next_arg(args, &mut i, arg)?),
            "-start_number" | "-start_number_range" | "-pattern_type" => {
                numbered.set(arg, &next_arg(args, &mut i, arg)?)?;
            }
            "-framerate" => raw_video_rate = Some(next_arg(args, &mut i, arg)?),
            "-video_size" | "-s" => {
                let val = next_arg(args, &mut i, "-s")?;
                size = Some(parse_size(&val)?);
            }
            "-pixel_format" | "-pix_fmt" => {
                let val = next_arg(args, &mut i, "-pix_fmt")?;
                let planar = match val.as_str() {
                    "yuvj420p" => Some("yuv420p"),
                    "yuvj422p" => Some("yuv422p"),
                    "yuvj444p" => Some("yuv444p"),
                    _ => None,
                };
                if planar.is_some() && !inputs.is_empty() {
                    codec_options.push(("color_range".to_string(), "full".to_string()));
                }
                pixel_layout =
                    Some(parse_pixel_layout(planar.unwrap_or(&val)).ok_or_else(|| {
                        Error::invalid_argument("ffmpeg", format!("unknown pixel format '{val}'"))
                    })?);
            }
            "-ar" | "-ar:a" | "-sample_rate" => {
                let val = next_arg(args, &mut i, "-ar")?;
                let sr = val.parse::<u32>().map_err(|_| {
                    Error::invalid_argument("ffmpeg", format!("invalid sample rate '{val}'"))
                })?;
                sample_rate = Some(sr);
                codec_options.retain(|(k, _)| !k.starts_with("ar:"));
            }
            "-ac" | "-ac:a" => {
                let val = next_arg(args, &mut i, "-ac")?;
                let ch = val.parse::<u32>().map_err(|_| {
                    Error::invalid_argument("ffmpeg", format!("invalid channel count '{val}'"))
                })?;
                channels = Some(ch);
                codec_options.retain(|(k, _)| !k.starts_with("ac:"));
            }
            "-v" | "-loglevel" => {
                let _ = next_arg(args, &mut i, arg)?;
            }
            "-strict" => {
                if let Some(next) = args.get(i + 1)
                    && (!next.starts_with('-') || next.parse::<i32>().is_ok())
                {
                    i += 1;
                    // FFmpeg's numeric/named standard compliance applies to
                    // the codec. Graph loss checks are a separate native option.
                    strict = next == "true";
                    codec_options.push(("strict".to_string(), next.clone()));
                } else {
                    strict = true;
                }
            }
            "-aq" => codec_options.push(("q:a".into(), next_arg(args, &mut i, arg)?)),
            "-qscale" => {
                let _ = next_arg(args, &mut i, arg)?;
            }
            flag if flag.starts_with("-qscale:") => {
                codec_options.push((format!("q{}", &flag[7..]), next_arg(args, &mut i, flag)?));
            }
            s if s.starts_with('-') && s.len() > 1 => {
                let key = s.trim_start_matches('-').to_string();
                let val = next_arg(args, &mut i, s)?;
                codec_options.push((key, val));
            }
            pos => {
                if output.is_some() {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        format!("unexpected positional argument '{pos}'"),
                    ));
                }
                if numbered.configured() {
                    return Err(Error::unsupported(
                        "image2",
                        "numbered output is not implemented",
                    ));
                }
                output = Some(strip_file_proto(pos));
            }
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "at least one input (-i <file>) is required",
        ));
    }

    let Some(out_path) = output else {
        let reqs = inputs
            .into_iter()
            .map(|inp| {
                let mut req = InspectReq::new(inp.path);
                req.input_clock = Some(inp.clock);
                req
            })
            .collect();
        return Ok(FfmpegAction::Inspect(reqs));
    };

    if apng.is_some() || webp.is_some() || ignore_animation_loop.is_some() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "animation input options belong before an input",
        ));
    }
    if ignore_editlist.is_some() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "ignore_editlist belongs before an input",
        ));
    }
    if probe.is_some() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "probe limits belong before an input",
        ));
    }
    if offset_us.is_some() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "itsoffset belongs before its input",
        ));
    }
    if layouts.has_guess_limit() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "guess_layout_max belongs before an input",
        ));
    }
    for input in &mut inputs {
        input.clock.keep_origin = copy_ts && !start_at_zero;
        input.clock.copy_ts = copy_ts;
        input.clock.dts_delta_threshold_us = dts_delta_threshold_us;
        input.clock.seek_us = input.ss.map(|s| (s * 1_000_000.0).round() as i64);
    }
    let (out_ss, out_t, out_to) = (pending_in_ss, pending_in_t, pending_in_to);
    if !mapped_labels.is_empty() && graph.is_none() {
        return Err(Error::invalid_argument(
            "ffmpeg",
            "mapped graph label has no filtergraph",
        ));
    }
    if codec_options
        .iter()
        .any(|(k, _)| k == "filter_complex_script")
    {
        return Err(Error::unsupported("ffmpeg", "filtergraph scripts"));
    }
    let raw_output = match format.as_deref() {
        Some(name) => RawPcm::named(name),
        None => std::path::Path::new(&out_path)
            .extension()
            .and_then(|e| RawPcm::extension(e.to_str()?)),
    };
    if let Some(raw) = raw_output {
        video_disabled = true;
        audio_codec.get_or_insert_with(|| raw.codec().name().to_owned());
    }
    // An input mask is resolved against original stream indices, before
    // choosing a winner, mapping packets or binding filter pads.
    let mut needs_graph =
        graph.is_some() || inputs.iter().any(|input| input.no_audio || input.no_video);
    if inputs.len() > 1 && !needs_graph {
        let transform = video_codec.as_deref().is_some_and(|c| c != "copy")
            || audio_codec.as_deref().is_some_and(|c| c != "copy")
            || frame_limited
            || shortest
            || codec_options
                .iter()
                .any(|(k, _)| k == "filter" || k.starts_with("filter:v"))
            || size.is_some()
            || sample_rate.is_some()
            || channels.is_some()
            || pixel_layout.is_some()
            || out_ss.is_some()
            || out_t.is_some()
            || out_to.is_some()
            || inputs
                .iter()
                .any(|i| i.ss.is_some() || i.t.is_some() || i.to.is_some())
            || codec_options.iter().any(|(k, _)| {
                k == "af"
                    || k.starts_with("filter:a")
                    || k.starts_with("c:a:")
                    || k == "q"
                    || k.starts_with("q:a")
                    || k == "smc-interval"
                    || k.split(':').next() == Some("aac_rc")
            });
        let output_format = crate::ops::resolve_muxer_name(reg, &out_path, format.as_deref())?;
        needs_graph = crate::stream_map::single_audio_output(&output_format)
            || raw_output.is_some()
            || transform
            || layouts.specified()
            || inputs.iter().any(|i| i.layouts.specified());
    }
    let complex = needs_graph.then(|| {
        Box::new(crate::complex_audio::Request {
            inputs: inputs.clone(),
            graph,
            mapped: mapped_labels,
            physical: std::mem::take(&mut maps),
        })
    });
    if inputs.len() > 1 && complex.is_none() {
        let mut mux = MuxReq::new(out_path);
        mux.format = format;
        mux.codec_options = codec_options;
        mux.tags = tags;
        mux.stream_tags = stream_tags;
        mux.chapters = chapters;
        mux.strict = strict;
        mux.overwrite = overwrite;

        mux.exit_on_error = pcm_errors.exit_on_error;
        mux.input_clocks = inputs.iter().map(|i| i.clock.clone()).collect();
        mux.extra_inputs = inputs.into_iter().map(|inp| inp.path).collect();
        mux.stream_maps = maps;
        mux.no_video = video_disabled;
        mux.no_audio = audio_disabled;
        return Ok(FfmpegAction::Mux(Box::new(mux)));
    }

    let mut inp = inputs.remove(0);
    if complex.is_some() {
        inp.ss = None;
        inp.t = None;
        inp.to = None;
    }
    let start_sec = out_ss.or(inp.ss);
    let end_to = out_to.or(inp.to);
    let duration_sec = out_t.or(inp.t).or_else(|| {
        end_to.map(|to| match start_sec {
            Some(s) => (to - s).max(0.0),
            None => to,
        })
    });

    // If user requested `-f wav` or output `.wav` without `-c:a`, default to pcm_s16le
    // (matching FFmpeg's WAV muxer default so `yt-dlp -x --audio-format wav` works directly).
    let is_wav_out = format.as_deref().map_or_else(
        || out_path.to_ascii_lowercase().ends_with(".wav"),
        |name| name == "wav",
    );
    if is_wav_out {
        video_disabled = true;
        if audio_codec.is_none() {
            audio_codec = Some("pcm_s16le".to_string());
        }
    }

    let mut tr = TranscodeReq::new(inp.path, out_path);
    tr.ffmpeg_input_layouts = Some(inp.layouts);
    tr.ffmpeg_input_clock = Some(inp.clock);
    tr.shortest = shortest;
    if let Some(us) = shortest_buffer {
        tr.sync_buffer_us = us;
    }
    tr.ffmpeg_output_seek = out_ss.is_some();
    tr.pcm_errors = Some(pcm_errors);
    tr.output_layouts = layouts;
    tr.stream_maps = maps;
    tr.input_graph = complex;
    tr.format = format;
    tr.video_codec = video_codec;
    tr.audio_codec = audio_codec;
    tr.video_bitrate = video_bitrate;
    tr.audio_bitrate = audio_bitrate;

    tr.no_video = video_disabled;
    tr.no_audio = audio_disabled;
    tr.size = size;
    tr.pixel_layout = pixel_layout;
    tr.sample_rate = sample_rate;
    tr.channels = channels;
    tr.start_sec = start_sec;
    tr.duration_sec = duration_sec;
    tr.input_audio_clip = crate::ops::build_clip_range_from_sec(
        inp.ss,
        inp.t
            .or_else(|| inp.to.map(|end| (end - inp.ss.unwrap_or(0.)).max(0.))),
    )?;
    tr.output_audio_clip = crate::ops::build_clip_range_from_sec(
        out_ss,
        out_t.or_else(|| out_to.map(|end| (end - out_ss.unwrap_or(0.)).max(0.))),
    )?;
    tr.strict = strict;
    tr.overwrite = overwrite;
    tr.tags = tags;
    tr.stream_tags = stream_tags;
    tr.chapters = chapters;
    tr.codec_options = codec_options;

    Ok(FfmpegAction::Transcode(Box::new(tr)))
}

pub fn execute_ffmpeg(reg: &Registry, args: &[String]) -> Result<FfmpegResult> {
    match parse_ffmpeg_args(reg, args)? {
        FfmpegAction::Usage => Ok(FfmpegResult::Text(ffmpeg_usage_text())),
        FfmpegAction::Version => Ok(FfmpegResult::Text(ffmpeg_version_text("ffmpeg"))),
        FfmpegAction::ListBsfs => Ok(FfmpegResult::Text(ffmpeg_bsfs_text("ffmpeg"))),
        FfmpegAction::ListCodecs => Ok(FfmpegResult::Text(format_codecs_table(reg))),
        FfmpegAction::ListLayouts => Ok(FfmpegResult::Text(wedeo::ChannelLayout::catalog())),
        FfmpegAction::ListFormats => Ok(FfmpegResult::Text(format_formats_table(reg))),
        FfmpegAction::ListDecoders => Ok(FfmpegResult::Text(format_decoders_table(reg))),
        FfmpegAction::ListEncoders => Ok(FfmpegResult::Text(format_encoders_table(reg))),
        FfmpegAction::Inspect(reqs) => {
            let mut out = String::new();
            for req in &reqs {
                let rep = run_inspect(reg, req)?;
                out.push_str(&rep.format_human());
            }
            Ok(FfmpegResult::Text(out))
        }
        FfmpegAction::Transcode(req) => {
            Ok(FfmpegResult::Report(Box::new(run_transcode(reg, &req)?)))
        }
        FfmpegAction::Mux(req) => Ok(FfmpegResult::Report(Box::new(run_cli_mux(reg, &req)?))),
    }
}

pub enum FfmpegResult {
    Text(String),
    Report(Box<RunReport>),
}

pub fn ffmpeg_version_text(tool: &str) -> String {
    format!(
        "{tool} version 9.1-wedeo-{} Copyright (c) 2026 Wedeo contributors\n\
         built with rustc (pure-Rust FFmpeg n9.1 compatible shim)\n\
         configuration: --enable-pure-rust --enable-wedeo-shim\n\
         libavutil      60. 26.100 / 60. 26.100\n\
         libavcodec     62. 28.100 / 62. 28.100\n\
         libavformat    62. 12.100 / 62. 12.100\n",
        env!("CARGO_PKG_VERSION")
    )
}

pub fn ffmpeg_bsfs_text(tool: &str) -> String {
    format!(
        "{}\
         Bitstream filters:\n\
         aac_adtstoasc\n\
         h264_mp4toannexb\n\
         hevc_mp4toannexb\n\
         mpeg4_unpack_bframes\n\
         vp9_superframe_split\n\
         null\n",
        ffmpeg_version_text(tool)
    )
}

pub fn ffmpeg_usage_text() -> String {
    "\
wedeo ffmpeg — Drop-in FFmpeg-compatible order-sensitive flag translator

Usage:
  wedeo ffmpeg [input-options] -i <input> [output-options] <output>
  (or symlink `ffmpeg` & `ffprobe` via `wedeo install-shim <dir>`)

Supported Flags:
  -layouts            List standard speaker layouts and ordering
  -ch_layout <layout> Declare input speakers before -i or select output speakers after -i
  -i <input>          Input file (repeatable for muxing; strips `file:` prefix)
  -map <spec>         Stream selection (e.g. `-map 0:v:0 -map 1:a:0`)
  -c:v / -c:a / -c    Codec selection (`copy`, `av1`, `pcm_s16le`, ...)
  -vn / -an / -sn     Disable video / audio / subtitle streams
  -ss / -t / -to      Trim start / duration / end time
  -s <WxH>            Scale video via SwsOpList
  -ar <hz> -ac <ch>   Resample / rematrix audio via AudioOpList
  -f <format>         Force output format (`mp4`, `matroska`, `webm`, `wav`, `ivf`)
  -metadata k=v       Attach container metadata tags
  -y / -n             Overwrite control
  -version            Print FFmpeg-compatible version header (for yt-dlp, etc.)
"
    .to_string()
}

// ---------------------------------------------------------------------------
pub(crate) fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String> {
    *idx += 1;
    args.get(*idx).cloned().ok_or_else(|| {
        Error::invalid_argument("ffmpeg", format!("option {flag} requires an argument"))
    })
}

fn parse_frame_limit(value: &str) -> Result<i64> {
    value
        .parse::<i64>()
        .map_err(|_| Error::invalid_argument("ffmpeg", format!("invalid frame count '{value}'")))
}

pub(crate) fn parse_editlist_bool(s: &str) -> Result<bool> {
    wedeo::core::parse_bool_option(s)
        .ok_or_else(|| Error::invalid_argument("mov", "invalid value for ignore_editlist"))
}

// libavutil/eval.c: av_strtod applies an SI prefix, optional binary i,
// and an optional eightfold B suffix before integer option conversion.
fn parse_probe_value(s: &str, minimum: i64) -> Option<i64> {
    let s = s.trim();
    if let Ok(n) = s.parse::<i64>() {
        return (n >= minimum).then_some(n);
    }
    let (text, factor) = s.strip_suffix('B').map_or((s, 1.0), |n| (n, 8.0));
    let (text, binary) = text.strip_suffix('i').map_or((text, false), |n| (n, true));
    let (number, scale) = match text.as_bytes().last()? {
        suffix @ (b'k' | b'K' | b'M' | b'G' | b'T' | b'P' | b'E' | b'm' | b'u' | b'n') => {
            let power = match suffix {
                b'k' | b'K' => 1,
                b'M' => 2,
                b'G' => 3,
                b'T' => 4,
                b'P' => 5,
                b'E' => 6,
                b'm' => -1,
                b'u' => -2,
                _ => -3,
            };
            (
                &text[..text.len() - 1],
                if binary { 1024_f64 } else { 1000_f64 }.powi(power),
            )
        }
        _ if binary => return None,
        _ => (text, 1.0),
    };
    let n = number.parse::<f64>().ok()? * scale * factor;
    (n >= minimum as f64 && n < i64::MAX as f64).then(|| n.round_ties_even() as i64)
}

fn parse_bitrate(s: &str) -> Result<i64> {
    let s = s.trim();
    if let Some(prefix) = s.strip_suffix('k').or_else(|| s.strip_suffix('K')) {
        let v = prefix
            .parse::<i64>()
            .map_err(|_| Error::invalid_argument("ffmpeg", format!("invalid bitrate '{s}'")))?;
        Ok(v.saturating_mul(1000))
    } else if let Some(prefix) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        let v = prefix
            .parse::<i64>()
            .map_err(|_| Error::invalid_argument("ffmpeg", format!("invalid bitrate '{s}'")))?;
        Ok(v.saturating_mul(1_000_000))
    } else {
        s.parse::<i64>()
            .map_err(|_| Error::invalid_argument("ffmpeg", format!("invalid bitrate '{s}'")))
    }
}

struct FfMetadata {
    tags: Vec<(String, String)>,
    chapters: Vec<Chapter>,
}

/// Parse an FFmpeg `;FFMETADATA1` sidecar file (used by `yt-dlp --embed-chapters`
/// and `--embed-metadata`). Returns `None` if `path` is not an FFMETADATA1 file.
fn try_parse_ffmetadata1(path: &str) -> Option<FfMetadata> {
    if !std::path::Path::new(path).is_file() {
        return None;
    }
    // Binary inputs can be arbitrarily large. Only read the complete sidecar
    // when its first buffered bytes could be the metadata signature.
    use std::io::{BufRead, BufReader, Read};
    let mut reader = BufReader::new(std::fs::File::open(path).ok()?);
    let prefix = reader.fill_buf().ok()?;
    let valid = match std::str::from_utf8(prefix) {
        Ok(s) => s,
        Err(e) if e.error_len().is_none() => {
            std::str::from_utf8(&prefix[..e.valid_up_to()]).ok()?
        }
        Err(_) => return None,
    };
    let line = valid.split('\n').next()?.trim_start();
    if !line.starts_with(";FFMETADATA")
        && (valid.contains('\n') || !";FFMETADATA".starts_with(line))
    {
        return None;
    }
    let mut text = String::new();
    reader.read_to_string(&mut text).ok()?;
    let first_line = text.lines().next()?.trim();
    if !first_line.starts_with(";FFMETADATA") {
        return None;
    }

    let mut global_tags = Vec::new();
    let mut chapters = Vec::new();
    let mut in_chapter = false;
    let mut tb = Rational::new(1, 1000);
    let mut start: Option<i64> = None;
    let mut end: Option<i64> = None;
    let mut chap_meta = Metadata::new();

    let flush_chapter = |chapters: &mut Vec<Chapter>,
                         tb: Rational,
                         start: &mut Option<i64>,
                         end: &mut Option<i64>,
                         chap_meta: &mut Metadata| {
        if let (Some(s), Some(e)) = (start.take(), end.take()) {
            let id = chapters.len() as i64 + 1;
            chapters.push(Chapter {
                id,
                start: Timestamp::new(s),
                end: Timestamp::new(e),
                time_base: tb,
                metadata: std::mem::take(chap_meta),
            });
        } else {
            *chap_meta = Metadata::new();
        }
    };

    for raw in text.lines().skip(1) {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if line.eq_ignore_ascii_case("[CHAPTER]") {
            if in_chapter {
                flush_chapter(&mut chapters, tb, &mut start, &mut end, &mut chap_meta);
            }
            in_chapter = true;
            tb = Rational::new(1, 1000);
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if in_chapter {
                flush_chapter(&mut chapters, tb, &mut start, &mut end, &mut chap_meta);
            }
            in_chapter = false;
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = unescape_ffmetadata(v);
        if in_chapter {
            match key {
                "TIMEBASE" => {
                    if let Some((n, d)) = val.split_once('/')
                        && let (Ok(num), Ok(den)) = (n.parse::<i32>(), d.parse::<i32>())
                        && den > 0
                    {
                        tb = Rational::new(num, den);
                    }
                }
                "START" => start = val.parse::<i64>().ok(),
                "END" => end = val.parse::<i64>().ok(),
                _ => chap_meta.set(key, &val),
            }
        } else {
            global_tags.push((key.to_string(), val));
        }
    }
    if in_chapter {
        flush_chapter(&mut chapters, tb, &mut start, &mut end, &mut chap_meta);
    }

    Some(FfMetadata {
        tags: global_tags,
        chapters,
    })
}

fn unescape_ffmetadata(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    other => out.push(other),
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn apng_input_option(
    options: &mut Option<wedeo::core::ApngOptions>,
    key: &str,
    value: &str,
) -> Result<()> {
    let opt = options.get_or_insert_with(Default::default);
    let rate = || {
        value
            .parse::<u32>()
            .ok()
            .filter(|&n| n <= i32::MAX as u32)
            .ok_or_else(|| Error::invalid_argument("apng", format!("invalid {key} value")))
    };
    match key {
        "-default_fps" => opt.default_fps = rate()?,
        "-max_fps" => opt.max_fps = rate()?,
        _ => {
            return Err(Error::invalid_argument(
                "apng",
                "unknown animation input option",
            ));
        }
    }
    Ok(())
}

pub(crate) fn animation_bool(value: &str) -> Result<bool> {
    match value {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        _ => Err(Error::invalid_argument(
            "animation",
            "expected boolean input option",
        )),
    }
}
pub(crate) fn webp_input_option(
    options: &mut Option<wedeo::core::WebpOptions>,
    key: &str,
    value: &str,
) -> Result<()> {
    let o = options.get_or_insert_with(Default::default);
    let ms = |max| {
        value
            .parse::<u32>()
            .ok()
            .filter(|&x| x <= max)
            .ok_or_else(|| Error::invalid_argument("webp_anim", format!("invalid {key}")))
    };
    match key {
        "-usebgcolor" => o.use_background = animation_bool(value)?,
        "-min_delay" => o.min_delay = ms(60000)?,
        "-max_webp_delay" => o.max_delay = ms(0xffffff)?,
        "-default_delay" => o.default_delay = ms(60000)?,
        _ => {
            return Err(Error::invalid_argument(
                "webp_anim",
                "unknown WebP timing option",
            ));
        }
    }
    Ok(())
}
