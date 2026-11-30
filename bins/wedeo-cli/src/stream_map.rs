//! Ordered stream specifiers. FFmpeg appends positive matches and disables
//! previously selected matches for a negative map (fftools/ffmpeg_opt.c).
use wedeo::core::{ContainerHeader, Error, MediaType, Result, TrackDescriptor, TrackDisposition};

pub(crate) fn output_option<'a>(
    opts: &'a [(String, String)],
    key: &str,
    stream: u32,
    kind: &str,
    ordinal: usize,
) -> Option<&'a str> {
    let index = format!("{key}:{stream}");
    let media = format!("{key}:{kind}");
    let specific = format!("{media}:{ordinal}");
    opts.iter()
        .rev()
        .find(|(k, _)| k == key || k == &index || k == &media || k == &specific)
        .map(|(_, s)| s.as_str())
}

/// Encoders accepting packed samples also accept the matching planar format
/// for a single channel (libavcodec/encode.c).
pub(crate) fn packed_sample_format(
    opts: &[(String, String)],
    track: wedeo::TrackId,
    ordinal: usize,
    channels: u32,
    supported: &[wedeo::SampleFormat],
) -> Result<Option<wedeo::SampleFormat>> {
    output_option(opts, "sample_fmt", track.0, "a", ordinal)
        .map(|name| {
            supported
                .iter()
                .copied()
                .find(|format| {
                    format.name() == name || channels == 1 && format.planar().name() == name
                })
                .ok_or_else(|| {
                    Error::invalid_argument(
                        "ffmpeg/codec",
                        format!("unsupported sample format {name}"),
                    )
                })
        })
        .transpose()
}

/// These Wedeo muxers accept exactly one audio stream.
pub(crate) fn single_audio_output(format: &str) -> bool {
    matches!(
        format,
        "wav"
            | "au"
            | "aiff"
            | "caf"
            | "ac3"
            | "eac3"
            | "mp2"
            | "mp3"
            | "adts"
            | "latm"
            | "flac"
            | "wv"
    ) || wedeo::formats::wav::raw_pcm::RawPcm::named(format).is_some()
}

pub(crate) fn selection_probe(format: &str, rules: &[Rule]) -> Option<wedeo::core::ProbeLimits> {
    (single_audio_output(format) && rules.iter().all(|r| r.optional)).then(Default::default)
}

/// Prefer streams with packet data. FFmpeg uses DEFAULT to break ties within
/// an input before comparing channel counts across files. Earlier indices win ties.
pub(crate) fn best_audio<'a>(
    headers: impl IntoIterator<Item = (usize, &'a ContainerHeader)>,
) -> Option<(usize, usize)> {
    use std::cmp::Reverse;
    headers
        .into_iter()
        .filter_map(|(file, header)| {
            header
                .tracks
                .iter()
                .enumerate()
                .filter_map(|(port, t)| {
                    let channels = t.params.audio()?.channel_layout.nb_channels;
                    let default = t.disposition.contains(TrackDisposition::DEFAULT);
                    Some((
                        t.packet_presence.unwrap_or(true),
                        default,
                        channels,
                        Reverse(port),
                    ))
                })
                .max()
                .map(|(present, _, channels, port)| (present, channels, Reverse(file), port))
        })
        .max()
        .map(|(_, _, Reverse(file), Reverse(port))| (file, port))
}

#[derive(Debug, Clone)]
pub(crate) struct Rule {
    input: usize,
    group: Option<usize>,
    kind: Option<MediaType>,
    exclude_art: bool,
    index: Option<usize>,
    tag: Option<(String, Option<String>)>,
    remove: bool,
    optional: bool,
    original: String,
}
impl Rule {
    pub fn parse(spec: &str) -> Result<Self> {
        Self::parse_spec(spec, true)
    }

    pub(crate) fn for_codec_option(name: &str) -> Result<Self> {
        // An AVOption selector is local to its file group; the trailing '?'
        // syntax belongs to -map and is literal in metadata values here.
        let file_spec = name
            .split_once(':')
            .map_or_else(|| "0".to_owned(), |(_, suffix)| format!("0:{suffix}"));
        Self::parse_spec(&file_spec, false).map_err(|_| {
            Error::invalid_argument("ffmpeg/codec", format!("invalid stream selector in {name}"))
        })
    }

    fn parse_spec(spec: &str, allow_optional: bool) -> Result<Self> {
        let bad = || Error::invalid_argument("ffmpeg", format!("unsupported stream map '{spec}'"));
        let remove = spec.starts_with('-');
        let optional = allow_optional && spec.ends_with('?');
        let body = spec.trim_start_matches('-');
        let body = if optional {
            body.trim_end_matches('?')
        } else {
            body
        };
        let mut parts = body.split(':').peekable();
        let input = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
        let group = if parts.peek().copied() == Some("g") {
            parts.next();
            Some(parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?)
        } else {
            None
        };
        let exclude_art = parts.peek().copied() == Some("V");
        let kind = match parts.peek().copied() {
            Some("a") => Some(MediaType::Audio),
            Some("v" | "V") => Some(MediaType::Video),
            Some("s") => Some(MediaType::Subtitle),
            Some("d") => Some(MediaType::Data),
            Some("t") => Some(MediaType::Attachment),
            _ => None,
        };
        if kind.is_some() {
            parts.next();
        }
        let mut index = None;
        let mut tag = None;
        match parts.next() {
            None => {}
            Some("m") => {
                let name = parts
                    .next()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(bad)?
                    .to_string();
                let value = parts.next().map(str::to_string);
                tag = Some((name, value));
            }
            Some(n) => index = Some(n.parse::<usize>().map_err(|_| bad())?),
        }
        if parts.next().is_some() {
            return Err(bad());
        }
        Ok(Self {
            input,
            group,
            kind,
            exclude_art,
            index,
            tag,
            remove,
            optional,
            original: spec.to_string(),
        })
    }
    pub(crate) fn matching_ports<'a>(
        &'a self,
        header: &'a ContainerHeader,
        visible: usize,
    ) -> impl Iterator<Item = usize> + 'a {
        let (skip, count) = self.index.map_or((0, usize::MAX), |index| (index, 1));
        header
            .tracks
            .iter()
            .take(visible)
            .enumerate()
            .filter(move |(_, track)| {
                self.matches(track)
                    && self.group.is_none_or(|index| {
                        if let Some(grid) = header.image_grids.get(index) {
                            return grid.tiles.contains(&track.id);
                        }
                        if index != header.image_grids.len() {
                            return false;
                        }
                        header.image_presentation.as_ref().is_some_and(|p| {
                            p.alpha.as_ref().is_some_and(|a| {
                                [&p.color, a]
                                    .into_iter()
                                    .any(|g| !g.tiled && g.tiles.contains(&track.id))
                            })
                        })
                    })
            })
            .map(|(port, _)| port)
            .skip(skip)
            .take(count)
    }

    fn matches(&self, t: &TrackDescriptor) -> bool {
        if self.exclude_art && t.disposition.contains(TrackDisposition::ATTACHED_PIC) {
            return false;
        }
        if self.kind.is_some_and(|k| t.params.media_type() != k) {
            return false;
        }
        let Some((name, wanted)) = &self.tag else {
            return true;
        };
        let value = if name.eq_ignore_ascii_case("language") {
            t.language.as_deref().or_else(|| t.metadata.get(name))
        } else {
            t.metadata.get(name)
        };
        value.is_some_and(|v| wanted.as_ref().is_none_or(|s| v == s))
    }
}
/// None means every explicit match was optional and absent: automatic selection
/// remains in effect. An explicit removal of all selected streams stays empty.
pub(crate) fn resolve<'a>(
    rules: &[Rule],
    headers: impl IntoIterator<Item = &'a ContainerHeader>,
) -> Result<Option<Vec<(usize, usize)>>> {
    Ok(ordered(rules, headers)?.map(|items| items.into_iter().map(|(_, i, p)| (i, p)).collect()))
}
/// Keep the originating map position so a filtered output can be interleaved
/// with ordinary source maps, even after a subsequent negative selection.
pub(crate) fn ordered<'a>(
    rules: &[Rule],
    headers: impl IntoIterator<Item = &'a ContainerHeader>,
) -> Result<Option<Vec<(usize, usize, usize)>>> {
    ordered_enabled(rules, headers, |_, _| true)
}

pub(crate) fn ordered_enabled<'a>(
    rules: &[Rule],
    headers: impl IntoIterator<Item = &'a ContainerHeader>,
    enabled: impl Fn(usize, &TrackDescriptor) -> bool,
) -> Result<Option<Vec<(usize, usize, usize)>>> {
    if rules.is_empty() {
        return Ok(None);
    }
    let headers: Vec<_> = headers.into_iter().collect();
    let mut out = Vec::new();
    let mut matched = false;
    for (position, rule) in rules.iter().enumerate() {
        let header = headers.get(rule.input).ok_or_else(|| {
            Error::invalid_argument("ffmpeg", format!("invalid input index {}", rule.input))
        })?;
        let mut selection: Vec<_> = rule
            .matching_ports(header, header.tracks.len())
            .map(|port| (rule.input, port))
            .collect();
        if rule.remove {
            // A negative map operates on preceding output mappings. FFmpeg
            // accepts a no-op removal when a preceding map exists.
            out.retain(|&(_, i, p)| !selection.contains(&(i, p)));
            if matched {
                continue;
            }
        } else if !selection.is_empty() {
            selection.retain(|&(file, port)| enabled(file, &header.tracks[port]));
            if selection.is_empty() {
                if rule.optional {
                    continue;
                }
                return Err(Error::not_found(
                    "ffmpeg",
                    format!("stream map '{}' matches disabled streams", rule.original),
                ));
            }
            matched = true;
            out.extend(selection.into_iter().map(|(i, p)| (position, i, p)));
            continue;
        }
        if !rule.optional {
            return Err(Error::not_found(
                "ffmpeg",
                format!("stream map '{}' matches no streams", rule.original),
            ));
        }
    }
    Ok(matched.then_some(out))
}

fn output_selector(selector: &str) -> Result<Rule> {
    if selector.is_empty() {
        Rule::parse("0?")
    } else {
        Rule::parse(&format!("0:{selector}?"))
    }
}

/// Apply the last matching option to the inherited flags, like set_dispositions.
pub(crate) fn apply_dispositions(
    header: &mut ContainerHeader,
    options: &[(String, String)],
) -> Result<()> {
    let mut values = vec![None; header.tracks.len()];
    for (key, value) in options {
        let (name, selector) = key.split_once(':').unwrap_or((key, ""));
        if name == "disposition" {
            let rule = output_selector(selector)?;
            for (_, index) in resolve(&[rule], [&*header])?.unwrap_or_default() {
                values[index] = Some(value);
            }
        }
    }
    if values.iter().any(Option::is_some) {
        for (t, v) in header.tracks.iter_mut().zip(values) {
            if let Some(v) = v {
                t.disposition = parse_disposition(t.disposition, v)?;
            }
        }
    } else {
        for kind in [MediaType::Audio, MediaType::Video, MediaType::Subtitle] {
            let tracks = || {
                header
                    .tracks
                    .iter()
                    .filter(|t| t.params.media_type() == kind)
            };
            if tracks().count() > 1
                && !tracks().any(|t| t.disposition.contains(TrackDisposition::DEFAULT))
                && let Some(t) = header.tracks.iter_mut().find(|t| {
                    t.params.media_type() == kind
                        && !t.disposition.contains(TrackDisposition::ATTACHED_PIC)
                })
            {
                t.disposition.insert(TrackDisposition::DEFAULT);
            }
        }
    }
    Ok(())
}

fn parse_disposition(mut current: TrackDisposition, mut value: &str) -> Result<TrackDisposition> {
    const FLAGS: &[(&str, u32, TrackDisposition)] = &[
        ("default", 1, TrackDisposition::DEFAULT),
        ("dub", 2, TrackDisposition::DUB),
        ("original", 4, TrackDisposition::ORIGINAL),
        ("captions", 1 << 16, TrackDisposition::CAPTIONS),
        ("descriptions", 1 << 17, TrackDisposition::DESCRIPTIONS),
        ("comment", 8, TrackDisposition::COMMENTARY),
        ("forced", 64, TrackDisposition::FORCED),
        ("hearing_impaired", 128, TrackDisposition::HEARING_IMPAIRED),
        ("visual_impaired", 256, TrackDisposition::VISUAL_IMPAIRED),
        ("attached_pic", 1024, TrackDisposition::ATTACHED_PIC),
    ];
    while !value.is_empty() {
        let op = value.as_bytes()[0];
        if matches!(op, b'+' | b'-') {
            value = &value[1..];
        }
        let (name, rest) = value.split_at(value.find(['+', '-']).unwrap_or(value.len()));
        let flag = if name == "none" {
            TrackDisposition::empty()
        } else if let Some((_, _, flag)) = FLAGS.iter().find(|(key, _, _)| *key == name) {
            *flag
        } else {
            let bad =
                || Error::invalid_argument("ffmpeg", format!("unsupported disposition '{name}'"));
            let bits = if let Some(hex) = name.strip_prefix("0x") {
                u32::from_str_radix(hex, 16)
            } else {
                name.parse::<u32>()
            }
            .map_err(|_| bad())?;
            let mut unknown = bits;
            let mut flags = TrackDisposition::empty();
            for &(_, bit, flag) in FLAGS {
                if bits & bit != 0 {
                    flags |= flag;
                    unknown &= !bit;
                }
            }
            if unknown != 0 {
                return Err(bad());
            }
            flags
        };
        match op {
            b'+' => current.insert(flag),
            b'-' => current.remove(flag),
            _ => current = flag,
        }
        value = rest;
    }
    Ok(current)
}

/// Output stream metadata is evaluated after mapping, in command-line order.
#[derive(Clone, Debug)]
pub(crate) struct StreamTag {
    streams: Rule,
    key: String,
    value: String,
}
impl StreamTag {
    pub fn parse(selector: &str, assignment: &str) -> Result<Self> {
        let (key, value) = assignment.split_once('=').ok_or_else(|| {
            Error::invalid_argument("ffmpeg", "expected key=value for stream metadata")
        })?;
        Ok(Self {
            streams: output_selector(selector)?,
            key: key.to_owned(),
            value: value.to_owned(),
        })
    }
    pub fn apply(&self, header: &mut ContainerHeader) -> Result<()> {
        let selected =
            resolve(std::slice::from_ref(&self.streams), [&*header])?.unwrap_or_default();
        for (_, i) in selected {
            let t = &mut header.tracks[i];
            if self.key.eq_ignore_ascii_case("language") {
                t.language = (!self.value.is_empty()).then(|| self.value.clone());
            }
            if self.value.is_empty() {
                t.metadata.remove(&self.key);
            } else {
                t.metadata.set(&self.key, &self.value);
            }
        }
        Ok(())
    }
}
