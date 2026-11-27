//! Ordered stream specifiers. FFmpeg appends positive matches and disables
//! previously selected matches for a negative map (fftools/ffmpeg_opt.c).
use wedeo::core::{ContainerHeader, Error, MediaType, Result, TrackDescriptor};
#[derive(Debug, Clone)]
pub(crate) struct Rule {
    input: usize,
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
        let bad = || Error::invalid_argument("ffmpeg", format!("unsupported stream map '{spec}'"));
        let remove = spec.starts_with('-');
        let optional = spec.ends_with('?');
        let mut parts = spec
            .trim_start_matches('-')
            .trim_end_matches('?')
            .split(':')
            .peekable();
        let input = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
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
            kind,
            exclude_art,
            index,
            tag,
            remove,
            optional,
            original: spec.to_string(),
        })
    }
    fn matches(&self, t: &TrackDescriptor) -> bool {
        if self.exclude_art
            && t.disposition
                .contains(wedeo::core::TrackDisposition::ATTACHED_PIC)
        {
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
        let mut candidates = header
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| rule.matches(t))
            .map(|(i, _)| (rule.input, i));
        let selection: Vec<_> = if let Some(index) = rule.index {
            candidates.nth(index).into_iter().collect()
        } else {
            candidates.collect()
        };
        if rule.remove {
            let before = out.len();
            out.retain(|&(_, i, p)| !selection.contains(&(i, p)));
            if out.len() != before {
                matched = true;
                continue;
            }
        } else if !selection.is_empty() {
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
        let map = if selector.is_empty() {
            "0?".to_owned()
        } else {
            format!("0:{selector}?")
        };
        Ok(Self {
            streams: Rule::parse(&map)?,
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
