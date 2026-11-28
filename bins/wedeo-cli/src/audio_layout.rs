//! FFmpeg file-group and stream selection for channel layouts.
use wedeo::core::ChannelOrder;
use wedeo::{ChannelLayout, CodecId, ContainerHeader, Error, Result, StreamParams};

#[derive(Clone, Copy, Debug)]
enum Stream {
    All,
    Absolute(usize),
    Audio(usize),
}

impl Stream {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "" | "a" => Ok(Self::All),
            _ => {
                let (idx, audio) = s.strip_prefix("a:").map_or((s, false), |n| (n, true));
                let n = idx.parse().map_err(|_| {
                    Error::invalid_argument(
                        "ffmpeg",
                        format!("invalid layout stream selector '{s}'"),
                    )
                })?;
                Ok(if audio {
                    Self::Audio(n)
                } else {
                    Self::Absolute(n)
                })
            }
        }
    }
    fn matches(self, stream: usize, audio: usize) -> bool {
        match self {
            Self::All => true,
            Self::Absolute(n) => n == stream,
            Self::Audio(n) => n == audio,
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct LayoutOptions {
    labels: Vec<(Stream, ChannelLayout)>,
    guess_limits: Vec<(Stream, u32)>,
}
impl LayoutOptions {
    pub fn has_layout_override(&self) -> bool {
        !self.labels.is_empty()
    }

    pub fn set(&mut self, key: &str, selector: &str, value: &str) -> Result<()> {
        let stream = Stream::parse(selector)?;
        if key == "guess_layout_max" {
            self.guess_limits.push((
                stream,
                value.parse().map_err(|_| {
                    Error::invalid_argument("ffmpeg", "invalid channel layout guess limit")
                })?,
            ));
        } else {
            self.labels.push((
                stream,
                ChannelLayout::parse(value).ok_or_else(|| {
                    Error::invalid_argument("ffmpeg", format!("invalid channel layout '{value}'"))
                })?,
            ));
        }
        Ok(())
    }
    pub fn specified(&self) -> bool {
        !self.labels.is_empty() || self.has_guess_limit()
    }
    pub fn has_guess_limit(&self) -> bool {
        !self.guess_limits.is_empty()
    }
    pub fn last_declared(&self) -> Option<&ChannelLayout> {
        self.labels.last().map(|(_, layout)| layout)
    }
    pub fn selected(&self, stream: usize, audio: usize) -> Option<&ChannelLayout> {
        self.labels
            .iter()
            .rev()
            .find(|(s, _)| s.matches(stream, audio))
            .map(|(_, l)| l)
    }
    pub fn apply_input(&self, header: &mut ContainerHeader) -> Result<()> {
        let mut ordinal = 0;
        for (stream, t) in header.tracks.iter_mut().enumerate() {
            let StreamParams::Audio(params) = &mut t.params else {
                continue;
            };
            let current = &mut params.channel_layout;
            // These decoders establish their speaker order from coded
            // elements or a codec header after FFmpeg applies input options.
            let coded = matches!(
                t.codec_id,
                CodecId::Aac
                    | CodecId::Alac
                    | CodecId::Ac3
                    | CodecId::Eac3
                    | CodecId::Opus
                    | CodecId::Vorbis
                    | CodecId::Mp2
                    | CodecId::Mp3
                    | CodecId::WavPack
            );
            if let Some(wanted) = self.selected(stream, ordinal) {
                if current.nb_channels != 0 && current.nb_channels != wanted.nb_channels {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        format!(
                            "input stream {stream} has {} channels, requested layout has {}",
                            current.nb_channels, wanted.nb_channels
                        ),
                    ));
                }
                if !coded || current.nb_channels == 0 {
                    current.clone_from(wanted);
                    params.channel_layout_is_guess = false;
                }
            } else if !coded
                && (current.order == ChannelOrder::Unspec || params.channel_layout_is_guess)
            {
                let max = self
                    .guess_limits
                    .iter()
                    .rev()
                    .find(|(s, _)| s.matches(stream, ordinal))
                    .map_or(u32::MAX, |(_, v)| *v);
                let count = current.nb_channels;
                *current = (count <= max)
                    .then(|| ChannelLayout::standard_for_count(count))
                    .flatten()
                    .unwrap_or_else(|| ChannelLayout::unspec(count));
            }
            ordinal += 1;
        }
        Ok(())
    }
}
