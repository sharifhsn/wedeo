//! Frame headers for MPEG audio carried under PMT types 0x03 and 0x04.
//! The PMT identifies the family; the layer and geometry come from the AU.
use super::{bad, unsupported};
use wedeo_core::*;
use wedeo_syntax::raw::{ElementaryFramer, FrameParams, FrameStep};

pub(crate) struct Geometry {
    pub codec: CodecId,
    pub bytes: usize,
    pub samples: u32,
    pub rate: u32,
    pub channels: u32,
    pub bitrate: i64,
}
pub(crate) fn header(data: &[u8]) -> Result<Geometry> {
    let b = data
        .get(..4)
        .ok_or_else(|| bad("short MPEG audio header"))?;
    match (b[1] >> 1) & 3 {
        2 => {
            let h = oxideav_mp2::FrameHeader::parse_tolerant(b).map_err(|e| bad(e.to_string()))?;
            Ok(Geometry {
                codec: CodecId::Mp2,
                bytes: h.frame_size_bytes(),
                samples: 1152,
                rate: h.sample_rate,
                channels: h.channels() as u32,
                bitrate: i64::from(h.bit_rate),
            })
        }
        1 => {
            let h = rusty_mp3::header::FrameHeader::parse(b.try_into().unwrap())
                .map_err(|e| bad(e.to_string()))?;
            Ok(Geometry {
                codec: CodecId::Mp3,
                bytes: h.frame_size(),
                samples: h.version.samples_per_frame() as u32,
                rate: h.sample_rate,
                channels: h.channel_mode.channels() as u32,
                bitrate: 1000 * i64::from(h.bitrate_kbps),
            })
        }
        3 => Err(unsupported("MPEG layer I transport audio")),
        _ => Err(bad("invalid MPEG audio layer")),
    }
}
#[derive(Default)]
pub(crate) struct MpegAudio {
    signal: Option<(CodecId, u32, u32)>,
}
impl ElementaryFramer for MpegAudio {
    fn format_name(&self) -> &'static str {
        "mpa"
    }
    fn codec_id(&self) -> CodecId {
        self.signal.map_or(CodecId::Mp2, |v| v.0)
    }
    fn initial_params(&self) -> StreamParams {
        StreamParams::Audio(AudioStreamParams::new(
            0,
            SampleFormat::F32,
            ChannelLayout::unspec(0),
        ))
    }
    fn probe(_: &[u8]) -> u8 {
        0
    }
    fn next_unit(&mut self, b: &[u8], eof: bool) -> Result<FrameStep> {
        if b.len() < 4 {
            return Ok(FrameStep::NeedMore);
        }
        // An MPEG audio PES can start mid-frame when joining a recording.
        // FFmpeg's parser retains those bytes on the first reported packet.
        // They must not prevent unrelated video tracks from being opened.
        let (prefix, h) = if self.signal.is_none() && (b[0] != 0xff || b[1] & 0xe0 != 0xe0) {
            const LIMIT: usize = 64 * 1024;
            let found = b.windows(4).take(LIMIT).enumerate().find_map(|(i, bytes)| {
                if bytes[0] != 0xff || bytes[1] & 0xe0 != 0xe0 {
                    return None;
                }
                let h = header(bytes).ok()?;
                (h.bytes >= 4 && i + h.bytes <= b.len()).then_some((i, h))
            });
            match found {
                Some(v) => v,
                None if !eof && b.len() < LIMIT => return Ok(FrameStep::NeedMore),
                None => return Err(bad("no MPEG audio sync before discovery limit or EOF")),
            }
        } else {
            (0, header(b)?)
        };
        if h.bytes < 4 {
            return Err(bad("invalid MPEG audio frame size"));
        }
        if b.len() < prefix + h.bytes {
            return Ok(FrameStep::NeedMore);
        }
        let key = (h.codec, h.rate, h.channels);
        if self.signal.is_some_and(|v| v != key) {
            return Err(unsupported("MPEG audio configuration changed within a PID"));
        }
        let stream_params = if self.signal.is_none() {
            let mut a = AudioStreamParams::new(
                h.rate,
                SampleFormat::F32,
                ChannelLayout::default_for_count(h.channels),
            );
            a.frame_size = h.samples;
            a.bit_rate = h.bitrate;
            Some(StreamParams::Audio(a))
        } else {
            None
        };
        self.signal = Some(key);
        Ok(FrameStep::Emit {
            range: 0..prefix + h.bytes,
            consume: prefix + h.bytes,
            is_key: true,
            params: Some(FrameParams {
                duration: Some(i64::from(h.samples)),
                time_base: Some(Rational::new(1, h.rate as i32)),
                stream_params,
            }),
        })
    }
    fn reset(&mut self) {
        self.signal = None;
    }
}
