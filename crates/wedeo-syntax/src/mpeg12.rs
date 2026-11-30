//! MPEG video start codes and sequence geometry (ISO/IEC 11172-2 and H.262).
use wedeo_core::{BitReader, Error, PixelLayout, Result, VideoStreamParams};

/// Find the earliest Annex B start code (`00 00 01` or `00 00 00 01`) at or after `from`.
///
/// Returns `Some((start_code_offset, start_code_len))` where `start_code_len` is `3` or `4`.
pub fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    if data.len() < from.saturating_add(3) {
        return None;
    }
    let mut i = from + 2;
    while i < data.len() {
        if data[i] == 0x01 && data[i - 1] == 0x00 && data[i - 2] == 0x00 {
            if i >= from + 3 && data[i - 3] == 0x00 {
                return Some((i - 3, 4));
            }
            return Some((i - 2, 3));
        }
        if data[i] > 0x01 {
            // Skip ahead: neither `data[i]` nor `data[i-1]` can be the two leading zeros
            // of a start code ending at `i + 1` or `i + 2`.
            i += 3;
        } else {
            i += 1;
        }
    }
    None
}

/// Start-code offset and bytes beginning with the one-byte code; this
/// iterator never consumes the container packet or strips slice data.
pub fn units(data: &[u8]) -> impl Iterator<Item = (usize, &[u8])> {
    let mut cursor = 0;
    std::iter::from_fn(move || {
        let (start, prefix) = find_start_code(data, cursor)?;
        let header = start + prefix;
        if header >= data.len() {
            return None;
        }
        cursor = header + 1;
        Some((header - 3, &data[header..]))
    })
}

#[derive(Default)]
pub struct SequenceSignal {
    base: Option<(u32, u32)>,
    pub size: Option<(u32, u32, PixelLayout)>,
}
impl SequenceSignal {
    pub fn observe(&mut self, code: &[u8]) -> Result<()> {
        match code {
            [0xb3, rest @ ..] => {
                let mut bits = BitReader::new(rest);
                let w = bits.read_bits(12)?;
                let h = bits.read_bits(12)?;
                self.base = Some((w, h));
                self.size = Some((w, h, PixelLayout::YUV420P));
            }
            [0xb5, first, ..] if first >> 4 == 1 => {
                let (w, h) = self.base.ok_or_else(|| {
                    Error::invalid_data("mpegvideo", "extension without sequence header")
                })?;
                let mut bits = BitReader::new(&code[1..]);
                bits.skip_bits(13)?;
                let layout = match bits.read_bits(2)? {
                    1 => PixelLayout::YUV420P,
                    2 => PixelLayout::YUV422P,
                    3 => PixelLayout::YUV444P,
                    _ => return Err(Error::invalid_data("mpegvideo", "invalid chroma format")),
                };
                self.size = Some((
                    w | (bits.read_bits(2)? << 12),
                    h | (bits.read_bits(2)? << 12),
                    layout,
                ));
            }
            _ => return Ok(()),
        }
        if self
            .size
            .is_some_and(|(w, h, _)| u64::from(w) * u64::from(h) > 32 * 1024 * 1024)
        {
            return Err(Error::unsupported(
                "mpegvideo",
                "picture exceeds 32 megapixels",
            ));
        }
        Ok(())
    }
    pub fn refine(v: &mut VideoStreamParams, data: &[u8]) {
        let mut signal = Self::default();
        for (_, unit) in units(data) {
            if unit[0] == 0 {
                break;
            }
            if signal.observe(unit).is_err() {
                return;
            }
        }
        if let Some((w, h, layout)) = signal.size
            && w > 0
            && h > 0
        {
            v.width = w;
            v.height = h;
            v.layout = layout;
        }
    }
}

/// Distinguish an MPEG-1 sequence inside a transport PID signalled as MPEG-2.
pub fn coded_codec(data: &[u8]) -> Option<wedeo_core::CodecId> {
    let mut sequence = false;
    for (_, u) in units(data) {
        match u[0] {
            0xb3 => sequence = true,
            0xb5 if sequence && u.get(1).is_some_and(|b| b >> 4 == 1) => {
                return Some(wedeo_core::CodecId::Mpeg2video);
            }
            0 if sequence => return Some(wedeo_core::CodecId::Mpeg1video),
            0 => break,
            _ => {}
        }
    }
    None
}

/// MPEG elementary pictures are bounded by slice start codes. Sequence and GOP
/// headers after a picture belong to the following access unit.
pub struct Elementary<const MPEG2: bool> {
    rate: Option<wedeo_core::Rational>,
}
impl<const MPEG2: bool> Default for Elementary<MPEG2> {
    fn default() -> Self {
        Self { rate: None }
    }
}

fn picture_rate(code: u8) -> Option<wedeo_core::Rational> {
    let (n, d) = match code & 15 {
        1 => (24000, 1001),
        2 => (24, 1),
        3 => (25, 1),
        4 => (30000, 1001),
        5 => (30, 1),
        6 => (50, 1),
        7 => (60000, 1001),
        8 => (60, 1),
        _ => return None,
    };
    Some(wedeo_core::Rational::new(n, d))
}

impl<const MPEG2: bool> crate::raw::ElementaryFramer for Elementary<MPEG2> {
    fn format_name(&self) -> &'static str {
        if MPEG2 { "mpeg2video" } else { "mpeg1video" }
    }
    fn codec_id(&self) -> wedeo_core::CodecId {
        if MPEG2 {
            wedeo_core::CodecId::Mpeg2video
        } else {
            wedeo_core::CodecId::Mpeg1video
        }
    }
    fn initial_params(&self) -> wedeo_core::StreamParams {
        wedeo_core::StreamParams::Video(VideoStreamParams::new(0, 0, PixelLayout::YUV420P))
    }
    fn default_time_base(&self) -> wedeo_core::Rational {
        wedeo_core::Rational::new(1, 1_200_000)
    }
    fn probe(head: &[u8]) -> u8 {
        let mut sequence = false;
        let mut extension = false;
        for (_, u) in units(head) {
            match u[0] {
                0xb9..=0xff => return 0, // system/program-stream packet headers
                0xb3 if u.len() >= 9 => sequence = picture_rate(u[4]).is_some() && u[7] & 0x20 != 0,
                0xb5 if sequence && u.get(1).is_some_and(|b| b >> 4 == 1) => extension = true,
                0 if sequence
                    && extension == MPEG2
                    && u.len() >= 3
                    && matches!((u[2] >> 3) & 7, 1..=4) =>
                {
                    return 99;
                }
                _ => {}
            }
        }
        if sequence && extension == MPEG2 {
            70
        } else {
            0
        }
    }
    fn next_unit(&mut self, buf: &[u8], eof: bool) -> Result<crate::raw::FrameStep> {
        use crate::raw::{FrameParams, FrameStep};
        let mut slice = false;
        let mut picture = false;
        let mut key = false;
        let mut end = None;
        for (offset, u) in units(buf) {
            match u[0] {
                1..=0xaf => slice = true,
                0xb7 if slice => {
                    end = Some(offset + 4);
                    break;
                }
                _ if slice => {
                    end = Some(offset);
                    break;
                }
                0 if u.len() >= 3 => {
                    picture = true;
                    key = matches!((u[2] >> 3) & 7, 1 | 4);
                }
                _ => {}
            }
        }
        let Some(end) = end.or_else(|| eof.then_some(buf.len())) else {
            return Ok(FrameStep::NeedMore);
        };
        if !picture && slice {
            // A system stream may start in the middle of a picture. Keep its
            // transport bytes for packet reporting; the decoder needs a sequence
            // header and a full picture before it can produce output.
            return Ok(FrameStep::Emit {
                range: 0..end,
                consume: end,
                is_key: false,
                params: None,
            });
        }
        if !picture || !slice {
            return Err(Error::invalid_data(
                "mpegvideo",
                "access unit lacks a picture or slices",
            ));
        }
        let mut signal = SequenceSignal::default();
        for (_, u) in units(&buf[..end]) {
            if u[0] == 0 {
                break;
            }
            signal.observe(u)?;
            if u[0] == 0xb3 && u.len() > 4 {
                self.rate = picture_rate(u[4]);
            }
            if u[0] == 0xb5
                && u.len() >= 7
                && u[1] >> 4 == 1
                && let Some(base) = self.rate
            {
                self.rate = Some(wedeo_core::Rational::new(
                    base.num * (1 + i32::from((u[6] >> 5) & 3)),
                    base.den * (1 + i32::from(u[6] & 31)),
                ));
            }
        }
        let stream_params = signal.size.map(|(w, h, l)| {
            let mut v = VideoStreamParams::new(w, h, l);
            if let Some(r) = self.rate {
                v.avg_frame_rate = r;
            }
            wedeo_core::StreamParams::Video(v)
        });
        let duration = self
            .rate
            .map(|r| wedeo_core::rescale(1_200_000, i64::from(r.den), i64::from(r.num)));
        Ok(FrameStep::Emit {
            range: 0..end,
            consume: end,
            is_key: key,
            params: Some(FrameParams {
                duration,
                stream_params,
                time_base: None,
            }),
        })
    }
    fn reset(&mut self) {
        self.rate = None;
    }
}
