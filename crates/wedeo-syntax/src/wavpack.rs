//! Raw WavPack block boundaries and Matroska A_WAVPACK4 packet framing.
//! Mirrors libavformat/wv.c and the Matroska packet converters.

use oxideav_wavpack as wv;
use wedeo_core::{ChannelLayout, Error, Result, SampleFormat};

pub const HEADER: usize = 32;
const FIRST: u32 = 1 << 11;
const LAST: u32 = 1 << 12;
pub const MAX_BLOCK_SIZE: u32 = 1 << 20; // FFmpeg WV_BLOCK_LIMIT, excluding the first 8 bytes
pub const MAX_SAMPLES: u32 = 150000; // FFmpeg WV_MAX_SAMPLES

#[derive(Clone, Copy)]
pub struct Header {
    pub len: usize,
    pub version: u16,
    pub total: u32,
    pub index: u32,
    pub frames: u32,
    pub flags: u32,
}
impl Header {
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < HEADER || !data.starts_with(b"wvpk") {
            return Err(bad());
        }
        let size = word(&data[4..]);
        let version = u16::from_le_bytes([data[8], data[9]]);
        let frames = word(&data[20..]);
        if !(24..=MAX_BLOCK_SIZE).contains(&size)
            || !(0x402..=0x410).contains(&version)
            || frames > MAX_SAMPLES
        {
            return Err(bad());
        }
        Ok(Self {
            len: size as usize + 8,
            version,
            total: word(&data[12..]),
            index: word(&data[16..]),
            frames,
            flags: word(&data[24..]),
        })
    }
    pub fn bytes_per_sample(self) -> u32 {
        1 + (self.flags & 3)
    }
    pub fn sample_format(self) -> SampleFormat {
        if self.flags & 0x80 != 0 {
            SampleFormat::F32
        } else if self.bytes_per_sample() <= 2 {
            SampleFormat::S16
        } else {
            SampleFormat::S32
        }
    }
    pub fn first(self) -> bool {
        self.flags & FIRST != 0
    }
    pub fn last(self) -> bool {
        self.flags & LAST != 0
    }
    pub fn channels(self) -> u32 {
        if self.flags & 4 != 0 { 1 } else { 2 }
    }
}
fn bad() -> Error {
    Error::invalid_data("wavpack", "invalid WavPack block or channel group")
}
fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

/// Validate the complete packet before decoding or publishing any member.
pub fn group_shape(mut raw: &[u8]) -> Result<(Header, u32)> {
    let first = Header::parse(raw)?;
    let mut channels = 0u32;
    loop {
        let h = Header::parse(raw)?;
        if h.first() != (channels == 0)
            || h.index != first.index
            || h.frames != first.frames
            || h.version != first.version
            || (h.flags ^ first.flags) & 0x8000_0083 != 0
        {
            return Err(bad());
        }
        channels += h.channels();
        if channels > 255 {
            return Err(Error::unsupported("wavpack", "more than 255 channels"));
        }
        raw = raw.get(h.len..).ok_or_else(bad)?;
        if h.last() {
            return if raw.is_empty() {
                Ok((first, channels))
            } else {
                Err(bad())
            };
        }
    }
}

pub fn to_matroska(mut raw: &[u8]) -> Result<Vec<u8>> {
    let first = Header::parse(raw)?;
    if !first.first() {
        return Err(bad());
    }
    let mut out = first.frames.to_le_bytes().to_vec();
    let mut first_member = true;
    loop {
        let h = Header::parse(raw)?;
        if h.first() != first_member
            || h.frames != first.frames
            || h.index != first.index
            || h.version != first.version
        {
            return Err(bad());
        }
        let (block, rest) = raw.split_at_checked(h.len).ok_or_else(bad)?;
        out.extend_from_slice(&block[24..32]); // flags, sample CRC
        if !(h.first() && h.last()) {
            out.extend_from_slice(&((h.len - HEADER) as u32).to_le_bytes());
        }
        out.extend_from_slice(&block[HEADER..]);
        raw = rest;
        first_member = false;
        if h.last() {
            return if raw.is_empty() { Ok(out) } else { Err(bad()) };
        }
    }
}

pub fn from_matroska(mut src: &[u8], private: &[u8]) -> Result<Vec<u8>> {
    let version = match private {
        [] => 0x410,
        [a, b, ..] => u16::from_le_bytes([*a, *b]),
        _ => return Err(bad()),
    };
    if src.len() < 12 || !(0x402..=0x410).contains(&version) {
        return Err(bad());
    }
    let frames = word(src);
    src = &src[4..];
    if frames > MAX_SAMPLES {
        return Err(bad());
    }
    let mut out = Vec::new();
    loop {
        let (fields, rest) = src.split_at_checked(8).ok_or_else(bad)?;
        let flags = word(fields);
        if (flags & FIRST != 0) != out.is_empty() {
            return Err(bad());
        }
        let (size, rest) = if flags & (FIRST | LAST) == (FIRST | LAST) {
            (rest.len(), rest)
        } else {
            let (len, tail) = rest.split_at_checked(4).ok_or_else(bad)?;
            (word(len) as usize, tail)
        };
        if size > MAX_BLOCK_SIZE as usize - 24 {
            return Err(bad());
        }
        let (payload, tail) = rest.split_at_checked(size).ok_or_else(bad)?;
        out.extend_from_slice(b"wvpk");
        out.extend_from_slice(&(size as u32 + 24).to_le_bytes());
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&[0; 10]); // track and file coordinates
        out.extend_from_slice(&frames.to_le_bytes());
        out.extend_from_slice(fields);
        out.extend_from_slice(payload);
        src = tail;
        if flags & LAST != 0 {
            return if src.is_empty() { Ok(out) } else { Err(bad()) };
        }
    }
}

pub fn codec_error(e: wv::Error) -> Error {
    if matches!(e, wv::Error::UnsupportedBlockFeature(_)) {
        Error::unsupported("wavpack", format!("{e}"))
    } else {
        Error::invalid_data("wavpack", format!("{e}"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Signal {
    pub channels: u32,
    pub mask: u32,
    pub rate: u32,
    pub width: u8,
    pub float: bool,
    pub version: u16,
}

impl Signal {
    pub fn parse(group: &[u8]) -> Result<Self> {
        let (block, _) = wv::parse_block(group).map_err(codec_error)?;
        let flags = block.header.flags;
        if flags.low_latency_block {
            return Err(Error::unsupported("wv", "DSD blocks are unsupported"));
        }
        let (channels, mask) = if let Some(info) = block.channel_info().map_err(codec_error)? {
            (u32::from(info.count), info.mask)
        } else if flags.is_standalone_block() {
            (u32::from(flags.channels_in_block()), 0)
        } else {
            return Err(Error::invalid_data("wv", "missing WavPack channel info"));
        };
        let rate = block
            .sample_rate()
            .map_err(codec_error)?
            .filter(|&r| r > 0 && r <= i32::MAX as u32)
            .ok_or_else(|| Error::invalid_data("wv", "missing sample rate"))?;
        if channels == 0 {
            return Err(Error::invalid_data("wv", "zero channels"));
        }
        Ok(Self {
            channels,
            mask,
            rate,
            width: flags.bytes_per_sample(),
            float: block.is_float(),
            version: block.header.version,
        })
    }
    pub fn layout(self) -> ChannelLayout {
        if self.mask != 0 && self.mask.count_ones() == self.channels {
            ChannelLayout::from_wav_channel_mask(self.mask)
        } else {
            ChannelLayout::default_for_count(self.channels)
        }
    }
    pub fn format(self) -> SampleFormat {
        if self.float {
            SampleFormat::F32
        } else if self.width <= 2 {
            SampleFormat::S16
        } else {
            SampleFormat::S32
        }
    }
}
