//! FLAC metadata framing shared by native, Matroska and ISO BMFF carriers.
use wedeo_core::{ChannelLayout, Error, Result};

fn invalid() -> Error {
    Error::invalid_data("flac", "invalid FLAC STREAMINFO or metadata chain")
}

/// Return the 34-byte STREAMINFO payload from codec parameters in any supported carrier.
pub fn streaminfo(extra: &[u8]) -> Result<&[u8]> {
    let data = extra.strip_prefix(b"fLaC").unwrap_or(extra);
    if data.len() == 34 {
        return Ok(data);
    }
    if data.len() < 38 || data[0] & 127 != 0 || data[1..4] != [0, 0, 34] {
        return Err(invalid());
    }
    let mut rest = data;
    loop {
        if rest.len() < 4 || rest[0] & 127 == 127 {
            return Err(invalid());
        }
        let n = u32::from_be_bytes([0, rest[1], rest[2], rest[3]]) as usize;
        let last = rest[0] & 128 != 0;
        rest = rest.get(4 + n..).ok_or_else(invalid)?;
        if last {
            if !rest.is_empty() {
                return Err(invalid());
            }
            break;
        }
    }
    Ok(&data[4..38])
}
pub fn geometry(extra: &[u8]) -> Result<(u32, u32, u32)> {
    let b = streaminfo(extra)?;
    let word = u32::from_be_bytes(b[10..14].try_into().unwrap());
    let rate = word >> 12;
    let channels = ((word >> 9) & 7) + 1;
    let bits = ((word >> 4) & 31) + 1;
    let min_block = u16::from_be_bytes([b[0], b[1]]);
    let max_block = u16::from_be_bytes([b[2], b[3]]);
    if rate == 0 || bits < 4 || min_block < 16 || max_block < min_block {
        return Err(invalid());
    }
    Ok((rate, channels, bits))
}
pub fn native_layout(channels: u32) -> ChannelLayout {
    let mask = match channels {
        1 => 4,
        2 => 3,
        3 => 7,
        4 => 0x33,
        5 => 0x607,
        6 => 0x60f,
        7 => 0x70f,
        8 => 0x63f,
        _ => return ChannelLayout::unspec(channels),
    };
    ChannelLayout::from_wav_channel_mask(mask)
}
/// Metadata blocks for dfLa and A_FLAC. Preserve existing blocks on a copy.
pub fn blocks(extra: &[u8]) -> Result<Vec<u8>> {
    streaminfo(extra)?;
    let raw = extra.strip_prefix(b"fLaC").unwrap_or(extra);
    if raw.len() != 34 {
        return Ok(raw.to_vec());
    }
    let mut result = vec![0x80, 0, 0, 34];
    result.extend_from_slice(raw);
    Ok(result)
}
/// A Vorbis comment payload. Lengths are little-endian inside the FLAC block.
pub fn comment<'a>(tags: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Vec<u8>> {
    let mut data = Vec::from(b"\x05\0\0\0Wedeo\0\0\0\0".as_slice());
    let mut count = 0u32;
    for (k, v) in tags {
        if k.is_empty() || k.bytes().any(|c| !(0x20..=0x7d).contains(&c) || c == b'=') {
            return Err(Error::invalid_data("flac", "invalid tag name"));
        }
        let n = k
            .len()
            .checked_add(v.len())
            .and_then(|n| n.checked_add(1))
            .ok_or_else(invalid)?;
        if data.len() + 4 + n > 0xffffff {
            return Err(invalid());
        }
        data.extend_from_slice(&(n as u32).to_le_bytes());
        data.extend_from_slice(k.as_bytes());
        data.push(b'=');
        data.extend_from_slice(v.as_bytes());
        count += 1;
    }
    data[9..13].copy_from_slice(&count.to_le_bytes());
    Ok(data)
}
pub fn private_data(extra: &[u8], layout: &ChannelLayout) -> Result<Vec<u8>> {
    let mut data = Vec::from(&b"fLaC"[..]);
    data.extend([0x80, 0, 0, 34]);
    data.extend_from_slice(streaminfo(extra)?);
    if let Some(mask) = layout.wav_channel_mask()
        && *layout != native_layout(layout.nb_channels)
    {
        let value = format!("0x{mask:x}");
        let tag = comment([("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", value.as_str())])?;
        data[4] = 0;
        data.push(0x84);
        data.extend_from_slice(&(tag.len() as u32).to_be_bytes()[1..]);
        data.extend(tag);
    }
    Ok(data)
}

/// FLAC uses a speaker-count-specific channel order. Nonstandard speaker
/// assignments are stored as WAVEFORMATEXTENSIBLE_CHANNEL_MASK in a comment.
pub fn layout(extra: &[u8]) -> Result<ChannelLayout> {
    let (_, channels, _) = geometry(extra)?;
    let mut data = extra.strip_prefix(b"fLaC").unwrap_or(extra);
    if data.len() != 34 {
        while !data.is_empty() {
            let size = u32::from_be_bytes([0, data[1], data[2], data[3]]) as usize;
            if data[0] & 127 == 4 {
                let mut payload = &data[4..4 + size];
                fn word(p: &mut &[u8]) -> Option<usize> {
                    let (n, rest) = p.split_at_checked(4)?;
                    *p = rest;
                    Some(u32::from_le_bytes(n.try_into().unwrap()) as usize)
                }
                let vendor = word(&mut payload).ok_or_else(invalid)?;
                payload = payload.get(vendor..).ok_or_else(invalid)?;
                let count = word(&mut payload).ok_or_else(invalid)?;
                for _ in 0..count {
                    let n = word(&mut payload).ok_or_else(invalid)?;
                    let (tag, rest) = payload.split_at_checked(n).ok_or_else(invalid)?;
                    payload = rest;
                    if let Ok(tag) = std::str::from_utf8(tag)
                        && let Some((key, value)) = tag.split_once('=')
                        && key.eq_ignore_ascii_case("WAVEFORMATEXTENSIBLE_CHANNEL_MASK")
                        && let Ok(mask) = u32::from_str_radix(value.trim_start_matches("0x"), 16)
                        && mask.count_ones() == channels
                        && mask & !0x3ffff == 0
                    {
                        return Ok(ChannelLayout::from_wav_channel_mask(mask));
                    }
                }
            }
            data = &data[4 + size..];
        }
    }
    Ok(native_layout(channels))
}

/// Sample frames carried by one FLAC access unit (RFC 9639 §9.1).
pub fn frame_samples(b: &[u8]) -> Result<u32> {
    if b.len() < 6 || b[0] != 255 || b[1] & 0xfe != 0xf8 || b[3] & 1 != 0 {
        return Err(invalid());
    }
    match b[2] >> 4 {
        1 => Ok(192),
        n @ 2..=5 => Ok(576 << (n - 2)),
        n @ (6 | 7) => {
            let nbytes = match b[4].leading_ones() {
                0 => 1,
                n @ 2..=7 => n as usize,
                _ => return Err(invalid()),
            };
            let pos = 4 + nbytes;
            let size = b.get(pos..).ok_or_else(invalid)?;
            if n == 6 {
                size.first().map(|&n| 1 + u32::from(n)).ok_or_else(invalid)
            } else {
                Ok(1 + u32::from(u16::from_be_bytes(
                    size.get(..2).ok_or_else(invalid)?.try_into().unwrap(),
                )))
            }
        }
        n @ 8..=15 => Ok(256 << (n - 8)),
        _ => Err(invalid()),
    }
}

/// Fixed frame size for a graph with no input packet-size hint. Use the
/// FFmpeg flacenc default 105 ms target. Bound dense full-width frames for
/// interoperability with byte-scanning raw readers.
pub fn encoder_block_size(rate: u32, bits: u32, hint: u32) -> u32 {
    let block = if (16..=65535).contains(&hint) {
        hint
    } else {
        [
            192, 256, 512, 576, 1024, 1152, 2048, 2304, 4096, 4608, 8192, 16384, 32768,
        ]
        .into_iter()
        .rfind(|&n| u64::from(n) <= u64::from(rate) * 105 / 1000)
        .unwrap_or(192)
    };
    if bits == 32 { block.min(4096) } else { block }
}
