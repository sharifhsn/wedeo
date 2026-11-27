//! Vorbis headers as stored in Ogg/Symphonia and Xiph-laced Matroska CodecPrivate.
use wedeo_core::{Error, Result};

pub struct Headers<'a> {
    pub ident: &'a [u8],
    pub comment: Option<&'a [u8]>,
    pub setup: &'a [u8],
}
impl<'a> Headers<'a> {
    pub fn parse(extra: &'a [u8]) -> Result<Self> {
        let invalid = || Error::invalid_data("vorbis", "invalid Vorbis configuration headers");
        let (ident, comment, setup) = if extra.starts_with(&30u16.to_be_bytes()) {
            // avpriv_split_xiph_headers also accepts three 16-bit
            // big-endian lengths, each immediately preceding its header.
            fn field<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
                let (size, rest) = data.split_first_chunk::<2>()?;
                let (header, tail) =
                    rest.split_at_checked(usize::from(u16::from_be_bytes(*size)))?;
                *data = tail;
                Some(header)
            }
            let mut data = extra;
            let ident = field(&mut data).ok_or_else(invalid)?;
            let comment = field(&mut data).ok_or_else(invalid)?;
            (ident, Some(comment), field(&mut data).ok_or_else(invalid)?)
        } else if extra.first() == Some(&2) {
            let mut tail = &extra[1..];
            let mut sizes = [0usize; 2];
            for size in &mut sizes {
                loop {
                    let (&n, rest) = tail.split_first().ok_or_else(invalid)?;
                    tail = rest;
                    *size = size.checked_add(usize::from(n)).ok_or_else(invalid)?;
                    if n != 255 {
                        break;
                    }
                }
            }
            let (id, rest) = tail.split_at_checked(sizes[0]).ok_or_else(invalid)?;
            let (tags, setup) = rest.split_at_checked(sizes[1]).ok_or_else(invalid)?;
            (id, Some(tags), setup)
        } else {
            let (id, setup) = extra.split_at_checked(30).ok_or_else(invalid)?;
            (id, None, setup)
        };
        if ident.len() != 30
            || !ident.starts_with(b"\x01vorbis")
            || ident[29] & 1 == 0
            || comment.is_some_and(|v| !v.starts_with(b"\x03vorbis"))
            || !setup.starts_with(b"\x05vorbis")
        {
            return Err(invalid());
        }
        Ok(Self {
            ident,
            comment,
            setup,
        })
    }
    pub fn symphonia_config(&self) -> Vec<u8> {
        [self.ident, self.setup].concat()
    }
    pub fn xiph_config(&self) -> Vec<u8> {
        let comment = self
            .comment
            .unwrap_or(b"\x03vorbis\x00\x00\x00\x00\x00\x00\x00\x00\x01");
        let mut out = vec![2];
        for mut n in [self.ident.len(), comment.len()] {
            while n >= 255 {
                out.push(255);
                n -= 255;
            }
            out.push(n as u8);
        }
        out.extend(self.ident);
        out.extend(comment);
        out.extend(self.setup);
        out
    }
}

/// The packet-duration parser in libavcodec/vorbis_parser.c reads the mode
/// records immediately before the setup framing bit, then only needs each
/// audio packet's first byte.
#[derive(Clone)]
pub struct PacketClock {
    blocks: [i64; 2],
    long_modes: Vec<bool>,
    mode_bits: u32,
    previous: i64,
}
impl PacketClock {
    pub fn new(h: &Headers<'_>) -> Result<Self> {
        let invalid = || Error::invalid_data("vorbis", "invalid Vorbis mode table");
        let read = |pos: usize, n: usize| -> u32 {
            (0..n)
                .map(|i| u32::from((h.setup[(pos + i) / 8] >> ((pos + i) % 8)) & 1) << i)
                .sum()
        };
        let end = h.setup.iter().rposition(|&b| b != 0).ok_or_else(invalid)?;
        let mut pos = end * 8 + 7 - h.setup[end].leading_zeros() as usize;
        let mut rev = Vec::new();
        let mut count = 0;
        while pos >= 7 * 8 + 47 && rev.len() < 64 {
            pos -= 41;
            if read(pos + 1, 16) != 0 || read(pos + 17, 16) != 0 || read(pos + 33, 8) > 63 {
                break;
            }
            rev.push(read(pos, 1) != 0);
            if read(pos - 6, 6) as usize + 1 == rev.len() {
                count = rev.len();
            }
        }
        if count == 0 {
            return Err(invalid());
        }
        rev.truncate(count);
        rev.reverse();
        let small = h.ident[28] & 15;
        let large = h.ident[28] >> 4;
        if !(6..=13).contains(&small) || !(small..=13).contains(&large) {
            return Err(invalid());
        }
        let blocks = [1 << small, 1 << large];
        let previous = blocks[usize::from(rev[0])];
        Ok(Self {
            blocks,
            long_modes: rev,
            mode_bits: usize::BITS - (count - 1).leading_zeros(),
            previous,
        })
    }
    pub fn reset(&mut self) {
        self.previous = self.blocks[usize::from(self.long_modes[0])];
    }
    pub fn duration(&mut self, data: &[u8]) -> Result<i64> {
        let first = u32::from(
            *data
                .first()
                .ok_or_else(|| Error::invalid_data("vorbis", "empty audio packet"))?,
        );
        if first & 1 != 0 {
            return Err(Error::invalid_data("vorbis", "expected audio packet"));
        }
        let mode = ((first >> 1) & ((1 << self.mode_bits) - 1)) as usize;
        let long = *self
            .long_modes
            .get(mode)
            .ok_or_else(|| Error::invalid_data("vorbis", "invalid packet mode"))?;
        let prev = if long {
            self.blocks[((first >> (1 + self.mode_bits)) & 1) as usize]
        } else {
            self.previous
        };
        let now = self.blocks[usize::from(long)];
        self.previous = now;
        Ok((prev + now) / 4)
    }
}

/// Standard Vorbis I speaker assignment (also used by Ogg Opus family 1).
pub fn layout(ch: u32) -> wedeo_core::ChannelLayout {
    [4, 3, 7, 0x33, 0x37, 0x3f, 0x70f, 0x63f]
        .get(ch.wrapping_sub(1) as usize)
        .map_or_else(
            || wedeo_core::ChannelLayout::unspec(ch),
            |&m| wedeo_core::ChannelLayout::from_wav_channel_mask(m),
        )
}
