//! Forward-only RIFF chunk traversal; indexes follow the media on this transport.
use super::{Chunk, bad, ioerr, signature};
use std::io::Read;
use wedeo_core::{BufByteSource, Result};

pub(super) struct Pipe {
    reader: BufByteSource,
    end: Option<u64>,
}
impl Pipe {
    pub(super) fn open(mut reader: BufByteSource) -> Result<(Vec<u8>, Self)> {
        let mut prefix = vec![0; 12];
        reader.read_exact(&mut prefix).map_err(ioerr)?;
        if !signature(&prefix) {
            return Err(bad("invalid RIFF AVI signature"));
        }
        loop {
            let mut b = [0; 8];
            reader.read_exact(&mut b).map_err(ioerr)?;
            let len = u32::from_le_bytes(b[4..].try_into().unwrap());
            let list = &b[..4] == b"LIST";
            let mut form = [0; 4];
            if list {
                reader.read_exact(&mut form).map_err(ioerr)?;
                if len < 4 && !(len == 0 && &form == b"movi") {
                    return Err(bad("short AVI list"));
                }
            }
            if list && &form == b"movi" {
                // Ask OxideAV to parse the stream declarations in the real header.
                // The empty media list in this header view ends at the current cursor.
                prefix.extend_from_slice(b"LIST\x04\x00\x00\x00movi");
                let n = (prefix.len() - 8) as u32;
                prefix[4..8].copy_from_slice(&n.to_le_bytes());
                let end = (len != u32::MAX && len >= 4).then(|| reader.tell() + u64::from(len - 4));
                return Ok((prefix, Self { reader, end }));
            }
            if list && &form == b"hdrl" {
                if len as usize > 16 * 1024 * 1024 || prefix.len() + len as usize > 16 * 1024 * 1024
                {
                    return Err(bad("oversized AVI header"));
                }
                prefix.extend_from_slice(&b);
                prefix.extend_from_slice(&form);
                let at = prefix.len();
                prefix.resize(at + len as usize - 4 + (len as usize & 1), 0);
                reader.read_exact(&mut prefix[at..]).map_err(ioerr)?;
            } else {
                reader
                    .skip(u64::from(len) + (u64::from(len) & 1) - if list { 4 } else { 0 })
                    .map_err(ioerr)?;
            }
        }
    }
    pub(super) fn next(&mut self) -> Result<Option<Chunk>> {
        loop {
            let start = self.reader.tell();
            let mut hdr = [0; 8];
            if self.reader.read(&mut hdr[..1]).map_err(ioerr)? == 0 {
                if self.end.is_some_and(|end| start < end) {
                    return Err(bad("truncated movi list"));
                }
                return Ok(None);
            }
            self.reader.read_exact(&mut hdr[1..]).map_err(ioerr)?;
            let len = u32::from_le_bytes(hdr[4..].try_into().unwrap());
            let padded = u64::from(len) + (u64::from(len) & 1);
            if &hdr[..4] == b"LIST" || &hdr[..4] == b"RIFF" {
                let mut form = [0; 4];
                self.reader.read_exact(&mut form).map_err(ioerr)?;
                match &form {
                    b"movi" => {
                        self.end = (len != u32::MAX && len >= 4).then(|| start + 8 + u64::from(len))
                    }
                    b"rec " | b"AVIX" => (),
                    _ => self
                        .reader
                        .skip(
                            padded
                                .checked_sub(4)
                                .ok_or_else(|| bad("short RIFF list"))?,
                        )
                        .map_err(ioerr)?,
                }
                continue;
            }
            let media = self.end.is_none_or(|end| start < end)
                && hdr[..2].iter().all(u8::is_ascii_digit)
                && matches!(&hdr[2..4], b"dc" | b"db" | b"wb");
            if !media {
                self.reader.skip(padded).map_err(ioerr)?;
                continue;
            }
            if len > 128 * 1024 * 1024 || self.end.is_some_and(|end| start + 8 + padded > end) {
                return Err(bad("invalid AVI chunk length"));
            }
            let mut data = vec![0; len as usize];
            let pos = self.reader.tell();
            self.reader.read_exact(&mut data).map_err(ioerr)?;
            if len & 1 != 0 {
                self.reader.skip(1).map_err(ioerr)?;
            }
            let index = usize::from(hdr[0] - b'0') * 10 + usize::from(hdr[1] - b'0');
            return Ok(Some(Chunk {
                index,
                data,
                pos,
                key: None,
                counter: None,
            }));
        }
    }
}
