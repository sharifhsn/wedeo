//! APEv2 text fields and file attachments. Tag length includes the footer,
//! and optionally a separate header precedes the fields (libavformat/apetag.c).

use std::io::Read;
use wedeo_core::{Attachment, BufByteSource, Buffer, ContainerHeader, Error, Result};

const MAGIC: &[u8; 8] = b"APETAGEX";
const MAX: usize = 16 * 1024 * 1024;
const HEADER: u32 = 1 << 29;
const WITH_HEADER: u32 = 1 << 31;
fn bad() -> Error {
    Error::invalid_data("wv", "invalid APEv2 metadata")
}
fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

pub(super) fn read(src: &mut BufByteSource, h: &mut ContainerHeader) -> Result<Option<u64>> {
    let Some(len) = src.size_hint().filter(|n| src.is_seekable() && *n >= 32) else {
        return Ok(None);
    };
    let resume = src.tell();
    let mut footer = [0; 32];
    src.seek_abs(len - 32)
        .and_then(|_| src.read_exact(&mut footer))
        .map_err(super::io_error)?;
    if &footer[..8] != MAGIC {
        src.seek_abs(resume).map_err(super::io_error)?;
        return Ok(None);
    }
    let size = word(&footer[12..]) as usize;
    let count = word(&footer[16..]);
    let flags = word(&footer[20..]);
    if word(&footer[8..]) > 2000
        || !(32..=MAX + 32).contains(&size)
        || count > 65536
        || flags & HEADER != 0
    {
        return Err(bad());
    }
    let begin = len.checked_sub(size as u64).ok_or_else(bad)?;
    let start = begin
        .checked_sub(if flags & WITH_HEADER != 0 { 32 } else { 0 })
        .ok_or_else(bad)?;
    if start < resume {
        return Err(bad());
    }
    src.seek_abs(begin).map_err(super::io_error)?;
    let mut fields = vec![0; size - 32];
    src.read_exact(&mut fields).map_err(super::io_error)?;
    let mut data = fields.as_slice();
    for _ in 0..count {
        let (head, tail) = data.split_at_checked(8).ok_or_else(bad)?;
        let key_end = tail.iter().position(|&x| x == 0).ok_or_else(bad)?;
        let key = std::str::from_utf8(&tail[..key_end]).map_err(|_| bad())?;
        let (value, tail) = tail[key_end + 1..]
            .split_at_checked(word(head) as usize)
            .ok_or_else(bad)?;
        if word(&head[4..]) & 2 != 0 {
            let name_end = value.iter().position(|&x| x == 0).ok_or_else(bad)?;
            let name = String::from_utf8_lossy(&value[..name_end]).into_owned();
            h.tracks[0].metadata.set(key, name.clone());
            h.attachments.push(Attachment {
                name,
                mime_type: "application/octet-stream".into(),
                data: Buffer::from_slice(&value[name_end + 1..]),
            });
        } else {
            h.metadata.set(key, String::from_utf8_lossy(value));
        }
        data = tail;
    }
    src.seek_abs(resume).map_err(super::io_error)?;
    Ok(Some(start))
}

pub(super) fn encode(h: &ContainerHeader) -> Result<Vec<u8>> {
    let mut fields = Vec::new();
    let mut count = 0u32;
    let mut push = |key: &str, flags: u32, name: &[u8], value: &[u8]| -> Result<()> {
        let len = name.len() + value.len();
        if len > MAX
            || fields.len() + key.len() + len + 9 > MAX
            || key.is_empty()
            || key.len() > 1023
            || !key.bytes().all(|c| (0x20..=0x7e).contains(&c))
        {
            return Err(bad());
        }
        fields.extend((len as u32).to_le_bytes());
        fields.extend(flags.to_le_bytes());
        fields.extend(key.bytes());
        fields.push(0);
        fields.extend(name);
        fields.extend(value);
        count += 1;
        Ok(())
    };
    for (k, v) in h.metadata.iter() {
        push(k, 0, &[], v.as_bytes())?;
    }
    for a in &h.attachments {
        let key = h.tracks[0]
            .metadata
            .iter()
            .find(|(_, v)| *v == a.name)
            .map_or(a.name.as_str(), |(k, _)| k);
        let mut name = a.name.as_bytes().to_vec();
        name.push(0);
        push(key, 2, &name, a.data.data())?;
    }
    if count == 0 {
        return Ok(fields);
    }
    let size = (fields.len() + 32) as u32;
    let record = |flags: u32| {
        let mut r = [0u8; 32];
        r[..8].copy_from_slice(MAGIC);
        r[8..12].copy_from_slice(&2000u32.to_le_bytes());
        r[12..16].copy_from_slice(&size.to_le_bytes());
        r[16..20].copy_from_slice(&count.to_le_bytes());
        r[20..24].copy_from_slice(&flags.to_le_bytes());
        r
    };
    let mut result = record(WITH_HEADER | HEADER).to_vec();
    result.extend(fields);
    result.extend(record(WITH_HEADER));
    Ok(result)
}
