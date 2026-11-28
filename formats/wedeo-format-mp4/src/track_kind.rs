//! Track role metadata in ISO BMFF, matching the FFmpeg DASH role table.
use wedeo_core::{BufByteSource, Error, Result, TrackDisposition as D};

use crate::{atoms, boxes};

const SCHEME: &[u8] = b"urn:mpeg:dash:role:2011";
const ROLES: &[(&[u8], D)] = &[
    (b"caption", D::HEARING_IMPAIRED.union(D::CAPTIONS)),
    (b"commentary", D::COMMENTARY),
    (b"description", D::VISUAL_IMPAIRED.union(D::DESCRIPTIONS)),
    (b"dub", D::DUB),
    (b"forced-subtitle", D::FORCED),
];

pub fn write(out: &mut Vec<u8>, flags: D) {
    let mut children = Vec::new();
    for &(role, disposition) in ROLES {
        if flags.intersects(disposition) {
            let data = [SCHEME, &[0], role, &[0]].concat();
            children.extend(atoms::full_box(b"kind", 0, 0, &data));
        }
    }
    if !children.is_empty() {
        out.extend(atoms::mp4_box(b"udta", &children));
    }
}

// FFmpeg matches prefixes of the two NUL-terminated fields. Keep only enough
// bytes for the longest recognised prefix, including for unknown schemes.
fn read_name(io: &mut BufByteSource, end: u64) -> Result<[u8; SCHEME.len()]> {
    let mut prefix = [0; SCHEME.len()];
    let mut slots = prefix.iter_mut();
    while io.tell() < end {
        let byte = io.read_u8().map_err(|e| Error::io("mp4/kind", &e))?;
        if byte == 0 {
            return Ok(prefix);
        }
        if let Some(slot) = slots.next() {
            *slot = byte;
        }
    }
    Err(Error::invalid_data(
        "mp4/kind",
        "unterminated track kind string",
    ))
}

pub fn read_udta(io: &mut BufByteSource, end: u64, flags: &mut D) -> Result<()> {
    let bad = || Error::invalid_data("mp4/udta", "invalid track metadata box");
    while end.saturating_sub(io.tell()) >= 8 {
        let start = io.tell();
        let h = boxes::read_box_header(io)?;
        let stop = if h.size == 0 {
            end
        } else {
            start.checked_add(h.size).ok_or_else(bad)?
        };
        let size = stop
            .checked_sub(io.tell())
            .filter(|_| stop <= end)
            .ok_or_else(bad)?;
        if h.box_type == *b"kind" {
            if size < 6 || boxes::read_full_box_header(io)? != (0, 0) {
                return Err(bad());
            }
            let scheme = read_name(io, stop)?;
            let value = read_name(io, stop)?;
            if scheme.starts_with(SCHEME) {
                for &(role, disposition) in ROLES {
                    if value.starts_with(role) {
                        flags.insert(disposition);
                    }
                }
            }
        }
        io.skip(stop - io.tell())
            .map_err(|e| Error::io("mp4/udta", &e))?;
    }
    Ok(())
}
