//! ADTS error checks cover selected AAC syntax regions, not the entire payload.
use super::{ADTS_HEADER_SIZE, AdtsHeader};
use oxideav_aac::adts_crc::{
    adts_header_crc, adts_rdb_crc, adts_single_crc, collect_block_regions,
};
use oxideav_core::bits::BitReader;
use std::borrow::Cow;
use wedeo_core::{Error, Result};

pub(super) fn payload<'a>(h: &AdtsHeader, frame: &'a [u8]) -> Result<Cow<'a, [u8]>> {
    let header_len = h.header_size();
    let body = frame
        .get(header_len..)
        .ok_or_else(|| Error::invalid_data("aac/adts", "truncated protected header"))?;
    if h.protection_absent {
        return Ok(Cow::Borrowed(body));
    }
    let head = &frame[..ADTS_HEADER_SIZE];
    let stored = u16::from_be_bytes([frame[header_len - 2], frame[header_len - 1]]);
    let regions = |reader: &mut BitReader<'_>| {
        collect_block_regions(reader, h.object_type, h.sampling_index).map_err(|e| {
            if e == oxideav_aac::Error::NotImplemented {
                Error::unsupported("aac/adts", "unsupported AAC CRC protection region")
            } else {
                Error::invalid_data("aac/adts", format!("invalid protected AAC syntax: {e}"))
            }
        })
    };
    if h.num_raw_data_blocks == 1 {
        let mut reader = BitReader::new(body);
        if adts_single_crc(head, body, &regions(&mut reader)?) != stored {
            return Err(Error::invalid_data("aac/adts", "frame CRC mismatch"));
        }
        return Ok(Cow::Borrowed(body));
    }
    let mut positions = [0_u16; 3];
    let cuts = &mut positions[..usize::from(h.num_raw_data_blocks - 1)];
    for (cut, bytes) in cuts
        .iter_mut()
        .zip(frame[ADTS_HEADER_SIZE..header_len - 2].as_chunks::<2>().0)
    {
        *cut = u16::from_be_bytes(*bytes);
    }
    if adts_header_crc(head, cuts) != stored {
        return Err(Error::invalid_data("aac/adts", "header CRC mismatch"));
    }
    let mut clean = Vec::with_capacity(body.len());
    let mut start = 0;
    for end in cuts
        .iter()
        .map(|&n| usize::from(n))
        .chain(std::iter::once(body.len()))
    {
        let (raw, crc) = body
            .get(start..end)
            .and_then(|v| v.split_last_chunk::<2>())
            .ok_or_else(|| Error::invalid_data("aac/adts", "invalid raw block position"))?;
        let mut reader = BitReader::new(raw);
        let spans = regions(&mut reader)?;
        if raw.is_empty() || reader.bit_position() != (raw.len() * 8) as u64 {
            return Err(Error::invalid_data(
                "aac/adts",
                "raw block position differs from syntax",
            ));
        }
        if adts_rdb_crc(raw, &spans) != u16::from_be_bytes(*crc) {
            return Err(Error::invalid_data("aac/adts", "raw block CRC mismatch"));
        }
        clean.extend_from_slice(raw);
        start = end;
    }
    Ok(Cow::Owned(clean))
}
