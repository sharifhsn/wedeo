//! EC3 samples in ISO BMFF hold a six-block conversion group. Keep the
//! individual synchronization frames intact, including the last short group.
use wedeo_core::{Buffer, Error, Packet, Rational, Result, SideData, TrackDescriptor, rescale_q};
use wedeo_syntax::ac3::EnhancedHeader;

#[derive(Debug)]
pub(crate) struct Group {
    first: Packet,
    payload: Vec<u8>,
    blocks: usize,
    rate: u32,
    end_trim: u32,
}
impl Group {
    pub fn push(
        slot: &mut Option<Self>,
        p: &Packet,
        h: EnhancedHeader,
        bytes: &[u8],
    ) -> Result<Option<Packet>> {
        let g = slot.get_or_insert_with(|| Group {
            first: p.clone(),
            payload: Vec::new(),
            blocks: 0,
            rate: h.rate,
            end_trim: 0,
        });
        if g.blocks + h.blocks > 6 || g.rate != h.rate || g.end_trim > 0 {
            return Err(Error::invalid_data(
                "mp4/ec3",
                "inconsistent conversion group",
            ));
        }
        g.blocks += h.blocks;
        g.payload.extend_from_slice(bytes);
        g.end_trim = p
            .side_data
            .iter()
            .filter_map(|s| match s {
                SideData::SampleTrim { skip_end, .. } => Some(*skip_end),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if g.end_trim > h.blocks as u32 * 256 {
            return Err(Error::invalid_data("mp4/ec3", "end trim exceeds syncframe"));
        }
        if g.blocks == 6 {
            Ok(slot.take().map(Self::finish))
        } else {
            Ok(None)
        }
    }
    pub fn finish(self) -> Packet {
        let mut p = self.first;
        let start = p
            .side_data
            .iter()
            .filter_map(|s| match s {
                SideData::SampleTrim { skip_start, .. } => Some(*skip_start),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        p.side_data
            .retain(|s| !matches!(s, SideData::SampleTrim { .. }));
        if start > 0 || self.end_trim > 0 {
            p.side_data.push(SideData::SampleTrim {
                skip_start: start,
                skip_end: self.end_trim,
            });
        }
        p.duration = rescale_q(
            self.blocks as i64 * 256,
            Rational::new(1, self.rate as i32),
            p.time_base,
        );
        p.data = Buffer::from_slice(&self.payload);
        p
    }
}

pub(crate) fn samples(mut data: &[u8]) -> Result<u32> {
    let mut count = 0;
    while !data.is_empty() {
        let h = EnhancedHeader::parse(data)?;
        count += h.blocks as u32 * 256;
        if count > 1536 {
            return Err(Error::invalid_data(
                "mp4/ec3",
                "conversion group exceeds six blocks",
            ));
        }
        data = &data[h.unit_bytes(data)?..];
    }
    Ok(count)
}

pub(crate) fn split(
    desc: &TrackDescriptor,
    p: Packet,
    final_group_count: Option<usize>,
) -> Result<std::collections::VecDeque<Packet>> {
    let mut units = std::collections::VecDeque::new();
    let edit = desc.single_media_edit().filter(|(_, e)| e.duration > 0);
    // mov_finalize_packet bounds the final indexed group in presentation
    // time. demux.c then applies that discard to each parsed syncframe.
    let discard_window = edit
        .filter(|(delay, _)| final_group_count.is_some() && *delay > 0)
        .map(|(delay, media)| {
            let start = p
                .pts
                .raw()
                .saturating_sub(media.media_time.raw())
                .saturating_add(delay);
            let limit = desc.duration.min(delay.saturating_add(media.duration));
            let keep = p.duration.min(limit.saturating_sub(start).max(0));
            (start, start.saturating_add(keep), limit)
        });
    let mut at = 0;
    let mut samples = 0;
    while at < p.len() {
        let h = EnhancedHeader::parse(&p.data.data()[at..])?;
        if h.stream_type == 1 || h.substream != 0 {
            return Err(Error::unsupported(
                "mp4/ec3",
                "dependent or alternate program",
            ));
        }
        let end = at + h.unit_bytes(&p.data.data()[at..])?;
        if end > p.len() || samples + h.blocks * 256 > 1536 {
            return Err(Error::invalid_data("mp4/ec3", "invalid conversion group"));
        }
        let tb = Rational::new(1, h.rate as i32);
        let offset = rescale_q(samples as i64, tb, p.time_base);
        let mut unit = p.clone();
        unit.pts = p.pts.checked_add(offset).unwrap_or_default();
        unit.dts = p.dts.checked_add(offset).unwrap_or_default();
        unit.data = p
            .data
            .subslice(at..end)
            .ok_or_else(|| Error::invalid_data("mp4/ec3", "invalid syncframe range"))?;
        unit.pos = p.pos.map(|v| v + at as u64);
        unit.duration = rescale_q(h.blocks as i64 * 256, tb, p.time_base);
        // Without a following sync word the E-AC-3 parser releases its
        // first frame at EOF before learning a packet duration. Its decoded
        // block still contains the full number of samples in the header.
        if final_group_count == Some(1)
            && at == 0
            && end == p.len()
            && desc.indexed_gapless().is_none()
        {
            unit.duration = 0;
            if let Some((_, media)) = edit {
                let first = media.media_time.raw();
                // mov_fix_index uses the edit duration as the last index
                // interval when it has no following timestamp.
                if first > 0 && first >= media.duration {
                    unit.pts = unit.pts.checked_add(first).unwrap_or_default();
                    unit.dts = unit.dts.checked_add(first).unwrap_or_default();
                    unit.side_data.push(SideData::SampleTrim {
                        skip_start: media.duration.clamp(0, i64::from(u32::MAX)) as u32,
                        skip_end: 0,
                    });
                }
            }
            units.push_back(unit);
            break;
        }
        // An interior stts interval can be a rounded Matroska or 90 kHz tick.
        // Only the last sample duration or a real presentation edit can trim PCM.
        let mut keep = if (final_group_count.is_some() && p.duration > 0)
            || matches!(desc.audio_extent, Some(wedeo_core::AudioExtent::OpenEdit))
        {
            (p.duration - offset).clamp(0, unit.duration)
        } else {
            unit.duration
        };
        if let Some((start, first_discard, limit)) = discard_window {
            let pts = start.saturating_add(offset);
            keep = if pts < limit && first_discard != 0 {
                first_discard.saturating_sub(pts).clamp(0, unit.duration)
            } else {
                unit.duration
            };
        } else if let Some((_, edit)) = edit {
            let edit_end = rescale_q(
                edit.media_time.raw().saturating_add(edit.duration),
                edit.time_base,
                p.time_base,
            );
            keep = keep.min(edit_end.saturating_sub(unit.pts.raw()).max(0));
        }
        let trim = (h.blocks as i64 * 256 - rescale_q(keep, p.time_base, tb)).max(0);
        if trim > 0 {
            unit.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: trim as u32,
            });
        }
        units.push_back(unit);
        samples += h.blocks * 256;
        at = end;
    }
    if units.is_empty() {
        return Err(Error::invalid_data("mp4/ec3", "empty sample"));
    }
    Ok(units)
}
