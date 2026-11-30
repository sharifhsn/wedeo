//! H.264 picture timing and field presentation (h264_sei.c and h264_slice.c).
use wedeo_core::{BitReader, FrameFlags};
use wedeo_syntax::h264::{SlicePicIdentity, Sps};

fn extended_byte(input: &mut &[u8]) -> Option<usize> {
    let mut n = 0usize;
    loop {
        let (v, rest) = input.split_first()?;
        *input = rest;
        n = n.checked_add(usize::from(*v))?;
        if *v != 255 {
            return Some(n);
        }
    }
}
pub(super) fn timing_payload(mut rbsp: &[u8]) -> Option<&[u8]> {
    while !rbsp.is_empty() {
        let ty = extended_byte(&mut rbsp)?;
        let size = extended_byte(&mut rbsp)?;
        let (payload, rest) = rbsp.split_at_checked(size)?;
        if ty == 1 {
            return Some(payload);
        }
        rbsp = rest;
    }
    None
}
fn pic_struct(payload: &[u8], sps: &Sps) -> Option<(u32, u32)> {
    if !sps.vui.pic_struct_present_flag {
        return None;
    }
    let mut b = BitReader::new(payload);
    let hrd = sps.vui.nal_hrd.as_ref().or(sps.vui.vcl_hrd.as_ref());
    if let Some(h) = hrd {
        b.skip_bits(
            usize::from(h.cpb_removal_delay_length) + usize::from(h.dpb_output_delay_length),
        )
        .ok()?;
    }
    let structure = b.read_bits(4).ok()?;
    let count = *[1, 1, 1, 2, 2, 3, 3, 2, 3].get(structure as usize)?;
    let mut types = 0;
    for _ in 0..count {
        if !b.read_bool().ok()? {
            continue;
        }
        types |= 1 << b.read_bits(2).ok()?;
        b.skip_bits(6).ok()?;
        let full = b.read_bool().ok()?;
        b.skip_bits(10).ok()?;
        if full {
            b.skip_bits(17).ok()?;
        } else if b.read_bool().ok()? {
            b.skip_bits(6).ok()?;
            if b.read_bool().ok()? {
                b.skip_bits(6).ok()?;
                if b.read_bool().ok()? {
                    b.skip_bits(5).ok()?;
                }
            }
        }
        b.skip_bits(hrd.map_or(24, |h| h.time_offset_length).into())
            .ok()?;
    }
    Some((structure, types))
}
pub(super) fn flags(s: &Sps, id: SlicePicIdentity, timing: &[u8], previous: bool) -> FrameFlags {
    let coded = id.field_pic_flag || s.mb_adaptive_frame_field_flag;
    let syntax = pic_struct(timing, s);
    let interlaced = match syntax {
        Some((n, types)) if n <= 4 && types & 3 != 0 => types & 2 != 0,
        Some((1 | 2 | 5 | 6, _)) => true,
        Some((3 | 4, _)) => coded || previous,
        Some(_) => false,
        None => coded,
    };
    let bottom_minus_top = match id.pic_order_cnt_type {
        0 => i64::from(id.delta_pic_order_cnt_bottom),
        1 => i64::from(s.offset_for_top_to_bottom_field) + i64::from(id.delta_pic_order_cnt[1]),
        _ => 0,
    };
    let first = if let Some(bottom) = id.bottom_field_flag {
        !bottom
    } else if bottom_minus_top != 0 {
        bottom_minus_top > 0
    } else if let Some((kind, _)) = syntax {
        matches!(kind, 3 | 5)
    } else {
        interlaced
    };
    let mut flags = FrameFlags::empty();
    flags.set(FrameFlags::INTERLACED, interlaced);
    flags.set(FrameFlags::TOP_FIELD_FIRST, first);
    flags
}
