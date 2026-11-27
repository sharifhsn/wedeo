//! AAC presentation bounds from MOV sample tables, edit lists and iTunes gapless metadata.
use super::SampleEntry;
use wedeo_core::{
    AacGapless, CodecId, Error, Packet, PacketFlags, Rational, Result, SideData, Timestamp,
    TrackDescriptor, rescale_q,
};

pub(super) fn declared(value: &str, track: &TrackDescriptor) -> Option<AacGapless> {
    let a = track.params.audio()?;
    if track.codec_id != CodecId::Aac
        || track.time_base != Rational::new(1, a.sample_rate as i32)
        || a.frame_size == 0
    {
        return None;
    }
    let mut fields = value.split_ascii_whitespace();
    u32::from_str_radix(fields.next()?, 16).ok()?;
    let gap = AacGapless {
        priming: u32::from_str_radix(fields.next()?, 16).ok()?,
        padding: u32::from_str_radix(fields.next()?, 16).ok()?,
        presentation: u64::from_str_radix(fields.next()?, 16).ok()?,
    };
    let coded = gap.coded()?;
    if gap.priming >= 16384
        || gap.padding >= a.frame_size
        || gap.presentation == 0
        || i64::try_from(coded).ok()? != track.duration
        || !coded.is_multiple_of(u64::from(a.frame_size))
    {
        return None;
    }
    Some(gap)
}

pub(super) fn indexed(track: &TrackDescriptor, samples: &[SampleEntry]) -> Option<AacGapless> {
    let audio = track.params.audio()?;
    let (delay, priming, span) = if track.edit_list.is_empty() {
        (0, 0, track.duration)
    } else {
        let (delay, edit) = track.single_media_edit()?;
        (delay, edit.media_time.get()?, edit.duration)
    };
    let media_rate = u32::try_from(track.time_base.den).ok()?;
    if track.codec_id != CodecId::Aac
        || delay != 0
        || span <= 0
        || track.time_base.num != 1
        || media_rate == 0
        || audio.sample_rate == 0
        || !audio.sample_rate.is_multiple_of(media_rate)
    {
        return None;
    }
    // HE-AAC can index the core at 24 kHz while each AU emits 2,048 samples
    // at 48 kHz. Perform the table checks in exact integer media ticks.
    let scale = audio.sample_rate / media_rate;
    if audio.frame_size == 0 || !audio.frame_size.is_multiple_of(scale) {
        return None;
    }
    let frame = i64::from(audio.frame_size / scale);
    let scale = i64::from(scale);
    let priming_samples = priming.checked_mul(scale)?;
    if !(0..16384).contains(&priming_samples) {
        return None;
    }
    let (last, rest) = samples.split_last()?;
    let uniform = samples.iter().enumerate().all(|(i, s)| {
        s.cts_offset == 0 && i64::try_from(i).ok().and_then(|i| i.checked_mul(frame)) == Some(s.dts)
    });
    if !uniform
        || rest.iter().any(|s| i64::from(s.duration) != frame)
        || !(1..=frame).contains(&i64::from(last.duration))
    {
        return None;
    }
    let end = last
        .dts
        .checked_add(i64::from(last.duration))?
        .min(priming.checked_add(span)?);
    let padding = last.dts.checked_add(frame)?.checked_sub(end)?;
    if end <= priming || !(1..frame).contains(&padding) {
        return None;
    }
    Some(AacGapless {
        priming: priming_samples as u32,
        padding: u32::try_from(padding.checked_mul(scale)?).ok()?,
        presentation: (end - priming).checked_mul(scale)? as u64,
    })
}

// A fragment boundary alone does not end the track. Only shorten a decoded
// window that crosses the explicit edit end. Its trun can be more precise
// than the original edit's movie timescale.
pub(super) fn trim_fragment(desc: &TrackDescriptor, pkt: &mut Packet, report: bool) {
    if desc.codec_id != CodecId::Aac || (report && desc.indexed_aac_gapless.is_none()) {
        return;
    }
    let Some((_, edit)) = desc.single_media_edit() else {
        return;
    };
    let Some(audio) = desc.params.audio() else {
        return;
    };
    if edit.duration <= 0 || audio.sample_rate == 0 || audio.frame_size == 0 {
        return;
    }
    let remaining = edit
        .media_time
        .raw()
        .saturating_add(edit.duration)
        .saturating_sub(pkt.pts.raw());
    let tb = Rational::new(1, audio.sample_rate as i32);
    let coded = i64::from(audio.frame_size);
    if remaining > 0 && rescale_q(remaining, pkt.time_base, tb) < coded {
        let keep = if pkt.duration > 0 {
            remaining.min(pkt.duration)
        } else {
            remaining
        };
        let end = coded - rescale_q(keep, pkt.time_base, tb);
        if end > 0 {
            pkt.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: end as u32,
            });
        }
    }
}

pub(super) fn zero_span(
    desc: &TrackDescriptor,
    last: &SampleEntry,
    pkt: &mut Packet,
    report: bool,
) {
    if desc.codec_id != CodecId::Aac {
        return;
    }
    let Some((_, edit)) = desc.single_media_edit().filter(|(_, e)| e.duration == 0) else {
        return;
    };
    let cut = edit.media_time.raw();
    if pkt.pts.raw() < cut && pkt.pts.raw().saturating_add(pkt.duration) > cut {
        return;
    }
    // A zero-span classic edit at an AU boundary can contain only decoder
    // preroll. Decode stored packets for verification, then discard their PCM.
    pkt.flags.insert(PacketFlags::DISCARD);
    let end = last.dts.saturating_add(i64::from(last.duration));
    if report && (cut == 0 || end <= cut) {
        let first = pkt.pts.raw() == 0;
        pkt.pts = Timestamp::new(cut);
        pkt.dts = pkt.pts;
        if first && let Some(a) = desc.params.audio() {
            let ticks = if cut == 0 { pkt.duration } else { end.min(cut) };
            pkt.side_data.push(SideData::SampleTrim {
                skip_start: rescale_q(ticks, pkt.time_base, Rational::new(1, a.sample_rate as i32))
                    .clamp(0, i64::from(u32::MAX)) as u32,
                skip_end: 0,
            });
        }
    }
}

pub(super) fn check_extent(
    gap: AacGapless,
    desc: &TrackDescriptor,
    samples: &[SampleEntry],
) -> Result<()> {
    let frame = desc.params.audio().map_or(0, |a| a.frame_size);
    if frame == 0 || (samples.len() as u64).checked_mul(u64::from(frame)) != gap.coded() {
        return Err(Error::invalid_data(
            "mp4/gapless",
            "fragment sample count differs from gapless declaration",
        ));
    }
    for (i, s) in samples.iter().enumerate() {
        if s.size == 0
            || s.cts_offset != 0
            || i64::try_from(i)
                .ok()
                .and_then(|i| i.checked_mul(i64::from(frame)))
                != Some(s.dts)
            || (s.duration != frame
                && !(i + 1 == samples.len()
                    && (frame.saturating_sub(gap.padding)..=frame).contains(&s.duration)))
        {
            return Err(Error::invalid_data(
                "mp4/gapless",
                "fragment sample clock differs from gapless declaration",
            ));
        }
    }
    Ok(())
}

pub(super) fn tag_value(mut item: &[u8]) -> Option<&str> {
    let (mut apple, mut smpb, mut text) = (false, false, None);
    while !item.is_empty() {
        let head = item.get(..8)?;
        let size = u32::from_be_bytes(head[..4].try_into().ok()?) as usize;
        let data = item.get(8..size)?;
        match &head[4..] {
            b"mean" => apple = data.get(4..) == Some(b"com.apple.iTunes"),
            b"name" => smpb = data.get(4..) == Some(b"iTunSMPB"),
            b"data" => text = std::str::from_utf8(data.get(8..)?).ok(),
            _ => {}
        }
        item = &item[size..];
    }
    text.filter(|_| apple && smpb)
}
