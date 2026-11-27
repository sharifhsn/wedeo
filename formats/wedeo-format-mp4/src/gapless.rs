//! Audio presentation bounds from MOV sample tables, edit lists and iTunes gapless metadata.
use super::SampleEntry;
use wedeo_core::{
    AudioGapless, CodecId, EditSegment, Error, Packet, PacketFlags, Rational, Result, SideData,
    Timestamp, TrackDescriptor, rescale_q,
};

pub(crate) fn packet_timed(codec: CodecId) -> bool {
    matches!(
        codec,
        CodecId::Aac
            | CodecId::Mp2
            | CodecId::Mp3
            | CodecId::Ac3
            | CodecId::Eac3
            | CodecId::Opus
            | CodecId::Vorbis
    )
}
pub(crate) fn opus_ticks(data: &[u8]) -> Result<u32> {
    opus1::packet::nb_samples(data, opus1::SampleRate::Hz48000)
        .map(|n| n as u32)
        .map_err(|_| Error::invalid_data("mp4/opus", "invalid Opus packet duration"))
}
pub(crate) fn variable_window(codec: CodecId) -> bool {
    matches!(codec, CodecId::Eac3 | CodecId::Opus | CodecId::Vorbis)
}
pub(crate) fn valid_coded(codec: CodecId, coded: u64, frame: u32) -> bool {
    coded > 0
        && coded <= i64::MAX as u64
        && (variable_window(codec) || frame > 0 && coded.is_multiple_of(u64::from(frame)))
}
pub(super) fn check_window(desc: &TrackDescriptor, p: &Packet, samples: u32) -> Result<()> {
    if desc.indexed_gapless().is_some()
        && variable_window(desc.codec_id)
        && p.duration != i64::from(samples)
    {
        return Err(Error::invalid_data(
            "mp4/gapless",
            "fragment duration conflicts with coded audio window",
        ));
    }
    Ok(())
}
pub(crate) fn valid_padding(codec: CodecId, frame: u32, padding: u32) -> bool {
    match codec {
        // Layer III can end in a partly used frame plus a padding-only flush frame.
        CodecId::Mp3 => padding < frame.saturating_mul(2),
        CodecId::Aac | CodecId::Mp2 | CodecId::Ac3 => padding < frame,
        CodecId::Eac3 => padding < 1536,
        CodecId::Opus => padding < 5760,
        CodecId::Vorbis => padding <= 4096,
        _ => false,
    }
}

pub(super) fn declared(value: &str, track: &TrackDescriptor) -> Option<AudioGapless> {
    let a = track.params.audio()?;
    if !packet_timed(track.codec_id) || track.time_base != Rational::new(1, a.sample_rate as i32) {
        return None;
    }
    let mut fields = value.split_ascii_whitespace();
    u32::from_str_radix(fields.next()?, 16).ok()?;
    let gap = AudioGapless {
        priming: u32::from_str_radix(fields.next()?, 16).ok()?,
        padding: u32::from_str_radix(fields.next()?, 16).ok()?,
        presentation: u64::from_str_radix(fields.next()?, 16).ok()?,
    };
    let coded = gap.coded()?;
    if gap.priming >= 16384
        || !valid_padding(track.codec_id, a.frame_size, gap.padding)
        || gap.presentation == 0
        || i64::try_from(coded).ok()? != track.duration
        || !valid_coded(track.codec_id, coded, a.frame_size)
    {
        return None;
    }
    Some(gap)
}

/// With real samples in the initialization segment, mdhd can declare a
/// complete track beyond the stts prefix. Verify that extent against every
/// subsequent fragment; a prefix-only duration does not promise a tail.
pub(super) fn indexed_prefix(
    desc: &TrackDescriptor,
    samples: &[SampleEntry],
) -> Option<AudioGapless> {
    let a = desc.params.audio()?;
    let count = usize::try_from(desc.nb_frames?).ok()?;
    let last = samples.get(count.checked_sub(1)?)?;
    let (delay, edit) = desc.single_media_edit()?;
    let priming = u32::try_from(edit.media_time.get()?).ok()?;
    let coded = u64::try_from(desc.duration).ok()?;
    let presentation = u64::try_from(edit.duration).ok()?;
    let padding = u32::try_from(
        coded
            .checked_sub(presentation)?
            .checked_sub(u64::from(priming))?,
    )
    .ok()?;
    (desc.time_base == Rational::new(1, a.sample_rate as i32)
        && last.dts.checked_add(i64::from(last.duration))? < desc.duration
        && delay == i64::from(priming)
        && priming < 16384
        && presentation > 0
        && valid_coded(desc.codec_id, coded, a.frame_size)
        && valid_padding(desc.codec_id, a.frame_size, padding))
    .then_some(AudioGapless {
        priming,
        padding,
        presentation,
    })
}

pub(super) fn apply_declared(desc: &mut TrackDescriptor, value: &str) {
    let Some(gap) = declared(value, desc) else {
        return;
    };
    let time_base = desc.time_base;
    let start = i64::from(gap.priming);
    if desc.edit_list.is_empty() {
        desc.start_time = Timestamp::new(start);
        // With tag-only gapless signaling, packet timestamps start at
        // zero and the first audible sample is at the priming offset.
        if start > 0 {
            desc.edit_list.push(EditSegment {
                media_time: Timestamp::NONE,
                duration: start,
                time_base,
                rate: Rational::new(1, 1),
            });
        }
        desc.edit_list.push(EditSegment {
            media_time: Timestamp::new(start),
            duration: gap.presentation as i64,
            time_base,
            rate: Rational::new(1, 1),
        });
    }
    if let Some((delay, edit)) = desc.single_media_edit()
        && delay == start
        && edit.media_time.get() == Some(start)
        && edit.duration == gap.presentation as i64
    {
        desc.set_indexed_gapless(Some(gap));
    }
}

/// Record the real media clock for a delayed, finite edit. A classic copy
/// must have the complete last indexed window. An initialization segment
/// can supply the same extent through mdhd before its first fragment arrives.
pub(super) fn stored_media(
    desc: &TrackDescriptor,
    last: Option<&SampleEntry>,
) -> Option<wedeo_core::AudioExtent> {
    let (delay, edit) = desc.single_media_edit()?;
    let end = edit.media_time.get()?.checked_add(edit.duration)?;
    if delay <= 0
        || edit.duration <= 0
        || end > desc.duration
        || !packet_timed(desc.codec_id)
        || desc.codec_id == CodecId::Eac3
        || desc.time_base != Rational::new(1, desc.params.audio()?.sample_rate as i32)
    {
        return None;
    }
    if let Some(s) = last
        && (s.cts_offset != 0
            || end <= s.dts
            || s.dts.checked_add(i64::from(s.duration))? != desc.duration)
    {
        return None;
    }
    Some(wedeo_core::AudioExtent::StoredMedia(desc.duration))
}

/// mov_finalize_packet clamps the final packet on the presentation clock.
/// A packet starting at or beyond that extent gets no end-discard side data.
pub(super) fn classic_keep(
    desc: &TrackDescriptor,
    pkt: &Packet,
    delay: i64,
    edit: EditSegment,
    frame_ticks: i64,
) -> i64 {
    let pts = pkt
        .pts
        .raw()
        .saturating_sub(edit.media_time.raw())
        .saturating_add(delay);
    let movie_end = delay.saturating_add(edit.duration);
    let limit = desc.duration.min(movie_end);
    if pts < limit {
        pkt.duration.min(limit.saturating_sub(pts))
    } else if matches!(desc.codec_id, CodecId::Mp3 | CodecId::Mp2)
        && (delay == 0 || pts >= movie_end)
    {
        0
    } else {
        frame_ticks
    }
}

fn stored_window(
    desc: &TrackDescriptor,
    pkt: &Packet,
    delay: i64,
    edit: EditSegment,
    frame: u32,
) -> Option<u32> {
    let wedeo_core::AudioExtent::StoredMedia(total) = desc.audio_extent? else {
        return None;
    };
    let at = pkt.pts.get()?;
    if at.checked_add(pkt.duration)? != total
        || at >= edit.media_time.get()?.checked_add(edit.duration)?
    {
        return None;
    }
    u32::try_from(classic_keep(desc, pkt, delay, edit, i64::from(frame)))
        .ok()
        .map(|n| n.min(frame))
}

pub(super) fn indexed(track: &TrackDescriptor, samples: &[SampleEntry]) -> Option<AudioGapless> {
    let audio = track.params.audio()?;
    let (delay, priming, span) = if track.edit_list.is_empty() {
        (0, 0, track.duration)
    } else {
        let (delay, edit) = track.single_media_edit()?;
        (delay, edit.media_time.get()?, edit.duration)
    };
    let media_rate = u32::try_from(track.time_base.den).ok()?;
    if !matches!(track.codec_id, CodecId::Aac | CodecId::Mp2 | CodecId::Mp3)
        // A delayed AAC track can still start decoding at or before movie
        // time zero. The writer can then align its unsigned gapless clock
        // with a common, nonnegative shift across all tracks.
        || (delay != 0 && (track.codec_id != CodecId::Aac || delay > priming))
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
    let coded_last = i64::try_from(rest.len()).ok()?.checked_mul(frame)?;
    let end = last
        .dts
        .checked_add(i64::from(last.duration))?
        .min(priming.checked_add(span)?);
    // A wholly discarded MP3 flush packet can start early on the encoder
    // clock. Every audible packet must still start on the coded sample grid.
    let flush_overlap = track.codec_id == CodecId::Mp3 && end <= last.dts;
    if last.cts_offset != 0
        || !(1..=frame).contains(&i64::from(last.duration))
        || (!flush_overlap && last.dts != coded_last)
        || !(0..frame).contains(&coded_last.checked_sub(last.dts)?)
    {
        return None;
    }
    for (i, s) in rest.iter().enumerate() {
        let start = i64::try_from(i).ok()?.checked_mul(frame)?;
        let duration = if flush_overlap && i + 1 == rest.len() {
            last.dts.checked_sub(start)?
        } else {
            frame
        };
        if s.cts_offset != 0 || s.dts != start || i64::from(s.duration) != duration {
            return None;
        }
    }
    let padding = coded_last.checked_add(frame)?.checked_sub(end)?;
    let padding = u32::try_from(padding.checked_mul(scale)?).ok()?;
    if end <= priming
        || !valid_padding(track.codec_id, audio.frame_size, padding)
        || (padding == 0 && (track.codec_id == CodecId::Aac || priming == 0))
    {
        return None;
    }
    Some(AudioGapless {
        priming: priming_samples as u32,
        padding,
        presentation: (end - priming).checked_mul(scale)? as u64,
    })
}

// A fragment boundary alone does not end the track. Only shorten a decoded
// window that crosses the explicit edit end. Its trun can be more precise
// than the original edit's movie timescale.
pub(super) fn trim_fragment(desc: &TrackDescriptor, pkt: &mut Packet, report: bool, frame: u32) {
    if !packet_timed(desc.codec_id) || (report && desc.indexed_gapless().is_none()) {
        return;
    }
    let Some((delay, edit)) = desc.single_media_edit() else {
        return;
    };
    let Some(audio) = desc.params.audio() else {
        return;
    };
    if audio.sample_rate == 0 || frame == 0 {
        return;
    }
    if let Some(keep) = stored_window(desc, pkt, delay, edit, frame) {
        if keep < frame {
            pkt.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: frame - keep,
            });
        }
        return;
    }
    if edit.duration == 0 {
        if !report
            && pkt.time_base == Rational::new(1, audio.sample_rate as i32)
            && (0..i64::from(frame)).contains(&pkt.duration)
        {
            pkt.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: frame - pkt.duration as u32,
            });
        }
        return;
    }
    let remaining = edit
        .media_time
        .raw()
        .saturating_add(edit.duration)
        .saturating_sub(pkt.pts.raw());
    let tb = Rational::new(1, audio.sample_rate as i32);
    let coded = i64::from(frame);
    if remaining <= 0 && desc.codec_id != CodecId::Aac {
        pkt.side_data.push(SideData::SampleTrim {
            skip_start: 0,
            skip_end: frame,
        });
    } else if remaining > 0 && rescale_q(remaining, pkt.time_base, tb) < coded {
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

/// mov_fix_index aligns Vorbis in-points to the next complete window.
/// Earlier windows establish overlap. FFmpeg can store a short last trun
/// and a finite edit on the same packet; apply its discard only once.
pub(super) fn trim_vorbis_fragment(
    desc: &TrackDescriptor,
    samples: &[SampleEntry],
    pkt: &mut Packet,
    window: i64,
    report: bool,
) {
    if report {
        trim_fragment(desc, pkt, true, window as u32);
        return;
    }
    let Some((delay, edit)) = desc.single_media_edit() else {
        return;
    };
    let start = edit.media_time.raw();
    let pts = pkt.pts.raw();
    if pts < start || (edit.duration > 0 && pts >= start.saturating_add(edit.duration)) {
        pkt.flags.insert(PacketFlags::DISCARD);
        return;
    }
    let i = samples.partition_point(|s| s.dts < start);
    let Some(aligned) = samples.get(i) else {
        return;
    };
    let keep = if aligned.dts == start
        && let Some(n) = stored_window(desc, pkt, delay, edit, window as u32)
    {
        i64::from(n)
    } else if edit.duration > 0 {
        let remaining = aligned
            .dts
            .saturating_add(edit.duration)
            .saturating_sub(pts);
        if pkt.duration > remaining {
            window.saturating_sub(pkt.duration.saturating_sub(remaining))
        } else {
            pkt.duration
        }
    } else {
        pkt.duration
            .saturating_add(aligned.dts.saturating_sub(start))
    }
    .clamp(0, window);
    if keep < window {
        pkt.side_data.push(SideData::SampleTrim {
            skip_start: 0,
            skip_end: (window - keep) as u32,
        });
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
    gap: AudioGapless,
    desc: &TrackDescriptor,
    samples: &[SampleEntry],
) -> Result<()> {
    let fixed = !variable_window(desc.codec_id);
    let frame = desc.params.audio().map_or(0, |a| a.frame_size);
    let mut ticks = 0i64;
    for (i, s) in samples.iter().enumerate() {
        let short_tail = i + 1 == samples.len()
            && (frame.saturating_sub(gap.padding)..=frame).contains(&s.duration);
        if s.size == 0
            || s.duration == 0
            || s.cts_offset != 0
            || s.dts != ticks
            || (fixed && s.duration != frame && !short_tail)
        {
            return Err(Error::invalid_data(
                "mp4/gapless",
                "fragment sample clock differs from gapless declaration",
            ));
        }
        ticks = ticks
            .checked_add(i64::from(if fixed { frame } else { s.duration }))
            .ok_or_else(|| Error::invalid_data("mp4/gapless", "coded clock overflow"))?;
    }
    if Some(ticks as u64) != gap.coded() {
        return Err(Error::invalid_data(
            "mp4/gapless",
            "fragment sample count differs from gapless declaration",
        ));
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
