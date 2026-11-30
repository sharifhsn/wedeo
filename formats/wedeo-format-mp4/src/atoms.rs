//! MP4 / ISOBMFF box (atom) building utilities for classic faststart and fragmented MP4 (fMP4).

use wedeo_core::{
    Chapter, CodecId, ColorDesc, ColorRange, EditSegment, MediaType, Rational, rescale_q,
};

use crate::boxes::{self, IDENTITY_MATRIX_I32};
use crate::muxer::{FragmentTrackData, TrackState};

// ---------------------------------------------------------------------------
// Core box primitives
// ---------------------------------------------------------------------------

/// Build a box: 4-byte size (big-endian) + 4-byte type + content.
pub fn mp4_box(box_type: &[u8; 4], content: &[u8]) -> Vec<u8> {
    let size = (8 + content.len()) as u32;
    let mut buf = Vec::with_capacity(size as usize);
    buf.extend_from_slice(&size.to_be_bytes());
    buf.extend_from_slice(box_type);
    buf.extend_from_slice(content);
    buf
}

/// Build a full box: size + type + version(1) + flags(3) + content.
pub fn full_box(box_type: &[u8; 4], version: u8, flags: u32, content: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + content.len());
    let version_flags = (u32::from(version) << 24) | (flags & 0x00FF_FFFF);
    inner.extend_from_slice(&version_flags.to_be_bytes());
    inner.extend_from_slice(content);
    mp4_box(box_type, &inner)
}

fn write_matrix_bytes(matrix: &[i32; 9]) -> [u8; 36] {
    let mut out = [0u8; 36];
    for (i, &v) in matrix.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Top-level boxes
// ---------------------------------------------------------------------------

/// Build `ftyp` box. Audio-only files use `M4A ` branding; fragmented files include `iso5`/`cmfc`.
pub fn write_ftyp(has_video: bool, has_audio: bool, fragmented: bool) -> Vec<u8> {
    let mut content = Vec::with_capacity(32);
    if fragmented {
        content.extend_from_slice(b"iso5");
        content.extend_from_slice(&0x200u32.to_be_bytes());
        content.extend_from_slice(b"isom");
        content.extend_from_slice(b"iso2");
        content.extend_from_slice(b"iso5");
        content.extend_from_slice(b"iso6");
        content.extend_from_slice(b"cmfc");
        if has_video {
            content.extend_from_slice(b"avc1");
        }
        content.extend_from_slice(b"mp41");
    } else {
        if has_audio && !has_video {
            content.extend_from_slice(b"M4A ");
        } else {
            content.extend_from_slice(b"isom");
        }
        content.extend_from_slice(&0x200u32.to_be_bytes());
        content.extend_from_slice(b"isom");
        content.extend_from_slice(b"iso2");
        if has_video {
            content.extend_from_slice(b"avc1");
        }
        if has_audio && !has_video {
            content.extend_from_slice(b"M4A ");
        }
        content.extend_from_slice(b"mp41");
    }
    mp4_box(b"ftyp", &content)
}

fn rescale_duration(duration_ts: u64, media_timescale: u32, movie_timescale: u32) -> u64 {
    if media_timescale == 0 {
        return 0;
    }
    let ts = u128::from(media_timescale);
    let ticks = (u128::from(duration_ts) * u128::from(movie_timescale) + ts / 2) / ts;
    u64::try_from(ticks).unwrap_or(u64::MAX)
}

/// Build the complete `moov` box for all tracks (classic or fragmented with `mvex`).
pub fn write_moov(
    tracks: &[TrackState],
    movie_timescale: u32,
    fragmented: bool,
    metadata: &[(String, String)],
    chapters: &[Chapter],
    omit_empty_tracks: bool,
) -> Vec<u8> {
    let duration_in_movie = |t: &TrackState| {
        if t.negative_end.is_some()
            || t.sample_count == 0 && (tracks.len() != 1 || t.indexed_gapless.is_none())
        {
            return 0;
        }
        if t.edit_list.is_empty() {
            return rescale_duration(t.duration_ts, t.timescale, movie_timescale);
        }
        let movie_tb = Rational::new(1, movie_timescale as i32);
        t.edit_list
            .iter()
            .map(|e| edit_duration(e, movie_tb))
            .fold(0u64, u64::saturating_add)
    };
    let movie_duration = tracks.iter().map(duration_in_movie).max().unwrap_or(0);

    let next_track_id = tracks.len() as u32 + 1;
    let mvhd = write_mvhd(movie_timescale, movie_duration, next_track_id);

    let mut moov_content = Vec::new();
    moov_content.extend_from_slice(&mvhd);
    // With a populated stts, mov.c clamps the reader's duration to that
    // prefix before parsing udta. Applying a whole-file remainder there
    // would discard audible samples from the middle of a live movie.
    let tag_gapless = !fragmented || tracks.iter().all(|t| t.sample_count == 0);
    for (i, track) in tracks.iter().enumerate() {
        if omit_empty_tracks && !fragmented && track.sample_count == 0 {
            continue;
        }
        let track_id = i as u32 + 1;
        let track_duration_movie = duration_in_movie(track);
        let trak = write_trak(
            track,
            track_id,
            track_duration_movie,
            movie_timescale,
            fragmented,
        );
        moov_content.extend_from_slice(&trak);
        // The freeform tag applies to the immediately preceding soundtrack in
        // the MOV reader. Keep the original track order and a single movie udta.
        if tag_gapless && track.indexed_gapless.is_some() {
            moov_content.extend_from_slice(&write_udta(metadata, chapters, track.indexed_gapless));
        }
    }

    if fragmented {
        moov_content.extend_from_slice(&write_mvex(tracks));
    }

    if (!metadata.is_empty() || !chapters.is_empty())
        && (!tag_gapless || tracks.iter().all(|t| t.indexed_gapless.is_none()))
    {
        let udta = write_udta(metadata, chapters, None);
        if !udta.is_empty() {
            moov_content.extend_from_slice(&udta);
        }
    }

    mp4_box(b"moov", &moov_content)
}

/// Build `udta` box containing iTunes `meta`/`ilst` tags and/or Nero `chpl` chapters.
fn write_udta(
    metadata: &[(String, String)],
    chapters: &[Chapter],
    gap: Option<wedeo_core::AudioGapless>,
) -> Vec<u8> {
    let mut udta_content = Vec::new();
    let meta = write_itunes_meta(metadata, gap);
    if !meta.is_empty() {
        udta_content.extend_from_slice(&meta);
    }
    let chpl = write_nero_chpl(chapters);
    if !chpl.is_empty() {
        udta_content.extend_from_slice(&chpl);
    }
    if udta_content.is_empty() {
        return Vec::new();
    }
    mp4_box(b"udta", &udta_content)
}

/// Build Nero `chpl` chapter list full-box (version 1, timestamps in 100ns units).
fn write_nero_chpl(chapters: &[Chapter]) -> Vec<u8> {
    if chapters.is_empty() {
        return Vec::new();
    }
    let chpl_tb = Rational::new(1, 10_000_000);
    let mut c = Vec::with_capacity(5 + chapters.len() * 24);
    c.push(0u8); // reserved byte (chpl v1)
    c.extend_from_slice(&(chapters.len() as u32).to_be_bytes());
    for (idx, ch) in chapters.iter().enumerate() {
        let start_raw = ch.start.get().unwrap_or(0).max(0);
        let start_100ns = if ch.time_base.is_valid() {
            rescale_q(start_raw, ch.time_base, chpl_tb).max(0) as u64
        } else {
            start_raw as u64
        };
        let fallback = format!("Chapter {}", idx + 1);
        let title = ch
            .metadata
            .get("title")
            .filter(|s| !s.is_empty())
            .unwrap_or(&fallback);
        // Nero chpl stores a 1-byte length prefix (max 255 UTF-8 bytes).
        let mut title_bytes = title.as_bytes();
        if title_bytes.len() > 255 {
            let mut cut = 255;
            while cut > 0 && !title.is_char_boundary(cut) {
                cut -= 1;
            }
            title_bytes = &title.as_bytes()[..cut];
        }
        c.extend_from_slice(&start_100ns.to_be_bytes());
        c.push(title_bytes.len() as u8);
        c.extend_from_slice(title_bytes);
    }
    full_box(b"chpl", 1, 0, &c)
}

/// Build standard iTunes/MP4 `meta` -> `hdlr("mdir")` + `ilst` box.
fn write_itunes_meta(
    metadata: &[(String, String)],
    gap: Option<wedeo_core::AudioGapless>,
) -> Vec<u8> {
    let mut ilst_content = Vec::new();
    for (k, v) in metadata {
        if v.is_empty() {
            continue;
        }
        let atom: Option<[u8; 4]> = match k.to_ascii_lowercase().as_str() {
            "title" => Some(*b"\xA9nam"),
            "artist" => Some(*b"\xA9ART"),
            "album" => Some(*b"\xA9alb"),
            "album_artist" => Some(*b"aART"),
            "date" | "year" => Some(*b"\xA9day"),
            "genre" => Some(*b"\xA9gen"),
            "comment" => Some(*b"\xA9cmt"),
            "description" => Some(*b"desc"),
            "synopsis" => Some(*b"ldes"),
            "encoder" | "tool" => Some(*b"\xA9too"),
            "composer" => Some(*b"\xA9wrt"),
            "grouping" => Some(*b"\xA9grp"),
            "copyright" => Some(*b"cprt"),
            "lyrics" => Some(*b"\xA9lyr"),
            _ => None,
        };
        if let Some(tag_id) = atom {
            // `data` atom: type=1 (UTF-8 text), locale=0, then UTF-8 payload.
            let mut data_payload = Vec::with_capacity(8 + v.len());
            data_payload.extend_from_slice(&1u32.to_be_bytes());
            data_payload.extend_from_slice(&0u32.to_be_bytes());
            data_payload.extend_from_slice(v.as_bytes());
            let data_box = mp4_box(b"data", &data_payload);
            ilst_content.extend_from_slice(&mp4_box(&tag_id, &data_box));
        }
    }
    if let Some(g) = gap {
        let mut custom = full_box(b"mean", 0, 0, b"com.apple.iTunes");
        custom.extend_from_slice(&full_box(b"name", 0, 0, b"iTunSMPB"));
        let mut data = vec![0; 4]; // locale
        let value = format!(
            " 00000000 {:08X} {:08X} {:016X} 00000000 00000000 00000000 00000000 00000000 00000000 00000000 00000000",
            g.priming, g.padding, g.presentation
        );
        data.extend_from_slice(value.as_bytes());
        custom.extend_from_slice(&full_box(b"data", 0, 1, &data));
        ilst_content.extend_from_slice(&mp4_box(b"----", &custom));
    }
    if ilst_content.is_empty() {
        return Vec::new();
    }

    // `hdlr` inside `meta`: handler_type = "mdir", manufacturer = "appl".
    let mut hdlr_payload = Vec::with_capacity(21);
    hdlr_payload.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    hdlr_payload.extend_from_slice(b"mdir");
    hdlr_payload.extend_from_slice(b"appl");
    hdlr_payload.extend_from_slice(&0u32.to_be_bytes());
    hdlr_payload.extend_from_slice(&0u32.to_be_bytes());
    hdlr_payload.push(0u8); // empty name NUL terminator
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_payload);
    let ilst = mp4_box(b"ilst", &ilst_content);

    let mut meta_content = Vec::with_capacity(hdlr.len() + ilst.len());
    meta_content.extend_from_slice(&hdlr);
    meta_content.extend_from_slice(&ilst);
    full_box(b"meta", 0, 0, &meta_content)
}

fn write_mvex(tracks: &[TrackState]) -> Vec<u8> {
    let mut content = Vec::with_capacity(tracks.len() * 32);
    for (i, _track) in tracks.iter().enumerate() {
        let track_id = i as u32 + 1;
        let mut c = Vec::with_capacity(20);
        c.extend_from_slice(&track_id.to_be_bytes());
        c.extend_from_slice(&1u32.to_be_bytes()); // default_sample_description_index
        c.extend_from_slice(&0u32.to_be_bytes()); // default_sample_duration
        c.extend_from_slice(&0u32.to_be_bytes()); // default_sample_size
        c.extend_from_slice(&0u32.to_be_bytes()); // default_sample_flags
        content.extend_from_slice(&full_box(b"trex", 0, 0, &c));
    }
    mp4_box(b"mvex", &content)
}

/// Build a `moof` box for a fragment.
pub fn write_moof<P>(sequence_number: u32, frags: &[FragmentTrackData<P>]) -> Vec<u8> {
    let mut moof_content = Vec::new();
    moof_content.extend_from_slice(&full_box(b"mfhd", 0, 0, &sequence_number.to_be_bytes()));
    for frag in frags.iter().filter(|f| !f.samples.is_empty()) {
        moof_content.extend_from_slice(&write_traf(frag));
    }
    mp4_box(b"moof", &moof_content)
}

fn write_traf<P>(frag: &FragmentTrackData<P>) -> Vec<u8> {
    let mut content = Vec::new();
    // tfhd: flags = 0x020000 (default-base-is-moof)
    content.extend_from_slice(&full_box(
        b"tfhd",
        0,
        0x020000,
        &frag.track_id.to_be_bytes(),
    ));
    // tfdt: version 1 (64-bit baseMediaDecodeTime)
    content.extend_from_slice(&full_box(
        b"tfdt",
        1,
        0,
        &frag.base_decode_time.to_be_bytes(),
    ));
    // trun: data-offset(0x1) | sample-duration(0x100) | sample-size(0x200) | sample-flags(0x400) | cts(0x800)
    let has_cts = frag.samples.iter().any(|s| s.cts_offset != 0);
    let mut trun_flags: u32 = 0x000001 | 0x000100 | 0x000200 | 0x000400;
    if has_cts {
        trun_flags |= 0x000800;
    }
    let has_neg_cts = frag.samples.iter().any(|s| s.cts_offset < 0);
    let trun_version = u8::from(has_neg_cts);

    let mut trun_c = Vec::with_capacity(8 + frag.samples.len() * 16);
    trun_c.extend_from_slice(&(frag.samples.len() as u32).to_be_bytes());
    trun_c.extend_from_slice(&frag.data_offset.to_be_bytes());
    for s in &frag.samples {
        trun_c.extend_from_slice(&s.duration.to_be_bytes());
        trun_c.extend_from_slice(&s.size.to_be_bytes());
        let sflags: u32 = if s.is_key { 0x0200_0000 } else { 0x0101_0000 };
        trun_c.extend_from_slice(&sflags.to_be_bytes());
        if has_cts {
            trun_c.extend_from_slice(&(s.cts_offset as u32).to_be_bytes());
        }
    }
    content.extend_from_slice(&full_box(b"trun", trun_version, trun_flags, &trun_c));
    mp4_box(b"traf", &content)
}

// ---------------------------------------------------------------------------
// Movie-level boxes
// ---------------------------------------------------------------------------

fn write_mvhd(timescale: u32, duration: u64, next_track_id: u32) -> Vec<u8> {
    let version = u8::from(duration > u64::from(u32::MAX));
    let mut c = Vec::with_capacity(108);
    if version == 1 {
        c.extend_from_slice(&0u64.to_be_bytes());
        c.extend_from_slice(&0u64.to_be_bytes());
        c.extend_from_slice(&timescale.to_be_bytes());
        c.extend_from_slice(&duration.to_be_bytes());
    } else {
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&timescale.to_be_bytes());
        c.extend_from_slice(&(duration as u32).to_be_bytes());
    }
    c.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    c.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    c.extend_from_slice(&[0u8; 10]); // reserved
    c.extend_from_slice(&boxes::IDENTITY_MATRIX_BYTES);
    c.extend_from_slice(&[0u8; 24]); // pre_defined
    c.extend_from_slice(&next_track_id.to_be_bytes());
    full_box(b"mvhd", version, 0, &c)
}

// ---------------------------------------------------------------------------
// Track boxes
// ---------------------------------------------------------------------------

fn write_trak(
    track: &TrackState,
    track_id: u32,
    duration_movie: u64,
    movie_timescale: u32,
    fragmented: bool,
) -> Vec<u8> {
    let mut content = Vec::new();
    let track_duration = track
        .negative_end
        .map_or(duration_movie, |end| u64::from(end.track as u32));
    content.extend_from_slice(&write_tkhd(track, track_id, track_duration));
    if !track.edit_list.is_empty() {
        content.extend_from_slice(&write_edts(
            &track.edit_list,
            movie_timescale,
            track.timescale,
            track.negative_end,
        ));
    }
    content.extend_from_slice(&write_mdia(track, fragmented));
    if !track.quicktime {
        crate::track_kind::write(&mut content, track.disposition);
    }
    mp4_box(b"trak", &content)
}

fn write_tkhd(track: &TrackState, track_id: u32, duration_movie: u64) -> Vec<u8> {
    let version = u8::from(duration_movie > u64::from(u32::MAX));
    let mut c = Vec::with_capacity(92);
    if version == 1 {
        c.extend_from_slice(&0u64.to_be_bytes());
        c.extend_from_slice(&0u64.to_be_bytes());
        c.extend_from_slice(&track_id.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&duration_movie.to_be_bytes());
    } else {
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&track_id.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&(duration_movie as u32).to_be_bytes());
    }
    c.extend_from_slice(&[0u8; 8]); // reserved
    c.extend_from_slice(&0u16.to_be_bytes()); // layer
    c.extend_from_slice(&track.alternate_group.to_be_bytes()); // alternate_group
    let volume: u16 = if track.media_type == MediaType::Audio {
        0x0100
    } else {
        0
    };
    c.extend_from_slice(&volume.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    let matrix = track.display_matrix.unwrap_or(IDENTITY_MATRIX_I32);
    c.extend_from_slice(&write_matrix_bytes(&matrix));
    c.extend_from_slice(&(track.width << 16).to_be_bytes());
    c.extend_from_slice(&(track.height << 16).to_be_bytes());
    full_box(b"tkhd", version, 0x02 | u32::from(track.enabled), &c)
}

fn edit_duration(seg: &EditSegment, movie_tb: Rational) -> u64 {
    if seg.time_base.is_valid() {
        wedeo_core::rescale_q_rnd(
            seg.duration,
            seg.time_base,
            movie_tb,
            wedeo_core::Rounding::Up,
            false,
        )
        .max(0) as u64
    } else {
        seg.duration.max(0) as u64
    }
}

fn write_edts(
    edits: &[EditSegment],
    movie_timescale: u32,
    media_timescale: u32,
    negative_end: Option<super::muxer::NegativeTrackEnd>,
) -> Vec<u8> {
    let movie_tb = Rational::new(1, movie_timescale.max(1) as i32);
    let mut use_v1 = false;
    let mut entries = Vec::with_capacity(edits.len());

    for seg in edits {
        let dur = edit_duration(seg, movie_tb);
        let mt = seg.media_time.get().map_or(-1, |t| {
            if seg.time_base.is_valid() {
                rescale_q(t, seg.time_base, Rational::new(1, media_timescale as i32))
            } else {
                t
            }
        });
        if dur > u64::from(u32::MAX) || mt > i64::from(i32::MAX) || mt < i64::from(i32::MIN) {
            use_v1 = true;
        }
        let (rate_int, rate_frac) = if seg.rate.is_valid() {
            let fp = ((i64::from(seg.rate.num) << 16) / i64::from(seg.rate.den)) as i32;
            ((fp >> 16) as i16, (fp & 0xFFFF) as u16 as i16)
        } else {
            (1i16, 0i16)
        };
        entries.push((dur, mt, rate_int, rate_frac));
    }

    let version = u8::from(negative_end.map_or(use_v1, |end| end.wide_edit));
    let mut c = Vec::with_capacity(4 + entries.len() * 20);
    c.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for (dur, mt, ri, rf) in entries {
        let dur = negative_end.map_or(dur, |end| end.edit as u64);
        if version == 1 {
            c.extend_from_slice(&dur.to_be_bytes());
            c.extend_from_slice(&mt.to_be_bytes());
        } else {
            c.extend_from_slice(&(dur as u32).to_be_bytes());
            c.extend_from_slice(&(mt as i32).to_be_bytes());
        }
        c.extend_from_slice(&ri.to_be_bytes());
        c.extend_from_slice(&rf.to_be_bytes());
    }
    let elst = full_box(b"elst", version, 0, &c);
    mp4_box(b"edts", &elst)
}

// ---------------------------------------------------------------------------
// Media boxes
// ---------------------------------------------------------------------------

fn write_mdia(track: &TrackState, fragmented: bool) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_mdhd(track, fragmented));
    content.extend_from_slice(&write_hdlr(track));
    content.extend_from_slice(&write_minf(track, fragmented));
    mp4_box(b"mdia", &content)
}

fn write_mdhd(track: &TrackState, fragmented: bool) -> Vec<u8> {
    let dur = if fragmented {
        track
            .indexed_gapless
            .and_then(|g| g.coded())
            .or_else(|| match track.audio_extent {
                Some(wedeo_core::AudioExtent::StoredMedia(ticks)) => u64::try_from(ticks).ok(),
                _ => None,
            })
            .unwrap_or(if track.sample_count > 0 {
                track.duration_ts
            } else {
                0
            })
    } else {
        track.duration_ts
    };
    let version = u8::from(dur >= u64::from(u32::MAX));
    let mut c = Vec::with_capacity(32);
    if version == 1 {
        c.extend_from_slice(&0u64.to_be_bytes());
        c.extend_from_slice(&0u64.to_be_bytes());
        c.extend_from_slice(&track.timescale.to_be_bytes());
        c.extend_from_slice(&dur.to_be_bytes());
    } else {
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&0u32.to_be_bytes());
        c.extend_from_slice(&track.timescale.to_be_bytes());
        c.extend_from_slice(&(dur as u32).to_be_bytes());
    }
    let lang = boxes::pack_mdhd_language(track.language.as_deref());
    c.extend_from_slice(&lang.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes());
    full_box(b"mdhd", version, 0, &c)
}

fn write_hdlr(track: &TrackState) -> Vec<u8> {
    let (handler_type, name) = match track.media_type {
        MediaType::Video => (b"vide", b"VideoHandler\0" as &[u8]),
        MediaType::Audio => (b"soun", b"SoundHandler\0" as &[u8]),
        _ => (b"data", b"DataHandler\0" as &[u8]),
    };
    let mut c = Vec::with_capacity(24 + name.len());
    c.extend_from_slice(&0u32.to_be_bytes());
    c.extend_from_slice(handler_type);
    c.extend_from_slice(&[0u8; 12]);
    c.extend_from_slice(name);
    full_box(b"hdlr", 0, 0, &c)
}

// ---------------------------------------------------------------------------
// Media information boxes
// ---------------------------------------------------------------------------

fn write_minf(track: &TrackState, fragmented: bool) -> Vec<u8> {
    let mut content = Vec::new();
    match track.media_type {
        MediaType::Video => content.extend_from_slice(&write_vmhd()),
        MediaType::Audio => content.extend_from_slice(&write_smhd()),
        _ => {}
    }
    content.extend_from_slice(&write_dinf());
    content.extend_from_slice(&write_stbl(track, fragmented));
    mp4_box(b"minf", &content)
}

fn write_vmhd() -> Vec<u8> {
    let mut c = Vec::with_capacity(8);
    c.extend_from_slice(&0u16.to_be_bytes());
    c.extend_from_slice(&[0u8; 6]);
    full_box(b"vmhd", 0, 1, &c)
}

fn write_smhd() -> Vec<u8> {
    let mut c = Vec::with_capacity(4);
    c.extend_from_slice(&0u16.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes());
    full_box(b"smhd", 0, 0, &c)
}

fn write_dinf() -> Vec<u8> {
    let url_box = full_box(b"url ", 0, 0x01, &[]);
    let mut dref_content = Vec::with_capacity(4 + url_box.len());
    dref_content.extend_from_slice(&1u32.to_be_bytes());
    dref_content.extend_from_slice(&url_box);
    let dref = full_box(b"dref", 0, 0, &dref_content);
    mp4_box(b"dinf", &dref)
}

// ---------------------------------------------------------------------------
// Sample table boxes
// ---------------------------------------------------------------------------

fn write_stbl(track: &TrackState, fragmented: bool) -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(&write_stsd(track));
    if fragmented && track.sample_count == 0 {
        let empty = 0u32.to_be_bytes();
        content.extend_from_slice(&full_box(b"stts", 0, 0, &empty));
        content.extend_from_slice(&full_box(b"stsc", 0, 0, &empty));
        content.extend_from_slice(&full_box(b"stsz", 0, 0, &[0u8; 8]));
        content.extend_from_slice(&full_box(b"stco", 0, 0, &empty));
    } else if let Some(chunks) = &track.pcm_chunk_counts {
        let count: u32 = chunks.iter().sum();
        let mut stts = 1u32.to_be_bytes().to_vec();
        stts.extend(count.to_be_bytes());
        stts.extend(1u32.to_be_bytes());
        content.extend(full_box(b"stts", 0, 0, &stts));
        let mut runs = Vec::new();
        for (i, &frames) in chunks.iter().enumerate() {
            if i == 0 || frames != chunks[i - 1] {
                runs.extend((i as u32 + 1).to_be_bytes());
                runs.extend(frames.to_be_bytes());
                runs.extend(1u32.to_be_bytes());
            }
        }
        let mut stsc = ((runs.len() / 12) as u32).to_be_bytes().to_vec();
        stsc.extend(runs);
        content.extend(full_box(b"stsc", 0, 0, &stsc));
        let mut stsz = track.pcm_frame_bytes.unwrap_or(1).to_be_bytes().to_vec();
        stsz.extend(count.to_be_bytes());
        content.extend(full_box(b"stsz", 0, 0, &stsz));
        content.extend(write_chunk_offsets(track));
    } else {
        content.extend_from_slice(&write_stts(track));
        if track.has_cts {
            content.extend_from_slice(&write_ctts(track));
        }
        content.extend_from_slice(&write_stsc());
        content.extend_from_slice(&write_stsz(track));
        content.extend_from_slice(&write_chunk_offsets(track));
        if track.media_type == MediaType::Video
            && !track.sync_samples.is_empty()
            && track.sync_samples.len() != track.sample_count as usize
        {
            content.extend_from_slice(&write_stss(track));
        }
    }
    mp4_box(b"stbl", &content)
}

fn write_stsd(track: &TrackState) -> Vec<u8> {
    let entry = match track.codec_id {
        CodecId::Mpeg4
        | CodecId::Mjpeg
        | CodecId::Jpeg2000
        | CodecId::H264
        | CodecId::Hevc
        | CodecId::Av1
        | CodecId::Vp9
        | CodecId::Prores => write_visual_entry(track),
        CodecId::Mp2 | CodecId::Mp3 if track.quicktime => {
            let tag = if track.codec_id == CodecId::Mp2 {
                b".mp2"
            } else {
                b".mp3"
            };
            mp4_box(tag, &write_audio_header(track, 16))
        }
        CodecId::Aac | CodecId::Vorbis | CodecId::Mp3 | CodecId::Mp2 => write_mp4a_entry(track),
        CodecId::Alac => write_alac_entry(track),
        CodecId::AdpcmImaQt | CodecId::AdpcmMs | CodecId::AdpcmImaWav => write_adpcm_entry(track),
        CodecId::Opus => write_opus_entry(track),
        CodecId::Flac => write_flac_entry(track),
        CodecId::Ac3 | CodecId::Eac3 => write_ac3_entry(track),
        _ => write_pcm_audio_entry(track),
    };
    let mut c = Vec::with_capacity(4 + entry.len());
    c.extend_from_slice(&1u32.to_be_bytes());
    c.extend_from_slice(&entry);
    let extended_pcm = !track.quicktime
        && track.sample_rate > u32::from(u16::MAX)
        && iso_pcm(track.codec_id).is_some();
    full_box(b"stsd", u8::from(extended_pcm), 0, &c)
}

fn write_stts(track: &TrackState) -> Vec<u8> {
    let entries = rle_encode(&track.sample_durations);
    let mut c = Vec::with_capacity(4 + entries.len() * 8);
    c.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(count, delta) in &entries {
        c.extend_from_slice(&count.to_be_bytes());
        c.extend_from_slice(&delta.to_be_bytes());
    }
    full_box(b"stts", 0, 0, &c)
}

fn write_ctts(track: &TrackState) -> Vec<u8> {
    let entries = rle_encode_i32(&track.cts_offsets);
    let mut c = Vec::with_capacity(4 + entries.len() * 8);
    c.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(count, offset) in &entries {
        c.extend_from_slice(&count.to_be_bytes());
        c.extend_from_slice(&(offset as u32).to_be_bytes());
    }
    let version = u8::from(track.cts_offsets.iter().any(|&o| o < 0));
    full_box(b"ctts", version, 0, &c)
}

fn write_stsc() -> Vec<u8> {
    let mut c = Vec::with_capacity(16);
    c.extend_from_slice(&1u32.to_be_bytes());
    c.extend_from_slice(&1u32.to_be_bytes());
    c.extend_from_slice(&1u32.to_be_bytes());
    c.extend_from_slice(&1u32.to_be_bytes());
    full_box(b"stsc", 0, 0, &c)
}

fn write_stsz(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(8 + track.sample_sizes.len() * 4);
    // movenc uses a constant stsz when possible. mov.c's single-tick
    // audio indexing path takes its byte size from this field.
    let constant = track
        .sample_sizes
        .first()
        .copied()
        .filter(|size| track.sample_sizes.iter().all(|s| s == size))
        .unwrap_or(0);
    c.extend_from_slice(&constant.to_be_bytes());
    c.extend_from_slice(&track.sample_count.to_be_bytes());
    if constant == 0 {
        for &size in &track.sample_sizes {
            c.extend_from_slice(&size.to_be_bytes());
        }
    }
    full_box(b"stsz", 0, 0, &c)
}

fn write_chunk_offsets(track: &TrackState) -> Vec<u8> {
    let needs_64bit = track.chunk_offsets.iter().any(|&o| o > u64::from(u32::MAX));
    if needs_64bit {
        let mut c = Vec::with_capacity(4 + track.chunk_offsets.len() * 8);
        c.extend_from_slice(&(track.chunk_offsets.len() as u32).to_be_bytes());
        for &offset in &track.chunk_offsets {
            c.extend_from_slice(&offset.to_be_bytes());
        }
        full_box(b"co64", 0, 0, &c)
    } else {
        let mut c = Vec::with_capacity(4 + track.chunk_offsets.len() * 4);
        c.extend_from_slice(&(track.chunk_offsets.len() as u32).to_be_bytes());
        for &offset in &track.chunk_offsets {
            c.extend_from_slice(&(offset as u32).to_be_bytes());
        }
        full_box(b"stco", 0, 0, &c)
    }
}

fn write_stss(track: &TrackState) -> Vec<u8> {
    let mut c = Vec::with_capacity(4 + track.sync_samples.len() * 4);
    c.extend_from_slice(&(track.sync_samples.len() as u32).to_be_bytes());
    for &sample_num in &track.sync_samples {
        c.extend_from_slice(&sample_num.to_be_bytes());
    }
    full_box(b"stss", 0, 0, &c)
}

// ---------------------------------------------------------------------------
// Sample description entries
// ---------------------------------------------------------------------------

fn write_visual_entry(track: &TrackState) -> Vec<u8> {
    let tag = track.codec_tag.to_be_bytes();
    let fourcc = match track.codec_id {
        CodecId::Jpeg2000 if track.quicktime => b"mjp2",
        CodecId::Mjpeg if track.quicktime => b"jpeg",
        CodecId::Mpeg4 | CodecId::Mjpeg | CodecId::Jpeg2000 => b"mp4v",
        CodecId::H264 => b"avc1",
        CodecId::Hevc => b"hvc1",
        CodecId::Prores
            if matches!(
                &tag,
                b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x"
            ) =>
        {
            &tag
        }
        CodecId::Prores => b"apcn",
        CodecId::Av1 => b"av01",
        CodecId::Vp9 => b"vp09",
        _ => b"avc1",
    };

    let mut c = Vec::with_capacity(96 + track.extradata.len());
    c.extend_from_slice(&[0u8; 6]);
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    c.extend_from_slice(&0u16.to_be_bytes()); // reserved
    c.extend_from_slice(&[0u8; 12]); // pre_defined
    c.extend_from_slice(&(track.width as u16).to_be_bytes());
    c.extend_from_slice(&(track.height as u16).to_be_bytes());
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
    c.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
    c.extend_from_slice(&0u32.to_be_bytes());
    c.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    c.extend_from_slice(&[0u8; 32]); // compressorname
    c.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
    c.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined

    if track.crop != wedeo_core::CropRect::ZERO {
        c.extend_from_slice(&write_clap(track.width, track.height, track.crop));
    }
    if track.codec_id == CodecId::Mpeg4
        || matches!(track.codec_id, CodecId::Mjpeg | CodecId::Jpeg2000) && !track.quicktime
    {
        c.extend_from_slice(&write_esds(track));
    }
    if !track.extradata.is_empty() {
        match track.codec_id {
            CodecId::H264 => c.extend_from_slice(&mp4_box(b"avcC", &track.extradata)),
            CodecId::Hevc => c.extend_from_slice(&mp4_box(b"hvcC", &track.extradata)),
            CodecId::Vp9 => c.extend_from_slice(&mp4_box(b"vpcC", &track.extradata)),
            CodecId::Av1 => {
                let av1c_content = if track.extradata.len() >= 4 && track.extradata[0] == 0x81 {
                    track.extradata.clone()
                } else {
                    let mut buf = Vec::with_capacity(4 + track.extradata.len());
                    buf.extend_from_slice(&[0x81, 0x04, 0x0C, 0x00]);
                    buf.extend_from_slice(&track.extradata);
                    buf
                };
                c.extend_from_slice(&mp4_box(b"av1C", &av1c_content));
            }
            _ => {}
        }
    }

    if track.color != ColorDesc::UNSPECIFIED {
        c.extend_from_slice(&write_colr(track.color));
    }

    if track.sar.is_valid() && track.sar != Rational::new(1, 1) {
        c.extend_from_slice(&write_pasp(track.sar));
    }

    mp4_box(fourcc, &c)
}

pub(super) fn write_clap(width: u32, height: u32, crop: wedeo_core::CropRect) -> Vec<u8> {
    let (width, height) = crop.display_size(width, height);
    let mut aperture = Vec::with_capacity(32);
    for value in [
        width as i32,
        1,
        height as i32,
        1,
        crop.left as i32 - crop.right as i32,
        2,
        crop.top as i32 - crop.bottom as i32,
        2,
    ] {
        aperture.extend_from_slice(&value.to_be_bytes());
    }
    mp4_box(b"clap", &aperture)
}

pub(super) fn write_colr(color: ColorDesc) -> Vec<u8> {
    let mut c = Vec::with_capacity(11);
    c.extend_from_slice(b"nclx");
    c.extend_from_slice(&(color.primaries as u16).to_be_bytes());
    c.extend_from_slice(&(color.transfer as u16).to_be_bytes());
    c.extend_from_slice(&(color.matrix as u16).to_be_bytes());
    let full_range: u8 = if color.range == ColorRange::Full {
        0x80
    } else {
        0x00
    };
    c.push(full_range);
    mp4_box(b"colr", &c)
}

pub(super) fn write_pasp(sar: Rational) -> Vec<u8> {
    let mut c = Vec::with_capacity(8);
    c.extend_from_slice(&(sar.num.max(1) as u32).to_be_bytes());
    c.extend_from_slice(&(sar.den.max(1) as u32).to_be_bytes());
    mp4_box(b"pasp", &c)
}

fn extend_sound_v2(
    entry: &mut Vec<u8>,
    track: &TrackState,
    bits: u32,
    flags: u32,
    align: u32,
    frames: u32,
) {
    entry[8..10].copy_from_slice(&2u16.to_be_bytes());
    entry[16..18].copy_from_slice(&3u16.to_be_bytes());
    entry[24..28].copy_from_slice(&0x10000u32.to_be_bytes());
    entry.extend_from_slice(&72u32.to_be_bytes());
    entry.extend_from_slice(&f64::from(track.sample_rate).to_be_bytes());
    for field in [
        u32::from(track.channels),
        0x7f000000,
        bits,
        flags,
        align,
        frames,
    ] {
        entry.extend_from_slice(&field.to_be_bytes());
    }
}

// QuickTime stores rates above 65535 Hz in a version-two sound description.
fn write_adpcm_entry(track: &TrackState) -> Vec<u8> {
    let mut entry = write_audio_header(track, 16);
    let ch = u32::from(track.channels);
    let (frames, align) = track.wav_adpcm.map_or((64, 34 * ch), |b| {
        (b.frames_per_block() as u32, b.block_bytes() as u32)
    });
    if track.wav_adpcm.is_none() {
        entry[20..22].copy_from_slice(&(-2i16).to_be_bytes());
    }
    if track.sample_rate <= u32::from(u16::MAX) {
        entry[8..10].copy_from_slice(&1u16.to_be_bytes());
        for field in [frames, align / ch, align, 2] {
            entry.extend_from_slice(&field.to_be_bytes());
        }
    } else {
        extend_sound_v2(&mut entry, track, 4, 0, align, frames);
    }
    if track.wav_adpcm.is_some() {
        let tag = if track.codec_id == CodecId::AdpcmMs {
            b"ms\x00\x02"
        } else {
            b"ms\x00\x11"
        };
        let mut children = mp4_box(b"frma", tag);
        children.extend(mp4_box(tag, &track.extradata));
        children.extend(mp4_box(&[0; 4], &[]));
        entry.extend(mp4_box(b"wave", &children));
        return mp4_box(tag, &entry);
    }
    let mut layout = Vec::new();
    let tag = if track.channels == 1 {
        0x640001u32
    } else {
        0x650002
    };
    layout.extend_from_slice(&tag.to_be_bytes());
    layout.extend_from_slice(&[0; 8]);
    entry.extend_from_slice(&full_box(b"chan", 0, 0, &layout));
    mp4_box(b"ima4", &entry)
}

fn write_audio_header(track: &TrackState, sample_size: u16) -> Vec<u8> {
    let mut c = Vec::with_capacity(48);
    c.extend_from_slice(&[0u8; 6]);
    c.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    c.extend_from_slice(&[0u8; 8]); // reserved
    c.extend_from_slice(&track.channels.to_be_bytes());
    c.extend_from_slice(&sample_size.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes());
    // mov_write_audio_tag halves ISO rates until they fit the 16.16 field.
    // Readers use this base rate for edit discard before codec setup supplies
    // the full sample rate. PCM also carries the full value in srat.
    let mut rate = track.sample_rate;
    if !track.quicktime {
        while rate > u32::from(u16::MAX) {
            rate >>= 1;
        }
    }
    c.extend_from_slice(&(rate.min(u32::from(u16::MAX)) << 16).to_be_bytes());
    c
}

fn write_mp4a_entry(track: &TrackState) -> Vec<u8> {
    let mut c = write_audio_header(track, 16);
    c.extend_from_slice(&write_esds(track));
    mp4_box(b"mp4a", &c)
}

fn write_alac_entry(track: &TrackState) -> Vec<u8> {
    let mut c = write_audio_header(track, track.bits_per_sample.max(16));
    c.extend_from_slice(&full_box(b"alac", 0, 0, &track.extradata));
    mp4_box(b"alac", &c)
}

fn write_opus_entry(track: &TrackState) -> Vec<u8> {
    let mut c = write_audio_header(track, 16);
    c[24..28].copy_from_slice(&(48000u32 << 16).to_be_bytes());
    if track.extradata.len() >= 19 && &track.extradata[0..8] == b"OpusHead" {
        let mut dops = Vec::with_capacity(11);
        dops.push(0); // Version
        dops.push(track.extradata[9]); // OutputChannelCount
        let pre_skip = u16::from_le_bytes([track.extradata[10], track.extradata[11]]);
        let input_sr = u32::from_le_bytes([
            track.extradata[12],
            track.extradata[13],
            track.extradata[14],
            track.extradata[15],
        ]);
        let out_gain = u16::from_le_bytes([track.extradata[16], track.extradata[17]]);
        dops.extend_from_slice(&pre_skip.to_be_bytes());
        dops.extend_from_slice(&input_sr.to_be_bytes());
        dops.extend_from_slice(&out_gain.to_be_bytes());
        dops.extend_from_slice(&track.extradata[18..]);
        c.extend_from_slice(&mp4_box(b"dOps", &dops));
    } else if !track.extradata.is_empty() {
        c.extend_from_slice(&mp4_box(b"dOps", &track.extradata));
    }
    mp4_box(b"Opus", &c)
}

fn write_channel_bitmap(mask: u32) -> Vec<u8> {
    let mut chan = 0x10000u32.to_be_bytes().to_vec();
    chan.extend(mask.to_be_bytes());
    chan.extend([0; 4]);
    full_box(b"chan", 0, 0, &chan)
}

fn write_flac_entry(track: &TrackState) -> Vec<u8> {
    let mut c = write_audio_header(track, track.bits_per_sample.max(16));
    if !track.extradata.is_empty() {
        c.extend_from_slice(&full_box(b"dfLa", 0, 0, &track.extradata));
    }
    if let Some(mask) = track
        .channel_layout
        .as_ref()
        .and_then(|l| l.wav_channel_mask())
        && Some(mask)
            != wedeo_syntax::flac::native_layout(u32::from(track.channels)).wav_channel_mask()
    {
        c.extend(write_channel_bitmap(mask));
    }
    mp4_box(b"fLaC", &c)
}

fn write_ac3_entry(track: &TrackState) -> Vec<u8> {
    let mut c = write_audio_header(track, 16);
    if !track.extradata.is_empty() {
        let tag = if track.codec_id == CodecId::Eac3 {
            b"dec3"
        } else {
            b"dac3"
        };
        c.extend_from_slice(&mp4_box(tag, &track.extradata));
    }
    mp4_box(
        if track.codec_id == CodecId::Eac3 {
            b"ec-3"
        } else {
            b"ac-3"
        },
        &c,
    )
}

pub(crate) fn iso_pcm(codec: CodecId) -> Option<(&'static [u8; 4], u8, u8)> {
    match codec {
        CodecId::PcmS16be => Some((b"ipcm", 16, 0)),
        CodecId::PcmS16le => Some((b"ipcm", 16, 1)),
        CodecId::PcmS24be => Some((b"ipcm", 24, 0)),
        CodecId::PcmS24le => Some((b"ipcm", 24, 1)),
        CodecId::PcmS32be => Some((b"ipcm", 32, 0)),
        CodecId::PcmS32le => Some((b"ipcm", 32, 1)),
        CodecId::PcmF32be => Some((b"fpcm", 32, 0)),
        CodecId::PcmF32le => Some((b"fpcm", 32, 1)),
        CodecId::PcmF64be => Some((b"fpcm", 64, 0)),
        CodecId::PcmF64le => Some((b"fpcm", 64, 1)),
        _ => None,
    }
}

fn write_pcm_audio_entry(track: &TrackState) -> Vec<u8> {
    // ISO/IEC 23003-5 carries the coded width and endian flag in pcmC.
    // QuickTime sound descriptions use a different tag and header vocabulary.
    if !track.quicktime
        && let Some((tag, bits, endian)) = iso_pcm(track.codec_id)
    {
        let mut c = write_audio_header(track, 16);
        if track.sample_rate > u32::from(u16::MAX) {
            c[8..10].copy_from_slice(&1u16.to_be_bytes());
            c.extend_from_slice(&full_box(b"srat", 0, 0, &track.sample_rate.to_be_bytes()));
        }
        if let Some(layout) = &track.channel_layout
            && (track.channels > 1 || layout.channels != [wedeo_core::Channel::FrontCenter])
            && let Some(chnl) = crate::chnl::write(layout)
        {
            c.extend(chnl);
        }
        c.extend_from_slice(&full_box(b"pcmC", 0, 0, &[endian, bits]));
        return mp4_box(tag, &c);
    }
    let (kind, bits, endian) = iso_pcm(track.codec_id).unwrap_or((b"ipcm", 8, 1));
    let floating = kind == b"fpcm";
    let mut entry = write_audio_header(track, if bits == 8 { 8 } else { 16 });
    let align = u32::from(bits / 8) * u32::from(track.channels);
    let tag = if track.quicktime && (track.sample_rate > u32::from(u16::MAX) || track.channels > 2)
    {
        let flags = match track.codec_id {
            CodecId::PcmU8 => 10,
            _ if floating => 9 + 2 * u32::from(endian == 0),
            _ => 12 + 2 * u32::from(endian == 0),
        };
        entry[18..20].copy_from_slice(&16u16.to_be_bytes());
        entry[20..22].copy_from_slice(&(-2i16).to_be_bytes());
        extend_sound_v2(&mut entry, track, u32::from(bits), flags, align, 1);
        b"lpcm"
    } else if bits > 16 {
        let tag = match (bits, floating) {
            (24, _) => b"in24",
            (32, false) => b"in32",
            (32, true) => b"fl32",
            _ => b"fl64",
        };
        entry[8..10].copy_from_slice(&1u16.to_be_bytes());
        for field in [1, u32::from(bits / 8), align, 2] {
            entry.extend_from_slice(&field.to_be_bytes());
        }
        let mut wave = mp4_box(b"frma", tag);
        wave.extend(mp4_box(b"enda", &u16::from(endian).to_be_bytes()));
        wave.extend(mp4_box(&[0; 4], &[]));
        entry.extend(mp4_box(b"wave", &wave));
        tag
    } else {
        match track.codec_id {
            CodecId::PcmU8 => b"raw ",
            CodecId::PcmS16be => b"twos",
            _ => b"sowt",
        }
    };
    if track.quicktime
        && let Some(chan) = track
            .channel_layout
            .as_ref()
            .and_then(wedeo_syntax::apple_channels::write)
    {
        entry.extend(full_box(b"chan", 0, 0, &chan));
    }
    mp4_box(tag, &entry)
}

// ---------------------------------------------------------------------------
// MPEG-4 descriptor helpers (for AAC esds)
// ---------------------------------------------------------------------------

fn write_esds(track: &TrackState) -> Vec<u8> {
    let es_descriptor = build_es_descriptor(track);
    full_box(b"esds", 0, 0, &es_descriptor)
}

fn write_descriptor(tag: u8, content: &[u8]) -> Vec<u8> {
    let len = content.len();
    let mut buf = Vec::with_capacity(5 + len);
    buf.push(tag);
    buf.push(((len >> 21) & 0x7F) as u8 | 0x80);
    buf.push(((len >> 14) & 0x7F) as u8 | 0x80);
    buf.push(((len >> 7) & 0x7F) as u8 | 0x80);
    buf.push((len & 0x7F) as u8);
    buf.extend_from_slice(content);
    buf
}

fn build_es_descriptor(track: &TrackState) -> Vec<u8> {
    let dec_specific = if track.extradata.is_empty() {
        Vec::new()
    } else {
        write_descriptor(0x05, &track.extradata)
    };

    let mut dec_config_content = Vec::with_capacity(13 + dec_specific.len());
    dec_config_content.push(if matches!(track.codec_id, CodecId::Mp3 | CodecId::Mp2) {
        if track.sample_rate > 24000 {
            0x6b
        } else {
            0x69
        }
    } else if track.codec_id == CodecId::Jpeg2000 {
        0x6e
    } else if track.codec_id == CodecId::Mjpeg {
        0x6c
    } else if track.codec_id == CodecId::Mpeg4 {
        0x20
    } else if track.codec_id == CodecId::Vorbis {
        0xdd
    } else {
        0x40
    });
    dec_config_content.push(
        if matches!(
            track.codec_id,
            CodecId::Mpeg4 | CodecId::Mjpeg | CodecId::Jpeg2000
        ) {
            0x11
        } else {
            0x15
        },
    );
    dec_config_content.extend_from_slice(&[0u8; 3]);
    let max_bitrate = if track.bit_rate > 0 {
        track.bit_rate as u32
    } else {
        0
    };
    dec_config_content.extend_from_slice(&max_bitrate.to_be_bytes());
    dec_config_content.extend_from_slice(&max_bitrate.to_be_bytes());
    dec_config_content.extend_from_slice(&dec_specific);
    let dec_config = write_descriptor(0x04, &dec_config_content);

    let sl_config = write_descriptor(0x06, &[0x02]);

    let mut es_content = Vec::with_capacity(3 + dec_config.len() + sl_config.len());
    es_content.extend_from_slice(&0u16.to_be_bytes());
    es_content.push(0x00);
    es_content.extend_from_slice(&dec_config);
    es_content.extend_from_slice(&sl_config);
    write_descriptor(0x03, &es_content)
}

// ---------------------------------------------------------------------------
// Run-length encoding helpers
// ---------------------------------------------------------------------------

fn rle_encode(values: &[u32]) -> Vec<(u32, u32)> {
    let mut entries = Vec::new();
    if values.is_empty() {
        return entries;
    }
    let mut count = 1u32;
    let mut current = values[0];
    for &v in &values[1..] {
        if v == current {
            count += 1;
        } else {
            entries.push((count, current));
            current = v;
            count = 1;
        }
    }
    entries.push((count, current));
    entries
}

fn rle_encode_i32(values: &[i32]) -> Vec<(u32, i32)> {
    let mut entries = Vec::new();
    if values.is_empty() {
        return entries;
    }
    let mut count = 1u32;
    let mut current = values[0];
    for &v in &values[1..] {
        if v == current {
            count += 1;
        } else {
            entries.push((count, current));
            current = v;
            count = 1;
        }
    }
    entries.push((count, current));
    entries
}
