//! ISOBMFF / MP4 / MOV / M4A demuxer implementation (Wedeo).
//!
//! Supports classic (`moov` + `mdat`) and fragmented (`moov` [`mvex`] + `moof`/`mdat`)
//! MP4 files, VFR `stts` + `ctts` v1 signed composition offsets, `elst` edit lists,
//! `colr` (`nclx` + ICC), `pasp` SAR, `tkhd` display matrix, video (`avc1`/`avc3`/
//! `hvc1`/`hev1`/`av01`/`vp09`), and audio (`mp4a`/`alac`/`Opus`/`fLaC`/`ac-3`/PCM).

use std::{collections::VecDeque, io};

use wedeo_core::{
    AudioStreamParams, BufByteSource, Buffer, ByteSource, ChannelLayout, Chapter, CodecId,
    ColorDesc, ContainerHeader, DemuxPurpose, Demuxer, DemuxerDescriptor, DemuxerFactory, Error,
    ErrorPolicy, HealthEvent, HealthIssue, Metadata, Packet, PacketFlags, PixelLayout, Rational,
    RecvStatus, Result, SampleFormat, SeekTarget, SideData, StreamHealth, StreamParams, Timestamp,
    TrackDescriptor, TrackDisposition, TrackId, VideoStreamParams, reduce, rescale_q,
};
use wedeo_core::{
    ChromaLocation, ColorPrimaries, ColorRange, MatrixCoefficients, TransferCharacteristic,
};

#[path = "audio_sequence.rs"]
mod audio_sequence;
use audio_sequence::AudioSequence;
#[path = "copy_seek.rs"]
mod copy_seek;
#[path = "gapless.rs"]
pub(super) mod gapless;
#[path = "heif.rs"]
mod heif;

use crate::boxes::{self, ElstEntry, StsdEntry, Trex};

// ---------------------------------------------------------------------------
// Sample index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SampleEntry {
    offset: u64,
    size: u32,
    dts: i64,
    cts_offset: i32,
    duration: u32,
    is_keyframe: bool,
}

fn build_sample_index(
    stts: &[(u32, u32)],
    stsc: &[(u32, u32, u32)],
    fixed_sample_size: u32,
    sample_sizes: &[u32],
    chunk_offsets: &[u64],
    sync_samples: &[u32],
    ctts: &[(u32, i32)],
) -> Vec<SampleEntry> {
    let total_samples: u64 = stts.iter().map(|&(count, _)| u64::from(count)).sum();
    let total_samples = total_samples as usize;
    // An empty fragmented initialization can carry PCM timing runs before
    // any stored chunk. Only STSC/STCO identify physical samples in moov.
    if total_samples == 0 || chunk_offsets.is_empty() {
        return Vec::new();
    }

    let mut samples = Vec::with_capacity(total_samples.min(1_048_576));

    // Step 1: Expand stts -> cumulative DTS and duration per sample
    let mut dts: i64 = 0;
    for &(count, delta) in stts {
        for _ in 0..count {
            samples.push(SampleEntry {
                offset: 0,
                size: 0,
                dts,
                cts_offset: 0,
                duration: delta,
                is_keyframe: false,
            });
            dts = dts.saturating_add(i64::from(delta));
        }
    }

    // Step 2: Expand ctts -> signed composition time offsets (v0 & v1)
    if !ctts.is_empty() {
        let mut sample_idx = 0usize;
        for &(count, offset) in ctts {
            for _ in 0..count {
                if sample_idx < samples.len() {
                    samples[sample_idx].cts_offset = offset;
                    sample_idx += 1;
                } else {
                    break;
                }
            }
        }
    }

    // Step 3: Compute file offsets via stsc + stco/co64 + stsz
    let mut sample_idx: usize = 0;
    let mut stsc_cursor: usize = 0;

    for (chunk_idx, &chunk_offset) in chunk_offsets.iter().enumerate() {
        let chunk_1indexed = chunk_idx as u32 + 1;
        while stsc_cursor + 1 < stsc.len() && stsc[stsc_cursor + 1].0 <= chunk_1indexed {
            stsc_cursor += 1;
        }
        let samples_in_chunk = if stsc_cursor < stsc.len() && stsc[stsc_cursor].0 <= chunk_1indexed
        {
            stsc[stsc_cursor].1
        } else {
            0
        };

        let mut offset_in_chunk: u64 = 0;
        for _ in 0..samples_in_chunk {
            if sample_idx >= samples.len() {
                break;
            }
            let size = if fixed_sample_size > 0 {
                fixed_sample_size
            } else if sample_idx < sample_sizes.len() {
                sample_sizes[sample_idx]
            } else {
                0
            };
            samples[sample_idx].offset = chunk_offset.saturating_add(offset_in_chunk);
            samples[sample_idx].size = size;
            offset_in_chunk = offset_in_chunk.saturating_add(u64::from(size));
            sample_idx += 1;
        }
    }

    // Step 4: Mark keyframes from stss (1-indexed). If absent, all samples are keyframes.
    if sync_samples.is_empty() {
        for s in &mut samples {
            s.is_keyframe = true;
        }
    } else {
        for &sync_idx in sync_samples {
            let idx = sync_idx.saturating_sub(1) as usize;
            if idx < samples.len() {
                samples[idx].is_keyframe = true;
            }
        }
    }

    samples
}

/// Select the audio sample index for a normal-rate MOV edit. Verification keeps
/// every coded sample. Return the verification endpoint and, when the edit
/// skips stored entries, the final duration on MOV’s separate TTS cursor.
fn apply_audio_edit(
    samples: &mut Vec<SampleEntry>,
    track: &TrackDescriptor,
    purpose: DemuxPurpose,
    grouped_pcm: bool,
) -> (Option<usize>, Option<u32>) {
    let mut last_tts = None;
    let edit = track.single_media_edit();
    let mut verify_end = None;
    if let Some((_, media)) =
        edit.filter(|(_, m)| m.duration > 0 || track.codec_id == CodecId::Aac && m.duration == 0)
    {
        // mov_fix_index includes the entire packet crossing the out-point.
        let start = media.media_time.raw();
        let end = start.saturating_add(media.duration);
        let stop = samples
            .partition_point(|s| s.dts < end)
            .max(usize::from(media.duration == 0 && !samples.is_empty()));
        // mov_fix_index starts at the sync entry at or before one second of
        // preroll. TTS durations advance from entry zero on that edited index.
        let from = start.saturating_sub(i64::from(track.time_base.den));
        let preceding = samples[..stop].partition_point(|s| s.dts <= from);
        let mut first = 0;
        if preceding > 1 {
            first = samples[..preceding]
                .iter()
                .rposition(|s| s.is_keyframe)
                .unwrap_or(preceding - 1);
            let timestamp = samples[first].dts;
            let same = samples[..first].partition_point(|s| s.dts < timestamp);
            if let Some(n) = samples[same..first].iter().position(|s| s.is_keyframe) {
                first = same + n;
            }
        }
        if first > 0 && !grouped_pcm {
            last_tts = Some(samples[stop - first - 1].duration);
        }
        if purpose == DemuxPurpose::Verify {
            verify_end = Some(stop);
        } else {
            samples.truncate(stop);
            if purpose == DemuxPurpose::PacketReport && !grouped_pcm && first > 0 {
                for i in (first..samples.len()).rev() {
                    samples[i].duration = samples[i - first].duration;
                }
            }
            samples.drain(..first);
        }
    }
    // A grouped PCM packet can have a short reported duration while carrying
    // every byte in its final block. Retain those bytes for packet copy and decode.
    let stop = verify_end.unwrap_or(samples.len());
    if grouped_pcm && let Some(last) = samples[..stop].last_mut() {
        let (shift, duration) = edit.map_or((0, track.duration), |(delay, media)| {
            (
                delay.saturating_sub(media.media_time.raw()),
                track.duration.min(delay.saturating_add(media.duration)),
            )
        });
        let remaining = duration.saturating_sub(last.dts.saturating_add(shift));
        if remaining > 0 {
            last.duration = last.duration.min(remaining.min(i64::from(u32::MAX)) as u32);
        }
    }
    (verify_end, last_tts)
}

// ---------------------------------------------------------------------------
// Temporary track parsing state during `open()`
// ---------------------------------------------------------------------------

struct TrackParseState {
    title: Option<String>,
    track_id: u32,
    handler_type: [u8; 4],
    timescale: u32,
    duration: u64,
    tkhd_duration: u64,
    disposition: TrackDisposition,
    width: u32,
    height: u32,
    display_matrix: Option<[i32; 9]>,
    language: Option<String>,
    elst: Vec<ElstEntry>,
    stsd_entry: Option<StsdEntry>,
    stts: Vec<(u32, u32)>,
    stsc: Vec<(u32, u32, u32)>,
    fixed_sample_size: u32,
    size_count: u32,
    sample_sizes: Vec<u32>,
    chunk_offsets: Vec<u64>,
    sync_samples: Vec<u32>,
    ctts: Vec<(u32, i32)>,
}

/// Both linear PCM and older QuickTime ADPCM can have a sample table in
/// decoded frames. Group complete coded blocks for I/O as mov.c does.
fn audio_chunk_index(t: &TrackParseState, frames: u32, bytes: u32) -> Result<Vec<SampleEntry>> {
    let per_packet = if frames >= 160 { 1 } else { 1024 / frames };
    let mut output = Vec::new();
    let mut run = 0;
    let mut dts = 0i64;
    for (index, &chunk) in t.chunk_offsets.iter().enumerate() {
        let number = index as u32 + 1;
        while run + 1 < t.stsc.len() && t.stsc[run + 1].0 <= number {
            run += 1;
        }
        let &(_, count, _) = t
            .stsc
            .get(run)
            .filter(|r| r.0 <= number)
            .ok_or_else(|| Error::invalid_data("mov", "missing audio chunk mapping"))?;
        if !count.is_multiple_of(frames) {
            return Err(Error::invalid_data("mov", "incomplete audio chunk"));
        }
        let mut groups = count / frames;
        let mut offset = chunk;
        while groups != 0 {
            let take = groups.min(per_packet);
            groups -= take;
            output.push(SampleEntry {
                offset,
                size: take * bytes,
                dts,
                cts_offset: 0,
                duration: take * frames,
                is_keyframe: true,
            });
            offset = offset
                .checked_add(u64::from(take * bytes))
                .ok_or_else(|| Error::invalid_data("mov", "audio chunk offset overflow"))?;
            dts += i64::from(take * frames);
        }
    }
    Ok(output)
}

impl TrackParseState {
    fn new() -> Self {
        Self {
            title: None,
            track_id: 0,
            handler_type: [0; 4],
            timescale: 0,
            duration: 0,
            tkhd_duration: 0,
            disposition: TrackDisposition::empty(),
            width: 0,
            height: 0,
            display_matrix: None,
            language: None,
            elst: Vec::new(),
            stsd_entry: None,
            stts: Vec::new(),
            stsc: Vec::new(),
            fixed_sample_size: 0,
            size_count: 0,
            sample_sizes: Vec::new(),
            chunk_offsets: Vec::new(),
            sync_samples: Vec::new(),
            ctts: Vec::new(),
        }
    }

    fn is_video(&self) -> bool {
        &self.handler_type == b"vide"
    }

    fn is_audio(&self) -> bool {
        &self.handler_type == b"soun"
    }
}

// ---------------------------------------------------------------------------
// Demuxer state
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Mp4TrackState {
    discard_video_preroll: bool,
    vorbis: Option<wedeo_syntax::vorbis::PacketClock>,
    sequence: Option<std::sync::Arc<AudioSequence>>,
    present_sequence: bool,
    probe_coded_params: bool,
    sample_entry_rate: u32,
    last_edit_tts: Option<u32>,
    audio_edit_end: Option<i64>,
    verify_edit_end: Option<usize>,
    mp3_postroll: Option<SampleEntry>,
    pcm_indexed: bool,
    linear_pcm_width: Option<u32>,
    seek_skip: u32,
    track_id: TrackId,
    mp4_track_id: u32,
    is_video: bool,
    samples: std::sync::Arc<Vec<SampleEntry>>,
    current_sample: usize,
    indexed_dts_shift: i64,
    timescale: u32,
    display_matrix: Option<[i32; 9]>,
    sent_display_matrix: bool,
    extra_side_data: Vec<SideData>,
    sent_extra_side_data: bool,
    last_dts: Option<i64>,
}

impl Mp4TrackState {
    fn entry_at(&self, i: usize) -> Option<SampleEntry> {
        if self.present_sequence
            && let Some(sequence) = &self.sequence
        {
            sequence.entry(&self.samples, i)
        } else {
            self.samples.get(i).copied()
        }
    }
    fn next_entry(&self) -> Option<SampleEntry> {
        let mut entry = self.entry_at(self.current_sample)?;
        if let Some(width) = self.linear_pcm_width {
            let bytes = self.seek_skip * width;
            entry.offset += u64::from(bytes);
            entry.size -= bytes;
            entry.duration -= self.seek_skip;
            entry.dts += i64::from(self.seek_skip);
        }
        Some(entry)
    }

    fn set_position(&mut self, index: usize, timestamp: i64) {
        self.current_sample = index;
        if let Some(clock) = &mut self.vorbis {
            clock.reset();
        }
        self.last_dts = None;
        self.seek_skip = self
            .entry_at(index)
            .zip(self.linear_pcm_width)
            .map_or(0, |(s, width)| {
                let frames = s.duration.min(s.size / width);
                timestamp
                    .saturating_sub(s.dts)
                    .clamp(0, i64::from(frames.saturating_sub(1))) as u32
            });
    }
}

/// Native ISOBMFF / MP4 / MOV / M4A demuxer owning a `Box<dyn ByteSource>`.
pub struct Mp4Demuxer {
    ignore_edits: bool,
    copy_seek_active: bool,
    probe_order: bool,
    replay: VecDeque<Packet>,
    ec3_units: VecDeque<Packet>,
    io: BufByteSource,
    header: ContainerHeader,
    tracks: Vec<Mp4TrackState>,
    health: StreamHealth,
    policy: ErrorPolicy,
    is_fragmented: bool,
    next_top_level: u64,
    trex_defaults: Vec<Trex>,
    eof: bool,
}

impl Mp4Demuxer {
    /// Open an MP4/MOV/M4A stream from a `Box<dyn ByteSource>`.
    pub fn open(source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Self> {
        Self::open_with_purpose(source, policy, DemuxPurpose::Playback)
    }
    fn open_with_purpose(
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
    ) -> Result<Self> {
        Self::open_movie(source, policy, purpose, false)
    }
    fn open_movie(
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
        ignore_edits: bool,
    ) -> Result<Self> {
        let probe_order = purpose == DemuxPurpose::PacketReport;
        let mut io = BufByteSource::new(source);
        let mut movie_timescale = 1000u32;
        let mut movie_duration = 0u64;
        let mut track_states: Vec<TrackParseState> = Vec::new();
        let mut trex_defaults: Vec<Trex> = Vec::new();
        let mut is_fragmented = false;
        let mut found_moov = false;
        let mut still_brand = false;
        let mut image_index = None;
        let mut has_movie_header = false;
        let mut parsed_metadata = Metadata::new();
        let mut parsed_chapters: Vec<Chapter> = Vec::new();

        let file_limit = io.size_hint().unwrap_or(u64::MAX);

        while io.tell() < file_limit {
            let box_start = io.tell();
            let Some(hdr) = boxes::try_read_box_header(&mut io)? else {
                break;
            };
            let box_end = if hdr.size == 0 {
                file_limit
            } else {
                box_start.saturating_add(hdr.size).min(file_limit)
            };

            if &hdr.box_type == b"ftyp" && box_end.saturating_sub(io.tell()) <= 4096 {
                let n = box_end.saturating_sub(io.tell()) as usize;
                let brands = boxes::read_bytes_vec(&mut io, n)?;
                still_brand = heif::still_brand(&brands);
                if still_brand && !io.is_seekable() {
                    io = crate::replay_source::enable(io)?;
                }
            }
            if still_brand && &hdr.box_type == b"meta" {
                let start = io.tell();
                let len = box_end.saturating_sub(start);
                if len > 16 * 1024 * 1024 {
                    return Err(Error::invalid_data("heif", "oversized item metadata"));
                }
                let data = boxes::read_bytes_vec(&mut io, len as usize)?;
                let index = heif::tracks(&data, start, file_limit, &mut io)?;
                track_states = index.tracks;
                image_index = Some((index.grids, index.presentation));
                break;
            }
            if &hdr.box_type == b"moov" {
                found_moov = true;
                has_movie_header = parse_moov(
                    &mut io,
                    box_end,
                    &mut movie_timescale,
                    &mut movie_duration,
                    &mut track_states,
                    &mut trex_defaults,
                    &mut is_fragmented,
                    &mut parsed_metadata,
                    &mut parsed_chapters,
                    ignore_edits,
                )?;
                let cur = io.tell();
                if cur < box_end && box_end != u64::MAX {
                    io.skip(box_end - cur)
                        .map_err(|e| Error::io("mp4/demuxer", &e))?;
                }
                break;
            }

            if &hdr.box_type == b"mdat" && !io.is_seekable() && box_end != u64::MAX {
                io = crate::replay_source::enable(io)?;
            }
            if box_end == u64::MAX {
                break;
            }
            let cur = io.tell();
            if cur < box_end {
                io.skip(box_end - cur)
                    .map_err(|e| Error::io("mp4/demuxer", &e))?;
            }
        }

        if !found_moov && track_states.is_empty() {
            return Err(Error::invalid_data("mp4/demuxer", "missing moov box"));
        }

        let mut header = ContainerHeader::new("mp4");
        if let Some((grids, presentation)) = image_index {
            header.image_grids = grids;
            header.image_presentation = presentation;
        }
        let mut tracks = Vec::new();

        for (idx, tps) in track_states.iter().enumerate() {
            if !tps.is_video() && !tps.is_audio() {
                continue;
            }
            let Some(stsd) = &tps.stsd_entry else {
                continue;
            };

            if tps.size_count > 0 && tps.chunk_offsets.is_empty() {
                return Err(Error::invalid_data(
                    "mp4/stbl",
                    "declared samples have no chunk offsets",
                ));
            }
            let timescale = tps.timescale.max(1);
            let time_base = Rational::new(1, timescale as i32);
            let pcm_indexed = matches!(&stsd.fourcc, b"ms\x00\x02" | b"ms\x00\x11")
                && tps.fixed_sample_size == 1
                && matches!(tps.stts.as_slice(), [(_, 1)]);
            let linear_pcm_width = map_audio_codec(stsd)
                .and_then(|(codec, _)| crate::muxer::pcm_bytes(codec, stsd.channel_count))
                .filter(|&width| {
                    // MOV PCM may declare one byte per sample even for multibyte
                    // interleaved sound. FFmpeg uses the codec frame size as a floor.
                    tps.fixed_sample_size != 0
                        && tps.fixed_sample_size <= width
                        && tps.ctts.is_empty()
                        && matches!(tps.stts.as_slice(), [(_, 1)])
                });
            let mut samples = if pcm_indexed {
                let codec = if stsd.fourcc[3] == 2 {
                    CodecId::AdpcmMs
                } else {
                    CodecId::AdpcmImaWav
                };
                let mut a = AudioStreamParams::new(
                    stsd.sample_rate,
                    SampleFormat::S32,
                    ChannelLayout::default_for_count(u32::from(stsd.channel_count)),
                );
                a.bits_per_coded_sample = u32::from(stsd.sample_size);
                a.block_align = stsd.block_align;
                let block = wedeo_syntax::adpcm::WavBlock::from_audio(codec, &a)?.unwrap();
                audio_chunk_index(
                    tps,
                    block.frames_per_block() as u32,
                    block.block_bytes() as u32,
                )?
            } else if let Some(width) = linear_pcm_width {
                audio_chunk_index(tps, 1, width)?
            } else {
                build_sample_index(
                    &tps.stts,
                    &tps.stsc,
                    tps.fixed_sample_size,
                    &tps.sample_sizes,
                    &tps.chunk_offsets,
                    &tps.sync_samples,
                    &tps.ctts,
                )
            };
            let nb_frames = if samples.is_empty() {
                None
            } else if linear_pcm_width.is_some() {
                Some(u64::from(tps.stts[0].0))
            } else {
                Some(samples.len() as u64)
            };

            let track_id = TrackId(tracks.len() as u32);
            let mp4_track_id = if tps.track_id != 0 {
                tps.track_id
            } else {
                (idx + 1) as u32
            };

            let mut extended_avc = false;
            let (codec_id, params) = if tps.is_video() {
                let Some(codec_id) = map_video_codec(&stsd.fourcc, stsd.esds_object_type) else {
                    continue;
                };
                let mut vp = VideoStreamParams::new(
                    tps.width.max(u32::from(stsd.width)),
                    tps.height.max(u32::from(stsd.height)),
                    if codec_id == CodecId::Hevc {
                        wedeo_syntax::hevc::hvcc_pixel_layout(&stsd.extradata)
                            .unwrap_or(PixelLayout::YUV420P)
                    } else {
                        PixelLayout::YUV420P
                    },
                );
                vp.color = stsd.color.unwrap_or(ColorDesc::UNSPECIFIED);
                if codec_id == CodecId::Av1
                    && let Ok(config) = wedeo_syntax::av1::parse_av1c(&stsd.extradata)
                {
                    vp.layout = config.pixel_layout(vp.color.matrix);
                    if let Some(seq) = wedeo_syntax::av1::packet_sequence(&config.config_obus) {
                        vp.layout = seq.pixel_layout();
                        if vp.color == ColorDesc::UNSPECIFIED {
                            vp.color = seq.color;
                        }
                    }
                }
                if codec_id == CodecId::H264
                    && let Ok(config) = wedeo_syntax::h264::parse_avcc(&stsd.extradata)
                    && let Some(raw) = config.sps.first()
                    && let Ok(s) = wedeo_syntax::h264::Sps::parse_nal(raw)
                    && s.decoder_applies_crop()
                {
                    extended_avc = true;
                    let c = s.vui.color;
                    if vp.color.chroma_location == ChromaLocation::Unspecified {
                        vp.color.chroma_location = c.chroma_location;
                    }
                    if vp.color.primaries == ColorPrimaries::Unspecified {
                        vp.color.primaries = c.primaries;
                    }
                    if vp.color.transfer == TransferCharacteristic::Unspecified {
                        vp.color.transfer = c.transfer;
                    }
                    if vp.color.matrix == MatrixCoefficients::Unspecified {
                        vp.color.matrix = c.matrix;
                    }
                    if vp.color.range == ColorRange::Unspecified {
                        vp.color.range = c.range;
                    }
                    vp.layout = s.pixel_layout();
                    vp.width = s.display_width();
                    vp.height = s.display_height();
                }
                vp.crop = stsd.crop;
                if codec_id == CodecId::Hevc {
                    wedeo_syntax::hevc::fill_hvcc_color(&stsd.extradata, &mut vp.color);
                }
                vp.sar = stsd.sar.unwrap_or_else(|| Rational::new(1, 1));
                vp.display_matrix = tps.display_matrix;
                vp.bit_rate = stsd.avg_bitrate;
                vp.extradata = stsd.extradata.clone();
                // mov_read_stts derives the average sample rate before applying edits.
                // The movie or media duration may already exclude leading pictures.
                if let Some(last) = samples.last()
                    && let Some(ticks) = last.dts.checked_add(i64::from(last.duration))
                    && ticks > 0
                {
                    let (num, den, _) = reduce(
                        (samples.len() as i64).saturating_mul(i64::from(timescale)),
                        ticks,
                        i32::MAX as i64,
                    );
                    if den > 0 {
                        vp.avg_frame_rate = Rational::new(num, den);
                    }
                }
                (codec_id, StreamParams::Video(vp))
            } else {
                let Some((codec_id, sample_format)) = map_audio_codec(stsd) else {
                    continue;
                };
                let ch = stsd.channel_count.max(1);
                let layout = if let Some(layout) = &stsd.speaker_layout {
                    layout.clone()
                } else if let Some(mask) = stsd
                    .channel_mask
                    .filter(|m| m.count_ones() == u32::from(ch) && m & !0x3ffff == 0)
                {
                    ChannelLayout::from_wav_channel_mask(mask)
                } else {
                    match ch {
                        1 => ChannelLayout::mono(),
                        2 => ChannelLayout::stereo(),
                        n => ChannelLayout::unspec(n as u32),
                    }
                };
                let mut ap = AudioStreamParams::new(stsd.sample_rate, sample_format, layout);
                ap.channel_layout_is_guess = codec_id.name().starts_with("pcm_")
                    && stsd.speaker_layout.is_none()
                    && stsd.channel_mask.is_none();
                ap.bits_per_coded_sample = match &stsd.fourcc {
                    b"in24" => 24,
                    b"in32" | b"fl32" => 32,
                    b"fl64" => 64,
                    _ => u32::from(stsd.sample_size),
                };
                if codec_id == CodecId::Eac3 && !stsd.extradata.is_empty() {
                    ap = wedeo_syntax::ac3::EnhancedHeader::params_from_dec3(
                        &stsd.extradata,
                        stsd.sample_rate,
                    )?;
                }
                if codec_id == CodecId::Ac3 && !stsd.extradata.is_empty() {
                    ap = wedeo_syntax::ac3::Config::from_dac3(&stsd.extradata)?.params();
                }
                if codec_id == CodecId::Opus && stsd.extradata.get(18) == Some(&1) {
                    ap.channel_layout = wedeo_syntax::vorbis::layout(u32::from(ch));
                }
                if codec_id == CodecId::Vorbis {
                    let h = wedeo_syntax::vorbis::Headers::parse(&stsd.extradata)?;
                    let channels = u32::from(h.ident[11]);
                    let rate = u32::from_le_bytes(h.ident[12..16].try_into().unwrap());
                    if channels == 0 || rate == 0 || rate > i32::MAX as u32 {
                        return Err(Error::invalid_data(
                            "mp4/vorbis",
                            "invalid identification header geometry",
                        ));
                    }
                    ap.sample_rate = rate;
                    ap.channel_layout = wedeo_syntax::vorbis::layout(channels);
                }
                if codec_id == CodecId::Alac {
                    wedeo_syntax::alac::apply_cookie(&mut ap, &stsd.extradata)?;
                }
                if codec_id == CodecId::Flac {
                    let (rate, _, bits) = wedeo_syntax::flac::geometry(&stsd.extradata)?;
                    ap.sample_rate = rate;
                    ap.bits_per_coded_sample = bits;
                    ap.channel_layout = wedeo_syntax::flac::layout(&stsd.extradata)?;
                    if let Some(mask) = stsd.channel_mask
                        && mask.count_ones() == ap.channel_layout.nb_channels
                        && mask & !0x3ffff == 0
                    {
                        ap.channel_layout = ChannelLayout::from_wav_channel_mask(mask);
                    }
                }
                if matches!(codec_id, CodecId::AdpcmMs | CodecId::AdpcmImaWav) {
                    ap.bits_per_coded_sample = if (2..=5).contains(&stsd.sample_size) {
                        u32::from(stsd.sample_size)
                    } else {
                        4
                    };
                    ap.block_align = stsd.block_align;
                    ap.frame_size = wedeo_syntax::adpcm::WavBlock::from_audio(codec_id, &ap)?
                        .unwrap()
                        .frames_per_block() as u32;
                }
                if codec_id == CodecId::AdpcmImaQt {
                    ap.frame_size = 64;
                    ap.block_align = 34 * u32::from(ch);
                    ap.bits_per_coded_sample = 4;
                }
                if codec_id == CodecId::Aac
                    && let Ok(asc) = wedeo_syntax::aac::parse_audio_specific_config(&stsd.extradata)
                {
                    // mp4a commonly declares two channels even for a mono AAC stream.
                    if let Ok(layout) = asc.output_layout(&stsd.extradata)
                        && layout.nb_channels > 0
                    {
                        ap.channel_layout = layout;
                    }
                    ap.sample_rate = if asc.sbr == Some(true) && asc.ext_sample_rate > 0 {
                        asc.ext_sample_rate
                    } else {
                        asc.sample_rate
                    };
                    ap.frame_size = rescale_q(
                        i64::from(asc.frame_length),
                        Rational::new(1, asc.sample_rate as i32),
                        Rational::new(1, ap.sample_rate as i32),
                    ) as u32;
                }
                ap.bit_rate = stsd.avg_bitrate;
                ap.initial_padding = stsd.initial_padding;
                ap.extradata = stsd.extradata.clone();
                (codec_id, StreamParams::Audio(ap))
            };

            let mut desc = TrackDescriptor::new(track_id, codec_id, time_base, params);
            desc.codec_tag = u32::from_be_bytes(stsd.fourcc);
            desc.container_id = Some(mp4_track_id);
            if let Some(name) = &tps.title {
                desc.metadata.set("title", name);
            }
            if still_brand && !found_moov && tps.disposition.contains(TrackDisposition::DEFAULT) {
                header.primary_image = Some(track_id);
            }
            desc.duration = if tps.duration > 0 {
                tps.duration as i64
            } else if movie_timescale > 0 && tps.tkhd_duration > 0 {
                rescale_q(
                    tps.tkhd_duration as i64,
                    Rational::new(1, movie_timescale as i32),
                    time_base,
                )
            } else {
                0
            };
            if let Some(s) = samples.first() {
                desc.observe_first_pcm_packet(u64::from(s.size));
            }
            desc.nb_frames = nb_frames;
            desc.language = tps.language.clone();
            desc.packet_presence =
                (!is_fragmented || !samples.is_empty()).then_some(!samples.is_empty());
            desc.disposition = tps.disposition;
            desc.edit_list = tps
                .elst
                .iter()
                .map(|e| {
                    e.to_edit_segment(
                        timescale,
                        movie_timescale,
                        if is_fragmented || codec_id == CodecId::Aac {
                            0
                        } else {
                            tps.duration
                        },
                    )
                })
                .collect();

            if is_fragmented
                && track_states.iter().filter(|t| t.is_audio()).count() == 1
                && let Some(value) = parsed_metadata.get("iTunSMPB")
            {
                gapless::apply_declared(&mut desc, value);
            }
            if is_fragmented
                && gapless::packet_timed(desc.codec_id)
                && desc
                    .single_media_edit()
                    .is_some_and(|(_, edit)| edit.duration == 0)
            {
                desc.audio_extent = Some(wedeo_core::AudioExtent::OpenEdit);
            }
            if is_fragmented
                && tps.duration > 0
                && desc.audio_extent.is_none()
                && desc.indexed_gapless().is_none()
            {
                desc.audio_extent = gapless::stored_media(&desc, None);
            }
            let sequence = if tps.is_audio() && !is_fragmented && tps.ctts.is_empty() {
                AudioSequence::compile(&desc, &samples, pcm_indexed || linear_pcm_width.is_some())?
            } else {
                None
            };
            let present_sequence = sequence.is_some() && purpose != DemuxPurpose::Verify;
            // Preserve the index entry for a single fully discarded MPEG audio
            // flush packet. Only a complete copy into a trim-aware container
            // requests this entry; playback and FFprobe keep their edit view.
            let final_entry = samples.last().copied();
            let stored_count = samples.len();
            let (verify_edit_end, last_edit_tts) =
                if sequence.is_none() && !is_fragmented && tps.is_audio() && tps.ctts.is_empty() {
                    apply_audio_edit(
                        &mut samples,
                        &desc,
                        purpose,
                        linear_pcm_width.is_some() || pcm_indexed,
                    )
                } else {
                    (None, None)
                };
            let mp3_postroll = final_entry.filter(|last| {
                purpose == DemuxPurpose::Playback
                    && matches!(desc.codec_id, CodecId::Mp2 | CodecId::Mp3)
                    && desc.single_media_edit().is_some_and(|(delay, edit)| {
                        delay == 0
                            && edit.duration > 0
                            && last.dts >= edit.media_time.raw().saturating_add(edit.duration)
                    })
                    && !samples.is_empty()
                    && samples.len() + 1 == stored_count
            });
            let probe_coded_params = still_brand && desc.codec_id == CodecId::Av1
                || matches!(desc.codec_id, CodecId::Prores | CodecId::Mp2 | CodecId::Mp3)
                || desc.codec_id == CodecId::Jpeg2000
                || cfg!(feature = "mjpeg") && desc.codec_id == CodecId::Mjpeg
                || desc.codec_id == CodecId::Aac
                    && desc
                        .params
                        .audio()
                        .is_some_and(wedeo_syntax::aac::may_have_implicit_sbr);
            let audio_edit_end = if !is_fragmented
                && matches!(desc.codec_id, CodecId::Aac | CodecId::Mp3 | CodecId::Mp2)
            {
                desc.single_media_edit()
                    .filter(|(delay, _)| *delay == 0)
                    .map(|(_, edit)| edit.media_time.raw().saturating_add(edit.duration))
            } else {
                None
            };
            desc.start_time = if is_fragmented
                && samples.is_empty()
                && tps.is_audio()
                && codec_id != CodecId::Aac
                && desc.indexed_gapless().is_none()
            {
                // A moov without samples does not locate the first audio
                // packet. mov_read_header seeds initial skip only for AAC.
                Timestamp::NONE
            } else if let Some((delay, _)) = desc.single_media_edit() {
                Timestamp::new(delay)
            } else {
                Timestamp::from_option(
                    samples
                        .first()
                        .map(|s| s.dts.saturating_add(i64::from(s.cts_offset))),
                )
            };
            if present_sequence && let Some(s) = &sequence {
                s.describe(&mut desc);
            }
            let vorbis = if desc.codec_id == CodecId::Vorbis {
                Some(wedeo_syntax::vorbis::PacketClock::new(
                    &wedeo_syntax::vorbis::Headers::parse(&stsd.extradata)?,
                )?)
            } else {
                None
            };
            header.tracks.push(desc);
            tracks.push(Mp4TrackState {
                discard_video_preroll: codec_id == CodecId::Hevc || extended_avc,
                vorbis,
                sequence: sequence.map(std::sync::Arc::new),
                present_sequence,
                probe_coded_params,
                sample_entry_rate: stsd.sample_rate,
                last_edit_tts,
                audio_edit_end,
                verify_edit_end,
                mp3_postroll,
                pcm_indexed,
                linear_pcm_width,
                seek_skip: 0,
                track_id,
                mp4_track_id,
                is_video: tps.is_video(),
                samples: std::sync::Arc::new(samples),
                current_sample: 0,
                // mov_read_ctts establishes the decode offset from all
                // but the final two CTTS runs.
                indexed_dts_shift: tps
                    .ctts
                    .iter()
                    .take(tps.ctts.len().saturating_sub(2))
                    .map(|&(_, offset)| -i64::from(offset))
                    .max()
                    .unwrap_or(0)
                    .max(0),
                timescale,
                display_matrix: tps.display_matrix,
                sent_display_matrix: false,
                extra_side_data: stsd.side_data.clone(),
                sent_extra_side_data: false,
                last_dts: None,
            });
        }

        if tracks.is_empty() && (!track_states.is_empty() || !has_movie_header) {
            return Err(Error::not_found(
                "mp4/demuxer",
                "no supported video or audio tracks found",
            ));
        }

        if movie_timescale > 0 && movie_duration > 0 {
            header.duration = Some(rescale_q(
                movie_duration as i64,
                Rational::new(1, movie_timescale as i32),
                header.time_base,
            ));
        }
        header.update_start_from_tracks();
        header.metadata = parsed_metadata;
        if !parsed_chapters.is_empty() {
            let movie_end_100ns = if movie_timescale > 0 && movie_duration > 0 {
                rescale_q(
                    movie_duration as i64,
                    Rational::new(1, movie_timescale as i32),
                    Rational::new(1, 10_000_000),
                )
            } else {
                0
            };
            for idx in 0..parsed_chapters.len() {
                if idx + 1 < parsed_chapters.len() {
                    parsed_chapters[idx].end = parsed_chapters[idx + 1].start;
                } else if movie_end_100ns >= parsed_chapters[idx].start.get().unwrap_or(0) {
                    parsed_chapters[idx].end = Timestamp::new(movie_end_100ns);
                } else {
                    parsed_chapters[idx].end = parsed_chapters[idx].start;
                }
            }
            header.chapters = parsed_chapters;
        }

        if !io.is_seekable() && tracks.iter().any(|t| t.sequence.is_some()) {
            io = crate::replay_source::enable(io)?;
        }
        let next_top_level = io.tell();
        let mut demuxer = Self {
            ignore_edits,
            copy_seek_active: false,
            probe_order,
            replay: VecDeque::new(),
            ec3_units: VecDeque::new(),
            io,
            header,
            tracks,
            health: StreamHealth::new(),
            policy,
            is_fragmented,
            next_top_level,
            trex_defaults,
            eof: false,
        };
        demuxer.probe_coded_params_tracks()?;
        if is_fragmented {
            for (desc, track) in demuxer.header.tracks.iter_mut().zip(&demuxer.tracks) {
                if desc.indexed_gapless().is_none()
                    && let Some(gap) = gapless::indexed_prefix(desc, &track.samples)
                {
                    desc.set_indexed_gapless(Some(gap));
                }
            }
        }
        Ok(demuxer)
    }

    fn probe_coded_params_tracks(&mut self) -> Result<()> {
        if !self.is_fragmented && !self.tracks.iter().any(|t| t.probe_coded_params) {
            return Ok(());
        }
        if self.io.is_seekable() && !self.is_fragmented {
            // A delayed soundtrack can first appear far beyond the stream lookahead.
            // Read just one indexed access unit per ambiguous audio track.
            let original = self.io.tell();
            for (desc, track) in self.header.tracks.iter_mut().zip(&mut self.tracks) {
                if track.probe_coded_params
                    && let Some(first) = track.samples.first()
                    && (first.size <= 65536
                        || matches!(
                            desc.codec_id,
                            CodecId::Jpeg2000 | CodecId::Mjpeg | CodecId::Prores | CodecId::Av1
                        ))
                {
                    let bytes = if desc.codec_id == CodecId::Prores {
                        first.size.min(28)
                    } else if matches!(
                        desc.codec_id,
                        CodecId::Jpeg2000 | CodecId::Mjpeg | CodecId::Av1
                    ) {
                        first.size.min(1024 * 1024)
                    } else {
                        first.size
                    };
                    let mut data = vec![0; bytes as usize];
                    if self.io.seek_abs(first.offset).is_ok()
                        && self.io.read_exact_bytes(&mut data).is_ok()
                    {
                        refine_coded_params(desc, &data)?;
                    }
                    track.probe_coded_params = false;
                }
            }
            self.io
                .seek_abs(original)
                .map_err(|e| Error::io("mp4/demuxer", &e))?;
        } else {
            let mut replay = VecDeque::new();
            let mut bytes = 0;
            while (self.tracks.iter().any(|t| t.probe_coded_params)
                || self.is_fragmented && self.header.tracks.iter().any(|t| t.start_time.is_none()))
                && replay.len() < 128
                && bytes < 8 * 1024 * 1024
            {
                let RecvStatus::Ready(p) = self.read_indexed_packet(8 * 1024 * 1024 - bytes)?
                else {
                    break;
                };
                if self.is_fragmented
                    && let Some(t) = self
                        .header
                        .tracks
                        .iter_mut()
                        .find(|t| t.id == p.track_id && t.start_time.is_none())
                {
                    let shift = t.single_media_edit().map_or(0, |(delay, edit)| {
                        delay.saturating_sub(edit.media_time.raw())
                    });
                    t.start_time = p
                        .pts
                        .rescale(p.time_base, t.time_base, wedeo_core::Rounding::NearInf)
                        .checked_add(shift)
                        .unwrap_or(Timestamp::NONE);
                }
                bytes += p.len();
                replay.push_back(p);
            }
            self.replay = replay;
            self.header.update_start_from_tracks();
        }
        Ok(())
    }

    fn record_or_fail(
        &mut self,
        track: TrackId,
        pts: Timestamp,
        byte_offset: Option<u64>,
        kind: HealthIssue,
        detail: &'static str,
    ) -> Result<()> {
        if self.policy == ErrorPolicy::Strict {
            return Err(Error::corrupt("mp4/demuxer", detail));
        }
        self.health.record(HealthEvent {
            track,
            pts,
            byte_offset,
            kind,
            detail,
        });
        Ok(())
    }

    /// Scan forward for the next `moof` box and append its samples into `self.tracks`.
    /// Returns `Ok(true)` if at least one sample was loaded, `Ok(false)` on clean EOF.
    fn load_next_fragment(&mut self) -> Result<bool> {
        let file_limit = self.io.size_hint().unwrap_or(u64::MAX);
        if self.next_top_level == u64::MAX {
            return Ok(false);
        }
        if self.io.tell() != self.next_top_level {
            if self.io.is_seekable() {
                self.io
                    .seek_abs(self.next_top_level)
                    .map_err(|e| Error::io("mp4/moof", &e))?;
            } else {
                let ahead = self
                    .next_top_level
                    .checked_sub(self.io.tell())
                    .ok_or_else(|| {
                        Error::invalid_data("mp4/moof", "fragment scan passed box boundary")
                    })?;
                self.io.skip(ahead).map_err(|e| Error::io("mp4/moof", &e))?;
            }
        }
        while self.io.tell() < file_limit {
            let moof_offset = self.io.tell();
            let Some(hdr) = boxes::try_read_box_header(&mut self.io)? else {
                return Ok(false);
            };
            let box_end = if hdr.size == 0 {
                file_limit
            } else {
                moof_offset.saturating_add(hdr.size).min(file_limit)
            };

            self.next_top_level = box_end;
            if &hdr.box_type == b"moof" {
                let loaded = self.parse_moof(moof_offset, box_end)?;
                let cur = self.io.tell();
                if cur < box_end && box_end != u64::MAX {
                    self.io
                        .skip(box_end - cur)
                        .map_err(|e| Error::io("mp4/moof", &e))?;
                }
                if loaded > 0 {
                    return Ok(true);
                }
                continue;
            }

            if box_end == u64::MAX {
                return Ok(false);
            }
            let cur = self.io.tell();
            if cur < box_end {
                self.io
                    .skip(box_end - cur)
                    .map_err(|e| Error::io("mp4/demuxer", &e))?;
            }
        }
        Ok(false)
    }

    fn parse_moof(&mut self, moof_offset: u64, moof_end: u64) -> Result<usize> {
        let mut total_loaded = 0usize;
        while self.io.tell() + 8 <= moof_end {
            let sub_start = self.io.tell();
            let hdr = boxes::read_box_header(&mut self.io)?;
            let sub_end = if hdr.size == 0 {
                moof_end
            } else {
                sub_start.saturating_add(hdr.size).min(moof_end)
            };

            if &hdr.box_type == b"traf" {
                total_loaded += self.parse_traf(moof_offset, sub_end)?;
            }

            let cur = self.io.tell();
            if cur < sub_end {
                self.io
                    .skip(sub_end - cur)
                    .map_err(|e| Error::io("mp4/moof", &e))?;
            }
        }
        Ok(total_loaded)
    }

    fn parse_traf(&mut self, moof_offset: u64, traf_end: u64) -> Result<usize> {
        let mut tfhd: Option<boxes::Tfhd> = None;
        let mut tfdt_val: Option<u64> = None;
        let mut truns: Vec<boxes::Trun> = Vec::new();

        while self.io.tell() + 8 <= traf_end {
            let sub_start = self.io.tell();
            let hdr = boxes::read_box_header(&mut self.io)?;
            let sub_end = if hdr.size == 0 {
                traf_end
            } else {
                sub_start.saturating_add(hdr.size).min(traf_end)
            };

            match &hdr.box_type {
                b"tfhd" => tfhd = Some(boxes::parse_tfhd(&mut self.io)?),
                b"tfdt" => tfdt_val = Some(boxes::parse_tfdt(&mut self.io)?),
                b"trun" => truns.push(boxes::parse_trun(&mut self.io)?),
                _ => {}
            }

            let cur = self.io.tell();
            if cur < sub_end {
                self.io
                    .skip(sub_end - cur)
                    .map_err(|e| Error::io("mp4/traf", &e))?;
            }
        }

        let Some(tfhd) = tfhd else {
            return Ok(0);
        };
        let Some(track_idx) = self
            .tracks
            .iter()
            .position(|t| t.mp4_track_id == tfhd.track_id)
        else {
            return Ok(0);
        };

        let trex = self
            .trex_defaults
            .iter()
            .find(|t| t.track_id == tfhd.track_id)
            .copied();

        let default_dur = tfhd
            .default_sample_duration
            .or_else(|| trex.map(|t| t.default_sample_duration))
            .unwrap_or(0);
        let default_size = tfhd
            .default_sample_size
            .or_else(|| trex.map(|t| t.default_sample_size))
            .unwrap_or(0);
        let default_flags = tfhd
            .default_sample_flags
            .or_else(|| trex.map(|t| t.default_sample_flags))
            .unwrap_or(0);

        let base_offset = tfhd.base_data_offset.unwrap_or(moof_offset);

        let track = &mut self.tracks[track_idx];
        let mut dts = tfdt_val.map(|v| v as i64).unwrap_or_else(|| {
            track
                .samples
                .last()
                .map_or(0, |s| s.dts.saturating_add(i64::from(s.duration)))
        });

        let mut loaded = 0usize;
        for trun in truns {
            let mut offset = match trun.data_offset {
                Some(doff) => base_offset.saturating_add_signed(i64::from(doff)),
                None => base_offset,
            };
            for (i, sample) in trun.samples.iter().enumerate() {
                let dur = sample.duration.unwrap_or(default_dur);
                let size = sample.size.unwrap_or(default_size);
                let flags = if i == 0 {
                    trun.first_sample_flags
                        .or(sample.flags)
                        .unwrap_or(default_flags)
                } else {
                    sample.flags.unwrap_or(default_flags)
                };
                // ISOBMFF sample_depends_on == 2 or sample_is_non_sync_sample (bit 16) == 0
                let is_non_sync = (flags & 0x0001_0000) != 0;
                let is_keyframe = !is_non_sync || !track.is_video;

                std::sync::Arc::make_mut(&mut track.samples).push(SampleEntry {
                    offset,
                    size,
                    dts,
                    cts_offset: sample.cts_offset,
                    duration: dur,
                    is_keyframe,
                });
                offset = offset.saturating_add(u64::from(size));
                dts = dts.saturating_add(i64::from(dur));
                loaded += 1;
            }
        }
        Ok(loaded)
    }

    fn read_indexed_packet(&mut self, byte_limit: usize) -> Result<RecvStatus<Packet>> {
        if self.eof {
            return Ok(RecvStatus::Eof);
        }

        let seekable = self.io.is_seekable();
        loop {
            let mut best_track: Option<usize> = None;
            let mut best_key: i64 = i64::MAX;
            let mut best_pos = u64::MAX;

            for (i, track) in self.tracks.iter().enumerate() {
                let Some(sample) = track.next_entry() else {
                    continue;
                };
                let key = if seekable {
                    let shift = if self.probe_order {
                        self.header.tracks[i]
                            .single_media_edit()
                            .map_or(0, |(delay, edit)| {
                                delay.saturating_sub(edit.media_time.raw())
                            })
                    } else {
                        0
                    };
                    rescale_q(
                        sample.dts.saturating_add(shift),
                        Rational::new(1, track.timescale.max(1) as i32),
                        wedeo_core::TIME_BASE_Q,
                    )
                } else {
                    sample.offset as i64
                };
                // mov_find_next_sample compares file positions inside a one-second
                // DTS window. Decode graphs use the existing timestamp scheduler.
                let earlier = if self.probe_order && seekable && key.abs_diff(best_key) <= 1_000_000
                {
                    sample.offset < best_pos
                } else {
                    key < best_key
                };
                if best_track.is_none() || earlier {
                    best_pos = sample.offset;
                    best_key = key;
                    best_track = Some(i);
                }
            }

            let Some(track_idx) = best_track else {
                if self.is_fragmented && self.load_next_fragment()? {
                    continue;
                }
                if self.is_fragmented {
                    for (desc, track) in self.header.tracks.iter().zip(&self.tracks) {
                        if let Some(gap) = desc.indexed_gapless() {
                            gapless::check_extent(gap, desc, &track.samples)?;
                        } else if let Some(wedeo_core::AudioExtent::StoredMedia(end)) =
                            desc.audio_extent
                            && track
                                .samples
                                .last()
                                .is_none_or(|s| s.dts.saturating_add(i64::from(s.duration)) < end)
                        {
                            return Err(Error::invalid_data(
                                "mp4/fragment",
                                "audio ends before declared media duration",
                            ));
                        }
                    }
                }
                self.eof = true;
                return Ok(RecvStatus::Eof);
            };

            let sample = self.tracks[track_idx].next_entry().unwrap();
            if sample.size as usize > byte_limit {
                return Ok(RecvStatus::NeedMore);
            }
            let track_id = self.tracks[track_idx].track_id;
            let timescale = self.tracks[track_idx].timescale.max(1);
            let last_dts = self.tracks[track_idx].last_dts;
            let pts_val = sample.dts.saturating_add(i64::from(sample.cts_offset));

            let edit_end = self.tracks[track_idx].audio_edit_end;
            if let Some(prev) = last_dts
                && sample.dts < prev
                && !self.tracks[track_idx].present_sequence
            {
                self.record_or_fail(
                    track_id,
                    Timestamp::new(pts_val),
                    Some(sample.offset),
                    HealthIssue::NonMonotonicDts,
                    "non-monotonic DTS in MP4 sample table",
                )?;
            }

            // Reads are DTS-ordered on a seekable source, so the last AU
            // delivered can be in the middle of mdat. Keep the box scan
            // cursor independent. On a forward-only source read the mdat
            // header before crossing it, including any bytes after the last AU.
            if self.is_fragmented && !seekable {
                while self.next_top_level <= sample.offset && self.io.tell() <= self.next_top_level
                {
                    self.io
                        .skip(self.next_top_level - self.io.tell())
                        .map_err(|e| Error::io("mp4/mdat", &e))?;
                    let start = self.next_top_level;
                    let h = boxes::read_box_header(&mut self.io)?;
                    self.next_top_level = if h.size == 0 {
                        u64::MAX
                    } else {
                        start
                            .checked_add(h.size)
                            .ok_or_else(|| Error::invalid_data("mp4/mdat", "box extent overflow"))?
                    };
                    if &h.box_type == b"moof" {
                        self.parse_moof(start, self.next_top_level)?;
                    }
                }
            }
            // Avoid redundant seek() calls when reading sequential samples.
            if self.io.tell() != sample.offset {
                if !self.io.is_seekable() && sample.offset > self.io.tell() {
                    self.io
                        .skip(sample.offset - self.io.tell())
                        .map_err(|e| Error::io("mp4/demuxer", &e))?;
                } else {
                    self.io
                        .seek_abs(sample.offset)
                        .map_err(|e| Error::io("mp4/demuxer", &e))?;
                }
            }

            let mut data = vec![0u8; sample.size as usize];
            let mut corrupt = false;
            if let Err(e) = self.io.read_exact_bytes(&mut data) {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    self.record_or_fail(
                        track_id,
                        Timestamp::new(pts_val),
                        Some(sample.offset),
                        HealthIssue::TruncatedPacket,
                        "truncated MP4 sample at EOF",
                    )?;
                    corrupt = true;
                    data.clear();
                } else {
                    return Err(Error::io("mp4/demuxer", &e));
                }
            }

            let track = &mut self.tracks[track_idx];
            if track.probe_coded_params {
                refine_coded_params(&mut self.header.tracks[track_idx], &data)?;
                if self.is_fragmented
                    && self.header.tracks[track_idx].indexed_gapless().is_none()
                    && self
                        .header
                        .tracks
                        .iter()
                        .filter(|t| t.params.audio().is_some())
                        .count()
                        == 1
                    && let Some(value) = self.header.metadata.get("iTunSMPB")
                {
                    gapless::apply_declared(&mut self.header.tracks[track_idx], value);
                }
                track.probe_coded_params = false;
            }
            track.current_sample += 1;
            track.last_dts = Some(sample.dts);
            track.seek_skip = 0;

            let mut pkt = Packet::new(
                Buffer::from_slice(&data),
                track.track_id,
                Rational::new(1, timescale as i32),
            );
            pkt.dts = Timestamp::new(if self.copy_seek_active {
                sample.dts.saturating_sub(track.indexed_dts_shift)
            } else {
                sample.dts
            });
            pkt.pts = Timestamp::new(pts_val);
            pkt.duration = i64::from(sample.duration);
            pkt.pos = Some(sample.offset);
            let last_presented =
                track.current_sample == track.verify_edit_end.unwrap_or(track.samples.len());
            // MOV's final sample duration can be shorter than one access unit.
            // Interior timestamp rounding is not an instruction to discard PCM.
            if !self.is_fragmented
                && (last_presented
                    || edit_end.is_some_and(|end| pts_val.saturating_add(pkt.duration) >= end))
            {
                let desc = &self.header.tracks[track_idx];
                if (matches!(
                    desc.codec_id,
                    CodecId::Aac | CodecId::Ac3 | CodecId::Mp3 | CodecId::Mp2
                )) && let Some(audio) = desc.params.audio()
                    && audio.frame_size > 0
                    && audio.sample_rate > 0
                    && pkt.duration > 0
                {
                    let mut keep_ticks = pkt.duration;
                    if let Some((delay, edit)) = desc.single_media_edit() {
                        keep_ticks = gapless::classic_keep(
                            desc,
                            &pkt,
                            delay,
                            edit,
                            rescale_q(
                                i64::from(audio.frame_size),
                                Rational::new(1, audio.sample_rate as i32),
                                pkt.time_base,
                            ),
                        );
                    }
                    let keep = rescale_q(
                        keep_ticks,
                        pkt.time_base,
                        Rational::new(1, audio.sample_rate as i32),
                    );
                    let discard = i64::from(audio.frame_size) - keep;
                    if discard > 0 {
                        pkt.side_data.push(SideData::SampleTrim {
                            skip_start: 0,
                            skip_end: discard as u32,
                        });
                    }
                }
            }
            if self.is_fragmented {
                let desc = &self.header.tracks[track_idx];
                let frame = match desc.codec_id {
                    CodecId::Opus if desc.single_media_edit().is_some() => {
                        gapless::opus_ticks(pkt.data.data())?
                    }
                    // EC3 groups are trimmed as they are split into syncframes.
                    CodecId::Eac3 | CodecId::Vorbis => 0,
                    _ => desc.params.audio().map_or(0, |a| a.frame_size),
                };
                if desc.codec_id == CodecId::Opus {
                    gapless::check_window(desc, &pkt, frame)?;
                }
                if desc.codec_id == CodecId::Eac3 && desc.indexed_gapless().is_some() {
                    gapless::check_window(desc, &pkt, crate::ec3::samples(pkt.data.data())?)?;
                }
                gapless::trim_fragment(desc, &mut pkt, self.probe_order, frame);
            }
            if !self.is_fragmented && last_presented {
                let desc = &self.header.tracks[track_idx];
                if (matches!(
                    desc.codec_id,
                    CodecId::Opus | CodecId::Flac | CodecId::Alac | CodecId::AdpcmImaQt
                ) || (!track.pcm_indexed
                    && matches!(desc.codec_id, CodecId::AdpcmMs | CodecId::AdpcmImaWav)))
                    && let Some(audio) = desc.params.audio()
                    && let Some((delay, edit)) = desc.single_media_edit()
                {
                    let pts = pts_val
                        .saturating_sub(edit.media_time.raw())
                        .saturating_add(delay);
                    let total = desc.duration.min(delay.saturating_add(edit.duration));
                    let reported = if desc.codec_id == CodecId::Opus {
                        track.last_edit_tts.map(i64::from).unwrap_or(pkt.duration)
                    } else {
                        pkt.duration
                    };
                    if pts < total && pts.saturating_add(reported) > total {
                        let end = if desc.codec_id == CodecId::Flac
                            && track.current_sample == 1
                            && let Ok(rate) = i32::try_from(track.sample_entry_rate)
                            && rate > 0
                        {
                            // mov_finalize_packet runs during stream discovery
                            // for a single-packet FLAC edit. At that point the
                            // demux rate still comes from stsd, before the
                            // decoder supplies the full rate from STREAMINFO.
                            let tb = Rational::new(1, rate);
                            rescale_q(pkt.duration, pkt.time_base, tb)
                                - rescale_q(total - pts, pkt.time_base, tb)
                        } else {
                            rescale_q(
                                pts.saturating_add(reported) - total,
                                pkt.time_base,
                                Rational::new(1, audio.sample_rate as i32),
                            )
                        };
                        if end > 0 {
                            pkt.side_data.push(SideData::SampleTrim {
                                skip_start: 0,
                                skip_end: end as u32,
                            });
                        }
                    }
                }
            }
            // Keep the physical in-point separate from later CLI clock shifts.
            // Containers without an edit list can copy discarded whole frames
            // selectively; a crossing FLAC frame must be decoded to trim it.
            if !self.probe_order
                && self.header.tracks[track_idx].codec_id == CodecId::Flac
                && let Some((_, e)) = self.header.tracks[track_idx].single_media_edit()
                && pts_val < e.media_time.raw()
            {
                let a = self.header.tracks[track_idx].params.audio().unwrap();
                let skip = rescale_q(
                    e.media_time.raw() - pts_val,
                    pkt.time_base,
                    Rational::new(1, a.sample_rate as i32),
                );
                let frames = wedeo_syntax::flac::frame_samples(pkt.data.data())?;
                if skip >= i64::from(frames) {
                    pkt.flags.insert(PacketFlags::DISCARD);
                } else if skip > 0 {
                    pkt.side_data.push(SideData::SampleTrim {
                        skip_start: skip as u32,
                        skip_end: 0,
                    });
                }
            }
            if !self.is_fragmented
                && let Some(last) = track.samples.last()
            {
                gapless::zero_span(
                    &self.header.tracks[track_idx],
                    last,
                    &mut pkt,
                    self.probe_order,
                );
            }
            let desc = &self.header.tracks[track_idx];
            // mov_fix_index marks preroll entries DISCARD only in the
            // classic sample table. Fragment packets carry skip side data.
            if !self.is_fragmented
                && (self.probe_order || track.discard_video_preroll)
                && let Some((_, edit)) = desc.single_media_edit()
            {
                let start = edit.media_time.raw();
                if pts_val < start
                    && (desc.params.audio().is_none()
                        || desc.codec_id == CodecId::Vorbis
                        || pts_val.saturating_add(pkt.duration) <= start)
                {
                    pkt.flags.insert(PacketFlags::DISCARD);
                }
            }
            if self.probe_order {
                let desc = &mut self.header.tracks[track_idx];
                if track.current_sample == 1
                    && matches!(desc.codec_id, CodecId::Mp2 | CodecId::Mp3)
                    && let Some((delay, edit)) = desc.single_media_edit()
                {
                    if self.is_fragmented {
                        desc.start_time = Timestamp::new(
                            pts_val
                                .saturating_add(delay)
                                .saturating_sub(edit.media_time.raw()),
                        );
                    } else {
                        let skip =
                            edit.media_time
                                .raw()
                                .saturating_sub(pts_val)
                                .clamp(0, i64::from(u32::MAX)) as u32;
                        if skip != 0 {
                            pkt.side_data.push(SideData::SampleTrim {
                                skip_start: skip,
                                skip_end: 0,
                            });
                        }
                    }
                }
                // AC-3 goes through the complete syncframe parser in libavformat.
                if desc.codec_id == CodecId::Ac3
                    && let Some(audio) = desc.params.audio()
                    && audio.sample_rate > 0
                {
                    pkt.duration = wedeo_core::rescale_q_rnd(
                        1536,
                        Rational::new(1, audio.sample_rate as i32),
                        pkt.time_base,
                        wedeo_core::Rounding::Down,
                        false,
                    );
                }
            }
            if track.present_sequence
                && let Some(seq) = &track.sequence
            {
                seq.project(
                    &track.samples,
                    track.current_sample - 1,
                    &self.header.tracks[track_idx],
                    &mut pkt,
                    self.probe_order,
                    track.linear_pcm_width.is_some() || track.pcm_indexed,
                );
            }
            if let Some(clock) = &mut track.vorbis {
                let duration = clock.duration(pkt.data.data())?;
                let desc = &self.header.tracks[track_idx];
                let audio = desc.params.audio().unwrap();
                let sample_tb = Rational::new(1, audio.sample_rate as i32);
                if self.is_fragmented {
                    gapless::check_window(desc, &pkt, duration as u32)?;
                    gapless::trim_vorbis_fragment(
                        desc,
                        &track.samples,
                        &mut pkt,
                        duration,
                        self.probe_order,
                    );
                }
                if pkt.duration <= 0 {
                    pkt.duration = rescale_q(duration, sample_tb, pkt.time_base);
                }
                let last = if track.present_sequence {
                    track
                        .sequence
                        .as_ref()
                        .is_some_and(|s| track.current_sample == s.len())
                } else {
                    last_presented
                };
                if !self.ignore_edits
                    && !self.is_fragmented
                    && last
                    && pkt.pts.raw() < desc.duration
                {
                    // The edited TTS cursor may describe a different Vorbis
                    // packet. Only the physical packet's shortened duration
                    // can establish additional codec padding here.
                    let physical_duration = track
                        .sequence
                        .as_ref()
                        .filter(|_| track.present_sequence)
                        .and_then(|s| s.source_entry(&track.samples, track.current_sample - 1))
                        .map_or(pkt.duration, |p| i64::from(p.duration));
                    let keep = rescale_q(
                        physical_duration.min(desc.duration - pkt.pts.raw()),
                        pkt.time_base,
                        sample_tb,
                    );
                    let tail = duration.saturating_sub(keep);
                    if tail > 0
                        // Projected edit sequences already applied the discard
                        // from the reported TTS cursor in AudioSequence::project.
                        && (!(self.copy_seek_active || self.probe_order)
                            || !track.present_sequence && pkt.pts.raw().saturating_add(physical_duration) > desc.duration)
                        && !pkt
                            .side_data
                            .iter()
                            .any(|sd| matches!(sd,SideData::SampleTrim{skip_end,..} if *skip_end>0))
                    {
                        pkt.side_data.push(SideData::SampleTrim {
                            skip_start: 0,
                            skip_end: tail as u32,
                        });
                    }
                }
            }
            if sample.is_keyframe {
                pkt.flags |= PacketFlags::KEY;
            }
            if corrupt {
                pkt.flags |= PacketFlags::CORRUPT;
            }

            if !track.sent_display_matrix {
                track.sent_display_matrix = true;
                if let Some(m) = track.display_matrix {
                    pkt.side_data.push(SideData::DisplayMatrix(m));
                }
            }
            if !track.sent_extra_side_data {
                track.sent_extra_side_data = true;
                if !track.extra_side_data.is_empty() {
                    pkt.side_data.extend(track.extra_side_data.iter().cloned());
                }
            }

            return Ok(RecvStatus::Ready(pkt));
        }
    }
}

impl Demuxer for Mp4Demuxer {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }

    fn preserve_track_edits(&mut self, id: TrackId) -> Result<()> {
        let Some(t) = self.tracks.iter_mut().find(|t| t.track_id == id) else {
            return Err(Error::invalid_argument("mp4/remux", "unknown track"));
        };
        if self.header.tracks[id.0 as usize].codec_id == CodecId::Mp3
            && let Some(last) = t.mp3_postroll.take()
        {
            t.verify_edit_end = Some(t.samples.len());
            std::sync::Arc::make_mut(&mut t.samples).push(last);
        }
        if t.present_sequence
            && let Some(s) = &t.sequence
        {
            let desc = &mut self.header.tracks[id.0 as usize];
            desc.edit_list.clone_from(&s.original_edits);
            desc.duration = s.original_duration;
            t.present_sequence = false;
            // Header probing may have read ahead on a fragmented or ambiguous
            // stream. Edit sequences only apply to nonfragmented indexed input.
            t.set_position(0, i64::MIN);
        }
        if !self.is_fragmented {
            let desc = &mut self.header.tracks[id.0 as usize];
            desc.set_indexed_gapless(gapless::indexed(desc, &t.samples));
            // The input movie timescale can round the edit past the last
            // presented sample. Keep its actual end when the output stts
            // expands the final AU to its full coded length.
            if let Some(gap) = desc.indexed_gapless()
                && let Some(a) = desc.params.audio()
            {
                let tb = Rational::new(1, a.sample_rate as i32);
                if let Some(edit) = desc.edit_list.last_mut() {
                    edit.time_base = tb;
                    edit.media_time = Timestamp::new(i64::from(gap.priming));
                    edit.duration = gap.presentation as i64;
                }
            }
            if desc.audio_extent.is_none()
                && let Some(last) = t.samples.last()
            {
                desc.audio_extent = gapless::stored_media(desc, Some(last));
            }
        }
        Ok(())
    }

    fn add_stored_edit_track(&mut self, id: TrackId) -> Result<Option<usize>> {
        let src = self
            .tracks
            .get(id.0 as usize)
            .ok_or_else(|| Error::invalid_argument("mp4/remux", "unknown track"))?;
        if !src.present_sequence {
            // A decoder on the same port already consumes SampleTrim. A fully
            // discarded final packet does not need a second playback cursor.
            if src.mp3_postroll.is_some() {
                self.preserve_track_edits(id)?;
            }
            return Ok(None);
        }
        let mut track = src.clone();
        let index = self.tracks.len();
        track.track_id = TrackId(
            u32::try_from(index)
                .map_err(|_| Error::invalid_data("mp4/remux", "too many tracks"))?,
        );
        let mut desc = self.header.tracks[id.0 as usize].clone();
        desc.id = track.track_id;
        self.header.tracks.push(desc);
        self.tracks.push(track);
        self.preserve_track_edits(TrackId(index as u32))?;
        Ok(Some(index))
    }
    fn replay_edited_tracks(&mut self) -> Result<Vec<TrackId>> {
        let mut ids = Vec::new();
        for (track, desc) in self.tracks.iter_mut().zip(&mut self.header.tracks) {
            if !track.present_sequence
                && let Some(seq) = &track.sequence
            {
                seq.describe(desc);
                track.present_sequence = true;
                track.set_position(0, i64::MIN);
                track.sent_display_matrix = false;
                track.sent_extra_side_data = false;
                ids.push(track.track_id);
            } else {
                track.current_sample = track.samples.len();
            }
        }
        if !ids.is_empty() {
            self.replay.clear();
            self.ec3_units.clear();
            self.eof = false;
        }
        Ok(ids)
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }

    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if let Some(mut p) = self.ec3_units.pop_front() {
            // FFmpeg assigns the source position to the first parsed syncframe only.
            if self.probe_order {
                p.pos = None;
            }
            return Ok(RecvStatus::Ready(p));
        }
        let p = if let Some(p) = self.replay.pop_front() {
            p
        } else {
            match self.read_indexed_packet(usize::MAX)? {
                RecvStatus::Ready(p) => p,
                other => return Ok(other),
            }
        };
        let desc = &self.header.tracks[p.track_id.0 as usize];
        if desc.codec_id != CodecId::Eac3 {
            return Ok(RecvStatus::Ready(p));
        }
        let track = &self.tracks[p.track_id.0 as usize];
        if track.present_sequence
            && let Some(seq) = &track.sequence
        {
            self.ec3_units = crate::ec3::split(desc, p.clone(), None)?;
            seq.project_ec3(
                &track.samples,
                track.current_sample - 1,
                desc,
                &p,
                &mut self.ec3_units,
                self.probe_order,
            );
        } else {
            let final_sample = !self.is_fragmented && track.current_sample == track.samples.len();
            self.ec3_units =
                crate::ec3::split(desc, p, final_sample.then_some(track.samples.len()))?;
        }
        Ok(RecvStatus::Ready(self.ec3_units.pop_front().unwrap()))
    }

    fn indexed_decode_seek(&self) -> bool {
        self.header
            .tracks
            .iter()
            .any(|track| track.params.audio().is_some() || track.codec_id == CodecId::Mpeg4)
    }
    fn seek_for_packet_copy(&mut self, movie_us: i64) -> Result<bool> {
        self.position_copy(movie_us)
    }

    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.io.is_seekable() {
            return Err(Error::not_seekable(
                "mp4/demuxer",
                "cannot seek a non-seekable byte source",
            ));
        }

        let target_track_idx = match target.track {
            Some(tid) => self
                .tracks
                .iter()
                .position(|t| t.track_id == tid)
                .ok_or_else(|| Error::not_found("mp4/demuxer", "seek target track not found"))?,
            None => 0,
        };

        let target_ts = target.timestamp.get().unwrap_or(0);
        let track = &mut self.tracks[target_track_idx];
        let track_tb = Rational::new(1, track.timescale.max(1) as i32);
        let ts_in_track = if target.time_base.is_valid() {
            rescale_q(target_ts, target.time_base, track_tb)
        } else {
            target_ts
        };

        let keyframe_idx = if track.present_sequence
            && let Some(seq) = &track.sequence
        {
            seq.seek_index(&track.samples, ts_in_track)
        } else if track.samples.is_empty() {
            0
        } else {
            let pos = match track.samples.binary_search_by_key(&ts_in_track, |s| s.dts) {
                Ok(i) => i,
                Err(i) => {
                    if target.backward || track.linear_pcm_width.is_some() {
                        i.saturating_sub(1)
                    } else {
                        i.min(track.samples.len() - 1)
                    }
                }
            };
            let mut kf = pos;
            if target.backward {
                while kf > 0 && !track.samples[kf].is_keyframe {
                    kf -= 1;
                }
            } else {
                while kf + 1 < track.samples.len() && !track.samples[kf].is_keyframe {
                    kf += 1;
                }
                if !track.samples[kf].is_keyframe {
                    kf = pos;
                    while kf > 0 && !track.samples[kf].is_keyframe {
                        kf -= 1;
                    }
                }
            }
            kf
        };

        track.set_position(keyframe_idx, ts_in_track);

        let anchor_dts = track.next_entry().map_or(ts_in_track, |s| s.dts);

        for (i, other) in self.tracks.iter_mut().enumerate() {
            if i == target_track_idx {
                continue;
            }
            let other_tb = Rational::new(1, other.timescale.max(1) as i32);
            let other_dts = rescale_q(anchor_dts, track_tb, other_tb);
            let idx = if other.present_sequence
                && let Some(seq) = &other.sequence
            {
                seq.seek_index(&other.samples, other_dts)
            } else {
                match other.samples.binary_search_by_key(&other_dts, |s| s.dts) {
                    Ok(k) => k,
                    Err(k) => k.saturating_sub(1),
                }
            };
            other.set_position(idx, other_dts);
        }

        self.replay.clear();
        self.ec3_units.clear();
        self.copy_seek_active = false;
        self.eof = false;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Codec mapping helpers
// ---------------------------------------------------------------------------

fn map_video_codec(fourcc: &[u8; 4], object_type: Option<u8>) -> Option<CodecId> {
    match fourcc {
        b"avc1" | b"avc3" => Some(CodecId::H264),
        b"hvc1" | b"hev1" => Some(CodecId::Hevc),
        b"av01" => Some(CodecId::Av1),
        b"vp09" => Some(CodecId::Vp9),
        b"vp08" => Some(CodecId::Vp8),
        b"mjp2" => Some(CodecId::Jpeg2000),
        b"mp4v" if object_type == Some(0x6e) => Some(CodecId::Jpeg2000),
        b"mp4v" if object_type == Some(0x6c) => Some(CodecId::Mjpeg),
        b"mp4v" => Some(CodecId::Mpeg4),
        b"jpeg" => Some(CodecId::Mjpeg),
        b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" | b"ap4x" => Some(CodecId::Prores),
        _ => None,
    }
}

// ISO BMFF object types 0x69 and 0x6b describe MPEG audio, including
// both Layer II and III. The access unit carries the actual layer and layout.
fn refine_coded_params(desc: &mut TrackDescriptor, data: &[u8]) -> Result<()> {
    if let StreamParams::Video(v) = &mut desc.params {
        if desc.codec_id == CodecId::Av1
            && let Some(seq) = wedeo_syntax::av1::packet_sequence(data)
        {
            v.layout = seq.pixel_layout();
            if v.color == ColorDesc::UNSPECIFIED {
                v.color = seq.color;
            } else {
                v.color.chroma_location = seq.color.chroma_location;
            }
        }
        if desc.codec_id == CodecId::Jpeg2000 {
            wedeo_syntax::jpeg2000::refine(v, data);
        }
        #[cfg(feature = "mjpeg")]
        if desc.codec_id == CodecId::Mjpeg {
            wedeo_syntax::mjpeg::refine(v, data);
        }
        if desc.codec_id == CodecId::Prores
            && let Some((layout, color)) =
                wedeo_syntax::prores::picture_signal(data, desc.codec_tag)
        {
            v.layout = layout;
            v.color = color;
        }
        return Ok(());
    }
    let StreamParams::Audio(a) = &mut desc.params else {
        return Ok(());
    };
    if desc.codec_id == CodecId::Aac {
        wedeo_syntax::aac::discover_sbr(a, data);
        return Ok(());
    }
    let Some(h) = data.get(..4) else {
        return Err(Error::invalid_data(
            "mp4/demuxer",
            "short MPEG audio header",
        ));
    };
    let version = (h[1] >> 3) & 3;
    let layer = (h[1] >> 1) & 3;
    let rate_index = usize::from((h[2] >> 2) & 3);
    if h[0] != 255
        || h[1] & 224 != 224
        || version == 1
        || !(1..=2).contains(&layer)
        || rate_index == 3
    {
        return Err(Error::invalid_data(
            "mp4/demuxer",
            "invalid MPEG audio header",
        ));
    }
    desc.codec_id = if layer == 1 {
        CodecId::Mp3
    } else {
        CodecId::Mp2
    };
    a.sample_rate = [44100, 48000, 32000][rate_index]
        >> match version {
            0 => 2,
            2 => 1,
            _ => 0,
        };
    a.frame_size = if layer == 1 && version != 3 {
        576
    } else {
        1152
    };
    a.channel_layout = if h[3] >> 6 == 3 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    };
    Ok(())
}

fn map_audio_codec(stsd: &StsdEntry) -> Option<(CodecId, SampleFormat)> {
    match &stsd.fourcc {
        b".mp2" => Some((CodecId::Mp2, SampleFormat::F32)),
        b".mp3" => Some((CodecId::Mp3, SampleFormat::F32)),
        b"mp4a" => match stsd.esds_object_type {
            Some(0xdd) => Some((CodecId::Vorbis, SampleFormat::F32Planar)),
            Some(0x69 | 0x6B) => Some((CodecId::Mp3, SampleFormat::F32Planar)),
            Some(0xA6) => Some((CodecId::Eac3, SampleFormat::F32Planar)),
            Some(0xA5) => Some((CodecId::Ac3, SampleFormat::F32Planar)),
            _ => Some((CodecId::Aac, SampleFormat::F32Planar)),
        },
        b"ms\x00\x02" => Some((CodecId::AdpcmMs, SampleFormat::S32)),
        b"ms\x00\x11" => Some((CodecId::AdpcmImaWav, SampleFormat::S32)),
        b"ima4" => Some((CodecId::AdpcmImaQt, SampleFormat::S16)),
        b"alac" => Some((CodecId::Alac, SampleFormat::S32Planar)),
        b"Opus" => Some((CodecId::Opus, SampleFormat::F32)),
        b"fLaC" => Some((CodecId::Flac, SampleFormat::S32)),
        b"ec-3" => Some((CodecId::Eac3, SampleFormat::F32Planar)),
        b"ac-3" => Some((CodecId::Ac3, SampleFormat::F32Planar)),
        b"sowt" => match stsd.sample_size {
            8 => Some((CodecId::PcmS8, SampleFormat::U8)),
            24 => Some((CodecId::PcmS24le, SampleFormat::S32)),
            32 => Some((CodecId::PcmS32le, SampleFormat::S32)),
            _ => Some((CodecId::PcmS16le, SampleFormat::S16)),
        },
        b"twos" => match stsd.sample_size {
            8 => Some((CodecId::PcmS8, SampleFormat::U8)),
            24 => Some((CodecId::PcmS24be, SampleFormat::S32)),
            32 => Some((CodecId::PcmS32be, SampleFormat::S32)),
            _ => Some((CodecId::PcmS16be, SampleFormat::S16)),
        },
        b"in24" => {
            if stsd.pcm_little_endian == Some(true) {
                Some((CodecId::PcmS24le, SampleFormat::S32))
            } else {
                Some((CodecId::PcmS24be, SampleFormat::S32))
            }
        }
        b"in32" => {
            if stsd.pcm_little_endian == Some(true) {
                Some((CodecId::PcmS32le, SampleFormat::S32))
            } else {
                Some((CodecId::PcmS32be, SampleFormat::S32))
            }
        }
        b"fl32" => {
            if stsd.pcm_little_endian == Some(true) {
                Some((CodecId::PcmF32le, SampleFormat::F32))
            } else {
                Some((CodecId::PcmF32be, SampleFormat::F32))
            }
        }
        b"fl64" => {
            if stsd.pcm_little_endian == Some(true) {
                Some((CodecId::PcmF64le, SampleFormat::F64))
            } else {
                Some((CodecId::PcmF64be, SampleFormat::F64))
            }
        }
        b"lpcm" if stsd.lpcm_flags.is_some_and(|flags| flags & 1 != 0) => {
            match (stsd.sample_size, stsd.lpcm_flags? & 2 != 0) {
                (32, false) => Some((CodecId::PcmF32le, SampleFormat::F32)),
                (32, true) => Some((CodecId::PcmF32be, SampleFormat::F32)),
                (64, false) => Some((CodecId::PcmF64le, SampleFormat::F64)),
                (64, true) => Some((CodecId::PcmF64be, SampleFormat::F64)),
                _ => None,
            }
        }
        b"lpcm" if stsd.sample_size == 8 && stsd.lpcm_flags.is_some_and(|flags| flags & 4 == 0) => {
            Some((CodecId::PcmU8, SampleFormat::U8))
        }
        b"lpcm" | b"ipcm" => {
            let le = stsd
                .lpcm_flags
                .map(|flags| flags & 2 == 0)
                .or(stsd.pcm_little_endian)
                .unwrap_or(true);
            match (stsd.sample_size, le) {
                (8, _) => Some((CodecId::PcmS8, SampleFormat::U8)),
                (24, true) => Some((CodecId::PcmS24le, SampleFormat::S32)),
                (24, false) => Some((CodecId::PcmS24be, SampleFormat::S32)),
                (32, true) => Some((CodecId::PcmS32le, SampleFormat::S32)),
                (32, false) => Some((CodecId::PcmS32be, SampleFormat::S32)),
                (_, true) => Some((CodecId::PcmS16le, SampleFormat::S16)),
                (_, false) => Some((CodecId::PcmS16be, SampleFormat::S16)),
            }
        }
        b"fpcm" => {
            let le = stsd.pcm_little_endian.unwrap_or(true);
            match (stsd.sample_size, le) {
                (64, true) => Some((CodecId::PcmF64le, SampleFormat::F64)),
                (64, false) => Some((CodecId::PcmF64be, SampleFormat::F64)),
                (_, true) => Some((CodecId::PcmF32le, SampleFormat::F32)),
                (_, false) => Some((CodecId::PcmF32be, SampleFormat::F32)),
            }
        }
        b"raw " | b"NONE" => Some((CodecId::PcmU8, SampleFormat::U8)),
        b"ulaw" => Some((CodecId::PcmMulaw, SampleFormat::S16)),
        b"alaw" => Some((CodecId::PcmAlaw, SampleFormat::S16)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// `moov` box recursive parser
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn parse_moov(
    io: &mut BufByteSource,
    end_pos: u64,
    movie_timescale: &mut u32,
    movie_duration: &mut u64,
    tracks: &mut Vec<TrackParseState>,
    trex_defaults: &mut Vec<Trex>,
    is_fragmented: &mut bool,
    metadata: &mut Metadata,
    chapters: &mut Vec<Chapter>,
    ignore_edits: bool,
) -> Result<bool> {
    let mut has_movie_header = false;
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };

        match &header.box_type {
            b"mvhd" => {
                let payload_size = box_end.saturating_sub(io.tell());
                let mvhd = boxes::parse_mvhd(io)?;
                has_movie_header = payload_size >= 100 && mvhd.timescale != 0;
                *movie_timescale = mvhd.timescale;
                *movie_duration = mvhd.duration;
            }
            b"trak" => {
                let mut tps = TrackParseState::new();
                parse_trak(io, box_end, &mut tps, ignore_edits)?;
                tracks.push(tps);
            }
            b"mvex" => {
                *is_fragmented = true;
                parse_mvex(io, box_end, trex_defaults)?;
            }
            b"udta" => {
                parse_udta(io, box_end, metadata, chapters)?;
            }
            _ => {}
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/moov", &e))?;
        }
    }
    Ok(has_movie_header)
}

fn parse_udta(
    io: &mut BufByteSource,
    end_pos: u64,
    metadata: &mut Metadata,
    chapters: &mut Vec<Chapter>,
) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };

        match &header.box_type {
            b"meta" => {
                let payload_len = box_end.saturating_sub(io.tell()) as usize;
                if (5..=4 * 1024 * 1024).contains(&payload_len) {
                    let mut buf = vec![0u8; payload_len];
                    io.read_exact_bytes(&mut buf)
                        .map_err(|e| Error::io("mp4/meta", &e))?;
                    parse_meta_bytes(&buf, metadata);
                }
            }
            b"chpl" => {
                let payload_len = box_end.saturating_sub(io.tell()) as usize;
                if (5..=1024 * 1024).contains(&payload_len) {
                    let mut buf = vec![0u8; payload_len];
                    io.read_exact_bytes(&mut buf)
                        .map_err(|e| Error::io("mp4/chpl", &e))?;
                    parse_chpl_bytes(&buf, chapters);
                }
            }
            _ => {}
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/udta", &e))?;
        }
    }
    Ok(())
}

fn parse_meta_bytes(buf: &[u8], metadata: &mut Metadata) {
    // ISOBMFF `meta` is a full-box (4-byte version+flags); QuickTime omits those 4 bytes.
    let mut off = if buf.len() >= 12 && (&buf[8..12] == b"hdlr" || &buf[8..12] == b"ilst") {
        4
    } else if buf.len() >= 8 && (&buf[4..8] == b"hdlr" || &buf[4..8] == b"ilst") {
        0
    } else {
        4
    };

    while off + 8 <= buf.len() {
        let size =
            u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize;
        let btype = &buf[off + 4..off + 8];
        if size < 8 || off + size > buf.len() {
            break;
        }
        if btype == b"ilst" {
            parse_ilst_bytes(&buf[off + 8..off + size], metadata);
        }
        off += size;
    }
}

// Read the iTunes freeform item only when both the namespace and name match.
fn parse_ilst_bytes(buf: &[u8], metadata: &mut Metadata) {
    let mut off = 0usize;
    while off + 8 <= buf.len() {
        let size =
            u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize;
        let btype = &buf[off + 4..off + 8];
        if size < 8 || off + size > buf.len() {
            break;
        }
        if btype == b"----"
            && let Some(value) = gapless::tag_value(&buf[off + 8..off + size])
        {
            metadata.set("iTunSMPB", value);
        }
        let key: Option<&str> = match btype {
            b"\xA9nam" => Some("title"),
            b"\xA9ART" => Some("artist"),
            b"\xA9alb" => Some("album"),
            b"aART" => Some("album_artist"),
            b"\xA9day" => Some("date"),
            b"\xA9gen" => Some("genre"),
            b"\xA9cmt" => Some("comment"),
            b"desc" => Some("description"),
            b"ldes" => Some("synopsis"),
            b"\xA9too" => Some("encoder"),
            b"\xA9wrt" => Some("composer"),
            b"\xA9grp" => Some("grouping"),
            b"cprt" => Some("copyright"),
            b"\xA9lyr" => Some("lyrics"),
            _ => None,
        };
        if let Some(tag_key) = key {
            let item = &buf[off + 8..off + size];
            let mut ioff = 0usize;
            while ioff + 8 <= item.len() {
                let dsize = u32::from_be_bytes([
                    item[ioff],
                    item[ioff + 1],
                    item[ioff + 2],
                    item[ioff + 3],
                ]) as usize;
                let dtype = &item[ioff + 4..ioff + 8];
                if dsize < 8 || ioff + dsize > item.len() {
                    break;
                }
                if dtype == b"data" && dsize >= 16 {
                    let data_type = u32::from_be_bytes([
                        item[ioff + 8],
                        item[ioff + 9],
                        item[ioff + 10],
                        item[ioff + 11],
                    ]);
                    // Type 1 = UTF-8 text.
                    if data_type == 1
                        && let Ok(val) = std::str::from_utf8(&item[ioff + 16..ioff + dsize])
                    {
                        metadata.set(tag_key, val);
                    }
                }
                ioff += dsize;
            }
        }
        off += size;
    }
}

fn parse_chpl_bytes(buf: &[u8], chapters: &mut Vec<Chapter>) {
    if buf.len() < 5 {
        return;
    }
    let version = buf[0];
    let (count, mut off) = if version == 1 {
        if buf.len() < 9 {
            return;
        }
        let n = u32::from_be_bytes([buf[5], buf[6], buf[7], buf[8]]) as usize;
        (n, 9usize)
    } else {
        (buf[4] as usize, 5usize)
    };
    let chpl_tb = Rational::new(1, 10_000_000);
    for idx in 0..count {
        if off + 9 > buf.len() {
            break;
        }
        let start_100ns = u64::from_be_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ]);
        let title_len = buf[off + 8] as usize;
        off += 9;
        if off + title_len > buf.len() {
            break;
        }
        let title = String::from_utf8_lossy(&buf[off..off + title_len]).into_owned();
        off += title_len;
        let mut meta = Metadata::new();
        if !title.is_empty() {
            meta.set("title", title);
        }
        let ts = Timestamp::new(start_100ns.min(i64::MAX as u64) as i64);
        chapters.push(Chapter {
            id: (idx + 1) as i64,
            time_base: chpl_tb,
            start: ts,
            end: ts,
            metadata: meta,
        });
    }
}

fn parse_mvex(io: &mut BufByteSource, end_pos: u64, trex_defaults: &mut Vec<Trex>) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };

        if &header.box_type == b"trex" {
            trex_defaults.push(boxes::parse_trex(io)?);
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/mvex", &e))?;
        }
    }
    Ok(())
}

fn parse_trak(
    io: &mut BufByteSource,
    end_pos: u64,
    tps: &mut TrackParseState,
    ignore_edits: bool,
) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };

        match &header.box_type {
            b"tkhd" => {
                let tkhd = boxes::parse_tkhd(io)?;
                tps.track_id = tkhd.track_id;
                tps.tkhd_duration = tkhd.duration;
                tps.disposition
                    .set(TrackDisposition::DEFAULT, tkhd.flags & 1 != 0);
                tps.width = tkhd.width;
                tps.height = tkhd.height;
                tps.display_matrix = tkhd.display_matrix;
            }
            b"edts" if !ignore_edits => {
                parse_edts(io, box_end, tps)?;
            }
            b"udta" => crate::track_kind::read_udta(io, box_end, &mut tps.disposition)?,
            b"mdia" => {
                parse_mdia(io, box_end, tps)?;
            }
            _ => {}
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/trak", &e))?;
        }
    }
    Ok(())
}

fn parse_edts(io: &mut BufByteSource, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };

        if &header.box_type == b"elst" {
            tps.elst = boxes::parse_elst(io)?;
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/edts", &e))?;
        }
    }
    Ok(())
}

fn parse_mdia(io: &mut BufByteSource, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };
        let payload_size = box_end.saturating_sub(io.tell());

        match &header.box_type {
            b"mdhd" => {
                let mdhd = boxes::parse_mdhd(io)?;
                tps.timescale = mdhd.timescale;
                tps.duration = mdhd.duration;
                tps.language = mdhd.language;
            }
            b"hdlr" => {
                let hdlr = boxes::parse_hdlr(io, payload_size)?;
                tps.handler_type = hdlr.handler_type;
            }
            b"minf" => {
                parse_minf(io, box_end, tps)?;
            }
            _ => {}
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/mdia", &e))?;
        }
    }
    Ok(())
}

fn parse_minf(io: &mut BufByteSource, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };

        if &header.box_type == b"stbl" {
            parse_stbl(io, box_end, tps)?;
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/minf", &e))?;
        }
    }
    Ok(())
}

fn parse_stbl(io: &mut BufByteSource, end_pos: u64, tps: &mut TrackParseState) -> Result<()> {
    while io.tell() + 8 <= end_pos {
        let box_start = io.tell();
        let header = boxes::read_box_header(io)?;
        let box_end = if header.size == 0 {
            end_pos
        } else {
            box_start.saturating_add(header.size).min(end_pos)
        };
        let payload_size = box_end.saturating_sub(io.tell());

        match &header.box_type {
            b"stsd" => tps.stsd_entry = Some(boxes::parse_stsd(io, payload_size)?),
            b"stts" => tps.stts = boxes::parse_stts(io)?,
            b"stsc" => tps.stsc = boxes::parse_stsc(io)?,
            b"stsz" => {
                let (fixed, count, per_sample) = boxes::parse_stsz(io)?;
                tps.size_count = count;
                tps.fixed_sample_size = fixed;
                tps.sample_sizes = per_sample;
            }
            b"stco" => tps.chunk_offsets = boxes::parse_stco(io)?,
            b"co64" => tps.chunk_offsets = boxes::parse_co64(io)?,
            b"stss" => tps.sync_samples = boxes::parse_stss(io)?,
            b"ctts" => tps.ctts = boxes::parse_ctts(io)?,
            _ => {}
        }

        let current = io.tell();
        if current < box_end {
            io.skip(box_end - current)
                .map_err(|e| Error::io("mp4/stbl", &e))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Probe & Factory
// ---------------------------------------------------------------------------

/// Probe score for ISOBMFF/MP4/MOV/M4A (`90..=100` on `ftyp`, `0` on non-MP4).
/// Recognize a complete still-image major/compatible brand list in a probe prefix.
pub fn is_heif_still(head: &[u8]) -> bool {
    if head.get(4..8) != Some(b"ftyp") {
        return false;
    }
    let size = u32::from_be_bytes(head[..4].try_into().unwrap()) as usize;
    head.get(8..size).is_some_and(heif::still_brand)
}

pub fn probe_mp4(head: &[u8], _ext: Option<&str>) -> u8 {
    if head.len() < 8 {
        return 0;
    }
    let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    if size < 8 && size != 0 && size != 1 {
        return 0;
    }
    match &head[4..8] {
        b"ftyp" => {
            if head.len() >= 12 {
                match &head[8..12] {
                    b"isom" | b"iso2" | b"iso5" | b"iso6" | b"mp41" | b"mp42" | b"M4A "
                    | b"M4V " | b"qt  " | b"avc1" | b"hvc1" | b"dash" | b"cmfc" | b"3gp4"
                    | b"3gp5" => 100,
                    _ => 92,
                }
            } else {
                90
            }
        }
        b"moov" | b"mdat" | b"free" | b"wide" | b"styp" | b"moof" => 70,
        _ => 0,
    }
}

pub struct Mp4DemuxerFactory;

impl DemuxerFactory for Mp4DemuxerFactory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        static DESC: DemuxerDescriptor = DemuxerDescriptor {
            name: "mp4",
            long_name: "MP4 / MOV / M4A (ISOBMFF)",
            extensions: &["mp4", "m4a", "m4v", "mov", "3gp"],
            mime_types: &["video/mp4", "audio/mp4", "video/quicktime"],
        };
        &DESC
    }

    fn probe(&self, head: &[u8], ext: Option<&str>) -> u8 {
        probe_mp4(head, ext)
    }

    fn open_with_options(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
        options: wedeo_core::DemuxOptions,
    ) -> Result<Box<dyn Demuxer>> {
        if options.ignore_editlist != Some(true) {
            return self.open_with_purpose(source, policy, purpose);
        }
        // The default seek factories use the playback index for this format.
        let purpose = match purpose {
            DemuxPurpose::DecodeInputSeek | DemuxPurpose::PacketCopySeek => DemuxPurpose::Playback,
            other => other,
        };
        Ok(Box::new(Mp4Demuxer::open_movie(
            source, policy, purpose, true,
        )?))
    }
    fn open_for_probe(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Mp4Demuxer::open_with_purpose(
            source,
            policy,
            DemuxPurpose::PacketReport,
        )?))
    }

    fn open_for_verify(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Mp4Demuxer::open_with_purpose(
            source,
            policy,
            DemuxPurpose::Verify,
        )?))
    }

    fn open(&self, source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        Ok(Box::new(Mp4Demuxer::open(source, policy)?))
    }
}
