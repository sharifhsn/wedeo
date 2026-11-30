//! ISOBMFF / MP4 / M4A muxer implementation (Wedeo).
//!
//! Automatically selects output layout based on `sink.is_seekable()`:
//! - **Seekable sinks**: classic faststart `moov`-first MP4 (`ftyp` + `moov` + `mdat`).
//! - **Non-seekable sinks** (pipes/streams): CMAF-ready fragmented MP4 (`ftyp` + `moov` [`mvex`/`trex`] + `moof`/`mdat` fragments).

use std::io::{Seek, Write};
use wedeo_core::{
    ByteSink, Chapter, CodecId, ColorDesc, ContainerHeader, EditSegment, Error, MediaType, Muxer,
    MuxerDescriptor, MuxerFactory, Packet, PacketFlags, Rational, Result, Rounding, StreamParams,
    TrackId, rescale_q, rescale_q_rnd,
};

use crate::atoms;

#[path = "fragment_audio.rs"]
mod fragment_audio;
#[path = "fragment_policy.rs"]
mod fragment_policy;
pub use fragment_policy::FragmentPolicy;

/// Per-track state accumulated during muxing.
pub struct TrackState {
    pub quicktime: bool,
    pub track_id: TrackId,
    pub codec_id: CodecId,
    pub codec_tag: u32,
    pub crop: wedeo_core::CropRect,
    pub media_type: MediaType,
    pub enabled: bool,
    pub alternate_group: u16,
    pub disposition: wedeo_core::TrackDisposition,
    pub timescale: u32,
    pub language: Option<String>,
    pub edit_list: Vec<EditSegment>,

    // Video
    pub width: u32,
    pub height: u32,
    pub color: ColorDesc,
    pub sar: Rational,
    pub display_matrix: Option<[i32; 9]>,

    // Audio
    pub sample_rate: u32,
    pub wav_adpcm: Option<wedeo_syntax::adpcm::WavBlock>,
    pub channels: u16,
    pub channel_layout: Option<wedeo_core::ChannelLayout>,
    pub bits_per_sample: u16,
    pub bit_rate: i64,
    audio_frame_samples: u32,
    vorbis: Option<wedeo_syntax::vorbis::PacketClock>,
    ec3_group: Option<crate::ec3::Group>,
    ec3_rate: u16,
    initial_audio_padding: u32,
    first_dts: Option<i64>,
    last_dts: Option<i64>,
    end_pts: Option<i64>,
    edit_end_pts: Option<i64>,
    trailing_media_ticks: i64,

    pub extradata: Vec<u8>,

    // Classic sample table data
    pub sample_count: u32,
    pub sample_sizes: Vec<u32>,
    pub sample_durations: Vec<u32>,
    pub chunk_offsets: Vec<u64>,
    pub pcm_chunk_counts: Option<Vec<u32>>,
    pub pcm_frame_bytes: Option<u32>,
    pub sync_samples: Vec<u32>,
    pub cts_offsets: Vec<i32>,
    pub has_cts: bool,
    pub duration_ts: u64,
    pub indexed_gapless: Option<wedeo_core::AudioGapless>,
    fragment_delay: i64,
    fragment_media_origin: Option<i64>,
    fragment_windows: Vec<u32>,
    cut_start: Option<i64>,
    presentation_shift: i64,
    packet_clock_copy: bool,
    project_edit: bool,
    pub(super) negative_end: Option<NegativeTrackEnd>,
    packet_trim: bool,
    limited_fragment_aac: bool,
    pub(super) audio_extent: Option<wedeo_core::AudioExtent>,

    // Fragmented MP4 tracking
    pub next_dts: i64,
}

/// One sample inside a `moof` fragment.
#[derive(Debug, Clone, Copy)]
pub struct FragmentSample {
    pub duration: u32,
    pub size: u32,
    pub cts_offset: i32,
    pub is_key: bool,
}

/// Signed movie-clock endpoints serialized by movenc when every packet
/// precedes time zero. The movie itself still has a nonnegative extent.
#[derive(Clone, Copy, Debug)]
pub(super) struct NegativeTrackEnd {
    pub track: i64,
    pub edit: i64,
    pub wide_edit: bool,
}

/// Per-track fragment buffer for fMP4 `traf` / `trun` generation.
pub struct FragmentTrackData<P = Vec<u8>> {
    pub track_id: u32,
    pub base_decode_time: i64,
    pub data_offset: i32,
    pub samples: Vec<FragmentSample>,
    pub payload: P,
}

// Native faststart keeps at most 8 MiB of media payload in memory.
// The sample index stays resident; WebAssembly has no local spill file.
#[cfg(not(target_arch = "wasm32"))]
type MediaSpool = tempfile::SpooledTempFile;
#[cfg(target_arch = "wasm32")]
type MediaSpool = std::io::Cursor<Vec<u8>>;

enum FragmentPayload {
    Memory(Vec<u8>),
    #[cfg(not(target_arch = "wasm32"))]
    Spool(MediaSpool),
}
impl FragmentPayload {
    fn new(policy: FragmentPolicy, tracks: usize) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        if policy.needs_spool() {
            return Self::Spool(tempfile::spooled_tempfile(1_048_576 / tracks));
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (policy, tracks);
        Self::Memory(Vec::new())
    }
    fn append(&mut self, data: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Memory(v) => {
                v.extend_from_slice(data);
                Ok(())
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Spool(s) => s.write_all(data),
        }
    }
    fn drain(&mut self, out: &mut dyn ByteSink) -> std::io::Result<()> {
        match self {
            Self::Memory(v) => {
                out.write_all(v)?;
                v.clear();
                Ok(())
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Spool(s) => {
                s.rewind()?;
                std::io::copy(s, out)?;
                s.rewind()?;
                s.set_len(0)
            }
        }
    }
}

/// Native ISOBMFF / MP4 / M4A muxer owning a `Box<dyn ByteSink>`.
pub struct Mp4Muxer {
    quicktime: bool,
    sink: Box<dyn ByteSink>,
    tracks: Vec<TrackState>,
    metadata: Vec<(String, String)>,
    chapters: Vec<Chapter>,
    movie_timescale: u32,
    fragmented: bool,
    ftyp_len: u64,
    // Seekable faststart buffer
    mdat_buf: MediaSpool,
    mdat_bytes: u64,
    // Fragmented MP4 state
    frag_seq: u32,
    pending_moov: bool,
    clipped_copy: bool,
    limited_encoders: Vec<TrackId>,
    ffmpeg_copy_tracks: Option<Vec<TrackId>>,
    exit_on_error: bool,
    omit_empty_tracks: bool,
    initial_index: bool,
    fragment_origin: Option<(i64, Rational)>,
    frag_tracks: Vec<FragmentTrackData<FragmentPayload>>,
    policy: FragmentPolicy,
    cut_origin: Option<(i64, Rational)>,
    frag_total_bytes: usize,
}

impl Mp4Muxer {
    /// Create a new `Mp4Muxer` owning `sink`.
    pub fn new(sink: Box<dyn ByteSink>) -> Self {
        let fragmented = !sink.is_seekable();
        Self {
            sink,
            quicktime: false,
            tracks: Vec::new(),
            metadata: Vec::new(),
            chapters: Vec::new(),
            movie_timescale: 1000,
            fragmented,
            ftyp_len: 0,
            #[cfg(not(target_arch = "wasm32"))]
            mdat_buf: tempfile::spooled_tempfile(8 * 1024 * 1024),
            #[cfg(target_arch = "wasm32")]
            mdat_buf: MediaSpool::default(),
            mdat_bytes: 0,
            frag_seq: 0,
            pending_moov: false,
            clipped_copy: false,
            limited_encoders: Vec::new(),
            ffmpeg_copy_tracks: None,
            exit_on_error: false,
            omit_empty_tracks: false,
            initial_index: false,
            fragment_origin: None,
            frag_tracks: Vec::new(),
            policy: FragmentPolicy::default(),
            cut_origin: None,
            frag_total_bytes: 0,
        }
    }

    /// Override the default layout selected from sink seekability.
    pub fn with_fragmentation(sink: Box<dyn ByteSink>, quicktime: bool, fragmented: bool) -> Self {
        let mut muxer = Self::new(sink);
        muxer.quicktime = quicktime;
        muxer.fragmented = fragmented;
        muxer
    }

    /// mov_write_moov_tag omits classic tracks which received no packets.
    /// Fragment initialization still declares every requested track.
    pub fn omit_empty_tracks(&mut self) {
        self.omit_empty_tracks = true;
    }

    /// A clipped stream-copy supplies already projected packet timestamps.
    /// movenc omits empty classic tracks and normalizes ordinary fragment origins.
    pub fn clipped_stream_copy(&mut self) {
        self.clipped_copy = true;
        self.omit_empty_tracks();
        if self.fragmented && !self.policy.separate_origins {
            self.policy.omit_edits = true;
        }
    }

    /// Select tracks whose frame-limited exports use the encoder packet clock.
    pub fn use_frame_limit_clock(&mut self, tracks: Vec<TrackId>) {
        self.limited_encoders = tracks;
    }
    /// In classic MOV, variable-frame stream copies take their end from the
    /// submitted packet duration. Encoders may supply a separate audible end.
    pub fn use_ffmpeg_packet_clocks(&mut self, tracks: Vec<TrackId>, exit_on_error: bool) {
        self.ffmpeg_copy_tracks = Some(tracks);
        self.exit_on_error = exit_on_error;
    }

    fn find_track(&self, track_id: TrackId) -> Option<usize> {
        self.tracks.iter().position(|t| t.track_id == track_id)
    }

    fn flush_fragment(&mut self, eof: bool) -> Result<()> {
        if self.pending_moov {
            self.start_packet_timed_fragments(eof)?;
        }
        if self.frag_tracks.iter().all(|t| t.samples.is_empty()) {
            if self.initial_index {
                self.write_fragment_moov()?;
                self.initial_index = false;
            }
            return Ok(());
        }
        for (ft, track) in self.frag_tracks.iter_mut().zip(&mut self.tracks) {
            if ft.samples.is_empty() {
                continue;
            }
            let time_base = Rational::new(1, track.timescale as i32);
            if self.policy.omit_edits {
                let first = ft.base_decode_time;
                if let Some(origin) = track.fragment_media_origin {
                    ft.base_decode_time = first
                        .checked_sub(origin)
                        .filter(|&n| n >= 0)
                        .ok_or_else(|| {
                            Error::invalid_data("mp4", "fragment precedes track origin")
                        })?;
                } else {
                    let lead =
                        self.policy
                            .first_sample_lead(first, time_base, self.fragment_origin)?;
                    ft.samples[0].duration =
                        ft.samples[0].duration.checked_add(lead).ok_or_else(|| {
                            Error::invalid_data("mp4", "initial sample duration overflow")
                        })?;
                    ft.base_decode_time = 0;
                    track.fragment_media_origin = Some(first - i64::from(lead));
                }
                continue;
            }
            let offset = self.fragment_origin.map_or(0, |(origin, tb)| {
                rescale_q(origin.saturating_neg(), tb, time_base)
            });
            let first_dts = ft.base_decode_time;
            ft.base_decode_time = match track.fragment_media_origin {
                Some(first) => ft.base_decode_time.checked_sub(first),
                None => ft.base_decode_time.checked_add(offset),
            }
            .filter(|&v| v >= 0)
            .ok_or_else(|| {
                Error::invalid_data(
                    "mp4/muxer",
                    "fragment decode time precedes established origin",
                )
            })?;
            if self.initial_index {
                // An stts table begins at media tick zero. Express any later
                // first sample as a movie edit and rebase future tfdt values.
                let start = ft.base_decode_time;
                if start > 0 {
                    let empty = EditSegment {
                        media_time: wedeo_core::Timestamp::NONE,
                        duration: start,
                        time_base,
                        rate: Rational::new(1, 1),
                    };
                    if track.edit_list.is_empty() {
                        track.edit_list.push(empty);
                        track.edit_list.push(EditSegment {
                            media_time: wedeo_core::Timestamp::new(0),
                            duration: 0,
                            time_base,
                            rate: Rational::new(1, 1),
                        });
                    } else if let Some(first) = track
                        .edit_list
                        .first_mut()
                        .filter(|e| e.media_time.is_none())
                    {
                        first.duration = first.duration.saturating_add(rescale_q(
                            start,
                            time_base,
                            first.time_base,
                        ));
                    } else {
                        track.edit_list.insert(0, empty);
                    }
                }
                track.fragment_media_origin = Some(first_dts);
            }
            track.fragment_windows.clear();
        }
        let header = if self.initial_index {
            self.initial_index = false;
            self.initial_fragment_moov()?
        } else {
            self.frag_seq = self
                .frag_seq
                .checked_add(1)
                .ok_or_else(|| Error::invalid_data("mp4/muxer", "fragment sequence overflow"))?;
            let mut offset = atoms::write_moof(self.frag_seq, &self.frag_tracks).len() + 8;
            for ft in &mut self.frag_tracks {
                if ft.samples.is_empty() {
                    continue;
                }
                ft.data_offset = i32::try_from(offset).map_err(|_| {
                    Error::invalid_data("mp4/muxer", "fragment data offset out of range")
                })?;
                for sample in &ft.samples {
                    offset = offset.checked_add(sample.size as usize).ok_or_else(|| {
                        Error::invalid_data("mp4/muxer", "fragment size overflow")
                    })?;
                }
            }
            atoms::write_moof(self.frag_seq, &self.frag_tracks)
        };
        let mdat = u32::try_from(
            self.frag_total_bytes
                .checked_add(8)
                .ok_or_else(|| Error::invalid_data("mp4/muxer", "fragment size overflow"))?,
        )
        .map_err(|_| Error::invalid_data("mp4/muxer", "fragment exceeds 32-bit mdat"))?;
        let io = |e| Error::io("mp4/fragment", &e);
        self.sink.write_all(&header).map_err(io)?;
        self.sink.write_all(&mdat.to_be_bytes()).map_err(io)?;
        self.sink.write_all(b"mdat").map_err(io)?;
        for ft in &mut self.frag_tracks {
            if ft.samples.is_empty() {
                continue;
            }
            ft.payload.drain(self.sink.as_mut()).map_err(io)?;
            ft.samples.clear();
        }
        self.frag_total_bytes = 0;
        self.sink.flush().map_err(|e| Error::io("mp4/muxer", &e))?;

        Ok(())
    }

    /// A nonempty MOV initialization segment indexes the first actual media
    /// payload. Subsequent fragments continue after these same samples.
    fn initial_fragment_moov(&mut self) -> Result<Vec<u8>> {
        let mut offset = 0u64;
        let mut clocks = Vec::with_capacity(self.tracks.len());
        for (track, ft) in self.tracks.iter_mut().zip(&self.frag_tracks) {
            clocks.push(track.duration_ts);
            track.duration_ts = 0;
            track.sample_count = u32::try_from(ft.samples.len())
                .map_err(|_| Error::invalid_data("mp4/muxer", "too many initial samples"))?;
            for (i, sample) in ft.samples.iter().enumerate() {
                track.chunk_offsets.push(offset);
                track.sample_sizes.push(sample.size);
                track.sample_durations.push(sample.duration);
                track.cts_offsets.push(sample.cts_offset);
                track.has_cts |= sample.cts_offset != 0;
                if sample.is_key {
                    track.sync_samples.push(i as u32 + 1);
                }
                track.duration_ts += u64::from(sample.duration);
                offset += u64::from(sample.size);
            }
            track.index_pcm_chunks()?;
        }
        let header = self.build_faststart_moov(8);
        for (t, clock) in self.tracks.iter_mut().zip(clocks) {
            t.duration_ts = clock;
            t.sample_count = 0;
            t.chunk_offsets.clear();
            t.sample_sizes.clear();
            t.pcm_chunk_counts = None;
            t.sample_durations.clear();
            t.cts_offsets.clear();
            t.sync_samples.clear();
            t.has_cts = false;
        }
        Ok(header)
    }

    fn build_faststart_moov(&mut self, mdat_header_size: u64) -> Vec<u8> {
        let original_offsets: Vec<Vec<u64>> = self
            .tracks
            .iter()
            .map(|t| t.chunk_offsets.clone())
            .collect();

        let trial_moov = atoms::write_moov(
            &self.tracks,
            self.movie_timescale,
            self.fragmented,
            &self.metadata,
            &self.chapters,
            self.omit_empty_tracks,
        );
        let mut moov_size = trial_moov.len() as u64;

        for iter in 0..2 {
            let base = self.ftyp_len + moov_size + mdat_header_size;
            for (track, orig) in self.tracks.iter_mut().zip(original_offsets.iter()) {
                track.chunk_offsets = orig.iter().map(|&o| base + o).collect();
            }

            let moov = atoms::write_moov(
                &self.tracks,
                self.movie_timescale,
                self.fragmented,
                &self.metadata,
                &self.chapters,
                self.omit_empty_tracks,
            );
            let new_size = moov.len() as u64;
            if new_size == moov_size || iter == 1 {
                return moov;
            }
            moov_size = new_size;
        }
        unreachable!()
    }
}

impl Muxer for Mp4Muxer {
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        self.begin(header)
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        self.write_interleaved_packet(p, &mut std::iter::empty())
    }
    fn write_interleaved_packet(
        &mut self,
        p: &Packet,
        queued: &mut dyn Iterator<Item = &Packet>,
    ) -> Result<()> {
        self.choose_classic_origin(p, queued);
        let i = self
            .find_track(p.track_id)
            .ok_or_else(|| Error::not_found("mp4/muxer", "unknown track"))?;
        if self.tracks[i].codec_id != CodecId::Eac3 {
            return self.write_media_packet(p);
        }
        let t = &mut self.tracks[i];
        let h = wedeo_syntax::ac3::EnhancedHeader::parse(p.data.data())?;
        let bytes = h.canonical_unit(p.data.data())?;
        let mut config = h.config_from_frame(&bytes)?;
        if t.ec3_rate != 0 && t.extradata[2..] != config[2..] {
            return Err(Error::unsupported("mp4/ec3", "EC3 configuration changed"));
        }
        t.ec3_rate = t.ec3_rate.max(u16::from_be_bytes([config[0], config[1]]));
        config[..2].copy_from_slice(&t.ec3_rate.to_be_bytes());
        t.extradata = config;
        if h.blocks == 6 && t.ec3_group.is_none() {
            let mut packet = p.clone();
            if h.swapped {
                packet.data = wedeo_core::Buffer::from_slice(&bytes);
            }
            return self.write_media_packet(&packet);
        }
        if let Some(packet) = crate::ec3::Group::push(&mut t.ec3_group, p, h, &bytes)? {
            self.write_media_packet(&packet)?;
        }
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.finish()
    }
}
impl Mp4Muxer {
    fn begin(&mut self, header: &ContainerHeader) -> Result<()> {
        if header.tracks.is_empty() {
            return Err(Error::invalid_argument(
                "mp4/muxer",
                "container header has no tracks",
            ));
        }

        let limited_fragments = self.fragmented
            && self.policy.empty_init()
            && header
                .tracks
                .iter()
                .any(|t| t.codec_id == CodecId::Aac && self.limited_encoders.contains(&t.id));
        if limited_fragments && !self.policy.separate_origins {
            // mov_init disables automatic edits for an immediate, zero-based init segment.
            self.policy.omit_edits = true;
        }

        // movenc chooses a common movie tick from the output stream time
        // bases. A fixed millisecond edit can remove real audio samples.
        let common = header.tracks.iter().try_fold(1u64, |common, track| {
            let den = if self.clipped_copy && track.time_base.is_valid() {
                track.time_base.den as u64
            } else if (self.fragmented && track.indexed_gapless().is_some())
                || matches!(
                    track.codec_id,
                    CodecId::Mp2 | CodecId::Mp3 | CodecId::Ac3 | CodecId::Eac3 | CodecId::Vorbis
                )
            {
                u64::from(compute_timescale(track))
            } else if track.time_base.is_valid() {
                track.time_base.den as u64
            } else {
                u64::from(compute_timescale(track))
            };
            let lcm = (common / wedeo_core::time::gcd(common, den)) * den;
            (lcm < i32::MAX as u64).then_some(lcm)
        });
        self.movie_timescale = common.unwrap_or(1000).max(1000) as u32;
        self.metadata = header
            .metadata
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        self.chapters = header.chapters.clone();

        // movenc::enable_tracks chooses a default separately for audio and video.
        let mut defaults = [0usize; 2];
        for desc in &header.tracks {
            if desc
                .disposition
                .contains(wedeo_core::TrackDisposition::DEFAULT)
            {
                defaults[usize::from(desc.params.audio().is_some())] += 1;
            }
        }
        let separate_groups = defaults.iter().any(|&count| count > 1);
        let mut has_video = false;
        let mut has_audio = false;

        for (i, desc) in header.tracks.iter().enumerate() {
            if self.quicktime
                && self.ffmpeg_copy_tracks.is_some()
                && matches!(desc.codec_id, CodecId::Opus | CodecId::Flac)
            {
                return Err(Error::invalid_argument(
                    "ffmpeg/mux",
                    format!("{} only supported in MP4", desc.codec_id.name()),
                ));
            }

            if self.fragmented
                && matches!(desc.codec_id, CodecId::Ac3 | CodecId::Eac3)
                && desc.params.audio().is_none_or(|a| a.extradata.is_empty())
            {
                return Err(Error::invalid_data(
                    "mp4/muxer",
                    "fragmented AC-3 needs dac3 before the first packet",
                ));
            }
            let wav_adpcm = if let Some(a) = desc.params.audio() {
                wedeo_syntax::adpcm::WavBlock::from_audio(desc.codec_id, a)?
            } else {
                None
            };
            let ima4 = desc.codec_id == CodecId::AdpcmImaQt;
            if ima4 && self.fragmented {
                return Err(Error::not_seekable(
                    "mov/muxer",
                    "IMA4 needs a final presentation edit on a seekable output",
                ));
            }
            if ima4
                && !desc.params.audio().is_some_and(|a| {
                    (1..=2).contains(&a.channel_layout.nb_channels) && a.sample_rate != 0
                })
            {
                return Err(Error::invalid_data(
                    "mov/muxer",
                    "invalid IMA4 audio geometry",
                ));
            }
            if !(is_supported_codec(desc.codec_id)
                || self.quicktime
                    && (ima4 || wav_adpcm.is_some() || desc.codec_id == CodecId::Prores))
            {
                return Err(Error::unsupported(
                    "mp4/muxer",
                    format!("unsupported codec: {}", desc.codec_id.name()),
                ));
            }

            if !self.quicktime
                && atoms::iso_pcm(desc.codec_id).is_some()
                && let Some(a) = desc.params.audio()
                && a.channel_layout.nb_channels > 1
                && !crate::chnl::representable(&a.channel_layout)
            {
                return Err(Error::unsupported(
                    "mp4/muxer",
                    format!("unsupported PCM channel layout {}", a.channel_layout),
                ));
            }
            let audio = desc.params.audio().is_some();
            let kind = usize::from(audio);
            let first = if audio { !has_audio } else { !has_video };
            let enabled = desc
                .disposition
                .contains(wedeo_core::TrackDisposition::DEFAULT)
                || (first && defaults[kind] == 0);
            let mut timescale = compute_timescale(desc);
            if (self.clipped_copy || matches!(desc.codec_id, CodecId::Mjpeg | CodecId::Jpeg2000))
                && desc.params.video().is_some()
            {
                while timescale < 10000 {
                    timescale *= 2;
                }
            }
            let (
                media_type,
                width,
                height,
                color,
                sar,
                display_matrix,
                sample_rate,
                channels,
                bits_per_sample,
                bit_rate,
                extradata,
            ) = match &desc.params {
                StreamParams::Video(vp) => {
                    has_video = true;
                    (
                        MediaType::Video,
                        vp.width,
                        vp.height,
                        vp.color,
                        vp.sar,
                        vp.display_matrix,
                        0,
                        0,
                        0,
                        vp.bit_rate,
                        vp.extradata.clone(),
                    )
                }
                StreamParams::Audio(ap) => {
                    has_audio = true;
                    (
                        MediaType::Audio,
                        0,
                        0,
                        ColorDesc::UNSPECIFIED,
                        Rational::new(1, 1),
                        None,
                        ap.sample_rate,
                        ap.channel_layout.nb_channels as u16,
                        (ap.bits_per_coded_sample as u16).max(16),
                        ap.bit_rate,
                        if wav_adpcm.is_some() {
                            wedeo_syntax::adpcm::wave_format(desc.codec_id, ap)?
                        } else if desc.codec_id == CodecId::Vorbis {
                            wedeo_syntax::vorbis::Headers::parse(&ap.extradata)?.xiph_config()
                        } else if desc.codec_id == CodecId::Flac {
                            if ap.extradata.starts_with(b"fLaC") {
                                wedeo_syntax::flac::blocks(wedeo_syntax::flac::streaminfo(
                                    &ap.extradata,
                                )?)?
                            } else {
                                wedeo_syntax::flac::blocks(&ap.extradata)?
                            }
                        } else if desc.codec_id == CodecId::Alac {
                            wedeo_syntax::alac::magic_cookie(&ap.extradata)?.to_vec()
                        } else {
                            ap.extradata.clone()
                        },
                    )
                }
                _ => {
                    return Err(Error::unsupported(
                        "mp4/muxer",
                        "only video and audio tracks are supported",
                    ));
                }
            };

            validate_extradata(desc.codec_id, &extradata)?;

            let vorbis = if desc.codec_id == CodecId::Vorbis {
                Some(wedeo_syntax::vorbis::PacketClock::new(
                    &wedeo_syntax::vorbis::Headers::parse(&extradata)?,
                )?)
            } else {
                None
            };
            let limited_fragment_aac = limited_fragments
                && desc.codec_id == CodecId::Aac
                && self.limited_encoders.contains(&desc.id);
            let packet_clock_copy = !self.fragmented
                && self
                    .ffmpeg_copy_tracks
                    .as_ref()
                    .is_some_and(|ids| ids.contains(&desc.id))
                && desc.indexed_gapless().is_none()
                && (desc.edit_list.is_empty() || desc.single_media_edit().is_some());
            let simple_edit = desc.single_media_edit();
            // A moved in-point can become positive at the output. movenc
            // derives its empty edit from the first submitted PTS in this case.
            let shifted_copy = simple_edit.is_some_and(|(delay, edit)| {
                delay > 0 && edit.media_time.raw() > 0 && edit.duration > 0
            }) && desc.params.audio().is_some()
                && desc.audio_extent.is_none();
            let project_edit = packet_clock_copy
                || (!self.fragmented
                    && self.ffmpeg_copy_tracks.is_some()
                    && desc.indexed_gapless().is_none()
                    && (desc.edit_list.is_empty() || simple_edit.is_some())
                    && (self.explicit_classic_origin() || shifted_copy));
            self.tracks.push(TrackState {
                packet_clock_copy,
                project_edit,
                negative_end: None,
                limited_fragment_aac,
                vorbis,
                quicktime: self.quicktime,
                track_id: desc.id,
                codec_id: desc.codec_id,
                codec_tag: desc.codec_tag,
                crop: desc
                    .params
                    .video()
                    .map_or(wedeo_core::CropRect::ZERO, |v| v.crop),
                wav_adpcm,
                media_type,
                enabled,
                disposition: desc.disposition,
                alternate_group: if separate_groups {
                    i as u16
                } else {
                    kind as u16
                },
                timescale,
                language: desc.language.clone(),
                edit_list: if self.policy.omit_edits || project_edit {
                    Vec::new()
                } else {
                    desc.edit_list.clone()
                },
                width,
                height,
                color,
                sar,
                display_matrix,
                sample_rate,
                channel_layout: desc.params.audio().map(|a| a.channel_layout.clone()),
                channels,
                bits_per_sample,
                bit_rate,
                extradata,
                initial_audio_padding: desc.params.audio().map_or(0, |a| a.initial_padding),
                ec3_group: None,
                ec3_rate: 0,
                audio_frame_samples: desc
                    .params
                    .audio()
                    .filter(|a| {
                        matches!(
                            desc.codec_id,
                            CodecId::Ac3
                                | CodecId::Eac3
                                | CodecId::Aac
                                | CodecId::Mp3
                                | CodecId::Mp2
                        ) && a.sample_rate == timescale
                    })
                    .map_or(0, |a| match desc.codec_id {
                        CodecId::Mp3 if a.sample_rate <= 24000 => 576,
                        CodecId::Mp3 | CodecId::Mp2 => 1152,
                        CodecId::Eac3 => 1536,
                        _ => a.frame_size,
                    }),
                first_dts: None,
                last_dts: None,
                end_pts: None,
                edit_end_pts: None,
                trailing_media_ticks: 0,
                sample_count: 0,
                sample_sizes: Vec::new(),
                sample_durations: Vec::new(),
                chunk_offsets: Vec::new(),
                pcm_chunk_counts: None,
                pcm_frame_bytes: pcm_bytes(desc.codec_id, channels),

                sync_samples: Vec::new(),
                cts_offsets: Vec::new(),
                has_cts: false,
                duration_ts: 0,
                indexed_gapless: None,
                fragment_delay: 0,
                fragment_media_origin: None,
                fragment_windows: Vec::new(),
                cut_start: None,
                presentation_shift: desc.single_media_edit().map_or(0, |(delay, e)| {
                    // mov_fix_index uses the edit span for the final indexed
                    // packet when there is no following DTS. A sole packet
                    // wholly in preroll keeps the movie delay as its timestamp.
                    let shift = if self.policy.omit_edits
                        && desc.nb_frames == Some(1)
                        && media_type == MediaType::Audio
                        && e.duration > 0
                        && e.duration <= e.media_time.raw()
                    {
                        delay
                    } else {
                        delay.saturating_sub(e.media_time.raw())
                    };
                    rescale_q(shift, desc.time_base, Rational::new(1, timescale as i32))
                }),
                audio_extent: if self.policy.omit_edits {
                    None
                } else {
                    desc.audio_extent
                },
                packet_trim: self.fragmented
                    && !limited_fragment_aac
                    && !self.policy.omit_edits
                    && !self.quicktime
                    && desc.indexed_gapless().is_none()
                    && super::demuxer::gapless::packet_timed(desc.codec_id)
                    && desc.params.audio().is_some_and(|a| {
                        (a.sample_rate == timescale || desc.codec_id == CodecId::Opus)
                            && (a.frame_size > 0
                                || desc.codec_id == CodecId::Opus
                                || desc.codec_id == CodecId::Vorbis)
                            && ((a.initial_padding > 0 && desc.edit_list.is_empty())
                                || matches!(
                                    desc.audio_extent,
                                    Some(wedeo_core::AudioExtent::OpenEdit)
                                ))
                    }),
                next_dts: 0,
            });

            self.frag_tracks.push(FragmentTrackData {
                track_id: i as u32 + 1,
                base_decode_time: 0,
                data_offset: 0,
                samples: Vec::new(),
                payload: FragmentPayload::new(self.policy, header.tracks.len()),
            });
        }

        let ftyp = if self.quicktime {
            atoms::mp4_box(b"ftyp", b"qt  \0\0\x02\0qt  ")
        } else {
            atoms::write_ftyp(has_video, has_audio, self.fragmented)
        };
        self.ftyp_len = ftyp.len() as u64;
        self.sink
            .write_all(&ftyp)
            .map_err(|e| Error::io("mp4/muxer", &e))?;

        if self.fragmented && !self.quicktime && !self.policy.omit_edits {
            self.prepare_gapless_copy(header);
        }
        self.initial_index = self.policy.indexed_first();
        self.pending_moov = self.initial_index
            || self.policy.delayed()
            || self
                .tracks
                .iter()
                .any(|t| t.packet_trim && t.edit_list.is_empty());
        if self.fragmented && !self.pending_moov {
            self.write_fragment_moov()?;
        }

        self.sink.flush().map_err(|e| Error::io("mp4/muxer", &e))?;
        Ok(())
    }

    fn write_fragment_moov(&mut self) -> Result<()> {
        let moov = atoms::write_moov(
            &self.tracks,
            self.movie_timescale,
            true,
            &self.metadata,
            &self.chapters,
            self.omit_empty_tracks,
        );
        self.sink
            .write_all(&moov)
            .map_err(|e| Error::io("mp4/muxer", &e))
    }

    fn start_packet_timed_fragments(&mut self, eof: bool) -> Result<()> {
        let single_audio = self
            .tracks
            .iter()
            .filter(|t| t.media_type == MediaType::Audio)
            .count()
            == 1;
        let origin = self
            .tracks
            .iter()
            .filter_map(|t| Some((t.first_dts?, t.timescale)))
            .min_by(|&(a, a_scale), &(b, b_scale)| {
                (i128::from(a) * i128::from(b_scale)).cmp(&(i128::from(b) * i128::from(a_scale)))
            });
        let limited_delayed = self.policy.delayed()
            && !self.policy.omit_edits
            && self.tracks.iter().any(|t| t.limited_fragment_aac);
        for (track, frag) in self.tracks.iter_mut().zip(&mut self.frag_tracks) {
            if limited_delayed
                && track.edit_list.is_empty()
                && !track.packet_trim
                && let (Some(first), Some(sample)) = (track.first_dts, frag.samples.first())
            {
                let tb = Rational::new(1, track.timescale as i32);
                let shift = origin.map_or(0, |(ts, scale)| {
                    rescale_q_rnd(
                        self.policy.timestamp_mode.explicit_origin(ts),
                        Rational::new(1, scale as i32),
                        tb,
                        Rounding::Down,
                        false,
                    )
                });
                track.fragment_media_origin = Some(first);
                track.prepare_delayed_edit(
                    first.saturating_sub(shift),
                    i64::from(sample.cts_offset),
                    self.movie_timescale,
                );
            } else if track.packet_trim && track.edit_list.is_empty() {
                track.prepare_fragment_edit(frag, self.fragment_origin, single_audio, eof)?;
            }
        }
        if !self.initial_index {
            self.write_fragment_moov()?;
        }
        self.pending_moov = false;
        Ok(())
    }

    fn prepare_gapless_copy(&mut self, header: &ContainerHeader) {
        // The iTunes tag belongs to one soundtrack. Keep independent audio
        // tracks on their standard edit lists when the tag would be ambiguous.
        let mut audio = header
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.params.audio().is_some());
        let Some((index, desc)) = audio.next() else {
            return;
        };
        if audio.next().is_some() {
            return;
        }
        let Some(gap) = desc.indexed_gapless() else {
            return;
        };
        let (delay, mut edit) = if desc.edit_list.is_empty() {
            (
                0,
                EditSegment {
                    media_time: wedeo_core::Timestamp::new(0),
                    duration: desc.duration,
                    time_base: desc.time_base,
                    rate: Rational::new(1, 1),
                },
            )
        } else if let Some(edit) = desc.single_media_edit() {
            edit
        } else {
            return;
        };
        let Ok(presented) = i64::try_from(gap.presentation) else {
            return;
        };
        let frame = self.tracks[index].audio_frame_samples;
        let priming = i64::from(gap.priming);
        let sample_tb = Rational::new(1, self.tracks[index].timescale as i32);
        let delay = rescale_q(delay, desc.time_base, sample_tb);
        edit.media_time = edit
            .media_time
            .rescale(edit.time_base, sample_tb, Rounding::NearInf);
        edit.duration = rescale_q(edit.duration, edit.time_base, sample_tb);
        edit.time_base = sample_tb;
        if !(0..=priming).contains(&delay)
            || edit.media_time.get() != Some(priming)
            || presented <= 0
            || edit.duration < presented
            || gap.priming >= 16384
            || (desc.codec_id == CodecId::Aac && gap.padding == 0)
            || !super::demuxer::gapless::valid_padding(desc.codec_id, frame, gap.padding)
            || !gap
                .coded()
                .is_some_and(|n| super::demuxer::gapless::valid_coded(desc.codec_id, n, frame))
            || !desc
                .params
                .audio()
                .is_some_and(|a| a.sample_rate == self.tracks[index].timescale)
        {
            return;
        }

        // iTunSMPB uses unsigned coded-sample time. Keep the original edit
        // and shift the whole movie to the same nonnegative decode origin.
        let empty = |duration| EditSegment {
            media_time: wedeo_core::Timestamp::NONE,
            duration,
            time_base: sample_tb,
            rate: Rational::new(1, 1),
        };
        for (i, track) in self.tracks.iter_mut().enumerate() {
            if i == index {
                track.indexed_gapless = Some(gap);
                track.edit_list.clear();
                if priming > 0 {
                    track.edit_list.push(empty(priming));
                }
                edit.duration = presented;
                track.edit_list.push(edit);
            } else if priming != delay {
                if track.edit_list.is_empty() {
                    track.fragment_delay = rescale_q(
                        priming - delay,
                        sample_tb,
                        Rational::new(1, track.timescale as i32),
                    );
                } else if let Some(e) = track
                    .edit_list
                    .first_mut()
                    .filter(|e| e.media_time.is_none())
                {
                    e.duration = e.duration.saturating_add(rescale_q(
                        priming - delay,
                        sample_tb,
                        e.time_base,
                    ));
                } else {
                    track.edit_list.insert(0, empty(priming - delay));
                }
            }
        }
    }

    fn explicit_classic_origin(&self) -> bool {
        !self.fragmented
            && !self.policy.omit_edits
            && self.ffmpeg_copy_tracks.is_some()
            && self.policy.shifts_origin()
    }
    fn choose_classic_origin(&mut self, first: &Packet, queued: &mut dyn Iterator<Item = &Packet>) {
        if self.fragment_origin.is_some() || !self.explicit_classic_origin() {
            return;
        }
        let ticks = |p: &Packet| {
            let t = &self.tracks[self.find_track(p.track_id)?];
            let tb = Rational::new(1, t.timescale as i32);
            let dts = p.dts.get().or(p.pts.get())?;
            Some((
                rescale_q(dts, p.time_base, tb).saturating_add(t.presentation_shift),
                tb,
            ))
        };
        let Some(first) = ticks(first) else {
            return;
        };
        let (start, tb) = queued.filter_map(ticks).fold(first, |a, b| {
            if i128::from(a.0) * i128::from(b.1.den) <= i128::from(b.0) * i128::from(a.1.den) {
                a
            } else {
                b
            }
        });
        let origin = self.policy.timestamp_mode.explicit_origin(start);
        self.fragment_origin = Some((origin, tb));
        for t in &mut self.tracks {
            let shift = rescale_q_rnd(
                origin.saturating_neg(),
                tb,
                Rational::new(1, t.timescale as i32),
                Rounding::Up,
                false,
            );
            t.presentation_shift = t.presentation_shift.saturating_add(shift);
        }
    }
    fn write_media_packet(&mut self, pkt: &Packet) -> Result<()> {
        let track_idx = self
            .find_track(pkt.track_id)
            .ok_or_else(|| Error::not_found("mp4/muxer", "packet track_id not in header"))?;

        let timescale = self.tracks[track_idx].timescale.max(1);
        let track_tb = Rational::new(1, timescale as i32);

        let rescale_ts = |ts: i64| -> i64 {
            if pkt.time_base.is_valid() && pkt.time_base != track_tb {
                rescale_q(ts, pkt.time_base, track_tb)
            } else {
                ts
            }
        };

        let input_dts = pkt.dts.get().or(pkt.pts.get());
        let state = &self.tracks[track_idx];
        let mut dts = match input_dts {
            Some(ts) => rescale_ts(ts),
            None if state.packet_clock_copy => state.last_dts.unwrap_or(0),
            None => state.next_dts,
        };
        let cts_offset = pkt
            .pts
            .get()
            .map_or(0, |pts| (rescale_ts(pts) - dts) as i32);
        let track = &mut self.tracks[track_idx];
        let presentation_shift = if track.project_edit && !self.policy.omit_edits {
            // A fallback from the preceding output timestamp is already on
            // the shifted clock, including when an audio lace has no DTS.
            if input_dts.is_some() || track.first_dts.is_none() {
                dts = dts.saturating_add(track.presentation_shift);
            }
            0
        } else {
            track.presentation_shift
        };
        let vorbis_encoder_clock = track.codec_id == CodecId::Vorbis
            && !self.fragmented
            && self.limited_encoders.contains(&track.track_id);
        let mp3_encoder_clock = self.limited_encoders.contains(&track.track_id)
            && !self.fragmented
            && track.codec_id == CodecId::Mp3
            && track.edit_list.is_empty()
            && pkt.time_base == track_tb;
        let flush_packet = mp3_encoder_clock && pkt.duration == 0
            && pkt.side_data.iter().any(|s|matches!(s,wedeo_core::SideData::SampleTrim{skip_end,..} if *skip_end==track.audio_frame_samples && *skip_end>0));
        let samples = i64::from(track.audio_frame_samples);
        let vorbis_frames = track
            .vorbis
            .as_mut()
            .map(|clock| clock.duration(pkt.data.data()))
            .transpose()?;
        if let Some(n) = vorbis_frames
            && !self.clipped_copy
            && track.last_dts.is_none()
            && track.edit_list.is_empty()
            && let Some(ts) = input_dts
            && rescale_q(
                -n,
                Rational::new(1, track.sample_rate as i32),
                pkt.time_base,
            ) == ts
        {
            dts = rescale_q(-n, Rational::new(1, track.sample_rate as i32), track_tb);
        }
        // Use the exact sample-domain CodecDelay when it rounds to the first
        // container timestamp. A millisecond clock loses 16 samples at 48 kHz.
        if matches!(
            track.codec_id,
            CodecId::Mp2 | CodecId::Mp3 | CodecId::Ac3 | CodecId::Eac3
        ) && track.last_dts.is_none()
            && track.edit_list.is_empty()
            && track.initial_audio_padding != 0
            && let Some(ts) = input_dts
        {
            let start = -rescale_q(
                i64::from(track.initial_audio_padding),
                Rational::new(1, track.sample_rate as i32),
                track_tb,
            );
            if rescale_q(start, track_tb, pkt.time_base) == ts {
                dts = start;
            }
        }
        if (samples > 0 || self.clipped_copy && track.pcm_frame_bytes.is_some())
            && !(self.clipped_copy && track.codec_id == CodecId::Vorbis)
            && let Some(ts) = input_dts
            && let Some(expected) = track
                .last_dts
                .map(|last| last.saturating_add(samples))
                .or_else(|| self.clipped_copy.then_some(0))
        {
            dts = wedeo_core::time::audio_sample_clock(ts, pkt.time_base, track_tb, dts, expected);
        }
        // A repeated MOV edit can replay audio preroll at an earlier DTS. In
        // an output with no edits, ffmpeg_mux advances the replay by one tick.
        if (self.policy.omit_edits
            || (self.ffmpeg_copy_tracks.is_some()
                && !self.fragmented
                && track.edit_list.is_empty()))
            && track.media_type == MediaType::Audio
            && let Some(last) = track.last_dts
            && dts <= last
        {
            if self.exit_on_error {
                return Err(Error::invalid_argument(
                    "ffmpeg/mux",
                    "non-monotonic output DTS",
                ));
            }
            dts = last
                .checked_add(1)
                .ok_or_else(|| Error::invalid_data("mp4", "audio DTS overflow"))?;
        }
        let pcm_frames = if let Some(width) = track.pcm_frame_bytes {
            if pkt.is_empty() || !pkt.len().is_multiple_of(width as usize) {
                return Err(Error::invalid_data(
                    "mov/pcm",
                    "packet contains an incomplete PCM frame",
                ));
            }
            Some(
                u32::try_from(pkt.len() / width as usize)
                    .map_err(|_| Error::invalid_data("mov/pcm", "PCM packet too large"))?,
            )
        } else {
            None
        };
        let duration = if track.packet_clock_copy && pkt.duration == 0 {
            0
        } else if track.codec_id == CodecId::Eac3
            && self.clipped_copy
            && pkt.duration == 0
            && pkt
                .side_data
                .iter()
                .any(|sd| matches!(sd, wedeo_core::SideData::MpegTsStreamId(_)))
        {
            // Preserve the unknown parser duration on an isolated transport
            // access unit. The coded syncframe still decodes in full.
            0
        } else if track.codec_id == CodecId::Eac3 {
            // The final group can be shorter than 1536 samples. Converting its
            // coded length through Matroska milliseconds a second time loses
            // real samples even when the edit list uses an exact sample tick.
            rescale_q(
                i64::from(crate::ec3::samples(pkt.data.data())?),
                Rational::new(1, track.sample_rate as i32),
                track_tb,
            ) as u32
        } else if track.codec_id == CodecId::Ac3
            && !self.clipped_copy
            && track.initial_audio_padding > 0
            && pkt.time_base != track_tb
        {
            // The millisecond BlockDuration can be rounded or already shortened
            // for DiscardPadding. The stored AC-3 syncframe always spans 1536 samples.
            rescale_q(1536, Rational::new(1, track.sample_rate as i32), track_tb) as u32
        } else if pkt.duration > 0 {
            rescale_ts(pkt.duration).max(1) as u32
        } else if let Some(frames) = pcm_frames {
            // Matroska may leave the duration implicit; its demux clock rounds down.
            let ticks = rescale_q_rnd(
                i64::from(frames),
                track_tb,
                pkt.time_base,
                Rounding::Down,
                false,
            );
            if ticks > 0 {
                rescale_ts(ticks) as u32
            } else {
                frames
            }
        } else if let Some(n) = vorbis_frames {
            let sample_tb = Rational::new(1, track.sample_rate as i32);
            let ticks = if self.clipped_copy {
                rescale_ts(rescale_q_rnd(
                    n,
                    sample_tb,
                    pkt.time_base,
                    Rounding::Down,
                    false,
                ))
            } else {
                rescale_q(n, sample_tb, track_tb)
            };
            ticks.max(1) as u32
        } else if track.codec_id == CodecId::Alac {
            let config = wedeo_syntax::alac::magic_cookie(&track.extradata)?;
            let block = u32::from_be_bytes(config[..4].try_into().unwrap());
            rescale_q(
                i64::from(wedeo_syntax::alac::packet_frames(pkt.data.data(), block)?),
                Rational::new(1, track.sample_rate as i32),
                track_tb,
            )
            .max(1) as u32
        } else if track.codec_id == CodecId::Flac {
            // A terminal FLAC block can be shorter than one Matroska tick.
            rescale_q(
                i64::from(wedeo_syntax::flac::frame_samples(pkt.data.data())?),
                Rational::new(1, track.sample_rate as i32),
                track_tb,
            )
            .max(1) as u32
        } else if samples > 0 && pkt.time_base.is_valid() {
            // Matroska SimpleBlocks often omit duration. FFmpeg's demuxer
            // expresses the inferred duration in whole input ticks first.
            let ticks = rescale_q_rnd(samples, track_tb, pkt.time_base, Rounding::Down, false);
            if ticks > 0 {
                rescale_ts(ticks) as u32
            } else {
                samples as u32
            }
        } else {
            1
        };
        let pcm_indexed = track.wav_adpcm.filter(|_| {
            !self.fragmented && track.sample_rate <= 65535 && track.timescale == track.sample_rate
        });
        let duration = if track.codec_id == CodecId::AdpcmImaQt || pcm_indexed.is_some() {
            // The media table covers whole coded blocks. A presentation edit
            // removes priming and the padding at the end of the final block.
            let (align, frames) = pcm_indexed.map_or((usize::from(track.channels) * 34, 64), |b| {
                (b.block_bytes(), b.frames_per_block() as i64)
            });
            if pkt.is_empty() || !pkt.len().is_multiple_of(align) {
                return Err(Error::invalid_data(
                    "mov/muxer",
                    "invalid QuickTime ADPCM packet size",
                ));
            }
            let groups = (pkt.len() / align) as i64;
            let coded = rescale_q(
                groups * frames,
                Rational::new(1, track.sample_rate as i32),
                track_tb,
            );
            track.first_dts.get_or_insert(dts);
            track.trailing_media_ticks = if pkt.duration > 0 {
                (coded - i64::from(duration)).max(0)
            } else {
                0
            };
            for side in &pkt.side_data {
                if let wedeo_core::SideData::SampleTrim { skip_end, .. } = side {
                    track.trailing_media_ticks = track.trailing_media_ticks.max(rescale_q(
                        i64::from(*skip_end),
                        Rational::new(1, track.sample_rate as i32),
                        track_tb,
                    ));
                }
            }
            u32::try_from(coded)
                .map_err(|_| Error::invalid_data("mov/muxer", "ADPCM packet duration too large"))?
        } else {
            duration
        };
        // For Ogg Opus and Vorbis, movenc receives a variable frame size.
        // On a clipped copy it stores the reported packet duration, including
        // the shortened final Opus packet, without applying skip_end again.
        let ogg_copy_duration = self.clipped_copy
            && matches!(track.codec_id, CodecId::Opus | CodecId::Vorbis)
            && pkt
                .side_data
                .iter()
                .any(|side| matches!(side, wedeo_core::SideData::OggPage { .. }));
        // movenc represents AAC and AC-3 tail padding in elst while stts and
        // mdhd measure whole coded syncframes. Keep incoming raw clock
        // rounding when the packet carries no end-discard information.
        let duration = if matches!(
            track.codec_id,
            CodecId::Aac
                | CodecId::Vorbis
                | CodecId::Ac3
                | CodecId::Opus
                | CodecId::Mp3
                | CodecId::Mp2
                | CodecId::Eac3
        ) && !track.packet_clock_copy && !ogg_copy_duration && (!self.fragmented || self.policy.omit_edits)
            // With a variable Opus window and a real container duration,
            // movenc keeps the reported final BlockDuration on stream-copy.
            && !(self.clipped_copy && track.codec_id == CodecId::Opus && pkt.duration > 0 && pkt.time_base != track_tb)
            && (track.codec_id != CodecId::Vorbis
                || track.edit_list.is_empty()
                || matches!(
                    track.audio_extent,
                    Some(wedeo_core::AudioExtent::OpenEdit | wedeo_core::AudioExtent::Indexed(_))
                )) {
            let sample_tb = Rational::new(1, track.sample_rate as i32);
            let end_trim = pkt
                .side_data
                .iter()
                .filter_map(|side| match side {
                    wedeo_core::SideData::SampleTrim { skip_end, .. } => {
                        Some(rescale_q(i64::from(*skip_end), sample_tb, track_tb))
                    }
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            // libavcodec drops an impossible discard count on a very short
            // Ogg page when it exceeds the entire decoded Vorbis window.
            let end_trim =
                if vorbis_frames.is_some_and(|n| end_trim > rescale_q(n, sample_tb, track_tb)) {
                    0
                } else {
                    end_trim
                };
            if track.codec_id == CodecId::Mp3
                && !flush_packet
                && samples > 0
                && end_trim == samples
                && let Some(previous) = track.last_dts
            {
                // A wholly discarded flush packet can overlap the preceding
                // granule on the encoder clock. The MP4 edit already removes
                // those samples; stts must still describe the coded window.
                dts = dts.max(previous.saturating_add(samples));
            }
            if matches!(track.codec_id, CodecId::Mp2 | CodecId::Mp3 | CodecId::Eac3) && samples > 0
            {
                track.trailing_media_ticks = if end_trim == samples {
                    track.trailing_media_ticks + end_trim
                } else {
                    end_trim
                };
            } else {
                track.trailing_media_ticks = end_trim;
            }
            if vorbis_encoder_clock && end_trim > 0 {
                // movenc uses codecpar.frame_size (the 64-sample libvorbis
                // analysis frame), even when the final synthesis window is longer.
                let wire = rescale_ts(pkt.duration).max(64);
                if end_trim > wire {
                    return Err(Error::invalid_data(
                        "mp4",
                        "Vorbis end discard exceeds packet duration",
                    ));
                }
                wire as u32
            } else if track.trailing_media_ticks > 0 {
                let coded_ticks = if let Some(n) = vorbis_frames {
                    rescale_q(n, sample_tb, track_tb)
                } else if track.codec_id == CodecId::Eac3 {
                    i64::from(duration)
                } else if track.codec_id == CodecId::Opus {
                    i64::from(super::demuxer::gapless::opus_ticks(pkt.data.data())?)
                } else if track.codec_id == CodecId::Ac3 {
                    rescale_q(1536, sample_tb, track_tb)
                } else {
                    samples
                };
                duration.max(coded_ticks as u32)
            } else {
                duration
            }
        } else {
            duration
        };
        if let Some(gap) = track.indexed_gapless
            && !track.packet_trim
            && track.codec_id == CodecId::Mp3
            && gap.coded()
                == track
                    .duration_ts
                    .checked_add(u64::from(track.audio_frame_samples))
            && gap.padding >= track.audio_frame_samples
            && let Ok(expected) = i64::try_from(track.duration_ts)
            && (0..samples).contains(&expected.saturating_sub(dts))
        {
            dts = expected;
        }
        let coded_frame = if track.packet_trim || track.indexed_gapless.is_some() {
            match track.codec_id {
                CodecId::Eac3 => duration,
                CodecId::Opus => super::demuxer::gapless::opus_ticks(pkt.data.data())?,
                CodecId::Vorbis => vorbis_frames.unwrap_or(0) as u32,
                _ => track.audio_frame_samples,
            }
        } else {
            track.audio_frame_samples
        };
        let duration = if track.limited_fragment_aac {
            if !self.policy.omit_edits {
                track.fragment_media_origin.get_or_insert(dts);
                duration.max(track.audio_frame_samples)
            } else {
                // With no edit movenc stores the encoder's actual packet
                // duration, including a short final access unit.
                rescale_ts(pkt.duration).max(0) as u32
            }
        } else if flush_packet {
            0
        } else if track.packet_trim {
            track.packet_duration(pkt, &mut dts, duration, coded_frame)?
        } else {
            duration
        };
        let timed_video = track.media_type == MediaType::Video && input_dts.is_some();
        if mp3_encoder_clock {
            let end = dts.saturating_add(rescale_ts(pkt.duration));
            track.end_pts = Some(track.end_pts.map_or(end, |old| old.max(end)));
            track.edit_end_pts = track.end_pts;
        } else if timed_video
            || track.project_edit
            || vorbis_encoder_clock
            || self.clipped_copy && track.media_type == MediaType::Audio
        {
            let end = dts
                .saturating_add(i64::from(cts_offset))
                .saturating_add(i64::from(duration))
                .saturating_sub(track.trailing_media_ticks);
            track.end_pts = Some(track.end_pts.map_or(end, |old| old.max(end)));
            if !(self.clipped_copy || track.project_edit)
                || !pkt.flags.contains(PacketFlags::DISCARD)
            {
                track.edit_end_pts = track.end_pts;
            }
        }
        if timed_video
            || pcm_frames.is_some()
            || matches!(
                track.codec_id,
                CodecId::Opus
                    | CodecId::Alac
                    | CodecId::Aac
                    | CodecId::Vorbis
                    | CodecId::Mp3
                    | CodecId::Mp2
                    | CodecId::Ac3
                    | CodecId::Eac3
                    | CodecId::Flac
                    | CodecId::AdpcmMs
                    | CodecId::AdpcmImaWav
            )
        {
            if let Some(previous) = track.last_dts {
                let delta = u32::try_from(dts.saturating_sub(previous))
                    .ok()
                    .filter(|&d| d > 0);
                if let Some(delta) = delta {
                    if self.fragmented {
                        if let Some(prev) = self.frag_tracks[track_idx].samples.last_mut()
                            && (!track.packet_trim || prev.duration >= track.audio_frame_samples)
                        {
                            prev.duration = delta;
                        }
                    } else if let Some(prev) = track.sample_durations.last_mut() {
                        track.duration_ts = track.duration_ts - u64::from(*prev) + u64::from(delta);
                        *prev = delta;
                    }
                }
            }
            track.first_dts.get_or_insert(dts);
            track.last_dts = Some(dts);
        }
        if let Some(n) = vorbis_frames
            && track.sample_rate == track.timescale
        {
            track.audio_frame_samples = n as u32;
        }
        if let Some(frames) = pcm_frames {
            track.audio_frame_samples = frames;
        }
        if track.packet_trim || track.indexed_gapless.is_some() {
            track.audio_frame_samples = coded_frame;
        }
        let payload = pkt.data.data();
        let canonical;
        let data = if track.codec_id == CodecId::Ac3 {
            let coded = wedeo_syntax::ac3::Header::parse(payload)?;
            if coded.config.bsid > 8 {
                return Err(Error::unsupported(
                    "mp4/muxer",
                    "half-rate AC-3 is undefined in ISO BMFF",
                ));
            }
            if track.extradata.is_empty() {
                track.extradata = coded.config.dac3().to_vec();
            }
            canonical = coded.canonical(payload)?;
            canonical.as_ref()
        } else {
            payload
        };
        if track.codec_id == CodecId::Flac {
            for side in &pkt.side_data {
                if let wedeo_core::SideData::NewExtradata(info) = side {
                    let final_info = wedeo_syntax::flac::streaminfo(info.data())?;
                    if let Some(dst) = track.extradata.get_mut(4..38) {
                        dst.copy_from_slice(final_info);
                    } else {
                        return Err(Error::invalid_data(
                            "mp4/muxer",
                            "FLAC track is missing STREAMINFO",
                        ));
                    }
                }
            }
        }
        let is_key = pkt.flags.contains(PacketFlags::KEY);

        let cut_dts = dts.saturating_add(presentation_shift);
        let wire_dts = if self.policy.omit_edits {
            cut_dts
        } else {
            dts.checked_add(self.tracks[track_idx].fragment_delay)
                .ok_or_else(|| Error::invalid_data("mp4/muxer", "fragment clock overflow"))?
        };
        let needs_origin = if self.policy.omit_edits {
            !self.policy.separate_origins
        } else {
            self.fragmented && wire_dts < 0
        };
        if needs_origin
            && self.fragment_origin.is_none_or(|(old, tb)| {
                i128::from(wire_dts) * i128::from(tb.den)
                    < i128::from(old) * i128::from(track_tb.den)
            })
        {
            if self.frag_seq != 0 || (self.policy.indexed_first() && !self.initial_index) {
                return Err(Error::invalid_data(
                    "mp4/muxer",
                    "earlier decoder preroll after initial fragment",
                ));
            }
            self.fragment_origin = Some((wire_dts, track_tb));
        }

        if self.fragmented {
            let origin = *self.cut_origin.get_or_insert((cut_dts, track_tb));
            let is_video_key = self.tracks[track_idx].media_type == MediaType::Video && is_key;
            let awaiting_start = self.pending_moov
                && self
                    .tracks
                    .iter()
                    .any(|t| t.packet_trim && t.first_dts.is_none());
            let join_postroll = duration == 0
                && self.tracks[track_idx].packet_trim
                && self.frag_tracks[track_idx].samples.last().is_some_and(|s| {
                    s.duration > 0 && s.duration < self.tracks[track_idx].audio_frame_samples
                });
            let ft = &self.frag_tracks[track_idx];
            let elapsed = if !self.policy.needs_clock() || ft.samples.is_empty() {
                0
            } else {
                rescale_q(
                    cut_dts.saturating_sub(self.tracks[track_idx].cut_start.unwrap_or(cut_dts)),
                    track_tb,
                    wedeo_core::TIME_BASE_Q,
                )
            };
            let waiting_for_tracks = self.pending_moov
                && (self.policy.delayed() || self.initial_index)
                && self.frag_tracks.iter().any(|ft| ft.samples.is_empty());
            if !waiting_for_tracks
                && !(join_postroll && self.policy.automatic())
                && self.policy.cut(
                    elapsed,
                    self.frag_total_bytes,
                    data.len(),
                    is_video_key && !awaiting_start,
                    !ft.samples.is_empty(),
                )
            {
                self.flush_fragment(false)?;
            }

            let duration = self.tracks[track_idx].commit_fragment_duration(dts, duration)?;
            let ft = &mut self.frag_tracks[track_idx];
            if ft.samples.is_empty() {
                // movenc starts a track's first cluster at the common zero
                // when it shifts negative DTS and omits initial edit lists.
                let track = &mut self.tracks[track_idx];
                track.cut_start = Some(
                    if track.cut_start.is_none() && !self.policy.separate_origins {
                        rescale_q(origin.0, origin.1, track_tb)
                    } else {
                        cut_dts
                    },
                );
                ft.base_decode_time = wire_dts;
            }
            ft.samples.push(FragmentSample {
                duration,
                size: data.len() as u32,
                cts_offset,
                is_key,
            });
            if self.tracks[track_idx].packet_trim {
                self.tracks[track_idx].fragment_windows.push(coded_frame);
            }
            ft.payload
                .append(data)
                .map_err(|e| Error::io("mp4/fragment", &e))?;
            self.frag_total_bytes = self
                .frag_total_bytes
                .checked_add(data.len())
                .ok_or_else(|| Error::invalid_data("mp4/muxer", "fragment size overflow"))?;
            self.tracks[track_idx].next_dts = dts + i64::from(duration);
        } else {
            let offset_in_mdat = self.mdat_bytes;
            self.mdat_buf
                .write_all(data)
                .map_err(|e| Error::io("mp4/spool", &e))?;
            self.mdat_bytes = self
                .mdat_bytes
                .checked_add(data.len() as u64)
                .ok_or_else(|| Error::invalid_data("mp4/muxer", "media size overflow"))?;

            let track = &mut self.tracks[track_idx];
            track.sample_count += 1;
            track.sample_sizes.push(data.len() as u32);
            track.chunk_offsets.push(offset_in_mdat);
            track.sample_durations.push(duration);
            track.duration_ts += u64::from(duration);
            track.next_dts = dts + i64::from(duration);
            if is_key {
                track.sync_samples.push(track.sample_count);
            }
            track.cts_offsets.push(cts_offset);
            if cts_offset != 0 {
                track.has_cts = true;
            }
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        for i in 0..self.tracks.len() {
            if let Some(group) = self.tracks[i].ec3_group.take() {
                self.write_media_packet(&group.finish())?;
            }
        }

        if self.fragmented {
            for (track, frag) in self.tracks.iter().zip(&mut self.frag_tracks) {
                track.finish_delayed_audio(frag);
            }
            if self.pending_moov {
                self.start_packet_timed_fragments(true)?;
            }
            for t in &self.tracks {
                if let Some(gap) = t.indexed_gapless
                    && (Some(t.duration_ts) != gap.coded()
                        || (t.packet_trim && t.trailing_media_ticks != i64::from(gap.padding)))
                {
                    return Err(Error::invalid_data(
                        "mp4/gapless",
                        "coded audio extent differs from declaration",
                    ));
                }
            }
            self.flush_fragment(true)?;
            self.sink.flush().map_err(|e| Error::io("mp4/muxer", &e))?;
            return Ok(());
        }

        for track in &mut self.tracks {
            if self.policy.omit_edits
                && let Some(start) = track.first_dts
                && let Some(first) = track.sample_durations.first_mut()
            {
                let lead = self.policy.first_sample_lead(
                    start.saturating_add(track.presentation_shift),
                    Rational::new(1, track.timescale as i32),
                    self.fragment_origin,
                )?;
                *first = first.checked_add(lead).ok_or_else(|| {
                    Error::invalid_data("mp4", "initial sample duration overflow")
                })?;
                track.duration_ts += u64::from(lead);
            }
            if self.ffmpeg_copy_tracks.is_some() && !self.policy.omit_edits {
                track.negative_end = track.end_before_zero(self.movie_timescale);
            }
            track.index_pcm_chunks()?;
            // A zero duration means "all future fragments" in the source.
            // Classic sample tables now supply the exact terminal boundary.
            if matches!(track.audio_extent, Some(wedeo_core::AudioExtent::OpenEdit))
                && let Some(edit) = track.edit_list.last_mut().filter(|e| e.duration == 0)
            {
                let tb = Rational::new(1, track.timescale as i32);
                edit.media_time = edit
                    .media_time
                    .rescale(edit.time_base, tb, Rounding::NearInf);
                edit.time_base = tb;
                edit.duration = (track.duration_ts as i64)
                    .saturating_sub(track.trailing_media_ticks)
                    .saturating_sub(edit.media_time.raw())
                    .max(0);
            }
            if let Some(start) = track.first_dts
                && !self.policy.omit_edits
                && (start != 0
                    || track.project_edit
                    || track.trailing_media_ticks > 0
                    || track.edit_end_pts != track.end_pts
                    || self.clipped_copy && track.has_cts)
                && track.edit_list.is_empty()
            {
                let media_tb = Rational::new(1, track.timescale as i32);
                let movie_tb = Rational::new(1, self.movie_timescale as i32);
                let first_cts = i64::from(track.cts_offsets.first().copied().unwrap_or(0));
                let first_pts = start.saturating_add(first_cts);
                let delay = rescale_q_rnd(first_pts, media_tb, movie_tb, Rounding::Down, false);
                if delay > 0 {
                    track.edit_list.push(EditSegment {
                        media_time: wedeo_core::Timestamp::NONE,
                        duration: delay,
                        time_base: movie_tb,
                        rate: Rational::new(1, 1),
                    });
                }
                let skip = if delay > 0 {
                    first_cts
                } else {
                    start.saturating_neg().max(0)
                };
                // mov_write_edts_tag bases the leading empty edit on the first
                // picture's presentation time. Its media edit retains decoder preroll.
                let presented = if let Some(end) = track.edit_end_pts {
                    end.saturating_sub(first_pts).saturating_add(rescale_q(
                        delay.min(0),
                        movie_tb,
                        media_tb,
                    ))
                } else {
                    (track.duration_ts as i64)
                        .saturating_sub(skip)
                        .saturating_sub(track.trailing_media_ticks)
                };
                track.edit_list.push(EditSegment {
                    media_time: wedeo_core::Timestamp::new(skip),
                    duration: presented.max(0),
                    time_base: media_tb,
                    rate: Rational::new(1, 1),
                });
            }
        }

        let payload_len = self.mdat_bytes;
        let use_largesize = payload_len + 8 > u64::from(u32::MAX);
        let mdat_header_size = if use_largesize { 16u64 } else { 8u64 };

        let moov = self.build_faststart_moov(mdat_header_size);
        self.sink
            .write_all(&moov)
            .map_err(|e| Error::io("mp4/muxer", &e))?;

        if use_largesize {
            let total_size = 16 + payload_len;
            self.sink
                .write_all(&1u32.to_be_bytes())
                .map_err(|e| Error::io("mp4/muxer", &e))?;
            self.sink
                .write_all(b"mdat")
                .map_err(|e| Error::io("mp4/muxer", &e))?;
            self.sink
                .write_all(&total_size.to_be_bytes())
                .map_err(|e| Error::io("mp4/muxer", &e))?;
        } else {
            let total_size = (8 + payload_len) as u32;
            self.sink
                .write_all(&total_size.to_be_bytes())
                .map_err(|e| Error::io("mp4/muxer", &e))?;
            self.sink
                .write_all(b"mdat")
                .map_err(|e| Error::io("mp4/muxer", &e))?;
        }

        self.mdat_buf
            .rewind()
            .map_err(|e| Error::io("mp4/spool", &e))?;
        std::io::copy(&mut self.mdat_buf, &mut self.sink)
            .map_err(|e| Error::io("mp4/muxer", &e))?;
        self.sink.flush().map_err(|e| Error::io("mp4/muxer", &e))?;
        Ok(())
    }
}

fn validate_extradata(codec_id: CodecId, extradata: &[u8]) -> Result<()> {
    match codec_id {
        CodecId::H264 => {
            if extradata.is_empty() {
                return Err(Error::invalid_argument(
                    "mp4/muxer",
                    "H.264 requires avcC extradata",
                ));
            }
            if extradata[0] != 0x01 {
                return Err(Error::invalid_data(
                    "mp4/muxer",
                    "H.264 extradata must be avcC (starting with version byte 0x01)",
                ));
            }
        }
        CodecId::Hevc | CodecId::Av1 | CodecId::Vp9 | CodecId::Aac if extradata.is_empty() => {
            return Err(Error::invalid_argument(
                "mp4/muxer",
                format!("{} requires extradata", codec_id.name()),
            ));
        }
        _ => {}
    }
    Ok(())
}

fn is_supported_codec(codec_id: CodecId) -> bool {
    matches!(
        codec_id,
        CodecId::Mpeg4
            | CodecId::Mjpeg
            | CodecId::Jpeg2000
            | CodecId::H264
            | CodecId::Hevc
            | CodecId::Av1
            | CodecId::Vp9
            | CodecId::Vorbis
            | CodecId::Aac
            | CodecId::Mp3
            | CodecId::Mp2
            | CodecId::Alac
            | CodecId::Opus
            | CodecId::Flac
            | CodecId::Ac3
            | CodecId::Eac3
            | CodecId::PcmS8
            | CodecId::PcmU8
            | CodecId::PcmS16be
            | CodecId::PcmS16le
            | CodecId::PcmS24be
            | CodecId::PcmS24le
            | CodecId::PcmS32be
            | CodecId::PcmS32le
            | CodecId::PcmF32be
            | CodecId::PcmF32le
            | CodecId::PcmF64be
            | CodecId::PcmF64le
    )
}

impl TrackState {
    /// Keep movenc's signed endpoints separate from nonnegative media durations.
    fn end_before_zero(&self, movie_timescale: u32) -> Option<NegativeTrackEnd> {
        if self.media_type != MediaType::Audio
            || !(self.edit_list.is_empty()
                || matches!(self.edit_list.as_slice(), [edit] if edit.media_time.is_known()))
        {
            return None;
        }
        let shift = if self.project_edit {
            0
        } else {
            self.presentation_shift
        };
        let start = self.first_dts?.saturating_add(shift);
        if start >= 0 {
            return None;
        }
        let end = match self.end_pts {
            Some(end) => end,
            None => self
                .last_dts?
                .saturating_add(i64::from(*self.sample_durations.last()?))
                .saturating_sub(self.trailing_media_ticks),
        };
        let edit_end = self.edit_end_pts.unwrap_or(end).saturating_add(shift);
        let end = end.saturating_add(shift);
        if end >= 0 {
            return None;
        }
        let media = Rational::new(1, self.timescale as i32);
        let movie = Rational::new(1, movie_timescale as i32);
        let ticks = |value, rounding| rescale_q_rnd(value, media, movie, rounding, false);
        let span = ticks(edit_end.saturating_sub(start), Rounding::Up);
        Some(NegativeTrackEnd {
            track: ticks(end, Rounding::Up),
            edit: span.saturating_add(ticks(start, Rounding::Down)),
            wide_edit: span >= i64::from(i32::MAX),
        })
    }

    fn index_pcm_chunks(&mut self) -> Result<()> {
        let indexed_geometry = if let Some(width) = self.pcm_frame_bytes {
            Some((width as usize, 1usize))
        } else {
            self.wav_adpcm
                .filter(|_| self.sample_rate <= 65535)
                .map(|b| (b.block_bytes(), b.frames_per_block()))
        };
        if let Some((bytes_per_block, frames_per_block)) = indexed_geometry
            && self.timescale == self.sample_rate
            && !self.has_cts
            && self.sample_count > 0
            && self
                .sample_sizes
                .iter()
                .zip(&self.sample_durations)
                .all(|(&size, &ticks)| {
                    (size as usize).is_multiple_of(bytes_per_block)
                        && (self.pcm_frame_bytes.is_some()
                            || size as usize / bytes_per_block * frames_per_block == ticks as usize)
                })
        {
            // movenc coalesces physically contiguous chunks below 1 MiB.
            // Index those chunks in PCM ticks. VFR stays packet-indexed.
            let mut offsets = Vec::new();
            let mut counts: Vec<u32> = Vec::new();
            let mut bytes = 0u64;
            let mut samples = 0u32;
            for (&pos, &size) in self.chunk_offsets.iter().zip(&self.sample_sizes) {
                let frames = (size as usize / bytes_per_block * frames_per_block) as u32;
                samples = samples.checked_add(frames).ok_or_else(|| {
                    Error::unsupported("mov/pcm", "sample table exceeds 32-bit capacity")
                })?;
                if offsets
                    .last()
                    .is_some_and(|&o| o + bytes == pos && bytes + u64::from(size) < 1 << 20)
                {
                    *counts.last_mut().unwrap() += frames;
                    bytes += u64::from(size);
                } else {
                    offsets.push(pos);
                    counts.push(frames);
                    bytes = u64::from(size);
                }
            }
            self.chunk_offsets = offsets;
            self.pcm_chunk_counts = Some(counts);
        }
        Ok(())
    }
}

pub(crate) fn pcm_bytes(codec: CodecId, channels: u16) -> Option<u32> {
    let width = match codec {
        CodecId::PcmU8 | CodecId::PcmS8 => 1,
        _ => u32::from(atoms::iso_pcm(codec)?.1 / 8),
    };
    (channels != 0).then_some(width * u32::from(channels))
}

fn compute_timescale(desc: &wedeo_core::TrackDescriptor) -> u32 {
    if desc.codec_id == CodecId::Opus {
        return 48000;
    }
    if pcm_bytes(desc.codec_id, 1).is_some()
        && let Some(a) = desc.params.audio()
        && a.sample_rate != 0
    {
        return a.sample_rate;
    }
    if matches!(
        desc.codec_id,
        CodecId::Vorbis
            | CodecId::Alac
            | CodecId::Aac
            | CodecId::Mp3
            | CodecId::Mp2
            | CodecId::Ac3
            | CodecId::Eac3
            | CodecId::Flac
            | CodecId::AdpcmMs
            | CodecId::AdpcmImaWav
    ) && (desc.codec_id == CodecId::Aac || desc.edit_list.is_empty())
        && let Some(audio) = desc.params.audio()
        && audio.sample_rate > 0
    {
        return audio.sample_rate;
    }
    if desc.time_base.is_valid()
        && (desc.time_base.num == 1 || matches!(desc.codec_id, CodecId::Mjpeg | CodecId::Jpeg2000))
        && desc.time_base.den > 0
    {
        return desc.time_base.den as u32;
    }
    match &desc.params {
        StreamParams::Audio(ap) if ap.sample_rate > 0 => ap.sample_rate,
        _ => 90_000,
    }
}

pub struct Mp4MuxerFactory;

impl MuxerFactory for Mp4MuxerFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        static DESC: MuxerDescriptor = MuxerDescriptor {
            name: "mp4",
            long_name: "MP4 / MOV / M4A (ISOBMFF)",
            extensions: &["mp4", "m4a", "m4v"],
            mime_types: &["video/mp4", "audio/mp4"],
            default_video: CodecId::H264,
            default_audio: CodecId::Aac,
        };
        &DESC
    }

    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Mp4Muxer::new(sink)))
    }
}

pub struct MovMuxerFactory;
impl MuxerFactory for MovMuxerFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "mov",
            long_name: "QuickTime movie",
            extensions: &["mov"],
            mime_types: &["video/quicktime"],
            default_video: CodecId::H264,
            default_audio: CodecId::Aac,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        let mut muxer = Mp4Muxer::new(sink);
        muxer.quicktime = true;
        Ok(Box::new(muxer))
    }
}
