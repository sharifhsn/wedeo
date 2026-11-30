use std::fmt;

use bitflags::bitflags;

use crate::audio::{AudioBlock, AudioStreamParams, SampleFormat};
use crate::buffer::{BorderedPlane, Buffer};
use crate::time::{Rational, Timestamp};
use crate::video::{PixelLayout, VideoFrame, VideoStreamParams};

/// High-level media domain of a track or codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaType {
    Video,
    Audio,
    Subtitle,
    Data,
    Attachment,
}

impl fmt::Display for MediaType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Video => f.write_str("video"),
            Self::Audio => f.write_str("audio"),
            Self::Subtitle => f.write_str("subtitle"),
            Self::Data => f.write_str("data"),
            Self::Attachment => f.write_str("attachment"),
        }
    }
}

/// Strongly-typed track identifier within a container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TrackId(pub u32);

/// Codec identifier covering video, audio, and subtitle codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecId {
    None,
    // Video
    Rawvideo,
    Mpeg1video,
    Mpeg2video,
    Mpeg4,
    Mjpeg,
    Jpeg2000,
    Png,
    Apng,
    Webp,
    WebpAnim,
    Gif,
    H264,
    Hevc,
    Vp8,
    Vp9,
    Av1,
    Ffv1,
    Prores,
    // PCM Audio
    PcmS8,
    PcmU8,
    PcmS16le,
    PcmS16be,
    PcmU16le,
    PcmU16be,
    PcmS24le,
    PcmS24be,
    PcmU24le,
    PcmU24be,
    PcmS32le,
    PcmS32be,
    PcmU32le,
    PcmU32be,
    PcmF32le,
    PcmF32be,
    PcmF64le,
    PcmF64be,
    PcmMulaw,
    PcmAlaw,
    // ADPCM & Compressed Audio
    AdpcmImaWav,
    AdpcmImaQt,
    AdpcmMs,
    Mp1,
    Mp2,
    Mp3,
    Aac,
    Ac3,
    Eac3,
    Vorbis,
    Flac,
    Alac,
    WavPack,
    Opus,
    // Subtitles
    SubText,
    SubSrt,
    SubWebvtt,
    SubAss,
    SubMovText,
    SubPgs,
    SubDvd,
    SubDvb,
    PcmVidc,
    PcmDvd,
    DvdNav,
    Msmpeg4v3,
}

impl CodecId {
    /// Native decoded sample representation for linear and companded PCM.
    pub const fn pcm_sample_format(self) -> Option<SampleFormat> {
        match self {
            CodecId::PcmS8 | CodecId::PcmU8 => Some(SampleFormat::U8),
            CodecId::PcmS16le
            | CodecId::PcmS16be
            | CodecId::PcmU16le
            | CodecId::PcmU16be
            | CodecId::PcmAlaw
            | CodecId::PcmMulaw
            | CodecId::PcmVidc => Some(SampleFormat::S16),
            CodecId::PcmS24le
            | CodecId::PcmS24be
            | CodecId::PcmU24le
            | CodecId::PcmU24be
            | CodecId::PcmS32le
            | CodecId::PcmS32be
            | CodecId::PcmU32le
            | CodecId::PcmU32be => Some(SampleFormat::S32),
            CodecId::PcmF32le | CodecId::PcmF32be => Some(SampleFormat::F32),
            CodecId::PcmF64le | CodecId::PcmF64be => Some(SampleFormat::F64),
            _ => None,
        }
    }

    /// Bytes per coded PCM sample per channel, including G.711.
    pub const fn pcm_coded_bytes(self) -> Option<usize> {
        match self {
            CodecId::PcmS8
            | CodecId::PcmU8
            | CodecId::PcmAlaw
            | CodecId::PcmMulaw
            | CodecId::PcmVidc => Some(1),
            CodecId::PcmS16le | CodecId::PcmS16be | CodecId::PcmU16le | CodecId::PcmU16be => {
                Some(2)
            }
            CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmU24le | CodecId::PcmU24be => {
                Some(3)
            }
            CodecId::PcmS32le
            | CodecId::PcmS32be
            | CodecId::PcmU32le
            | CodecId::PcmU32be
            | CodecId::PcmF32le
            | CodecId::PcmF32be => Some(4),
            CodecId::PcmF64le | CodecId::PcmF64be => Some(8),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Rawvideo => "rawvideo",
            Self::Mpeg1video => "mpeg1video",
            Self::Mpeg2video => "mpeg2video",
            Self::Mpeg4 => "mpeg4",
            Self::Msmpeg4v3 => "msmpeg4v3",
            Self::Mjpeg => "mjpeg",
            Self::Jpeg2000 => "jpeg2000",
            Self::Png => "png",
            Self::Webp => "webp",
            Self::WebpAnim => "webp_anim",
            Self::Apng => "apng",
            Self::Gif => "gif",
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Vp8 => "vp8",
            Self::Vp9 => "vp9",
            Self::Av1 => "av1",
            Self::Ffv1 => "ffv1",
            Self::Prores => "prores",
            Self::PcmS8 => "pcm_s8",
            Self::PcmU8 => "pcm_u8",
            Self::PcmS16le => "pcm_s16le",
            Self::PcmS16be => "pcm_s16be",
            Self::PcmU16le => "pcm_u16le",
            Self::PcmU16be => "pcm_u16be",
            Self::PcmS24le => "pcm_s24le",
            Self::PcmS24be => "pcm_s24be",
            Self::PcmU24le => "pcm_u24le",
            Self::PcmU24be => "pcm_u24be",
            Self::PcmS32le => "pcm_s32le",
            Self::PcmS32be => "pcm_s32be",
            Self::PcmU32le => "pcm_u32le",
            Self::PcmU32be => "pcm_u32be",
            Self::PcmF32le => "pcm_f32le",
            Self::PcmF32be => "pcm_f32be",
            Self::PcmF64le => "pcm_f64le",
            Self::PcmF64be => "pcm_f64be",
            Self::PcmVidc => "pcm_vidc",
            Self::PcmDvd => "pcm_dvd",
            Self::DvdNav => "dvd_nav_packet",
            Self::PcmMulaw => "pcm_mulaw",
            Self::PcmAlaw => "pcm_alaw",
            Self::AdpcmImaQt => "adpcm_ima_qt",
            Self::AdpcmImaWav => "adpcm_ima_wav",
            Self::AdpcmMs => "adpcm_ms",
            Self::Mp1 => "mp1",
            Self::Mp2 => "mp2",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
            Self::Eac3 => "eac3",
            Self::Vorbis => "vorbis",
            Self::Flac => "flac",
            Self::Alac => "alac",
            Self::WavPack => "wavpack",
            Self::Opus => "opus",
            Self::SubText => "text",
            Self::SubSrt => "srt",
            Self::SubWebvtt => "webvtt",
            Self::SubAss => "ass",
            Self::SubMovText => "mov_text",
            Self::SubPgs => "hdmv_pgs_subtitle",
            Self::SubDvd => "dvd_subtitle",
            Self::SubDvb => "dvb_subtitle",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let id = match name {
            "none" => Self::None,
            "rawvideo" => Self::Rawvideo,
            "mpeg1video" => Self::Mpeg1video,
            "mpeg2video" => Self::Mpeg2video,
            "mpeg4" => Self::Mpeg4,
            "msmpeg4v3" => Self::Msmpeg4v3,
            "mjpeg" => Self::Mjpeg,
            "jpeg2000" => Self::Jpeg2000,
            "png" => Self::Png,
            "webp" | "libwebp" => Self::Webp,
            "webp_anim" | "libwebp_anim" => Self::WebpAnim,
            "apng" => Self::Apng,
            "gif" => Self::Gif,
            "h264" | "avc" | "libx264" => Self::H264,
            "hevc" | "h265" | "libx265" => Self::Hevc,
            "vp8" | "libvpx" => Self::Vp8,
            "vp9" | "libvpx-vp9" => Self::Vp9,
            "av1" | "libaom-av1" | "librav1e" | "libsvtav1" => Self::Av1,
            "ffv1" => Self::Ffv1,
            "prores" | "prores_ks" => Self::Prores,
            "pcm_s8" => Self::PcmS8,
            "pcm_u8" => Self::PcmU8,
            "pcm_s16le" => Self::PcmS16le,
            "pcm_s16be" => Self::PcmS16be,
            "pcm_u16le" => Self::PcmU16le,
            "pcm_u16be" => Self::PcmU16be,
            "pcm_s24le" => Self::PcmS24le,
            "pcm_s24be" => Self::PcmS24be,
            "pcm_u24le" => Self::PcmU24le,
            "pcm_u24be" => Self::PcmU24be,
            "pcm_s32le" => Self::PcmS32le,
            "pcm_s32be" => Self::PcmS32be,
            "pcm_u32le" => Self::PcmU32le,
            "pcm_u32be" => Self::PcmU32be,
            "pcm_f32le" => Self::PcmF32le,
            "pcm_f32be" => Self::PcmF32be,
            "pcm_f64le" => Self::PcmF64le,
            "pcm_f64be" => Self::PcmF64be,
            "pcm_vidc" => Self::PcmVidc,
            "pcm_dvd" => Self::PcmDvd,
            "dvd_nav_packet" => Self::DvdNav,
            "pcm_mulaw" => Self::PcmMulaw,
            "pcm_alaw" => Self::PcmAlaw,
            "adpcm_ima_qt" => Self::AdpcmImaQt,
            "adpcm_ima_wav" => Self::AdpcmImaWav,
            "adpcm_ms" => Self::AdpcmMs,
            "mp1" => Self::Mp1,
            "mp2" => Self::Mp2,
            "mp3" | "libmp3lame" => Self::Mp3,
            "aac" | "libfdk_aac" => Self::Aac,
            "ac3" => Self::Ac3,
            "eac3" => Self::Eac3,
            "vorbis" | "libvorbis" => Self::Vorbis,
            "flac" => Self::Flac,
            "alac" => Self::Alac,
            "wavpack" => Self::WavPack,
            "opus" | "libopus" => Self::Opus,
            "text" => Self::SubText,
            "srt" | "subrip" => Self::SubSrt,
            "webvtt" => Self::SubWebvtt,
            "ass" | "ssa" => Self::SubAss,
            "mov_text" => Self::SubMovText,
            "pgs" | "hdmv_pgs_subtitle" => Self::SubPgs,
            "dvd_subtitle" => Self::SubDvd,
            "dvb_subtitle" => Self::SubDvb,
            _ => return None,
        };
        Some(id)
    }

    pub const fn media_type(self) -> Option<MediaType> {
        match self {
            Self::None => None,
            Self::DvdNav => Some(MediaType::Data),
            Self::PcmDvd => Some(MediaType::Audio),
            Self::Rawvideo
            | Self::Mpeg1video
            | Self::Mpeg2video
            | Self::Mpeg4
            | Self::Msmpeg4v3
            | Self::Mjpeg
            | Self::Jpeg2000
            | Self::Png
            | Self::Webp
            | Self::WebpAnim
            | Self::Apng
            | Self::Gif
            | Self::H264
            | Self::Hevc
            | Self::Vp8
            | Self::Vp9
            | Self::Av1
            | Self::Ffv1
            | Self::Prores => Some(MediaType::Video),
            Self::PcmS8
            | Self::PcmU8
            | Self::PcmS16le
            | Self::PcmS16be
            | Self::PcmU16le
            | Self::PcmU16be
            | Self::PcmS24le
            | Self::PcmS24be
            | Self::PcmU24le
            | Self::PcmU24be
            | Self::PcmS32le
            | Self::PcmS32be
            | Self::PcmU32le
            | Self::PcmU32be
            | Self::PcmF32le
            | Self::PcmF32be
            | Self::PcmF64le
            | Self::PcmF64be
            | Self::PcmVidc
            | Self::PcmMulaw
            | Self::PcmAlaw
            | Self::AdpcmImaQt
            | Self::AdpcmImaWav
            | Self::AdpcmMs
            | Self::Mp1
            | Self::Mp2
            | Self::Mp3
            | Self::Aac
            | Self::Ac3
            | Self::Eac3
            | Self::Vorbis
            | Self::Flac
            | Self::Alac
            | Self::WavPack
            | Self::Opus => Some(MediaType::Audio),
            Self::SubText
            | Self::SubSrt
            | Self::SubWebvtt
            | Self::SubAss
            | Self::SubMovText
            | Self::SubPgs
            | Self::SubDvd
            | Self::SubDvb => Some(MediaType::Subtitle),
        }
    }
}

/// Ordered key-value metadata (`Vec<(String, String)>` for deterministic iteration)
/// with case-insensitive key lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Metadata {
    entries: Vec<(String, String)>,
}

impl Metadata {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        let value = value.into();
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(&key))
        {
            entry.1 = value;
        } else {
            self.entries.push((key, value));
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }

    pub fn remove(&mut self, key: &str) -> Option<String> {
        self.entries
            .iter()
            .position(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|pos| self.entries.remove(pos).1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// SMPTE ST 2086 mastering display color volume metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasteringDisplayMeta {
    /// Display primaries `[R, G, B]` as `(x, y)` rationals.
    pub display_primaries: [[Rational; 2]; 3],
    /// White point `(x, y)` rationals.
    pub white_point: [Rational; 2],
    pub min_luminance: Rational,
    pub max_luminance: Rational,
}

/// ReplayGain loudness metadata (gains in 1/100,000 dB, peaks in 1/100,000 scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReplayGain {
    pub track_gain: i32,
    pub track_peak: u32,
    pub album_gain: i32,
    pub album_peak: u32,
}

/// Strictly typed side data attached to packets and decoded media units.
#[derive(Debug, Clone)]
pub enum SideData {
    /// Active elementary picture cadence and bytes of the next access unit
    /// needed to delimit this one. None for lookahead means delimited by EOF.
    ElementaryPictureTiming {
        rate: Option<Rational>,
        lookahead: Option<u8>,
    },
    /// Updated codec initialization data accompanying an encoded packet.
    NewExtradata(Buffer),
    /// Original ADTS transport frame for lossless packet copy. The coded AAC
    /// payload is also available separately in Packet::data.
    OriginalAdtsFrame(Buffer),
    /// Original animated WebP control chunks and the ancillary chunks after this ANMF.
    WebpRiffLayout {
        prefix: Buffer,
        following: Buffer,
    },
    /// Raw data blocks declared by the AAC transport or emitted by the encoder.
    AacRawBlocks(u8),
    /// PES stream id for an access unit carried in MPEG-TS.
    MpegTsStreamId(u8),
    /// Original three- or four-byte start codes for AVC NALs converted to length prefixes.
    AvcStartCodes(Vec<u8>),
    /// Physical LOAS packet for exact stream copy and packet inspection.
    OriginalLoasFrame {
        wire: Buffer,
        /// Includes any SBR/PS extension confirmed from the original AAC access units.
        decoder_asc: std::sync::Arc<[u8]>,
    },
    /// Original Ogg page boundary and its final decoded-sample position.
    OggPage {
        end_granule: Option<u64>,
    },
    /// A subsequent Ogg logical link, with its own decoder configuration and
    /// metadata. Packet timestamps include the link’s presentation origin.
    OggLink {
        header: std::sync::Arc<ContainerHeader>,
        origin: i64,
    },
    DisplayMatrix([i32; 9]),
    MasteringDisplay(MasteringDisplayMeta),
    ContentLightLevel {
        max_cll: u32,
        max_fall: u32,
    },
    Hdr10Plus(Buffer),
    DolbyVisionRpu(Buffer),
    IccProfile(Buffer),
    SampleTrim {
        skip_start: u32,
        skip_end: u32,
    },
    ReplayGain(ReplayGain),
    ClosedCaptionsA53(Buffer),
}

bitflags! {
    /// Compressed packet flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct PacketFlags: u32 {
        const KEY        = 1 << 0;
        const CORRUPT    = 1 << 1;
        const DISCARD    = 1 << 2;
        const DISPOSABLE = 1 << 3;
    }
}

/// Self-describing compressed packet with explicit `time_base` and VFR timestamps.
#[derive(Debug, Clone)]
pub struct Packet {
    pub data: Buffer,
    pub track_id: TrackId,
    pub pts: Timestamp,
    pub dts: Timestamp,
    pub duration: i64,
    pub time_base: Rational,
    pub pos: Option<u64>,
    pub flags: PacketFlags,
    pub side_data: Vec<SideData>,
}

impl Packet {
    pub fn new(data: Buffer, track_id: TrackId, time_base: Rational) -> Self {
        Self {
            data,
            track_id,
            pts: Timestamp::NONE,
            dts: Timestamp::NONE,
            duration: 0,
            time_base,
            pos: None,
            flags: PacketFlags::empty(),
            side_data: Vec::new(),
        }
    }

    pub fn from_slice(data: &[u8]) -> Self {
        Self::new(Buffer::from_slice(data), TrackId(0), Rational::new(0, 1))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Subtitle encoding format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubtitleFormat {
    PlainText,
    Srt,
    WebVtt,
    Ass,
    MovText,
    Pgs,
    Dvd,
    Dvb,
}

/// Positioned alpha/RGBA plane for bitmap subtitles (`PGS`/`DVD`) and overlays.
#[derive(Debug, Clone)]
pub struct PositionedPlane {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub layout: PixelLayout,
    pub plane: BorderedPlane,
}

/// Decoded subtitle event payload.
#[derive(Debug, Clone)]
pub enum SubtitlePayload {
    Text(String),
    Ass(String),
    WebVtt(String),
    Bitmap(Vec<PositionedPlane>),
}

/// Timed subtitle event.
#[derive(Debug, Clone)]
pub struct SubtitleEvent {
    pub pts: Timestamp,
    pub duration: i64,
    pub time_base: Rational,
    pub payload: SubtitlePayload,
}

/// Subtitle track parameters.
#[derive(Debug, Clone)]
pub struct SubtitleStreamParams {
    pub format: SubtitleFormat,
    pub canvas_width: u32,
    pub canvas_height: u32,
    /// Optional ASS/SSA `[Script Info]` + `[V4+ Styles]` header.
    pub header_script: Vec<u8>,
}

/// Timed non-AV side stream payload (SCTE-35, KLV, telemetry, AI metadata).
#[derive(Debug, Clone)]
pub struct TimedData {
    pub schema_tag: String,
    pub payload: Buffer,
    pub pts: Timestamp,
    pub duration: i64,
    pub time_base: Rational,
}

/// Timed data track parameters.
#[derive(Debug, Clone)]
pub struct DataStreamParams {
    pub schema_tag: String,
    pub extradata: Vec<u8>,
}

/// Strictly typed per-track parameters (replaces flat union-like `CodecParameters`).
#[derive(Debug, Clone)]
pub enum StreamParams {
    Video(VideoStreamParams),
    Audio(AudioStreamParams),
    Subtitle(SubtitleStreamParams),
    Data(DataStreamParams),
}

impl StreamParams {
    pub fn media_type(&self) -> MediaType {
        match self {
            Self::Video(_) => MediaType::Video,
            Self::Audio(_) => MediaType::Audio,
            Self::Subtitle(_) => MediaType::Subtitle,
            Self::Data(_) => MediaType::Data,
        }
    }

    pub fn video(&self) -> Option<&VideoStreamParams> {
        match self {
            Self::Video(v) => Some(v),
            _ => None,
        }
    }

    pub fn audio(&self) -> Option<&AudioStreamParams> {
        match self {
            Self::Audio(a) => Some(a),
            _ => None,
        }
    }
}

/// Unified decoded media unit flowing through decoders, encoders, and graphs.
#[derive(Debug, Clone)]
pub enum MediaUnit {
    Video(VideoFrame),
    Audio(AudioBlock),
    Subtitle(SubtitleEvent),
    TimedData(TimedData),
}

impl MediaUnit {
    pub fn pts(&self) -> Timestamp {
        match self {
            Self::Video(v) => v.pts,
            Self::Audio(a) => a.pts,
            Self::Subtitle(s) => s.pts,
            Self::TimedData(d) => d.pts,
        }
    }

    pub fn duration(&self) -> i64 {
        match self {
            Self::Video(v) => v.duration,
            Self::Audio(a) => a.duration,
            Self::Subtitle(s) => s.duration,
            Self::TimedData(d) => d.duration,
        }
    }

    pub fn time_base(&self) -> Rational {
        match self {
            Self::Video(v) => v.time_base,
            Self::Audio(a) => a.time_base,
            Self::Subtitle(s) => s.time_base,
            Self::TimedData(d) => d.time_base,
        }
    }

    pub fn as_video(&self) -> Option<&VideoFrame> {
        match self {
            Self::Video(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_audio(&self) -> Option<&AudioBlock> {
        match self {
            Self::Audio(a) => Some(a),
            _ => None,
        }
    }

    pub fn into_video(self) -> Option<VideoFrame> {
        match self {
            Self::Video(v) => Some(v),
            _ => None,
        }
    }

    pub fn into_audio(self) -> Option<AudioBlock> {
        match self {
            Self::Audio(a) => Some(a),
            _ => None,
        }
    }
}

/// Container edit-list segment (`MP4 elst`) mapping coded track time to presentation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditSegment {
    /// Start time in coded track media coordinates (`Timestamp::NONE` for empty dwell).
    pub media_time: Timestamp,
    pub duration: i64,
    pub time_base: Rational,
    pub rate: Rational,
}

impl EditSegment {
    /// For a normal-rate media edit, return the leading decoded samples before
    /// its in-point and the timestamp of the first presented sample in this block.
    /// A block starting beyond the edit has no presentation timestamp.
    /// Both the preceding empty-edit delay and media_time use this edit's clock.
    pub fn audio_preroll(
        &self,
        delay: i64,
        pts: i64,
        tb: Rational,
        sample_rate: u32,
    ) -> Option<(i64, Timestamp)> {
        use crate::time::rescale_q;
        let offset = pts.saturating_sub(rescale_q(self.media_time.raw(), self.time_base, tb));
        if self.duration > 0 && offset >= rescale_q(self.duration, self.time_base, tb) {
            return None;
        }
        let skip = rescale_q(
            offset.saturating_neg().max(0),
            tb,
            Rational::new(1, sample_rate as i32),
        );
        // A positive preroll outside the rescaler's signed range covers this entire block.
        if skip < 0 {
            return None;
        }
        Some((
            skip,
            Timestamp::new(
                offset
                    .max(0)
                    .saturating_add(rescale_q(delay, self.time_base, tb)),
            ),
        ))
    }
}

/// Container chapter entry.
#[derive(Debug, Clone)]
pub struct Chapter {
    pub id: i64,
    pub start: Timestamp,
    pub end: Timestamp,
    pub time_base: Rational,
    pub metadata: Metadata,
}

/// Container attachment (fonts, cover art, thumbnails).
#[derive(Debug, Clone)]
pub struct Attachment {
    pub name: String,
    pub mime_type: String,
    pub data: Buffer,
}

bitflags! {
    /// Track disposition flags preserved across `--preserve-all` pipelines.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct TrackDisposition: u32 {
        const DEFAULT          = 1 << 0;
        const FORCED           = 1 << 1;
        const HEARING_IMPAIRED = 1 << 2;
        const VISUAL_IMPAIRED  = 1 << 3;
        const COMMENTARY       = 1 << 4;
        const ATTACHED_PIC     = 1 << 5;
        const DUB              = 1 << 6;
        const ORIGINAL         = 1 << 7;
        const CAPTIONS         = 1 << 8;
        const DESCRIPTIONS     = 1 << 9;
    }
}

/// Gapless counts for a complete contiguous audio copy, taken from its sample
/// index or an explicit gapless declaration consistent with the media duration.
/// Clear this when clipping, filtering, or encoding the indexed packets.
#[derive(Debug, Clone, Copy)]
pub struct AudioGapless {
    pub priming: u32,
    pub padding: u32,
    pub presentation: u64,
}
pub type AacGapless = AudioGapless;

/// Provenance of a track’s audio presentation extent.
#[derive(Debug, Clone, Copy)]
pub enum AudioExtent {
    Pcm(u64),
    Encoded(AudioGapless),
    /// A stored, single-soundtrack gapless declaration.
    Indexed(AudioGapless),
    /// Complete media duration, in track ticks, of an indexed delayed audio
    /// copy. Its movie edit and its media clock are independent.
    StoredMedia(i64),
    /// A fragmented track has an open edit whose duration is finalized at EOS.
    OpenEdit,
}

impl AudioGapless {
    /// Extent of fixed coded windows for an encoder with a known input count.
    /// The muxer verifies this prediction against the emitted packets at EOS.
    pub fn for_encode(input: u64, frame: u32, priming: u32, drain: u32) -> Option<Self> {
        if input == 0 || frame == 0 {
            return None;
        }
        let coded = input
            .checked_add(u64::from(drain))?
            .checked_next_multiple_of(u64::from(frame))?;
        let after_priming = coded.checked_sub(u64::from(priming))?;
        let presentation = input.min(after_priming);
        Some(Self {
            priming,
            presentation,
            padding: u32::try_from(after_priming - presentation).ok()?,
        })
    }

    pub fn coded(self) -> Option<u64> {
        self.presentation
            .checked_add(u64::from(self.priming))?
            .checked_add(u64::from(self.padding))
    }
}

/// Complete description of one logical track within a container.
#[derive(Debug, Clone)]
pub struct TrackDescriptor {
    pub id: TrackId,
    /// Identifier in the source container, independent of the routing index.
    pub container_id: Option<u32>,
    pub codec_id: CodecId,
    pub codec_tag: u32,
    pub time_base: Rational,
    /// First presentation timestamp in the track time base, when known.
    pub start_time: Timestamp,
    /// Complete interleaved sample frames in the first PCM packet, when known.
    pub first_pcm_packet_samples: Option<u32>,
    /// Available packet data seen during discovery or established by input extent.
    /// None means the demuxer has no evidence yet, as with an open PCM pipe.
    pub packet_presence: Option<bool>,
    pub indexed_aac_gapless: Option<AacGapless>,
    pub indexed_mpeg_audio_gapless: Option<AudioGapless>,
    pub audio_extent: Option<AudioExtent>,
    pub duration: i64,
    pub nb_frames: Option<u64>,
    pub language: Option<String>,
    pub disposition: TrackDisposition,
    pub params: StreamParams,
    pub edit_list: Vec<EditSegment>,
    pub metadata: Metadata,
}

impl TrackDescriptor {
    pub fn indexed_gapless(&self) -> Option<AudioGapless> {
        match self.codec_id {
            CodecId::Aac => self.indexed_aac_gapless,
            CodecId::Mp2 | CodecId::Mp3 => self.indexed_mpeg_audio_gapless,
            _ => match self.audio_extent {
                Some(AudioExtent::Indexed(g)) => Some(g),
                _ => None,
            },
        }
    }
    pub fn set_indexed_gapless(&mut self, value: Option<AudioGapless>) {
        match self.codec_id {
            CodecId::Aac => self.indexed_aac_gapless = value,
            CodecId::Mp2 | CodecId::Mp3 => self.indexed_mpeg_audio_gapless = value,
            _ if value.is_some() || matches!(self.audio_extent, Some(AudioExtent::Indexed(_))) => {
                self.audio_extent = value.map(AudioExtent::Indexed)
            }
            _ => {}
        }
    }

    /// Record packet geometry independently of a codec's fixed frame size.
    pub fn observe_first_pcm_packet(&mut self, bytes: u64) {
        if let Some(width) = self.codec_id.pcm_coded_bytes()
            && let Some(a) = self.params.audio()
        {
            let stride = width as u64 * u64::from(a.channel_layout.nb_channels);
            if stride != 0 && bytes.is_multiple_of(stride) && bytes != 0 {
                self.first_pcm_packet_samples = u32::try_from(bytes / stride).ok();
            }
        }
    }

    /// One normal-rate media segment preceded by optional empty edits.
    /// Return presentation delay and the segment, all in track time-base ticks.
    pub fn single_media_edit(&self) -> Option<(i64, EditSegment)> {
        let (media, prefix) = self.edit_list.split_last()?;
        if media.rate != Rational::new(1, 1)
            || media.media_time.is_none()
            || !media.time_base.is_valid()
            || !self.time_base.is_valid()
        {
            return None;
        }
        let delay = prefix.iter().try_fold(0i64, |delay, empty| {
            if !empty.media_time.is_none() || empty.duration < 0 || !empty.time_base.is_valid() {
                return None;
            }
            delay.checked_add(crate::time::rescale_q(
                empty.duration,
                empty.time_base,
                self.time_base,
            ))
        })?;
        Some((
            delay,
            EditSegment {
                media_time: media.media_time.rescale(
                    media.time_base,
                    self.time_base,
                    crate::time::Rounding::NearInf,
                ),
                duration: crate::time::rescale_q(media.duration, media.time_base, self.time_base),
                time_base: self.time_base,
                rate: media.rate,
            },
        ))
    }

    pub fn new(id: TrackId, codec_id: CodecId, time_base: Rational, params: StreamParams) -> Self {
        Self {
            id,
            container_id: None,
            codec_id,
            codec_tag: 0,
            time_base,
            duration: 0,
            start_time: Timestamp::NONE,
            first_pcm_packet_samples: None,
            packet_presence: None,
            indexed_aac_gapless: None,
            indexed_mpeg_audio_gapless: None,
            audio_extent: None,
            nb_frames: None,
            language: None,
            disposition: TrackDisposition::empty(),
            params,
            edit_list: Vec::new(),
            metadata: Metadata::new(),
        }
    }
}

/// Coded tile tracks, in row-major order, for one displayed HEIF image component.
#[derive(Debug, Clone)]
pub struct ImageGrid {
    pub title: Option<String>,
    pub item_id: u32,
    pub tiled: bool,
    pub width: u32,
    pub height: u32,
    pub columns: usize,
    pub tiles: Vec<TrackId>,
}

#[derive(Debug, Clone)]
pub struct ImagePresentation {
    pub alpha_crop: crate::video::CropRect,
    pub alpha_matrix: Option<[i32; 9]>,
    pub crop: crate::video::CropRect,
    pub display_matrix: Option<[i32; 9]>,
    pub sar: Rational,
    pub color: ImageGrid,
    pub alpha: Option<ImageGrid>,
}

/// Top-level container metadata, tracks, chapters, and attachments.
#[derive(Debug, Clone)]
pub struct ContainerHeader {
    /// Primary coded still image when the file contains multiple items.
    pub primary_image: Option<TrackId>,
    pub image_presentation: Option<ImagePresentation>,
    pub image_grids: Vec<ImageGrid>,
    pub format_name: &'static str,
    pub tracks: Vec<TrackDescriptor>,
    pub chapters: Vec<Chapter>,
    pub attachments: Vec<Attachment>,
    pub duration: Option<i64>,
    pub start_time: Timestamp,
    pub time_base: Rational,
    pub metadata: Metadata,
}

impl ContainerHeader {
    /// Reference track for an unqualified packet seek, following FFmpeg's
    /// preference for ordinary video over audio and attached pictures.
    pub fn seek_reference_track(&self) -> Option<usize> {
        self.tracks
            .iter()
            .enumerate()
            .max_by_key(|(i, t)| {
                let score = if t.disposition.contains(TrackDisposition::ATTACHED_PIC) {
                    0
                } else if let Some(v) = t.params.video() {
                    25 + 50 * u8::from(v.width > 0 && v.height > 0)
                } else if let Some(a) = t.params.audio() {
                    50 * u8::from(a.sample_rate > 0)
                } else {
                    0
                };
                (score, std::cmp::Reverse(*i))
            })
            .map(|(i, _)| i)
    }

    pub fn new(format_name: &'static str) -> Self {
        Self {
            format_name,
            primary_image: None,
            image_presentation: None,
            image_grids: Vec::new(),
            tracks: Vec::new(),
            chapters: Vec::new(),
            attachments: Vec::new(),
            duration: None,
            start_time: Timestamp::NONE,
            time_base: crate::time::TIME_BASE_Q,
            metadata: Metadata::new(),
        }
    }

    /// Earliest observed audio/video presentation origin on the container clock.
    pub fn update_start_from_tracks(&mut self) {
        self.start_time = Timestamp::from_option(
            self.tracks
                .iter()
                .filter(|t| matches!(t.params, StreamParams::Audio(_) | StreamParams::Video(_)))
                .filter_map(|t| {
                    t.start_time
                        .rescale(t.time_base, self.time_base, crate::time::Rounding::NearInf)
                        .get()
                })
                .min(),
        );
    }

    pub fn track(&self, id: TrackId) -> Option<&TrackDescriptor> {
        self.tracks.iter().find(|t| t.id == id)
    }
}

/// Explicit seek request for `Demuxer::seek`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeekTarget {
    pub track: Option<TrackId>,
    pub timestamp: Timestamp,
    pub time_base: Rational,
    /// When `true`, seek to the closest keyframe at or before `timestamp`.
    pub backward: bool,
}
