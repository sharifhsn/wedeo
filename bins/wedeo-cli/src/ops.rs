//! Typed operations backing all `wedeo` frontends (`CLI`, `wedeo ffmpeg`, `wedeo mcp`):
//!
//! 1. `InspectReq` -> `InspectReport`
//! 2. `ExplainReq` -> `ExecutionPlan`
//! 3. `TranscodeReq` -> `RunReport`
//! 4. `CutReq` -> `RunReport`
//! 5. `MuxReq` -> `RunReport`

use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use wedeo::audio_ops::AudioContract;
use wedeo::core::{
    BufByteSource, DemuxPurpose, Rounding, StreamHealth as CoreStreamHealth, TrackDisposition,
    rescale_q, rescale_q_rnd,
};
use wedeo::formats::mkv::{EbmlElement, parse_ebml_tree};
use wedeo::formats::mp4::boxes::{Mp4BoxNode, inspect_boxes, matrix_rotation_degrees};
use wedeo::graph::{
    CompileOpts, CompiledGraph, ExecutionPlan, GraphBuilder, GraphItem, GraphNode, NodeId,
    PacketContract, PacketFraming, PortContract, TrimFilter,
};
use wedeo::syntax::{BitstreamUnit, PacketInspection, h264, hevc, inspect_packet};
use wedeo::video_ops::VideoContract;
use wedeo::{
    AudioStreamParams, BufferPool, ByteSink, ByteSource, ChannelLayout, CodecContext, CodecId,
    ContainerHeader, Decoder, Demuxer, EncodeHint, Encoder, Error, ErrorPolicy, FileSink,
    FileSource, HealthEvent, MediaType, MediaUnit, MemorySink, Packet, PacketFlags, PassMode,
    PixelLayout, Rational, RecvStatus, Registry, Result, SampleFormat, SendStatus, StreamHealth,
    StreamParams, Timestamp, TrackDescriptor, TrackId, VideoStreamParams,
};

use crate::decoded_proof::TrackProof;
use crate::json::JsonValue;

// ============================================================================
// Shared Helpers (Demuxing, Probing, Format/Codec Resolution)
// ============================================================================

pub fn open_demuxer_path(
    reg: &Registry,
    path: &str,
    policy: ErrorPolicy,
) -> Result<Box<dyn Demuxer>> {
    open_demuxer_path_for(
        reg,
        path,
        policy,
        DemuxPurpose::Playback,
        Default::default(),
    )
}

pub(crate) fn open_demuxer_path_for(
    reg: &Registry,
    path: &str,
    policy: ErrorPolicy,
    purpose: DemuxPurpose,
    options: wedeo::core::DemuxOptions,
) -> Result<Box<dyn Demuxer>> {
    let ext = Path::new(path).extension().and_then(|e| e.to_str());
    if let Some(sub) = try_open_text_subtitle_demuxer(path, ext)? {
        options.check_non_movie_options()?;
        return Ok(sub);
    }
    wedeo::open_demuxer_with_options(
        reg,
        Box::new(FileSource::open(path)?),
        ext,
        policy,
        purpose,
        options,
    )
}

/// Lightweight in-memory WebVTT / SubRip (`.vtt` / `.srt`) demuxer so
/// `yt-dlp --write-sub --embed-subs` and `wedeo mux` embed real subtitle tracks in MKV/WebM.
struct TextSubtitleDemuxer {
    header: ContainerHeader,
    packets: VecDeque<Packet>,
    health: StreamHealth,
}

impl Demuxer for TextSubtitleDemuxer {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        match self.packets.pop_front() {
            Some(p) => Ok(RecvStatus::Ready(p)),
            None => Ok(RecvStatus::Eof),
        }
    }
    fn seek(&mut self, _target: wedeo::core::SeekTarget) -> Result<()> {
        Ok(())
    }
}

fn parse_sub_ts_ms(tok: &str) -> Option<i64> {
    let clean = tok.trim().replace(',', ".");
    let parts: Vec<&str> = clean.split(':').collect();
    let (h, m, s_str) = match parts.as_slice() {
        [m, s] => (0i64, m.parse::<i64>().ok()?, *s),
        [h, m, s] => (h.parse::<i64>().ok()?, m.parse::<i64>().ok()?, *s),
        _ => return None,
    };
    let (sec, ms) = match s_str.split_once('.') {
        Some((s, frac)) => {
            let mut frac_ms = frac.chars().take(3).collect::<String>();
            while frac_ms.len() < 3 {
                frac_ms.push('0');
            }
            (s.parse::<i64>().ok()?, frac_ms.parse::<i64>().ok()?)
        }
        None => (s_str.parse::<i64>().ok()?, 0),
    };
    Some(((h * 60 + m) * 60 + sec) * 1000 + ms)
}

pub(crate) fn try_open_text_subtitle_demuxer(
    path: &str,
    ext: Option<&str>,
) -> Result<Option<Box<dyn Demuxer>>> {
    let is_vtt = ext.is_some_and(|e| e.eq_ignore_ascii_case("vtt"));
    let is_srt = ext.is_some_and(|e| e.eq_ignore_ascii_case("srt"));
    if !is_vtt && !is_srt {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).map_err(|e| Error::io("wedeo-cli/subtitle", &e))?;
    let tb = Rational::new(1, 1000);
    let mut packets = VecDeque::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0usize;
    let mut max_end = 0i64;

    while idx < lines.len() {
        let line = lines[idx].trim();
        if let Some((lhs, rhs)) = line.split_once("-->") {
            let start = parse_sub_ts_ms(lhs);
            let end_tok = rhs.split_whitespace().next().unwrap_or("");
            let end = parse_sub_ts_ms(end_tok);
            idx += 1;
            let mut body = Vec::new();
            while idx < lines.len() && !lines[idx].trim().is_empty() {
                body.push(lines[idx]);
                idx += 1;
            }
            if let (Some(s), Some(e)) = (start, end)
                && !body.is_empty()
            {
                let payload = body.join("\n");
                let mut pkt = Packet::new(
                    wedeo::core::Buffer::from_slice(payload.as_bytes()),
                    TrackId(0),
                    tb,
                );
                pkt.pts = Timestamp::new(s);
                pkt.dts = Timestamp::new(s);
                pkt.duration = (e - s).max(1);
                pkt.flags = PacketFlags::KEY;
                max_end = max_end.max(e);
                packets.push_back(pkt);
            }
        } else {
            idx += 1;
        }
    }

    let (fmt_name, codec_id, sub_fmt) = if is_vtt {
        (
            "webvtt",
            CodecId::SubWebvtt,
            wedeo::core::SubtitleFormat::WebVtt,
        )
    } else {
        ("srt", CodecId::SubSrt, wedeo::core::SubtitleFormat::Srt)
    };
    let mut header = ContainerHeader::new(fmt_name);
    header.time_base = tb;
    if max_end > 0 {
        header.duration = Some(max_end);
    }
    let sp = wedeo::core::SubtitleStreamParams {
        format: sub_fmt,
        canvas_width: 0,
        canvas_height: 0,
        header_script: Vec::new(),
    };
    let mut tr = TrackDescriptor::new(TrackId(0), codec_id, tb, StreamParams::Subtitle(sp));
    // Infer ISO-639 language hint from yt-dlp filename convention (`video.en.vtt` -> `eng`).
    let stem = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if let Some((_, lang)) = stem.rsplit_once('.')
        && (2..=3).contains(&lang.len())
        && lang.chars().all(|c| c.is_ascii_alphabetic())
    {
        tr.language = Some(match lang.to_ascii_lowercase().as_str() {
            "en" => "eng".to_string(),
            "es" => "spa".to_string(),
            "fr" => "fra".to_string(),
            "de" => "deu".to_string(),
            "ja" => "jpn".to_string(),
            other => other.to_string(),
        });
    }
    header.tracks.push(tr);
    Ok(Some(Box::new(TextSubtitleDemuxer {
        header,
        packets,
        health: StreamHealth::new(),
    })))
}

pub fn resolve_muxer_name(
    reg: &Registry,
    output_path: &str,
    explicit_format: Option<&str>,
) -> Result<String> {
    if let Some(fmt) = explicit_format {
        let factory = reg.find_muxer_by_name(fmt).ok_or_else(|| {
            Error::not_found("wedeo-cli/muxer", format!("unknown output format '{fmt}'"))
        })?;
        return Ok(factory.descriptor().name.to_string());
    }
    let ext = Path::new(output_path)
        .extension()
        .and_then(|e| e.to_str())
        .ok_or_else(|| {
            Error::invalid_argument(
                "wedeo-cli/muxer",
                format!("cannot infer output format from '{output_path}'; pass --format / -f"),
            )
        })?;
    let factory = reg.find_muxer_by_ext(ext).ok_or_else(|| {
        Error::not_found(
            "wedeo-cli/muxer",
            format!("no muxer registered for extension '.{ext}'"),
        )
    })?;
    Ok(factory.descriptor().name.to_string())
}

pub fn parse_pixel_layout(name: &str) -> Option<PixelLayout> {
    match name.to_ascii_lowercase().as_str() {
        "yuv420p" => Some(PixelLayout::YUV420P),
        "yuv420p10le" => Some(PixelLayout::YUV420P10LE),
        "yuv420p10be" => Some(PixelLayout::YUV420P10BE),
        "yuv420p12le" => Some(PixelLayout::YUV420P12LE),
        "yuv420p16le" => Some(PixelLayout::YUV420P16LE),
        "yuv440p" => Some(PixelLayout::YUV440P),
        "yuv422p" => Some(PixelLayout::YUV422P),
        "yuv440p10le" => Some(PixelLayout::YUV440P10LE),
        "yuv422p10le" => Some(PixelLayout::YUV422P10LE),
        "yuv440p12le" => Some(PixelLayout::YUV440P12LE),
        "yuv422p12le" => Some(PixelLayout::YUV422P12LE),
        "yuv444p" => Some(PixelLayout::YUV444P),
        "yuv444p10le" => Some(PixelLayout::YUV444P10LE),
        "yuv444p12le" => Some(PixelLayout::YUV444P12LE),
        "nv12" => Some(PixelLayout::NV12),
        "nv21" => Some(PixelLayout::NV21),
        "p010le" | "p010" => Some(PixelLayout::P010),
        "rgb48le" => Some(PixelLayout::RGB48LE),
        "rgba64le" => Some(PixelLayout::RGBA64LE),
        "ya8" => Some(PixelLayout::YA8),
        "ya16le" => Some(PixelLayout::YA16LE),
        "xyz12le" => Some(PixelLayout::XYZ12LE),
        "rgb24" => Some(PixelLayout::RGB24),
        "bgr24" => Some(PixelLayout::BGR24),
        "rgba" | "rgba8" => Some(PixelLayout::RGBA8),
        "bgra" | "bgra8" => Some(PixelLayout::BGRA8),
        "argb" | "argb8" => Some(PixelLayout::ARGB8),
        "abgr" | "abgr8" => Some(PixelLayout::ABGR8),
        "gbrp" => Some(PixelLayout::GBRP),
        "gbrp10le" => Some(PixelLayout::GBRP10LE),
        "gray" | "gray8" => Some(PixelLayout::GRAY8),
        "gray10le" => Some(PixelLayout::GRAY10LE),
        "gray12le" => Some(PixelLayout::GRAY12LE),
        "gray16le" => Some(PixelLayout::GRAY16LE),
        "yuyv422" => Some(PixelLayout::YUYV422),
        "uyvy422" => Some(PixelLayout::UYVY422),
        "yuv422p16le" => Some(PixelLayout::YUV422P16LE),
        "yuv444p16le" => Some(PixelLayout::YUV444P16LE),
        "yuva420p" => Some(PixelLayout::YUVA420P),
        "yuva420p10le" => Some(PixelLayout::YUVA420P10LE),
        "yuva420p12le" => Some(PixelLayout::YUVA420P12LE),
        "yuva420p16le" => Some(PixelLayout::YUVA420P16LE),
        "yuva422p" => Some(PixelLayout::YUVA422P),
        "yuva422p10le" => Some(PixelLayout::YUVA422P10LE),
        "yuva422p12le" => Some(PixelLayout::YUVA422P12LE),
        "yuva422p16le" => Some(PixelLayout::YUVA422P16LE),
        "yuva444p" => Some(PixelLayout::YUVA444P),
        "yuva444p10le" => Some(PixelLayout::YUVA444P10LE),
        "yuva444p12le" => Some(PixelLayout::YUVA444P12LE),
        "yuva444p16le" => Some(PixelLayout::YUVA444P16LE),
        "gbrp12le" => Some(PixelLayout::GBRP12LE),
        "gbrp16le" => Some(PixelLayout::GBRP16LE),
        "gbrap" => Some(PixelLayout::GBRAP),
        "gbrap10le" => Some(PixelLayout::GBRAP10LE),
        "gbrap12le" => Some(PixelLayout::GBRAP12LE),
        "gbrap16le" => Some(PixelLayout::GBRAP16LE),
        _ => None,
    }
}

pub fn parse_size(s: &str) -> Result<(u32, u32)> {
    let parts: Vec<&str> = s.split(['x', 'X']).collect();
    if parts.len() != 2 {
        return Err(Error::invalid_argument(
            "wedeo-cli",
            format!("invalid size '{s}', expected WxH (e.g. 1280x720)"),
        ));
    }
    let w: u32 = parts[0]
        .parse()
        .map_err(|_| Error::invalid_argument("wedeo-cli", format!("invalid width in '{s}'")))?;
    let h: u32 = parts[1]
        .parse()
        .map_err(|_| Error::invalid_argument("wedeo-cli", format!("invalid height in '{s}'")))?;
    if w == 0 || h == 0 {
        return Err(Error::invalid_argument(
            "wedeo-cli",
            "video dimensions must be non-zero",
        ));
    }
    Ok((w, h))
}

pub fn parse_timestamp_sec(s: &str) -> Result<f64> {
    let s = s.trim();
    if s.is_empty() {
        return Err(Error::invalid_argument("wedeo-cli", "empty timestamp"));
    }
    if !s.contains(':') {
        return s
            .parse::<f64>()
            .map_err(|_| Error::invalid_argument("wedeo-cli", format!("invalid timestamp '{s}'")));
    }
    let parts: Vec<&str> = s.split(':').collect();
    match parts.len() {
        2 => {
            let m: f64 = parts[0].parse().map_err(|_| {
                Error::invalid_argument("wedeo-cli", format!("invalid minutes in '{s}'"))
            })?;
            let sec: f64 = parts[1].parse().map_err(|_| {
                Error::invalid_argument("wedeo-cli", format!("invalid seconds in '{s}'"))
            })?;
            Ok(m * 60.0 + sec)
        }
        3 => {
            let h: f64 = parts[0].parse().map_err(|_| {
                Error::invalid_argument("wedeo-cli", format!("invalid hours in '{s}'"))
            })?;
            let m: f64 = parts[1].parse().map_err(|_| {
                Error::invalid_argument("wedeo-cli", format!("invalid minutes in '{s}'"))
            })?;
            let sec: f64 = parts[2].parse().map_err(|_| {
                Error::invalid_argument("wedeo-cli", format!("invalid seconds in '{s}'"))
            })?;
            Ok(h * 3600.0 + m * 60.0 + sec)
        }
        _ => Err(Error::invalid_argument(
            "wedeo-cli",
            format!("invalid timestamp '{s}'"),
        )),
    }
}

fn check_overwrite(output_path: &str, overwrite: bool) -> Result<()> {
    if !overwrite && output_path != "-" && Path::new(output_path).exists() {
        return Err(Error::invalid_argument(
            "wedeo-cli",
            format!("output file '{output_path}' already exists (pass -y / --overwrite)"),
        ));
    }
    Ok(())
}

fn format_duration_hms(secs: f64) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

// ============================================================================
// HealthSummary (shared across InspectReport & RunReport)
// ============================================================================

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HealthEventSummary {
    pub track_id: u32,
    pub pts: Option<i64>,
    pub byte_offset: Option<u64>,
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HealthSummary {
    pub is_clean: bool,
    pub corrupt_packets: u64,
    pub concealed_frames: u64,
    pub concealed_blocks: u64,
    pub timestamp_glitches: u64,
    pub dropped_bytes: u64,
    pub clipped_audio_samples: u64,
    pub events: Vec<HealthEventSummary>,
}

impl HealthSummary {
    pub fn from_stream_health(h: &CoreStreamHealth) -> Self {
        Self {
            is_clean: h.is_clean(),
            corrupt_packets: h.corrupt_packets,
            concealed_frames: h.concealed_frames,
            concealed_blocks: h.concealed_blocks,
            timestamp_glitches: h.timestamp_glitches,
            dropped_bytes: h.dropped_bytes,
            clipped_audio_samples: h.clipped_audio_samples,
            events: h
                .events
                .iter()
                .map(HealthEventSummary::from_event)
                .collect(),
        }
    }

    pub fn to_json_value(&self) -> JsonValue {
        let events: Vec<JsonValue> = self
            .events
            .iter()
            .map(|e| {
                JsonValue::obj(vec![
                    ("track_id", e.track_id.into()),
                    ("pts", e.pts.into()),
                    ("byte_offset", e.byte_offset.into()),
                    ("kind", e.kind.clone().into()),
                    ("detail", e.detail.clone().into()),
                ])
            })
            .collect();
        JsonValue::obj(vec![
            ("is_clean", self.is_clean.into()),
            ("corrupt_packets", self.corrupt_packets.into()),
            ("concealed_frames", self.concealed_frames.into()),
            ("concealed_blocks", self.concealed_blocks.into()),
            ("timestamp_glitches", self.timestamp_glitches.into()),
            ("dropped_bytes", self.dropped_bytes.into()),
            ("clipped_audio_samples", self.clipped_audio_samples.into()),
            ("events", JsonValue::Arr(events)),
        ])
    }

    pub fn format_warning_line(&self) -> String {
        format!(
            "StreamHealth warning: corrupt_packets={}, concealed_frames={}, concealed_blocks={}, timestamp_glitches={}, dropped_bytes={}, clipped_audio_samples={}",
            self.corrupt_packets,
            self.concealed_frames,
            self.concealed_blocks,
            self.timestamp_glitches,
            self.dropped_bytes,
            self.clipped_audio_samples
        )
    }
}

impl HealthEventSummary {
    fn from_event(e: &HealthEvent) -> Self {
        Self {
            track_id: e.track.0,
            pts: e.pts.get(),
            byte_offset: e.byte_offset,
            kind: format!("{:?}", e.kind),
            detail: e.detail.to_string(),
        }
    }
}

// ============================================================================
// 1. InspectReq -> InspectReport
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InspectLevel {
    #[default]
    Container,
    Packets,
    Gop,
    Nal,
}

impl InspectLevel {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "container" => Ok(Self::Container),
            "packets" | "packet" => Ok(Self::Packets),
            "gop" | "gops" => Ok(Self::Gop),
            "nal" | "nals" | "obu" | "bitstream" => Ok(Self::Nal),
            other => Err(Error::invalid_argument(
                "inspect",
                format!("unknown inspect level '{other}'; expected container|packets|gop|nal"),
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Container => "container",
            Self::Packets => "packets",
            Self::Gop => "gop",
            Self::Nal => "nal",
        }
    }
}

#[derive(Debug, Clone)]
pub struct InspectReq {
    pub(crate) input_clock: Option<crate::input_clock::InputClock>,
    pub input: String,
    pub level: InspectLevel,
    pub verify: bool,
    pub decoded_proof: bool,
    pub picture_hash: bool,
    pub max_packets: Option<usize>,
}

impl InspectReq {
    pub fn new(input: impl Into<String>) -> Self {
        Self {
            input_clock: None,
            input: input.into(),
            level: InspectLevel::Container,
            verify: false,
            decoded_proof: false,
            picture_hash: false,
            max_packets: None,
        }
    }

    pub fn from_json(v: &JsonValue) -> Result<Self> {
        let input = v
            .get("input")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid_argument("inspect", "missing string field 'input'"))?
            .to_string();
        let level = match v.get("level").and_then(JsonValue::as_str) {
            Some(s) => InspectLevel::parse(s)?,
            None => InspectLevel::Container,
        };
        let verify = v
            .get("verify")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let max_packets = v
            .get("max_packets")
            .and_then(JsonValue::as_u64)
            .map(|n| n as usize);
        Ok(Self {
            input_clock: None,
            input,
            level,
            verify,
            picture_hash: v
                .get("picture_hash")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            decoded_proof: v
                .get("picture_hash")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
                || v.get("decoded_proof")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
            max_packets,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerNode {
    pub kind: String,
    pub offset: u64,
    pub size: u64,
    pub summary: Option<String>,
    pub children: Vec<ContainerNode>,
}

impl ContainerNode {
    fn from_mp4(b: &Mp4BoxNode) -> Self {
        Self {
            kind: b.type_name(),
            offset: b.offset,
            size: b.size,
            summary: b.summary.clone(),
            children: b.children.iter().map(Self::from_mp4).collect(),
        }
    }

    fn from_ebml(e: &EbmlElement) -> Self {
        let summary = if e.size == u64::MAX {
            Some(format!("id=0x{:X} size=unknown", e.id))
        } else {
            Some(format!("id=0x{:X}", e.id))
        };
        Self {
            kind: e.name.to_string(),
            offset: e.header_offset,
            size: e.size,
            summary,
            children: e.children.iter().map(Self::from_ebml).collect(),
        }
    }

    fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("kind", self.kind.clone().into()),
            ("offset", self.offset.into()),
            ("size", self.size.into()),
            ("summary", self.summary.clone().into()),
            (
                "children",
                JsonValue::Arr(self.children.iter().map(Self::to_json_value).collect()),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct TrackInspectSummary {
    pub id: u32,
    pub media_type: String,
    pub codec: String,
    pub time_base: String,
    pub duration: i64,
    pub start_pts: Option<i64>,
    pub start_sec: Option<f64>,
    pub nb_frames: Option<u64>,
    pub language: Option<String>,
    pub disposition: Vec<String>,
    pub metadata: Vec<(String, String)>,
    // Video
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub pixel_layout: Option<String>,
    pub color_primaries: Option<String>,
    pub color_transfer: Option<String>,
    pub color_matrix: Option<String>,
    pub color_range: Option<String>,
    pub chroma_location: Option<String>,
    pub sar: Option<String>,
    pub avg_frame_rate: Option<String>,
    pub rotation_deg: Option<i32>,
    // Audio
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub channel_layout: Option<String>,
    pub channel_layout_declared: bool,
    pub sample_format: Option<String>,
    pub bits_per_raw_sample: Option<u32>,
    pub frame_size: Option<u32>,
    // Subtitle / Data
    pub subtitle_format: Option<String>,
    pub schema_tag: Option<String>,
    pub bit_rate: Option<i64>,
    pub extradata_bytes: usize,
}

impl TrackInspectSummary {
    fn from_descriptor(t: &TrackDescriptor) -> Self {
        let mut disp = Vec::new();
        if t.disposition.contains(TrackDisposition::DEFAULT) {
            disp.push("default".to_string());
        }
        if t.disposition.contains(TrackDisposition::FORCED) {
            disp.push("forced".to_string());
        }
        if t.disposition.contains(TrackDisposition::HEARING_IMPAIRED) {
            disp.push("hearing_impaired".to_string());
        }
        if t.disposition.contains(TrackDisposition::VISUAL_IMPAIRED) {
            disp.push("visual_impaired".to_string());
        }
        if t.disposition.contains(TrackDisposition::COMMENTARY) {
            disp.push("commentary".to_string());
        }
        if t.disposition.contains(TrackDisposition::ATTACHED_PIC) {
            disp.push("attached_pic".to_string());
        }

        for (flag, name) in [
            (TrackDisposition::DUB, "dub"),
            (TrackDisposition::ORIGINAL, "original"),
            (TrackDisposition::CAPTIONS, "captions"),
            (TrackDisposition::DESCRIPTIONS, "descriptions"),
        ] {
            if t.disposition.contains(flag) {
                disp.push(name.to_owned());
            }
        }
        let mut summary = Self {
            id: t.id.0,
            media_type: t.params.media_type().to_string(),
            codec: t.codec_id.name().to_string(),
            time_base: t.time_base.to_string(),
            duration: t.duration,
            start_pts: t.start_time.get(),
            start_sec: t.start_time.get().map(|v| v as f64 * t.time_base.to_f64()),
            nb_frames: t.nb_frames,
            language: t.language.clone(),
            disposition: disp,
            metadata: t
                .metadata
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            width: None,
            height: None,
            pixel_layout: None,
            color_primaries: None,
            color_transfer: None,
            color_matrix: None,
            color_range: None,
            chroma_location: None,
            sar: None,
            avg_frame_rate: None,
            rotation_deg: None,
            sample_rate: None,
            channels: None,
            channel_layout: None,
            channel_layout_declared: false,
            sample_format: None,
            bits_per_raw_sample: None,
            frame_size: None,
            subtitle_format: None,
            schema_tag: None,
            bit_rate: None,
            extradata_bytes: 0,
        };

        match &t.params {
            StreamParams::Video(v) => {
                summary.width = Some(v.width);
                summary.height = Some(v.height);
                summary.pixel_layout = Some(v.layout.name().to_string());
                summary.color_primaries = Some(v.color.primaries.name().to_string());
                summary.color_transfer = Some(v.color.transfer.name().to_string());
                summary.color_matrix = Some(v.color.matrix.name().to_string());
                summary.color_range = Some(format!("{:?}", v.color.range).to_ascii_lowercase());
                summary.chroma_location =
                    Some(format!("{:?}", v.color.chroma_location).to_ascii_lowercase());
                summary.sar = Some(v.sar.to_string());
                if v.avg_frame_rate.is_valid() {
                    summary.avg_frame_rate = Some(v.avg_frame_rate.to_string());
                }
                if let Some(m) = v.display_matrix {
                    summary.rotation_deg = Some(matrix_rotation_degrees(&m));
                }
                if v.bit_rate > 0 {
                    summary.bit_rate = Some(v.bit_rate);
                }
                summary.extradata_bytes = v.extradata.len();
            }
            StreamParams::Audio(a) => {
                summary.sample_rate = Some(a.sample_rate);
                summary.channels = Some(a.channel_layout.nb_channels);
                summary.channel_layout = Some(a.channel_layout.to_string());
                summary.channel_layout_declared =
                    !a.channel_layout_is_guess && !a.channel_layout.channels.is_empty();
                summary.sample_format = Some(a.format.name().to_string());
                if t.codec_id == CodecId::Flac && a.bits_per_coded_sample > 0 {
                    summary.bits_per_raw_sample = Some(a.bits_per_coded_sample);
                }
                if a.frame_size > 0 {
                    summary.frame_size = Some(a.frame_size);
                }
                if a.bit_rate > 0 {
                    summary.bit_rate = Some(a.bit_rate);
                }
                summary.extradata_bytes = a.extradata.len();
            }
            StreamParams::Subtitle(s) => {
                summary.subtitle_format = Some(format!("{:?}", s.format));
                summary.width = Some(s.canvas_width);
                summary.height = Some(s.canvas_height);
                summary.extradata_bytes = s.header_script.len();
            }
            StreamParams::Data(d) => {
                summary.schema_tag = Some(d.schema_tag.clone());
                summary.extradata_bytes = d.extradata.len();
            }
        }
        summary
    }

    fn to_json_value(&self) -> JsonValue {
        let meta: Vec<JsonValue> = self
            .metadata
            .iter()
            .map(|(k, v)| {
                JsonValue::obj(vec![("key", k.clone().into()), ("value", v.clone().into())])
            })
            .collect();
        JsonValue::obj(vec![
            ("id", self.id.into()),
            ("media_type", self.media_type.clone().into()),
            ("codec", self.codec.clone().into()),
            ("time_base", self.time_base.clone().into()),
            ("start_pts", self.start_pts.into()),
            ("start_sec", self.start_sec.into()),
            ("duration", self.duration.into()),
            ("nb_frames", self.nb_frames.into()),
            ("language", self.language.clone().into()),
            ("disposition", self.disposition.clone().into()),
            ("width", self.width.into()),
            ("height", self.height.into()),
            ("pixel_layout", self.pixel_layout.clone().into()),
            ("color_primaries", self.color_primaries.clone().into()),
            ("color_transfer", self.color_transfer.clone().into()),
            ("color_matrix", self.color_matrix.clone().into()),
            ("color_range", self.color_range.clone().into()),
            ("chroma_location", self.chroma_location.clone().into()),
            ("sar", self.sar.clone().into()),
            ("avg_frame_rate", self.avg_frame_rate.clone().into()),
            ("rotation_deg", self.rotation_deg.into()),
            ("sample_rate", self.sample_rate.into()),
            ("channels", self.channels.into()),
            ("channel_layout", self.channel_layout.clone().into()),
            ("sample_format", self.sample_format.clone().into()),
            ("frame_size", self.frame_size.into()),
            ("subtitle_format", self.subtitle_format.clone().into()),
            ("schema_tag", self.schema_tag.clone().into()),
            ("bit_rate", self.bit_rate.into()),
            ("extradata_bytes", self.extradata_bytes.into()),
            ("metadata", JsonValue::Arr(meta)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ChapterSummary {
    pub id: i64,
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub title: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AttachmentSummary {
    pub name: String,
    pub mime_type: String,
    pub size_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct NalUnitSummary {
    pub offset: usize,
    pub size: usize,
    pub type_code: u8,
    pub type_name: String,
    pub is_key: bool,
}

#[derive(Debug, Clone)]
pub struct PacketSummary {
    pub index: usize,
    pub track_id: u32,
    pub pts: Option<i64>,
    pub dts: Option<i64>,
    pub duration: i64,
    pub time_base: String,
    pub size: usize,
    pub pos: Option<u64>,
    pub is_key: bool,
    pub units: Vec<NalUnitSummary>,
}

#[derive(Debug, Clone)]
pub struct GopSummary {
    pub track_id: u32,
    pub gop_index: usize,
    pub keyframe_pts: Option<i64>,
    pub end_pts: Option<i64>,
    pub packet_count: usize,
    pub total_bytes: u64,
    pub time_base: String,
}

#[derive(Debug, Clone)]
pub struct InspectReport {
    pub input: String,
    pub format_name: String,
    pub level: InspectLevel,
    pub verified: bool,
    pub verification_status: &'static str,
    pub decoded_units: u64,
    pub verified_flac_frame_crcs: u64,
    pub decoded_tracks: Option<BTreeMap<u32, TrackProof>>,
    pub duration_sec: Option<f64>,
    pub start_sec: Option<f64>,
    pub time_base: String,
    pub metadata: Vec<(String, String)>,
    pub tracks: Vec<TrackInspectSummary>,
    pub chapters: Vec<ChapterSummary>,
    pub attachments: Vec<AttachmentSummary>,
    pub container_ast: Vec<ContainerNode>,
    pub packets: Vec<PacketSummary>,
    pub gops: Vec<GopSummary>,
    pub health: HealthSummary,
}

impl InspectReport {
    pub fn format_human(&self) -> String {
        let mut out = String::with_capacity(1024);
        let _ = writeln!(out, "Input: {} ({})", self.input, self.format_name);
        if let Some(dur) = self.duration_sec {
            let _ = writeln!(
                out,
                "  Duration: {} ({:.3}s, time_base={})",
                format_duration_hms(dur),
                dur,
                self.time_base
            );
        }
        if !self.metadata.is_empty() {
            out.push_str("  Metadata:\n");
            for (k, v) in &self.metadata {
                let _ = writeln!(out, "    {k}: {v}");
            }
        }

        out.push_str("  Tracks:\n");
        for t in &self.tracks {
            match t.media_type.as_str() {
                "video" => {
                    let w = t.width.unwrap_or(0);
                    let h = t.height.unwrap_or(0);
                    let pix = t.pixel_layout.as_deref().unwrap_or("unknown");
                    let _ = write!(
                        out,
                        "    #{} [video] {} {}x{} {} tb={}",
                        t.id, t.codec, w, h, pix, t.time_base
                    );
                    if let (Some(p), Some(tr), Some(m), Some(r)) = (
                        &t.color_primaries,
                        &t.color_transfer,
                        &t.color_matrix,
                        &t.color_range,
                    ) {
                        let _ = write!(out, " color={p}/{tr}/{m}({r})");
                    }
                    if let Some(rot) = t.rotation_deg
                        && rot != 0
                    {
                        let _ = write!(out, " rot={rot}deg");
                    }
                    if let Some(lang) = &t.language {
                        let _ = write!(out, " lang={lang}");
                    }
                    out.push('\n');
                }
                "audio" => {
                    let sr = t.sample_rate.unwrap_or(0);
                    let ch = t.channel_layout.as_deref().unwrap_or("?");
                    let sf = t.sample_format.as_deref().unwrap_or("?");
                    let _ = write!(
                        out,
                        "    #{} [audio] {} {}Hz {} {} tb={}",
                        t.id, t.codec, sr, ch, sf, t.time_base
                    );
                    if let Some(lang) = &t.language {
                        let _ = write!(out, " lang={lang}");
                    }
                    out.push('\n');
                }
                other => {
                    let _ = writeln!(
                        out,
                        "    #{} [{other}] {} tb={}",
                        t.id, t.codec, t.time_base
                    );
                }
            }
        }

        if !self.chapters.is_empty() {
            let _ = writeln!(out, "  Chapters ({}):", self.chapters.len());
            for ch in &self.chapters {
                let title = ch.title.as_deref().unwrap_or("");
                let s = ch.start_sec.unwrap_or(0.0);
                let e = ch.end_sec.unwrap_or(0.0);
                let _ = writeln!(out, "    #{} [{s:.3}s..{e:.3}s] {title}", ch.id);
            }
        }

        if !self.attachments.is_empty() {
            let _ = writeln!(out, "  Attachments ({}):", self.attachments.len());
            for att in &self.attachments {
                let _ = writeln!(
                    out,
                    "    {} ({}, {} bytes)",
                    att.name, att.mime_type, att.size_bytes
                );
            }
        }

        if !self.container_ast.is_empty() {
            out.push_str("  Container AST:\n");
            for node in &self.container_ast {
                fmt_container_node(node, 2, &mut out);
            }
        }

        if !self.gops.is_empty() {
            let _ = writeln!(out, "  GOPs ({}):", self.gops.len());
            let _ = writeln!(
                out,
                "    {:<6} {:<6} {:<12} {:<12} {:<8} {:<10}",
                "GOP", "Track", "KeyPTS", "EndPTS", "Pkts", "Bytes"
            );
            for g in &self.gops {
                let kpts = g
                    .keyframe_pts
                    .map_or_else(|| "NOPTS".to_string(), |v| v.to_string());
                let epts = g
                    .end_pts
                    .map_or_else(|| "NOPTS".to_string(), |v| v.to_string());
                let _ = writeln!(
                    out,
                    "    {:<6} {:<6} {:<12} {:<12} {:<8} {:<10}",
                    g.gop_index, g.track_id, kpts, epts, g.packet_count, g.total_bytes
                );
            }
        }

        if !self.packets.is_empty() {
            let _ = writeln!(out, "  Packets ({}):", self.packets.len());
            let _ = writeln!(
                out,
                "    {:<6} {:<5} {:<12} {:<12} {:<8} {:<8} {:<4}",
                "Idx", "Trk", "PTS", "DTS", "Dur", "Size", "Key"
            );
            for p in &self.packets {
                let pts = p.pts.map_or_else(|| "NOPTS".to_string(), |v| v.to_string());
                let dts = p.dts.map_or_else(|| "NOPTS".to_string(), |v| v.to_string());
                let key = if p.is_key { "K" } else { "." };
                let _ = writeln!(
                    out,
                    "    {:<6} {:<5} {:<12} {:<12} {:<8} {:<8} {:<4}",
                    p.index, p.track_id, pts, dts, p.duration, p.size, key
                );
                for u in &p.units {
                    let _ = writeln!(
                        out,
                        "      + unit off={} size={} type={}({}) key={}",
                        u.offset, u.size, u.type_name, u.type_code, u.is_key
                    );
                }
            }
        }

        if self.verified || !self.health.is_clean {
            let status = if self.health.is_clean {
                "clean"
            } else {
                "issues_detected"
            };
            let _ = writeln!(
                out,
                "  StreamHealth ({status}, verified={}, decoded_units={}): corrupt_packets={} concealed_frames={} concealed_blocks={} timestamp_glitches={} dropped_bytes={} clipped_audio={}",
                self.verified,
                self.decoded_units,
                self.health.corrupt_packets,
                self.health.concealed_frames,
                self.health.concealed_blocks,
                self.health.timestamp_glitches,
                self.health.dropped_bytes,
                self.health.clipped_audio_samples
            );
            for ev in &self.health.events {
                let _ = writeln!(
                    out,
                    "    ! trk={} pts={:?} off={:?} kind={} detail={}",
                    ev.track_id, ev.pts, ev.byte_offset, ev.kind, ev.detail
                );
            }
        }

        out
    }

    pub fn to_json(&self) -> String {
        let meta: Vec<JsonValue> = self
            .metadata
            .iter()
            .map(|(k, v)| {
                JsonValue::obj(vec![("key", k.clone().into()), ("value", v.clone().into())])
            })
            .collect();
        let tracks: Vec<JsonValue> = self
            .tracks
            .iter()
            .map(TrackInspectSummary::to_json_value)
            .collect();
        let chapters: Vec<JsonValue> = self
            .chapters
            .iter()
            .map(|c| {
                JsonValue::obj(vec![
                    ("id", c.id.into()),
                    ("start_sec", c.start_sec.into()),
                    ("end_sec", c.end_sec.into()),
                    ("title", c.title.clone().into()),
                ])
            })
            .collect();
        let attachments: Vec<JsonValue> = self
            .attachments
            .iter()
            .map(|a| {
                JsonValue::obj(vec![
                    ("name", a.name.clone().into()),
                    ("mime_type", a.mime_type.clone().into()),
                    ("size_bytes", a.size_bytes.into()),
                ])
            })
            .collect();
        let ast: Vec<JsonValue> = self
            .container_ast
            .iter()
            .map(ContainerNode::to_json_value)
            .collect();
        let gops: Vec<JsonValue> = self
            .gops
            .iter()
            .map(|g| {
                JsonValue::obj(vec![
                    ("track_id", g.track_id.into()),
                    ("gop_index", g.gop_index.into()),
                    ("keyframe_pts", g.keyframe_pts.into()),
                    ("end_pts", g.end_pts.into()),
                    ("packet_count", g.packet_count.into()),
                    ("total_bytes", g.total_bytes.into()),
                    ("time_base", g.time_base.clone().into()),
                ])
            })
            .collect();
        let packets: Vec<JsonValue> = self
            .packets
            .iter()
            .map(|p| {
                let units: Vec<JsonValue> = p
                    .units
                    .iter()
                    .map(|u| {
                        JsonValue::obj(vec![
                            ("offset", u.offset.into()),
                            ("size", u.size.into()),
                            ("type_code", u32::from(u.type_code).into()),
                            ("type_name", u.type_name.clone().into()),
                            ("is_key", u.is_key.into()),
                        ])
                    })
                    .collect();
                JsonValue::obj(vec![
                    ("index", p.index.into()),
                    ("track_id", p.track_id.into()),
                    ("pts", p.pts.into()),
                    ("dts", p.dts.into()),
                    ("duration", p.duration.into()),
                    ("time_base", p.time_base.clone().into()),
                    ("size", p.size.into()),
                    ("pos", p.pos.into()),
                    ("is_key", p.is_key.into()),
                    ("units", JsonValue::Arr(units)),
                ])
            })
            .collect();

        let mut fields = vec![
            ("input", self.input.clone().into()),
            ("format_name", self.format_name.clone().into()),
            ("level", self.level.as_str().into()),
            ("verified", self.verified.into()),
            ("verification_status", self.verification_status.into()),
            ("decoded_units", self.decoded_units.into()),
            (
                "verified_flac_frame_crcs",
                self.verified_flac_frame_crcs.into(),
            ),
            ("duration_sec", self.duration_sec.into()),
            ("start_sec", self.start_sec.into()),
            ("time_base", self.time_base.clone().into()),
            ("metadata", JsonValue::Arr(meta)),
            ("tracks", JsonValue::Arr(tracks)),
            ("chapters", JsonValue::Arr(chapters)),
            ("attachments", JsonValue::Arr(attachments)),
            ("container_ast", JsonValue::Arr(ast)),
            ("gops", JsonValue::Arr(gops)),
            ("packets", JsonValue::Arr(packets)),
            ("health", self.health.to_json_value()),
        ];
        if let Some(tracks) = &self.decoded_tracks {
            fields.push((
                "decoded_tracks",
                JsonValue::Arr(tracks.values().map(TrackProof::json).collect()),
            ));
        }
        JsonValue::obj(fields).to_pretty()
    }
}

fn fmt_container_node(node: &ContainerNode, indent_level: usize, out: &mut String) {
    let pad = "  ".repeat(indent_level);
    let sum = node
        .summary
        .as_deref()
        .map(|s| format!(" ({s})"))
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "{pad}[{}] offset={} size={}{sum}",
        node.kind, node.offset, node.size
    );
    for child in &node.children {
        fmt_container_node(child, indent_level + 1, out);
    }
}

pub fn run_inspect(reg: &Registry, req: &InspectReq) -> Result<InspectReport> {
    let policy = if req.decoded_proof {
        ErrorPolicy::Strict
    } else {
        ErrorPolicy::Resilient
    };
    let mut demuxer = if let Some(clock) = &req.input_clock {
        crate::input_clock::open_input(
            clock.raw.as_ref(),
            reg,
            &req.input,
            crate::input_clock::stdin_source(&req.input),
            policy,
            DemuxPurpose::Playback,
            clock.demux_options,
        )?
    } else if req.verify || req.decoded_proof {
        let ext = Path::new(&req.input).extension().and_then(|e| e.to_str());
        if let Some(sub) = try_open_text_subtitle_demuxer(&req.input, ext)? {
            sub
        } else {
            let input = match crate::input_clock::stdin_source(&req.input) {
                Some(src) => src,
                None => Box::new(FileSource::open(&req.input)?),
            };
            wedeo::open_demuxer_with_purpose(reg, input, ext, policy, DemuxPurpose::Verify)?
        }
    } else {
        open_demuxer_path(reg, &req.input, policy)?
    };
    let mut report = inspect_open(reg, req, &mut *demuxer, true)?;
    if req.decoded_proof {
        let tracks = demuxer.replay_edited_tracks()?;
        if !tracks.is_empty() {
            // Keep physical CRC coverage and replace only the decoded output
            // receipts that require a repeated, reordered or disjoint timeline.
            let mut replay = InspectReq::new(&req.input);
            replay.decoded_proof = true;
            replay.picture_hash = req.picture_hash;
            let presented = inspect_open(reg, &replay, &mut *demuxer, false)?;
            if !presented.health.is_clean {
                return Err(Error::invalid_data(
                    "decoded proof",
                    "unclean edited presentation",
                ));
            }
            let physical = report
                .decoded_tracks
                .as_mut()
                .expect("decoded proofs enabled");
            let mut edited = presented.decoded_tracks.expect("decoded proofs enabled");
            for id in tracks {
                let old = physical
                    .get_mut(&id.0)
                    .ok_or_else(|| Error::internal("decoded proof", "missing physical track"))?;
                let mut new = edited.remove(&id.0).ok_or_else(|| {
                    Error::internal("decoded proof", "missing presentation track")
                })?;
                report.decoded_units = report.decoded_units - old.units + new.units;
                new.flac_crcs = old.flac_crcs;
                *old = new;
            }
            if matches!(report.verification_status, "verified" | "no_output") {
                report.verified =
                    report.health.is_clean && !physical.values().any(|p| p.status == "no_output");
                report.verification_status = if !report.health.is_clean {
                    "unclean"
                } else if report.verified {
                    "verified"
                } else {
                    "no_output"
                };
            }
        }
    }
    Ok(report)
}

/// Inspect a demuxer already opened by the caller. Packet reporters can use the
/// same input afterwards, including when it is a forward-only pipe.
pub(crate) fn inspect_open(
    reg: &Registry,
    req: &InspectReq,
    demuxer: &mut dyn Demuxer,
    inspect_tree: bool,
) -> Result<InspectReport> {
    let hdr = demuxer.header().clone();

    let duration_sec = hdr.duration.and_then(|d| {
        if hdr.time_base.is_valid() {
            Some(d as f64 * hdr.time_base.to_f64())
        } else {
            None
        }
    });

    let tracks: Vec<TrackInspectSummary> = hdr
        .tracks
        .iter()
        .map(TrackInspectSummary::from_descriptor)
        .collect();
    let chapters: Vec<ChapterSummary> = hdr
        .chapters
        .iter()
        .map(|c| ChapterSummary {
            id: c.id,
            start_sec: c.start.to_seconds(c.time_base),
            end_sec: c.end.to_seconds(c.time_base),
            title: c.metadata.get("title").map(str::to_string),
        })
        .collect();
    let attachments: Vec<AttachmentSummary> = hdr
        .attachments
        .iter()
        .map(|a| AttachmentSummary {
            name: a.name.clone(),
            mime_type: a.mime_type.clone(),
            size_bytes: a.data.len(),
        })
        .collect();

    let container_ast = if inspect_tree && Path::new(&req.input).is_file() {
        inspect_container_ast(&req.input, hdr.format_name)?
    } else {
        Vec::new()
    };

    let verify = req.verify || req.decoded_proof;
    let mut proofs = req.decoded_proof.then(|| {
        hdr.tracks
            .iter()
            .map(|t| (t.id.0, TrackProof::new(t, req.picture_hash)))
            .collect::<BTreeMap<_, _>>()
    });
    if proofs.as_ref().is_some_and(|m| m.len() != hdr.tracks.len()) {
        return Err(Error::invalid_data("decoded proof", "duplicate track ID"));
    }
    let need_packet_loop = verify || req.level != InspectLevel::Container;
    let mut packets = Vec::new();
    let mut gops = Vec::new();
    let mut decoded_units = 0u64;
    let mut verified_flac_frame_crcs = 0u64;
    let mut agg_health = StreamHealth::new();
    let mut unsupported = false;
    let mut no_output = hdr.tracks.is_empty();

    if need_packet_loop {
        let mut decoders: BTreeMap<u32, (Box<dyn Decoder>, u64)> = BTreeMap::new();
        if verify {
            let pool = BufferPool::new();
            for t in &hdr.tracks {
                let proof = proofs.as_mut().and_then(|m| m.get_mut(&t.id.0));
                if !matches!(t.params.media_type(), MediaType::Audio | MediaType::Video) {
                    if let Some(p) = proof {
                        p.status = "unsupported_media_type";
                    }
                    continue;
                }
                let Some(factory) = reg.find_decoder(t.codec_id) else {
                    unsupported = true;
                    if t.codec_id == CodecId::Flac && proof.is_none() {
                        return Err(Error::unsupported(
                            "inspect",
                            "FLAC verification requires a decoder",
                        ));
                    }
                    continue;
                };
                let mut ctx = CodecContext::new(Arc::clone(&pool));
                if t.codec_id == CodecId::Flac || proof.is_some() {
                    ctx.error_policy = ErrorPolicy::Strict;
                }
                match factory.open(t, ctx) {
                    Ok(dec) => {
                        if let Some(p) = proof {
                            p.status = "no_output";
                        }
                        decoders.insert(t.id.0, (dec, 0));
                    }
                    Err(e) if t.codec_id == CodecId::Flac => return Err(e),
                    Err(_) => {
                        unsupported = true;
                        if let Some(p) = proof {
                            p.status = "decoder_open_failed";
                        }
                    }
                }
            }
        }

        // Per-track GOP accumulator
        struct GopAcc {
            gop_index: usize,
            keyframe_pts: Option<i64>,
            end_pts: Option<i64>,
            packet_count: usize,
            total_bytes: u64,
            time_base: String,
        }
        let mut active_gop: BTreeMap<u32, GopAcc> = BTreeMap::new();
        let mut gop_counts: BTreeMap<u32, usize> = BTreeMap::new();

        let mut pkt_idx = 0usize;
        let max_pkts = req.max_packets.unwrap_or(usize::MAX);

        loop {
            match demuxer.read_packet()? {
                RecvStatus::Ready(pkt) => {
                    let track_desc = hdr.track(pkt.track_id);
                    if req.decoded_proof && track_desc.is_none() {
                        return Err(Error::invalid_data(
                            "decoded proof",
                            "packet references an undeclared track",
                        ));
                    }

                    // Collect packet / NAL summaries
                    if matches!(req.level, InspectLevel::Packets | InspectLevel::Nal)
                        && packets.len() < max_pkts
                    {
                        let units = if req.level == InspectLevel::Nal {
                            inspect_packet_nals(track_desc, &pkt)
                        } else {
                            Vec::new()
                        };
                        packets.push(PacketSummary {
                            index: pkt_idx,
                            track_id: pkt.track_id.0,
                            pts: pkt.pts.get(),
                            dts: pkt.dts.get(),
                            duration: pkt.duration,
                            time_base: pkt.time_base.to_string(),
                            size: pkt.len(),
                            pos: pkt.pos,
                            is_key: pkt.flags.contains(PacketFlags::KEY),
                            units,
                        });
                    }

                    // Collect GOP summary
                    if req.level == InspectLevel::Gop {
                        let is_key = pkt.flags.contains(PacketFlags::KEY);
                        let pkt_end = pkt.pts.get().map(|p| p.saturating_add(pkt.duration.max(0)));
                        if is_key {
                            if let Some(prev) = active_gop.remove(&pkt.track_id.0) {
                                gops.push(GopSummary {
                                    track_id: pkt.track_id.0,
                                    gop_index: prev.gop_index,
                                    keyframe_pts: prev.keyframe_pts,
                                    end_pts: prev.end_pts,
                                    packet_count: prev.packet_count,
                                    total_bytes: prev.total_bytes,
                                    time_base: prev.time_base,
                                });
                            }
                            let gidx = gop_counts.entry(pkt.track_id.0).or_insert(0);
                            let idx = *gidx;
                            *gidx += 1;
                            active_gop.insert(
                                pkt.track_id.0,
                                GopAcc {
                                    gop_index: idx,
                                    keyframe_pts: pkt.pts.get(),
                                    end_pts: pkt_end,
                                    packet_count: 1,
                                    total_bytes: pkt.len() as u64,
                                    time_base: pkt.time_base.to_string(),
                                },
                            );
                        } else if let Some(cur) = active_gop.get_mut(&pkt.track_id.0) {
                            cur.packet_count += 1;
                            cur.total_bytes += pkt.len() as u64;
                            if let Some(e) = pkt_end {
                                cur.end_pts = Some(cur.end_pts.map_or(e, |prev| prev.max(e)));
                            }
                        } else {
                            let gidx = gop_counts.entry(pkt.track_id.0).or_insert(0);
                            let idx = *gidx;
                            *gidx += 1;
                            active_gop.insert(
                                pkt.track_id.0,
                                GopAcc {
                                    gop_index: idx,
                                    keyframe_pts: pkt.pts.get(),
                                    end_pts: pkt_end,
                                    packet_count: 1,
                                    total_bytes: pkt.len() as u64,
                                    time_base: pkt.time_base.to_string(),
                                },
                            );
                        }
                    }

                    // Decode if --verify
                    if verify && let Some((dec, units)) = decoders.get_mut(&pkt.track_id.0) {
                        let p = proofs.as_mut().and_then(|m| m.get_mut(&pkt.track_id.0));
                        *units += submit_inspect(dec.as_mut(), Some(&pkt), p)?;
                    }

                    pkt_idx += 1;
                }
                RecvStatus::NeedMore => continue,
                RecvStatus::Eof => break,
            }
        }

        for (tid, acc) in active_gop {
            gops.push(GopSummary {
                track_id: tid,
                gop_index: acc.gop_index,
                keyframe_pts: acc.keyframe_pts,
                end_pts: acc.end_pts,
                packet_count: acc.packet_count,
                total_bytes: acc.total_bytes,
                time_base: acc.time_base,
            });
        }

        if verify {
            unsupported |= decoders.is_empty() && !hdr.tracks.is_empty();
            for (id, (dec, units)) in &mut decoders {
                let mut proof = proofs.as_mut().and_then(|m| m.get_mut(id));
                *units += submit_inspect(dec.as_mut(), None, proof.as_deref_mut())?;
                decoded_units += *units;
                no_output |= *units == 0;
                if hdr
                    .track(TrackId(*id))
                    .is_some_and(|track| track.codec_id == CodecId::Flac)
                {
                    let n = dec.verified_frame_crcs();
                    verified_flac_frame_crcs += n;
                    if let Some(p) = proof {
                        p.flac_crcs = n;
                    }
                }
                agg_health.merge(dec.health());
            }
        }
    }

    agg_health.merge(demuxer.health());

    let verification_status = if !verify {
        "not_requested"
    } else if unsupported {
        "unsupported"
    } else if !agg_health.is_clean() {
        "unclean"
    } else if no_output {
        "no_output"
    } else {
        "verified"
    };
    Ok(InspectReport {
        input: req.input.clone(),
        format_name: hdr.format_name.to_string(),
        level: req.level,
        verified: verification_status == "verified",
        verification_status,
        decoded_tracks: proofs,
        decoded_units,
        verified_flac_frame_crcs,
        duration_sec,
        start_sec: hdr
            .start_time
            .get()
            .map(|v| v as f64 * hdr.time_base.to_f64()),
        time_base: hdr.time_base.to_string(),
        metadata: hdr
            .metadata
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        tracks,
        chapters,
        attachments,
        container_ast,
        packets,
        gops,
        health: HealthSummary::from_stream_health(&agg_health),
    })
}

fn submit_inspect(
    dec: &mut dyn Decoder,
    pkt: Option<&Packet>,
    mut proof: Option<&mut TrackProof>,
) -> Result<u64> {
    let mut count = 0;
    loop {
        let accepted = dec.send_packet(pkt)? == SendStatus::Accepted;
        let before = count;
        loop {
            match dec.receive()? {
                RecvStatus::Ready(unit) => {
                    if let Some(p) = proof.as_deref_mut() {
                        p.observe(&unit)?;
                    }
                    count += 1;
                }
                RecvStatus::NeedMore if accepted && pkt.is_none() => {
                    return Err(Error::invalid_data(
                        "decoded proof",
                        "decoder requested input after EOS",
                    ));
                }
                RecvStatus::NeedMore => break,
                RecvStatus::Eof if !accepted || pkt.is_some() => {
                    return Err(Error::invalid_data(
                        "decoded proof",
                        "decoder ended before EOS",
                    ));
                }
                RecvStatus::Eof => break,
            }
        }
        if accepted {
            return Ok(count);
        }
        if count == before {
            return Err(Error::internal(
                "inspect",
                "decoder is full without producing output",
            ));
        }
    }
}

fn inspect_packet_nals(track: Option<&TrackDescriptor>, pkt: &Packet) -> Vec<NalUnitSummary> {
    let Some(track) = track else {
        return Vec::new();
    };
    let raw = pkt.data.data();
    if track.codec_id == CodecId::Aac
        && let Some(ap) = track.params.audio()
        && let Ok(asc) = wedeo::syntax::aac::parse_audio_specific_config(&ap.extradata)
    {
        return vec![NalUnitSummary {
            offset: 0,
            size: raw.len(),
            type_code: asc.object_type,
            type_name: "aac_access_unit".into(),
            is_key: true,
        }];
    }
    let converted: Vec<u8>;
    let payload: &[u8] = match track.codec_id {
        CodecId::H264 => {
            if let StreamParams::Video(vp) = &track.params
                && vp.extradata.len() >= 5
                && vp.extradata[0] == 1
            {
                let len_size = (vp.extradata[4] & 0x03) + 1;
                if let Ok(annexb) = h264::avcc_to_annexb(raw, len_size) {
                    converted = annexb;
                    &converted
                } else {
                    raw
                }
            } else {
                raw
            }
        }
        CodecId::Hevc => {
            if let StreamParams::Video(vp) = &track.params
                && vp.extradata.len() >= 22
                && vp.extradata[0] == 1
            {
                let len_size = (vp.extradata[21] & 0x03) + 1;
                if let Ok(annexb) = hevc::hvcc_to_annexb(raw, len_size) {
                    converted = annexb;
                    &converted
                } else {
                    raw
                }
            } else {
                raw
            }
        }
        _ => raw,
    };

    let Ok(PacketInspection { units, .. }) = inspect_packet(track.codec_id, payload) else {
        return Vec::new();
    };
    units.into_iter().map(map_unit).collect()
}

fn map_unit(u: BitstreamUnit) -> NalUnitSummary {
    NalUnitSummary {
        offset: u.offset,
        size: u.size,
        type_code: u.type_code,
        type_name: u.type_name.to_string(),
        is_key: u.is_key,
    }
}

fn inspect_container_ast(path: &str, format_name: &str) -> Result<Vec<ContainerNode>> {
    match format_name {
        "mp4" | "mov" => {
            let src = FileSource::open(path)?;
            let mut io = BufByteSource::new(Box::new(src));
            let boxes = inspect_boxes(&mut io)?;
            Ok(boxes.iter().map(ContainerNode::from_mp4).collect())
        }
        "matroska" | "mkv" | "webm" => {
            let src = FileSource::open(path)?;
            let mut io = BufByteSource::new(Box::new(src));
            let elems = parse_ebml_tree(&mut io, 4)?;
            Ok(elems.iter().map(ContainerNode::from_ebml).collect())
        }
        "wav" => inspect_wav_chunks(path),
        "ivf" => inspect_ivf_header(path),
        _ => Ok(Vec::new()),
    }
}

fn inspect_wav_chunks(path: &str) -> Result<Vec<ContainerNode>> {
    let mut file = File::open(path).map_err(|e| Error::io("inspect/wav", &e))?;
    let file_len = file
        .metadata()
        .map_err(|e| Error::io("inspect/wav", &e))?
        .len();
    let mut hdr = [0u8; 12];
    if file.read_exact(&mut hdr).is_err() {
        return Ok(Vec::new());
    }
    let magic = &hdr[0..4];
    if !matches!(magic, b"RIFF" | b"RIFX" | b"RF64" | b"BW64") {
        return Ok(Vec::new());
    }
    let big_endian = magic == b"RIFX";
    let read_u32 = |b: [u8; 4]| -> u32 {
        if big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    };
    let root_size = u64::from(read_u32([hdr[4], hdr[5], hdr[6], hdr[7]]));
    let form_type = String::from_utf8_lossy(&hdr[8..12]).to_string();
    let mut children = Vec::new();
    let mut pos = 12u64;
    let mut ds64_data_size: Option<u64> = None;

    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| Error::io("inspect/wav", &e))?;
        let mut ch = [0u8; 8];
        if file.read_exact(&mut ch).is_err() {
            break;
        }
        let cid = [ch[0], ch[1], ch[2], ch[3]];
        let raw_sz = u64::from(read_u32([ch[4], ch[5], ch[6], ch[7]]));
        let size = if &cid == b"data" && raw_sz == 0xFFFF_FFFF {
            ds64_data_size.unwrap_or(raw_sz)
        } else {
            raw_sz
        };
        if &cid == b"ds64" && size >= 16 {
            let mut ds = [0u8; 16];
            if file.read_exact(&mut ds).is_ok() {
                ds64_data_size = Some(u64::from_le_bytes(ds[8..16].try_into().unwrap_or([0; 8])));
            }
        }
        let kind = String::from_utf8_lossy(&cid).to_string();
        children.push(ContainerNode {
            kind,
            offset: pos,
            size,
            summary: None,
            children: Vec::new(),
        });
        let padded = size.saturating_add(size & 1);
        pos = pos.saturating_add(8).saturating_add(padded);
    }

    Ok(vec![ContainerNode {
        kind: String::from_utf8_lossy(magic).to_string(),
        offset: 0,
        size: root_size.saturating_add(8),
        summary: Some(format!("form={form_type}")),
        children,
    }])
}

fn inspect_ivf_header(path: &str) -> Result<Vec<ContainerNode>> {
    let mut file = File::open(path).map_err(|e| Error::io("inspect/ivf", &e))?;
    let mut hdr = [0u8; 32];
    if file.read_exact(&mut hdr).is_err() || &hdr[0..4] != b"DKIF" {
        return Ok(Vec::new());
    }
    let fourcc = String::from_utf8_lossy(&hdr[8..12]).to_string();
    let w = u16::from_le_bytes([hdr[12], hdr[13]]);
    let h = u16::from_le_bytes([hdr[14], hdr[15]]);
    let num = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let den = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let frames = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    Ok(vec![ContainerNode {
        kind: "DKIF".to_string(),
        offset: 0,
        size: 32,
        summary: Some(format!(
            "fourcc={fourcc} {w}x{h} rate={num}/{den} frames={frames}"
        )),
        children: Vec::new(),
    }])
}

// ============================================================================
// 2. ExplainReq & 3. TranscodeReq -> ExecutionPlan / RunReport
// ============================================================================

#[derive(Debug, Clone)]
pub struct TranscodeReq {
    pub(crate) pcm_errors: Option<crate::pcm_errors::PcmErrors>,
    pub(crate) ffmpeg_output_seek: bool,
    pub(crate) ffmpeg_input_clock: Option<crate::input_clock::InputClock>,
    pub ffmpeg_input_layouts: Option<crate::audio_layout::LayoutOptions>,
    pub output_layouts: crate::audio_layout::LayoutOptions,
    pub input_graph: Option<Box<crate::complex_audio::Request>>,
    pub stream_maps: Vec<crate::stream_map::Rule>,
    pub input: String,
    pub output: String,
    pub format: Option<String>,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub video_bitrate: Option<i64>,
    pub audio_bitrate: Option<i64>,
    pub frames_video: Option<u64>,
    pub(crate) shortest: bool,
    pub(crate) sync_buffer_us: i64,
    pub no_video: bool,
    pub no_audio: bool,
    pub size: Option<(u32, u32)>,
    pub pixel_layout: Option<PixelLayout>,
    pub input_audio_clip: Option<wedeo::graph::ClipRange>,
    pub output_audio_clip: Option<wedeo::graph::ClipRange>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub start_sec: Option<f64>,
    pub duration_sec: Option<f64>,
    pub strict: bool,
    pub preserve_all: bool,
    pub overwrite: bool,
    pub prefer_gpu: bool,
    pub tags: Vec<(String, String)>,
    pub(crate) stream_tags: Vec<crate::stream_map::StreamTag>,
    pub chapters: Vec<wedeo::core::Chapter>,
    pub codec_options: Vec<(String, String)>,
}

impl TranscodeReq {
    fn stream_option(&self, key: &str, ordinal: usize) -> Option<&str> {
        self.codec_options
            .iter()
            .rev()
            .find(|(name, _)| {
                name.rsplit_once(':')
                    .is_some_and(|(k, n)| k == key && n.parse::<usize>().ok() == Some(ordinal))
            })
            .map(|(_, v)| v.as_str())
    }
    pub(crate) fn input_purpose(
        &self,
        clock: Option<&crate::input_clock::InputClock>,
    ) -> DemuxPurpose {
        if clock.and_then(|c| c.seek_us).is_none() {
            return DemuxPurpose::Playback;
        }
        if self.audio_encoder(0) == Some("copy")
            && self.input_graph.as_ref().is_none_or(|g| g.graph.is_none())
            && self
                .codec_options
                .iter()
                .all(|(k, v)| !k.starts_with("c:a:") || v == "copy")
        {
            DemuxPurpose::PacketCopySeek
        } else {
            DemuxPurpose::DecodeInputSeek
        }
    }
    fn frame_limit(&self, stream: TrackId, kind: &str, ordinal: usize) -> Option<u64> {
        crate::stream_map::output_option(&self.codec_options, "frames", stream.0, kind, ordinal)
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&n| n < i64::MAX as u64)
    }
    pub(crate) fn needs_output_sync(&self, kinds: impl IntoIterator<Item = MediaType>) -> bool {
        if !self
            .codec_options
            .iter()
            .any(|(k, _)| k.split(':').next() == Some("frames"))
        {
            return self.shortest && kinds.into_iter().nth(1).is_some();
        }
        let mut audio = 0;
        let mut video = 0;
        kinds.into_iter().enumerate().any(|(i, kind)| {
            if self.shortest && i > 0 {
                return true;
            }
            let (tag, ordinal) = match kind {
                MediaType::Audio => ("a", &mut audio),
                MediaType::Video => ("v", &mut video),
                _ => return false,
            };
            let matched = self.frame_limit(TrackId(i as u32), tag, *ordinal).is_some();
            *ordinal += 1;
            matched
        })
    }
    pub(crate) fn audio_encoder(&self, ordinal: usize) -> Option<&str> {
        self.stream_option("c:a", ordinal)
            .or(self.audio_codec.as_deref())
    }
    pub(crate) fn audio_rate(&self, ordinal: usize) -> Result<Option<u32>> {
        Ok(self
            .stream_option("ar:a", ordinal)
            .map(str::parse)
            .transpose()
            .map_err(|_| Error::invalid_argument("transcode", "invalid stream sampling rate"))?
            .or(self.sample_rate))
    }
    pub(crate) fn audio_layout(
        &self,
        stream: usize,
        ordinal: usize,
    ) -> Result<Option<ChannelLayout>> {
        if let Some(layout) = self.output_layouts.selected(stream, ordinal) {
            return Ok(Some(layout.clone()));
        }
        Ok(self.audio_channels(ordinal)?.map(|n| {
            if self.ffmpeg_input_layouts.is_some() {
                ChannelLayout::standard_for_count(n).unwrap_or_else(|| ChannelLayout::unspec(n))
            } else {
                ChannelLayout::default_for_count(n)
            }
        }))
    }
    pub(crate) fn audio_channels(&self, ordinal: usize) -> Result<Option<u32>> {
        Ok(self
            .stream_option("ac:a", ordinal)
            .map(str::parse)
            .transpose()
            .map_err(|_| Error::invalid_argument("transcode", "invalid stream channel count"))?
            .or(self.channels))
    }
    fn audio_bitrate(&self, ordinal: usize) -> Result<Option<i64>> {
        Ok(self
            .stream_option("b:a", ordinal)
            .map(str::parse)
            .transpose()
            .map_err(|_| Error::invalid_argument("transcode", "invalid stream bitrate"))?
            .or(self.audio_bitrate))
    }
    pub fn new(input: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            ffmpeg_input_layouts: None,
            pcm_errors: None,
            ffmpeg_output_seek: false,
            ffmpeg_input_clock: None,
            output_layouts: Default::default(),
            input_graph: None,
            stream_maps: Vec::new(),
            input: input.into(),
            output: output.into(),
            format: None,
            video_codec: None,
            audio_codec: None,
            video_bitrate: None,
            audio_bitrate: None,
            frames_video: None,
            shortest: false,
            sync_buffer_us: 10_000_000,
            no_video: false,
            no_audio: false,
            size: None,
            pixel_layout: None,
            input_audio_clip: None,
            output_audio_clip: None,
            sample_rate: None,
            channels: None,
            start_sec: None,
            duration_sec: None,
            strict: false,
            preserve_all: true,
            overwrite: false,
            prefer_gpu: false,
            tags: Vec::new(),
            stream_tags: Vec::new(),
            chapters: Vec::new(),
            codec_options: Vec::new(),
        }
    }

    pub fn from_json(v: &JsonValue) -> Result<Self> {
        let input = v
            .get("input")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid_argument("transcode", "missing string field 'input'"))?
            .to_string();
        let output = v
            .get("output")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid_argument("transcode", "missing string field 'output'"))?
            .to_string();
        let mut req = Self::new(input, output);
        req.format = v
            .get("format")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        req.video_codec = v
            .get("video_codec")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        req.audio_codec = v
            .get("audio_codec")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        req.video_bitrate = v.get("video_bitrate").and_then(JsonValue::as_i64);
        req.audio_bitrate = v.get("audio_bitrate").and_then(JsonValue::as_i64);
        req.frames_video = v.get("frames").and_then(JsonValue::as_u64);
        req.no_video = v
            .get("no_video")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        req.no_audio = v
            .get("no_audio")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        if let Some(sz) = v.get("size").and_then(JsonValue::as_str) {
            req.size = Some(parse_size(sz)?);
        }
        if let Some(pf) = v.get("pixel_layout").and_then(JsonValue::as_str) {
            req.pixel_layout = Some(parse_pixel_layout(pf).ok_or_else(|| {
                Error::invalid_argument("transcode", format!("unknown pixel layout '{pf}'"))
            })?);
        }
        req.sample_rate = v
            .get("sample_rate")
            .and_then(JsonValue::as_u64)
            .map(|n| n as u32);
        req.channels = v
            .get("channels")
            .and_then(JsonValue::as_u64)
            .map(|n| n as u32);
        req.start_sec = v.get("start_sec").and_then(JsonValue::as_f64);
        req.duration_sec = v.get("duration_sec").and_then(JsonValue::as_f64);
        req.strict = v
            .get("strict")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        req.preserve_all = v
            .get("preserve_all")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        req.overwrite = v
            .get("overwrite")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        req.prefer_gpu = v
            .get("prefer_gpu")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        Ok(req)
    }
}

#[derive(Debug, Clone)]
pub struct ExplainReq {
    pub transcode: TranscodeReq,
}

impl ExplainReq {
    pub fn new(transcode: TranscodeReq) -> Self {
        Self { transcode }
    }

    pub fn from_json(v: &JsonValue) -> Result<Self> {
        Ok(Self {
            transcode: TranscodeReq::from_json(v)?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct RunReport {
    pub operation: String,
    pub inputs: Vec<String>,
    pub output: String,
    pub format: String,
    pub tracks: usize,
    pub packets_processed: u64,
    pub packets_written: u64,
    pub units_processed: u64,
    pub conversion_notes: Vec<String>,
    pub gpu_warnings: Vec<String>,
    pub smart_cut_segments: Vec<String>,
    pub health: HealthSummary,
}

impl RunReport {
    pub fn format_human(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = writeln!(
            out,
            "{}: {} -> {} (format={}, tracks={}, packets={}, units={})",
            self.operation,
            self.inputs.join(", "),
            self.output,
            self.format,
            self.tracks,
            self.packets_written,
            self.units_processed
        );
        for note in &self.conversion_notes {
            let _ = writeln!(out, "  note: {note}");
        }
        for warn in &self.gpu_warnings {
            let _ = writeln!(out, "  gpu: {warn}");
        }
        for seg in &self.smart_cut_segments {
            let _ = writeln!(out, "  segment: {seg}");
        }
        if !self.health.is_clean {
            let _ = writeln!(out, "  WARNING: {}", self.health.format_warning_line());
        }
        out
    }

    pub fn to_json(&self) -> String {
        JsonValue::obj(vec![
            ("operation", self.operation.clone().into()),
            ("inputs", self.inputs.clone().into()),
            ("output", self.output.clone().into()),
            ("format", self.format.clone().into()),
            ("tracks", self.tracks.into()),
            ("packets_written", self.packets_written.into()),
            ("packets_processed", self.packets_processed.into()),
            ("units_processed", self.units_processed.into()),
            ("conversion_notes", self.conversion_notes.clone().into()),
            ("gpu_warnings", self.gpu_warnings.clone().into()),
            ("smart_cut_segments", self.smart_cut_segments.clone().into()),
            ("health", self.health.to_json_value()),
        ])
        .to_pretty()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Destination {
    File,
    Stdout,
    Explain,
}

pub fn is_stdout_path(path: &str) -> bool {
    matches!(path, "-" | "pipe:1" | "pipe:")
}

pub fn run_explain(reg: &Registry, req: &ExplainReq) -> Result<ExecutionPlan> {
    let (_graph, plan, _fmt, _tracks) =
        build_transcode_graph(reg, &req.transcode, Destination::Explain, None)?;
    Ok(plan)
}

pub fn run_cli_transcode(reg: &Registry, req: &TranscodeReq) -> Result<RunReport> {
    let source = crate::input_clock::stdin_source(&req.input);
    transcode_with_source(
        reg,
        req,
        source,
        if is_stdout_path(&req.output) {
            Destination::Stdout
        } else {
            Destination::File
        },
    )
}

pub fn run_transcode(reg: &Registry, req: &TranscodeReq) -> Result<RunReport> {
    transcode_with_source(reg, req, None, Destination::File)
}

fn transcode_with_source(
    reg: &Registry,
    req: &TranscodeReq,
    source: Option<Box<dyn ByteSource>>,
    destination: Destination,
) -> Result<RunReport> {
    if destination == Destination::File {
        check_overwrite(&req.output, req.overwrite)?;
        if let Ok(output) = std::fs::metadata(&req.output) {
            let inputs: Vec<_> = req.input_graph.as_ref().map_or_else(
                || vec![req.input.as_str()],
                |g| g.inputs.iter().map(|i| i.path.as_str()).collect(),
            );
            for input in inputs {
                #[cfg(unix)]
                let same = std::fs::metadata(input).is_ok_and(|m| {
                    use std::os::unix::fs::MetadataExt;
                    m.dev() == output.dev() && m.ino() == output.ino()
                });
                #[cfg(not(unix))]
                let same = output.is_file()
                    && std::fs::canonicalize(input)
                        .is_ok_and(|p| std::fs::canonicalize(&req.output).is_ok_and(|o| p == o));
                if same {
                    return Err(Error::invalid_argument(
                        "transcode",
                        "output is also an input file",
                    ));
                }
            }
        }
    }
    let (mut graph, plan, out_fmt, track_count) =
        build_transcode_graph(reg, req, destination, source)?;
    let pool = BufferPool::new();
    let report = graph.run(&pool)?;
    Ok(RunReport {
        operation: "transcode".to_string(),
        inputs: req.input_graph.as_ref().map_or_else(
            || vec![req.input.clone()],
            |s| s.inputs.iter().map(|i| i.path.clone()).collect(),
        ),
        output: req.output.clone(),
        format: out_fmt,
        tracks: track_count,
        packets_processed: report.packets_processed,
        packets_written: graph.packets_written(),
        units_processed: report.units_processed,
        conversion_notes: plan
            .conversion_notes
            .iter()
            .map(ToString::to_string)
            .collect(),
        gpu_warnings: plan.gpu_warnings,
        smart_cut_segments: Vec::new(),
        health: HealthSummary::from_stream_health(&report.health),
    })
}

fn build_transcode_graph(
    reg: &Registry,
    req: &TranscodeReq,
    destination: Destination,
    source: Option<Box<dyn ByteSource>>,
) -> Result<(CompiledGraph, ExecutionPlan, String, usize)> {
    let compile_only = destination == Destination::Explain;
    let policy = if req.strict {
        ErrorPolicy::Strict
    } else {
        ErrorPolicy::Resilient
    };
    let out_fmt = resolve_muxer_name(reg, &req.output, req.format.as_deref())?;
    let muxer_factory = reg
        .find_muxer_by_name(&out_fmt)
        .ok_or_else(|| Error::not_found("transcode", format!("muxer '{out_fmt}' not found")))?;
    let muxer_desc = muxer_factory.descriptor();

    let copy_video = req.video_codec.as_deref() == Some("copy");

    let mut builder = GraphBuilder::new();
    // Decoder and encoder ports hold CPU frames. The wgpu backend performs the
    // upload, compute pass and readback at the conversion boundary.
    let mut gpu_warning = None;
    if req.prefer_gpu && !compile_only && !req.no_video && !copy_video {
        #[cfg(feature = "gpu-wgpu")]
        match wedeo::gpu_wgpu::WgpuContext::new_headless() {
            Ok(ctx) => {
                let info = ctx.device().adapter_info();
                eprintln!(
                    "wedeo video conversion adapter: {} ({:?}, {:?})",
                    info.name, info.backend, info.device_type
                );
                builder.set_sws_backend(Box::new(ctx.sws_backend()));
            }
            Err(err) => gpu_warning = Some(format!("GPU unavailable; using CPU: {err}")),
        }
        #[cfg(not(feature = "gpu-wgpu"))]
        {
            gpu_warning =
                Some("using CPU; build with --features gpu-wgpu for GPU video conversion".into());
        }
    }
    let mut stored_ports = BTreeMap::new();
    let (in_hdr, sources, selected) = if let Some(spec) = &req.input_graph {
        let (header, sources) =
            crate::complex_audio::build(req, spec, reg, policy, &mut builder, &out_fmt)?;
        let selected = transcode_tracks(req, &header, &out_fmt)?;
        (header, sources, selected)
    } else {
        let clock = req.ffmpeg_input_clock.as_ref();
        let mut demuxer = crate::input_clock::open_input(
            clock.and_then(|c| c.raw.as_ref()),
            reg,
            &req.input,
            source,
            policy,
            req.input_purpose(clock),
            clock
                .map(|c| {
                    c.demux_options
                        .with_probe(crate::stream_map::selection_probe(
                            &out_fmt,
                            &req.stream_maps,
                        ))
                })
                .unwrap_or_default(),
        )?;
        demuxer = prepare_image_input(reg, demuxer, req, req.stream_maps.is_empty(), &out_fmt)?;
        demuxer = crate::input_clock::video_probe::transcode_input(
            demuxer,
            req,
            clock.and_then(|c| c.demux_options.probe),
            &out_fmt,
        )?;
        let selected = if let Some(layouts) = req
            .ffmpeg_input_layouts
            .as_ref()
            .filter(|l| l.has_layout_override())
        {
            let mut header = demuxer.header().clone();
            layouts.apply_input(&mut header)?;
            transcode_tracks(req, &header, &out_fmt)?
        } else {
            transcode_tracks(req, demuxer.header(), &out_fmt)?
        };
        let mut copy_window = None;
        let mut copy_only = false;
        if let Some(clock) = clock.filter(|c| c.seek_us.is_some())
            && let Some(clip) = req.input_audio_clip
        {
            let header = demuxer.header();
            let mut audio = 0;
            copy_only = selected
                .iter()
                .all(|&(_, i)| match header.tracks[i].params.media_type() {
                    MediaType::Audio if !req.no_audio => {
                        let copy = req.audio_encoder(audio) == Some("copy");
                        audio += 1;
                        copy
                    }
                    MediaType::Video
                        if !req.no_video && muxer_supports_media(&out_fmt, MediaType::Video) =>
                    {
                        copy_video
                    }
                    _ => true,
                });
            copy_window = clock.position_input(demuxer.as_mut(), clip, copy_only)?;
        }
        let visible = demuxer.header().tracks.len();
        let mut aliases = Vec::new();
        let stores_edits = audio_edit_tracks(&out_fmt, &req.codec_options)?;
        let shifted = clock.is_some_and(|c| c.offset_us != 0);
        if !req.needs_output_sync(
            selected
                .iter()
                .map(|&(_, i)| demuxer.header().tracks[i].params.media_type()),
        ) && req.start_sec.is_none()
            && req.duration_sec.is_none()
            && !req.no_audio
            && demuxer
                .header()
                .tracks
                .iter()
                .any(|t| stores_edits(t, shifted))
        {
            let h = demuxer.header();
            let mut copy = std::collections::BTreeSet::new();
            let mut decode = std::collections::BTreeSet::new();
            for (ordinal, track) in selected
                .iter()
                .map(|&(_, i)| &h.tracks[i])
                .filter(|t| t.params.audio().is_some())
                .enumerate()
            {
                if !stores_edits(track, shifted) {
                    continue;
                }
                if req.audio_encoder(ordinal) == Some("copy") {
                    copy.insert(track.id.0);
                } else {
                    decode.insert(track.id.0);
                }
            }
            for &id in copy.intersection(&decode) {
                if let Some(port) = demuxer.add_stored_edit_track(TrackId(id))? {
                    aliases.push((id, port));
                }
            }
            for &id in copy.difference(&decode) {
                demuxer.preserve_track_edits(TrackId(id))?;
            }
        }
        let source_timing =
            crate::input_clock::SourceAudio::for_input(demuxer.header(), &out_fmt, visible, clock)?;
        let trim_clock = clock
            .map(|c| c.trim_clock(demuxer.header()))
            .unwrap_or_default();
        let demuxer = if let Some(c) = clock {
            c.apply(demuxer, selected.iter().map(|&(_, i)| i), copy_only)?
        } else {
            demuxer
        };
        let mut hdr = demuxer.header().clone();
        if let Some(layouts) = &req.ffmpeg_input_layouts {
            layouts.apply_input(&mut hdr)?;
        }
        let node = builder.add_demuxer(demuxer);
        for (id, port) in aliases {
            stored_ports.insert(id, (hdr.tracks[port].clone(), node, port));
        }
        hdr.tracks.truncate(visible);
        let ports = (0..hdr.tracks.len())
            .map(|port| crate::complex_audio::Port {
                node,
                port,
                format: hdr.format_name,
                timing: source_timing[port].clone(),
                decoded: false,
                input_clip: req.input_audio_clip,
                trim_clock,
                copy_window,
            })
            .collect();
        (hdr, ports, selected)
    };
    let mut out_header = ContainerHeader::new(muxer_desc.name);
    out_header.time_base = in_hdr.time_base;
    if req.preserve_all {
        out_header.metadata = in_hdr.metadata.clone();
        out_header.chapters = in_hdr.chapters.clone();
        out_header.attachments = in_hdr.attachments.clone();
    }
    for (k, v) in &req.tags {
        out_header.metadata.set(k, v);
    }
    if !req.chapters.is_empty() {
        out_header.chapters = req.chapters.clone();
    }

    let bounded_output = req.needs_output_sync(
        selected
            .iter()
            .map(|&(_, i)| in_hdr.tracks[i].params.media_type()),
    );
    let mut mux_inputs: Vec<PortContract> = Vec::new();
    let mut pending_mux_edges: Vec<(NodeId, usize)> = Vec::new();

    let mut encode_links = Vec::new();
    let mut flac_blocks = Vec::new();
    let pool = BufferPool::new();

    let trim_clip = build_clip_range_from_sec(req.start_sec, req.duration_sec)?;
    let mut clipped_copy = false;
    let mut clocks = MuxClocks::default();

    for (_, index) in selected {
        let in_track = &in_hdr.tracks[index];
        let src = &sources[index];
        let n_demux = src.node;
        let in_port = src.port;
        let trim_clip = if let Some(input) = src.copy_window {
            let shift = input.start.raw();
            let output = req.output_audio_clip;
            Some(wedeo::graph::ClipRange::from_ticks(
                shift.saturating_add(output.map_or(0, |o| o.start.raw())),
                input
                    .end
                    .raw()
                    .min(shift.saturating_add(output.map_or(i64::MAX / 2, |o| o.end.raw()))),
                input.time_base,
            ))
        } else if req.input_graph.is_some() {
            match (src.input_clip, req.output_audio_clip) {
                (Some(input), Some(output)) => Some(wedeo::graph::ClipRange::from_ticks(
                    input.start.raw().saturating_add(output.start.raw()),
                    input
                        .end
                        .raw()
                        .min(input.start.raw().saturating_add(output.end.raw())),
                    input.time_base,
                )),
                (input, output) => input.or(output),
            }
        } else {
            trim_clip
        };
        let ffmpeg_output_clip = src.copy_window.is_some()
            || req.ffmpeg_input_clock.is_some()
                && src.input_clip.is_none()
                && req.output_audio_clip.is_some();
        match in_track.params.media_type() {
            MediaType::Video => {
                let out_id = TrackId(out_header.tracks.len() as u32);
                let video_ordinal = out_header
                    .tracks
                    .iter()
                    .filter(|t| t.params.video().is_some())
                    .count();
                let video_limit = req
                    .frame_limit(out_id, "v", video_ordinal)
                    .or(req.frames_video);

                let in_pkt_contract = packet_contract_from_track(in_track);

                let filter = crate::stream_map::output_option(
                    &req.codec_options,
                    "filter",
                    out_id.0,
                    "v",
                    video_ordinal,
                );
                if copy_video && filter.is_some() {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        "video filtering requires decoding and encoding",
                    ));
                }
                if copy_video {
                    let mut out_track = copied_track(
                        in_track,
                        out_id,
                        src.format,
                        &out_fmt,
                        src.timing.copy_padding,
                    );
                    if src.format == "avi"
                        && matches!(out_fmt.as_str(), "mp4" | "mov" | "matroska" | "mkv")
                        && let StreamParams::Video(v) = &mut out_track.params
                        && v.extradata.first() != Some(&1)
                    {
                        match out_track.codec_id {
                            CodecId::H264 => {
                                v.extradata = wedeo::syntax::h264::avcc_from_annexb(&v.extradata)?;
                                (v.width, v.height) = v.crop.display_size(v.width, v.height);
                                v.crop = wedeo::CropRect::ZERO;
                            }
                            CodecId::Hevc => {
                                v.extradata = wedeo::syntax::hevc::build_hvcc(
                                    &wedeo::syntax::hevc::configuration_from_annexb(&v.extradata)?,
                                )?
                            }
                            _ => (),
                        }
                    }
                    let avi_visual = src.format == "avi"
                        && out_track.codec_id == CodecId::Mpeg4
                        && matches!(out_fmt.as_str(), "mkv" | "matroska" | "mp4" | "mov");
                    let unpack = avi_visual
                        || (out_track.codec_id == CodecId::Mpeg4
                            && crate::stream_map::output_option(
                                &req.codec_options,
                                "bsf",
                                out_id.0,
                                "v",
                                video_ordinal,
                            ) == Some("mpeg4_unpack_bframes"));
                    if unpack
                        && let StreamParams::Video(v) = &mut out_track.params
                        && let Some(at) = wedeo::syntax::mpeg4::packed_marker(&v.extradata)
                    {
                        v.extradata[at] = 0;
                    }
                    let (source_node, source_port) = if unpack {
                        let node = builder.add_node(Box::new(crate::avi_copy::AviVisualCopy::new(
                            in_pkt_contract.clone(),
                            avi_visual,
                        )));
                        builder.connect(n_demux, in_port, node, 0)?;
                        (node, 0)
                    } else {
                        (n_demux, in_port)
                    };
                    let pkt_contract =
                        packet_contract_for_mux(&out_fmt, &out_track, &in_pkt_contract);
                    let mut remap = PacketTransformNode::new(
                        format!("remap_copy(v:{})", out_id.0),
                        // The graph inserts the actual framing conversion before
                        // this timestamp/track remap when the source is Annex B.
                        pkt_contract.clone(),
                        pkt_contract.clone(),
                        out_id,
                    );
                    remap.max_packets = video_limit;
                    let frame_window = bounded_output.then(|| {
                        wedeo::graph::ClipRange::from_ticks(0, i64::MAX, wedeo::core::TIME_BASE_Q)
                    });
                    if let Some(clip) = trim_clip.or(frame_window) {
                        let ff_window = ffmpeg_output_clip || trim_clip.is_none();
                        clipped_copy |= ff_window;
                        remap.clip_copy(clip, &mut out_track, ff_window, src.format, &out_fmt, req);
                    } else if out_fmt == "ivf" && req.ffmpeg_input_clock.is_some() {
                        remap.unclipped_clock = Some(CopyMuxClock {
                            last_output: Timestamp::NONE,
                            mux_time_base: out_track.time_base,
                            allow_equal_dts: false,
                            exit_on_error: req.pcm_errors.is_some_and(|e| e.exit_on_error),
                        });
                    }
                    let n_remap = builder.add_node(Box::new(remap));
                    builder.connect(source_node, source_port, n_remap, 0)?;
                    mux_inputs.push(PortContract::Packet(pkt_contract));
                    pending_mux_edges.push((n_remap, 0));
                    out_header.tracks.push(out_track);
                    continue;
                }

                // Decode + optional filter + encode
                let vp = in_track.params.video().ok_or_else(|| {
                    Error::internal("transcode", "video track missing VideoStreamParams")
                })?;
                let initial;
                let vp = if let Some((width, height)) = vp.first_picture_size {
                    initial = VideoStreamParams {
                        width,
                        height,
                        ..vp.clone()
                    };
                    &initial
                } else {
                    vp
                };
                let dec_factory = reg.find_decoder(in_track.codec_id).ok_or_else(|| {
                    Error::not_found(
                        "transcode",
                        format!("no decoder for '{}'", in_track.codec_id.name()),
                    )
                })?;
                let mut dec_ctx = CodecContext::new(Arc::clone(&pool));
                dec_ctx.error_policy = policy;
                let decoder = dec_factory.open(in_track, dec_ctx)?;
                let decoder = crate::input_clock::movie_video_output(decoder, in_track);

                let out_codec_id = match req.video_codec.as_deref() {
                    Some(name) => CodecId::from_name(name).ok_or_else(|| {
                        Error::invalid_argument(
                            "transcode",
                            format!("unknown video codec '{name}'"),
                        )
                    })?,
                    None => {
                        if muxer_desc.default_video == CodecId::None {
                            return Err(Error::invalid_argument(
                                "transcode",
                                format!("format '{out_fmt}' has no default video codec"),
                            ));
                        }
                        muxer_desc.default_video
                    }
                };
                let enc_factory = reg.find_encoder(out_codec_id).ok_or_else(|| {
                    Error::not_found(
                        "transcode",
                        format!("no encoder for '{}'", out_codec_id.name()),
                    )
                })?;

                let mut dec_contract = VideoContract::new(vp.width, vp.height, vp.layout)
                    .with_color(vp.color)
                    .with_crop(vp.crop);
                if let Some(m) = vp.display_matrix {
                    dec_contract = dec_contract.with_display_matrix(m);
                }

                let display_size = vp.crop.display_size(vp.width, vp.height);
                let output_option = |key| {
                    crate::stream_map::output_option(
                        &req.codec_options,
                        key,
                        out_id.0,
                        "v",
                        video_ordinal,
                    )
                };
                // image2 MJPEG supplies full-range YUV. FFV1's planar output
                // defaults to limited range during FFmpeg format negotiation.
                let range = output_option("color_range").or_else(|| match out_codec_id {
                    CodecId::Mjpeg => Some("full"),
                    CodecId::Ffv1
                        if src.format == "image2"
                            && in_track.codec_id == CodecId::Mjpeg
                            && vp.layout.model == wedeo::core::ColorModel::Ycbcr
                            && vp.color.range == wedeo::core::ColorRange::Full
                            && req
                                .pixel_layout
                                .is_none_or(|l| l.model == wedeo::core::ColorModel::Ycbcr) =>
                    {
                        Some("limited")
                    }
                    _ => None,
                });
                let plan_scale = |layout| {
                    crate::scale::steps(
                        filter,
                        req.size,
                        output_option("sws_flags"),
                        vp,
                        layout,
                        range,
                    )
                };
                let requested_layout = req.pixel_layout.or_else(|| {
                    matches!(out_codec_id, CodecId::Mjpeg | CodecId::Av1)
                        .then(|| compatible_video_encoder_layout(out_codec_id, vp.layout))
                });
                let mut steps = plan_scale(requested_layout)?;
                let filtered_layout = steps.last().map_or(vp.layout, |s| s.layout);
                let (coded_tag, dst_layout) = if out_codec_id == CodecId::Prores {
                    let (tag, layout) = wedeo::prores_output_format(
                        req.pixel_layout.unwrap_or(filtered_layout),
                        output_option("profile"),
                        output_option("alpha_bits"),
                    )?;
                    if layout != filtered_layout {
                        steps = plan_scale(Some(layout))?;
                    }
                    (tag, layout)
                } else {
                    (
                        0,
                        req.pixel_layout.unwrap_or_else(|| {
                            compatible_video_encoder_layout(out_codec_id, filtered_layout)
                        }),
                    )
                };
                let (dst_w, dst_h) = steps.last().map_or(display_size, |step| step.size);
                let mut dst_color = vp.color;
                if let Some(last) = steps.last() {
                    dst_color.chroma_location = last.output_location;
                    dst_color.range = last.output_range;
                    dst_color.matrix = last.output_matrix;
                }
                dst_color =
                    wedeo::video_ops::planar::rgb::output_color(vp.layout, dst_layout, dst_color);
                // With gray input the scale planner already assumes full range and
                // can omit a no-op. Carry that range into the JPEG declaration.
                if out_codec_id == CodecId::Mjpeg
                    && dst_layout == PixelLayout::GRAY8
                    && dst_color.range == wedeo::core::ColorRange::Unspecified
                {
                    dst_color.range = wedeo::core::ColorRange::Full;
                }
                let mut enc_contract =
                    VideoContract::new(dst_w, dst_h, dst_layout).with_color(dst_color);
                if steps.is_empty()
                    && req.pixel_layout.is_none()
                    && let Some(m) = vp.display_matrix
                {
                    enc_contract = enc_contract.with_display_matrix(m);
                }

                let mut out_vp = VideoStreamParams::new(dst_w, dst_h, dst_layout);
                out_vp.color = dst_color;
                out_vp.sar = crate::scale::frame_sar(&steps, vp.sar);
                out_vp.avg_frame_rate = vp.avg_frame_rate;
                out_vp.bit_rate = if matches!(
                    out_codec_id,
                    CodecId::Ffv1 | CodecId::Webp | CodecId::WebpAnim
                ) {
                    if req.video_bitrate.is_some() {
                        return Err(Error::unsupported(
                            "lossless video encoder",
                            "lossless encoder does not accept a target bitrate",
                        ));
                    }
                    0
                } else if matches!(
                    out_codec_id,
                    CodecId::Jpeg2000
                        | CodecId::Av1
                        | CodecId::Mjpeg
                        | CodecId::Prores
                        | CodecId::Hevc
                        | CodecId::Vp8
                        | CodecId::Vp9
                ) {
                    req.video_bitrate.unwrap_or(0)
                } else {
                    req.video_bitrate.unwrap_or(vp.bit_rate)
                };
                if req.preserve_all && steps.is_empty() {
                    out_vp.display_matrix = vp.display_matrix;
                }

                let mut out_track = TrackDescriptor::new(
                    out_id,
                    out_codec_id,
                    in_track.time_base,
                    StreamParams::Video(out_vp),
                );
                if req.preserve_all {
                    out_track.language = in_track.language.clone();
                    out_track.disposition = in_track.disposition;
                    out_track.metadata = in_track.metadata.clone();
                }

                let enc_ctx = CodecContext::new(Arc::clone(&pool));
                out_track.codec_tag = coded_tag;
                let option_keys: &[&str] = match out_codec_id {
                    CodecId::Jpeg2000 => &[
                        "pred",
                        "format",
                        "prog",
                        "tile_width",
                        "tile_height",
                        "layer_rates",
                        "q",
                        "crf",
                        "sop",
                        "eph",
                        "profile",
                    ],
                    CodecId::Mjpeg => &["q", "jpeg_quality", "g", "bf", "crf", "preset", "profile"],
                    CodecId::Prores => &[
                        "q",
                        "mbs_per_slice",
                        "field_order",
                        "top",
                        "bits_per_mb",
                        "quant_mat",
                        "alpha_bits",
                        "vendor",
                        "flags",
                        "crf",
                        "preset",
                    ],
                    CodecId::Av1 => &["qp", "speed", "g", "still-picture", "lossless", "crf"],
                    CodecId::Webp | CodecId::WebpAnim => &["lossless", "crf", "qp", "quality"],
                    CodecId::Hevc | CodecId::Vp8 | CodecId::Vp9 => &[
                        "g",
                        "qp",
                        "bf",
                        "crf",
                        "lossless",
                        "preset",
                        "x265-params",
                        "tune",
                        "profile",
                        "maxrate",
                        "bufsize",
                    ],
                    _ => &[],
                };
                let mut options: Vec<_> = option_keys
                    .iter()
                    .filter_map(|&key| output_option(key).map(|value| (key, value)))
                    .collect();
                if out_fmt == "avif"
                    && out_codec_id == CodecId::Av1
                    && !options.iter().any(|(k, _)| *k == "still-picture")
                {
                    options.push(("still-picture", "1"));
                }
                let encoder = enc_factory.open_with_options(
                    &out_track,
                    enc_ctx,
                    PassMode::Single,
                    &options,
                )?;
                let extradata = encoder.extradata().to_vec();
                if let StreamParams::Video(ref mut vp_mut) = out_track.params {
                    vp_mut.extradata = extradata.clone();
                }

                let enc_pkt_contract = encoded_packet_contract(&out_fmt, out_codec_id, extradata);

                let decoder = if src.format == "hevc" {
                    crate::input_clock::hevc::PresentationClock::wrap(decoder, vp.avg_frame_rate)
                } else {
                    decoder
                };
                let n_dec = builder.add_decoder(
                    decoder,
                    in_pkt_contract,
                    PortContract::Video(dec_contract.clone()),
                );
                builder.connect(n_demux, in_port, n_dec, 0)?;

                let mut cur_node = n_dec;
                let cur_contract = dec_contract;

                if let Some(clip) = trim_clip {
                    // On AVI and MXF input FFmpeg applies -ss in the packet time base
                    // before trimming the decoded pictures.
                    let clip = if matches!(src.format, "avi" | "mxf")
                        && req
                            .ffmpeg_input_clock
                            .as_ref()
                            .is_some_and(|c| c.seek_us.is_some() && !c.copy_ts)
                    {
                        clip.rescale(in_track.time_base)
                    } else {
                        clip
                    };
                    let trim = TrimFilter::new(clip, true);
                    let rate = vp.avg_frame_rate;
                    let n_trim = if src.format == "image2"
                        && req.ffmpeg_input_clock.as_ref().is_some_and(|c| {
                            c.seek_us.is_some_and(|t| t >= 0) && !c.copy_ts && c.offset_us == 0
                        })
                        && req.output_audio_clip.is_none()
                        && req
                            .input_audio_clip
                            .is_some_and(|c| c.end.raw() == i64::MAX / 2)
                        && let Some(window) = crate::input_clock::image_sequence::SeekTrim::new(
                            clip,
                            in_track.time_base,
                        ) {
                        builder.add_video_filter("trim_video", cur_contract.clone(), window)?
                    } else if src.format == "mpeg"
                        && rate.num > 0
                        && rate.den > 0
                        && req
                            .ffmpeg_input_clock
                            .as_ref()
                            .is_some_and(|clock| clock.seek_us.is_some() && !clock.copy_ts)
                    {
                        builder.add_video_filter(
                            "trim_video",
                            cur_contract.clone(),
                            crate::input_clock::ProgramVideoTrim {
                                trim,
                                picture_tick: Rational::new(rate.den, rate.num),
                            },
                        )?
                    } else {
                        builder.add_video_filter("trim_video", cur_contract.clone(), trim)?
                    };
                    builder.connect(cur_node, 0, n_trim, 0)?;
                    cur_node = n_trim;
                }

                cur_node = crate::scale::attach(
                    &mut builder,
                    cur_node,
                    cur_contract,
                    &steps,
                    req.prefer_gpu,
                    crate::scale::Request {
                        expression: filter.map(str::to_owned),
                        size: req.size,
                        flags: output_option("sws_flags").map(str::to_owned),
                        range: range.map(str::to_owned),
                        // Round presentation times to the output rate discovered
                        // from the bounded elementary stream prefix.
                        elementary_clock: (in_track.codec_id == CodecId::Hevc
                            && src.format == "hevc")
                            .then(|| {
                                if vp.avg_frame_rate.is_valid() {
                                    vp.avg_frame_rate.invert()
                                } else {
                                    Rational::new(1, 25)
                                }
                            }),
                        strict: req.strict,
                    },
                )?;
                let contract = PortContract::Video(enc_contract);
                let n_enc =
                    builder.add_encoder(encoder, contract.clone(), enc_pkt_contract.clone());
                encode_links.push(crate::frame_limit::Link {
                    from: (cur_node, 0),
                    to: (n_enc, 0),
                    contract,
                    limit: video_limit,
                    size: Default::default(),
                });
                mux_inputs.push(PortContract::Packet(enc_pkt_contract));
                pending_mux_edges.push((n_enc, 0));
                out_header.tracks.push(out_track);
            }
            MediaType::Audio => {
                let out_id = TrackId(out_header.tracks.len() as u32);
                let in_pkt_contract = packet_contract_from_track(in_track);

                let ordinal = out_header
                    .tracks
                    .iter()
                    .filter(|t| t.params.audio().is_some())
                    .count();
                let audio_limit = req.frame_limit(out_id, "a", ordinal);
                let requested_bitrate = req.audio_bitrate(ordinal)?;
                let requested_codec = req.audio_encoder(ordinal);
                let copy_audio = requested_codec == Some("copy");
                let filter = crate::audio_filters::expression(&req.codec_options, ordinal);
                if copy_audio && filter.is_some() {
                    return Err(Error::invalid_argument(
                        "ffmpeg",
                        "audio filtering requires decoding and encoding",
                    ));
                }
                if copy_audio {
                    clocks.observe_copy(out_id, in_track.codec_id, src.format);
                    let (in_track, n_demux, in_port) = stored_ports
                        .get(&in_track.id.0)
                        .map_or((in_track, n_demux, in_port), |(t, n, p)| (t, *n, *p));
                    let in_pkt_contract = packet_contract_from_track(in_track);
                    let mut out_track = copied_track(
                        in_track,
                        out_id,
                        src.format,
                        &out_fmt,
                        src.timing.copy_padding,
                    );
                    let pkt_contract =
                        packet_contract_for_mux(&out_fmt, &out_track, &in_pkt_contract);
                    let mut remap = PacketTransformNode::new(
                        format!("remap_copy(a:{})", out_id.0),
                        in_pkt_contract,
                        pkt_contract.clone(),
                        out_id,
                    );
                    remap.max_packets = audio_limit;
                    remap.link_tags = LinkTags::new(req.preserve_all, &req.tags, &req.stream_tags);
                    let frame_window = bounded_output.then(|| {
                        wedeo::graph::ClipRange::from_ticks(0, i64::MAX, wedeo::core::TIME_BASE_Q)
                    });
                    if let Some(clip) = trim_clip.or(frame_window) {
                        let ff_window = ffmpeg_output_clip || trim_clip.is_none();
                        clipped_copy |= ff_window;
                        remap.clip_copy(clip, &mut out_track, ff_window, src.format, &out_fmt, req);
                    }
                    let n_remap = builder.add_node(Box::new(remap));
                    builder.connect(n_demux, in_port, n_remap, 0)?;
                    mux_inputs.push(PortContract::Packet(pkt_contract));
                    pending_mux_edges.push((n_remap, 0));
                    out_header.tracks.push(out_track);
                    continue;
                }

                let ap = in_track.params.audio().ok_or_else(|| {
                    Error::internal("transcode", "audio track missing AudioStreamParams")
                })?;
                let out_codec_id = match requested_codec {
                    Some(name) => CodecId::from_name(name).ok_or_else(|| {
                        Error::invalid_argument(
                            "transcode",
                            format!("unknown audio codec '{name}'"),
                        )
                    })?,
                    None => {
                        if muxer_desc.default_audio == CodecId::None {
                            return Err(Error::invalid_argument(
                                "transcode",
                                format!("format '{out_fmt}' has no default audio codec"),
                            ));
                        }
                        muxer_desc.default_audio
                    }
                };
                let enc_factory = reg.find_encoder(out_codec_id).ok_or_else(|| {
                    Error::not_found(
                        "transcode",
                        format!("no encoder for '{}'", out_codec_id.name()),
                    )
                })?;

                let mut dec_contract =
                    AudioContract::new(ap.format, ap.sample_rate, ap.channel_layout.clone());
                if ap.frame_size > 0 {
                    dec_contract = dec_contract.with_frame_size(Some(ap.frame_size));
                }

                let dst_sr = req.audio_rate(ordinal)?.unwrap_or_else(|| {
                    if out_codec_id == CodecId::Opus {
                        *wedeo::codecs::symphonia::opus_encoder::RATES
                            .iter()
                            .min_by_key(|r| r.abs_diff(ap.sample_rate))
                            .unwrap()
                    } else if out_codec_id == CodecId::Mp3 {
                        *wedeo::codecs::symphonia::mp3::RATES
                            .iter()
                            .min_by_key(|r| r.abs_diff(ap.sample_rate))
                            .unwrap()
                    } else if out_codec_id == CodecId::Mp2 {
                        *wedeo::codecs::symphonia::mp2::RATES
                            .iter()
                            .min_by_key(|r| r.abs_diff(ap.sample_rate))
                            .unwrap()
                    } else if matches!(out_codec_id, CodecId::Ac3 | CodecId::Eac3) {
                        wedeo::syntax::ac3::Config::nearest_rate(ap.sample_rate)
                    } else if out_codec_id == CodecId::Aac {
                        *wedeo::syntax::aac::MPEG4_AUDIO_SAMPLE_RATES[..13]
                            .iter()
                            .min_by_key(|r| r.abs_diff(ap.sample_rate))
                            .unwrap()
                    } else {
                        ap.sample_rate
                    }
                });
                let requested_layout = req.audio_layout(out_id.0 as usize, ordinal)?;
                let layout_specified = requested_layout.is_some();
                let dst_layout = requested_layout.unwrap_or_else(|| {
                    if matches!(out_codec_id, CodecId::Mp2 | CodecId::Mp3)
                        && ap.channel_layout.nb_channels > 2
                    {
                        ChannelLayout::stereo()
                    } else if matches!(out_codec_id, CodecId::Ac3 | CodecId::Eac3)
                        && ap.channel_layout.nb_channels > 6
                    {
                        ChannelLayout::from_wav_channel_mask(0x60f)
                    } else {
                        ap.channel_layout.clone()
                    }
                });
                let dst_layout = if out_codec_id == CodecId::Alac {
                    wedeo::syntax::alac::encoder_layout(&dst_layout)
                } else {
                    dst_layout
                };
                let mut dst_fmt = if matches!(out_codec_id, CodecId::Flac | CodecId::Alac)
                    && ap.format.packed() == SampleFormat::S32
                    && (1..=16).contains(&ap.bits_per_coded_sample)
                {
                    SampleFormat::S16
                } else {
                    compatible_audio_encoder_format(out_codec_id, ap.format)
                };
                let flac_precision = (out_codec_id == CodecId::Flac
                    && req.ffmpeg_input_clock.is_some())
                .then(|| {
                    crate::flac_output::Precision::parse(
                        &req.codec_options,
                        out_id,
                        ordinal,
                        dst_layout.nb_channels,
                    )
                })
                .transpose()?;
                let requested_format =
                    if out_codec_id == CodecId::Opus && req.ffmpeg_input_clock.is_some() {
                        crate::stream_map::packed_sample_format(
                            &req.codec_options,
                            out_id,
                            ordinal,
                            dst_layout.nb_channels,
                            &[SampleFormat::S16, SampleFormat::F32],
                        )?
                    } else {
                        flac_precision.as_ref().and_then(|p| p.format)
                    };
                if let Some(format) = requested_format {
                    dst_fmt = format;
                }
                let wav_adpcm = matches!(out_codec_id, CodecId::AdpcmImaWav | CodecId::AdpcmMs);
                let dst_layout = if wav_adpcm && !layout_specified && dst_layout.nb_channels > 1 {
                    ChannelLayout::stereo()
                } else {
                    dst_layout
                };
                let mut enc_contract = AudioContract::new(dst_fmt, dst_sr, dst_layout.clone());

                let mut cur_node = if src.decoded {
                    n_demux
                } else {
                    let dec_factory = reg.find_decoder(in_track.codec_id).ok_or_else(|| {
                        Error::not_found(
                            "transcode",
                            format!("no decoder for '{}'", in_track.codec_id.name()),
                        )
                    })?;
                    let mut ctx = CodecContext::new(Arc::clone(&pool));
                    ctx.error_policy = policy;
                    let decoder = if req.ffmpeg_input_clock.is_some() {
                        src.timing.open_decoder(dec_factory, in_track, ctx)?
                    } else {
                        dec_factory.open(in_track, ctx)?
                    };
                    let decoder =
                        crate::pcm_errors::for_decoder(decoder, in_track.codec_id, req.pcm_errors);
                    let n_dec = builder.add_sample_clocked_decoder_at(
                        decoder,
                        in_pkt_contract,
                        dec_contract.clone(),
                        src.trim_clock.decoder_origin_us,
                    );
                    builder.connect(n_demux, in_port, n_dec, 0)?;
                    n_dec
                };
                if let Some(clip) = src.input_clip {
                    let n = builder.add_audio_filter(
                        "trim_audio_input",
                        dec_contract.clone(),
                        src.trim_clock.filter(clip),
                    )?;
                    builder.connect(cur_node, 0, n, 0)?;
                    cur_node = n;
                }
                let mut filtered_format = ap.format;
                if let Some(expr) = filter {
                    let (node, contract) = crate::audio_filters::attach(
                        &mut builder,
                        cur_node,
                        ap,
                        std::slice::from_ref(&enc_contract),
                        expr,
                        req.output_audio_clip
                            .and_then(|clip| clip.end.get())
                            .filter(|&n| n < i64::MAX / 2)
                            .map(|n| n as f64 / 1_000_000.),
                        &pool,
                    )?;
                    cur_node = node;
                    filtered_format = contract.format;
                    if matches!(out_codec_id, CodecId::Flac | CodecId::Alac)
                        && requested_format.is_none()
                        && filtered_format.packed() != ap.format.packed()
                    {
                        dst_fmt = compatible_audio_encoder_format(out_codec_id, filtered_format);
                        enc_contract.format = dst_fmt;
                    }
                }
                let mut out_ap = AudioStreamParams::new(dst_sr, dst_fmt, dst_layout);
                out_ap.bit_rate = requested_bitrate.unwrap_or(ap.bit_rate);
                let aac_config;
                let mut mp3_config;
                let opus_config;
                let vorbis_config;
                let enc_factory: &dyn wedeo::core::EncoderFactory = if out_codec_id == CodecId::Opus
                {
                    opus_config =
                        wedeo::codecs::symphonia::opus_encoder::Config::from_stream_options(
                            &req.codec_options,
                            out_id.0 as usize,
                            ordinal,
                        )?;
                    opus_config.configure(&mut out_ap, requested_bitrate.unwrap_or(0))?;
                    &opus_config
                } else if out_codec_id == CodecId::Aac {
                    aac_config =
                        wedeo::codecs::symphonia::aac_encoder::Factory::from_stream_options(
                            &req.codec_options,
                            out_id.0 as usize,
                            ordinal,
                        )?
                        .with_adts(
                            out_fmt == "adts"
                                || (out_fmt == "mpegts"
                                    && wedeo::formats::ts::write::uses_adts(&req.codec_options)?),
                        );
                    aac_config.configure(&mut out_ap, requested_bitrate.unwrap_or(0))?;
                    &aac_config
                } else if out_codec_id == CodecId::Mp3 {
                    mp3_config = wedeo::codecs::symphonia::mp3::Config::from_stream_options(
                        &req.codec_options,
                        out_id.0 as usize,
                        ordinal,
                    )?;
                    mp3_config.configure(&mut out_ap, requested_bitrate.unwrap_or(0))?;
                    &mp3_config
                } else if out_codec_id == CodecId::Vorbis {
                    let quality = req
                        .codec_options
                        .iter()
                        .rev()
                        .find(|(k, _)| matches!(k.as_str(), "q:a" | "qscale:a"))
                        .map(|(_, s)| s.parse::<f32>())
                        .transpose()
                        .map_err(|_| Error::invalid_argument("vorbis", "invalid quality"))?;
                    vorbis_config = wedeo::codecs::symphonia::vorbis_encoder::Config { quality };
                    out_ap.bit_rate = requested_bitrate.unwrap_or(0);
                    &vorbis_config
                } else {
                    enc_factory
                };
                if wav_adpcm {
                    let opt = |key: &str| {
                        req.codec_options
                            .iter()
                            .rev()
                            .find(|(name, _)| name.trim_end_matches(":a") == key)
                            .map(|(_, v)| v.as_str())
                    };
                    let size = opt("block_size")
                        .unwrap_or("1024")
                        .parse()
                        .map_err(|_| Error::invalid_argument("adpcm", "invalid block_size"))?;
                    wedeo::syntax::adpcm::WavBlock::configure_encoder(
                        out_codec_id,
                        &mut out_ap,
                        size,
                    )?;
                }
                if out_codec_id == CodecId::Mp2 {
                    wedeo::codecs::symphonia::mp2::configure(
                        &mut out_ap,
                        requested_bitrate.unwrap_or(0),
                    )?;
                }
                if matches!(out_codec_id, CodecId::Ac3 | CodecId::Eac3) {
                    let requested =
                        u32::try_from(requested_bitrate.unwrap_or(0)).map_err(|_| {
                            Error::invalid_argument("transcode", "invalid AC-3 bit rate")
                        })?;
                    let cfg = wedeo::syntax::ac3::Config::for_encode(
                        dst_sr,
                        &out_ap.channel_layout,
                        requested,
                    )?;
                    out_ap.bit_rate = i64::from(cfg.bitrate());
                    out_ap.frame_size = if out_codec_id == CodecId::Eac3 {
                        if requested != 0 {
                            out_ap.bit_rate = i64::from(requested);
                        }
                        wedeo::syntax::ac3::EnhancedHeader::encode_geometry(
                            dst_sr,
                            out_ap.bit_rate as u32,
                        )?
                        .0 as u32
                            * 256
                    } else {
                        1536
                    };
                    out_ap.initial_padding = 256;
                }
                if out_codec_id == CodecId::Alac {
                    out_ap.bits_per_coded_sample =
                        if dst_fmt == SampleFormat::S16 { 16 } else { 24 };
                    out_ap.frame_size = 4096;
                }
                if out_codec_id == CodecId::WavPack {
                    out_ap.bits_per_coded_sample = if dst_sr == ap.sample_rate
                        && out_ap.channel_layout == ap.channel_layout
                        && dst_fmt == SampleFormat::S32
                        && (matches!(in_track.codec_id, CodecId::PcmS24le | CodecId::PcmS24be)
                            || (in_track.codec_id == CodecId::WavPack
                                && ap.bits_per_coded_sample == 24))
                    {
                        24
                    } else {
                        (dst_fmt.bytes_per_sample() * 8) as u32
                    };
                }

                let flac_config;
                let mut enc_factory = enc_factory;
                if out_codec_id == CodecId::Flac {
                    out_ap.bits_per_coded_sample = if let Some(precision) = &flac_precision {
                        let decoded_format = if ap.format.packed() == SampleFormat::S32
                            && (1..=16).contains(&ap.bits_per_coded_sample)
                        {
                            SampleFormat::S16
                        } else {
                            ap.format
                        };
                        let source_bits = if filter
                            .is_none_or(crate::audio_filters::preserves_sample_bits)
                            && ap.sample_rate == dst_sr
                            && ap.channel_layout == out_ap.channel_layout
                            && decoded_format == dst_fmt
                        {
                            ap.bits_per_coded_sample
                        } else {
                            0
                        };
                        precision.coded_bits(dst_fmt, source_bits)
                    } else {
                        match dst_fmt {
                            SampleFormat::S16 => 16,
                            _ if filtered_format.packed() == SampleFormat::F32
                                || filtered_format.packed() == SampleFormat::F64
                                || matches!(
                                    in_track.codec_id,
                                    CodecId::PcmS24le | CodecId::PcmS24be
                                )
                                || (1..=24).contains(&ap.bits_per_coded_sample) =>
                            {
                                24
                            }
                            _ => 32,
                        }
                    };
                    out_ap.frame_size =
                        crate::flac_output::frame_size(&req.codec_options, out_id.0, ordinal)?;
                    if out_ap.frame_size == 0 {
                        let hint = if dst_sr == ap.sample_rate {
                            in_track.first_pcm_packet_samples.unwrap_or(ap.frame_size)
                        } else {
                            0
                        };
                        out_ap.frame_size = wedeo::syntax::flac::encoder_block_size(
                            dst_sr,
                            out_ap.bits_per_coded_sample,
                            hint,
                        );
                        let choice = Arc::new(std::sync::OnceLock::new());
                        flac_config = wedeo::codecs::symphonia::flac_encoder::Factory {
                            first_block: Some(choice.clone()),
                        };
                        flac_blocks.push((out_id, choice));
                        enc_factory = &flac_config;
                    }
                }
                // The encoder emits on the output sample clock. Carrying a
                // Matroska input's millisecond clock here rounds the MP4 edit.
                let mut out_track = TrackDescriptor::new(
                    out_id,
                    out_codec_id,
                    Rational::new(1, dst_sr as i32),
                    StreamParams::Audio(out_ap),
                );
                if req.preserve_all {
                    out_track.language = in_track.language.clone();
                    out_track.disposition = in_track.disposition;
                    out_track.metadata = in_track.metadata.clone();
                }

                let enc_ctx = CodecContext::new(Arc::clone(&pool));
                let mut encoder = if out_codec_id == CodecId::Alac
                    && let Some((_, level)) = req.codec_options.iter().rev().find(|(k, _)| {
                        matches!(k.as_str(), "compression_level" | "compression_level:a")
                    }) {
                    let level = level.parse().map_err(|_| {
                        Error::invalid_argument("alac", "expected an integer compression level")
                    })?;
                    enc_factory.open_with_compression_level(
                        &out_track,
                        enc_ctx,
                        PassMode::Single,
                        level,
                    )?
                } else {
                    enc_factory.open(&out_track, enc_ctx, PassMode::Single)?
                };
                if (wav_adpcm || out_codec_id == CodecId::AdpcmImaQt)
                    && let Some((_, value)) = req
                        .codec_options
                        .iter()
                        .rev()
                        .find(|(k, _)| matches!(k.as_str(), "trellis" | "trellis:a"))
                {
                    let depth = value
                        .parse()
                        .map_err(|_| Error::invalid_argument("adpcm", "invalid trellis depth"))?;
                    encoder.set_trellis(depth)?;
                }
                // Filters, clips and resampling can change the submitted sample count.
                if out_fmt == "mp4"
                    && !bounded_output
                    && !src.decoded
                    && ap.sample_rate == dst_sr
                    && req.input_graph.is_none()
                    && src.input_clip.is_none()
                    && req.output_audio_clip.is_none()
                    && trim_clip.is_none()
                    && filter.is_none()
                    && let Some(wedeo::core::AudioExtent::Pcm(samples)) = in_track.audio_extent
                {
                    out_track.audio_extent = encoder
                        .gapless_for_input(samples)
                        .map(wedeo::core::AudioExtent::Encoded);
                }
                let extradata = encoder.extradata().to_vec();
                if let StreamParams::Audio(ref mut ap_mut) = out_track.params {
                    if out_codec_id == CodecId::Vorbis {
                        let headers = wedeo::syntax::vorbis::Headers::parse(&extradata)?;
                        ap_mut.initial_padding = (1u32 << (headers.ident[28] & 15)) / 2;
                        ap_mut.frame_size = 64;
                    }
                    ap_mut.extradata = extradata.clone();
                }
                let enc_pkt_contract = encoded_packet_contract(&out_fmt, out_codec_id, extradata);

                let output_clip = if src.input_clip.is_some() || req.output_audio_clip.is_some() {
                    req.output_audio_clip
                } else {
                    trim_clip
                };
                if let Some(clip) = output_clip {
                    let n_trim = builder.add_audio_filter(
                        "trim_audio",
                        if req.output_audio_clip.is_some() {
                            enc_contract.clone()
                        } else {
                            dec_contract.clone()
                        },
                        crate::input_clock::recording_trim(
                            clip,
                            if req.output_audio_clip.is_some() && !req.ffmpeg_output_seek {
                                crate::input_clock::TrimMode::OutputDuration
                            } else {
                                crate::input_clock::TrimMode::Rebase
                            },
                            crate::input_clock::EncoderBlockSize {
                                configured: out_track.params.audio().map_or(0, |a| a.frame_size),
                                first_block: flac_blocks
                                    .last()
                                    .filter(|(id, _)| *id == out_id)
                                    .map(|(_, block)| block.clone()),
                            },
                        ),
                    )?;
                    builder.connect(cur_node, 0, n_trim, 0)?;
                    cur_node = n_trim;
                }

                if in_track.codec_id == CodecId::WavPack && src.format != "wv" {
                    let bridge = builder.add_probed_audio_ops(
                        dec_contract.clone(),
                        enc_contract.clone(),
                        req.strict
                            || (out_codec_id == CodecId::WavPack
                                && dst_sr == ap.sample_rate
                                && enc_contract.channel_layout == dec_contract.channel_layout),
                    )?;
                    builder.connect(cur_node, 0, bridge, 0)?;
                    cur_node = bridge;
                }
                let block_size = crate::input_clock::EncoderBlockSize {
                    configured: out_track.params.audio().map_or(0, |a| a.frame_size),
                    first_block: flac_blocks
                        .last()
                        .filter(|(id, _)| *id == out_id)
                        .map(|(_, size)| size.clone()),
                };
                let contract = PortContract::Audio(enc_contract);
                let n_enc =
                    builder.add_encoder(encoder, contract.clone(), enc_pkt_contract.clone());
                encode_links.push(crate::frame_limit::Link {
                    from: (cur_node, 0),
                    to: (n_enc, 0),
                    contract,
                    limit: audio_limit,
                    size: block_size,
                });
                mux_inputs.push(PortContract::Packet(enc_pkt_contract));
                pending_mux_edges.push((n_enc, 0));
                out_header.tracks.push(out_track);
            }
            MediaType::Subtitle
                if req.preserve_all && muxer_supports_media(&out_fmt, MediaType::Subtitle) =>
            {
                let out_id = TrackId(out_header.tracks.len() as u32);
                let in_pkt_contract = packet_contract_from_track(in_track);
                let mut out_track = in_track.clone();
                out_track.id = out_id;
                let mut remap = PacketTransformNode::new(
                    format!("remap_sub({})", out_id.0),
                    in_pkt_contract.clone(),
                    in_pkt_contract.clone(),
                    out_id,
                );
                if let Some(clip) = trim_clip {
                    remap.trim = Some((clip, true));
                }
                let n_remap = builder.add_node(Box::new(remap));
                builder.connect(n_demux, in_port, n_remap, 0)?;
                mux_inputs.push(PortContract::Packet(in_pkt_contract));
                pending_mux_edges.push((n_remap, 0));
                out_header.tracks.push(out_track);
            }
            _ => {}
        }
    }

    if out_header.tracks.is_empty() {
        return Err(Error::invalid_argument(
            "transcode",
            format!("no compatible tracks selected for output format '{out_fmt}'"),
        ));
    }

    let complete_copy = !bounded_output
        && req.start_sec.is_none()
        && req.duration_sec.is_none()
        && req.input_audio_clip.is_none()
        && req.input_graph.is_none()
        && req.audio_encoder(0) == Some("copy")
        && (copy_video || out_header.tracks.iter().all(|t| t.params.video().is_none()));
    retain_gapless_copy(
        &mut out_header,
        complete_copy,
        req.ffmpeg_input_clock.iter(),
        &req.codec_options,
    );
    if req.ffmpeg_input_clock.is_some() {
        crate::stream_map::apply_dispositions(&mut out_header, &req.codec_options)?;
    }
    apply_ogg_stream_tags(&mut out_header, &req.stream_tags)?;
    let sink: Box<dyn ByteSink> = match destination {
        Destination::File => Box::new(FileSink::create(&req.output)?),
        Destination::Stdout => Box::new(std::io::BufWriter::new(std::io::stdout())),
        Destination::Explain => Box::new(MemorySink::new()),
    };
    clocks.exit_on_error = req.pcm_errors.is_some_and(|errors| errors.exit_on_error);
    clocks.limited_encoders = if bounded_output {
        out_header
            .tracks
            .iter()
            .filter(|t| t.params.audio().is_some())
            .enumerate()
            .filter(|(i, t)| {
                matches!(t.codec_id, CodecId::Mp3 | CodecId::Aac | CodecId::Vorbis)
                    && req.audio_encoder(*i) != Some("copy")
            })
            .map(|(_, t)| t.id)
            .collect()
    } else {
        Vec::new()
    };
    let muxer = configured_muxer(
        muxer_factory,
        &out_fmt,
        &req.codec_options,
        sink,
        req.ffmpeg_input_clock.is_some(),
        clipped_copy,
        clocks,
    )?;
    let muxer = crate::flac_output::muxer(muxer, flac_blocks, &out_header, &req.codec_options)?;
    let track_count = out_header.tracks.len();
    let mixed_copy = encode_links.len() < track_count;
    let empty_output = encode_links.iter().any(|l| l.limit == Some(0));
    if req.ffmpeg_input_clock.is_some() {
        crate::frame_limit::connect(&mut builder, encode_links, req.shortest, req.sync_buffer_us)?;
    } else {
        // The native --frames option has always limited video independently.
        for link in encode_links {
            crate::frame_limit::connect(&mut builder, vec![link], false, req.sync_buffer_us)?;
        }
    }
    if (mixed_copy || empty_output) && bounded_output {
        let mut audio = 0;
        let mut video = 0;
        let limits: Vec<_> = out_header
            .tracks
            .iter()
            .map(|t| match t.params.media_type() {
                MediaType::Audio => {
                    let n = req.frame_limit(t.id, "a", audio);
                    audio += 1;
                    n
                }
                MediaType::Video => {
                    let n = req.frame_limit(t.id, "v", video).or(req.frames_video);
                    video += 1;
                    n
                }
                _ => None,
            })
            .collect();
        let n_mux = builder.add_muxer(muxer, out_header, mux_inputs.clone());
        let links = pending_mux_edges
            .into_iter()
            .zip(mux_inputs)
            .zip(limits)
            .enumerate()
            .map(
                |(port, ((from, contract), limit))| crate::frame_limit::Link {
                    from,
                    to: (n_mux, port),
                    contract,
                    limit,
                    size: Default::default(),
                },
            )
            .collect();
        crate::frame_limit::connect(&mut builder, links, req.shortest, req.sync_buffer_us)?;
    } else {
        let n_mux = builder.add_muxer(muxer, out_header, mux_inputs);
        for (to_port, (from_node, from_port)) in pending_mux_edges.into_iter().enumerate() {
            builder.connect(from_node, from_port, n_mux, to_port)?;
        }
    }

    let mut compile_opts = CompileOpts::default()
        .with_strict(req.strict)
        .with_preserve_all(req.preserve_all);
    if compile_only && req.prefer_gpu {
        compile_opts = compile_opts.with_prefer_gpu(Some(wedeo::GpuDeviceId(0)));
    }

    let (graph, mut plan) = builder.compile(compile_opts)?;
    plan.gpu_warnings.extend(gpu_warning);
    Ok((graph, plan, out_fmt, track_count))
}

pub(crate) fn build_clip_range_from_sec(
    start_sec: Option<f64>,
    duration_sec: Option<f64>,
) -> Result<Option<wedeo::graph::ClipRange>> {
    if start_sec.is_none() && duration_sec.is_none() {
        return Ok(None);
    }
    let tb = Rational::new(1, 1_000_000);
    let s_us = (start_sec.unwrap_or(0.0).max(0.0) * 1_000_000.0).round() as i64;
    let e_us = match duration_sec {
        Some(d) => {
            if d < 0.0 {
                return Err(Error::invalid_argument(
                    "transcode",
                    "duration (-t) must be nonnegative",
                ));
            }
            s_us.saturating_add((d * 1_000_000.0).round() as i64)
        }
        None => i64::MAX / 2,
    };
    let clip = wedeo::graph::ClipRange::from_ticks(s_us, e_us, tb);
    if e_us != s_us {
        clip.validate()?;
    }
    Ok(Some(clip))
}

// ============================================================================
// 4. CutReq -> RunReport (powered by wedeo_graph::timeline)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CutMode {
    Keyframe,
    #[default]
    Smart,
    Reencode,
}

impl CutMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "keyframe" | "copy" => Ok(Self::Keyframe),
            "smart" => Ok(Self::Smart),
            "reencode" | "re-encode" => Ok(Self::Reencode),
            other => Err(Error::invalid_argument(
                "cut",
                format!("unknown cut mode '{other}'; expected keyframe|smart|reencode"),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CutReq {
    pub input: String,
    pub output: String,
    pub from_sec: f64,
    pub to_sec: f64,
    pub mode: CutMode,
    pub format: Option<String>,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub strict: bool,
    pub preserve_all: bool,
    pub overwrite: bool,
}

impl CutReq {
    pub fn new(
        input: impl Into<String>,
        output: impl Into<String>,
        from_sec: f64,
        to_sec: f64,
    ) -> Self {
        Self {
            input: input.into(),
            output: output.into(),
            from_sec,
            to_sec,
            mode: CutMode::Smart,
            format: None,
            video_codec: None,
            audio_codec: None,
            strict: false,
            preserve_all: true,
            overwrite: false,
        }
    }

    pub fn from_json(v: &JsonValue) -> Result<Self> {
        let input = v
            .get("input")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid_argument("cut", "missing string field 'input'"))?
            .to_string();
        let output = v
            .get("output")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid_argument("cut", "missing string field 'output'"))?
            .to_string();
        let from_sec = v
            .get("from_sec")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| Error::invalid_argument("cut", "missing numeric field 'from_sec'"))?;
        let to_sec = v
            .get("to_sec")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| Error::invalid_argument("cut", "missing numeric field 'to_sec'"))?;
        let mode = match v.get("mode").and_then(JsonValue::as_str) {
            Some(m) => CutMode::parse(m)?,
            None => CutMode::Smart,
        };
        let mut req = Self::new(input, output, from_sec, to_sec);
        req.mode = mode;
        req.format = v
            .get("format")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        req.video_codec = v
            .get("video_codec")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        req.audio_codec = v
            .get("audio_codec")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        req.strict = v
            .get("strict")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        req.preserve_all = v
            .get("preserve_all")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        req.overwrite = v
            .get("overwrite")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        Ok(req)
    }
}

pub fn run_cut(reg: &Registry, req: &CutReq) -> Result<RunReport> {
    if req.from_sec < 0.0 || req.to_sec <= req.from_sec {
        return Err(Error::invalid_argument(
            "cut",
            "cut range requires 0 <= from < to",
        ));
    }
    check_overwrite(&req.output, req.overwrite)?;

    let policy = if req.strict {
        ErrorPolicy::Strict
    } else {
        ErrorPolicy::Resilient
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if std::fs::metadata(&req.input).is_ok_and(|m| m.file_type().is_fifo()) {
            return Err(Error::not_seekable(
                "cut",
                "the keyframe scan requires a reusable input file",
            ));
        }
    }

    // Index keyframes on the input file for SmartCutPlan
    let mut scan_demuxer = open_demuxer_path(reg, &req.input, policy)?;
    let in_hdr = scan_demuxer.header().clone();
    let video_track = in_hdr
        .tracks
        .iter()
        .find(|t| t.params.media_type() == MediaType::Video)
        .cloned();

    let us_tb = Rational::new(1, 1_000_000);
    let mut keyframes = Vec::new();
    let mut stream_end = Timestamp::NONE;
    if let Some(ref vt) = video_track {
        let tb = if vt.time_base.is_valid() {
            vt.time_base
        } else {
            us_tb
        };
        if vt.duration > 0 {
            let dur_us = rescale_q(vt.duration, tb, us_tb);
            stream_end = Timestamp::new(dur_us);
        }
        if let Some(hdr_dur) = in_hdr.duration
            && hdr_dur > 0
            && in_hdr.time_base.is_valid()
        {
            let dur_us = rescale_q(hdr_dur, in_hdr.time_base, us_tb);
            stream_end = Timestamp::new(stream_end.get().map_or(dur_us, |c| c.max(dur_us)));
        }
        let mut last_kf_pts: Option<i64> = None;
        loop {
            match scan_demuxer.read_packet()? {
                RecvStatus::Ready(pkt) => {
                    if pkt.track_id == vt.id {
                        let pts = pkt.pts.get().or_else(|| pkt.dts.get());
                        if let Some(p) = pts {
                            let pkt_tb = if pkt.time_base.is_valid() {
                                pkt.time_base
                            } else {
                                tb
                            };
                            let end_p = p.saturating_add(pkt.duration.max(1));
                            let end_us = rescale_q(end_p, pkt_tb, us_tb);
                            stream_end = Timestamp::new(
                                stream_end.get().map_or(end_us, |cur| cur.max(end_us)),
                            );
                            if pkt.flags.contains(PacketFlags::KEY)
                                && last_kf_pts.is_none_or(|prev| p > prev)
                            {
                                keyframes.push(wedeo::graph::KeyframeEntry::new(
                                    Timestamp::new(p),
                                    pkt.dts,
                                    pkt.pos,
                                    pkt_tb,
                                ));
                                last_kf_pts = Some(p);
                            }
                        }
                    }
                }
                RecvStatus::NeedMore => continue,
                RecvStatus::Eof => break,
            }
        }
    }

    let clip = wedeo::graph::ClipRange::from_ticks(
        (req.from_sec * 1_000_000.0).round() as i64,
        (req.to_sec * 1_000_000.0).round() as i64,
        us_tb,
    );
    clip.validate()?;

    let mut smart_plan_opt: Option<wedeo::graph::SmartCutPlan> = None;
    let mut segment_notes: Vec<String> = Vec::new();
    if !keyframes.is_empty() {
        let plan = wedeo::graph::SmartCutPlan::compute(clip, &keyframes, stream_end)?;
        for seg in &plan.segments {
            segment_notes.push(format!("{seg:?}"));
        }
        smart_plan_opt = Some(plan);
    }

    match req.mode {
        CutMode::Reencode => {
            let mut tr = TranscodeReq::new(&req.input, &req.output);
            tr.format = req.format.clone();
            tr.video_codec = req.video_codec.clone();
            tr.audio_codec = req.audio_codec.clone();
            tr.start_sec = Some(req.from_sec);
            tr.duration_sec = Some(req.to_sec - req.from_sec);
            tr.strict = req.strict;
            tr.preserve_all = req.preserve_all;
            tr.overwrite = req.overwrite;
            let mut report = run_transcode(reg, &tr)?;
            report.operation = "cut(reencode)".to_string();
            report.smart_cut_segments = segment_notes;
            Ok(report)
        }
        CutMode::Keyframe => {
            let snapped_clip = if let Some(ref sp) = smart_plan_opt
                && let Some(wedeo::graph::GopSegment::ReencodeHead {
                    decode_from,
                    time_base,
                    ..
                }) = sp.head()
            {
                let snapped_start =
                    rescale_q(decode_from.raw(), *time_base, us_tb).min(clip.start.raw());
                wedeo::graph::ClipRange::from_ticks(snapped_start, clip.end.raw(), us_tb)
            } else {
                clip
            };
            let mut tr = TranscodeReq::new(&req.input, &req.output);
            tr.format = req.format.clone();
            tr.video_codec = Some("copy".to_string());
            tr.audio_codec = Some("copy".to_string());
            tr.start_sec = snapped_clip.start.to_seconds(us_tb);
            tr.duration_sec = snapped_clip.duration().map(|d| d as f64 / 1_000_000.0);
            tr.strict = req.strict;
            tr.preserve_all = req.preserve_all;
            tr.overwrite = req.overwrite;
            let mut report = run_transcode(reg, &tr)?;
            report.operation = "cut(keyframe)".to_string();
            report.smart_cut_segments = segment_notes;
            Ok(report)
        }
        CutMode::Smart => {
            let need_reencode_edges = smart_plan_opt
                .as_ref()
                .is_some_and(|p| p.head().is_some() || p.tail().is_some());
            let same_codec_ok = video_track.as_ref().is_some_and(|vt| {
                req.video_codec
                    .as_deref()
                    .is_none_or(|c| c == "copy" || CodecId::from_name(c) == Some(vt.codec_id))
            });

            if !need_reencode_edges && same_codec_ok {
                let mut tr = TranscodeReq::new(&req.input, &req.output);
                tr.format = req.format.clone();
                tr.video_codec = Some("copy".to_string());
                tr.audio_codec = Some("copy".to_string());
                tr.start_sec = Some(req.from_sec);
                tr.duration_sec = Some(req.to_sec - req.from_sec);
                tr.strict = req.strict;
                tr.preserve_all = req.preserve_all;
                tr.overwrite = req.overwrite;
                let mut report = run_transcode(reg, &tr)?;
                report.operation = "cut(smart-copy)".to_string();
                report.smart_cut_segments = segment_notes;
                return Ok(report);
            }

            if let Some(vt) = video_track.as_ref()
                && let Some(smart_plan) = smart_plan_opt.as_ref()
                && reg.find_encoder(vt.codec_id).is_some()
                && req
                    .video_codec
                    .as_deref()
                    .is_none_or(|c| CodecId::from_name(c) == Some(vt.codec_id))
            {
                return run_mixed_smart_cut(reg, req, vt, smart_plan, segment_notes, policy);
            }

            if req.strict {
                return Err(Error::unsupported(
                    "cut",
                    "strict smart cut requires a matching-codec encoder for head/tail GOPs",
                ));
            }

            let mut tr = TranscodeReq::new(&req.input, &req.output);
            tr.format = req.format.clone();
            tr.video_codec = req.video_codec.clone();
            tr.audio_codec = req.audio_codec.clone();
            tr.start_sec = Some(req.from_sec);
            tr.duration_sec = Some(req.to_sec - req.from_sec);
            tr.strict = false;
            tr.preserve_all = req.preserve_all;
            tr.overwrite = req.overwrite;
            let mut report = run_transcode(reg, &tr)?;
            report.operation = "cut(smart-reencode)".to_string();
            report.conversion_notes.push(
                "smart cut fell back to full-clip re-encode (no same-codec encoder for head/tail GOP)"
                    .to_string(),
            );
            report.smart_cut_segments = segment_notes;
            Ok(report)
        }
    }
}

fn run_mixed_smart_cut(
    reg: &Registry,
    req: &CutReq,
    video_track: &TrackDescriptor,
    smart_plan: &wedeo::graph::SmartCutPlan,
    segment_notes: Vec<String>,
    policy: ErrorPolicy,
) -> Result<RunReport> {
    let demuxer = open_demuxer_path(reg, &req.input, policy)?;
    let in_hdr = demuxer.header().clone();
    let out_fmt = resolve_muxer_name(reg, &req.output, req.format.as_deref())?;
    let muxer_factory = reg
        .find_muxer_by_name(&out_fmt)
        .ok_or_else(|| Error::not_found("cut", format!("muxer '{out_fmt}' not found")))?;
    let muxer_desc = muxer_factory.descriptor();
    let pool = BufferPool::new();

    let mut builder = GraphBuilder::new();
    let n_demux = builder.add_demuxer(demuxer);

    let mut out_header = ContainerHeader::new(muxer_desc.name);
    out_header.time_base = in_hdr.time_base;
    if req.preserve_all {
        out_header.metadata = in_hdr.metadata.clone();
        out_header.chapters = in_hdr.chapters.clone();
        out_header.attachments = in_hdr.attachments.clone();
    }

    let mut mux_inputs = Vec::new();
    let mut pending_mux_edges = Vec::new();
    let timeline = wedeo::graph::Timeline::single(smart_plan.clip);

    for (in_port, in_track) in in_hdr.tracks.iter().enumerate() {
        let out_id = TrackId(out_header.tracks.len() as u32);
        let in_pkt_contract = packet_contract_from_track(in_track);

        if in_track.id == video_track.id {
            let dec_factory = reg.find_decoder(in_track.codec_id).ok_or_else(|| {
                Error::not_found(
                    "cut",
                    format!("no decoder for '{}'", in_track.codec_id.name()),
                )
            })?;
            let enc_factory = reg.find_encoder(in_track.codec_id).ok_or_else(|| {
                Error::not_found(
                    "cut",
                    format!("no encoder for '{}'", in_track.codec_id.name()),
                )
            })?;

            let mut out_track = in_track.clone();
            out_track.id = out_id;

            let mut dec_ctx = CodecContext::new(Arc::clone(&pool));
            dec_ctx.error_policy = policy;
            let decoder = dec_factory.open(in_track, dec_ctx)?;
            let enc_ctx = CodecContext::new(Arc::clone(&pool));
            let encoder = enc_factory.open(&out_track, enc_ctx, PassMode::Single)?;
            if !encoder.extradata().is_empty()
                && let StreamParams::Video(ref mut vp) = out_track.params
            {
                vp.extradata = encoder.extradata().to_vec();
            }

            let out_pkt_contract = packet_contract_for_mux(&out_fmt, &out_track, &in_pkt_contract);
            let smart_node = SmartCutVideoNode::new(
                in_pkt_contract,
                out_pkt_contract.clone(),
                out_id,
                smart_plan.clone(),
                timeline.clone(),
                decoder,
                encoder,
            );
            let n_smart = builder.add_node(Box::new(smart_node));
            builder.connect(n_demux, in_port, n_smart, 0)?;
            mux_inputs.push(PortContract::Packet(out_pkt_contract));
            pending_mux_edges.push((n_smart, 0));
            out_header.tracks.push(out_track);
        } else if muxer_supports_media(&out_fmt, in_track.params.media_type()) {
            let out_track = copied_track(in_track, out_id, in_hdr.format_name, &out_fmt, None);
            let pkt_contract = packet_contract_for_mux(&out_fmt, &out_track, &in_pkt_contract);
            let mut remap = PacketTransformNode::new(
                format!("cut_audio_copy({})", out_id.0),
                in_pkt_contract,
                pkt_contract.clone(),
                out_id,
            );
            remap.trim = Some((smart_plan.clip, true));
            let n_remap = builder.add_node(Box::new(remap));
            builder.connect(n_demux, in_port, n_remap, 0)?;
            mux_inputs.push(PortContract::Packet(pkt_contract));
            pending_mux_edges.push((n_remap, 0));
            out_header.tracks.push(out_track);
        }
    }

    let sink = Box::new(FileSink::create(&req.output)?);
    let muxer = muxer_factory.create(sink)?;
    let track_count = out_header.tracks.len();
    let n_mux = builder.add_muxer(muxer, out_header, mux_inputs);
    for (to_port, (from_node, from_port)) in pending_mux_edges.into_iter().enumerate() {
        builder.connect(from_node, from_port, n_mux, to_port)?;
    }

    let (mut graph, plan) = builder.compile(
        CompileOpts::default()
            .with_strict(req.strict)
            .with_preserve_all(req.preserve_all),
    )?;
    let report = graph.run(&pool)?;
    Ok(RunReport {
        operation: "cut(smart)".to_string(),
        inputs: vec![req.input.clone()],
        output: req.output.clone(),
        format: out_fmt,
        tracks: track_count,
        packets_processed: report.packets_processed,
        packets_written: graph.packets_written(),
        units_processed: report.units_processed,
        conversion_notes: plan
            .conversion_notes
            .iter()
            .map(ToString::to_string)
            .collect(),
        gpu_warnings: plan.gpu_warnings,
        smart_cut_segments: segment_notes,
        health: HealthSummary::from_stream_health(&report.health),
    })
}

// ============================================================================
// 5. MuxReq -> RunReport
// ============================================================================

#[derive(Debug, Clone)]
pub struct MuxReq {
    pub(crate) exit_on_error: bool,
    pub(crate) codec_options: Vec<(String, String)>,
    pub(crate) input_clocks: Vec<crate::input_clock::InputClock>,
    pub stream_maps: Vec<crate::stream_map::Rule>,
    pub no_video: bool,
    pub no_audio: bool,
    pub video_inputs: Vec<String>,
    pub audio_inputs: Vec<String>,
    pub extra_inputs: Vec<String>,
    pub output: String,
    pub format: Option<String>,
    pub tags: Vec<(String, String)>,
    pub(crate) stream_tags: Vec<crate::stream_map::StreamTag>,
    pub chapters: Vec<wedeo::core::Chapter>,
    pub preserve_all: bool,
    pub strict: bool,
    pub overwrite: bool,
}

impl MuxReq {
    pub fn new(output: impl Into<String>) -> Self {
        Self {
            exit_on_error: false,
            input_clocks: Vec::new(),
            codec_options: Vec::new(),
            stream_maps: Vec::new(),
            no_video: false,
            no_audio: false,
            video_inputs: Vec::new(),
            audio_inputs: Vec::new(),
            extra_inputs: Vec::new(),
            output: output.into(),
            format: None,
            tags: Vec::new(),
            stream_tags: Vec::new(),
            chapters: Vec::new(),
            preserve_all: true,
            strict: false,
            overwrite: false,
        }
    }

    pub fn from_json(v: &JsonValue) -> Result<Self> {
        let output = v
            .get("output")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| Error::invalid_argument("mux", "missing string field 'output'"))?
            .to_string();
        let mut req = Self::new(output);
        if let Some(arr) = v.get("video").and_then(JsonValue::as_arr) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    req.video_inputs.push(s.to_string());
                }
            }
        } else if let Some(s) = v.get("video").and_then(JsonValue::as_str) {
            req.video_inputs.push(s.to_string());
        }
        if let Some(arr) = v.get("audio").and_then(JsonValue::as_arr) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    req.audio_inputs.push(s.to_string());
                }
            }
        } else if let Some(s) = v.get("audio").and_then(JsonValue::as_str) {
            req.audio_inputs.push(s.to_string());
        }
        if let Some(arr) = v.get("inputs").and_then(JsonValue::as_arr) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    req.extra_inputs.push(s.to_string());
                }
            }
        }
        req.format = v
            .get("format")
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        if let Some(obj) = v.get("tags").and_then(JsonValue::as_obj) {
            for (k, val) in obj {
                if let Some(vs) = val.as_str() {
                    req.tags.push((k.clone(), vs.to_string()));
                }
            }
        }
        req.preserve_all = v
            .get("preserve_all")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        req.strict = v
            .get("strict")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        req.overwrite = v
            .get("overwrite")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        Ok(req)
    }
}

fn retain_gapless_copy<'a>(
    header: &mut ContainerHeader,
    complete: bool,
    clocks: impl Iterator<Item = &'a crate::input_clock::InputClock>,
    options: &[(String, String)],
) {
    let mut keep_origin = options
        .iter()
        .rev()
        .find(|(k, _)| k == "avoid_negative_ts")
        .is_some_and(|(_, v)| matches!(v.as_str(), "disabled" | "0"));
    let mut shifted = false;
    for c in clocks {
        keep_origin |= c.keep_origin;
        shifted |= c.offset_us != 0;
    }
    for track in &mut header.tracks {
        if let Some(g) = track.indexed_gapless() {
            let already_aligned = track.single_media_edit().is_some_and(|(delay, _)| {
                track.params.audio().is_some_and(|a| {
                    rescale_q(
                        delay,
                        track.time_base,
                        Rational::new(1, a.sample_rate as i32),
                    ) == i64::from(g.priming)
                })
            }) || g.priming == 0;
            if !complete || shifted || (keep_origin && !already_aligned) {
                track.set_indexed_gapless(None);
            }
        }
    }
}

#[derive(Default)]
struct MuxClocks {
    limited_encoders: Vec<TrackId>,
    variable_frame_copies: Vec<TrackId>,
    exit_on_error: bool,
}
impl MuxClocks {
    fn observe_copy(&mut self, id: TrackId, codec: CodecId, input: &str) {
        // MOV reports zero codecpar.frame_size for parsed Opus and Dolby
        // audio. A Matroska Dolby master can carry a sample-exact CodecDelay.
        if codec == CodecId::Opus || input == "mp4" && matches!(codec, CodecId::Ac3 | CodecId::Eac3)
        {
            self.variable_frame_copies.push(id);
        }
    }
}
fn configured_muxer(
    factory: &dyn wedeo::core::MuxerFactory,
    out_fmt: &str,
    options: &[(String, String)],
    sink: Box<dyn ByteSink>,
    ffmpeg: bool,
    clipped_copy: bool,
    clocks: MuxClocks,
) -> Result<Box<dyn wedeo::core::Muxer>> {
    let timestamp_policy = || {
        options
            .iter()
            .rev()
            .find(|(k, _)| k == "avoid_negative_ts")
            .map(|(_, v)| wedeo::core::AvoidNegativeTs::parse(v))
            .transpose()
            .map(Option::unwrap_or_default)
    };
    if out_fmt == "avi" {
        let limit = options
            .iter()
            .rev()
            .find(|(k, _)| k == "avi_segment_size")
            .map(|(_, value)| {
                value
                    .parse::<u64>()
                    .map_err(|_| Error::invalid_argument("avi", "invalid segment size"))
            })
            .transpose()?;
        wedeo::formats::avi::muxer::create(sink, limit)
    } else if out_fmt == "webp" {
        wedeo::create_webp_muxer(sink, options)
    } else if out_fmt == "apng" {
        wedeo::create_apng_muxer(sink, options, ffmpeg)
    } else if out_fmt == "mpegts" {
        wedeo::formats::ts::write::create(sink, options)
    } else if out_fmt == "latm" {
        let interval = options
            .iter()
            .rev()
            .find(|(k, _)| k == "smc-interval")
            .map(|(_, v)| {
                v.parse::<u16>().map_err(|_| {
                    Error::invalid_argument("latm", "smc-interval must be between 1 and 65535")
                })
            })
            .transpose()?
            .unwrap_or(20);
        wedeo::syntax::aac::LatmMuxerFactory::with_interval(sink, interval)
    } else if matches!(out_fmt, "ogg" | "oga") && !clocks.limited_encoders.is_empty() {
        let mode = timestamp_policy()?;
        Ok(wedeo::codecs::symphonia::frame_limited_vorbis_muxer(
            sink,
            clocks.limited_encoders,
            mode,
        ))
    } else if ffmpeg && matches!(out_fmt, "mkv" | "matroska" | "webm") {
        let mode = timestamp_policy()?;
        Ok(Box::new(
            wedeo::formats::mkv::MkvMuxer::with_timestamp_policy(sink, out_fmt == "webm", mode),
        ))
    } else if out_fmt == "mp3" {
        wedeo::codecs::symphonia::mp3::create_muxer(sink, options)
    } else if matches!(out_fmt, "mp4" | "mov") {
        let policy =
            wedeo::formats::mp4::muxer::FragmentPolicy::parse(options)?.unwrap_or_default();
        let mut muxer = policy.open(sink, out_fmt == "mov");
        muxer.use_frame_limit_clock(clocks.limited_encoders);
        if ffmpeg {
            muxer.omit_empty_tracks();
            muxer.use_ffmpeg_packet_clocks(clocks.variable_frame_copies, clocks.exit_on_error);
        }
        if clipped_copy {
            muxer.clipped_stream_copy();
        }
        Ok(Box::new(muxer))
    } else {
        factory.create(sink)
    }
}

pub fn run_mux(reg: &Registry, req: &MuxReq) -> Result<RunReport> {
    mux_output(reg, req, false)
}

pub fn run_cli_mux(reg: &Registry, req: &MuxReq) -> Result<RunReport> {
    mux_output(reg, req, is_stdout_path(&req.output))
}

fn mux_output(reg: &Registry, req: &MuxReq, stdout: bool) -> Result<RunReport> {
    if req.video_inputs.is_empty() && req.audio_inputs.is_empty() && req.extra_inputs.is_empty() {
        return Err(Error::invalid_argument(
            "mux",
            "at least one input (--video, --audio, or --input) is required",
        ));
    }
    if !stdout {
        check_overwrite(&req.output, req.overwrite)?;
    }

    let policy = if req.strict {
        ErrorPolicy::Strict
    } else {
        ErrorPolicy::Resilient
    };
    let out_fmt = resolve_muxer_name(reg, &req.output, req.format.as_deref())?;
    let muxer_factory = reg
        .find_muxer_by_name(&out_fmt)
        .ok_or_else(|| Error::not_found("mux", format!("muxer '{out_fmt}' not found")))?;
    let muxer_desc = muxer_factory.descriptor();

    let mut builder = GraphBuilder::new();
    let mut out_header = ContainerHeader::new(muxer_desc.name);
    let mut mux_inputs = Vec::new();
    let mut pending_mux_edges = Vec::new();
    let mut all_inputs = Vec::new();

    #[derive(Clone, Copy)]
    enum TrackFilter {
        VideoOnly,
        AudioOnly,
        AllSupported,
    }

    let mut sources: Vec<(&str, TrackFilter)> = Vec::new();
    for p in &req.video_inputs {
        sources.push((p.as_str(), TrackFilter::VideoOnly));
    }
    for p in &req.audio_inputs {
        sources.push((p.as_str(), TrackFilter::AudioOnly));
    }
    for p in &req.extra_inputs {
        sources.push((p.as_str(), TrackFilter::AllSupported));
    }

    let mut opened = Vec::new();
    let stores_edits = audio_edit_tracks(&out_fmt, &req.codec_options)?;
    for (i, (path, filter)) in sources.into_iter().enumerate() {
        all_inputs.push(path.to_string());
        let clock = req.input_clocks.get(i);
        let source = clock.and_then(|_| crate::input_clock::stdin_source(path));
        let mut demuxer = crate::input_clock::open_input(
            clock.and_then(|c| c.raw.as_ref()),
            reg,
            path,
            source,
            policy,
            DemuxPurpose::Playback,
            clock.map(|c| c.demux_options).unwrap_or_default(),
        )?;
        let stored: Vec<_> = demuxer
            .header()
            .tracks
            .iter()
            .filter(|t| stores_edits(t, clock.is_some_and(|c| c.offset_us != 0)))
            .map(|t| t.id)
            .collect();
        for id in stored {
            demuxer.preserve_track_edits(id)?;
        }
        opened.push((path, filter, demuxer));
    }
    let explicit =
        crate::stream_map::resolve(&req.stream_maps, opened.iter().map(|v| v.2.header()))?;
    let selected = if let Some(v) = explicit {
        v
    } else {
        let mut v = Vec::new();
        for (source, (path, filter, demuxer)) in opened.iter().enumerate() {
            let header = demuxer.header();
            let start = v.len();
            for (port, t) in header.tracks.iter().enumerate() {
                let mt = t.params.media_type();
                if match filter {
                    TrackFilter::VideoOnly => mt == MediaType::Video,
                    TrackFilter::AudioOnly => mt == MediaType::Audio,
                    TrackFilter::AllSupported => muxer_supports_media(&out_fmt, mt),
                } {
                    v.push((source, port));
                }
            }
            if v.len() == start {
                return Err(Error::not_found(
                    "mux",
                    format!("no matching tracks found in '{path}'"),
                ));
            }
        }
        v
    };
    let mut enabled = vec![Vec::new(); opened.len()];
    for &(file, port) in &selected {
        let kind = opened[file].2.header().tracks[port].params.media_type();
        if !(req.no_audio && kind == MediaType::Audio || req.no_video && kind == MediaType::Video) {
            enabled[file].push(port);
        }
    }
    let mut inputs = Vec::with_capacity(opened.len());
    for (i, ((_, _, demuxer), ports)) in opened.into_iter().zip(enabled).enumerate() {
        let timing = crate::input_clock::SourceAudio::for_input(
            demuxer.header(),
            &out_fmt,
            demuxer.header().tracks.len(),
            req.input_clocks.get(i),
        )?;
        let demuxer = if let Some(clock) = req.input_clocks.get(i) {
            clock.apply(demuxer, ports.into_iter(), true)?
        } else {
            demuxer
        };
        let in_hdr = demuxer.header().clone();
        if req.preserve_all {
            for (k, v) in in_hdr.metadata.iter() {
                if out_header.metadata.get(k).is_none() {
                    out_header.metadata.set(k, v);
                }
            }
            out_header.chapters.extend(in_hdr.chapters.clone());
            out_header.attachments.extend(in_hdr.attachments.clone());
        }

        inputs.push((in_hdr, builder.add_demuxer(demuxer), timing));
    }
    let mut clocks = MuxClocks {
        exit_on_error: req.exit_on_error,
        ..Default::default()
    };
    for (source, in_port) in selected {
        let (in_hdr, n_demux, timing) = &inputs[source];
        let in_track = &in_hdr.tracks[in_port];
        let mt = in_track.params.media_type();
        if mt == MediaType::Audio && req.no_audio || mt == MediaType::Video && req.no_video {
            continue;
        }
        if !muxer_supports_media(&out_fmt, mt) {
            return Err(Error::unsupported(
                "mux",
                format!("output '{out_fmt}' does not support {mt} tracks"),
            ));
        }
        let out_id = TrackId(out_header.tracks.len() as u32);
        clocks.observe_copy(out_id, in_track.codec_id, in_hdr.format_name);
        let out_track = copied_track(
            in_track,
            out_id,
            in_hdr.format_name,
            &out_fmt,
            timing[in_port].copy_padding,
        );

        let in_pkt_contract = packet_contract_from_track(in_track);
        let out_pkt_contract = packet_contract_for_mux(&out_fmt, &out_track, &in_pkt_contract);

        let mut remap = PacketTransformNode::new(
            format!("mux_remap({})", out_id.0),
            in_pkt_contract,
            out_pkt_contract.clone(),
            out_id,
        );
        remap.link_tags = LinkTags::new(req.preserve_all, &req.tags, &req.stream_tags);
        let n_remap = builder.add_node(Box::new(remap));
        builder.connect(*n_demux, in_port, n_remap, 0)?;
        mux_inputs.push(PortContract::Packet(out_pkt_contract));
        pending_mux_edges.push((n_remap, 0));
        out_header.tracks.push(out_track);
    }

    retain_gapless_copy(
        &mut out_header,
        true,
        req.input_clocks.iter(),
        &req.codec_options,
    );
    if !req.input_clocks.is_empty() {
        crate::stream_map::apply_dispositions(&mut out_header, &req.codec_options)?;
    }
    apply_ogg_stream_tags(&mut out_header, &req.stream_tags)?;
    for (k, v) in &req.tags {
        out_header.metadata.set(k, v);
    }
    if !req.chapters.is_empty() {
        out_header.chapters = req.chapters.clone();
    }

    let sink: Box<dyn ByteSink> = if stdout {
        Box::new(std::io::BufWriter::new(std::io::stdout()))
    } else {
        Box::new(FileSink::create(&req.output)?)
    };
    let muxer = configured_muxer(
        muxer_factory,
        &out_fmt,
        &req.codec_options,
        sink,
        !req.input_clocks.is_empty(),
        false,
        clocks,
    )?;
    let track_count = out_header.tracks.len();
    let n_mux = builder.add_muxer(muxer, out_header, mux_inputs);
    for (to_port, (from_node, from_port)) in pending_mux_edges.into_iter().enumerate() {
        builder.connect(from_node, from_port, n_mux, to_port)?;
    }

    let (mut graph, plan) = builder.compile(
        CompileOpts::default()
            .with_strict(req.strict)
            .with_preserve_all(req.preserve_all),
    )?;
    let pool = BufferPool::new();
    let report = graph.run(&pool)?;

    Ok(RunReport {
        operation: "mux".to_string(),
        inputs: all_inputs,
        output: req.output.clone(),
        format: out_fmt,
        tracks: track_count,
        packets_processed: report.packets_processed,
        packets_written: graph.packets_written(),
        units_processed: report.units_processed,
        conversion_notes: plan
            .conversion_notes
            .iter()
            .map(ToString::to_string)
            .collect(),
        gpu_warnings: plan.gpu_warnings,
        smart_cut_segments: Vec::new(),
        health: HealthSummary::from_stream_health(&report.health),
    })
}

// ============================================================================
// Codec & Format Listing Helpers
// ============================================================================

pub fn format_codecs_table(reg: &Registry) -> String {
    let mut seen: BTreeMap<&str, (bool, bool, CodecId, &str)> = BTreeMap::new();
    for f in reg.decoders() {
        let d = f.descriptor();
        let entry =
            seen.entry(d.codec_id.name())
                .or_insert((false, false, d.codec_id, d.long_name));
        entry.0 = true;
    }
    for f in reg.encoders() {
        let d = f.descriptor();
        let entry =
            seen.entry(d.codec_id.name())
                .or_insert((false, false, d.codec_id, d.long_name));
        entry.1 = true;
    }

    let mut out = String::from(
        "Codecs:\n D..... = Decoding supported\n .E.... = Encoding supported\n ..V... = Video codec\n ..A... = Audio codec\n ..S... = Subtitle codec\n ------\n",
    );
    for (name, (has_dec, has_enc, id, long_name)) in seen {
        let d = if has_dec { 'D' } else { '.' };
        let e = if has_enc { 'E' } else { '.' };
        let t = match id.media_type() {
            Some(MediaType::Video) => 'V',
            Some(MediaType::Audio) => 'A',
            Some(MediaType::Subtitle) => 'S',
            _ => '.',
        };
        let _ = writeln!(out, " {d}{e}{t}... {name:<20} {long_name}");
    }
    out
}

pub fn format_formats_table(reg: &Registry) -> String {
    let mut seen: BTreeMap<&str, (bool, bool, &str)> = BTreeMap::new();
    for f in reg.demuxers() {
        let d = f.descriptor();
        let entry = seen.entry(d.name).or_insert((false, false, d.long_name));
        entry.0 = true;
    }
    for f in reg.muxers() {
        let d = f.descriptor();
        let entry = seen.entry(d.name).or_insert((false, false, d.long_name));
        entry.1 = true;
    }

    let mut out = String::from("Formats:\n D. = Demuxing supported\n .M = Muxing supported\n --\n");
    for (name, (has_d, has_m, long_name)) in seen {
        let d = if has_d { 'D' } else { '.' };
        let m = if has_m { 'M' } else { '.' };
        let _ = writeln!(out, " {d}{m} {name:<20} {long_name}");
    }
    out
}

pub fn format_decoders_table(reg: &Registry) -> String {
    let mut out = String::from("Decoders:\n");
    for f in reg.decoders() {
        let d = f.descriptor();
        let _ = writeln!(out, "  {:<20} {} ({})", d.name, d.long_name, d.media_type);
    }
    out
}

pub fn format_encoders_table(reg: &Registry) -> String {
    let mut out = String::from("Encoders:\n");
    for f in reg.encoders() {
        let d = f.descriptor();
        let _ = writeln!(out, "  {:<20} {} ({})", d.name, d.long_name, d.media_type);
    }
    out
}

// ============================================================================
// Internal Graph Helper Nodes & Contract Helpers
// ============================================================================

pub(crate) fn packet_contract_from_track(t: &TrackDescriptor) -> PacketContract {
    let extradata = match &t.params {
        StreamParams::Video(v) => v.extradata.clone(),
        StreamParams::Audio(a) => a.extradata.clone(),
        StreamParams::Subtitle(s) => s.header_script.clone(),
        StreamParams::Data(d) => d.extradata.clone(),
    };
    let framing = match t.codec_id {
        CodecId::H264 => {
            if extradata.len() >= 7 && extradata[0] == 1 {
                PacketFraming::Avcc((extradata[4] & 0x03) + 1)
            } else {
                PacketFraming::AnnexB
            }
        }
        CodecId::Hevc => {
            if extradata.len() >= 23 && extradata[0] == 1 {
                PacketFraming::Avcc((extradata[21] & 0x03) + 1)
            } else {
                PacketFraming::AnnexB
            }
        }
        CodecId::Av1 => PacketFraming::Obu,
        CodecId::Aac => {
            if extradata.is_empty() {
                PacketFraming::Adts
            } else {
                PacketFraming::Raw
            }
        }
        _ => PacketFraming::Raw,
    };
    PacketContract::new(t.codec_id, framing).with_extradata(extradata)
}

pub(crate) fn prepare_image_input(
    reg: &Registry,
    demuxer: Box<dyn Demuxer>,
    req: &TranscodeReq,
    automatic: bool,
    out_fmt: &str,
) -> Result<Box<dyn Demuxer>> {
    if !automatic
        || req.no_video
        || !muxer_supports_media(out_fmt, MediaType::Video)
        || demuxer.header().image_presentation.is_none()
    {
        return Ok(demuxer);
    }
    if req.video_codec.as_deref() == Some("copy") {
        return Err(Error::unsupported(
            "heif",
            "composited images require encoding; map a coded track for packet copy",
        ));
    }
    wedeo::still_group::present(reg, demuxer, req.pixel_layout)
}

fn muxer_supports_media(fmt: &str, mt: MediaType) -> bool {
    match fmt {
        "ogg" | "oga" | "opus" | "wav" | "au" | "ac3" | "adts" | "latm" | "flac" | "wv"
        | "aiff" | "aifc" | "caf" => mt == MediaType::Audio,
        "rawvideo" | "ivf" | "hevc" | "avif" | "image2pipe" => mt == MediaType::Video,
        "mp4" | "mov" | "mpegts" | "avi" | "mxf" | "mxf_opatom" => {
            matches!(mt, MediaType::Video | MediaType::Audio)
        }
        "matroska" | "mkv" | "webm" => {
            matches!(
                mt,
                MediaType::Video | MediaType::Audio | MediaType::Subtitle
            )
        }
        _ => true,
    }
}

fn compatible_video_encoder_layout(codec: CodecId, src: PixelLayout) -> PixelLayout {
    use wedeo::core::{AlphaMode, PlanePacking, SampleDepth, Subsampling};
    if codec == CodecId::Av1 {
        let mut layout = src;
        if src.packing != PlanePacking::Planar
            || src.alpha != AlphaMode::None
            || !matches!(
                src.subsampling,
                Subsampling::Cs400 | Subsampling::Cs420 | Subsampling::Cs422 | Subsampling::Cs444
            )
        {
            layout = PixelLayout::YUV444P;
            layout.depth = src.depth;
        }
        if !matches!(
            layout.depth,
            SampleDepth::U8 | SampleDepth::U10 | SampleDepth::U12
        ) {
            layout.depth = SampleDepth::U12;
        }
        return layout;
    }
    if matches!(codec, CodecId::Webp | CodecId::WebpAnim) {
        return PixelLayout::RGBA8;
    }
    if codec == CodecId::Apng {
        return if src.depth.bits() > 8 {
            PixelLayout::RGBA64LE
        } else {
            PixelLayout::RGBA8
        };
    }
    if codec == CodecId::Mjpeg {
        return match src {
            PixelLayout::GRAY8
            | PixelLayout::YUV420P
            | PixelLayout::YUV422P
            | PixelLayout::YUV444P => src,
            _ => PixelLayout::YUV420P,
        };
    }
    if codec == CodecId::Vp8 {
        return PixelLayout::YUV420P;
    }
    if codec == CodecId::Av1 {
        if src.depth != wedeo::core::SampleDepth::U8 {
            return PixelLayout::YUV420P;
        }
        match src.subsampling {
            wedeo::core::Subsampling::Cs420
            | wedeo::core::Subsampling::Cs422
            | wedeo::core::Subsampling::Cs444
            | wedeo::core::Subsampling::Cs400 => {
                if src.model == wedeo::core::ColorModel::Ycbcr
                    || src.model == wedeo::core::ColorModel::Gray
                {
                    src
                } else {
                    PixelLayout::YUV420P
                }
            }
            _ => PixelLayout::YUV420P,
        }
    } else {
        src
    }
}

pub(crate) fn compatible_audio_encoder_format(codec: CodecId, src: SampleFormat) -> SampleFormat {
    if codec == CodecId::Vorbis {
        return SampleFormat::F32;
    }
    if codec == CodecId::Opus {
        return match src.packed() {
            SampleFormat::U8 | SampleFormat::S16 => SampleFormat::S16,
            _ => SampleFormat::F32,
        };
    }
    if matches!(codec, CodecId::Flac | CodecId::Alac) {
        return match src.packed() {
            SampleFormat::U8 | SampleFormat::S16 => SampleFormat::S16,
            _ => SampleFormat::S32,
        };
    }
    if matches!(
        codec,
        CodecId::Ac3 | CodecId::Eac3 | CodecId::Aac | CodecId::Mp3
    ) {
        return SampleFormat::F32;
    }
    if matches!(
        codec,
        CodecId::Mp2 | CodecId::AdpcmImaQt | CodecId::AdpcmImaWav | CodecId::AdpcmMs
    ) {
        return SampleFormat::S16;
    }
    if codec == CodecId::WavPack {
        return match src.packed() {
            SampleFormat::F64 => SampleFormat::F32,
            SampleFormat::S64 => SampleFormat::S32,
            packed => packed,
        };
    }
    wedeo::codecs::pcm::codec_id_to_sample_format(codec).unwrap_or(src)
}

fn encoded_packet_contract(fmt: &str, codec_id: CodecId, extradata: Vec<u8>) -> PacketContract {
    let framing = match codec_id {
        CodecId::H264 => {
            if matches!(fmt, "mp4" | "mov" | "matroska" | "mkv") {
                PacketFraming::Avcc(4)
            } else {
                PacketFraming::AnnexB
            }
        }
        CodecId::Hevc => PacketFraming::Avcc(4),
        CodecId::Av1 => PacketFraming::Obu,
        _ => PacketFraming::Raw,
    };
    let mut pc = PacketContract::new(codec_id, framing);
    if !extradata.is_empty() {
        pc = pc
            .with_extradata(extradata)
            .with_extradata_mode(wedeo::graph::ExtradataMode::OutOfBand);
    }
    pc
}

pub(crate) fn audio_edit_tracks(
    format: &str,
    options: &[(String, String)],
) -> Result<impl Fn(&TrackDescriptor, bool) -> bool + use<>> {
    let movie = matches!(format, "mov" | "mp4");
    let policy = if movie {
        wedeo::formats::mp4::muxer::FragmentPolicy::parse(options)?
    } else {
        None
    };
    let movie = movie && policy.is_none_or(|p| p.writes_edits());
    let shared_origin = policy.is_some_and(|p| p.shifts_origin());
    let mpeg = matches!(format, "mp3" | "matroska");
    Ok(move |track: &TrackDescriptor, shifted: bool| {
        // When the caller moves the timeline, consume the demuxer's projected
        // packet sequence. Restoring the physical edits would replay the old clock.
        movie && (!(shifted || shared_origin) || !track.edit_list.is_empty())
            || mpeg && track.codec_id == CodecId::Mp3 && track.single_media_edit().is_some()
    })
}

fn transcode_tracks(
    req: &TranscodeReq,
    in_hdr: &ContainerHeader,
    out_fmt: &str,
) -> Result<Vec<(usize, usize)>> {
    let explicit = crate::stream_map::resolve(&req.stream_maps, [in_hdr])?;
    let automatic = explicit.is_none()
        && req
            .input_graph
            .as_ref()
            .is_none_or(|g| g.graph.is_none() && g.physical.is_empty());
    let mut selected = explicit.unwrap_or_else(|| {
        let single_audio = if req.ffmpeg_input_clock.is_some() {
            crate::stream_map::single_audio_output(out_fmt)
        } else {
            out_fmt == "wav" || wedeo::formats::wav::raw_pcm::RawPcm::named(out_fmt).is_some()
        };
        if automatic && single_audio {
            crate::stream_map::best_audio([(0, in_hdr)])
                .into_iter()
                .collect()
        } else {
            (0..in_hdr.tracks.len()).map(|port| (0, port)).collect()
        }
    });
    let mut seen_video = false;
    let mut seen_audio = false;
    selected.retain(|&(_, i)| {
        let kind = in_hdr.tracks[i].params.media_type();
        if !muxer_supports_media(out_fmt, kind) {
            return false;
        }
        match kind {
            MediaType::Video if !req.no_video => {
                if automatic
                    && (req.ffmpeg_input_clock.is_some() || !req.preserve_all)
                    && in_hdr
                        .primary_image
                        .is_some_and(|id| id != in_hdr.tracks[i].id)
                {
                    return false;
                }
                req.preserve_all || !std::mem::replace(&mut seen_video, true)
            }
            // Physical graph ports have already honored output -an. Mapped
            // filter pads are emitted independently of that output switch.
            MediaType::Audio if !req.no_audio || req.input_graph.is_some() => {
                !automatic || req.preserve_all || !std::mem::replace(&mut seen_audio, true)
            }
            MediaType::Subtitle => true,
            _ => false,
        }
    });
    Ok(selected)
}

fn copied_track(
    input: &TrackDescriptor,
    id: TrackId,
    input_format: &str,
    output_format: &str,
    copy_padding: Option<u32>,
) -> TrackDescriptor {
    let mut output = input.clone();
    output.id = id;
    // AVI expresses copied DTS gaps as empty video chunks. Preserve the input
    // tick, applying avienc.c's 600 Hz fallback above 1,000 ticks per second.
    if output_format == "avi"
        && input.time_base.num > 0
        && input.time_base.den > 0
        && let StreamParams::Video(v) = &mut output.params
    {
        let tb = input.time_base;
        v.avg_frame_rate = if i64::from(tb.den) > 1000 * i64::from(tb.num) {
            Rational::new(600, 1)
        } else {
            tb.invert()
        };
    }
    if input_format == "mp4"
        && output_format == "mpegts"
        && output.language.is_none()
        && output.params.audio().is_some()
    {
        output.language = Some("und".to_owned());
    }
    if let (Some(delay), StreamParams::Audio(a)) = (copy_padding, &mut output.params) {
        a.initial_padding = delay;
    }
    // One ACM packet may aggregate several codec blocks. CAF describes a
    // fixed packet span; copying from WAV/MOV/MKV does not establish one.
    if matches!(output_format, "matroska" | "mkv")
        && input_format != "caf"
        && matches!(output.codec_id, CodecId::AdpcmMs | CodecId::AdpcmImaWav)
        && let StreamParams::Audio(a) = &mut output.params
    {
        a.frame_size = 0;
    }
    output
}

fn packet_contract_for_mux(
    fmt: &str,
    track: &TrackDescriptor,
    src_contract: &PacketContract,
) -> PacketContract {
    let mut dst = src_contract.clone();
    match track.codec_id {
        CodecId::H264 | CodecId::Hevc
            if matches!(fmt, "mp4" | "mov" | "matroska" | "mkv")
                && matches!(src_contract.framing, PacketFraming::AnnexB) =>
        {
            dst.framing = PacketFraming::Avcc(4);
        }
        _ => {}
    }
    dst
}

/// Apply the same command-line tag rules when a copy opens a replacement Ogg link.
struct LinkTags {
    preserve_global: bool,
    global: Vec<(String, String)>,
    streams: Vec<crate::stream_map::StreamTag>,
}

impl LinkTags {
    fn new(
        preserve_global: bool,
        global: &[(String, String)],
        streams: &[crate::stream_map::StreamTag],
    ) -> Option<Self> {
        (!preserve_global || !global.is_empty() || !streams.is_empty()).then(|| Self {
            preserve_global,
            global: global.to_vec(),
            streams: streams.to_vec(),
        })
    }

    fn apply(&self, header: &mut ContainerHeader) -> Result<()> {
        header.format_name = "ogg";
        if !self.preserve_global {
            header.metadata = Default::default();
        }
        for (k, v) in &self.global {
            header.metadata.set(k, v);
        }
        apply_ogg_stream_tags(header, &self.streams)
    }
}

// Ogg stores comments on the logical stream. Resolve the inherited dictionary
// before stream overrides so a deletion cannot be undone by the muxer's merge.
fn apply_ogg_stream_tags(
    header: &mut ContainerHeader,
    tags: &[crate::stream_map::StreamTag],
) -> Result<()> {
    if !tags.is_empty() && matches!(header.format_name, "ogg" | "opus" | "oga") {
        for track in &mut header.tracks {
            for (k, v) in header.metadata.iter() {
                if track.metadata.get(k).is_none() {
                    track.metadata.set(k, v);
                }
            }
        }
        header.metadata = Default::default();
    }
    for tag in tags {
        tag.apply(header)?;
    }
    Ok(())
}

/// FFmpeg's output stream-copy gate uses estimated DTS on the edited movie
/// clock. Only the first packet needs to meet the in-point and keyframe gate.
struct CopyWindow {
    clip: wedeo::graph::ClipRange,
    explicit_start: bool,
    video: bool,
    require_keyframe: bool,
    shift: i64,
    time_base: Rational,
    next_dts: Timestamp,
    reorder: Vec<Option<i64>>,
    decoder_delay: i64,
    ended: bool,
    mux_clock: CopyMuxClock,
}

struct CopyMuxClock {
    last_output: Timestamp,
    mux_time_base: Rational,
    allow_equal_dts: bool,
    exit_on_error: bool,
}
impl CopyWindow {
    fn select(&mut self, pkt: &mut Packet, started: bool) -> Result<bool> {
        if self.ended {
            return Ok(false);
        }
        let tb = pkt.time_base;
        let shift = rescale_q(self.shift, self.time_base, tb);
        let prior = if self.reorder.is_empty() {
            pkt.dts.get().or(pkt.pts.get())
        } else {
            crate::input_clock::reordered_dts(&mut self.reorder, pkt.pts.get())
        };
        let raw = prior.unwrap_or_else(|| {
            self.next_dts
                .rescale(self.time_base, tb, wedeo::core::Rounding::NearInf)
                .get()
                .unwrap_or_else(|| {
                    pkt.pts
                        .get()
                        .unwrap_or(0)
                        .saturating_sub(self.decoder_delay)
                })
        });
        self.next_dts = Timestamp::new(raw.saturating_add(pkt.duration)).rescale(
            tb,
            self.time_base,
            wedeo::core::Rounding::NearInf,
        );
        let dts = raw.saturating_add(shift);
        let t = rescale_q(dts, tb, self.clip.time_base);
        if t >= self.clip.end.raw() {
            self.ended = true;
            return Ok(false);
        }
        if !started
            && (self.explicit_start && t < self.clip.start.raw()
                || self.require_keyframe && !pkt.flags.contains(PacketFlags::KEY))
        {
            if pkt
                .side_data
                .iter()
                .any(|s| matches!(s, wedeo::SideData::OggLink { .. }))
            {
                return Err(Error::unsupported(
                    "packet_remap",
                    "packet-copy trim starts in a replacement Ogg link; encode the selected audio",
                ));
            }
            return Ok(false);
        }
        let origin = rescale_q(self.clip.start.raw(), self.clip.time_base, tb);
        let pts = if self.video {
            pkt.pts.get().unwrap_or(raw).saturating_add(shift)
        } else {
            dts
        };
        pkt.pts = Timestamp::new(pts.saturating_sub(origin));
        pkt.dts = Timestamp::new(dts.saturating_sub(origin));
        self.mux_clock.apply(pkt)?;
        Ok(true)
    }
}

impl CopyMuxClock {
    fn apply(&mut self, pkt: &mut Packet) -> Result<()> {
        // Replayed edit preroll may run backwards. ffmpeg_mux advances
        // nonmonotonic DTS by one output tick after making the cut.
        let dts = if pkt.dts.is_known() { pkt.dts } else { pkt.pts };
        if !dts.is_known() {
            return Ok(());
        }
        let tb = pkt.time_base;
        let mux_dts = dts.rescale(tb, self.mux_time_base, Rounding::NearInf);
        if let Some(last) = self.last_output.get()
            && (mux_dts.raw() < last || !self.allow_equal_dts && mux_dts.raw() == last)
        {
            if self.exit_on_error {
                return Err(Error::invalid_argument(
                    "ffmpeg/mux",
                    "non-monotonic output DTS",
                ));
            }
            let next = last
                .checked_add(i64::from(!self.allow_equal_dts))
                .ok_or_else(|| Error::invalid_data("copy clip", "DTS overflow"))?;
            let pts = pkt
                .pts
                .rescale(tb, self.mux_time_base, Rounding::NearInf)
                .raw();
            pkt.pts = Timestamp::new(if pts >= mux_dts.raw() {
                pts.max(next)
            } else {
                pts
            });
            pkt.dts = Timestamp::new(next);
            pkt.duration = rescale_q(pkt.duration, tb, self.mux_time_base);
            pkt.time_base = self.mux_time_base;
            self.last_output = pkt.dts;
        } else {
            self.last_output = mux_dts;
        }
        Ok(())
    }
}

/// Remaps `pkt.track_id` (fixing `-vn` / `-an` / multi-input stream-index mismatch),
/// optionally limits packet count, and optionally filters/shifts packet timestamps.
struct PacketTransformNode {
    link_tags: Option<LinkTags>,
    name: String,
    inputs: [PortContract; 1],
    outputs: [PortContract; 1],
    target_track_id: TrackId,
    max_packets: Option<u64>,
    sent_packets: u64,
    trim: Option<(wedeo::graph::ClipRange, bool)>,
    output_window: Option<CopyWindow>,
    unclipped_clock: Option<CopyMuxClock>,
    wait_for_keyframe: bool,
    seen_keyframe: bool,
    /// Compressed packets since the most recent keyframe before `clip.start`,
    /// retained as a fallback if `[clip.start, clip.end)` contains no keyframe.
    pre_gop: Vec<Packet>,
    /// Packets inside `[clip.start, clip.end)` seen before any in-clip keyframe.
    in_clip_pre_kf: Vec<Packet>,
}

impl PacketTransformNode {
    fn new(
        name: String,
        input: PacketContract,
        output: PacketContract,
        target_track_id: TrackId,
    ) -> Self {
        Self {
            link_tags: None,
            name,
            inputs: [PortContract::Packet(input)],
            outputs: [PortContract::Packet(output)],
            target_track_id,
            max_packets: None,
            sent_packets: 0,
            trim: None,
            output_window: None,
            unclipped_clock: None,
            wait_for_keyframe: false,
            seen_keyframe: false,
            pre_gop: Vec::new(),
            in_clip_pre_kf: Vec::new(),
        }
    }
    fn clip_copy(
        &mut self,
        clip: wedeo::graph::ClipRange,
        track: &mut TrackDescriptor,
        ffmpeg: bool,
        format: &str,
        output_format: &str,
        req: &TranscodeReq,
    ) {
        self.trim = Some((clip, true));
        let video = track.params.video().is_some();
        if ffmpeg {
            let shift = track
                .single_media_edit()
                .map_or(0, |(delay, e)| delay.saturating_sub(e.media_time.raw()));
            let reorder = track
                .params
                .video()
                .filter(|_| format == "matroska" && track.codec_id == CodecId::H264)
                .map_or(0, |v| wedeo::syntax::h264::avcc_reorder_delay(&v.extradata));
            let decoder_delay = track
                .params
                .video()
                .filter(|v| v.avg_frame_rate.is_valid())
                .map_or(0, |v| {
                    rescale_q(
                        reorder as i64,
                        Rational::new(v.avg_frame_rate.den, v.avg_frame_rate.num),
                        track.time_base,
                    )
                });
            self.output_window = Some(CopyWindow {
                clip,
                explicit_start: req.ffmpeg_output_seek,
                require_keyframe: video
                    && !req
                        .codec_options
                        .iter()
                        .rev()
                        .find(|(k, _)| k == "copyinkf:v")
                        .is_some_and(|(_, v)| v == "1"),
                video,
                shift,
                time_base: track.time_base,
                next_dts: Timestamp::NONE,
                reorder: vec![None; reorder],
                decoder_delay,
                mux_clock: CopyMuxClock {
                    last_output: Timestamp::NONE,
                    allow_equal_dts: matches!(output_format, "mkv" | "matroska" | "webm"),
                    mux_time_base: if matches!(output_format, "mkv" | "matroska" | "webm") {
                        Rational::new(1, 1000)
                    } else {
                        track
                            .params
                            .audio()
                            .filter(|a| {
                                a.sample_rate != 0 && matches!(output_format, "mov" | "mp4")
                            })
                            .map_or(track.time_base, |a| Rational::new(1, a.sample_rate as i32))
                    },
                    exit_on_error: matches!(output_format, "mov" | "mp4")
                        && req.pcm_errors.is_some_and(|e| e.exit_on_error),
                },
                ended: false,
            });
            // The selected packets now carry presentation timestamps. The
            // original whole-file edits and declared duration cannot be replayed.
            // Elementary MP3 stores its gapless leading skip for a complete
            // transfer. The packet cut follows the selected coded window.
            if format == "mp3"
                && matches!(output_format, "mkv" | "matroska")
                && let StreamParams::Audio(a) = &mut track.params
            {
                a.initial_padding = 0;
            }
            track.edit_list.clear();
            track.set_indexed_gapless(None);
            track.audio_extent = None;
            track.duration = 0;
            track.nb_frames = None;
            track.start_time = Timestamp::NONE;
        } else {
            self.wait_for_keyframe = video && clip.start.raw() > 0;
        }
    }
}

impl GraphNode for PacketTransformNode {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_contracts(&self) -> &[PortContract] {
        &self.inputs
    }

    fn output_contracts(&self) -> &[PortContract] {
        &self.outputs
    }

    fn input_finished(&self) -> Option<bool> {
        if self.max_packets.is_some_and(|max| self.sent_packets >= max) {
            return Some(true);
        }
        self.output_window
            .as_ref()
            .map(|w| w.ended)
            .or(self.max_packets.map(|_| false))
    }

    fn process(
        &mut self,
        _input_port: usize,
        item: GraphItem,
        _pool: &BufferPool,
    ) -> Result<Vec<(usize, GraphItem)>> {
        if let Some(max) = self.max_packets
            && self.sent_packets >= max
        {
            return Ok(Vec::new());
        }
        if let GraphItem::EmptyOggLink(mut link) = item {
            if let Some((clip, zero_based)) = self.trim {
                if !clip.contains(Timestamp::new(link.origin), link.time_base) {
                    return Ok(Vec::new());
                }
                if zero_based && let Some(start) = clip.start.get() {
                    link.origin = link.origin.saturating_sub(rescale_q(
                        start,
                        clip.time_base,
                        link.time_base,
                    ));
                }
            }
            if let Some(tags) = &self.link_tags {
                tags.apply(Arc::make_mut(&mut link.header))?;
            }
            link.track_id = self.target_track_id;
            return Ok(vec![(0, GraphItem::EmptyOggLink(link))]);
        }
        let GraphItem::Packet(mut pkt) = item else {
            return Err(Error::invalid_argument(
                "packet_remap",
                "expected GraphItem::Packet",
            ));
        };
        if let Some(tags) = &self.link_tags {
            for sd in &mut pkt.side_data {
                if let wedeo::SideData::OggLink { header, .. } = sd {
                    let header = Arc::make_mut(header);
                    tags.apply(header)?;
                }
            }
        }
        if let Some(clock) = &mut self.unclipped_clock {
            clock.apply(&mut pkt)?;
        }
        if let Some(window) = &mut self.output_window {
            if !window.select(&mut pkt, self.sent_packets > 0)? {
                return Ok(Vec::new());
            }
        } else if let Some((clip, zero_based)) = self.trim {
            let ts = if pkt.pts.is_known() { pkt.pts } else { pkt.dts };
            if !ts.is_known() {
                return Ok(Vec::new());
            }
            let tb = if pkt.time_base.is_valid() {
                pkt.time_base
            } else {
                clip.time_base
            };
            if !clip.contains(ts, tb) {
                // Dropping the first packet of a replacement link also drops
                // the only description of its codebooks, tags and priming.
                if pkt
                    .side_data
                    .iter()
                    .any(|sd| matches!(sd, wedeo::SideData::OggLink { .. }))
                    && let Some(start) = clip.start.get()
                    && ts
                        .rescale(tb, clip.time_base, wedeo::core::Rounding::NearInf)
                        .get()
                        .is_some_and(|t| t < start)
                {
                    return Err(Error::unsupported(
                        "packet_remap",
                        "packet-copy trim starts in a replacement Ogg link; encode the selected audio",
                    ));
                }
                // While waiting for a keyframe before `clip.start`, keep the latest GOP
                // in case the trimmed window has no keyframe of its own.
                if self.wait_for_keyframe
                    && !self.seen_keyframe
                    && let Some(start_raw) = clip.start.get()
                {
                    let ts_in_clip = rescale_q(ts.raw(), tb, clip.time_base);
                    if ts_in_clip < start_raw {
                        if pkt.flags.contains(PacketFlags::KEY) {
                            self.pre_gop.clear();
                        }
                        if !self.pre_gop.is_empty() || pkt.flags.contains(PacketFlags::KEY) {
                            self.pre_gop.push(pkt);
                        }
                    }
                }
                return Ok(Vec::new());
            }
            if self.wait_for_keyframe && !self.seen_keyframe {
                if !pkt.flags.contains(PacketFlags::KEY) {
                    self.in_clip_pre_kf.push(pkt);
                    return Ok(Vec::new());
                }
                self.seen_keyframe = true;
                self.pre_gop.clear();
                self.in_clip_pre_kf.clear();
            }
            if zero_based && let Some(start_raw) = clip.start.get() {
                let start_in_tb = if clip.time_base.is_valid() && tb.is_valid() {
                    rescale_q(start_raw, clip.time_base, tb)
                } else {
                    start_raw
                };
                pkt.pts = pkt.pts.checked_sub(start_in_tb).unwrap_or(pkt.pts);
                pkt.dts = pkt.dts.checked_sub(start_in_tb).unwrap_or(pkt.dts);
            }
        }
        pkt.track_id = self.target_track_id;
        self.sent_packets += 1;
        Ok(vec![(0, GraphItem::Packet(pkt))])
    }

    fn flush(&mut self, _pool: &BufferPool) -> Result<Vec<(usize, GraphItem)>> {
        if self.wait_for_keyframe
            && !self.seen_keyframe
            && !self.in_clip_pre_kf.is_empty()
            && let Some((clip, zero_based)) = self.trim
        {
            // The requested window had no keyframe of its own: emit from the preceding
            // keyframe (`pre_gop`) through `in_clip_pre_kf` so the output decodes cleanly.
            let mut combined = std::mem::take(&mut self.pre_gop);
            combined.append(&mut self.in_clip_pre_kf);
            let base_ts = combined.first().and_then(|p| {
                let ts = if p.pts.is_known() { p.pts } else { p.dts };
                let tb = if p.time_base.is_valid() {
                    p.time_base
                } else {
                    clip.time_base
                };
                ts.get().map(|v| (v, tb))
            });
            let mut out = Vec::with_capacity(combined.len());
            for mut pkt in combined {
                if let Some(max) = self.max_packets
                    && self.sent_packets >= max
                {
                    break;
                }
                if zero_based && let Some((base_raw, base_tb)) = base_ts {
                    let tb = if pkt.time_base.is_valid() {
                        pkt.time_base
                    } else {
                        base_tb
                    };
                    let start_in_tb = if base_tb.is_valid() && tb.is_valid() {
                        rescale_q(base_raw, base_tb, tb)
                    } else {
                        base_raw
                    };
                    pkt.pts = pkt.pts.checked_sub(start_in_tb).unwrap_or(pkt.pts);
                    pkt.dts = pkt.dts.checked_sub(start_in_tb).unwrap_or(pkt.dts);
                }
                pkt.track_id = self.target_track_id;
                self.sent_packets += 1;
                out.push((0, GraphItem::Packet(pkt)));
            }
            return Ok(out);
        }
        self.pre_gop.clear();
        self.in_clip_pre_kf.clear();
        Ok(Vec::new())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Executes a mixed-mode `SmartCutPlan` (`ReencodeHead` + `CopyInterior` + `ReencodeTail`)
/// inside a single `wedeo-graph` node when a same-codec encoder is available.
struct SmartCutVideoNode {
    name: String,
    inputs: [PortContract; 1],
    outputs: [PortContract; 1],
    target_track_id: TrackId,
    plan: wedeo::graph::SmartCutPlan,
    timeline: wedeo::graph::Timeline,
    decoder: Box<dyn Decoder>,
    encoder: Box<dyn Encoder>,
    active_seg: usize,
    force_next_key: bool,
    health: StreamHealth,
    buffered: VecDeque<Packet>,
}

impl SmartCutVideoNode {
    fn new(
        in_contract: PacketContract,
        out_contract: PacketContract,
        target_track_id: TrackId,
        plan: wedeo::graph::SmartCutPlan,
        timeline: wedeo::graph::Timeline,
        decoder: Box<dyn Decoder>,
        encoder: Box<dyn Encoder>,
    ) -> Self {
        Self {
            name: "smart_cut_video".to_string(),
            inputs: [PortContract::Packet(in_contract)],
            outputs: [PortContract::Packet(out_contract)],
            target_track_id,
            plan,
            timeline,
            decoder,
            encoder,
            active_seg: 0,
            force_next_key: true,
            health: StreamHealth::new(),
            buffered: VecDeque::new(),
        }
    }

    fn map_pts(&self, pts: Timestamp, tb: Rational) -> Timestamp {
        self.timeline
            .coded_to_presentation(wedeo::graph::CodedTime(pts), tb)
            .map_or(pts, |p| p.0)
    }

    fn flush_reencode_segment(
        &mut self,
        pts_start: Timestamp,
        pts_end: Timestamp,
        seg_tb: Rational,
        out: &mut Vec<(usize, GraphItem)>,
    ) -> Result<()> {
        let _ = self.decoder.send_packet(None)?;
        loop {
            match self.decoder.receive()? {
                RecvStatus::Ready(MediaUnit::Video(mut frame)) => {
                    let ftb = if frame.time_base.is_valid() {
                        frame.time_base
                    } else {
                        seg_tb
                    };
                    let in_range = frame.pts.get().is_some_and(|p| {
                        let p_seg = rescale_q_rnd(p, ftb, seg_tb, Rounding::NearInf, true);
                        p_seg >= pts_start.raw() && p_seg < pts_end.raw()
                    });
                    if in_range {
                        frame.pts = self.map_pts(frame.pts, ftb);
                        let hint = EncodeHint {
                            force_keyframe: self.force_next_key,
                            target_qp: None,
                        };
                        self.force_next_key = false;
                        if self
                            .encoder
                            .send_unit(Some(&MediaUnit::Video(frame.clone())), hint)?
                            == SendStatus::Full
                        {
                            self.drain_encoder(out)?;
                            let _ = self
                                .encoder
                                .send_unit(Some(&MediaUnit::Video(frame)), hint)?;
                        }
                        self.drain_encoder(out)?;
                    }
                }
                RecvStatus::Ready(_) => {}
                RecvStatus::NeedMore | RecvStatus::Eof => break,
            }
        }
        let _ = self.encoder.send_unit(None, EncodeHint::default())?;
        self.drain_encoder(out)?;
        self.decoder.flush();
        self.encoder.flush();
        self.force_next_key = true;
        Ok(())
    }

    fn drain_encoder(&mut self, out: &mut Vec<(usize, GraphItem)>) -> Result<()> {
        while let RecvStatus::Ready(mut pkt) = self.encoder.receive_packet()? {
            pkt.track_id = self.target_track_id;
            out.push((0, GraphItem::Packet(pkt)));
        }
        Ok(())
    }

    fn process_buffered(&mut self, out: &mut Vec<(usize, GraphItem)>) -> Result<()> {
        while self.active_seg < self.plan.segments.len() {
            let seg = self.plan.segments[self.active_seg].clone();
            match seg {
                wedeo::graph::GopSegment::CopyInterior {
                    pts_start,
                    pts_end,
                    time_base,
                    ..
                } => {
                    while let Some(pkt) = self.buffered.front() {
                        let ptb = if pkt.time_base.is_valid() {
                            pkt.time_base
                        } else {
                            time_base
                        };
                        let p_raw = pkt.pts.get().or_else(|| pkt.dts.get()).unwrap_or(0);
                        let p_seg = rescale_q(p_raw, ptb, time_base);
                        if p_seg < pts_start.raw() {
                            self.buffered.pop_front();
                            continue;
                        }
                        if p_seg >= pts_end.raw() {
                            self.active_seg += 1;
                            break;
                        }
                        let mut cp = self.buffered.pop_front().unwrap();
                        cp.pts = self.map_pts(cp.pts, ptb);
                        cp.dts = self.map_pts(cp.dts, ptb);
                        cp.track_id = self.target_track_id;
                        out.push((0, GraphItem::Packet(cp)));
                    }
                    if self.buffered.is_empty() {
                        break;
                    }
                }
                wedeo::graph::GopSegment::ReencodeHead {
                    decode_from,
                    pts_start,
                    pts_end,
                    time_base,
                    ..
                }
                | wedeo::graph::GopSegment::ReencodeTail {
                    decode_from,
                    pts_start,
                    pts_end,
                    time_base,
                    ..
                } => {
                    let mut finished_seg = false;
                    while let Some(pkt) = self.buffered.front() {
                        let ptb = if pkt.time_base.is_valid() {
                            pkt.time_base
                        } else {
                            time_base
                        };
                        let p_raw = pkt.pts.get().or_else(|| pkt.dts.get()).unwrap_or(0);
                        let p_seg = rescale_q(p_raw, ptb, time_base);
                        if p_seg < decode_from.raw() {
                            self.buffered.pop_front();
                            continue;
                        }
                        if p_seg >= pts_end.raw() {
                            self.flush_reencode_segment(pts_start, pts_end, time_base, out)?;
                            self.active_seg += 1;
                            finished_seg = true;
                            break;
                        }
                        let pkt = self.buffered.pop_front().unwrap();
                        let _ = self.decoder.send_packet(Some(&pkt))?;
                    }
                    if !finished_seg {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

impl GraphNode for SmartCutVideoNode {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_contracts(&self) -> &[PortContract] {
        &self.inputs
    }

    fn output_contracts(&self) -> &[PortContract] {
        &self.outputs
    }

    fn process(
        &mut self,
        _input_port: usize,
        item: GraphItem,
        _pool: &BufferPool,
    ) -> Result<Vec<(usize, GraphItem)>> {
        let GraphItem::Packet(pkt) = item else {
            return Err(Error::invalid_argument(
                "smart_cut_video",
                "expected GraphItem::Packet",
            ));
        };
        self.buffered.push_back(pkt);
        let mut out = Vec::new();
        self.process_buffered(&mut out)?;
        Ok(out)
    }

    fn flush(&mut self, _pool: &BufferPool) -> Result<Vec<(usize, GraphItem)>> {
        let mut out = Vec::new();
        self.process_buffered(&mut out)?;
        if self.active_seg < self.plan.segments.len() {
            let seg = self.plan.segments[self.active_seg].clone();
            match seg {
                wedeo::graph::GopSegment::ReencodeHead {
                    pts_start,
                    pts_end,
                    time_base,
                    ..
                }
                | wedeo::graph::GopSegment::ReencodeTail {
                    pts_start,
                    pts_end,
                    time_base,
                    ..
                } => {
                    self.flush_reencode_segment(pts_start, pts_end, time_base, &mut out)?;
                }
                wedeo::graph::GopSegment::CopyInterior { .. } => {}
            }
            self.active_seg += 1;
        }
        self.health.merge(self.decoder.health());
        Ok(out)
    }

    fn health(&self) -> Option<&StreamHealth> {
        Some(&self.health)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
