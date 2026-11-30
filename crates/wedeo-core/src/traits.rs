use std::sync::Arc;

use crate::buffer::{Buffer, BufferPool};
use crate::error::{ErrorPolicy, RecvStatus, Result, SendStatus, StreamHealth};
use crate::io::{ByteSink, ByteSource};
use crate::media::{
    CodecId, ContainerHeader, MediaType, MediaUnit, Packet, SeekTarget, TrackDescriptor, TrackId,
};

/// Boundary-only schema metadata for CLI/JSON option validation (library code uses typed structs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OptionKind {
    Int { min: i64, max: i64 },
    Float { min: f64, max: f64 },
    Bool,
    Str,
    Enum(&'static [&'static str]),
}

/// Static descriptor for one configurable option exposed at CLI/JSON boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionSchema {
    pub name: &'static str,
    pub kind: OptionKind,
    pub default: &'static str,
    pub help: &'static str,
}

/// FFmpeg boolean AVOptions whose accepted numeric range is zero through one.
pub fn parse_bool_option(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "y" | "yes" | "enable" | "enabled" | "on" => Some(true),
        "false" | "n" | "no" | "disable" | "disabled" | "off" | "" => Some(false),
        _ => match value.trim_start().parse::<i64>().ok()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        },
    }
}

/// Static descriptor for a container demuxer implementation.
#[derive(Debug, Clone, Copy)]
pub struct DemuxerDescriptor {
    pub name: &'static str,
    pub long_name: &'static str,
    pub extensions: &'static [&'static str],
    pub mime_types: &'static [&'static str],
}

/// A replacement Ogg logical stream with initialization and comments but no audio packets.
#[derive(Clone, Debug)]
pub struct EmptyOggLink {
    pub header: Arc<ContainerHeader>,
    pub track_id: TrackId,
    pub origin: i64,
    pub time_base: crate::Rational,
}

/// Ordered input to remuxing. Container-only events contribute no packet or decoded unit.
pub enum DemuxItem {
    Packet(Packet),
    EmptyOggLink(EmptyOggLink),
}

impl DemuxItem {
    /// Packet-only consumers skip metadata-only links, including at the end of a file.
    pub fn next_packet(demux: &mut dyn Demuxer) -> Result<RecvStatus<Packet>> {
        loop {
            return Ok(match demux.read_item()? {
                RecvStatus::Ready(Self::Packet(p)) => RecvStatus::Ready(p),
                RecvStatus::Ready(Self::EmptyOggLink(_)) => continue,
                RecvStatus::NeedMore => RecvStatus::NeedMore,
                RecvStatus::Eof => RecvStatus::Eof,
            });
        }
    }
}

/// Container demuxer owning its `ByteSource` cleanly (no borrowed-I/O `DeadIo` hacks).
pub trait Demuxer: Send {
    fn header(&self) -> &ContainerHeader;
    /// Wire codec name when the container view differs from the decoder's raw-packet codec.
    fn reported_codec_name(&self, _track: TrackId) -> Option<&'static str> {
        None
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>>;
    /// Deliver container events in physical order alongside the ordinary packets.
    fn read_item(&mut self) -> Result<RecvStatus<DemuxItem>> {
        Ok(match self.read_packet()? {
            RecvStatus::Ready(p) => RecvStatus::Ready(DemuxItem::Packet(p)),
            RecvStatus::NeedMore => RecvStatus::NeedMore,
            RecvStatus::Eof => RecvStatus::Eof,
        })
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()>;
    /// Position an indexed stream-copy at a whole-packet anchor on the movie
    /// presentation clock (microseconds). False leaves the current cursor intact.
    fn seek_for_packet_copy(&mut self, _movie_us: i64) -> Result<bool> {
        Ok(false)
    }
    /// The packet index also supplies decoder preroll for FFmpeg input seeks.
    fn indexed_decode_seek(&self) -> bool {
        false
    }
    /// Before reading an edit-preserving remux, expose the stored packets and
    /// original container edits for this track. Ordinary streams need no change.
    fn preserve_track_edits(&mut self, _track: TrackId) -> Result<()> {
        Ok(())
    }
    /// Add a separate stored-packet port when one input track is both copied
    /// and decoded. Return its port index, or None for an ordinary timeline.
    fn add_stored_edit_track(&mut self, _track: TrackId) -> Result<Option<usize>> {
        Ok(None)
    }
    /// After physical verification, replay only tracks whose edit sequence
    /// changes decoded output order. The default has no second pass.
    fn replay_edited_tracks(&mut self) -> Result<Vec<TrackId>> {
        Ok(Vec::new())
    }
    fn health(&self) -> &StreamHealth;
}

/// Select a presentation timeline, an FFprobe packet view, or complete coded-media verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemuxPurpose {
    Playback,
    PacketCopySeek,
    DecodeInputSeek,
    PacketReport,
    Verify,
}

/// FFmpeg input analysis budget. A zero duration selects the format default.
#[derive(Clone, Copy, Debug)]
pub struct ProbeLimits {
    pub duration_us: i64,
    pub bytes: u64,
}
impl Default for ProbeLimits {
    fn default() -> Self {
        Self {
            duration_us: 0,
            bytes: 5_000_000,
        }
    }
}

/// APNG input playback and delay policy. A zero play count on the wire denotes an infinite loop.
#[derive(Clone, Copy, Debug)]
pub struct ApngOptions {
    pub ignore_loop: bool,
    pub default_fps: u32,
    pub max_fps: u32,
}
impl Default for ApngOptions {
    fn default() -> Self {
        Self {
            ignore_loop: true,
            default_fps: 15,
            max_fps: 0,
        }
    }
}

/// Millisecond timing policy for the animated WebP demuxer.
#[derive(Clone, Copy, Debug)]
pub struct WebpOptions {
    pub min_delay: u32,
    pub default_delay: u32,
    pub max_delay: u32,
    pub use_background: bool,
}
impl Default for WebpOptions {
    fn default() -> Self {
        Self {
            min_delay: 10,
            default_delay: 100,
            max_delay: 0x00ff_ffff,
            use_background: false,
        }
    }
}
/// Options scoped to one demuxer instance.
#[derive(Clone, Copy, Debug, Default)]
pub struct DemuxOptions {
    pub apng: Option<ApngOptions>,
    pub webp: Option<WebpOptions>,
    pub ignore_animation_loop: Option<bool>,
    pub probe: Option<ProbeLimits>,
    pub ignore_editlist: Option<bool>,
}
impl DemuxOptions {
    pub fn check_animation_format(self, format: &str) -> Result<()> {
        let png = matches!(format, "png" | "apng");
        if self.apng.is_some() && !png
            || self.webp.is_some() && format != "webp_anim"
            || self.ignore_animation_loop.is_some() && !png && format != "webp_anim"
        {
            return Err(crate::Error::invalid_argument(
                "demux",
                "animation input options do not apply to this format",
            ));
        }
        Ok(())
    }

    pub fn png_options(self) -> Option<ApngOptions> {
        if let Some(ignore_loop) = self.ignore_animation_loop {
            Some(ApngOptions {
                ignore_loop,
                ..self.apng.unwrap_or_default()
            })
        } else {
            self.apng
        }
    }
    pub fn with_probe(mut self, fallback: Option<ProbeLimits>) -> Self {
        self.probe = self.probe.or(fallback);
        self
    }

    pub fn check_non_movie_options(self) -> Result<()> {
        if self.ignore_editlist.is_some() {
            return Err(crate::Error::invalid_argument(
                "demux",
                "ignore_editlist requires an MP4 or MOV input",
            ));
        }
        Ok(())
    }
}

/// Factory for probing and opening a container demuxer.
pub trait DemuxerFactory: Send + Sync {
    fn descriptor(&self) -> &DemuxerDescriptor;
    /// Return confidence score in `0..=100` (`0` = no match, `100` = definite match).
    fn probe(&self, head: &[u8], ext: Option<&str>) -> u8;
    /// Some readers expose file packet positions in addition to decoded timelines.
    fn probe_for_report(&self, head: &[u8], ext: Option<&str>) -> u8 {
        self.probe(head, ext)
    }
    fn open(&self, source: Box<dyn ByteSource>, policy: ErrorPolicy) -> Result<Box<dyn Demuxer>>;
    /// Select a packet-copy reader when an indexed input seek was requested.
    fn open_for_packet_copy_seek(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        self.open(source, policy)
    }
    fn open_for_decode_seek(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        self.open(source, policy)
    }
    fn open_with_purpose(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
    ) -> Result<Box<dyn Demuxer>> {
        match purpose {
            DemuxPurpose::Playback => self.open(source, policy),
            DemuxPurpose::DecodeInputSeek => self.open_for_decode_seek(source, policy),
            DemuxPurpose::PacketCopySeek => self.open_for_packet_copy_seek(source, policy),
            DemuxPurpose::PacketReport => self.open_for_probe(source, policy),
            DemuxPurpose::Verify => self.open_for_verify(source, policy),
        }
    }
    /// Open with a discovery budget for stream selection. Formats without a
    /// timed discovery pass use their ordinary opening and seek semantics.
    fn open_with_probe(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
        _limits: ProbeLimits,
    ) -> Result<Box<dyn Demuxer>> {
        self.open_with_purpose(source, policy, purpose)
    }
    fn open_with_options(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
        purpose: DemuxPurpose,
        options: DemuxOptions,
    ) -> Result<Box<dyn Demuxer>> {
        options.check_non_movie_options()?;
        match options.probe {
            Some(limits) => self.open_with_probe(source, policy, purpose, limits),
            None => self.open_with_purpose(source, policy, purpose),
        }
    }
    /// Open for packet inspection, retaining transport framing and file interleaving.
    fn open_for_probe(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        self.open(source, policy)
    }
    /// Include stored samples outside presentation edits for integrity checks.
    fn open_for_verify(
        &self,
        source: Box<dyn ByteSource>,
        policy: ErrorPolicy,
    ) -> Result<Box<dyn Demuxer>> {
        self.open(source, policy)
    }
    fn options(&self) -> &'static [OptionSchema] {
        &[]
    }
}

/// Static descriptor for a container muxer implementation.
#[derive(Debug, Clone, Copy)]
pub struct MuxerDescriptor {
    pub name: &'static str,
    pub long_name: &'static str,
    pub extensions: &'static [&'static str],
    pub mime_types: &'static [&'static str],
    pub default_video: CodecId,
    pub default_audio: CodecId,
}

/// Container muxer owning its `ByteSink` (supports both seekable files and non-seekable pipes).
pub trait Muxer: Send {
    /// A common output origin must be established by the first interleaved DTS.
    fn needs_dts_order(&self) -> bool {
        false
    }

    fn write_header(&mut self, header: &ContainerHeader) -> Result<()>;
    fn write_packet(&mut self, pkt: &Packet) -> Result<()>;
    /// Write a packet selected by the interleaver. Containers that choose a
    /// common presentation origin can inspect the rest of its bounded queue.
    fn write_interleaved_packet(
        &mut self,
        pkt: &Packet,
        _queued: &mut dyn Iterator<Item = &Packet>,
    ) -> Result<()> {
        self.write_packet(pkt)
    }
    fn write_empty_ogg_link(&mut self, _link: &EmptyOggLink) -> Result<()> {
        Err(crate::Error::unsupported(
            "muxer",
            "packet copy to this container cannot preserve Ogg link boundaries; copy to Ogg or encode the audio",
        ))
    }
    fn finalize(self: Box<Self>) -> Result<()>;
}

/// Factory for creating a container muxer.
pub trait MuxerFactory: Send + Sync {
    fn descriptor(&self) -> &MuxerDescriptor;
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>>;
    fn options(&self) -> &'static [OptionSchema] {
        &[]
    }
}

/// Shared runtime resources passed when opening a `Decoder` or `Encoder`.
#[derive(Debug, Clone)]
pub struct CodecContext {
    pub pool: Arc<BufferPool>,
    /// Worker thread budget (`0` = auto, `1` = inline/no threads spawned).
    pub threads: usize,
    pub error_policy: ErrorPolicy,
}

impl CodecContext {
    pub fn new(pool: Arc<BufferPool>) -> Self {
        Self {
            pool,
            threads: 0,
            error_policy: ErrorPolicy::Resilient,
        }
    }
}

impl Default for CodecContext {
    fn default() -> Self {
        Self::new(BufferPool::new())
    }
}

/// Static descriptor for a decoder implementation.
#[derive(Debug, Clone, Copy)]
pub struct DecoderDescriptor {
    pub codec_id: CodecId,
    pub name: &'static str,
    pub long_name: &'static str,
    pub media_type: MediaType,
}

/// Stateful media decoder (`Packet` -> `MediaUnit`).
pub trait Decoder: Send {
    /// Submit a compressed packet, or `None` to flush/drain end-of-stream.
    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<SendStatus>;
    /// Pull the next decoded `MediaUnit`.
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>>;
    /// Reset internal decoder state (e.g. after seeking).
    fn flush(&mut self);
    /// Number of encoded frames for which this decoder successfully checked
    /// a frame CRC since opening. Decoders without a frame check report zero.
    fn verified_frame_crcs(&self) -> u64 {
        0
    }
    fn health(&self) -> &StreamHealth;
}

/// Factory for opening a `Decoder`.
pub trait DecoderFactory: Send + Sync {
    fn descriptor(&self) -> &DecoderDescriptor;
    fn open(&self, track: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>>;
    /// Open with FFmpeg reconstruction rules when a codec has multiple supported interpretations.
    fn open_ffmpeg(&self, track: &TrackDescriptor, ctx: CodecContext) -> Result<Box<dyn Decoder>> {
        self.open(track, ctx)
    }
    fn options(&self) -> &'static [OptionSchema] {
        &[]
    }
}

/// Per-frame encoder hint (keyframe forcing for smart-cut/CMAF, optional QP override).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EncodeHint {
    pub force_keyframe: bool,
    pub target_qp: Option<i32>,
}

/// Rate-control pass mode for encoders supporting 2-pass encoding.
#[derive(Debug, Clone, Default)]
pub enum PassMode {
    #[default]
    Single,
    FirstPass,
    SecondPass(Buffer),
}

/// Static descriptor for an encoder implementation.
#[derive(Debug, Clone, Copy)]
pub struct EncoderDescriptor {
    pub codec_id: CodecId,
    pub name: &'static str,
    pub long_name: &'static str,
    pub media_type: MediaType,
}

/// Stateful media encoder (`MediaUnit` -> `Packet`) with first-class `extradata()` plumbing.
pub trait Encoder: Send {
    /// Codec configuration record (`avcC`, `hvcC`, `av1C`, `AudioSpecificConfig`), ready after `open`.
    fn extradata(&self) -> &[u8];
    /// Predicted coded extent for exactly this many submitted PCM sample frames.
    fn gapless_for_input(&self, _samples: u64) -> Option<crate::AudioGapless> {
        None
    }
    /// Set the trellis depth for subsequently encoded ADPCM blocks (zero selects the ordinary encoder).
    fn set_trellis(&mut self, depth: u8) -> Result<()> {
        if depth == 0 {
            Ok(())
        } else {
            Err(crate::Error::unsupported(
                "encoder",
                "trellis is unsupported",
            ))
        }
    }
    /// Submit a decoded unit with optional hint, or `None` to drain end-of-stream.
    fn send_unit(&mut self, unit: Option<&MediaUnit>, hint: EncodeHint) -> Result<SendStatus>;
    /// Pull the next encoded `Packet`.
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>>;
    /// Retrieve collected first-pass rate-control statistics (if `PassMode::FirstPass`).
    fn take_pass_stats(&mut self) -> Option<Buffer> {
        None
    }
    /// Reset internal encoder state.
    fn flush(&mut self);
}

/// Factory for opening an `Encoder`.
pub trait EncoderFactory: Send + Sync {
    fn descriptor(&self) -> &EncoderDescriptor;
    fn open(
        &self,
        track: &TrackDescriptor,
        ctx: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>>;
    /// Open with codec-specific settings. Factories that do not expose settings
    /// retain their ordinary open path for an empty option list.
    fn open_with_options(
        &self,
        track: &TrackDescriptor,
        ctx: CodecContext,
        pass: PassMode,
        options: &[(&str, &str)],
    ) -> Result<Box<dyn Encoder>> {
        if !options.is_empty() {
            return Err(crate::Error::unsupported(
                "encoder",
                "unsupported encoder settings",
            ));
        }
        self.open(track, ctx, pass)
    }
    /// Open with an explicit compression level when the codec implements one.
    fn open_with_compression_level(
        &self,
        _track: &TrackDescriptor,
        _ctx: CodecContext,
        _pass: PassMode,
        _level: i32,
    ) -> Result<Box<dyn Encoder>> {
        Err(crate::Error::unsupported(
            "encoder",
            "compression level is unsupported",
        ))
    }
    fn options(&self) -> &'static [OptionSchema] {
        &[]
    }
}
