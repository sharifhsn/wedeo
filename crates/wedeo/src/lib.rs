//! # wedeo
//!
//! Pure-Rust Universal A/V Adapter — ergonomic facade, deterministic
//! [`Registry`] builders, and typed [`audio::AudioReader`] /
//! [`video::VideoReader`] APIs.
//!
//! Licensed under `LGPL-2.1-or-later`.

#![forbid(unsafe_code)]

#[cfg(any(feature = "png", feature = "webp-animation"))]
mod animation;
pub mod audio;
#[cfg(feature = "gif")]
mod gif_movie;
#[cfg(feature = "jpeg2000")]
pub mod jpeg2000;
#[cfg(feature = "png")]
mod png;
#[cfg(feature = "webp-animation")]
mod webp_anim;
#[cfg(feature = "png")]
pub use png::{create_apng_muxer, write_rgba8_png};
#[cfg(feature = "webp-animation")]
pub use webp_anim::{create_webp_muxer, open_webp_sequence};
#[cfg(feature = "ffv1-decode")]
mod ffv1_decode;
#[cfg(feature = "hevc-decode")]
mod hevc_annexb;
#[cfg(feature = "hevc-decode")]
mod hevc_decode;
#[cfg(feature = "mjpeg")]
mod mjpeg;
#[cfg(feature = "mpeg12")]
mod mpeg12_decode;
#[cfg(feature = "mpeg4")]
mod mpeg4_decode;
#[cfg(feature = "prores")]
mod prores;
#[cfg(feature = "prores")]
pub use prores::prores_output_format;
pub mod raw_video;
mod reader;
#[cfg(feature = "video-ops")]
pub mod still_group;
#[cfg(any(
    feature = "mjpeg-encode",
    feature = "prores",
    feature = "vp8-encode",
    feature = "vp9-encode",
    feature = "ffv1-encode",
    feature = "hevc-encode"
))]
mod video_encode;
#[cfg(feature = "vp8")]
mod vp8;
pub use reader::{
    open_demuxer, open_demuxer_with_options, open_demuxer_with_probe, open_demuxer_with_purpose,
    open_packet_demuxer,
};
pub mod video;

pub use wedeo_core as core;

// ---------------------------------------------------------------------------
// Core top-level re-exports (wedeo-core)
// ---------------------------------------------------------------------------

pub use wedeo_core::{
    AudioBlock, AudioStreamParams, BorderPadding, BorderedPlane, Buffer, BufferPool, ByteSink,
    ByteSource, Channel, ChannelLayout, ChromaLocation, CodecContext, CodecId, ColorDesc,
    ColorModel, ColorPrimaries, ColorRange, CompOrder, ContainerHeader, CropRect, Decoder,
    DecoderFactory, Demuxer, DemuxerFactory, EncodeHint, Encoder, EncoderFactory, Endian, Error,
    ErrorKind, ErrorPolicy, FileSink, FileSource, FrameFlags, GpuDeviceId, GpuSurface, HealthEvent,
    HealthIssue, MatrixCoefficients, MediaType, MediaUnit, MemoryDomain, MemorySink, MemorySource,
    Metadata, Muxer, MuxerFactory, Packet, PacketFlags, PassMode, PictureType, PixelLayout,
    PlanePacking, Rational, RecvStatus, Registry, Result, SampleDepth, SampleFormat, SampleTrim,
    SeekTarget, SendStatus, SideData, StreamHealth, StreamParams, Subsampling, SubtitleEvent,
    SubtitlePayload, TIME_BASE, TIME_BASE_Q, TimedData, Timestamp, TrackDescriptor, TrackId,
    TransferCharacteristic, VideoFrame, VideoStorage, VideoStreamParams,
};

// ---------------------------------------------------------------------------
// Feature-gated Layer 1 re-exports
// ---------------------------------------------------------------------------

#[cfg(feature = "audio-ops")]
pub use wedeo_audio_ops as audio_ops;

#[cfg(feature = "video-ops")]
pub use wedeo_video_ops as video_ops;

#[cfg(feature = "syntax")]
pub use wedeo_syntax as syntax;

#[cfg(feature = "graph")]
pub use wedeo_graph as graph;

#[cfg(feature = "gpu-wgpu")]
pub use wedeo_gpu_wgpu as gpu_wgpu;

// ---------------------------------------------------------------------------
// Feature-gated Layer 2 format & codec re-exports
// ---------------------------------------------------------------------------

/// Enabled container format crates.
pub mod formats {
    #[cfg(feature = "avi")]
    pub use wedeo_format_avi as avi;
    #[cfg(feature = "ivf")]
    pub use wedeo_format_ivf as ivf;
    #[cfg(feature = "mkv")]
    pub use wedeo_format_mkv as mkv;
    #[cfg(feature = "mp4")]
    pub use wedeo_format_mp4 as mp4;
    #[cfg(feature = "mxf")]
    pub use wedeo_format_mxf as mxf;
    #[cfg(feature = "mpegts")]
    pub use wedeo_format_ts as ts;
    #[cfg(feature = "wav")]
    pub use wedeo_format_wav as wav;
    #[cfg(feature = "au")]
    pub use wedeo_format_wav::au;
}

/// Enabled codec and adapter crates.
pub mod codecs {
    #[cfg(feature = "h264")]
    pub use wedeo_codec_h264 as h264;
    #[cfg(feature = "pcm")]
    pub use wedeo_codec_pcm as pcm;
    #[cfg(feature = "vp9")]
    pub use wedeo_codec_vp9 as vp9;
    #[cfg(feature = "rav1d")]
    pub use wedeo_rav1d as rav1d;
    #[cfg(feature = "rav1e")]
    pub use wedeo_rav1e as rav1e;
    #[cfg(feature = "symphonia")]
    pub use wedeo_symphonia as symphonia;
}

// ---------------------------------------------------------------------------
// Raw elementary stream DemuxerFactory adapter (via wedeo-syntax::raw)
// ---------------------------------------------------------------------------

#[cfg(feature = "syntax")]
mod raw_demuxers {
    use std::marker::PhantomData;
    use std::sync::Arc;

    use wedeo_core::{
        ByteSource, Demuxer, DemuxerDescriptor, DemuxerFactory, ErrorPolicy, Registry, Result,
    };
    use wedeo_syntax::aac::AacAdtsFramer;
    use wedeo_syntax::av1::Av1ObuFramer;
    use wedeo_syntax::h264::H264AnnexBFramer;
    use wedeo_syntax::hevc::HevcAnnexBFramer;
    use wedeo_syntax::raw::{ElementaryFramer, RawStreamDemuxer};

    struct RawDemuxerFactory<F> {
        descriptor: &'static DemuxerDescriptor,
        _marker: PhantomData<fn() -> F>,
    }

    impl<F: ElementaryFramer + Default + 'static> DemuxerFactory for RawDemuxerFactory<F> {
        fn descriptor(&self) -> &DemuxerDescriptor {
            self.descriptor
        }

        fn probe(&self, head: &[u8], ext: Option<&str>) -> u8 {
            let score = F::probe(head);
            if score > 0 {
                return score;
            }
            if let Some(ext) = ext.map(|e| e.trim_start_matches('.'))
                && self
                    .descriptor
                    .extensions
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(ext))
            {
                return 15;
            }
            0
        }

        fn open_for_probe(
            &self,
            source: Box<dyn ByteSource>,
            policy: ErrorPolicy,
        ) -> Result<Box<dyn Demuxer>> {
            let mut framer = F::default();
            framer.preserve_transport();
            Ok(Box::new(RawStreamDemuxer::open(source, framer, policy)?))
        }

        fn open(
            &self,
            source: Box<dyn ByteSource>,
            policy: ErrorPolicy,
        ) -> Result<Box<dyn Demuxer>> {
            Ok(Box::new(RawStreamDemuxer::open(
                source,
                F::default(),
                policy,
            )?))
        }
    }

    pub(crate) fn register_raw_demuxers(reg: &mut Registry) {
        reg.register_muxer(Arc::new(wedeo_syntax::aac::AdtsMuxerFactory));
        #[cfg(feature = "mpeg12")]
        {
            use wedeo_syntax::mpeg12::Elementary;
            static MPEG1: DemuxerDescriptor = DemuxerDescriptor {
                name: "mpeg1video",
                long_name: "MPEG-1 elementary video",
                extensions: &["m1v"],
                mime_types: &[],
            };
            static MPEG2: DemuxerDescriptor = DemuxerDescriptor {
                name: "mpeg2video",
                long_name: "MPEG-2 elementary video",
                extensions: &["m2v"],
                mime_types: &[],
            };
            reg.register_demuxer(Arc::new(RawDemuxerFactory::<Elementary<false>> {
                descriptor: &MPEG1,
                _marker: PhantomData,
            }));
            reg.register_demuxer(Arc::new(RawDemuxerFactory::<Elementary<true>> {
                descriptor: &MPEG2,
                _marker: PhantomData,
            }));
        }
        static H264_DESC: DemuxerDescriptor = DemuxerDescriptor {
            name: "h264",
            long_name: "Raw H.264 Annex B elementary stream",
            extensions: &["h264", "264"],
            mime_types: &["video/h264"],
        };
        static HEVC_DESC: DemuxerDescriptor = DemuxerDescriptor {
            name: "hevc",
            long_name: "Raw HEVC/H.265 Annex B elementary stream",
            extensions: &["hevc", "h265", "265"],
            mime_types: &["video/hevc"],
        };
        static AV1_DESC: DemuxerDescriptor = DemuxerDescriptor {
            name: "av1",
            long_name: "Raw AV1 OBU elementary stream",
            extensions: &["av1", "obu"],
            mime_types: &["video/av1"],
        };
        reg.register_muxer(Arc::new(wedeo_syntax::hevc::output::Factory));
        reg.register_muxer(Arc::new(wedeo_syntax::aac::LatmMuxerFactory));
        reg.register_demuxer(Arc::new(
            RawDemuxerFactory::<wedeo_syntax::aac::LoasFramer> {
                descriptor: &DemuxerDescriptor {
                    name: "loas",
                    long_name: "Low Overhead Audio Stream",
                    extensions: &["loas", "latm"],
                    mime_types: &["audio/MP4A-LATM"],
                },
                _marker: PhantomData,
            },
        ));
        static AAC_DESC: DemuxerDescriptor = DemuxerDescriptor {
            name: "aac",
            long_name: "Raw AAC ADTS elementary stream",
            extensions: &["aac", "adts"],
            mime_types: &["audio/aac"],
        };

        reg.register_demuxer(Arc::new(RawDemuxerFactory::<H264AnnexBFramer> {
            descriptor: &H264_DESC,
            _marker: PhantomData,
        }));
        reg.register_demuxer(Arc::new(RawDemuxerFactory::<HevcAnnexBFramer> {
            descriptor: &HEVC_DESC,
            _marker: PhantomData,
        }));
        reg.register_demuxer(Arc::new(RawDemuxerFactory::<Av1ObuFramer> {
            descriptor: &AV1_DESC,
            _marker: PhantomData,
        }));
        reg.register_demuxer(Arc::new(RawDemuxerFactory::<AacAdtsFramer> {
            descriptor: &AAC_DESC,
            _marker: PhantomData,
        }));
    }
}

// ---------------------------------------------------------------------------
// Registry builders
// ---------------------------------------------------------------------------

/// Build a [`Registry`] containing **only** native pure-Rust formats, codecs,
/// and raw elementary stream demuxers (zero external adapters).
pub fn native_registry() -> Registry {
    let mut reg = Registry::new();

    #[cfg(feature = "png")]
    png::register(&mut reg);
    #[cfg(feature = "gif")]
    gif_movie::register(&mut reg);
    #[cfg(feature = "webp-animation")]
    webp_anim::register(&mut reg);

    raw_video::register(&mut reg);
    // Native container formats first (highest probe priority).
    #[cfg(feature = "mpegts")]
    {
        reg.register_demuxer(std::sync::Arc::new(wedeo_format_ts::Factory));
        reg.register_demuxer(std::sync::Arc::new(wedeo_format_ts::program::Factory));
        reg.register_muxer(std::sync::Arc::new(wedeo_format_ts::write::Factory));
    }
    #[cfg(feature = "wav")]
    wedeo_format_wav::register_wav(&mut reg);
    #[cfg(feature = "wav")]
    wedeo_format_wav::raw_pcm::register(&mut reg);
    #[cfg(feature = "au")]
    wedeo_format_wav::au::register_au(&mut reg);
    #[cfg(feature = "mp4")]
    wedeo_format_mp4::register_mp4(&mut reg);
    #[cfg(feature = "mkv")]
    wedeo_format_mkv::register_mkv(&mut reg);
    #[cfg(feature = "mxf")]
    wedeo_format_mxf::register(&mut reg);
    #[cfg(feature = "avi")]
    wedeo_format_avi::register(&mut reg);
    #[cfg(feature = "ivf")]
    wedeo_format_ivf::register_ivf(&mut reg);

    #[cfg(feature = "vp8")]
    vp8::register(&mut reg);

    #[cfg(feature = "mjpeg-encode")]
    reg.register_encoder(std::sync::Arc::new(video_encode::Factory::Mjpeg));
    #[cfg(feature = "vp8-encode")]
    reg.register_encoder(std::sync::Arc::new(video_encode::Factory::Vp8));
    #[cfg(feature = "vp9-encode")]
    reg.register_encoder(std::sync::Arc::new(video_encode::Factory::Vp9));

    #[cfg(feature = "hevc-encode")]
    reg.register_encoder(std::sync::Arc::new(video_encode::Factory::Hevc));

    #[cfg(feature = "hevc-decode")]
    reg.register_decoder(std::sync::Arc::new(hevc_decode::Factory));

    #[cfg(feature = "ffv1-decode")]
    reg.register_decoder(std::sync::Arc::new(ffv1_decode::Factory));
    #[cfg(feature = "ffv1-encode")]
    reg.register_encoder(std::sync::Arc::new(video_encode::Factory::Ffv1));

    #[cfg(feature = "prores")]
    reg.register_decoder(std::sync::Arc::new(prores::Factory));
    #[cfg(feature = "prores")]
    reg.register_encoder(std::sync::Arc::new(video_encode::Factory::Prores));

    #[cfg(feature = "jpeg2000")]
    jpeg2000::register(&mut reg);
    #[cfg(feature = "mjpeg")]
    reg.register_decoder(std::sync::Arc::new(mjpeg::Factory));
    #[cfg(feature = "mpeg4")]
    reg.register_decoder(std::sync::Arc::new(mpeg4_decode::Factory));
    #[cfg(feature = "mpeg12")]
    for codec in [CodecId::Mpeg1video, CodecId::Mpeg2video] {
        reg.register_decoder(std::sync::Arc::new(mpeg12_decode::Factory(codec)));
    }

    // Native codecs.
    #[cfg(feature = "pcm")]
    wedeo_codec_pcm::register_pcm(&mut reg);
    #[cfg(feature = "h264")]
    wedeo_codec_h264::register_h264(&mut reg);
    #[cfg(feature = "vp9")]
    wedeo_codec_vp9::register_vp9(&mut reg);

    // Native raw elementary stream demuxers.
    #[cfg(feature = "syntax")]
    raw_demuxers::register_raw_demuxers(&mut reg);

    reg
}

/// Build the default [`Registry`] with all enabled native formats/codecs
/// registered **first**, followed by raw elementary demuxers, and finally
/// segregated external adapters (`rav1d`, `rav1e`, and `symphonia` last).
pub fn default_registry() -> Registry {
    #[allow(unused_mut)]
    let mut reg = native_registry();

    #[cfg(feature = "rav1d")]
    wedeo_rav1d::register_rav1d(&mut reg);
    #[cfg(feature = "rav1e")]
    wedeo_rav1e::register_rav1e(&mut reg);
    // Symphonia MUST be registered last so native WAV/PCM and other native
    // formats/codecs always win probe and codec resolution.
    #[cfg(feature = "symphonia")]
    wedeo_symphonia::register_symphonia(&mut reg);

    reg
}
