//! Segregated Symphonia fallback audio adapter for `wedeo`.
//!
//! Provides a unified `"symphonia"` container demuxer (owning its [`wedeo_core::ByteSource`]
//! cleanly without any borrowed-I/O `DeadIo` hacks) and fallback audio decoders for
//! compressed, lossless, ADPCM, Opus, and PCM audio formats.
//!
//! # Registration Order
//!
//! Call [`register_symphonia`] **after** registering native demuxers and decoders on a
//! [`wedeo_core::Registry`]:
//! - Demuxer resolution picks the highest `probe()` score (`u8`), breaking ties in
//!   registration order. Symphonia caps its `probe()` score at `<= 50` (and returns
//!   exactly `50` for `RIFF`/`WAVE`), ensuring native demuxers (score `100`) always win.
//! - Decoder resolution (`Registry::find_decoder`) returns the first registered factory
//!   for a given [`wedeo_core::CodecId`], so registering native decoders first guarantees
//!   Symphonia acts strictly as a fallback.

#![forbid(unsafe_code)]

mod aac_decoder;
pub mod aac_encoder;
mod ac3;
mod adpcm_encoder;
mod aifc;
mod alac_encoder;
pub mod channel_layout;
pub mod codec_map;
pub mod decoder;
pub mod demuxer;
mod eac3;
mod encoder_clock;
pub mod error;
mod flac;
pub use flac::encoder as flac_encoder;
mod ima;
pub(crate) mod io_bridge;
pub mod metadata;
pub mod mp2;
pub mod mp3;
mod ogg;
pub use ogg::frame_limited_vorbis_muxer;
mod ogg_chain;
mod ogg_end;
mod ogg_flac;
mod ogg_vorbis;
pub mod opus;
pub mod opus_encoder;
mod opus_silk;
mod raw_audio;
pub mod sample_format;
mod vorbis_decoder;
pub mod vorbis_encoder;
mod wavpack;

use wedeo_core::Registry;

/// Last matching global, absolute-stream, or audio-ordinal encoder option.
fn audio_options(
    options: &[(String, String)],
    stream: usize,
    ordinal: usize,
) -> impl DoubleEndedIterator<Item = (&str, &str)> {
    options.iter().filter_map(move |(name, value)| {
        let (base, selector) = name.split_once(':').unwrap_or((name, ""));
        let applies = matches!(selector, "" | "a")
            || selector.parse::<usize>().ok() == Some(stream)
            || selector
                .strip_prefix("a:")
                .and_then(|s| s.parse::<usize>().ok())
                == Some(ordinal);
        applies.then_some((base, value.as_str()))
    })
}

fn audio_option<'a>(
    options: &'a [(String, String)],
    keys: &[&str],
    stream: usize,
    ordinal: usize,
) -> Option<&'a str> {
    audio_options(options, stream, ordinal)
        .rev()
        .find_map(|(name, value)| keys.contains(&name).then_some(value))
}

/// Register the Symphonia fallback demuxer (`"symphonia"`) and all supported Symphonia /
/// `opus-decoder` audio decoders into `reg`.
///
/// **Important:** Call this function **after** native format and codec registrations so
/// that native implementations take precedence over Symphonia fallbacks.
pub fn register_symphonia(reg: &mut Registry) {
    reg.register_encoder(std::sync::Arc::new(aac_encoder::Factory::default()));
    reg.register_encoder(std::sync::Arc::new(alac_encoder::Factory));
    reg.register_muxer(std::sync::Arc::new(ogg::Factory::Ogg));
    reg.register_muxer(std::sync::Arc::new(ogg::Factory::Oga));
    reg.register_muxer(std::sync::Arc::new(ogg::Factory::Opus));
    reg.register_encoder(std::sync::Arc::new(opus_encoder::Config::default()));
    reg.register_encoder(std::sync::Arc::new(vorbis_encoder::Config::default()));
    reg.register_demuxer(std::sync::Arc::new(ogg_vorbis::Factory));
    reg.register_demuxer(std::sync::Arc::new(ogg_chain::OpusFactory));
    reg.register_demuxer(std::sync::Arc::new(mp2::Factory));
    reg.register_encoder(std::sync::Arc::new(mp3::Config::default()));
    reg.register_muxer(std::sync::Arc::new(mp3::Format));
    for indexed in [true, false] {
        reg.register_demuxer(std::sync::Arc::new(mp3::Input { indexed }));
    }
    reg.register_encoder(std::sync::Arc::new(mp2::Factory));
    reg.register_muxer(std::sync::Arc::new(mp2::Factory));
    ac3::register(reg);
    flac::register(reg);
    aifc::register(reg);
    for codec in [
        wedeo_core::CodecId::AdpcmImaQt,
        wedeo_core::CodecId::AdpcmImaWav,
        wedeo_core::CodecId::AdpcmMs,
    ] {
        reg.register_encoder(std::sync::Arc::new(adpcm_encoder::Factory(codec)));
    }
    wavpack::register(reg);
    demuxer::register_demuxer(reg);
    decoder::register_decoders(reg);
    opus::register_opus_decoder(reg);
}
