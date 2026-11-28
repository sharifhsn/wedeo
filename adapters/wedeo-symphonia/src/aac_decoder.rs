//! Native AAC decoding with complete raw-data-block consumption.
use rusty_aac::{config::StreamConfig, decode::Decoder};
use std::sync::Arc;
use symphonia::core::errors::{Result, decode_error};
use wedeo_core::{AudioBlock, BufferPool, ChannelLayout, SampleFormat};
use wedeo_syntax::aac::{AudioSpecificConfig, aot};

pub(crate) struct AacDecoder {
    config: StreamConfig,
    explicit_mono_sbr: bool,
    ffmpeg_compatibility: bool,
    decoder: Option<Decoder>,
    rate: u32,
    layout: ChannelLayout,
}
impl AacDecoder {
    pub fn handles(asc: &AudioSpecificConfig) -> bool {
        matches!(
            asc.object_type,
            aot::AAC_MAIN | aot::AAC_LC | aot::AAC_LTP | aot::ER_AAC_LD | aot::ER_AAC_ELD
        )
    }

    pub fn new(asc: &[u8], rate: u32, layout: ChannelLayout) -> wedeo_core::Result<Self> {
        let explicit_mono_sbr = layout.nb_channels == 1
            && wedeo_syntax::aac::parse_audio_specific_config(asc).is_ok_and(|a| {
                a.ext_object_type == aot::SBR && a.sbr != Some(false) && a.ps == Some(false)
            });
        let config = rusty_aac::config::parse(asc)
            .map_err(|e| wedeo_core::Error::invalid_data("aac", e.to_string()))?;
        if config.eld.as_ref().is_some_and(|eld| eld.ld_sbr) {
            return Err(wedeo_core::Error::unsupported(
                "aac",
                "low-delay SBR is unsupported",
            ));
        }
        let decoder = Decoder::with_stream_config(config.clone())
            .map_err(|e| wedeo_core::Error::unsupported("aac", e.to_string()))?;
        Ok(Self {
            config,
            explicit_mono_sbr,
            ffmpeg_compatibility: false,
            decoder: Some(decoder),
            rate,
            layout,
        })
    }
    pub fn use_ffmpeg_compatibility(&mut self) {
        self.ffmpeg_compatibility = true;
        if let Some(decoder) = &mut self.decoder {
            decoder.set_ffmpeg_compatibility(true);
        }
    }

    pub fn reset(&mut self) {
        self.decoder = None;
    }
    pub fn decode(
        &mut self,
        data: &[u8],
        expected: Option<u8>,
        pool: &Arc<BufferPool>,
    ) -> Result<AudioBlock> {
        if self.decoder.is_none() {
            let mut decoder = Decoder::with_stream_config(self.config.clone())
                .map_err(|_| symphonia::core::errors::Error::DecodeError("AAC reset failed"))?;
            decoder.set_ffmpeg_compatibility(self.ffmpeg_compatibility);
            self.decoder = Some(decoder);
        }
        let (block, count) = wedeo_syntax::aac::decode_raw_blocks(
            self.decoder.as_mut().unwrap(),
            data,
        )
        .map_err(|e| match e {
            rusty_aac::Error::Unsupported(_) => symphonia::core::errors::Error::Unsupported(
                "unsupported AAC syntax or raw block count",
            ),
            _ => symphonia::core::errors::Error::DecodeError("invalid AAC access unit"),
        })?;
        if expected.is_some_and(|n| n != count) {
            return decode_error("AAC raw block count differs from transport header");
        }
        let channels = usize::from(block.channels);
        let output_channels = self.layout.nb_channels as usize;
        // rusty_aac 2.3 represents both an absent PS flag and an explicit
        // false flag as false. For the latter its extra channel must be an
        // exact duplicate before we can expose one channel losslessly.
        let duplicate = self.explicit_mono_sbr
            && channels == 2
            && block
                .samples
                .as_chunks::<2>()
                .0
                .iter()
                .all(|v| v[0] == v[1]);
        if channels != output_channels && !duplicate || block.sample_rate != self.rate {
            return symphonia::core::errors::unsupported_error(
                "AAC decoded rate or speaker layout changed",
            );
        }
        if channels == 0 || !block.samples.len().is_multiple_of(channels) {
            return decode_error("AAC decoder returned incomplete interleaved PCM");
        }
        let frames = block.samples.len() / channels;
        // The decoder already emits packed native-order floats. Converting via
        // Symphonia's narrower speaker mask would lose elevated side channels.
        let mut pcm = pool.acquire_reused(frames * output_channels * 4);
        let dst = pcm
            .try_data_mut()
            .ok_or(symphonia::core::errors::Error::DecodeError(
                "shared AAC output buffer",
            ))?;
        let step = if duplicate { 2 } else { 1 };
        for (out, value) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(block.samples.iter().step_by(step))
        {
            *out = value.to_ne_bytes();
        }
        Ok(AudioBlock::new(
            vec![pcm],
            frames as u32,
            SampleFormat::F32,
            self.rate,
            self.layout.clone(),
        ))
    }
}
