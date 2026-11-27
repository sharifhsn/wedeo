//! AAC profiles and speaker configurations outside Symphonia’s mono/stereo LC decoder.
use rusty_aac::{config::StreamConfig, decode::Decoder};
use symphonia::core::{
    audio::{AsAudioBufferRef, AudioBuffer, AudioBufferRef, Signal, SignalSpec},
    errors::{Result, decode_error},
};
use wedeo_syntax::aac::{AudioSpecificConfig, aot};

pub(crate) struct AacDecoder {
    config: StreamConfig,
    explicit_mono_sbr: bool,
    decoder: Option<Decoder>,
    pcm: AudioBuffer<f32>,
}
impl AacDecoder {
    pub fn handles(asc: &AudioSpecificConfig) -> bool {
        match asc.object_type {
            aot::AAC_MAIN | aot::AAC_LTP | aot::ER_AAC_LD | aot::ER_AAC_ELD => true,
            aot::AAC_LC => {
                asc.channel_config == 0
                    || asc.channels > 2
                    || asc.frame_length != 1024
                    || (asc.ext_object_type == aot::SBR && asc.sbr != Some(false))
            }
            _ => false,
        }
    }

    pub fn new(asc: &[u8], spec: SignalSpec) -> wedeo_core::Result<Self> {
        let explicit_mono_sbr = spec.channels.count() == 1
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
            decoder: Some(decoder),
            pcm: AudioBuffer::new(1024, spec),
        })
    }
    pub fn reset(&mut self) {
        self.decoder = None;
    }
    pub fn decode(&mut self, data: &[u8]) -> Result<AudioBufferRef<'_>> {
        if self.decoder.is_none() {
            self.decoder = Some(
                Decoder::with_stream_config(self.config.clone())
                    .map_err(|_| symphonia::core::errors::Error::DecodeError("AAC reset failed"))?,
            );
        }
        let block = self
            .decoder
            .as_mut()
            .unwrap()
            .decode(data, None)
            .map_err(|_| symphonia::core::errors::Error::DecodeError("invalid AAC access unit"))?;
        let channels = usize::from(block.channels);
        let output_channels = self.pcm.spec().channels.count();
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
        if channels != output_channels && !duplicate || block.sample_rate != self.pcm.spec().rate {
            return symphonia::core::errors::unsupported_error(
                "AAC decoded rate or speaker layout changed",
            );
        }
        if channels == 0 || !block.samples.len().is_multiple_of(channels) {
            return decode_error("AAC decoder returned incomplete interleaved PCM");
        }
        let frames = block.samples.len() / channels;
        if frames > self.pcm.capacity() {
            self.pcm = AudioBuffer::new(frames as u64, *self.pcm.spec());
        }
        self.pcm.clear();
        self.pcm.render_reserved(Some(frames));
        for ch in 0..output_channels {
            for (out, input) in self
                .pcm
                .chan_mut(ch)
                .iter_mut()
                .zip(block.samples.iter().skip(ch).step_by(channels))
            {
                *out = *input;
            }
        }
        Ok(self.pcm.as_audio_buffer_ref())
    }
}
