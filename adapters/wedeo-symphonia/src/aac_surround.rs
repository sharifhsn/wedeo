//! Symphonia 0.5 handles the common mono/stereo LC path. Use the multichannel
//! decoder for AAC-LC streams with a program config or additional speakers.
use rusty_aac::{config::StreamConfig, decode::Decoder};
use symphonia::core::{
    audio::{AsAudioBufferRef, AudioBuffer, AudioBufferRef, Signal, SignalSpec},
    errors::{Result, decode_error},
};

pub(crate) struct Surround {
    config: StreamConfig,
    decoder: Option<Decoder>,
    pcm: AudioBuffer<f32>,
}
impl Surround {
    pub fn new(asc: &[u8], spec: SignalSpec) -> wedeo_core::Result<Self> {
        let config = rusty_aac::config::parse(asc)
            .map_err(|e| wedeo_core::Error::invalid_data("aac", e.to_string()))?;
        let decoder = Decoder::with_stream_config(config.clone())
            .map_err(|e| wedeo_core::Error::unsupported("aac", e.to_string()))?;
        Ok(Self {
            config,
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
        if channels != self.pcm.spec().channels.count()
            || channels == 0
            || block.sample_rate != self.pcm.spec().rate
            || !block.samples.len().is_multiple_of(channels)
        {
            return decode_error("AAC decoder output layout or rate changed");
        }
        let frames = block.samples.len() / channels;
        if frames > self.pcm.capacity() {
            self.pcm = AudioBuffer::new(frames as u64, *self.pcm.spec());
        }
        self.pcm.clear();
        self.pcm.render_reserved(Some(frames));
        for ch in 0..channels {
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
