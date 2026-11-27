//! Use a Vorbis-order decoder for coupled multichannel residues.
use rusty_vorbis::decode::Decoder;
use symphonia::core::{
    audio::{AsAudioBufferRef, AudioBuffer, AudioBufferRef, Signal, SignalSpec},
    errors::{Error, Result},
};
pub(crate) struct Multi {
    decoder: Decoder,
    pcm: AudioBuffer<f32>,
    clock: wedeo_syntax::vorbis::PacketClock,
    carry: Vec<Vec<f32>>,
    first: bool,
}
impl Multi {
    pub fn new(data: &[u8], spec: SignalSpec) -> wedeo_core::Result<Self> {
        let h = wedeo_syntax::vorbis::Headers::parse(data)?;
        let decoder = Decoder::new(
            h.ident,
            h.comment.unwrap_or(b"\x03vorbis\0\0\0\0\0\0\0\0\x01"),
            h.setup,
        )
        .map_err(|e| wedeo_core::Error::invalid_data("vorbis", e.to_string()))?;
        if decoder.channels() != spec.channels.count() || decoder.sample_rate() != spec.rate {
            return Err(wedeo_core::Error::invalid_data(
                "vorbis",
                "inconsistent channel count or rate",
            ));
        }
        let carry = vec![Vec::new(); decoder.channels()];
        Ok(Self {
            pcm: AudioBuffer::new(decoder.max_frames_per_packet() as u64, spec),
            decoder,
            carry,
            first: true,
            clock: wedeo_syntax::vorbis::PacketClock::new(&h)?,
        })
    }
    pub fn reset(&mut self) {
        self.decoder.reset();
        self.first = true;
        self.clock.reset();
        for c in &mut self.carry {
            c.clear();
        }
    }
    pub fn decode(&mut self, data: &[u8]) -> Result<AudioBufferRef<'_>> {
        let dur = self
            .clock
            .duration(data)
            .map_err(|_| Error::DecodeError("invalid Vorbis packet mode"))?
            as usize;
        self.decoder
            .decode(data)
            .map_err(|_| Error::DecodeError("invalid Vorbis audio packet"))?;
        let frames = if self.first { 0 } else { dur };
        self.first = false;
        if frames > self.pcm.capacity() {
            self.pcm = AudioBuffer::new(frames as u64, *self.pcm.spec());
        }
        self.pcm.clear();
        self.pcm.render_reserved(Some(frames));
        // A long-to-short transition completes an overlap tail early in
        // this backend. Keep that tail for the packet owning its PCM clock.
        for (dst, &src) in super::opus::VORBIS_ORDER[self.decoder.channels() - 1]
            .iter()
            .enumerate()
        {
            let carry = &mut self.carry[dst];
            carry.extend_from_slice(self.decoder.channel(src));
            if carry.len() < frames {
                return Err(Error::DecodeError("incomplete Vorbis overlap"));
            }
            self.pcm.chan_mut(dst).copy_from_slice(&carry[..frames]);
            carry.drain(..frames);
        }
        Ok(self.pcm.as_audio_buffer_ref())
    }
}
