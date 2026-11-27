//! IMA WAVE predictor arithmetic as used by FFmpeg 9.1's adpcm.c.
//! Symphonia 0.5 combines products before rounding; the reference truncates
//! each contribution before adding it to the predictor.

use symphonia::core::audio::{AsAudioBufferRef, AudioBuffer, AudioBufferRef, Signal, SignalSpec};
use symphonia::core::errors::{Result, decode_error};
use wedeo_syntax::adpcm::WavBlock;

pub(super) const STEPS: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];
pub(super) const INDEX: [&[i32]; 4] = [
    &[-1, 2],
    &[-1, -1, 1, 2],
    &[-1, -1, -1, -1, 2, 4, 6, 8],
    &[-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16],
];

pub(crate) struct ImaWav {
    block: WavBlock,
    bits: usize,
    pcm: AudioBuffer<i32>,
}

impl ImaWav {
    pub fn new(block: WavBlock, bits: u32, spec: SignalSpec) -> Self {
        Self {
            block,
            bits: bits as usize,
            pcm: AudioBuffer::new(block.frames_per_block() as u64, spec),
        }
    }

    pub fn decode(&mut self, encoded: &[u8]) -> Result<AudioBufferRef<'_>> {
        let frames = encoded.len() / self.block.block_bytes() * self.block.frames_per_block();
        if frames > self.pcm.capacity() {
            self.pcm = AudioBuffer::new(frames as u64, *self.pcm.spec());
        }
        self.pcm.clear();
        self.pcm.render_reserved(Some(frames));
        let channels = self.pcm.spec().channels.count();
        let sign = 1 << (self.bits - 1);
        let deltas = INDEX[self.bits - 2];
        for (block_no, block) in encoded.chunks_exact(self.block.block_bytes()).enumerate() {
            for ch in 0..channels {
                let h = &block[4 * ch..4 * ch + 4];
                let mut predictor = i32::from(i16::from_le_bytes([h[0], h[1]]));
                let mut index = i32::from(h[2]);
                if index > 88 {
                    return decode_error("ima: invalid initial step index");
                }
                let first = block_no * self.block.frames_per_block();
                let output =
                    &mut self.pcm.chan_mut(ch)[first..first + self.block.frames_per_block()];
                output[0] = predictor << 16;
                // Four-byte stripes alternate between channels. Three- and
                // five-bit codes can cross the end of a stripe.
                let mut codes = block[4 * channels..]
                    .chunks_exact(4 * channels)
                    .flat_map(|stripe| stripe[4 * ch..4 * ch + 4].iter().copied());
                let (mut reservoir, mut available) = (0u32, 0);
                for dst in &mut output[1..] {
                    if available < self.bits {
                        let Some(byte) = codes.next() else {
                            return decode_error("ima: short ADPCM block");
                        };
                        reservoir |= u32::from(byte) << available;
                        available += 8;
                    }
                    let code = reservoir as usize & (2 * sign - 1);
                    reservoir >>= self.bits;
                    available -= self.bits;
                    let mag = code & (sign - 1);
                    let step = STEPS[index as usize];
                    let mut difference = step >> (self.bits - 1);
                    for bit in 0..self.bits - 1 {
                        if mag & (1 << bit) != 0 {
                            difference += step >> (self.bits - 2 - bit);
                        }
                    }
                    predictor = (predictor
                        + if code & sign != 0 {
                            -difference
                        } else {
                            difference
                        })
                    .clamp(-32768, 32767);
                    index = (index + deltas[mag]).clamp(0, 88);
                    *dst = predictor << 16;
                }
            }
        }
        Ok(self.pcm.as_audio_buffer_ref())
    }
}

/// Apple IMA4 carries the low seven predictor bits between adjacent blocks.
/// One 34-byte block produces 64 signed samples for a single channel.
pub(crate) struct ImaQt {
    states: Vec<audio_codec_algorithms::AdpcmImaState>,
    pcm: AudioBuffer<i16>,
}

impl ImaQt {
    pub fn new(spec: SignalSpec) -> Self {
        Self {
            states: vec![audio_codec_algorithms::AdpcmImaState::new(); spec.channels.count()],
            pcm: AudioBuffer::new(64, spec),
        }
    }

    pub fn reset(&mut self) {
        self.states
            .fill(audio_codec_algorithms::AdpcmImaState::new());
    }

    pub fn decode(&mut self, encoded: &[u8]) -> Result<AudioBufferRef<'_>> {
        let group = self.states.len() * 34;
        if encoded.is_empty() || !encoded.len().is_multiple_of(group) {
            return decode_error("ima4: incomplete channel block group");
        }
        // The backend clamps an invalid step index. FFmpeg rejects it.
        if encoded.as_chunks::<34>().0.iter().any(|b| b[1] & 127 > 88) {
            return decode_error("ima4: invalid step index");
        }
        let frames = encoded.len() / group * 64;
        if frames > self.pcm.capacity() {
            self.pcm = AudioBuffer::new(frames as u64, *self.pcm.spec());
        }
        self.pcm.clear();
        self.pcm.render_reserved(Some(frames));
        for (i, block) in encoded.chunks_exact(group).enumerate() {
            for (ch, data) in block.as_chunks::<34>().0.iter().enumerate() {
                let samples = (&mut self.pcm.chan_mut(ch)[i * 64..][..64])
                    .try_into()
                    .unwrap();
                audio_codec_algorithms::decode_adpcm_ima_ima4(data, &mut self.states[ch], samples);
            }
        }
        Ok(self.pcm.as_audio_buffer_ref())
    }
}
