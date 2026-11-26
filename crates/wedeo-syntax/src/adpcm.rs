//! Block geometry for Microsoft ADPCM and 2–5 bit IMA WAV ADPCM.
//! See FFmpeg libavcodec/adpcm.c (get_nb_samples).

use wedeo_core::{AudioStreamParams, CodecId, Error, Result};

#[derive(Clone, Copy)]
pub struct WavBlock {
    codec: CodecId,
    channels: usize,
    group: usize,
    group_frames: usize,
    bytes: usize,
    frames: usize,
}

impl WavBlock {
    pub fn block_bytes(self) -> usize {
        self.bytes
    }

    pub fn frames_per_block(self) -> usize {
        self.frames
    }

    pub fn from_audio(codec: CodecId, audio: &AudioStreamParams) -> Result<Option<Self>> {
        if !matches!(codec, CodecId::AdpcmMs | CodecId::AdpcmImaWav) {
            return Ok(None);
        }
        let channels = audio.channel_layout.nb_channels as usize;
        if !(1..=2).contains(&channels) {
            return Err(Error::unsupported(
                "adpcm",
                "mono or stereo blocks required",
            ));
        }
        let (group, group_frames) = match (codec, audio.bits_per_coded_sample) {
            (CodecId::AdpcmImaWav, 2) => (4, 16),
            (CodecId::AdpcmImaWav, 3) => (12, 32),
            (CodecId::AdpcmImaWav, 4) => (4, 8),
            (CodecId::AdpcmImaWav, 5) => (20, 32),
            (CodecId::AdpcmMs, 4) => (1, 2),
            _ => return Err(Error::unsupported("adpcm", "unsupported bits per code")),
        };
        // WAVEFORMATEX supplies bytes per block. Symphonia's RIFF reader
        // supplies the equivalent decoded frame count instead.
        let bytes = if audio.block_align > 0 {
            audio.block_align as usize
        } else {
            let frames = u64::from(audio.frame_size);
            let ch = channels as u64;
            let n = match codec {
                CodecId::AdpcmImaWav
                    if frames > 0 && (frames - 1).is_multiple_of(group_frames as u64) =>
                {
                    4 * ch + (frames - 1) / group_frames as u64 * group as u64 * ch
                }
                CodecId::AdpcmMs if frames >= 2 && ((frames - 2) * ch).is_multiple_of(2) => {
                    7 * ch + (frames - 2) * ch / 2
                }
                _ => 0,
            };
            u16::try_from(n).unwrap_or(0) as usize
        };
        let mut block = Self {
            codec,
            channels,
            group,
            group_frames,
            bytes,
            frames: 0,
        };
        block.frames = block.partial_frames(bytes);
        if bytes == 0
            || bytes > u16::MAX as usize
            || block.frames == 0
            || (codec == CodecId::AdpcmImaWav
                && audio.bits_per_coded_sample == 4
                && !(bytes - 4 * channels).is_multiple_of(group * channels))
        {
            return Err(Error::invalid_data(
                "adpcm",
                "invalid WAV ADPCM block alignment",
            ));
        }
        Ok(Some(block))
    }

    fn partial_frames(self, bytes: usize) -> usize {
        if self.codec == CodecId::AdpcmImaWav {
            bytes.checked_sub(4 * self.channels).map_or(0, |n| {
                1 + self.group_frames * (n / (self.group * self.channels))
            })
        } else {
            bytes
                .checked_sub(7 * self.channels)
                .map_or(0, |n| 2 + 2 * n / self.channels)
        }
    }

    /// Trailing bytes that cannot form a predictor header or a 4-bit IMA
    /// channel stripe. MS ADPCM assigns a code to each remaining nibble.
    pub fn trailing_bytes(self, bytes: usize) -> usize {
        let tail = bytes % self.bytes;
        if self.partial_frames(tail) == 0 {
            tail
        } else if self.codec == CodecId::AdpcmImaWav && self.group_frames == 8 {
            (tail - 4 * self.channels) % (4 * self.channels)
        } else {
            0
        }
    }

    pub fn packet_frames(self, bytes: u64) -> u64 {
        (bytes / self.bytes as u64)
            .saturating_mul(self.frames as u64)
            .saturating_add(self.partial_frames((bytes % self.bytes as u64) as usize) as u64)
    }
}
