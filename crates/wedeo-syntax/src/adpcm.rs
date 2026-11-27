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

impl WavBlock {
    /// Encoder geometry for 4-bit Microsoft and IMA WAVEFORMATEX blocks.
    pub fn configure_encoder(
        codec: CodecId,
        a: &mut AudioStreamParams,
        bytes: u32,
    ) -> Result<Self> {
        if !(32..=8192).contains(&bytes) || !bytes.is_power_of_two() {
            return Err(Error::invalid_argument(
                "adpcm",
                "block_size must be a power of two between 32 and 8192 bytes",
            ));
        }
        if !matches!(codec, CodecId::AdpcmMs | CodecId::AdpcmImaWav)
            || !(1..=2).contains(&a.channel_layout.nb_channels)
            || !(1..=i32::MAX as u32).contains(&a.sample_rate)
        {
            return Err(Error::invalid_argument(
                "adpcm",
                "expected a WAV ADPCM codec, a valid sample rate and mono or stereo",
            ));
        }
        a.bits_per_coded_sample = 4;
        a.block_align = bytes;
        let block = Self::from_audio(codec, a)?
            .ok_or_else(|| Error::unsupported("adpcm", "expected a WAV ADPCM codec"))?;
        a.frame_size = block.frames as u32;
        a.bit_rate = i64::from(bytes) * 8 * i64::from(a.sample_rate) / i64::from(a.frame_size);
        Ok(block)
    }

    pub fn format_extension(self) -> Result<Vec<u8>> {
        let frames = u16::try_from(self.frames)
            .map_err(|_| Error::invalid_argument("adpcm", "frame count exceeds WAVEFORMATEX"))?;
        let mut extra = frames.to_le_bytes().to_vec();
        if self.codec == CodecId::AdpcmMs {
            extra.extend(7u16.to_le_bytes());
            for (a, b) in [
                (256i16, 0i16),
                (512, -256),
                (0, 0),
                (192, 64),
                (240, 0),
                (460, -208),
                (392, -232),
            ] {
                extra.extend(a.to_le_bytes());
                extra.extend(b.to_le_bytes());
            }
        }
        Ok(extra)
    }
}

/// Serialize the ACM description shared by Matroska CodecPrivate and
/// the QuickTime wave atom. The codec-specific extension follows cbSize.
pub fn wave_format(codec: CodecId, a: &AudioStreamParams) -> Result<Vec<u8>> {
    let block = WavBlock::from_audio(codec, a)?
        .ok_or_else(|| Error::unsupported("adpcm", "expected WAV ADPCM"))?;
    let tag = if codec == CodecId::AdpcmMs {
        2u16
    } else {
        17u16
    };
    let extra = if a.extradata.is_empty() {
        block.format_extension()?
    } else {
        a.extradata.clone()
    };
    let extensible = a.sample_rate > 48000
        || a.channel_layout
            .wav_channel_mask()
            .is_some_and(|m| m != 3 && m != 4);
    let len = u16::try_from(extra.len() + if extensible { 22 } else { 0 })
        .map_err(|_| Error::invalid_data("adpcm", "oversized ACM extension"))?;
    let mut fmt = (if extensible { 0xfffe } else { tag })
        .to_le_bytes()
        .to_vec();
    fmt.extend((block.channels as u16).to_le_bytes());
    fmt.extend(a.sample_rate.to_le_bytes());
    let rate = if a.bit_rate > 0 {
        a.bit_rate as u64 / 8
    } else {
        u64::from(a.sample_rate) * block.bytes as u64 / block.frames as u64
    };
    fmt.extend(
        u32::try_from(rate)
            .map_err(|_| Error::invalid_data("adpcm", "byte rate exceeds WAVEFORMATEX"))?
            .to_le_bytes(),
    );
    fmt.extend((block.bytes as u16).to_le_bytes());
    fmt.extend((a.bits_per_coded_sample as u16).to_le_bytes());
    fmt.extend(len.to_le_bytes());
    if extensible {
        fmt.extend((a.bits_per_coded_sample as u16).to_le_bytes());
        fmt.extend(
            a.channel_layout
                .wav_channel_mask()
                .unwrap_or(0)
                .to_le_bytes(),
        );
        fmt.extend(u32::from(tag).to_le_bytes());
        fmt.extend(BASE_GUID);
    }
    fmt.extend(extra);
    Ok(fmt)
}

const BASE_GUID: [u8; 12] = [0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113];

pub fn parse_wave_format(data: &[u8]) -> Result<Option<(CodecId, AudioStreamParams)>> {
    let extensible = data.starts_with(&[0xfe, 0xff]);
    let tag = if extensible
        && data.get(28..40) == Some(&BASE_GUID)
        && data.get(26..28) == Some(&[0, 0])
    {
        data.get(24..26)
    } else {
        data.get(..2)
    };
    let codec = match tag {
        Some([2, 0]) => CodecId::AdpcmMs,
        Some([17, 0]) => CodecId::AdpcmImaWav,
        _ => return Ok(None),
    };
    if data.len() < 16 {
        return Err(Error::invalid_data("adpcm", "incomplete WAVEFORMAT"));
    }
    let word = |i| u16::from_le_bytes([data[i], data[i + 1]]);
    let rate = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if !(1..=i32::MAX as u32).contains(&rate) {
        return Err(Error::invalid_data("adpcm", "invalid ACM sampling rate"));
    }
    let mut a = AudioStreamParams::new(
        rate,
        wedeo_core::SampleFormat::S32,
        wedeo_core::ChannelLayout::default_for_count(u32::from(word(2))),
    );
    a.bit_rate = i64::from(u32::from_le_bytes(data[8..12].try_into().unwrap())) * 8;
    a.block_align = u32::from(word(12));
    a.bits_per_coded_sample = u32::from(word(14));
    if data.len() > 16 {
        let len = data
            .get(16..18)
            .ok_or_else(|| Error::invalid_data("adpcm", "missing ACM extension length"))?;
        let extra = data
            .get(18..18 + usize::from(u16::from_le_bytes(len.try_into().unwrap())))
            .ok_or_else(|| Error::invalid_data("adpcm", "incomplete ACM extension"))?;
        a.extradata = if extensible {
            let private = extra
                .get(22..)
                .ok_or_else(|| Error::invalid_data("adpcm", "short extensible ACM header"))?;
            let mask = u32::from_le_bytes(extra[2..6].try_into().unwrap());
            if mask != 0 && mask.count_ones() == a.channel_layout.nb_channels {
                a.channel_layout = wedeo_core::ChannelLayout::from_wav_channel_mask(mask);
            }
            private
        } else {
            extra
        }
        .to_vec();
    }
    a.frame_size = WavBlock::from_audio(codec, &a)?.unwrap().frames as u32;
    Ok(Some((codec, a)))
}
