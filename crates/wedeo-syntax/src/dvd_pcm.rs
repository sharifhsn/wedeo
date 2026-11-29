//! DVD-Video LPCM PES sample packing, matching FFmpeg's pcm-dvd.c.
use wedeo_core::{AudioStreamParams, ChannelLayout, Error, Result, SampleFormat};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub bits: u32,
    pub rate: u32,
    pub channels: u32,
    pub block_bytes: usize,
    pub block_frames: usize,
}
impl Header {
    pub fn parse(b: &[u8]) -> Result<Self> {
        if b.len() < 3 {
            return Err(Error::invalid_data("pcm_dvd", "short DVD LPCM header"));
        }
        let bits = 16 + 4 * u32::from(b[1] >> 6);
        if bits > 24 {
            return Err(Error::invalid_data("pcm_dvd", "reserved sample depth"));
        }
        let rate = [48000, 96000, 44100, 32000][usize::from(b[1] >> 4 & 3)];
        let channels = u32::from(b[1] & 7) + 1;
        let block_frames = if bits == 16 {
            1
        } else {
            match channels {
                1 | 2 | 4 => 4 / channels,
                8 => 1,
                _ => 4,
            }
        } as usize;
        let block_bytes = block_frames * channels as usize * bits as usize / 8;
        Ok(Self {
            bits,
            rate,
            channels,
            block_frames,
            block_bytes,
        })
    }
    pub fn params(self) -> AudioStreamParams {
        let fmt = if self.bits == 16 {
            SampleFormat::S16
        } else {
            SampleFormat::S32
        };
        let mut a = AudioStreamParams::new(
            self.rate,
            fmt,
            ChannelLayout::default_for_count(self.channels),
        );
        a.bits_per_coded_sample = self.bits;
        a.bit_rate = i64::from(self.channels * self.bits * self.rate);
        a
    }
    pub fn report_frames(self, body: usize) -> usize {
        2 * (body / ((self.bits as usize * 2 / 8) * self.channels as usize))
    }
}
