//! Layer III synthesis into floating-point PCM. MPEG synthesis can exceed
//! nominal full scale; integer output conversion owns the final clipping.
use rusty_mp3::{
    decode::Mp3Decode,
    header::{FrameHeader, MpegVersion},
};
use std::sync::Arc;
use symphonia::core::errors::{Error, Result, decode_error};
use wedeo_core::{AudioBlock, BufferPool, ChannelLayout, SampleFormat};

#[derive(Default)]
pub(crate) struct Decode {
    state: Mp3Decode,
    reservoir_bytes: usize,
    geometry: Option<(u32, u32)>,
}
impl Decode {
    pub fn frame(
        &mut self,
        bytes: &[u8],
        rate: u32,
        layout: &ChannelLayout,
        pool: &Arc<BufferPool>,
        strict: bool,
    ) -> Result<(AudioBlock, bool)> {
        let header = FrameHeader::parse(
            bytes
                .first_chunk::<4>()
                .copied()
                .ok_or(Error::DecodeError("short MP3 header"))?,
        )
        .map_err(|_| Error::DecodeError("invalid MP3 header"))?;
        let channels = header.channel_mode.channels() as u32;
        let geometry = (header.sample_rate, channels);
        if self.geometry.is_some_and(|old| old != geometry)
            || (strict
                && ((rate != 0 && rate != header.sample_rate)
                    || (layout.nb_channels != 0 && layout.nb_channels != channels)))
        {
            return decode_error("MP3 decoded geometry conflicts with track");
        }
        let side = 4 + 2 * usize::from(header.crc_protected);
        let main = side + header.side_info_len();
        if bytes.len() != header.frame_size() || bytes.len() < main {
            return decode_error("invalid MP3 packet length");
        }
        if header.crc_protected {
            use symphonia::core::{checksum::Crc16Ansi, io::Monitor};
            let mut crc = Crc16Ansi::new(0xffff);
            crc.process_buf_bytes(&bytes[2..4]);
            crc.process_buf_bytes(&bytes[side..main]);
            if crc.crc() != u16::from_be_bytes([bytes[4], bytes[5]]) {
                return decode_error("MP3 frame CRC mismatch");
            }
        }
        let back = if header.version == MpegVersion::V1 {
            usize::from(u16::from_be_bytes([bytes[side], bytes[side + 1]]) >> 7)
        } else {
            usize::from(bytes[side])
        };
        let missing = back > self.reservoir_bytes;
        let pcm = self
            .state
            .decode_frame(&header, &bytes[side..main], &bytes[main..])
            .map_err(|_| Error::DecodeError("invalid MP3 coded frame"))?;
        self.reservoir_bytes = (back.min(self.reservoir_bytes) + bytes.len() - main).min(511);
        if strict && missing {
            return decode_error("MP3 frame missing reservoir data");
        }
        self.geometry = Some(geometry);
        let frames = header.version.samples_per_frame();
        if pcm.len() != frames * channels as usize {
            return decode_error("invalid MP3 decoded sample count");
        }
        let mut plane = pool.acquire_reused(pcm.len() * 4);
        let output = plane
            .try_data_mut()
            .ok_or(Error::DecodeError("shared MP3 output buffer"))?;
        for (word, v) in output.as_chunks_mut::<4>().0.iter_mut().zip(pcm) {
            *word = v.to_ne_bytes();
        }
        let layout = if layout.nb_channels == channels {
            layout.clone()
        } else {
            ChannelLayout::default_for_count(channels)
        };
        Ok((
            AudioBlock::new(
                vec![plane],
                frames as u32,
                SampleFormat::F32,
                header.sample_rate,
                layout,
            ),
            missing,
        ))
    }
}
