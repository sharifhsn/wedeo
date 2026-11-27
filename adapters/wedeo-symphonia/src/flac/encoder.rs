use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use flacenc::{
    bitsink::ByteSink,
    component::BitRepr,
    error::{Verified, Verify},
    source::Fill,
};
use oxideav_flac::{
    md5::Md5,
    metadata::{StreamInfo, write_streaminfo},
};
use wedeo_core::*;

#[derive(Default)]
pub struct Factory {
    /// Shared with the muxer so a forward-only header uses the same fixed
    /// block size as this encoder, even when other tracks arrive first.
    pub first_block: Option<Arc<OnceLock<u32>>>,
}
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Flac,
            name: "flac",
            long_name: "Free Lossless Audio Codec",
            media_type: MediaType::Audio,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let a = t
            .params
            .audio()
            .ok_or_else(|| super::bad("expected audio"))?;
        let bits = match (a.format, a.bits_per_coded_sample) {
            (SampleFormat::S16, 0 | 16) => 16,
            (SampleFormat::S32, 24) => 24,
            (SampleFormat::S32, 0 | 32) => 32,
            _ => {
                return Err(Error::unsupported(
                    "flac",
                    "expected interleaved S16 or S32 PCM",
                ));
            }
        };
        let ch = a.channel_layout.nb_channels;
        if !matches!(pass, PassMode::Single)
            || !(1..=8).contains(&ch)
            || !(1..=0xfffff).contains(&a.sample_rate)
        {
            return Err(super::bad("invalid FLAC signal geometry"));
        }
        let block = if (16..=65535).contains(&a.frame_size) {
            a.frame_size
        } else {
            wedeo_syntax::flac::encoder_block_size(a.sample_rate, u32::from(bits), 0)
        } as usize;
        let info = StreamInfo {
            min_block_size: block as u16,
            max_block_size: block as u16,
            min_frame_size: 0,
            max_frame_size: 0,
            total_samples: 0,
            sample_rate: a.sample_rate,
            channels: ch as u8,
            bits_per_sample: bits,
            md5: [0; 16],
        };
        let extradata = write_streaminfo(&info).map_err(super::backend_error)?;
        Ok(Box::new(FlacEncoder {
            format: a.format,
            extradata,
            fast: None,
            first_block: self.first_block.clone(),
            info,
            id: t.id,
            block,
            buffer: Vec::with_capacity(block * ch as usize),
            clock: Default::default(),
            sent: 0,
            number: 0,
            md5: Md5::new(),
            last: None,
            queue: VecDeque::new(),
            eos: false,
        }))
    }
}
fn flac_error(e: impl std::fmt::Display) -> Error {
    Error::invalid_data("flac", e.to_string())
}
struct Fast {
    config: Verified<flacenc::config::Encoder>,
    params: flacenc::component::StreamInfo,
    fb: flacenc::source::FrameBuf,
}
impl Fast {
    fn new(info: &StreamInfo, block: usize) -> Result<Option<Self>> {
        if info.sample_rate > 96_000 || info.bits_per_sample > 24 || !(32..=32767).contains(&block)
        {
            return Ok(None);
        }
        let config = flacenc::config::Encoder::default()
            .into_verified()
            .map_err(|_| super::bad("invalid default FLAC configuration"))?;
        let params = flacenc::component::StreamInfo::new(
            info.sample_rate as usize,
            usize::from(info.channels),
            usize::from(info.bits_per_sample),
        )
        .map_err(flac_error)?;
        let fb = flacenc::source::FrameBuf::with_size(usize::from(info.channels), block)
            .map_err(flac_error)?;
        Ok(Some(Fast { config, params, fb }))
    }
}
struct FlacEncoder {
    first_block: Option<Arc<OnceLock<u32>>>,
    format: SampleFormat,
    extradata: Vec<u8>,
    fast: Option<Fast>,
    info: StreamInfo,
    id: TrackId,
    block: usize,
    buffer: Vec<i32>,
    clock: crate::encoder_clock::EncoderClock,
    sent: u64,
    number: u32,
    md5: Md5,
    last: Option<Packet>,
    queue: VecDeque<Packet>,
    eos: bool,
}
impl FlacEncoder {
    fn emit(&mut self) -> Result<()> {
        let ch = usize::from(self.info.channels);
        let count = self.buffer.len() / ch;
        if count == 0 {
            return Ok(());
        }
        if self.sent + count as u64 >= 1u64 << 36 || self.number >= 1 << 31 {
            return Err(super::bad("FLAC stream length exceeds its coded range"));
        }
        if self.number == 0 {
            self.fast = Fast::new(&self.info, self.block)?;
        }
        let data = if let Some(f) = &mut self.fast {
            f.fb.fill_interleaved(&self.buffer).map_err(flac_error)?;
            let frame =
                flacenc::encode_fixed_size_frame(&f.config, &f.fb, self.number as usize, &f.params)
                    .map_err(flac_error)?;
            // Like flacenc.c, compare against storing the coded PCM before
            // serializing potentially long unary residuals.
            let bits = usize::from(self.info.bits_per_sample);
            let verbatim_bytes = (self.buffer.len() * bits).div_ceil(8) + ch + 18;
            if frame.count_bits().div_ceil(8) > verbatim_bytes {
                super::wide::encode(
                    &self.buffer,
                    ch,
                    self.info.bits_per_sample,
                    self.info.sample_rate,
                    self.number,
                )?
            } else {
                let mut out = ByteSink::new();
                frame.write(&mut out).map_err(flac_error)?;
                out.into_inner()
            }
        } else {
            super::wide::encode(
                &self.buffer,
                ch,
                self.info.bits_per_sample,
                self.info.sample_rate,
                self.number,
            )?
        };
        let width = usize::from(self.info.bits_per_sample) / 8;
        let mut pcm = Vec::with_capacity(self.buffer.len() * width);
        for &v in &self.buffer {
            pcm.extend_from_slice(&v.to_le_bytes()[..width]);
        }
        self.md5.update(&pcm);
        let len = data.len() as u32;
        if self.number == 0 || len < self.info.min_frame_size {
            self.info.min_frame_size = len;
        }
        self.info.max_frame_size = self.info.max_frame_size.max(len);
        let tb = Rational::new(1, self.info.sample_rate as i32);
        let mut p = Packet::new(Buffer::from_slice(&data), self.id, tb);
        p.pts = self.clock.pts(self.sent as i64);
        p.dts = p.pts;
        p.duration = count as i64;
        p.flags |= PacketFlags::KEY;
        if let Some(prev) = self.last.replace(p) {
            self.queue.push_back(prev);
        }
        self.sent += count as u64;
        self.number += 1;
        self.buffer.clear();
        Ok(())
    }
}
impl Encoder for FlacEncoder {
    fn extradata(&self) -> &[u8] {
        &self.extradata
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        if self.eos {
            return if unit.is_none() {
                Ok(SendStatus::Accepted)
            } else {
                Err(super::bad("encoder has reached EOF"))
            };
        }
        let Some(unit) = unit else {
            if let Some(choice) = self.first_block.take() {
                choice.get_or_init(|| self.block as u32);
            }
            self.emit()?;
            self.info.total_samples = self.sent;
            self.info.md5 = std::mem::take(&mut self.md5).finalize();
            if let Some(mut p) = self.last.take() {
                let extra = write_streaminfo(&self.info).map_err(super::backend_error)?;
                p.side_data
                    .push(SideData::NewExtradata(Buffer::from_slice(&extra)));
                self.queue.push_back(p);
            }
            self.eos = true;
            return Ok(SendStatus::Accepted);
        };
        let a = unit.as_audio().ok_or_else(|| super::bad("expected PCM"))?;
        let ch = usize::from(self.info.channels);
        if a.format != self.format
            || a.planes.len() != 1
            || a.sample_rate != self.info.sample_rate
            || a.channel_layout.nb_channels as usize != ch
        {
            return Err(super::bad("incompatible PCM block"));
        }
        let width = self.format.bytes_per_sample();
        let size = (a.nb_samples as usize)
            .checked_mul(ch * width)
            .ok_or_else(|| super::bad("PCM size overflow"))?;
        let mut data = a.planes[0]
            .data()
            .get(..size)
            .ok_or_else(|| super::bad("truncated PCM"))?;
        if !data.is_empty() {
            if let Some(choice) = self.first_block.take() {
                let chosen = *choice.get_or_init(|| {
                    let first = if (16..=65535).contains(&a.nb_samples) {
                        a.nb_samples
                    } else {
                        self.block as u32
                    };
                    // FFmpeg's raw parser abandons sparse frame sync markers.
                    // Keep even incompressible blocks readable after stream copy.
                    let bytes_per_frame = u32::from(self.info.channels)
                        * u32::from(self.info.bits_per_sample).div_ceil(8);
                    first.min(128 * 1024 / bytes_per_frame)
                });
                if !(16..=65535).contains(&chosen) {
                    return Err(super::bad("invalid FLAC block size"));
                }
                self.block = chosen as usize;
                self.info.min_block_size = chosen as u16;
                self.info.max_block_size = chosen as u16;
                self.extradata = write_streaminfo(&self.info).map_err(super::backend_error)?;
            }
            self.clock.submit(a)?;
        }
        while !data.is_empty() {
            let take = data
                .len()
                .min((self.block * ch - self.buffer.len()) * width);
            let (part, rest) = data.split_at(take);
            data = rest;
            if self.format == SampleFormat::S16 {
                self.buffer.extend(
                    part.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|w| i32::from(i16::from_ne_bytes(*w))),
                );
            } else {
                let shift = 32 - self.info.bits_per_sample;
                self.buffer.extend(
                    part.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| i32::from_ne_bytes(*w) >> shift),
                );
            }
            if self.buffer.len() == self.block * ch {
                self.emit()?;
            }
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.queue.pop_front() {
            RecvStatus::Ready(p)
        } else if self.eos {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.buffer.clear();
        self.queue.clear();
        self.last = None;
        self.eos = false;
        self.clock = Default::default();
        self.sent = 0;
        self.number = 0;
        self.md5 = Md5::new();
        self.info.min_frame_size = 0;
        self.info.max_frame_size = 0;
        self.info.md5 = [0; 16];
        self.info.total_samples = 0;
    }
}
