//! Base AC-3 analysis, framing and end-of-stream delay compensation.
mod frame;
use super::blocks::synthesis::window;
use frame::FrameEncoder;
use rustdct::{DctPlanner, mdct::Mdct};
use std::{collections::VecDeque, sync::Arc};
use wedeo_core::*;
use wedeo_syntax::ac3::Config;

pub(super) struct Factory;
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Ac3,
            name: "ac3",
            long_name: "Dolby Digital",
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
        if !matches!(pass, PassMode::Single) || a.format != SampleFormat::F32 {
            return Err(Error::unsupported(
                "ac3",
                "expected single-pass interleaved F32 audio",
            ));
        }
        let rate = u32::try_from(a.bit_rate).map_err(|_| super::bad("invalid bit rate"))?;
        let cfg = Config::for_encode(a.sample_rate, &a.channel_layout, rate)?;
        let ch = a.channel_layout.nb_channels as usize;
        let transform = DctPlanner::<f32>::new().plan_mdct(256, |_| {
            window()
                .iter()
                .chain(window().iter().rev())
                .copied()
                .collect()
        });
        Ok(Box::new(Ac3Encoder {
            id: t.id,
            cfg,
            dac3: cfg.dac3(),
            frames: FrameEncoder::new(cfg),
            scratch: vec![0.0; transform.get_scratch_len()],
            transform,
            history: vec![[0.0; 256]; ch],
            input: vec![vec![0.; 1536]; ch],
            used: 0,
            total: 0,
            sent: 0,
            clock: None,
            frame_balance: 0,
            eos: false,
            queue: VecDeque::new(),
        }))
    }
}
struct Ac3Encoder {
    id: TrackId,
    cfg: Config,
    dac3: [u8; 3],
    frames: FrameEncoder,
    transform: Arc<dyn Mdct<f32>>,
    scratch: Vec<f32>,
    history: Vec<[f32; 256]>,
    input: Vec<Vec<f32>>,
    used: usize,
    total: i64,
    sent: i64,
    clock: Option<i64>,
    frame_balance: i64,
    eos: bool,
    queue: VecDeque<Packet>,
}
impl Ac3Encoder {
    fn finish_frame(&mut self, final_block: bool) -> Result<()> {
        for (ch, pcm) in self.input.iter_mut().enumerate() {
            pcm[self.used..].fill(0.);
            for (blk, now) in pcm.as_chunks::<256>().0.iter().enumerate() {
                let out = &mut self.frames.spectra[ch][blk];
                self.transform.process_mdct_with_scratch(
                    &self.history[ch],
                    now,
                    out,
                    &mut self.scratch,
                );
                self.history[ch] = *now;
                for v in out {
                    *v = (*v * (-1.0 / 256.0)).clamp(-1.0, 1.0 - f32::EPSILON);
                }
            }
        }
        let large = self.cfg.rate() == 44100 && self.frame_balance < 0;
        let size = self.cfg.frame_bytes(large);
        let bytes = self.frames.encode(size, large)?;
        self.frame_balance +=
            size as i64 * 8 * i64::from(self.cfg.rate()) - 1536 * i64::from(self.cfg.bitrate());
        let tb = Rational::new(1, self.cfg.rate() as i32);
        let mut packet = Packet::new(Buffer::from_slice(&bytes), self.id, tb);
        packet.pts = Timestamp::new(
            self.clock
                .unwrap_or(0)
                .saturating_add(self.sent)
                .saturating_sub(256),
        );
        packet.dts = packet.pts;
        let tail = if final_block {
            (self.sent + 1536 - self.total - 256).clamp(0, 1536)
        } else {
            0
        };
        packet.duration = 1536 - tail;
        if self.sent == 0 || tail != 0 {
            packet.side_data.push(SideData::SampleTrim {
                skip_start: if self.sent == 0 { 256 } else { 0 },
                skip_end: tail as u32,
            });
        }
        packet.flags |= PacketFlags::KEY;
        self.sent += 1536;
        self.used = 0;
        self.queue.push_back(packet);
        Ok(())
    }
}
impl Encoder for Ac3Encoder {
    fn extradata(&self) -> &[u8] {
        &self.dac3
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            if !self.eos && self.total > 0 {
                while self.sent < self.total + 256 {
                    self.finish_frame(self.sent + 1536 >= self.total + 256)?;
                }
            }
            self.eos = true;
            return Ok(SendStatus::Accepted);
        };
        let a = unit.as_audio().ok_or_else(|| super::bad("expected PCM"))?;
        let ch = self.input.len();
        if self.eos
            || a.format != SampleFormat::F32
            || a.sample_rate != self.cfg.rate()
            || a.planes.len() != 1
            || a.channel_layout.nb_channels as usize != ch
        {
            return Err(super::bad("incompatible PCM block"));
        }
        let size = (a.nb_samples as usize)
            .checked_mul(4 * ch)
            .ok_or_else(|| super::bad("PCM size overflow"))?;
        let data = a.planes[0]
            .data()
            .get(..size)
            .ok_or_else(|| super::bad("truncated PCM"))?;
        if a.nb_samples == 0 {
            return Ok(SendStatus::Accepted);
        }
        if self.clock.is_none() {
            self.clock = Some(
                a.pts
                    .rescale(
                        a.time_base,
                        Rational::new(1, self.cfg.rate() as i32),
                        Rounding::NearInf,
                    )
                    .get()
                    .unwrap_or(0),
            );
        }
        // PCM comes in WAV order. The transform and coded channels follow acmod order.
        let order = oxideav_ac3::wave_order::wave_to_bitstream_map(self.cfg.mode, self.cfg.lfe);
        for sample in data.chunks_exact(4 * ch) {
            for (ix, word) in sample.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_ne_bytes(*word);
                self.input[order[ix] as usize][self.used] =
                    if v.is_finite() { v.clamp(-1., 1.) } else { 0. };
            }
            self.used += 1;
            self.total += 1;
            if self.used == 1536 {
                self.finish_frame(false)?;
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
        self.queue.clear();
        self.history.fill([0.; 256]);
        self.used = 0;
        self.total = 0;
        self.sent = 0;
        self.frame_balance = 0;
        self.clock = None;
        self.eos = false;
    }
}
