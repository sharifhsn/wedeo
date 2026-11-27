//! Packetize interleaved signed PCM into QuickTime IMA channel groups.
use audio_codec_algorithms::{AdpcmImaState, encode_adpcm_ima_ima4};
use std::collections::VecDeque;
use wedeo_core::*;

pub(crate) struct Factory;
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::AdpcmImaQt,
            name: "adpcm_ima_qt",
            long_name: "QuickTime IMA ADPCM",
            media_type: MediaType::Audio,
        }
    }
    fn open(
        &self,
        track: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let a = track
            .params
            .audio()
            .ok_or_else(|| Error::invalid_argument("ima4", "expected audio"))?;
        let ch = a.channel_layout.nb_channels as usize;
        if !matches!(pass, PassMode::Single)
            || a.format != SampleFormat::S16
            || !(1..=2).contains(&ch)
            || !(1..=i32::MAX as u32).contains(&a.sample_rate)
        {
            return Err(Error::unsupported(
                "ima4",
                "expected single-pass, mono or stereo S16",
            ));
        }
        Ok(Box::new(ImaEncoder {
            id: track.id,
            time_base: Rational::new(1, a.sample_rate as i32),
            states: vec![AdpcmImaState::new(); ch],
            channels: vec![[0; 64]; ch],
            used: 0,
            start: Timestamp::NONE,
            packets: VecDeque::new(),
            done: false,
        }))
    }
}
struct ImaEncoder {
    id: TrackId,
    time_base: Rational,
    states: Vec<AdpcmImaState>,
    channels: Vec<[i16; 64]>,
    used: usize,
    start: Timestamp,
    packets: VecDeque<Packet>,
    done: bool,
}
impl ImaEncoder {
    fn finish_block(&mut self) {
        let mut bytes = Vec::with_capacity(self.channels.len() * 34);
        for (samples, state) in self.channels.iter_mut().zip(&mut self.states) {
            samples[self.used..].fill(0);
            let mut block = [0; 34];
            encode_adpcm_ima_ima4(samples, state, &mut block);
            bytes.extend_from_slice(&block);
        }
        let mut p = Packet::new(Buffer::from_slice(&bytes), self.id, self.time_base);
        p.flags |= PacketFlags::KEY;
        p.pts = self.start;
        p.dts = p.pts;
        p.duration = self.used as i64;
        if self.used < 64 {
            p.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: (64 - self.used) as u32,
            });
        }
        self.packets.push_back(p);
        self.used = 0;
    }
}
impl Encoder for ImaEncoder {
    fn extradata(&self) -> &[u8] {
        &[]
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.packets.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            if self.used != 0 {
                self.finish_block();
            }
            self.done = true;
            return Ok(SendStatus::Accepted);
        };
        let a = unit
            .as_audio()
            .ok_or_else(|| Error::invalid_argument("ima4", "expected PCM"))?;
        let ch = self.channels.len();
        if self.done
            || a.format != SampleFormat::S16
            || a.sample_rate != self.time_base.den as u32
            || a.channel_layout.nb_channels as usize != ch
            || a.planes.len() != 1
        {
            return Err(Error::invalid_argument("ima4", "incompatible PCM block"));
        }
        let n = (a.nb_samples as usize)
            .checked_mul(2 * ch)
            .ok_or_else(|| Error::invalid_argument("ima4", "PCM block too large"))?;
        let bytes = a.planes[0]
            .data()
            .get(..n)
            .ok_or_else(|| Error::invalid_data("ima4", "incomplete PCM block"))?;
        let pts = a
            .pts
            .rescale(a.time_base, self.time_base, Rounding::NearInf)
            .get();
        for (i, frame) in bytes.chunks_exact(2 * ch).enumerate() {
            if self.used == 0 {
                self.start = pts.map_or(Timestamp::NONE, |v| {
                    Timestamp::new(v.saturating_add(i as i64))
                });
            }
            for (channel, word) in self.channels.iter_mut().zip(frame.as_chunks::<2>().0) {
                channel[self.used] = i16::from_ne_bytes(*word);
            }
            self.used += 1;
            if self.used == 64 {
                self.finish_block();
            }
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.packets.pop_front() {
            RecvStatus::Ready(p)
        } else if self.done {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.states.fill(AdpcmImaState::new());
        self.used = 0;
        self.start = Timestamp::NONE;
        self.packets.clear();
        self.done = false;
    }
}
