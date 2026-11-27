//! Block encoders for Apple IMA4 and the two 4-bit WAV formats. The WAV
//! nibble decisions follow FFmpeg adpcmenc.c (LGPL-2.1-or-later, copyright
//! 2001–2003 The FFmpeg project).
mod trellis;
use audio_codec_algorithms::{AdpcmImaState, encode_adpcm_ima_ima4};
use std::collections::VecDeque;
use trellis::Search;
use wedeo_core::*;
use wedeo_syntax::adpcm::WavBlock;

pub(crate) struct Factory(pub CodecId);
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        const fn desc(
            id: CodecId,
            name: &'static str,
            long_name: &'static str,
        ) -> EncoderDescriptor {
            EncoderDescriptor {
                codec_id: id,
                name,
                long_name,
                media_type: MediaType::Audio,
            }
        }
        const QT: EncoderDescriptor =
            desc(CodecId::AdpcmImaQt, "adpcm_ima_qt", "QuickTime IMA ADPCM");
        const IMA: EncoderDescriptor = desc(CodecId::AdpcmImaWav, "adpcm_ima_wav", "IMA WAV ADPCM");
        const MS: EncoderDescriptor = desc(CodecId::AdpcmMs, "adpcm_ms", "Microsoft ADPCM");
        match self.0 {
            CodecId::AdpcmImaQt => &QT,
            CodecId::AdpcmImaWav => &IMA,
            _ => &MS,
        }
    }
    fn options(&self) -> &'static [OptionSchema] {
        const SEARCH: OptionSchema = OptionSchema {
            name: "trellis",
            kind: OptionKind::Int { min: 0, max: 16 },
            default: "0",
            help: "ADPCM trellis depth (0 selects greedy encoding)",
        };
        const SIZE: OptionSchema = OptionSchema {
            name: "block_size",
            kind: OptionKind::Int { min: 32, max: 8192 },
            default: "1024",
            help: "WAV ADPCM block bytes (power of two)",
        };
        if self.0 == CodecId::AdpcmImaQt {
            &[SEARCH]
        } else {
            &[SEARCH, SIZE]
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
            .ok_or_else(|| Error::invalid_argument("adpcm", "expected audio"))?;
        let channels = a.channel_layout.nb_channels as usize;
        if !matches!(pass, PassMode::Single)
            || a.format != SampleFormat::S16
            || !(1..=2).contains(&channels)
            || !(1..=i32::MAX as u32).contains(&a.sample_rate)
        {
            return Err(Error::unsupported(
                "adpcm",
                "expected single-pass mono or stereo interleaved S16",
            ));
        }
        let (frames, config, state) = if self.0 == CodecId::AdpcmImaQt {
            (
                64,
                Vec::new(),
                State::Qt(std::array::from_fn(|_| AdpcmImaState::new())),
            )
        } else {
            let mut params = a.clone();
            let block = WavBlock::configure_encoder(
                self.0,
                &mut params,
                if a.block_align == 0 {
                    1024
                } else {
                    a.block_align
                },
            )?;
            let state = if self.0 == CodecId::AdpcmMs {
                State::Ms([16; 2])
            } else {
                State::Ima([0; 2])
            };
            (block.frames_per_block(), block.format_extension()?, state)
        };
        Ok(Box::new(Stream {
            id: track.id,
            tb: Rational::new(1, a.sample_rate as i32),
            channels,
            frames,
            config,
            state,
            trellis: None,
            samples: Vec::with_capacity(frames * channels),
            start: Timestamp::NONE,
            queue: VecDeque::new(),
            done: false,
        }))
    }
}
enum State {
    Qt([AdpcmImaState; 2]),
    Ima([usize; 2]),
    Ms([i32; 2]),
}
struct Stream {
    id: TrackId,
    tb: Rational,
    channels: usize,
    frames: usize,
    config: Vec<u8>,
    state: State,
    trellis: Option<Search>,
    samples: Vec<i16>,
    start: Timestamp,
    queue: VecDeque<Packet>,
    done: bool,
}

const ADAPT: [i32; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];
fn ima_step(previous: i32, index: usize, code: u8) -> (i32, usize) {
    let mag = usize::from(code & 7);
    let diff = super::ima::STEPS[index] * (2 * mag as i32 + 1) / 8;
    (
        (previous + if code & 8 != 0 { -diff } else { diff }).clamp(-32768, 32767),
        (index as i32 + super::ima::INDEX[2][mag]).clamp(0, 88) as usize,
    )
}
fn ima_wav(
    pcm: &[i16],
    ch: usize,
    indices: &mut [usize; 2],
    out: &mut Vec<u8>,
    search: Option<&mut Search>,
) -> Result<()> {
    let mut previous = [0; 2];
    for c in 0..ch {
        previous[c] = i32::from(pcm[c]);
        out.extend(pcm[c].to_le_bytes());
        out.extend([indices[c] as u8, 0]);
    }
    if let Some(search) = search {
        let mut codes = Vec::with_capacity(ch);
        for c in 0..ch {
            let (data, _, index) = search.encode(
                pcm[ch + c..].iter().step_by(ch).copied(),
                previous[c],
                indices[c] as i32,
                false,
            )?;
            codes.push(data);
            indices[c] = index as usize;
        }
        for start in (0..codes[0].len()).step_by(8) {
            for plane in &codes {
                for pair in plane[start..start + 8].as_chunks::<2>().0 {
                    out.push(pair[0] | pair[1] << 4);
                }
            }
        }
        return Ok(());
    }
    for stripe in pcm[ch..].chunks_exact(8 * ch) {
        for c in 0..ch {
            // WAV uses the combined product in its encoder feedback loop.
            // The reference decoder rounds the individual step contributions.
            let mut next = |sample: i16| {
                let delta = i32::from(sample) - previous[c];
                let step = super::ima::STEPS[indices[c]];
                let mag = (delta.abs() * 4 / step).min(7);
                let code = mag as u8 | (u8::from(delta < 0) << 3);
                (previous[c], indices[c]) = ima_step(previous[c], indices[c], code);
                code
            };
            for pair in stripe.chunks_exact(2 * ch) {
                let low = next(pair[c]);
                out.push(low | next(pair[c + ch]) << 4);
            }
        }
    }
    Ok(())
}

fn microsoft(
    pcm: &[i16],
    ch: usize,
    deltas: &mut [i32; 2],
    out: &mut Vec<u8>,
    search: Option<&mut Search>,
) -> Result<()> {
    let mut previous = [0; 2];
    out.resize(ch, 0); // FFmpeg uses predictor zero (copy preceding sample).
    for &d in &deltas[..ch] {
        out.extend((d as u16).to_le_bytes());
    }
    for c in 0..ch {
        previous[c] = i32::from(pcm[ch + c]);
        out.extend(pcm[ch + c].to_le_bytes());
    }
    for v in &pcm[..ch] {
        out.extend(v.to_le_bytes());
    }
    if let Some(search) = search {
        let mut codes = Vec::with_capacity(ch);
        for c in 0..ch {
            let (data, _, step) = search.encode(
                pcm[2 * ch + c..].iter().step_by(ch).copied(),
                previous[c],
                deltas[c],
                true,
            )?;
            codes.push(data);
            deltas[c] = step;
        }
        if ch == 1 {
            for p in codes[0].as_chunks::<2>().0 {
                out.push(p[0] << 4 | p[1]);
            }
        } else {
            out.extend(codes[0].iter().zip(&codes[1]).map(|(l, r)| l << 4 | r));
        }
        return Ok(());
    }
    let mut next = |c: usize, sample: i16| {
        let delta = deltas[c];
        let diff = i32::from(sample) - previous[c];
        let bias = if diff < 0 { -(delta / 2) } else { delta / 2 };
        let code = ((diff + bias) / delta).clamp(-8, 7);
        previous[c] = (previous[c] + code * delta).clamp(-32768, 32767);
        let nibble = (code & 15) as u8;
        deltas[c] = ((ADAPT[nibble as usize] * delta) >> 8).max(16);
        nibble
    };
    for pair in pcm[2 * ch..].as_chunks::<2>().0 {
        let high = next(0, pair[0]);
        out.push(high << 4 | next(ch - 1, pair[1]));
    }
    Ok(())
}
impl Stream {
    fn finish(&mut self) -> Result<()> {
        let used = self.samples.len() / self.channels;
        self.samples.resize(self.channels * self.frames, 0);
        let mut bytes = Vec::with_capacity(self.samples.len() / 2 + 8 * self.channels);
        match &mut self.state {
            State::Qt(states) => {
                for (c, state) in states.iter_mut().enumerate().take(self.channels) {
                    let plane = std::array::from_fn(|i| self.samples[i * self.channels + c]);
                    if let Some(search) = &mut self.trellis {
                        let header =
                            (state.predictor as u16 & 0xff80) | u16::from(state.step_index);
                        bytes.extend(header.to_be_bytes());
                        let (codes, pred, index) = search.encode(
                            plane.iter().copied(),
                            i32::from(state.predictor),
                            i32::from(state.step_index),
                            false,
                        )?;
                        bytes.extend(codes.as_chunks::<2>().0.iter().map(|p| p[0] | p[1] << 4));
                        state.predictor = pred as i16;
                        state.step_index = index as u8;
                        continue;
                    }
                    let mut block = [0; 34];
                    encode_adpcm_ima_ima4(&plane, state, &mut block);
                    bytes.extend(block);
                }
            }
            State::Ima(indices) => ima_wav(
                &self.samples,
                self.channels,
                indices,
                &mut bytes,
                self.trellis.as_mut(),
            )?,
            State::Ms(deltas) => microsoft(
                &self.samples,
                self.channels,
                deltas,
                &mut bytes,
                self.trellis.as_mut(),
            )?,
        }
        let mut p = Packet::new(Buffer::from_slice(&bytes), self.id, self.tb);
        p.flags |= PacketFlags::KEY;
        p.pts = self.start;
        p.dts = p.pts;
        p.duration = used as i64;
        if used != self.frames {
            p.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: (self.frames - used) as u32,
            });
        }
        self.queue.push_back(p);
        self.samples.clear();
        Ok(())
    }
}
impl Encoder for Stream {
    fn set_trellis(&mut self, depth: u8) -> Result<()> {
        self.trellis = if depth == 0 {
            None
        } else {
            Some(Search::new(depth)?)
        };
        Ok(())
    }
    fn extradata(&self) -> &[u8] {
        &self.config
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(u) = unit else {
            if !self.samples.is_empty() {
                self.finish()?;
            }
            self.done = true;
            return Ok(SendStatus::Accepted);
        };
        let a = u
            .as_audio()
            .ok_or_else(|| Error::invalid_argument("adpcm", "expected PCM"))?;
        if self.done
            || a.format != SampleFormat::S16
            || a.sample_rate != self.tb.den as u32
            || a.channel_layout.nb_channels as usize != self.channels
            || a.planes.len() != 1
        {
            return Err(Error::invalid_argument("adpcm", "incompatible PCM block"));
        }
        let stride = self.channels * 2;
        let n = (a.nb_samples as usize)
            .checked_mul(stride)
            .ok_or_else(|| Error::invalid_data("adpcm", "PCM size overflow"))?;
        let mut raw = a.planes[0]
            .data()
            .get(..n)
            .ok_or_else(|| Error::invalid_data("adpcm", "short PCM block"))?;
        let pts = a.pts.rescale(a.time_base, self.tb, Rounding::NearInf);
        while !raw.is_empty() {
            if self.samples.is_empty() {
                self.start = pts
                    .checked_add(((n - raw.len()) / stride) as i64)
                    .unwrap_or(Timestamp::NONE);
            }
            let left = self.frames * self.channels - self.samples.len();
            let (chunk, rest) = raw.split_at(raw.len().min(left * 2));
            raw = rest;
            self.samples.extend(
                chunk
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| i16::from_ne_bytes(*v)),
            );
            if self.samples.len() == self.frames * self.channels {
                self.finish()?;
            }
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.queue.pop_front() {
            RecvStatus::Ready(p)
        } else if self.done {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.done = false;
        self.queue.clear();
        self.samples.clear();
        match &mut self.state {
            State::Qt(s) => s.fill(AdpcmImaState::new()),
            State::Ima(s) => s.fill(0),
            State::Ms(s) => s.fill(16),
        }
    }
}
