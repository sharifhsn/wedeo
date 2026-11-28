//! Synchronize SILK's resampler delay with complete Opus packet clocks.
//! Each elementary stream can select a different coding mode within one
//! multistream packet, so each has its own resampler and number of samples due.
use super::opus::OpusStreams;
use opus1::SilkLayer;
use std::collections::VecDeque;
use wedeo_audio_ops::{PolyphaseResampler, SwrPolyphaseConfig};
use wedeo_core::{Error, Packet, Result};

struct Stream {
    channels: usize,
    resampler: Option<PolyphaseResampler>,
    missing: usize,
    ready: Vec<f32>,
    high: Vec<f32>,
    has_upper: bool,
    sync: Vec<f32>,
    envelopes: VecDeque<opus1::SilkEnvelope>,
    position: usize,
    slab: Vec<f32>,
}

impl Stream {
    fn new(channels: usize) -> Self {
        Self {
            channels,
            resampler: None,
            missing: 0,
            ready: Vec::new(),
            high: Vec::new(),
            has_upper: false,
            sync: Vec::new(),
            envelopes: VecDeque::new(),
            position: 0,
            slab: Vec::new(),
        }
    }
    fn drain(&mut self, limit: usize) -> Result<()> {
        let Some(swr) = self.resampler.as_mut() else {
            return Ok(());
        };
        self.slab.resize(limit * self.channels, 0.);
        let count = swr.drain_f32_slab(&mut self.slab, limit, limit)?;
        let mut first = 0;
        while first < count {
            let envelope = self.envelopes.front().expect("one envelope per SILK frame");
            let frames = (envelope.frames - self.position).min(count - first);
            let start = self.ready.len();
            self.ready.resize(start + frames * self.channels, 0.);
            let dest = &mut self.ready[start..];
            let left = &self.slab[first..first + frames];
            if let Some(gain) = envelope.constant_gain() {
                if self.channels == 1 {
                    for (v, &x) in dest.iter_mut().zip(left) {
                        *v = x * gain;
                    }
                } else {
                    let right = &self.slab[limit + first..limit + first + frames];
                    for ((pair, &l), &r) in
                        dest.as_chunks_mut::<2>().0.iter_mut().zip(left).zip(right)
                    {
                        *pair = [l * gain, r * gain];
                    }
                }
            } else {
                for (i, frame) in dest.chunks_exact_mut(self.channels).enumerate() {
                    let gain = envelope.weight(self.position + i);
                    for (ch, v) in frame.iter_mut().enumerate() {
                        *v = self.slab[ch * limit + first + i] * gain;
                    }
                }
            }
            self.position += frames;
            first += frames;
            if self.position == envelope.frames {
                self.envelopes.pop_front();
                self.position = 0;
            }
        }
        self.missing -= count;
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        if let Some(swr) = self.resampler.as_mut() {
            swr.flush();
            self.drain(self.missing)?;
            if self.missing != 0 {
                return Err(Error::invalid_data("opus", "short SILK resampler flush"));
            }
            self.resampler = None;
        }
        Ok(())
    }
    fn complete(&mut self, n: usize) -> Result<()> {
        self.finish()?;
        self.ready.resize(self.ready.len() + n * self.channels, 0.);
        Ok(())
    }
    fn push(&mut self, layers: Vec<SilkLayer>, frames: usize) -> Result<()> {
        if layers.is_empty() {
            return self.complete(frames);
        }
        let mut total = 0;
        for layer in layers {
            match layer {
                SilkLayer::Complete(n) => {
                    self.complete(n)?;
                    total += n;
                }
                SilkLayer::Base {
                    rate,
                    pcm,
                    envelope,
                } => {
                    let n = envelope.frames;
                    if self.resampler.as_ref().is_none_or(|r| r.in_rate() != rate) {
                        self.finish()?;
                        let delay = match rate {
                            8000 => 4,
                            12000 => 8,
                            16000 => 11,
                            _ => {
                                return Err(Error::invalid_data(
                                    "opus",
                                    "invalid SILK internal rate",
                                ));
                            }
                        };
                        let mut cfg = SwrPolyphaseConfig::new(rate, 48000);
                        cfg.filter_size = 16;
                        let mut swr = PolyphaseResampler::new(cfg, self.channels, false)?;
                        swr.push_f32_slab(&[0.; 22], delay, delay)?;
                        self.resampler = Some(swr);
                    }
                    let count = pcm.len() / self.channels;
                    if count * 48000 != n * rate as usize || pcm.len() != count * self.channels {
                        return Err(Error::invalid_data(
                            "opus",
                            "inconsistent SILK layer duration",
                        ));
                    }
                    let swr = self.resampler.as_mut().unwrap();
                    if self.channels == 1 {
                        swr.push_f32_slab(&pcm, count, count)?;
                    } else {
                        self.slab.resize(pcm.len(), 0.);
                        let (left, right) = self.slab.split_at_mut(count);
                        for ((l, r), pair) in left.iter_mut().zip(right).zip(pcm.as_chunks::<2>().0)
                        {
                            *l = pair[0];
                            *r = pair[1];
                        }
                        swr.push_f32_slab(&self.slab, count, count)?;
                    }
                    self.missing += n;
                    self.envelopes.push_back(envelope);
                    self.drain(n)?;
                    total += n;
                }
            }
        }
        if total != frames {
            return Err(Error::invalid_data(
                "opus",
                "inconsistent packet layer duration",
            ));
        }
        Ok(())
    }
}

pub(super) struct Timeline {
    streams: Vec<Stream>,
    mapping: Vec<Option<(usize, usize)>>,
    last: Option<Packet>,
}

impl Timeline {
    pub(super) fn new(inner: &OpusStreams, channels: usize) -> Self {
        let (count, coupled, map) = match inner {
            OpusStreams::Single(_) => (
                1,
                usize::from(channels == 2),
                (0..channels as u8).collect::<Vec<_>>(),
            ),
            OpusStreams::Mapped(d) => (
                d.layout().streams(),
                d.layout().coupled_streams(),
                d.layout().mapping().to_vec(),
            ),
        };
        let mapping = map
            .into_iter()
            .map(|k| {
                let index = usize::from(k);
                if k == 255 {
                    None
                } else if index < 2 * coupled {
                    Some((index / 2, index % 2))
                } else {
                    Some((index - coupled, 0))
                }
            })
            .collect();
        Self {
            streams: (0..count)
                .map(|i| Stream::new(if i < coupled { 2 } else { 1 }))
                .collect(),
            mapping,
            last: None,
        }
    }
    pub(super) fn active(&self) -> bool {
        self.streams
            .iter()
            .any(|s| s.resampler.is_some() || !s.sync.is_empty())
    }

    fn render(&mut self, buf: &mut Vec<f32>) -> usize {
        let n = self
            .streams
            .iter()
            .map(|s| s.ready.len() / s.channels)
            .min()
            .unwrap_or(0);
        let channels = self.mapping.len();
        let size = n * channels;
        if buf.len() < size {
            buf.resize(size, 0.);
        }
        buf[..size].fill(0.);
        // FFmpeg counts newly decoded samples in each elementary stream.
        // Samples queued at its previous boundary precede the new samples in
        // the output buffer. Surplus is taken from the new decode at index n.
        for (idx, s) in self.streams.iter_mut().enumerate() {
            let new = s.ready.len();
            if s.has_upper {
                for (low, &high) in s.ready.iter_mut().zip(&s.high[..new]) {
                    *low += high;
                }
            }
            s.high.drain(..new);
            s.has_upper &= !s.high.is_empty();
            let prefix = n.min(s.sync.len() / s.channels);
            for (ch, source) in self.mapping.iter().enumerate() {
                if let Some((stream, lane)) = *source {
                    if stream != idx {
                        continue;
                    }
                    let mut dest = buf[..size].iter_mut().skip(ch).step_by(channels);
                    for sample in s.sync.iter().skip(lane).step_by(s.channels).take(prefix) {
                        *dest.next().unwrap() = *sample;
                    }
                    for (dst, sample) in dest.zip(s.ready.iter().skip(lane).step_by(s.channels)) {
                        *dst = *sample;
                    }
                }
            }
            s.sync.clear();
            s.sync.extend_from_slice(&s.ready[n * s.channels..]);
            s.ready.clear();
        }
        n
    }

    pub(super) fn push(
        &mut self,
        pkt: &Packet,
        buf: &mut Vec<f32>,
        n: usize,
        inner: &mut OpusStreams,
    ) -> Result<usize> {
        let channels = self.mapping.len();
        if channels * n > buf.len() {
            return Err(Error::invalid_data("opus", "inconsistent channel map"));
        }
        for (idx, s) in self.streams.iter_mut().enumerate() {
            let d = match inner {
                OpusStreams::Single(d) => d,
                OpusStreams::Mapped(d) => d.stream_decoder_mut(idx).unwrap(),
            };
            let layers = d.take_silk_layers();
            let upper = layers.is_empty()
                || layers.iter().any(|l| match l {
                    SilkLayer::Base { envelope, .. } => envelope.has_upper_layer,
                    SilkLayer::Complete(_) => true,
                });
            s.push(layers, n)?;
            let start = s.high.len();
            s.high.resize(start + n * s.channels, 0.);
            if !upper {
                continue;
            }
            s.has_upper = true;
            let mut inputs = [None; 2];
            for (dst, source) in self.mapping.iter().enumerate() {
                if let Some((stream, lane)) = *source
                    && stream == idx
                {
                    inputs[lane] = Some(dst);
                }
            }

            for (lane, input) in inputs[..s.channels].iter().enumerate() {
                if let Some(ch) = input {
                    let samples = buf[..n * channels].iter().skip(*ch).step_by(channels);
                    for (dst, &x) in s.high[start..]
                        .iter_mut()
                        .skip(lane)
                        .step_by(s.channels)
                        .zip(samples)
                    {
                        *dst = x;
                    }
                }
            }
        }
        let count = self.render(buf);
        self.last = if self
            .streams
            .iter()
            .any(|s| !s.high.is_empty() || !s.sync.is_empty())
        {
            Some(pkt.clone())
        } else {
            None
        };
        Ok(count)
    }

    pub(super) fn finish(&mut self, buf: &mut Vec<f32>) -> Result<Option<(Packet, usize)>> {
        for s in &mut self.streams {
            s.finish()?;
        }
        let n = self.render(buf);
        if self.streams.iter().any(|s| !s.high.is_empty()) {
            return Err(Error::invalid_data("opus", "incomplete SILK flush"));
        }
        Ok(self
            .last
            .take()
            .map(|pkt| (pkt, n))
            .filter(|(_, n)| *n != 0))
    }
}
