//! High-rate LC element encoder with a bounded bit reservoir and lookahead for short windows.
use super::bands;
use rusty_aac::{
    Error,
    encode::{self, FRAME_LEN},
};
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Window {
    Long = 0,
    Start = 1,
    Short = 2,
    Stop = 3,
}

struct Windows {
    short: Vec<f32>,
    start: Vec<f32>,
    stop: Vec<f32>,
}
impl Windows {
    fn get() -> &'static Self {
        static WINDOWS: std::sync::OnceLock<Windows> = std::sync::OnceLock::new();
        WINDOWS.get_or_init(Self::new)
    }
    fn new() -> Self {
        let sine = |n: usize| {
            (0..n)
                .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / n as f64).sin() as f32)
                .collect::<Vec<_>>()
        };
        let long = super::long_sine();
        let short = sine(256);
        let mut start = long.to_vec();
        start[1024..1472].fill(1.);
        start[1472..1600].copy_from_slice(&short[128..]);
        start[1600..].fill(0.);
        let stop = start.iter().rev().copied().collect();
        Self { short, start, stop }
    }
    fn transform(
        &self,
        seq: Window,
        prev: &[f32; FRAME_LEN],
        cur: &[f32; FRAME_LEN],
        rate: u32,
    ) -> Vec<f32> {
        let w: &[f32] = match seq {
            Window::Long => super::long_sine(),
            Window::Start => &self.start,
            Window::Stop => &self.stop,
            Window::Short => {
                let spectrum = encode::analyze_short(prev, cur, &self.short);
                let mut grouped = Vec::with_capacity(FRAME_LEN);
                for edges in bands::short(rate).windows(2) {
                    for w in spectrum.as_chunks::<128>().0 {
                        grouped.extend_from_slice(&w[usize::from(edges[0])..usize::from(edges[1])]);
                    }
                }
                return grouped;
            }
        };
        encode::analyze_long(prev, cur, w)
    }
}
// Look one transform ahead. Eight subwindows span the middle 1024
// samples of the next lapped transform. Each channel can request shorts.
fn attack(pcm: &VecDeque<f32>, channels: usize) -> bool {
    for c in 0..channels {
        let mut previous = pcm.get(63 * channels + c).copied().unwrap_or(0.);
        let mut average = 0.;
        for sb in 0..11 {
            let mut energy = 0.;
            let at = (64 + 128 * sb) * channels + c;
            for &s in pcm.iter().skip(at).step_by(channels).take(128) {
                let d = s - previous;
                energy += d * d;
                previous = s;
            }
            if sb >= 3 && energy > 10. * average && energy > 1.0e-10 {
                return true;
            }
            average = if sb == 0 {
                energy
            } else {
                0.5 * (energy + average)
            };
        }
    }
    false
}
pub(super) struct Encoder {
    bitrate: u32,
    quality: Option<super::quality::Model>,
    max_bits: i32,
    last_gain: u8,
    long_cut: usize,
    short_cut: usize,
    rate: u32,
    frame: i64,
    credit: i32,
    finished: bool,
    drain_overlap: bool,
    pending: VecDeque<f32>,
    previous: Vec<[f32; FRAME_LEN]>,
    windows: &'static Windows,
    seq: Window,
    short_now: bool,
    grouped: Vec<u16>,
    bands: &'static [u16],
}

impl Encoder {
    pub fn new(
        rate: u32,
        channels: usize,
        bitrate: u32,
        cutoff: u32,
        limit: Option<usize>,
        quality: Option<super::quality::Model>,
    ) -> Self {
        // aaccoder_nmr.h admits a whole scalefactor band when its first
        // line is below the cutoff. Short spectra are stored by grouped band.
        let cutoff_line = |edges: &[u16], length: u32| {
            let line = u64::from(cutoff) * 2 * u64::from(length) / u64::from(rate);
            edges
                .iter()
                .find(|&&e| u64::from(e) >= line)
                .map_or(length as usize, |&e| usize::from(e))
        };
        Self {
            bitrate,
            quality,
            max_bits: (6144 * channels - 16).min(limit.unwrap_or(usize::MAX)) as i32,
            last_gain: 140,
            long_cut: cutoff_line(bands::long(rate), 1024),
            short_cut: 8 * cutoff_line(bands::short(rate), 128),
            rate,
            frame: 0,
            credit: 0,
            finished: false,
            drain_overlap: false,
            pending: VecDeque::new(),
            previous: vec![[0.; FRAME_LEN]; channels],
            windows: Windows::get(),
            seq: Window::Long,
            short_now: false,
            grouped: bands::short(rate).iter().map(|v| v * 8).collect(),
            bands: bands::long(rate),
        }
    }

    pub fn push(&mut self, data: &[f32]) {
        self.drain_overlap |= !data.is_empty();
        self.pending.extend(data.iter().map(|&x| {
            if x.is_nan() {
                0.
            } else {
                x.clamp(-encode::MAX_INPUT_AMPLITUDE, encode::MAX_INPUT_AMPLITUDE)
            }
        }));
    }

    pub fn apply_abr(&mut self, setting: super::abr::Setting) {
        if let Some(model) = &mut self.quality {
            model.abr = Some(setting);
        }
    }
    pub fn short_window(&self) -> bool {
        self.seq == Window::Short
    }
    pub fn finish(&mut self) {
        self.finished = true;
    }

    pub fn next(&mut self) -> rusty_aac::Result<encode::EncodedPacket> {
        let channels = self.previous.len();
        if !self.finished && self.pending.len() < 3 * FRAME_LEN * channels {
            return Err(Error::Again);
        }
        if self.pending.is_empty() {
            if !self.drain_overlap {
                return Err(Error::Eof);
            }
            self.drain_overlap = false;
        }
        let short_next = attack(&self.pending, channels);
        self.seq = match self.seq {
            Window::Start => Window::Short,
            Window::Short if self.short_now || short_next => Window::Short,
            Window::Short => Window::Stop,
            _ if short_next => Window::Start,
            _ => Window::Long,
        };
        self.short_now = short_next;
        let bands = if self.seq == Window::Short {
            self.grouped.as_slice()
        } else {
            self.bands
        };
        let mut spectra = Vec::new();
        for (c, prev) in self.previous.iter_mut().enumerate() {
            let mut current = [0.; FRAME_LEN];
            for (dst, &sample) in current
                .iter_mut()
                .zip(self.pending.iter().skip(c).step_by(channels))
            {
                *dst = sample;
            }
            let mut spectrum = self.windows.transform(self.seq, prev, &current, self.rate);
            let cut = if self.seq == Window::Short {
                self.short_cut
            } else {
                self.long_cut
            };
            spectrum[cut..].fill(0.);
            spectra.push(spectrum);
            *prev = current;
        }
        self.pending
            .drain(..self.pending.len().min(FRAME_LEN * channels));

        let mut ms = vec![false; bands.len() - 1];
        if let [l, r] = spectra.as_mut_slice() {
            for (i, edges) in bands.windows(2).enumerate() {
                let range = usize::from(edges[0])..usize::from(edges[1]);
                let mut ll = 0f64;
                let mut rr = 0f64;
                let mut lr = 0f64;
                for j in range.clone() {
                    ll += f64::from(l[j]).powi(2);
                    rr += f64::from(r[j]).powi(2);
                    lr += f64::from(l[j]) * f64::from(r[j]);
                }
                if lr.abs() > 0.45 * (ll + rr) {
                    ms[i] = true;
                    for j in range {
                        let a = l[j];
                        let b = r[j];
                        l[j] = (a + b) * 0.5;
                        r[j] = (a - b) * 0.5;
                    }
                }
            }
        }
        let output = if let Some(model) = &mut self.quality {
            super::quant::encode_quality(
                &spectra,
                bands,
                &ms,
                self.max_bits as usize,
                self.seq,
                model,
                &mut self.last_gain,
            )
        } else {
            let mean = (u64::from(self.bitrate) * FRAME_LEN as u64 / u64::from(self.rate)) as i32;
            let budget = (mean
                + self.credit.min(if self.seq == Window::Long {
                    mean / 4
                } else {
                    mean
                }))
            .clamp(64, self.max_bits) as usize;
            let output =
                super::quant::encode(&spectra, bands, &ms, budget, self.seq, &mut self.last_gain);
            let used = output.bit_len();
            self.credit = (self.credit + mean - used as i32).clamp(-mean / 2, 2 * mean);
            output
        };
        let data = output.into_bytes();
        let pts = self.frame * FRAME_LEN as i64;
        self.frame += 1;
        Ok(encode::EncodedPacket {
            data,
            pts,
            duration: FRAME_LEN as u32,
        })
    }
}
