//! AAC-LC low-frequency element. As in FFmpeg's aacenc.c, use a
//! sine-windowed long MDCT and code only the lowest scalefactor bands.
use super::*;
use rusty_aac::encode::{self, FRAME_LEN};
use std::collections::VecDeque;

pub(super) struct Lfe {
    quality: Option<Box<quality::Model>>,
    rate: u32,
    quality_cap: usize,
    previous: Box<[f32; FRAME_LEN]>,
    pending: VecDeque<f32>,
    bands: usize,
    lines: usize,
    budget: usize,
    finished: bool,
}

impl Lfe {
    pub fn new(rate: u32, budget: ElementBudget, quality: Option<quality::Model>) -> Self {
        let (bands, lines) = if rate >= 22050 {
            (3, 12)
        } else if rate >= 11025 {
            (1, 8)
        } else {
            (1, 12)
        };
        Self {
            quality: quality.map(Box::new),
            rate,
            quality_cap: budget.max_bits.unwrap_or(6144 - 16).min(6144 - 16),
            previous: Box::new([0.; FRAME_LEN]),
            pending: VecDeque::new(),
            bands,
            lines,
            budget: ((u64::from(budget.bitrate) * FRAME_LEN as u64 / u64::from(rate)) as usize)
                .min(budget.max_bits.unwrap_or(usize::MAX)),
            finished: false,
        }
    }
    pub fn push(&mut self, pcm: &[f32]) {
        // Match the full-range backend's policy for floating-point PCM.
        self.pending.extend(pcm.iter().map(|&s| {
            if s.is_nan() {
                0.0
            } else {
                s.clamp(-encode::MAX_INPUT_AMPLITUDE, encode::MAX_INPUT_AMPLITUDE)
            }
        }));
    }
    pub fn is_drained(&self) -> bool {
        self.pending.is_empty()
    }
    pub fn finish(&mut self) {
        self.finished = true;
    }

    pub fn element(&mut self, tag: u8, writer: &mut encode::BitWriter) -> Result<()> {
        if self.pending.len() < FRAME_LEN && !self.finished {
            return Err(Error::internal(
                "aac/lfe",
                "insufficient PCM for the bed frame",
            ));
        }
        let mut current = [0.; FRAME_LEN];
        for (dst, value) in current
            .iter_mut()
            .zip(self.pending.drain(..self.pending.len().min(FRAME_LEN)))
        {
            *dst = value;
        }
        let spectrum = encode::analyze_long(&self.previous, &current, super::long_sine());
        *self.previous = current;
        if let Some(model) = &mut self.quality {
            let mut spectrum = spectrum;
            spectrum.truncate(self.lines);
            let offsets = &bands::long(self.rate)[..=self.bands];
            let element = quant::encode_quality(
                &[spectrum],
                offsets,
                &[false; 3],
                self.quality_cap,
                high_rate::Window::Long,
                model,
                &mut 100,
            );
            return copy_elements(writer, &element.into_bytes(), Some((3, tag)));
        }

        // abs(q) = floor((abs(X)/2^((gain-100)/4))^(3/4) + 0.4054).
        // Book 11 carries signed pairs up to magnitude 8191 using escapes.
        let mut powers = [0.; 12];
        for (p, &x) in powers.iter_mut().zip(&spectrum[..self.lines]) {
            *p = f64::from(x.abs()).powf(0.75);
        }
        let peak = powers.iter().copied().fold(0., f64::max);
        let mut gain = (100. + (peak / 8191.).log2() / 0.1875)
            .ceil()
            .clamp(0., 255.) as u8;
        let mut values = [0i32; 12];
        loop {
            let scale = 2f64.powf((100. - f64::from(gain)) * 0.1875);
            for (i, q) in values[..self.lines].iter_mut().enumerate() {
                let v = (powers[i] * scale + 0.4054).min(8191.) as i32;
                *q = if spectrum[i].is_sign_negative() {
                    -v
                } else {
                    v
                };
            }
            let bits: usize = values[..self.lines]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| encode::spectral_bits(11, pair).expect("bounded AAC escape pair"))
                .sum();
            if bits + 38 + self.bands <= self.budget
                || values.iter().all(|&v| v == 0)
                || gain == 255
            {
                break;
            }
            gain += 1;
        }
        let bands = if values.iter().any(|&q| q != 0) {
            self.bands
        } else {
            0
        };
        writer.write(3, 3); // ID_LFE
        writer.write(u32::from(tag), 4);
        writer.write(u32::from(gain), 8);
        writer.write(0, 4); // reserved, ONLY_LONG_SEQUENCE, sine
        writer.write(bands as u32, 6);
        writer.write_bool(false); // prediction
        if bands != 0 {
            writer.write(11, 4);
            writer.write(bands as u32, 5); // one long-window section
            writer.write(0, bands as u32); // zero scalefactor deltas
        }
        writer.write(0, 3); // pulse, TNS, gain control
        if bands != 0 {
            for pair in values[..self.lines].as_chunks::<2>().0 {
                encode::spectral_emit(11, pair, writer);
            }
        }
        Ok(())
    }
}
