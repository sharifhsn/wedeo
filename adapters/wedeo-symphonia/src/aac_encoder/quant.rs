//! Budget a common quantizer across an LC element, then spend the remaining
//! bits on finer scalefactors where they reduce the most spectral error.
use super::bands::{SF_BITS, SF_CODES};
use super::high_rate::Window;
use rusty_aac::encode::{self, BitWriter};
use std::sync::OnceLock;

struct Tables {
    scales: [f32; 256],
    inverse: [f32; 256],
    pow43: Vec<f32>,
    prices: [Vec<u8>; 12],
}
impl Tables {
    fn get() -> &'static Self {
        static TABLES: OnceLock<Tables> = OnceLock::new();
        TABLES.get_or_init(|| Self {
            scales: std::array::from_fn(|i| 2f32.powf((100. - i as f32) * 0.1875)),
            inverse: std::array::from_fn(|i| 2f32.powf((i as f32 - 100.) * 0.25)),
            pow43: (0..8192).map(|q| (q as f32).powf(4. / 3.)).collect(),
            prices: std::array::from_fn(|b| {
                if b == 0 {
                    return vec![];
                }
                let (radix, dim, bias) = match b {
                    1 | 2 => (3usize, 4, 1),
                    3 | 4 => (3, 4, 0),
                    5 | 6 => (9, 2, 4),
                    7 | 8 => (8, 2, 0),
                    9 | 10 => (13, 2, 0),
                    _ => (17, 2, 0),
                };
                (0..radix.pow(dim))
                    .map(|mut n| {
                        let mut tuple = [0; 4];
                        for v in tuple[..dim as usize].iter_mut().rev() {
                            *v = (n % radix) as i32 - bias;
                            n /= radix;
                        }
                        encode::spectral_bits(b, &tuple).expect("legal AAC codebook tuple") as u8
                    })
                    .collect()
            }),
        })
    }
    // The AAC books number signed tuples as biased base-3/base-9 digits.
    // Unsigned books add sign bits; the cached magnitude price includes them.
    // Book 11 extends each magnitude >=16 with a variable-length escape.
    fn cost(&self, book: usize, q: &[i32]) -> usize {
        let tab = &self.prices[book];
        match book {
            1 | 2 => q
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&[a, b, c, d]| tab[(40 + 27 * a + 9 * b + 3 * c + d) as usize] as usize)
                .sum(),
            3 | 4 => q
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&[a, b, c, d]| {
                    tab[(27 * a.abs() + 9 * b.abs() + 3 * c.abs() + d.abs()) as usize] as usize
                })
                .sum(),
            5 | 6 => q
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[a, b]| tab[(40 + 9 * a + b) as usize] as usize)
                .sum(),
            7..=10 => {
                let n = if book <= 8 { 8 } else { 13 };
                q.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[a, b]| tab[(n * a.abs() + b.abs()) as usize] as usize)
                    .sum()
            }
            _ => q
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[a, b]| {
                    let (a, b) = (a.unsigned_abs(), b.unsigned_abs());
                    usize::from(tab[(17 * a.min(16) + b.min(16)) as usize])
                        + 2 * (a.max(16).ilog2() + b.max(16).ilog2() - 8) as usize
                })
                .sum(),
        }
    }
}

struct Spectrum<'a> {
    source: &'a [f32],
    power: Vec<f32>,
    floor: Vec<u8>,
}
impl<'a> Spectrum<'a> {
    fn new(source: &'a [f32], bands: &[u16]) -> Self {
        let power: Vec<_> = source
            .iter()
            .map(|v| {
                let root = v.abs().sqrt();
                (root * root.sqrt()).copysign(*v)
            })
            .collect();
        let mut floor: Vec<_> = bands
            .windows(2)
            .map(|b| {
                let peak = power[usize::from(b[0])..usize::from(b[1])]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0f32, f32::max);
                (100. + (peak / 8191.).log2() / 0.1875)
                    .ceil()
                    .clamp(0., 255.) as u8
            })
            .collect();
        // Cap consecutive gain differences to the legal Huffman range of 60.
        let minimum = floor.iter().copied().max().unwrap_or(0).saturating_sub(60);
        for f in &mut floor {
            *f = (*f).max(minimum);
        }
        Self {
            source,
            power,
            floor,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Band {
    gain: u8,
    book: u8,
    bits: usize,
}
struct Channel {
    q: Vec<i32>,
    bands: Vec<Band>,
}
impl Channel {
    fn new(s: &Spectrum<'_>, offsets: &[u16], base: u8, tables: &Tables) -> Self {
        let mut q = vec![0; s.power.len()];
        let bands = offsets
            .windows(2)
            .enumerate()
            .map(|(i, b)| {
                let range = usize::from(b[0])..usize::from(b[1]);
                let gain = base.max(s.floor[i]);
                let scale = tables.scales[usize::from(gain)];
                let values = &mut q[range.clone()];
                let mut peak = 0;
                for (dst, &p) in values.iter_mut().zip(&s.power[range]) {
                    let n = (p.abs() * scale + 0.4054).min(8191.) as i32;
                    peak = peak.max(n);
                    *dst = if p.is_sign_negative() { -n } else { n };
                }
                let choices: &[usize] = match peak {
                    0 => &[],
                    1 => &[1, 2, 3, 4],
                    2 => &[3, 4, 5, 6],
                    3..=4 => &[5, 6, 7, 8],
                    5..=7 => &[7, 8, 9, 10],
                    8..=12 => &[9, 10, 11],
                    _ => &[11],
                };
                let (bits, book) = choices
                    .iter()
                    .map(|&b| (tables.cost(b, values), b))
                    .min()
                    .unwrap_or_default();
                Band {
                    gain,
                    book: book as u8,
                    bits,
                }
            })
            .collect();
        Self { q, bands }
    }
    fn gain(&self) -> u8 {
        self.bands
            .iter()
            .find(|b| b.book != 0)
            .map_or(0, |b| b.gain)
    }
    fn error(&self, band: usize, range: std::ops::Range<usize>, src: &[f32], t: &Tables) -> f64 {
        let scale = t.inverse[usize::from(self.bands[band].gain)];
        self.q[range.clone()]
            .iter()
            .zip(&src[range])
            .map(|(&q, &v)| {
                let magnitude = t.pow43[q.unsigned_abs() as usize] * scale;
                f64::from(v.abs() - magnitude).powi(2)
            })
            .sum()
    }
    fn side(&self, max: usize, short: bool, mut write: impl FnMut(u32, u32)) {
        let width = if short { 3 } else { 5 };
        let escape = (1 << width) - 1;
        let mut i = 0;
        while i < max {
            let book = self.bands[i].book;
            let run = self.bands[i..max]
                .iter()
                .take_while(|b| b.book == book)
                .count();
            write(u32::from(book), 4);
            for _ in 0..run / escape {
                write(escape as u32, width);
            }
            write((run % escape) as u32, width);
            i += run;
        }
        let mut last = self.gain();
        for b in self.bands[..max].iter().filter(|b| b.book != 0) {
            let index = (60 + i16::from(b.gain) - i16::from(last)) as usize;
            write(SF_CODES[index], u32::from(SF_BITS[index]));
            last = b.gain;
        }
    }
}

struct Frame {
    seq: Window,
    channels: Vec<Channel>,
}
impl Frame {
    fn max_sfb(&self) -> usize {
        self.channels
            .iter()
            .filter_map(|c| c.bands.iter().rposition(|b| b.book != 0))
            .max()
            .map_or(0, |i| i + 1)
    }
    fn bits(&self, ms: &[bool]) -> usize {
        let max = self.max_sfb();
        let stereo = self.channels.len() == 2;
        let mut n = 7
            + if self.seq == Window::Short { 15 } else { 11 }
            + 3
            + usize::from(stereo) * 3
            + if stereo && ms[..max].contains(&true) {
                max
            } else {
                0
            };
        for c in &self.channels {
            n += 8 + 3 + c.bands.iter().map(|b| b.bits).sum::<usize>();
            c.side(max, self.seq == Window::Short, |_, len| n += len as usize);
        }
        n
    }
    fn write(&self, offsets: &[u16], ms: &[bool]) -> BitWriter {
        let mut w = BitWriter::new();
        let stereo = self.channels.len() == 2;
        let max = self.max_sfb();
        w.write(if stereo { 0x10 } else { 0 }, 7);
        if stereo {
            w.write_bool(true);
        } else {
            w.write(u32::from(self.channels[0].gain()), 8);
        }
        w.write((self.seq as u32) << 1, 4);
        if self.seq == Window::Short {
            w.write(max as u32, 4);
            w.write(127, 7);
        } else {
            w.write(max as u32, 6);
            w.write_bool(false);
        }
        if stereo {
            let mask = ms[..max].contains(&true);
            w.write(u32::from(mask), 2);
            if mask {
                for &b in &ms[..max] {
                    w.write_bool(b);
                }
            }
        }
        for c in &self.channels {
            if stereo {
                w.write(u32::from(c.gain()), 8);
            }
            c.side(max, self.seq == Window::Short, |v, n| w.write(v, n));
            w.write(0, 3);
            for (i, b) in c.bands[..max]
                .iter()
                .enumerate()
                .filter(|(_, b)| b.book != 0)
            {
                let values = &c.q[usize::from(offsets[i])..usize::from(offsets[i + 1])];
                for q in values.chunks_exact(if b.book < 5 { 4 } else { 2 }) {
                    encode::spectral_emit(usize::from(b.book), q, &mut w);
                }
            }
        }
        w.write(7, 3);
        debug_assert_eq!(w.bit_len(), self.bits(ms));
        w
    }
}

pub(super) fn encode(
    input: &[Vec<f32>],
    offsets: &[u16],
    ms: &[bool],
    budget: usize,
    seq: Window,
    last_gain: &mut u8,
) -> BitWriter {
    let tables = Tables::get();
    let spectra: Vec<_> = input.iter().map(|v| Spectrum::new(v, offsets)).collect();
    let quantize = |gain| Frame {
        seq,
        channels: spectra
            .iter()
            .map(|s| Channel::new(s, offsets, gain, tables))
            .collect(),
    };
    // Bracket the finest affordable gain around the previous frame. Keep
    // the two adjacent candidates for the per-band distortion comparison.
    let mut gain = *last_gain;
    let mut fitting = None;
    let mut over = None;
    let mut step = 1u8;
    loop {
        let frame = quantize(gain);
        if frame.bits(ms) <= budget {
            fitting = Some((gain, frame));
            if gain == 0 {
                break;
            }
        } else {
            over = Some((gain, frame));
        }
        gain = match (&over, &fitting) {
            (Some((lo, _)), Some((hi, _))) if hi - lo <= 1 => break,
            (Some((lo, _)), Some((hi, _))) => lo + (hi - lo) / 2,
            (Some(_), None) => gain.saturating_add(step),
            _ => gain.saturating_sub(step),
        };
        step = step.saturating_mul(2);
    }
    let (gain, mut selected) = fitting.expect("all zero spectrum fits at maximum gain");
    *last_gain = gain;
    let Some((_, fine)) = over.filter(|(g, _)| g.checked_add(1) == Some(gain)) else {
        return selected.write(offsets, ms);
    };
    let mut order = Vec::new();
    for (ch, (a, b)) in selected.channels.iter().zip(&fine.channels).enumerate() {
        for (i, edges) in offsets.windows(2).enumerate() {
            if a.bands[i].gain == b.bands[i].gain {
                continue;
            }
            let range = usize::from(edges[0])..usize::from(edges[1]);
            let reduction = a.error(i, range.clone(), spectra[ch].source, tables)
                - b.error(i, range, spectra[ch].source, tables);
            if reduction > 0. {
                let extra = b.bands[i].bits.saturating_sub(a.bands[i].bits).max(1);
                order.push((reduction / extra as f64, ch, i));
            }
        }
    }
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (_, ch, i) in order {
        let old = std::mem::replace(
            &mut selected.channels[ch].bands[i],
            fine.channels[ch].bands[i],
        );
        if selected.bits(ms) > budget {
            selected.channels[ch].bands[i] = old;
        } else {
            let r = usize::from(offsets[i])..usize::from(offsets[i + 1]);
            selected.channels[ch].q[r.clone()].copy_from_slice(&fine.channels[ch].q[r]);
        }
    }
    selected.write(offsets, ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuple_prices_match_the_spectral_writer() {
        let tables = Tables::get();
        for (book, peak, width) in [
            (1, 1, 4),
            (2, 1, 4),
            (3, 2, 4),
            (4, 2, 4),
            (5, 4, 2),
            (6, 4, 2),
            (7, 7, 2),
            (8, 7, 2),
            (9, 12, 2),
            (10, 12, 2),
            (11, 16, 2),
        ] {
            let radix = 2 * peak + 1i32;
            for mut index in 0..radix.pow(width) {
                let mut tuple = [0; 4];
                for x in &mut tuple[..width as usize] {
                    *x = index % radix - peak;
                    index /= radix;
                }
                let q = &tuple[..width as usize];
                assert_eq!(Some(tables.cost(book, q)), encode::spectral_bits(book, q));
            }
        }
        for magnitude in [16, 17, 31, 32, 63, 64, 128, 4096, 8191] {
            let q = [-magnitude, magnitude];
            assert_eq!(Some(tables.cost(11, &q)), encode::spectral_bits(11, &q));
        }
    }
}
