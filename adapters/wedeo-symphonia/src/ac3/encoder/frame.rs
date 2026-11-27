//! AC-3 spectral envelope, bit allocation and syncframe emission.
use crate::ac3::blocks::allocation::run_bit_allocation;
use oxideav_ac3::{
    audblk::{Ac3State, MAX_FBW},
    tables::{BAPTAB, FLOORTAB, MASKTAB, QUANTIZATION_BITS},
};
use oxideav_core::bits::BitWriter;
use wedeo_core::{Error, Result};
use wedeo_syntax::ac3::Config;
// Bandwidth selection table from FFmpeg libavcodec/ac3enc.c, LGPL-2.1-or-later.
// Copyright (c) 2000 Fabrice Bellard, (c) 2006–2010 Justin Ruggles and Prakash Punnoor.
// Indexed by full-band channel count, sample-rate code and bitrate code.
const BANDWIDTH: [[[u8; 19]; 3]; 5] = [
    [
        [
            0, 0, 0, 12, 16, 32, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48,
        ],
        [
            0, 0, 0, 16, 20, 36, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56, 56,
        ],
        [
            0, 0, 0, 32, 40, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60,
        ],
    ],
    [
        [
            0, 0, 0, 0, 0, 0, 0, 20, 24, 32, 48, 48, 48, 48, 48, 48, 48, 48, 48,
        ],
        [
            0, 0, 0, 0, 0, 0, 4, 24, 28, 36, 56, 56, 56, 56, 56, 56, 56, 56, 56,
        ],
        [
            0, 0, 0, 0, 0, 0, 20, 44, 52, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60,
        ],
    ],
    [
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 24, 32, 40, 48, 48, 48, 48, 48, 48,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 4, 20, 28, 36, 44, 56, 56, 56, 56, 56, 56,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 20, 40, 48, 60, 60, 60, 60, 60, 60, 60, 60,
        ],
    ],
    [
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 24, 32, 48, 48, 48, 48, 48, 48,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 28, 36, 56, 56, 56, 56, 56, 56,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 48, 60, 60, 60, 60, 60, 60, 60,
        ],
    ],
    [
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 20, 32, 40, 48, 48, 48, 48,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 24, 36, 44, 56, 56, 56, 56,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 28, 44, 60, 60, 60, 60, 60, 60,
        ],
    ],
];

const BLOCKS: usize = 6;
const BINS: usize = 256;

#[derive(Clone)]
struct Envelope {
    end: usize,
    stride: usize, // zero means reuse the preceding transmitted envelope
    exp: [u8; BINS],
    psd: [i16; BINS],
    mask: [i16; 50],
    codes: Vec<u8>,
}
impl Default for Envelope {
    fn default() -> Self {
        Self {
            end: 0,
            stride: 0,
            exp: [24; BINS],
            psd: [0; BINS],
            mask: [0; 50],
            codes: Vec::new(),
        }
    }
}
pub(super) struct FrameEncoder {
    cfg: Config,
    enhanced: bool,
    blocks: usize,
    pub(super) spectra: Vec<[[f32; BINS]; BLOCKS]>,
    bands: Vec<Vec<Envelope>>,
    state: Box<Ac3State>,
    rematrix: [[bool; 4]; BLOCKS],
}
impl FrameEncoder {
    pub(super) fn new(cfg: Config, enhanced: bool, blocks: usize) -> Self {
        let channels = cfg.layout().nb_channels as usize;
        let mut state = Box::<Ac3State>::default();
        state.sdcycod = 2;
        state.fdcycod = 1;
        state.sgaincod = 1;
        state.dbpbcod = if enhanced { 2 } else { 3 };
        state.floorcod = 7;
        Self {
            cfg,
            enhanced,
            blocks,
            rematrix: [[false; 4]; BLOCKS],
            spectra: vec![[[0.; BINS]; BLOCKS]; channels],
            bands: vec![vec![Envelope::default(); blocks]; channels],
            state,
        }
    }
    fn fbw(&self) -> usize {
        self.bands.len() - usize::from(self.cfg.lfe)
    }
    fn stereo_rematrix(&mut self, end: usize) {
        if self.cfg.mode != 2 {
            return;
        }
        let [left, right, ..] = self.spectra.as_mut_slice() else {
            unreachable!()
        };
        for blk in 0..self.blocks {
            for (band, range) in [(13, 25), (25, 37), (37, 61), (61, 253)]
                .into_iter()
                .enumerate()
            {
                let (start, stop) = range;
                let mut energy = [0f64; 4];
                let l = &mut left[blk][start..stop.min(end)];
                let r = &mut right[blk][start..stop.min(end)];
                for (&a, &b) in l.iter().zip(r.iter()) {
                    for (e, x) in energy.iter_mut().zip([a, b, a + b, a - b]) {
                        *e += f64::from(x) * f64::from(x);
                    }
                }
                let use_mid_side = energy[2].min(energy[3]) < energy[0].min(energy[1]);
                self.rematrix[blk][band] = use_mid_side;
                if use_mid_side {
                    for (a, b) in l.iter_mut().zip(r.iter_mut()) {
                        (*a, *b) = (0.5 * (*a + *b), 0.5 * (*a - *b));
                    }
                }
            }
        }
    }
    fn prepare(&mut self, width: u8, stationary: bool) {
        let fbw = self.fbw();
        for (ch, row) in self.bands.iter_mut().enumerate() {
            let lfe = ch == fbw;
            let end = if lfe { 7 } else { 73 + 3 * usize::from(width) };
            for (blk, band) in row.iter_mut().enumerate() {
                band.end = end;
                band.stride = 0;
                band.codes.clear();
                for (i, e) in band.exp.iter_mut().enumerate() {
                    let x = self.spectra[ch][blk][i].abs();
                    *e = if i >= end || x <= 0.0 {
                        24
                    } else {
                        ((126 - (x.to_bits() >> 23) as i32).clamp(0, 24)) as u8
                    };
                }
            }
            let mut anchors = vec![0];
            if !lfe && !stationary {
                for blk in 1..self.blocks {
                    let diff: u32 = (0..end)
                        .map(|k| u32::from(row[blk].exp[k].abs_diff(row[blk - 1].exp[k])))
                        .sum();
                    if diff > 500 {
                        anchors.push(blk);
                    }
                }
            }
            anchors.push(self.blocks);
            for range in anchors.windows(2) {
                let (start, stop) = (range[0], range[1]);
                // FFmpeg exp_strategy_reuse_tab (ac3enc.c). Shorter Annex E
                // frames have room for finer exponents even without reuse.
                let stride = if lfe {
                    1
                } else {
                    match (self.blocks, stop - start) {
                        (6, 1) => 4,
                        (6, 2 | 3) | (3, 1 | 2) => 2,
                        _ => 1,
                    }
                };
                let mut exp = row[start].exp;
                for other in &row[start + 1..stop] {
                    for (e, v) in exp[..end].iter_mut().zip(&other.exp) {
                        *e = (*e).min(*v);
                    }
                }
                let groups = (end + 3 * stride - 4) / (3 * stride);
                let mut shared = vec![24u8; 1 + 3 * groups];
                shared[0] = exp[0].min(15);
                for (i, e) in shared[1..].iter_mut().enumerate() {
                    let a = 1 + i * stride;
                    if a < end {
                        *e = *exp[a..(a + stride).min(end)].iter().min().unwrap();
                    }
                }
                for k in 1..shared.len() {
                    shared[k] = shared[k].min(shared[k - 1] + 2);
                }
                for k in (0..shared.len() - 1).rev() {
                    shared[k] = shared[k].min(shared[k + 1] + 2);
                }
                exp[0] = shared[0];
                for k in 1..end {
                    exp[k] = shared[1 + (k - 1) / stride];
                }
                let mut codes = vec![shared[0]];
                let mut prev = shared[0];
                for triplet in shared[1..].as_chunks::<3>().0 {
                    let mut word = 0;
                    for &v in triplet {
                        word = word * 5 + (i16::from(v) - i16::from(prev) + 2) as u8;
                        prev = v;
                    }
                    codes.push(word);
                }
                let slot = if lfe { MAX_FBW + 1 } else { ch };
                self.state.channels[slot].exp = exp;
                run_bit_allocation(
                    &mut self.state,
                    slot,
                    0,
                    end,
                    self.cfg.rate_code(),
                    0,
                    0,
                    4,
                    false,
                );
                for band in &mut row[start..stop] {
                    band.exp = exp;
                    band.psd = self.state.channels[slot].psd;
                    band.mask = self.state.channels[slot].mask;
                }
                row[start].stride = stride;
                row[start].codes = codes;
            }
        }
    }
    fn enhanced_header(&self, b: &mut BitWriter, size: usize, snr: u16, number: i64) {
        b.write_u32(0x0b77, 16);
        b.write_u32(0, 5); // independent program zero
        b.write_u32((size / 2 - 1) as u32, 11);
        b.write_u32(self.cfg.rate_code().into(), 2);
        b.write_u32(
            match self.blocks {
                1 => 0,
                2 => 1,
                3 => 2,
                _ => 3,
            },
            2,
        );
        b.write_u32(self.cfg.mode.into(), 3);
        b.write_bit(self.cfg.lfe);
        b.write_u32(16, 5);
        b.write_u32(31, 5);
        b.write_u32(0, 3); // compression, mixing and informational metadata
        if self.blocks != 6 {
            b.write_bit(number % 6 == 0);
        }
        b.write_bit(false); // additional BSI
        if self.blocks == 6 {
            b.write_bit(true);
            b.write_bit(false);
        } // explicit exponents, no AHT
        b.write_u32(0, 10); // common frame SNR; implicit allocation, fast gain and dither
        if self.cfg.mode > 1 {
            b.write_u32(0, self.blocks as u32);
        }
        for blk in 0..self.blocks {
            for row in &self.bands[..self.fbw()] {
                b.write_u32(strategy(row[blk].stride), 2);
            }
        }
        if self.cfg.lfe {
            for band in &self.bands[self.fbw()] {
                b.write_bit(band.stride != 0);
            }
        }
        if self.blocks == 6 {
            b.write_u32(0, 5 * self.fbw() as u32);
        } else {
            b.write_bit(false);
        }
        b.write_u32(u32::from(snr), 10);
        if self.blocks > 1 {
            b.write_bit(false);
        }
    }
    fn header(&self, b: &mut BitWriter, large: bool, size: usize, snr: u16, number: i64) {
        if self.enhanced {
            self.enhanced_header(b, size, snr, number);
            return;
        }
        b.write_u32(0x0b77, 16);
        b.write_u32(0, 16);
        b.write_u32(u32::from(self.cfg.rate_code()), 2);
        b.write_u32(u32::from(self.cfg.bitrate_code()) * 2 + u32::from(large), 6);
        b.write_u32(8, 5);
        b.write_u32(0, 3);
        b.write_u32(self.cfg.mode.into(), 3);
        if self.cfg.mode & 1 != 0 && self.cfg.mode != 1 {
            b.write_u32(1, 2);
        }
        if self.cfg.mode & 4 != 0 {
            b.write_u32(1, 2);
        }
        if self.cfg.mode == 2 {
            b.write_u32(0, 2);
        }
        b.write_bit(self.cfg.lfe);
        b.write_u32(31, 5);
        // No compression word, language, production metadata or time code; original bitstream.
        b.write_u32(0b00001000, 8);
    }
    fn block_header(&self, b: &mut BitWriter, blk: usize, width: u8, snr: u16) {
        let nf = self.fbw();
        if self.enhanced {
            b.write_u32(0, 2);
        }
        // dynamic range and spectral extension
        else {
            b.write_u32(0, nf as u32);
            b.write_u32((1 << nf) - 1, nf as u32);
            b.write_bit(false);
            b.write_bit(blk == 0);
            if blk == 0 {
                b.write_bit(false);
            }
        }
        if self.cfg.mode == 2 {
            let changed = blk == 0 || self.rematrix[blk] != self.rematrix[blk - 1];
            if !self.enhanced || blk > 0 {
                b.write_bit(changed);
            }
            if changed {
                for v in self.rematrix[blk] {
                    b.write_bit(v);
                }
            }
        }
        if !self.enhanced {
            for (ch, row) in self.bands.iter().enumerate() {
                if ch == nf {
                    b.write_bit(row[blk].stride != 0);
                } else {
                    b.write_u32(strategy(row[blk].stride), 2);
                }
            }
        }
        for row in &self.bands[..nf] {
            if row[blk].stride != 0 {
                b.write_u32(width.into(), 6);
            }
        }
        for (ch, row) in self.bands.iter().enumerate() {
            let codes = &row[blk].codes;
            if let Some((&first, rest)) = codes.split_first() {
                b.write_u32(first.into(), 4);
                for &d in rest {
                    b.write_u32(d.into(), 7);
                }
                if ch < nf {
                    b.write_u32(0, 2);
                }
            }
        }
        if self.enhanced {
            b.write_bit(false);
            return;
        } // no converter SNR override
        b.write_bit(blk == 0);
        if blk == 0 {
            b.write_u32(2, 2);
            b.write_u32(1, 2);
            b.write_u32(1, 2);
            b.write_u32(3, 2);
            b.write_u32(7, 3);
        }
        b.write_bit(blk == 0);
        if blk == 0 {
            b.write_u32(u32::from(snr >> 4), 6);
            for _ in &self.bands {
                b.write_u32(u32::from(snr & 15), 4);
                b.write_u32(4, 3);
            }
        }
        b.write_bit(false);
        b.write_bit(false);
    }
    fn bits(&self, snr: u16) -> usize {
        let mut by_block = [[0usize; 16]; BLOCKS];
        for row in &self.bands {
            let mut histogram = [0usize; 16];
            for (envelope, counts) in row.iter().zip(&mut by_block) {
                // A reused envelope has identical masks and allocations.
                // Grouped mantissas still start afresh for each audio block.
                if envelope.stride != 0 {
                    histogram.fill(0);
                    for bin in 0..envelope.end {
                        histogram[envelope.bap(bin, snr) as usize] += 1;
                    }
                }
                for (dst, src) in counts.iter_mut().zip(histogram) {
                    *dst += src;
                }
            }
        }
        let mut total = 0;
        for counts in by_block {
            total +=
                counts[1].div_ceil(3) * 5 + counts[2].div_ceil(3) * 7 + counts[4].div_ceil(2) * 7;
            total += counts[3] * 3;
            for i in 5..16 {
                total += counts[i] * usize::from(QUANTIZATION_BITS[i]);
            }
        }
        total
    }
    pub(super) fn encode(&mut self, size: usize, large: bool, number: i64) -> Result<Vec<u8>> {
        let mut width = BANDWIDTH[self.fbw() - 1][self.cfg.rate_code() as usize]
            [self.cfg.bitrate_code() as usize];
        self.stereo_rematrix(73 + 3 * usize::from(width));
        let mut stationary = false;
        let budget = loop {
            self.prepare(width, stationary);
            let mut side = BitWriter::new();
            self.header(&mut side, large, size, 0, number);
            for blk in 0..self.blocks {
                self.block_header(&mut side, blk, width, 0);
            }
            if let Some(free) = (size * 8).checked_sub(side.bit_position() as usize + 18)
                && self.bits(0) <= free
            {
                break free;
            }
            if !stationary {
                stationary = true;
            } else if width > 0 {
                width = width.saturating_sub(8);
            } else {
                return Err(Error::unsupported(
                    "ac3",
                    "bit rate cannot carry this layout",
                ));
            }
        };
        let mut snr = 0;
        for n in (0..10).rev() {
            let trial = snr | (1 << n);
            if self.bits(trial) <= budget {
                snr = trial;
            }
        }
        let mut b = BitWriter::new();
        self.header(&mut b, large, size, snr, number);
        for blk in 0..self.blocks {
            self.block_header(&mut b, blk, width, snr);
            let mut words = Vec::new();
            let mut groups = [(0usize, 0u32); 3];
            for (ch, row) in self.bands.iter().enumerate() {
                let e = &row[blk];
                for k in 0..e.end {
                    let bap = e.bap(k, snr);
                    if bap == 0 {
                        continue;
                    }
                    let x = self.spectra[ch][blk][k] * (1u32 << e.exp[k]) as f32;
                    let (code, bits) = quantize(x, bap);
                    let group: Option<(usize, u32, u32)> = match bap {
                        1 => Some((0, 3, 3)),
                        2 => Some((1, 5, 3)),
                        4 => Some((2, 11, 2)),
                        _ => None,
                    };
                    if let Some((slot, base, len)) = group {
                        let (ref mut index, ref mut used) = groups[slot];
                        if *used == 0 {
                            *index = words.len();
                            words.push((0u32, bits));
                        }
                        words[*index].0 += code * base.pow(len - 1 - *used);
                        *used = (*used + 1) % len;
                    } else {
                        words.push((code, bits));
                    }
                }
            }
            for (code, bits) in words {
                b.write_u32(code, bits);
            }
        }
        if b.bit_position() + 18 > (size * 8) as u64 {
            return Err(Error::internal("ac3", "mantissa budget exceeded"));
        }
        let mut bytes = b.into_bytes();
        bytes.resize(size, 0);
        write_checksums(&mut bytes, self.enhanced);
        Ok(bytes)
    }
}
impl Envelope {
    fn bap(&self, idx: usize, snr: u16) -> u8 {
        if snr == 0 {
            return 0;
        }
        let floor = FLOORTAB[7];
        let offset = (i32::from(snr) - 240) * 4;
        let m = ((i32::from(self.mask[MASKTAB[idx] as usize]) - offset - floor).max(0) & 0x1fe0)
            + floor;
        BAPTAB[((i32::from(self.psd[idx]) - m) >> 5).clamp(0, 63) as usize]
    }
}
fn quantize(x: f32, bap: u8) -> (u32, u32) {
    let bits = u32::from(QUANTIZATION_BITS[bap as usize]);
    if bap <= 5 {
        let levels = [0, 3, 5, 7, 11, 15][bap as usize];
        let q = ((x * levels as f32 + (levels - 1) as f32) * 0.5)
            .round()
            .clamp(0., (levels - 1) as f32);
        (q as u32, bits)
    } else {
        let half = 1i32 << (bits - 1);
        let q = (x * half as f32)
            .round()
            .clamp(-half as f32, (half - 1) as f32) as i32;
        (q as u32 & ((1 << bits) - 1), bits)
    }
}
// The first CRC-16/ANSI region stores its checksum before the data,
// so its residue is calculated in reverse.
const fn crc_tables() -> ([u16; 256], [u16; 256]) {
    let mut forward = [0u16; 256];
    let mut backward = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut f = (i as u16) << 8;
        let mut r = i as u16;
        let mut bit = 0;
        while bit < 8 {
            f = (f << 1) ^ if f & 0x8000 != 0 { 0x8005 } else { 0 };
            let low = r & 1;
            r = ((r ^ if low != 0 { 0x8005 } else { 0 }) >> 1) | (low << 15);
            bit += 1;
        }
        forward[i] = f;
        backward[i] = r;
        i += 1;
    }
    (forward, backward)
}
fn write_checksums(frame: &mut [u8], enhanced: bool) {
    const TABLES: ([u16; 256], [u16; 256]) = crc_tables();
    let mut crc = 0u16;
    let middle = if enhanced {
        2
    } else {
        let middle = oxideav_ac3::crc::crc1_boundary_bytes(frame.len()).unwrap();
        for &byte in frame[2..middle].iter().rev() {
            crc = (crc >> 8) ^ TABLES.1[(crc & 255) as usize] ^ (u16::from(byte) << 8);
        }
        frame[2..4].copy_from_slice(&crc.to_be_bytes());
        crc = 0;
        middle
    };
    let end = frame.len() - 2;
    for &byte in &frame[middle..end] {
        crc = (crc << 8) ^ TABLES.0[((crc >> 8) as u8 ^ byte) as usize];
    }
    if crc == 0x0b77 {
        frame[end - 1] ^= 1;
        crc ^= 0x8005;
    }
    frame[end..].copy_from_slice(&crc.to_be_bytes());
}

fn strategy(stride: usize) -> u32 {
    match stride {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 3,
    }
}
