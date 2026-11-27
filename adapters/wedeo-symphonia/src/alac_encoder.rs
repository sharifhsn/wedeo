//! Apple Lossless packet encoding, following FFmpeg alacenc.c (LGPL-2.1-or-later,
//! copyright 2008 Jaikrishnan Menon). Symphonia independently decodes the result.
use std::collections::VecDeque;
use wedeo_core::*;
use wedeo_syntax::alac::SPEAKER_MASKS;

const BLOCK: usize = 4096;
const COEFS: [i32; 6] = [160, -190, 170, -130, 80, -25];
const ORDER: [&[usize]; 8] = [
    &[0],
    &[0, 1],
    &[2, 0, 1],
    &[2, 0, 1, 3],
    &[2, 0, 1, 3, 4],
    &[2, 0, 1, 4, 5, 3],
    &[2, 0, 1, 4, 5, 6, 3],
    &[2, 6, 7, 0, 1, 4, 5, 3],
];
const ELEMENTS: [&[usize]; 8] = [
    &[1],
    &[2],
    &[1, 2],
    &[1, 2, 1],
    &[1, 2, 2],
    &[1, 2, 2, 1],
    &[1, 2, 2, 1, 1],
    &[1, 2, 2, 2, 1],
];

pub(crate) struct Factory;
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Alac,
            name: "alac",
            long_name: "Apple Lossless",
            media_type: MediaType::Audio,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        ctx: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        self.open_with_compression_level(t, ctx, pass, 2)
    }
    fn options(&self) -> &'static [OptionSchema] {
        &[OptionSchema {
            name: "compression_level",
            kind: OptionKind::Int { min: 0, max: 2 },
            default: "2",
            help: "0 verbatim, 1 fixed initial predictor, 2 estimate the predictor per block",
        }]
    }
    fn open_with_compression_level(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
        level: i32,
    ) -> Result<Box<dyn Encoder>> {
        let level = if level == -1 { 2 } else { level.clamp(0, 2) };
        let a = t
            .params
            .audio()
            .ok_or_else(|| Error::invalid_argument("alac", "expected audio"))?;
        let channels = a.channel_layout.nb_channels as usize;
        let bits = match (a.format, a.bits_per_coded_sample) {
            (SampleFormat::S16, 0 | 16) => 16,
            (SampleFormat::S32, 0 | 24) => 24,
            _ => {
                return Err(Error::unsupported(
                    "alac",
                    "expected packed S16 or left-aligned 24-bit S32 input",
                ));
            }
        };
        if !matches!(pass, PassMode::Single)
            || !(1..=8).contains(&channels)
            || !(1..=i32::MAX as u32).contains(&a.sample_rate)
            || a.channel_layout.wav_channel_mask() != Some(SPEAKER_MASKS[channels - 1])
        {
            return Err(Error::unsupported(
                "alac",
                "unsupported ALAC sample rate or speaker assignments",
            ));
        }
        let mut cookie = vec![0; 24];
        cookie[..4].copy_from_slice(&(BLOCK as u32).to_be_bytes());
        cookie[5..10].copy_from_slice(&[bits as u8, 40, 10, 14, channels as u8]);
        let max = (BLOCK * channels * (bits as usize / 8) + 4) as u32;
        if level == 0 {
            cookie[6..9].fill(0);
        }
        cookie[12..16].copy_from_slice(&max.to_be_bytes());
        cookie[16..20].copy_from_slice(
            &a.sample_rate
                .saturating_mul(channels as u32 * bits)
                .to_be_bytes(),
        );
        cookie[20..24].copy_from_slice(&a.sample_rate.to_be_bytes());
        Ok(Box::new(Stream {
            id: t.id,
            layout: a.channel_layout.clone(),
            rate: a.sample_rate,
            level,
            bits,
            format: a.format,
            cookie,
            samples: Vec::with_capacity(BLOCK * channels),
            start: Timestamp::NONE,
            queue: VecDeque::new(),
            eos: false,
        }))
    }
}

struct Stream {
    id: TrackId,
    layout: ChannelLayout,
    rate: u32,
    level: i32,
    bits: u32,
    format: SampleFormat,
    cookie: Vec<u8>,
    samples: Vec<i32>,
    start: Timestamp,
    queue: VecDeque<Packet>,
    eos: bool,
}

fn scalar(w: &mut BitWriter, value: u32, k: u32, width: u32) {
    let k = k.min(14);
    let divisor = (1 << k) - 1;
    let q = value / divisor;
    // The predictor codes at most 17 significant bits. The unary prefix
    // and its suffix therefore fit in one write, including the escape case.
    if q > 8 {
        w.write_bits((0x1ff << width) | value, 9 + width);
        return;
    }
    let prefix = ((1 << q) - 1) << 1;
    let r = value % divisor;
    let (suffix, length) = if k == 1 {
        (0, 0)
    } else if r == 0 {
        (0, k - 1)
    } else {
        (r + 1, k)
    };
    w.write_bits((prefix << length) | suffix, q + 1 + length);
}

fn rice(w: &mut BitWriter, residuals: &[i32], width: u32) {
    let mut history = 10u32;
    let mut skip = 0;
    let mut i = 0;
    while i < residuals.len() {
        let r = residuals[i];
        i += 1;
        let value = ((r << 1) ^ (r >> 31)) as u32;
        scalar(w, value - skip, ((history >> 9) + 3).ilog2(), width);
        history = if value > 65535 {
            65535
        } else {
            history - ((history * 40) >> 9) + value * 40
        };
        skip = 0;
        if history < 128 && i < residuals.len() {
            let start = i;
            while i < residuals.len() && residuals[i] == 0 {
                i += 1;
            }
            let k = history.leading_zeros() - 24 + ((history + 16) >> 6);
            scalar(w, (i - start) as u32, k, 16);
            skip = 1;
            history = 0;
        }
    }
}

// LPC initialization follows FFmpeg lpc.c/lpc_functions.h, copyright
// 2006 Justin Ruggles (LGPL-2.1-or-later). Use the reference's symmetric
// window and reflection-coefficient order selection on each coded channel.
struct Predictor {
    coefs: [i32; 6],
    order: usize,
    shift: u32,
}

fn predictor(samples: &[i32], level: i32) -> Predictor {
    if level == 1 {
        return Predictor {
            coefs: COEFS,
            order: 6,
            shift: 6,
        };
    }
    let n = samples.len();
    let half = n / 2;
    let c = 2.0 / (n - 1) as f64;
    let mut windowed = vec![0.0; n];
    for i in 0..half {
        let w = c - (i + 1) as f64;
        let weight = 1.0 - w * w;
        windowed[i] = weight * f64::from(samples[i]);
        windowed[n - 1 - i] = weight * f64::from(samples[n - 1 - i]);
    }
    let mut corr = [1.0; 7];
    for (lag, acc) in corr.iter_mut().enumerate() {
        for (&x, &y) in windowed[lag..].iter().zip(&windowed) {
            *acc += x * y;
        }
    }
    let mut lpc = [0.0; 6];
    let mut selected = [0.0; 6];
    let mut order = 4;
    let mut energy = corr[0];
    for i in 0..6 {
        let old = lpc;
        let mut r = -corr[i + 1];
        for (j, &v) in old[..i].iter().enumerate() {
            r -= v * corr[i - j];
        }
        if energy != 0.0 {
            r /= energy;
        }
        energy *= 1.0 - r * r;
        lpc[i] = r;
        for j in 0..i {
            lpc[j] = old[j] + r * old[i - j - 1];
        }
        if i == 3 || (i > 3 && i + 1 < n && r.abs() > 0.10) {
            selected = lpc;
            order = i + 1;
        }
    }
    let peak = selected[..order]
        .iter()
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    let mut shift = 9;
    let mut coefs = [0; 6];
    if peak * 512.0 < 1.0 {
        return Predictor {
            coefs,
            order,
            shift: 1,
        };
    }
    while shift > 0 && peak * f64::from(1 << shift) > 255.0 {
        shift -= 1;
    }
    let scale = if peak > 255.0 {
        255.0 / peak
    } else {
        f64::from(1 << shift)
    };
    let mut error = 0.0;
    for i in 0..order {
        error -= selected[i] * scale;
        coefs[i] = (error as f32).round_ties_even().clamp(-255.0, 255.0) as i32;
        error -= f64::from(coefs[i]);
    }
    Predictor {
        coefs,
        order,
        shift,
    }
}

fn residuals(samples: &[i32], width: u32, pred: &Predictor) -> Vec<i32> {
    let clip = |v: i32| (v << (32 - width)) >> (32 - width);
    let mut out = Vec::with_capacity(samples.len());
    out.push(samples[0]);
    for pair in samples[..=pred.order].windows(2) {
        out.push(clip(pair[1] - pair[0]));
    }
    let mut coefficients = pred.coefs;
    let coefs = &mut coefficients[..pred.order];
    for win in samples.windows(pred.order + 2) {
        let past = win[0];
        let previous = &win[1..=pred.order];
        let sum = previous
            .iter()
            .rev()
            .zip(coefs.iter())
            .fold((1i32 << pred.shift) >> 1, |acc, (&v, &c)| {
                acc.wrapping_add((v - past).wrapping_mul(c))
            });
        let error = clip(win[pred.order + 1] - past - (sum >> pred.shift));
        out.push(error);
        let direction = error.signum();
        let mut remaining = error;
        for (i, (coef, &v)) in coefs.iter_mut().rev().zip(previous).enumerate() {
            if remaining.signum() != direction || remaining == 0 {
                break;
            }
            let diff = past - v;
            let sign = diff.signum() * direction;
            *coef -= sign;
            remaining -= (i as i32 + 1) * ((diff * sign) >> pred.shift);
        }
    }
    out
}

fn decorrelate(left: &mut [i32], right: &mut [i32]) -> (u32, u32) {
    let mut sums = [0i64; 4];
    for (l, r) in left.windows(3).zip(right.windows(3)) {
        let dl = l[2] - 2 * l[1] + l[0];
        let dr = r[2] - 2 * r[1] + r[0];
        for (sum, v) in sums.iter_mut().zip([dl, dr, (dl + dr) >> 1, dl - dr]) {
            *sum += i64::from(v.abs());
        }
    }
    let [l, r, m, s] = sums;
    let mode = [l + r, l + s, r + s, m + s]
        .into_iter()
        .enumerate()
        .min_by_key(|&(_, score)| score)
        .unwrap()
        .0;
    if mode == 0 {
        return (0, 0);
    }
    let shift = [0, 0, 31, 1][mode];
    for (l, r) in left.iter_mut().zip(right) {
        let side = *l - *r;
        *l = *r + (side >> shift);
        *r = side;
    }
    (shift, 1)
}

fn frame(input: &[i32], ch: usize, bits: u32, level: i32) -> Vec<u8> {
    let compressed = level != 0;
    let count = input.len() / ch;
    let shift = if compressed { bits - 16 } else { 0 };
    let mut w = BitWriter::with_capacity(input.len() * bits as usize / 8 + 32);
    let mut map = ORDER[ch - 1];
    let mut tags = [0, 0];
    for &arity in ELEMENTS[ch - 1] {
        let (speakers, rest) = map.split_at(arity);
        map = rest;
        let kind = arity - 1;
        w.write_bits(kind as u32, 3);
        w.write_bits(tags[kind], 4);
        tags[kind] += 1;
        w.write_bits(0, 12);
        w.write_bit(count != BLOCK);
        w.write_bits(shift / 8, 2);
        w.write_bit(!compressed);
        if count != BLOCK {
            w.write_bits(count as u32, 32);
        }
        if !compressed {
            for f in input.chunks_exact(ch) {
                for &i in speakers {
                    w.write_bits(f[i] as u32, bits);
                }
            }
            continue;
        }
        let mut planes: Vec<Vec<i32>> = speakers
            .iter()
            .map(|&i| input[i..].iter().step_by(ch).map(|s| s >> shift).collect())
            .collect();
        let (mix, weight) = if let [left, right] = planes.as_mut_slice() {
            decorrelate(left, right)
        } else {
            (0, 0)
        };
        w.write_bits(mix, 8);
        w.write_bits(weight, 8);
        let predictors: Vec<_> = planes.iter().map(|p| predictor(p, level)).collect();
        for pred in &predictors {
            w.write_bits(pred.shift, 8);
            w.write_bits(4, 3);
            w.write_bits(pred.order as u32, 5);
            for &coef in &pred.coefs[..pred.order] {
                w.write_bits(coef as u32, 16);
            }
        }
        if shift != 0 {
            for f in input.chunks_exact(ch) {
                for &i in speakers {
                    w.write_bits(f[i] as u32, shift);
                }
            }
        }
        let width = bits - shift + kind as u32;
        for (p, pred) in planes.iter().zip(&predictors) {
            rice(&mut w, &residuals(p, width, pred), width);
        }
    }
    w.write_bits(7, 3);
    w.finish()
}
impl Stream {
    fn emit(&mut self) {
        let ch = self.layout.nb_channels as usize;
        let count = self.samples.len() / ch;
        if count == 0 {
            return;
        }
        let max =
            (23 + 32 * usize::from(count < BLOCK) + self.bits as usize * self.samples.len() + 3)
                .div_ceil(8);
        let data = if self.level > 0
            && (count > COEFS.len() || (count == COEFS.len() && self.level == 2))
        {
            let cmp = frame(&self.samples, ch, self.bits, self.level);
            if cmp.len() <= max {
                cmp
            } else {
                frame(&self.samples, ch, self.bits, 0)
            }
        } else {
            frame(&self.samples, ch, self.bits, 0)
        };
        let mut packet = Packet::new(
            Buffer::from_slice(&data),
            self.id,
            Rational::new(1, self.rate as i32),
        );
        packet.dts = self.start;
        packet.pts = self.start;
        packet.duration = count as i64;
        packet.flags |= PacketFlags::KEY;
        self.queue.push_back(packet);
        self.samples.clear();
    }
}
impl Encoder for Stream {
    fn extradata(&self) -> &[u8] {
        &self.cookie
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.queue.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(u) = unit else {
            self.emit();
            self.eos = true;
            return Ok(SendStatus::Accepted);
        };
        let a = u
            .as_audio()
            .ok_or_else(|| Error::invalid_argument("alac", "expected PCM"))?;
        if self.eos
            || a.sample_rate != self.rate
            || a.format != self.format
            || a.channel_layout != self.layout
            || a.planes.len() != 1
        {
            return Err(Error::invalid_data(
                "alac",
                "incompatible PCM block or encoder at EOF",
            ));
        }
        let ch = self.layout.nb_channels as usize;
        let bytes = self.format.bytes_per_sample();
        let stride = ch * bytes;
        let n = (a.nb_samples as usize)
            .checked_mul(stride)
            .ok_or_else(|| Error::invalid_data("alac", "PCM size overflow"))?;
        let mut raw = a.planes[0]
            .data()
            .get(..n)
            .ok_or_else(|| Error::invalid_data("alac", "truncated PCM block"))?;
        let tb = Rational::new(1, self.rate as i32);
        let origin = a.pts.rescale(a.time_base, tb, Rounding::NearInf);
        while !raw.is_empty() {
            if self.samples.is_empty() {
                self.start = origin
                    .checked_add(((n - raw.len()) / stride) as i64)
                    .unwrap_or(Timestamp::NONE);
            }
            let take = raw.len().min((BLOCK * ch - self.samples.len()) * bytes);
            let (part, rest) = raw.split_at(take);
            raw = rest;
            if self.format == SampleFormat::S16 {
                self.samples.extend(
                    part.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| i32::from(i16::from_ne_bytes(*v))),
                );
            } else {
                self.samples.extend(
                    part.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| i32::from_ne_bytes(*v) >> 8),
                );
            }
            if self.samples.len() == BLOCK * ch {
                self.emit();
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
        self.samples.clear();
        self.start = Timestamp::NONE;
        self.eos = false;
    }
}
