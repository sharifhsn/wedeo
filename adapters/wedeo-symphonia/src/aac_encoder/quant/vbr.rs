//! Quality-mode scalefactor trellis and shared element noise-target search.
use super::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;

#[derive(Clone, Copy)]
struct Choice {
    gain: u8,
    bits: f64,
    weighted_error: f64,
    log_nmr: f64,
}

fn curve(
    s: &Spectrum<'_>,
    range: std::ops::Range<usize>,
    gains: impl Iterator<Item = u8>,
    mask: &crate::aac_encoder::quality::Mask,
    tables: &Tables,
) -> Vec<Choice> {
    if !mask.active {
        return Vec::new();
    }
    let source = &s.source[range.clone()];
    let power = &s.power[range];
    let mut values = vec![0; source.len()];
    let mut points = Vec::new();
    for gain in gains {
        let band = quantize_band(power, &mut values, gain, tables);
        if band.book == 0 {
            break;
        }
        let inverse = tables.inverse[usize::from(gain)];
        let error = source
            .iter()
            .zip(&values)
            .map(|(&v, &q)| {
                f64::from(v.abs() - tables.pow43[q.unsigned_abs() as usize] * inverse).powi(2)
            })
            .sum::<f64>();
        points.push(Choice {
            gain,
            bits: band.bits as f64,
            weighted_error: error / mask.allocation.max(1e-9),
            log_nmr: (error / mask.threshold).log2().max(-4.),
        });
    }
    points
}

struct Trellis {
    rows: Vec<Vec<Choice>>,
    back: Vec<Vec<u8>>,
    cost: Vec<f64>,
    next: Vec<f64>,
    near: Vec<usize>,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    simd: Option<fearless_simd::x86::Avx2>,
}
impl Trellis {
    fn new(rows: Vec<Vec<Choice>>) -> Self {
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let back = rows.iter().map(|r| vec![0; r.len()]).collect();
        Self {
            rows,
            back,
            cost: vec![0.; width],
            next: vec![0.; width],
            near: Vec::with_capacity(width),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            simd: fearless_simd::Level::new().as_avx2(),
        }
    }
    fn solve(&mut self, lambda: f64, gains: &mut [u8]) -> (f64, usize) {
        let mut previous: &[Choice] = &[];
        for (i, row) in self.rows.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
            if previous.is_empty() {
                for (dst, p) in self.cost.iter_mut().zip(row) {
                    *dst = p.bits + p.weighted_error / lambda;
                }
            } else {
                let prior = &self.cost[..previous.len()];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if let Some(simd) = self.simd
                    && row.len() >= 4
                    && row[1].gain - row[0].gain == 1
                {
                    avx2::step(
                        simd,
                        row,
                        previous,
                        prior,
                        &mut self.next,
                        &mut self.back[i],
                        lambda,
                    );
                    std::mem::swap(&mut self.cost, &mut self.next);
                    previous = row;
                    continue;
                }
                let best = (0..prior.len())
                    .min_by(|&a, &b| prior[a].total_cmp(&prior[b]))
                    .unwrap();
                // The largest scalefactor code is 19 bits. If the cheapest
                // predecessor is legal, larger gaps in path cost cannot win.
                self.near.clear();
                self.near
                    .extend((0..prior.len()).filter(|&j| prior[j] <= prior[best] + 19.));
                for (k, p) in row.iter().enumerate() {
                    let mut winner = 0;
                    let mut price = f64::INFINITY;
                    let mut visit = |j: usize| {
                        let delta = i16::from(p.gain) - i16::from(previous[j].gain);
                        if delta.abs() <= 60 {
                            let candidate = prior[j] + f64::from(SF_BITS[(60 + delta) as usize]);
                            if candidate < price {
                                price = candidate;
                                winner = j;
                            }
                        }
                    };
                    if p.gain.abs_diff(previous[best].gain) <= 60 {
                        self.near.iter().copied().for_each(visit);
                    } else {
                        (0..previous.len()).for_each(&mut visit);
                    }
                    self.next[k] = price + p.bits + p.weighted_error / lambda;
                    self.back[i][k] = winner as u8;
                }
                std::mem::swap(&mut self.cost, &mut self.next);
            }
            previous = row;
        }
        if previous.is_empty() {
            return (0., 0);
        }
        let mut k = (0..previous.len())
            .min_by(|&a, &b| self.cost[a].total_cmp(&self.cost[b]))
            .unwrap();
        let mut sum = 0.;
        let mut n = 0;
        for (i, row) in self
            .rows
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, r)| !r.is_empty())
        {
            let p = row[k];
            gains[i] = p.gain;
            sum += p.log_nmr;
            n += 1;
            k = usize::from(self.back[i][k]);
        }
        (sum, n)
    }
}

fn evaluate(
    trellises: &mut [Trellis],
    gains: &mut [u8],
    bands: usize,
    lambda: f64,
) -> (f64, usize) {
    let (sum, n) = trellises
        .iter_mut()
        .zip(gains.chunks_exact_mut(bands))
        .map(|(solver, g)| solver.solve(lambda, g))
        .fold((0., 0), |(a, b), (v, n)| (a + v, b + n));
    (if n == 0 { 0. } else { sum / n as f64 }, n)
}

fn search(
    trellises: &mut [Trellis],
    gains: &mut [u8],
    bands: usize,
    target: f64,
    limits: (f64, f64),
    iterations: usize,
) -> (f64, f64, usize) {
    let (mut fine, mut coarse) = limits;
    let mut result = (1., 0., 0);
    for _ in 0..iterations {
        let mid = f64::midpoint(fine, coarse);
        let lambda = mid.exp2();
        let (stat, n) = evaluate(trellises, gains, bands, lambda);
        result = (lambda, stat, n);
        if n == 0 {
            break;
        }
        if stat > target {
            coarse = mid;
        } else {
            fine = mid;
        }
    }
    result
}

/// Solve against the actual reconstructed noise in each active band. The
/// coarse grid locates the operating point; the unit-step pass includes
/// the exact differential scalefactor costs around that solution.
pub(in crate::aac_encoder) fn encode_quality(
    input: &[Vec<f32>],
    offsets: &[u16],
    ms: &[bool],
    cap: usize,
    seq: Window,
    model: &mut crate::aac_encoder::quality::Model,
    last_gain: &mut u8,
) -> BitWriter {
    let tables = Tables::get();
    let bands = offsets.len() - 1;
    let spectra: Vec<_> = input.iter().map(|s| Spectrum::new(s, offsets)).collect();
    let masks: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(ch, s)| model.threshold(ch, s, offsets, seq))
        .collect();
    let make_rows = |centers: Option<&[u8]>| {
        spectra
            .iter()
            .enumerate()
            .map(|(ch, s)| {
                Trellis::new(
                    offsets
                        .windows(2)
                        .enumerate()
                        .map(|(i, r)| {
                            let (lo, hi, step) = if let Some(g) = centers {
                                let center = g[ch * bands + i];
                                if center == 255 {
                                    return Vec::new();
                                }
                                (
                                    center.saturating_sub(7).max(s.floor[i]),
                                    center.saturating_add(7),
                                    1,
                                )
                            } else {
                                (s.floor[i], 255, 8)
                            };
                            curve(
                                s,
                                r[0] as usize..r[1] as usize,
                                (lo..=hi).step_by(step),
                                &masks[ch][i],
                                tables,
                            )
                        })
                        .collect(),
                )
            })
            .collect::<Vec<_>>()
    };
    let mut gains = vec![255; bands * input.len()];
    let mut coarse = make_rows(None);
    let target = model.target();
    let (mut bounds, mut iterations) = ((-30., 30.), 9);
    if let Some(last) = model.last_lambda {
        let center = last.log2();
        let lo = center - 5.;
        let hi = center + 5.;
        if evaluate(&mut coarse, &mut gains, bands, lo.exp2()).0 <= target
            && evaluate(&mut coarse, &mut gains, bands, hi.exp2()).0 >= target
        {
            bounds = (lo, hi);
            iterations = 6;
        }
    }
    let (seed, _, n) = search(&mut coarse, &mut gains, bands, target, bounds, iterations);
    if n > 0 {
        let mut fine = make_rows(Some(&gains));
        let center = seed.log2();
        let (lambda, stat, count) = search(
            &mut fine,
            &mut gains,
            bands,
            target,
            (center - 5., center + 5.),
            8,
        );
        let smoothed = model.operating_lambda(seq, lambda, stat, count);
        if smoothed != lambda {
            let (achieved, _) = evaluate(&mut fine, &mut gains, bands, smoothed);
            // A previous loud frame must not force current transient detail
            // above its mask. Retain the finer point when the slew would do so.
            if smoothed > lambda && achieved > target + 0.5 {
                evaluate(&mut fine, &mut gains, bands, lambda);
            }
        }
    }
    let channels = spectra
        .iter()
        .zip(gains.chunks_exact(bands))
        .map(|(s, g)| Channel::new(s, offsets, |i| g[i], tables))
        .collect();
    let frame = Frame { channels, seq };
    if frame.bits(ms) <= cap {
        frame.write(offsets, ms)
    } else {
        encode(input, offsets, ms, cap, seq, last_gain)
    }
}
