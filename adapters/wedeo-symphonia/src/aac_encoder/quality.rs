//! AAC quality-mode masking. The reference points are the 3GPP band model in
//! FFmpeg's aacpsy.c and the log noise-to-mask target in aaccoder_nmr.h.
use super::{bands, high_rate::Window};
use wedeo_core::{Error, Result};

/// The numeric forms used by FFmpeg's av_strtod, including SI prefixes,
/// binary prefixes, byte units and amplitude ratios expressed in dB.
pub(super) fn number(text: &str) -> Option<f64> {
    fn scalar(s: &str) -> Option<f64> {
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok().map(|n| n as f64)
        } else {
            s.parse().ok()
        }
    }
    let text = text.trim_start();
    if let Some(value) = scalar(text) {
        return Some(value);
    }
    if let Some(db) = text.strip_suffix("dB") {
        return scalar(db).map(|v| 10f64.powf(v / 20.));
    }
    let (part, unit) = text.strip_suffix('B').map_or((text, 1.), |s| (s, 8.));
    if let Some(v) = scalar(part) {
        return Some(v * unit);
    }
    let (part, binary) = part.strip_suffix('i').map_or((part, false), |s| (s, true));
    let prefix = part.chars().next_back()?;
    let exponent = match prefix {
        'y' => -24,
        'z' => -21,
        'a' => -18,
        'f' => -15,
        'p' => -12,
        'n' => -9,
        'u' => -6,
        'm' => -3,
        'c' => -2,
        'd' => -1,
        'h' => 2,
        'k' | 'K' => 3,
        'M' => 6,
        'G' => 9,
        'T' => 12,
        'P' => 15,
        'E' => 18,
        'Z' => 21,
        'Y' => 24,
        _ => return None,
    };
    let multiplier = if binary {
        2f64.powf(f64::from(exponent) * 10. / 3.)
    } else {
        10f64.powi(exponent)
    };
    scalar(part.strip_suffix(prefix)?).map(|v| v * unit * multiplier)
}

#[derive(Clone, Copy)]
pub(super) struct Quality {
    pub ratio: f64,
    pub bandwidth_rate: u32,
    psy_rate_factor: f64,
}

impl Quality {
    pub fn average(target: f64) -> Self {
        Self {
            ratio: target.exp2(),
            bandwidth_rate: 0,
            psy_rate_factor: 1.,
        }
    }

    pub fn parse(text: &str) -> Result<Option<Self>> {
        let q = number(text)
            .ok_or_else(|| Error::invalid_argument("aac", format!("invalid AAC quality {text}")))?;
        if q.is_nan() || q < 0.0 {
            return Ok(None);
        }
        // fftools stores FF_QP2LAMBDA*q as an integer. A zero lambda uses
        // the default quality anchor. Bound positive overflow before casting.
        let lambda = 118.0 * q;
        let scale = if (1.0..=f64::from(i32::MAX)).contains(&lambda) {
            lambda.trunc() / 118.0
        } else {
            1.0
        };
        Ok(Some(Self {
            ratio: (-0.75 - 1.2 * scale.log2()).max(-3.8).exp2(),
            bandwidth_rate: (66000.0 * scale.powf(0.29)) as u32,
            psy_rate_factor: if lambda >= 1. && lambda <= f64::from(i32::MAX) {
                lambda.trunc() / 120.0
            } else {
                1.0
            },
        }))
    }
}

struct Spread {
    up: f64,
    down: f64,
    quiet: f64,
    taper: f64,
    min_snr: f64,
}
struct Grid(Vec<Spread>);

fn bark(hz: f64) -> f64 {
    13.3 * (0.00076 * hz).atan() + 3.5 * (hz / 7500.0).powi(2).atan()
}
fn hearing(hz: f64) -> f64 {
    let f = hz.max(1.0) / 1000.0;
    3.64 * f.powf(-0.8) - 6.8 * (-0.6 * (f - 3.4).powi(2)).exp()
        + 6.0 * (-0.15 * (f - 8.7).powi(2)).exp()
        + 0.00076 * f.powi(4)
}

impl Grid {
    fn new(edges: &[u16], rate: u32, size: u32, quality: Quality, bpc: u32, cutoff: u32) -> Self {
        let hz = 0.5 * f64::from(rate) / f64::from(size);
        let mut previous = 0.;
        let centers: Vec<_> = edges[1..]
            .iter()
            .map(|e| {
                let next = bark(f64::from(*e - 1) * hz);
                let center = 0.5 * (next + previous);
                previous = next;
                center
            })
            .collect();
        let pe = 0.024 * 1.18 * f64::from(bpc) * quality.psy_rate_factor * f64::from(size)
            / f64::from(rate)
            / bark(f64::from(cutoff.max(1)));
        Self(
            edges
                .windows(2)
                .enumerate()
                .map(|(i, r)| {
                    let width = centers.get(i + 1).copied().unwrap_or(centers[i]) - centers[i];
                    let ath = (r[0]..r[1])
                        .map(|line| hearing(f64::from(line) * hz))
                        .fold(f64::INFINITY, f64::min)
                        - hearing(3407.068);
                    Spread {
                        up: 10f64.powf(-1.5 * width),
                        down: 10f64.powf(-3.0 * width),
                        quiet: ath.max(1e-8),
                        taper: 10f64
                            .powf(0.008 * ((f64::from(r[0]) * hz - 8000.).max(0.) / 1000.).powi(2)),
                        min_snr: ((pe * width / f64::from(r[1] - r[0])).exp2() - 1.5)
                            .recip()
                            .clamp(0.003162278, 0.794328),
                    }
                })
                .collect(),
        )
    }
}

pub(super) struct Mask {
    pub active: bool,
    pub threshold: f64,
    pub allocation: f64,
}
#[derive(Default)]
struct History {
    quiet: Vec<f64>,
}
pub(super) struct Model {
    pub abr: Option<super::abr::Setting>,
    average_demand: f64,
    quality: Quality,
    long: Grid,
    short: Grid,
    histories: Vec<History>,
    pub last_lambda: Option<f64>,
    was_short: bool,
}

fn entropy(energy: f64, threshold: f64, lines: f64) -> (f64, f64, f64) {
    if energy <= threshold {
        return (0., 0., 0.);
    }
    let log_energy = energy.log2();
    let pe = log_energy - threshold.log2();
    if pe < 3. {
        (
            lines * (pe * 0.55935729 + 1.3219281),
            lines * (log_energy * 0.55935729 + 1.3219281),
            lines * 0.55935729,
        )
    } else {
        (lines * pe, lines * log_energy, lines)
    }
}

impl Grid {
    // Per-window masking followed by perceptual entropy reduction. Use a
    // fixed PE reference in quality mode, then apply the user's NMR target
    // in the coder. This keeps bandwidth separate from distortion.
    fn mask_window(
        &self,
        e: &[f64],
        lines: &[f64],
        history: &mut History,
        reset: bool,
        short: bool,
    ) -> Vec<f64> {
        let n = e.len();
        let g = &self.0[..n];
        let mut th: Vec<_> = e.iter().map(|v| v * 0.001258925).collect();
        for i in 1..n {
            th[i] = th[i].max(th[i - 1] * g[i - 1].up);
        }
        for i in (0..n - 1).rev() {
            th[i] = th[i].max(th[i + 1] * g[i].down);
        }
        let mut protect = vec![false; n];
        for i in 0..n {
            protect[i] = e[i] > (if short { 0.63 } else { 0.5 }) * (th[i] / 0.001258925);
            th[i] = th[i].max(g[i].quiet);
        }
        let previous = std::mem::replace(&mut history.quiet, th.clone());
        if !reset && previous.len() == n {
            for (t, old) in th.iter_mut().zip(previous) {
                *t = (*t).min(2. * old).max(0.01 * *t);
            }
        }
        let pe = |t: &[f64]| {
            (0..n)
                .map(|i| entropy(e[i], t[i], lines[i]))
                .fold((0., 0., 0.), |(a, b, c), (p, k, l)| (a + p, b + k, c + l))
        };
        let (initial, _, _) = pe(&th);
        let desired = (initial * 0.2).min(2560. * 1.18);
        for _ in 0..2 {
            let (current, constant, active) = pe(&th);
            if current <= desired || active <= 0. {
                break;
            }
            let reduction = ((constant - desired) / (4. * active)).exp2()
                - ((constant - current) / (4. * active)).exp2();
            for i in 0..n {
                if e[i] > th[i] {
                    let next = (th[i].sqrt().sqrt() + reduction).powi(4);
                    th[i] = if protect[i] {
                        next.min(th[i].max(e[i] * g[i].min_snr))
                    } else {
                        next
                    };
                }
            }
        }
        let (mut remaining, _, _) = pe(&th);
        if remaining > 1.15 * desired {
            for i in (0..n).rev() {
                if remaining <= desired {
                    break;
                }
                if protect[i] {
                    let (prior, _, active) = entropy(e[i], th[i], lines[i]);
                    th[i] = th[i].max(0.794328 * e[i]);
                    remaining += 1.5 * active - prior;
                }
            }
        }
        for i in 0..n {
            th[i] = th[i].min((e[i] * 0.1).max(g[i].quiet));
        }
        th
    }
}
impl Model {
    pub fn new(
        quality: Quality,
        rate: u32,
        bitrate_per_channel: u32,
        cutoff: u32,
        channels: usize,
    ) -> Self {
        Self {
            quality,
            abr: None,
            average_demand: 0.,
            long: Grid::new(
                bands::long(rate),
                rate,
                1024,
                quality,
                bitrate_per_channel,
                cutoff,
            ),
            short: Grid::new(
                bands::short(rate),
                rate,
                128,
                quality,
                bitrate_per_channel,
                cutoff,
            ),
            histories: (0..channels).map(|_| History::default()).collect(),
            last_lambda: None,
            was_short: false,
        }
    }
    pub fn threshold(
        &mut self,
        channel: usize,
        spectrum: &[f32],
        edges: &[u16],
        window: Window,
    ) -> Vec<Mask> {
        let short = window == Window::Short;
        let grid = if short { &self.short } else { &self.long };
        let windows = if short { 8 } else { 1 };
        let n = edges.len() - 1;
        let mut energy = vec![0.; n];
        let mut limit = vec![0.; n];
        let mut borderline = vec![0.; n];
        let mut e = vec![0.; n];
        let mut lines = vec![0.; n];
        for w in 0..windows {
            for (i, r) in edges.windows(2).enumerate() {
                let count = usize::from(r[1] - r[0]) / windows;
                let start = usize::from(r[0]) + w * count;
                let mut sum = 0.;
                let mut form = 0.;
                for &v in &spectrum[start..start + count] {
                    sum += f64::from(v).powi(2);
                    form += f64::from(v.abs()).sqrt();
                }
                e[i] = sum;
                lines[i] = if sum > 0. {
                    form * (count as f64 / sum).sqrt().sqrt()
                } else {
                    0.
                };
                energy[i] += sum;
            }
            let mut mask = grid.mask_window(
                &e,
                &lines,
                &mut self.histories[channel],
                window == Window::Stop || (short && w == 0 && !self.was_short),
                short,
            );
            if short {
                let (total, signal, active) = (0..n)
                    .filter(|&i| e[i] > mask[i])
                    .fold((0., 0., 0u32), |(t, s, a), i| {
                        (t + mask[i], s + e[i], a + 1)
                    });
                if active > 0 {
                    let mean = total.min(signal * 0.0630957) / f64::from(active);
                    for i in 0..n {
                        if e[i] > mask[i] {
                            // Eight windows share a scalefactor in this encoder.
                            // Keep the signal-relative ceiling after flattening:
                            // a quiet but audible window cannot use the loudest
                            // window's entire noise allowance.
                            mask[i] = mean
                                .min(mask[i] * 1e9)
                                .min((0.1 * e[i]).max(grid.0[i].quiet));
                        }
                    }
                }
            }
            for i in 0..n {
                if e[i] > mask[i] {
                    limit[i] += mask[i];
                } else if e[i] > 0.25 * mask[i] {
                    borderline[i] += mask[i];
                }
            }
        }
        energy
            .into_iter()
            .zip(limit)
            .zip(borderline)
            .zip(&grid.0)
            .map(|(((energy, active), near), c)| {
                let threshold = active + near;
                Mask {
                    active: active > 0.,
                    threshold,
                    allocation: energy.sqrt() * threshold.powf(0.18) * c.taper,
                }
            })
            .collect()
    }
    pub fn target(&self) -> f64 {
        self.abr
            .map_or_else(|| self.quality.ratio.log2(), |setting| setting.target)
    }
    pub fn fill_budget(&mut self, demand: usize, channels: usize) -> usize {
        let Some(setting) = self.abr else {
            return 0;
        };
        if self.average_demand == 0. {
            self.average_demand = demand as f64;
        }
        self.average_demand += 0.01 * (demand as f64 - self.average_demand);
        if setting.deficit == 0. || demand == 0 {
            return 0;
        }
        let shape = (demand as f64 / self.average_demand).clamp(0.6, 1.7);
        (setting.mean_per_channel * channels as f64 * ((1. + setting.deficit) * shape).min(1.5))
            as usize
    }
    pub fn operating_lambda(&mut self, w: Window, lambda: f64, stat: f64, bands: usize) -> f64 {
        let mut result = lambda;
        if w == Window::Short {
            if let Some(last) = self.last_lambda {
                result = result.clamp(last / 4., last * if self.was_short { 1.15 } else { 1.6 });
            }
        } else if bands >= 8 && (stat - self.target()).abs() < 0.5 {
            if let Some(last) = self.last_lambda {
                result = result.clamp(last / 1.6, last * 1.6);
            }
            self.last_lambda = Some(result);
        }
        self.was_short = w == Window::Short;
        result
    }
}
