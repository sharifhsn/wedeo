//! Floating-point SILK synthesis selected by Wedeo's FFmpeg interface.
use super::decoder_structs::{SilkDecoderControl, SilkDecoderState};

// Retain the longest pitch lag, the two extra LTP taps and LPC history.
const HISTORY: usize = 322;
const MAX_FRAME: usize = 320;
#[derive(Clone)]
pub(crate) struct Channel {
    clipped: [f32; HISTORY + MAX_FRAME],
    predictor: [f32; HISTORY + MAX_FRAME],
    previous: usize,
    log_gain: i8,
}

impl Channel {
    pub(crate) fn new() -> Self {
        Self {
            clipped: [0.; HISTORY + MAX_FRAME],
            predictor: [0.; HISTORY + MAX_FRAME],
            previous: 0,
            log_gain: 0,
        }
    }

    pub(crate) fn render(
        &mut self,
        s: &SilkDecoderState,
        ctrl: &SilkDecoderControl,
        conditional: bool,
    ) {
        match s.lpc_order {
            10 => self.render_order::<10>(s, ctrl, conditional),
            16 => self.render_order::<16>(s, ctrl, conditional),
            _ => unreachable!("validated SILK LPC order"),
        }
    }

    fn render_order<const ORDER: usize>(
        &mut self,
        s: &SilkDecoderState,
        ctrl: &SilkDecoderControl,
        conditional: bool,
    ) {
        let n = s.frame_length as usize;
        let step = s.subfr_length as usize;

        self.clipped
            .copy_within(self.previous..self.previous + HISTORY, 0);
        self.predictor
            .copy_within(self.previous..self.previous + HISTORY, 0);
        self.previous = n;
        let mut residual = [0.; HISTORY + MAX_FRAME];
        for (v, &exc) in residual[HISTORY..HISTORY + n]
            .iter_mut()
            .zip(&s.exc_q14[..n])
        {
            *v = exc as f32 / 536870912.;
        }
        let mut gains = [0; 4];
        super::gain_quant::silk_gains_dequant(
            &mut gains,
            &s.indices.gains_indices,
            &mut self.log_gain,
            i32::from(conditional),
            s.nb_subfr as usize,
        );
        let voiced = s.indices.signal_type == 2;
        for sf in 0..s.nb_subfr as usize {
            let gain = gains[sf] as f32 / 65536.;
            let lpc = ctrl.pred_coef_q12[sf / 2].map(|v| f32::from(v) / 4096.);
            let start = HISTORY + sf * step;
            if voiced {
                let lag = ctrl.pitch_l[sf] as usize;
                let first_half = sf < 2 || s.indices.nlsf_interp_coef_q2 == 4;
                let anchor = if first_half {
                    HISTORY
                } else {
                    HISTORY + 2 * step
                };
                let scale = if !first_half {
                    1.
                } else if s.n_frames_decoded == 0 {
                    ctrl.ltp_scale_q14 as f32 / 16384.
                } else {
                    15565. / 16384.
                };
                for j in start - lag - 2..anchor {
                    let mut high = self.clipped[j];
                    let tail = &self.clipped[j - ORDER..j];
                    for k in 0..ORDER {
                        high -= lpc[k] * tail[ORDER - 1 - k];
                    }
                    residual[j] = high.clamp(-1., 1.) * scale / gain;
                }
                if anchor < start {
                    let ratio = (gains[sf - 1] as f32 / 65536.) / gain;
                    for v in &mut residual[anchor..start] {
                        *v *= ratio;
                    }
                }
                let taps = &ctrl.ltp_coef_q14[5 * sf..5 * sf + 5];
                for j in start..start + step {
                    let mut v = residual[j];
                    for (k, &a) in taps.iter().enumerate() {
                        v += (f32::from(a) / 16384.) * residual[j + 2 - lag - k];
                    }
                    residual[j] = v;
                }
            }
            for j in start..start + step {
                let mut v = residual[j] * gain;
                let tail = &self.predictor[j - ORDER..j];
                for k in 0..ORDER {
                    v += lpc[k] * tail[ORDER - 1 - k];
                }
                self.predictor[j] = v;
                self.clipped[j] = v.clamp(-1., 1.);
            }
        }
    }
    fn sample(&self, i: usize) -> f32 {
        self.clipped[HISTORY - 2 + i]
    }
}

#[derive(Default)]
pub(crate) struct Mix {
    previous_weights: [f32; 2],
    pub(crate) pcm: Vec<f32>,
}
impl Mix {
    pub(crate) fn append(
        &mut self,
        states: &[SilkDecoderState],
        coded: usize,
        channels: usize,
        n: usize,
        has_side: bool,
        weights: [i32; 2],
    ) {
        let Some(mid) = states[0].reference.as_ref() else {
            return;
        };
        let start = self.pcm.len();
        self.pcm.resize(start + n * channels, 0.);
        let dest = &mut self.pcm[start..];
        if coded == 1 || channels == 1 {
            let samples = &mid.clipped[HISTORY - 2..HISTORY - 2 + n];
            if channels == 1 {
                dest.copy_from_slice(samples);
            } else {
                for (pair, &x) in dest.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                    *pair = [x, x];
                }
            }
            return;
        }
        let side = states[1].reference.as_ref().filter(|_| has_side);
        let target = weights.map(|v| v as f32 / 8192.);
        let interp = 8 * states[0].fs_khz as usize;
        for (i, pair) in dest.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let w = if i < interp {
                std::array::from_fn(|k| {
                    self.previous_weights[k]
                        + i as f32 * (target[k] - self.previous_weights[k]) / interp as f32
                })
            } else {
                target
            };
            let m = mid.sample(i + 1);
            let s = side.map_or(0., |ch| ch.sample(i + 1));
            let smoothed = 0.25 * (mid.sample(i) + 2. * m + mid.sample(i + 2));
            *pair = [
                ((1. + w[1]) * m + s + w[0] * smoothed).clamp(-1., 1.),
                ((1. - w[1]) * m - s - w[0] * smoothed).clamp(-1., 1.),
            ];
        }
        self.previous_weights = target;
    }
}
