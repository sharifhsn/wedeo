//! Program-wide NMR average-rate controller. Keep the local quality target
//! nearly stationary and correct it using complete access-unit sizes, as in
//! FFmpeg libavcodec/aaccoder_nmr.h.
use super::quality::Quality;

#[derive(Clone, Copy)]
pub(super) struct Setting {
    pub target: f64,
    pub mean_per_channel: f64,
    pub deficit: f64,
    pub widen_grid: bool,
    pub headroom_per_channel: usize,
}

pub(super) struct Controller {
    mean: f64,
    channels: usize,
    rate: u32,
    moving_bits: f64,
    balance: f64,
    target: f64,
    glide: f64,
    integral: f64,
    hold: u32,
    long_frames: u32,
    since_short: u32,
    boots: u8,
    measuring: bool,
}

impl Controller {
    pub fn new(bitrate: u32, rate: u32, channels: usize) -> Self {
        let mean = (f64::from(bitrate) * 1024.0 / f64::from(rate)).max(1.0);
        let target = (-0.75 - 2.5 * (f64::from(bitrate) / (81500.0 * channels as f64)).log2())
            .clamp(-3.0, 2.5);
        Self {
            mean,
            channels,
            rate,
            moving_bits: mean,
            balance: 0.,
            target,
            glide: 0.,
            integral: 0.,
            hold: 0,
            long_frames: 0,
            since_short: 0,
            boots: 0,
            measuring: true,
        }
    }
    pub fn quality(&self) -> Quality {
        Quality::average(self.target)
    }
    pub fn setting(&self) -> Setting {
        Setting {
            target: self.target,
            // A slow target adjustment must not run up unbounded bit debt
            // after an abrupt scene change. Bank unused bits, including
            // silent intervals, but limit the debt to two seconds of audio.
            headroom_per_channel: ((self.mean + self.balance + self.window())
                .max(64. * self.channels as f64)
                / self.channels as f64) as usize,
            mean_per_channel: self.scheduled_mean() / self.channels as f64,
            widen_grid: self.balance >= self.window(),
            deficit: (1.0 - self.moving_bits / self.scheduled_mean()).max(0.),
        }
    }
    fn scheduled_mean(&self) -> f64 {
        // Spread the accrued balance over six seconds. Bound the correction
        // so a long silent lead-in cannot cause a sudden high-rate burst.
        (self.mean + self.balance * 1024. / (6. * f64::from(self.rate)))
            .clamp(0.8 * self.mean, 1.35 * self.mean)
    }
    fn window(&self) -> f64 {
        self.mean * 2. * f64::from(self.rate) / 1024.
    }
    pub fn observe(&mut self, bits: usize, short: bool) {
        self.moving_bits +=
            (if self.measuring { 0.02 } else { 0.0023 }) * (bits as f64 - self.moving_bits);
        self.hold = self.hold.saturating_add(1);
        self.since_short = if short {
            0
        } else {
            self.since_short.saturating_add(1)
        };
        let window = self.window();
        self.balance = (self.balance + self.mean - bits as f64).max(-window);
        let error = (self.moving_bits / self.scheduled_mean()).log2();
        if self.measuring {
            self.long_frames += u32::from(!short);
            if (self.hold >= 86 && self.long_frames >= self.hold / 2) || self.hold >= 400 {
                self.glide = 1.2 * error / 0.24;
                self.measuring = false;
                self.boots += 1;
                self.hold = 0;
            }
        } else if self.boots < 6 && self.glide == 0.0 && self.hold >= 100 && error.abs() > 0.02 {
            self.measuring = true;
            self.moving_bits = self.mean;
            self.integral = 0.;
            self.hold = 0;
            self.long_frames = 0;
        } else {
            self.integral = (self.integral + 0.003 * error).clamp(-0.6, 0.6);
            if self.integral.abs() >= 0.15
                && self.hold >= 120
                && (self.since_short >= 12 || self.hold >= 360)
            {
                let bound = if self.integral.abs() > 0.45 {
                    0.3
                } else {
                    0.15
                };
                let step = self.integral.clamp(-bound, bound);
                self.glide += step;
                self.integral -= step;
                self.hold = 0;
            }
        }
        let step = self.glide.clamp(-0.012, 0.012);
        self.target = (self.target + step).clamp(-3.0, 2.5);
        self.glide -= step;
        if self.glide.abs() < 1e-4 {
            self.glide = 0.;
        }
    }
}
