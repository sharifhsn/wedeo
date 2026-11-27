//! Faithful pure-Rust port of FFmpeg `n9.1` `libswresample/resample.c`
//! and `libavutil/mathematics.c` (`av_bessel_i0`).
//!
//! Implements a Kaiser-windowed sinc polyphase filter bank with:
//! - Exact rational phase stepping (`src_incr`, `dst_incr`, `index`, `frac`)
//! - Symmetric boundary reflection (`invert_initial_buffer`) and trailing `flush()`
//! - Delay tracking (`delay_samples`) and output upper-bound calculation
//! - Dynamic fractional ratio / compensation support for VFR clock drift

use std::f64::consts::PI;

use wedeo_core::{Error, Result, reduce, rescale};

use crate::ops::SwrPolyphaseConfig;

#[inline]
fn eval_poly(coeff: &[f64], x: f64) -> f64 {
    let mut sum = coeff[coeff.len() - 1];
    for &c in coeff[..coeff.len() - 1].iter().rev() {
        sum = sum * x + c;
    }
    sum
}

/// 0th-order modified Bessel function of the first kind (`libavutil/mathematics.c`: `av_bessel_i0`).
#[allow(clippy::excessive_precision)]
pub fn bessel_i0(x: f64) -> f64 {
    const P1: [f64; 15] = [
        -2.233_558_263_947_437_5e+15,
        -550503696730184.25,
        -3.294_008_762_740_775e+13,
        -8.492_510_124_711_416e+11,
        -1.191_274_610_498_523_7e+10,
        -1.031_306_670_873_798_1e+08,
        -595456.2601984789,
        -2.412_519_587_604_189_7e+03,
        -7.093_534_744_921_055e+00,
        -1.545_397_779_178_685_1e-02,
        -2.517_264_467_068_897_5e-05,
        -3.051_722_645_045_106_7e-08,
        -2.684_344_857_346_848_3e-11,
        -1.598_222_667_565_318_5e-14,
        -5.248_786_662_794_57e-18,
    ];
    const Q1: [f64; 6] = [
        -2.233_558_263_947_437_5e+15,
        7.885_869_256_675_100_3e+12,
        -12207067397.808979,
        1.037_708_105_806_216_6e+07,
        -4852.7560179962775,
        1.0,
    ];
    const P2: [f64; 7] = [
        -2.221_026_223_330_657_3e-04,
        1.306_739_203_810_692_4e-02,
        -4.470_080_572_117_445_4e-01,
        5.567_451_837_124_076e+00,
        -2.351_794_567_923_948e+01,
        3.161_132_281_870_113e+01,
        -9.609_002_196_865_618e+00,
    ];
    const Q2: [f64; 8] = [
        -5.519_433_023_100_548e-04,
        3.254_769_759_481_961_5e-02,
        -1.115_175_918_874_131_3e+00,
        13.982595353892851,
        -6.022_800_206_674_334e+01,
        8.553_956_325_801_293e+01,
        -3.144_669_027_513_549e+01,
        1.0,
    ];

    if x == 0.0 {
        return 1.0;
    }
    let ax = x.abs();
    if ax <= 15.0 {
        let y = ax * ax;
        eval_poly(&P1, y) / eval_poly(&Q1, y)
    } else {
        let y = 1.0 / ax - 1.0 / 15.0;
        let r = eval_poly(&P2, y) / eval_poly(&Q2, y);
        let factor = ax.exp() / ax.sqrt();
        factor * r
    }
}

/// Build a normalized Kaiser-windowed sinc polyphase filter bank (`resample.c`: `build_filter`).
fn build_filter_bank_f64(
    factor: f64,
    tap_count: usize,
    filter_alloc: usize,
    phase_count: usize,
    kaiser_beta: f64,
) -> Vec<f64> {
    let mut bank = vec![0.0_f64; (phase_count + 1) * filter_alloc];
    let ph_nb = if !phase_count.is_multiple_of(2) {
        phase_count
    } else {
        phase_count / 2 + 1
    };
    let center = ((tap_count - 1) / 2) as isize;
    let effective_factor = factor.min(1.0);
    let mut tab = vec![0.0_f64; tap_count];
    let mut sin_lut = vec![0.0_f64; ph_nb];

    if effective_factor == 1.0 {
        let sign = if (center & 1) != 0 { 1.0 } else { -1.0 };
        for (ph, slot) in sin_lut.iter_mut().enumerate() {
            *slot = (PI * ph as f64 / phase_count as f64).sin() * sign;
        }
    }

    let mut norm = 0.0_f64;
    for (ph, &lut_val) in sin_lut.iter().enumerate() {
        let mut s = lut_val;
        for (i, tab_slot) in tab.iter_mut().enumerate() {
            let x = PI
                * ((i as isize - center) as f64 - ph as f64 / phase_count as f64)
                * effective_factor;
            let sinc = if x == 0.0 {
                1.0
            } else if effective_factor == 1.0 {
                s / x
            } else {
                x.sin() / x
            };
            let w = 2.0 * x / (effective_factor * tap_count as f64 * PI);
            let kaiser = bessel_i0(kaiser_beta * (1.0 - w * w).max(0.0).sqrt());
            let y = sinc * kaiser;
            *tab_slot = y;
            s = -s;
            if ph == 0 {
                norm += y;
            }
        }

        let norm = if norm != 0.0 { norm } else { 1.0 };
        for (i, &val) in tab.iter().enumerate() {
            bank[ph * filter_alloc + i] = val / norm;
        }
        if phase_count.is_multiple_of(2) {
            let mirror_ph = phase_count - ph;
            for i in 0..tap_count {
                bank[mirror_ph * filter_alloc + tap_count - 1 - i] = bank[ph * filter_alloc + i];
            }
        }
    }

    // Populate wrap-around phase row `phase_count` for linear interpolation at `index == phase_count - 1`:
    // phase `1.0` at `sample_index` equals phase `0.0` at `sample_index + 1`.
    let wrap = phase_count * filter_alloc;
    bank.copy_within(..filter_alloc, wrap);
    bank[wrap..wrap + filter_alloc].rotate_right(1);
    bank
}

/// Internal sample buffer precision for polyphase convolution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FilterPrecision {
    Q15,
    F32,
    F64,
}

fn quantized_bank(values: Vec<f64>) -> Vec<i16> {
    values
        .into_iter()
        .map(|v| ((v * 32768.0) as f32).round_ties_even() as i16)
        .collect()
}

enum ResampleStorage {
    Q15 {
        filter_bank: Vec<i16>,
        in_planes: Vec<Vec<i16>>,
    },
    F32 {
        filter_bank: Vec<f32>,
        in_planes: Vec<Vec<f32>>,
    },
    F64 {
        filter_bank: Vec<f64>,
        in_planes: Vec<Vec<f64>>,
    },
}

// History movement and reflection operate on the stored samples without conversion.
macro_rules! each_plane {
    ($storage:expr, |$p:ident| $body:block) => {
        match $storage {
            ResampleStorage::Q15 { in_planes, .. } => for $p in in_planes $body,
            ResampleStorage::F32 { in_planes, .. } => for $p in in_planes $body,
            ResampleStorage::F64 { in_planes, .. } => for $p in in_planes $body,
        }
    };
}

/// Stateful Kaiser-windowed sinc polyphase resampler matching FFmpeg `n9.1` `libswresample`.
pub struct PolyphaseResampler {
    in_rate: u32,
    out_rate: u32,
    channels: usize,
    factor: f64,
    kaiser_beta: f64,
    linear_interp: bool,
    filter_length: usize,
    filter_alloc: usize,
    phase_count: usize,
    phase_count_compensation: usize,
    src_incr: i64,
    dst_incr: i64,
    ideal_dst_incr: i64,
    dst_incr_div: i64,
    dst_incr_mod: i64,
    index: i64,
    frac: i64,
    compensation_distance: usize,
    in_offset: usize,
    in_len: usize,
    plane_cap: usize,
    initial_end: usize,
    started: bool,
    flushed: bool,
    storage: ResampleStorage,
    skipped: Vec<bool>,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    avx2: Option<fearless_simd::x86::Avx2>,
}

impl PolyphaseResampler {
    /// Graph compilation can prove that some planes contain silence or are
    /// never read by the subsequent matrix. They still share the phase clock.
    pub(crate) fn skip_channels(&mut self, skip: impl Fn(usize) -> bool) {
        self.skipped = (0..self.channels).map(skip).collect();
    }

    /// Default FFmpeg `libswresample` cutoff ratio (`0.97`).
    pub const DEFAULT_CUTOFF: f64 = 0.97;

    /// Construct a `PolyphaseResampler` using `f32` or `f64` internal precision.
    pub fn new(config: SwrPolyphaseConfig, channels: usize, use_f64: bool) -> Result<Self> {
        Self::with_precision(
            config,
            channels,
            if use_f64 {
                FilterPrecision::F64
            } else {
                FilterPrecision::F32
            },
        )
    }

    pub(crate) fn with_precision(
        config: SwrPolyphaseConfig,
        channels: usize,
        precision: FilterPrecision,
    ) -> Result<Self> {
        config.validate()?;
        if channels == 0 {
            return Err(Error::invalid_argument(
                "resample",
                "channels must be non-zero",
            ));
        }

        let cutoff = Self::DEFAULT_CUTOFF;
        let factor = ((config.out_rate as f64 * cutoff) / config.in_rate as f64).min(1.0);
        let mut phase_count = 1usize << config.phase_shift;
        let mut phase_count_compensation = phase_count;

        let mut filter_length = ((config.filter_size as f64 / factor).ceil() as usize).max(1);
        if filter_length > 1 {
            filter_length = (filter_length + 1) & !1;
        }

        let (exact_num, _, _) = reduce(
            config.out_rate as i64,
            config.in_rate as i64,
            i32::MAX as i64,
        );
        if exact_num > 0 && (exact_num as usize) <= phase_count {
            let exact = exact_num as usize;
            phase_count_compensation = exact * (phase_count / exact);
            phase_count = exact;
        }

        let filter_alloc = (filter_length + 7) & !7;
        let bank_f64 = build_filter_bank_f64(
            factor,
            filter_length,
            filter_alloc,
            phase_count,
            config.kaiser_beta,
        );

        let (mut src_incr_i32, mut dst_incr_i32, exact) = reduce(
            config.out_rate as i64,
            config.in_rate as i64 * phase_count as i64,
            (i32::MAX / 2) as i64,
        );
        if !exact && src_incr_i32 == 0 {
            return Err(Error::invalid_argument(
                "resample",
                "resampling ratio exceeds rational bounds",
            ));
        }
        let mut src_incr = src_incr_i32 as i64;
        let mut dst_incr = dst_incr_i32 as i64;
        let _ = (&mut src_incr_i32, &mut dst_incr_i32);
        while dst_incr < (1 << 20) && src_incr < (1 << 20) {
            dst_incr *= 2;
            src_incr *= 2;
        }

        let ideal_dst_incr = dst_incr;
        let dst_incr_div = dst_incr / src_incr;
        let dst_incr_mod = dst_incr % src_incr;
        let index = -(phase_count as i64) * ((filter_length as i64 - 1) / 2);

        // Pre-allocate ample planar history capacity so steady-state processing never allocates.
        let plane_cap = (filter_length * 3 + 4096).max(4096);
        let in_offset = filter_length;

        let storage = match precision {
            FilterPrecision::Q15 => ResampleStorage::Q15 {
                filter_bank: quantized_bank(bank_f64),
                in_planes: (0..channels).map(|_| vec![0; plane_cap]).collect(),
            },
            FilterPrecision::F32 => ResampleStorage::F32 {
                filter_bank: bank_f64.into_iter().map(|v| v as f32).collect(),
                in_planes: (0..channels).map(|_| vec![0.0; plane_cap]).collect(),
            },
            FilterPrecision::F64 => ResampleStorage::F64 {
                filter_bank: bank_f64,
                in_planes: (0..channels).map(|_| vec![0.0; plane_cap]).collect(),
            },
        };

        Ok(Self {
            in_rate: config.in_rate,
            out_rate: config.out_rate,
            channels,
            factor,
            kaiser_beta: config.kaiser_beta,
            linear_interp: config.linear_interp,
            filter_length,
            filter_alloc,
            phase_count,
            phase_count_compensation,
            src_incr,
            dst_incr,
            ideal_dst_incr,
            dst_incr_div,
            dst_incr_mod,
            index,
            frac: 0,
            compensation_distance: 0,
            in_offset,
            in_len: 0,
            plane_cap,
            initial_end: 0,
            started: false,
            flushed: false,
            storage,
            skipped: Vec::new(),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            avx2: if std::env::var_os("WEDEO_SCALAR_RESAMPLE").as_deref()
                == Some(std::ffi::OsStr::new("1"))
            {
                None
            } else {
                fearless_simd::Level::new().as_avx2()
            },
        })
    }

    #[inline]
    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    #[inline]
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn filter_length(&self) -> usize {
        self.filter_length
    }

    #[inline]
    pub fn phase_count(&self) -> usize {
        self.phase_count
    }

    /// Reset internal history and phase accumulators for reuse on a new stream / seek.
    pub fn reset(&mut self) {
        self.dst_incr = self.ideal_dst_incr;
        self.dst_incr_div = self.dst_incr / self.src_incr;
        self.dst_incr_mod = self.dst_incr % self.src_incr;
        self.index = -(self.phase_count as i64) * ((self.filter_length as i64 - 1) / 2);
        self.frac = 0;
        self.compensation_distance = 0;
        self.in_offset = self.filter_length;
        self.in_len = 0;
        self.started = false;
        self.initial_end = 0;
        self.flushed = false;
    }

    /// Expand the polyphase bank to `phase_count_compensation` phases for smooth
    /// fractional ratio / clock drift interpolation (`resample.c`: `rebuild_filter_bank_with_compensation`).
    fn ensure_compensation_bank(&mut self) -> Result<()> {
        let target_phases = self.phase_count_compensation;
        if target_phases == self.phase_count {
            return Ok(());
        }
        let ratio_mul = (target_phases / self.phase_count) as i64;
        let bank_f64 = build_filter_bank_f64(
            self.factor,
            self.filter_length,
            self.filter_alloc,
            target_phases,
            self.kaiser_beta,
        );
        let (new_src_i32, new_dst_i32, exact) = reduce(
            self.src_incr,
            self.dst_incr * ratio_mul,
            (i32::MAX / 2) as i64,
        );
        if !exact && new_src_i32 == 0 {
            return Err(Error::invalid_argument(
                "resample",
                "compensation ratio exceeds rational bounds",
            ));
        }
        let mut new_src = new_src_i32 as i64;
        let mut new_dst = new_dst_i32 as i64;
        while new_dst < (1 << 20) && new_src < (1 << 20) {
            new_dst *= 2;
            new_src *= 2;
        }
        self.src_incr = new_src;
        self.dst_incr = new_dst;
        self.ideal_dst_incr = new_dst;
        self.dst_incr_div = new_dst / new_src;
        self.dst_incr_mod = new_dst % new_src;
        self.index *= ratio_mul;
        self.phase_count = target_phases;

        match &mut self.storage {
            ResampleStorage::Q15 { filter_bank, .. } => *filter_bank = quantized_bank(bank_f64),
            ResampleStorage::F32 { filter_bank, .. } => {
                *filter_bank = bank_f64.into_iter().map(|v| v as f32).collect()
            }
            ResampleStorage::F64 { filter_bank, .. } => *filter_bank = bank_f64,
        }
        Ok(())
    }

    /// Apply FFmpeg `swr_set_compensation`: stretch or squeeze by `sample_delta` samples
    /// over `compensation_distance` output samples to track VFR clock drift.
    pub fn set_compensation(
        &mut self,
        sample_delta: i32,
        compensation_distance: usize,
    ) -> Result<()> {
        if compensation_distance > 0 && sample_delta != 0 {
            self.ensure_compensation_bank()?;
        }
        self.compensation_distance = compensation_distance;
        if compensation_distance > 0 {
            self.dst_incr = self.ideal_dst_incr
                - self.ideal_dst_incr * sample_delta as i64 / compensation_distance as i64;
        } else {
            self.dst_incr = self.ideal_dst_incr;
        }
        if self.dst_incr <= 0 {
            return Err(Error::invalid_argument(
                "resample",
                "compensation sample_delta is too large for compensation_distance",
            ));
        }
        self.dst_incr_div = self.dst_incr / self.src_incr;
        self.dst_incr_mod = self.dst_incr % self.src_incr;
        Ok(())
    }

    /// Continuously adjust the resampling ratio (`effective_out_rate / effective_in_rate`)
    /// for VFR clock-drift tracking (e.g. `44100.0 / 48000.0 * 1.0002`).
    pub fn set_fractional_ratio(&mut self, out_over_in: f64) -> Result<()> {
        if !out_over_in.is_finite() || out_over_in <= 0.0 {
            return Err(Error::invalid_argument(
                "resample",
                "fractional resampling ratio must be finite and positive",
            ));
        }
        self.ensure_compensation_bank()?;
        self.linear_interp = true;
        self.compensation_distance = 0;
        let target = ((self.src_incr as f64 * self.phase_count as f64) / out_over_in)
            .round()
            .max(1.0);
        self.dst_incr = target as i64;
        self.dst_incr_div = self.dst_incr / self.src_incr;
        self.dst_incr_mod = self.dst_incr % self.src_incr;
        Ok(())
    }

    /// Current buffered delay expressed in ticks of `1 / base` seconds (`resample.c`: `get_delay`).
    pub fn delay_samples(&self, base: u32) -> i64 {
        let mut num = self.in_len as i64 - (self.filter_length as i64 - 1) / 2;
        num *= self.phase_count as i64;
        num -= self.index;
        num *= self.src_incr;
        num -= self.frac;
        rescale(
            num,
            base as i64,
            self.in_rate as i64 * self.src_incr * self.phase_count as i64,
        )
    }

    /// Conservative upper bound on output samples producible for `in_samples` additional inputs.
    pub fn out_samples_bound(&self, in_samples: usize) -> usize {
        let mut num = self.in_len as i64 + 2 + in_samples as i64;
        num *= self.phase_count as i64;
        num -= self.index;
        let den = self.in_rate as i64 * self.phase_count as i64;
        let out = ((num * self.out_rate as i64 + den - 1) / den + 2).max(0);
        if self.compensation_distance > 0 {
            out.max((out * self.ideal_dst_incr - 1) / self.dst_incr + 1) as usize
        } else {
            out as usize
        }
    }

    fn ensure_append_capacity(&mut self, add: usize) {
        if self.in_offset + self.in_len + add <= self.plane_cap {
            return;
        }
        let min_offset = if self.started { 0 } else { self.filter_length };
        let required = min_offset + self.in_len + add;
        let cap = if required > self.plane_cap {
            required.next_power_of_two().max(self.plane_cap * 2)
        } else {
            self.plane_cap
        };
        each_plane!(&mut self.storage, |p| {
            p.copy_within(self.in_offset..self.in_offset + self.in_len, min_offset);
            p.resize(cap, Default::default());
        });
        self.in_offset = min_offset;
        self.plane_cap = cap;
    }

    fn push_from<'a, S: Copy + Into<f64> + 'a>(
        &mut self,
        nb_samples: usize,
        plane: impl Fn(usize) -> &'a [S],
    ) -> Result<()> {
        if nb_samples == 0 {
            return Ok(());
        }
        self.ensure_append_capacity(nb_samples);
        let pos = self.in_offset + self.in_len;
        // Each source is either f32 or f64. Conversion to f64 is exact for both.
        fn copy<'a, S: Copy + 'a, T>(
            dst: &mut [Vec<T>],
            pos: usize,
            n: usize,
            src: impl Fn(usize) -> &'a [S],
            cast: impl Fn(S) -> T,
        ) {
            for (ch, plane) in dst.iter_mut().enumerate() {
                for (v, &input) in plane[pos..pos + n].iter_mut().zip(src(ch)) {
                    *v = cast(input);
                }
            }
        }
        match &mut self.storage {
            ResampleStorage::Q15 { in_planes, .. } => {
                copy(in_planes, pos, nb_samples, plane, |s| {
                    (s.into() * 32768.0) as i16
                })
            }
            ResampleStorage::F32 { in_planes, .. } => {
                copy(in_planes, pos, nb_samples, plane, |s| s.into() as f32)
            }
            ResampleStorage::F64 { in_planes, .. } => {
                copy(in_planes, pos, nb_samples, plane, Into::into)
            }
        }
        self.flushed = false;
        self.in_len += nb_samples;
        self.try_invert_initial();
        Ok(())
    }

    fn push_planes<S: Copy + Into<f64>>(&mut self, planes: &[&[S]], count: usize) -> Result<()> {
        if planes.len() != self.channels || planes.iter().any(|p| p.len() < count) {
            return Err(Error::invalid_argument(
                "resample",
                "input plane count/length mismatch",
            ));
        }
        self.push_from(count, |ch| planes[ch])
    }
    fn push_slab<S: Copy + Into<f64>>(
        &mut self,
        slab: &[S],
        stride: usize,
        count: usize,
    ) -> Result<()> {
        if count > stride
            || self
                .channels
                .checked_mul(stride)
                .is_none_or(|n| n > slab.len())
        {
            return Err(Error::invalid_argument(
                "resample",
                "slab dimensions too small",
            ));
        }
        self.push_from(count, |ch| &slab[ch * stride..ch * stride + count])
    }

    /// Append planar F32 input to the sample history.
    pub fn push_f32(&mut self, planes: &[&[f32]], nb_samples: usize) -> Result<()> {
        self.push_planes(planes, nb_samples)
    }
    /// Append planar F64 input to the sample history.
    pub fn push_f64(&mut self, planes: &[&[f64]], nb_samples: usize) -> Result<()> {
        self.push_planes(planes, nb_samples)
    }
    /// Append F32 input from a flat planar slab.
    pub fn push_f32_slab(&mut self, slab: &[f32], stride: usize, nb_samples: usize) -> Result<()> {
        self.push_slab(slab, stride, nb_samples)
    }
    /// Append F64 input from a flat planar slab.
    pub fn push_f64_slab(&mut self, slab: &[f64], stride: usize, nb_samples: usize) -> Result<()> {
        self.push_slab(slab, stride, nb_samples)
    }

    /// Symmetric boundary reflection for the initial `filter_length` taps (`resample.c`: `invert_initial_buffer`).
    fn try_invert_initial(&mut self) {
        if self.started || self.index >= 0 {
            self.started = true;
            return;
        }
        if self.in_len <= self.filter_length {
            return;
        }
        let origin = self.in_offset;
        let fl = self.filter_length;

        each_plane!(&mut self.storage, |p| {
            for n in 1..=fl {
                p[origin - n] = p[origin + n];
            }
        });
        let mut left_pad = 0usize;
        while self.index < 0 {
            left_pad += 1;
            self.index += self.phase_count as i64;
        }
        self.in_offset -= left_pad;
        self.in_len += left_pad;
        // swr initially copies just filter_length+1 input samples. The first
        // vectorized convolution sees zero padding past this reflected window.
        self.initial_end = self.filter_length + 1 + left_pad;
        self.started = true;
    }

    /// Reflect trailing boundary samples so all remaining samples drain cleanly on EOS (`resample.c`: `resample_flush`).
    pub fn flush(&mut self) {
        if self.flushed {
            return;
        }
        // swr_convert(NULL) appends the end reflection before attempting
        // invert_initial_buffer. A very short input may still lack enough taps.
        if self.in_len > 0 && self.filter_length > 1 {
            let reflection = self.in_len.min(self.filter_length).div_ceil(2);
            self.ensure_append_capacity(reflection);
            let end = self.in_offset + self.in_len;
            each_plane!(&mut self.storage, |p| {
                for j in 0..reflection {
                    p[end + j] = p[end - 1 - j];
                }
            });
            self.in_len += reflection;
        }
        self.try_invert_initial();
        self.flushed = true;
    }

    /// Compute how many output samples can be drained right now (clamped to `max_out`).
    pub(crate) fn available_out_samples(&self, max_out: usize) -> usize {
        if !self.started || max_out == 0 {
            return 0;
        }
        let mut avail = if self.filter_length == 1 && self.phase_count == 1 {
            let num = self.in_len as i64 * self.src_incr - self.frac + self.dst_incr - 1;
            (num / self.dst_incr).max(0) as usize
        } else {
            if self.in_len < self.filter_length {
                return 0;
            }
            let end_index =
                (1i64 + self.in_len as i64 - self.filter_length as i64) * self.phase_count as i64;
            let delta_frac = (end_index - self.index) * self.src_incr - self.frac;
            if delta_frac <= 0 {
                return 0;
            }
            ((delta_frac + self.dst_incr - 1) / self.dst_incr).max(0) as usize
        };
        if self.compensation_distance > 0 {
            avail = avail.min(self.compensation_distance);
        }
        avail.min(max_out)
    }

    fn advance_compensation(&mut self, produced: usize) {
        if self.compensation_distance > 0 {
            self.compensation_distance = self.compensation_distance.saturating_sub(produced);
            if self.compensation_distance == 0 {
                self.dst_incr = self.ideal_dst_incr;
                self.dst_incr_div = self.dst_incr / self.src_incr;
                self.dst_incr_mod = self.dst_incr % self.src_incr;
            }
        }
    }

    /// Drain up to `max_out` resampled planar `f32` samples. Returns the number of samples written.
    pub fn drain_f32(&mut self, out_planes: &mut [&mut [f32]], max_out: usize) -> Result<usize> {
        if out_planes.len() != self.channels {
            return Err(Error::invalid_argument(
                "resample",
                format!(
                    "expected {} output channels, got {}",
                    self.channels,
                    out_planes.len()
                ),
            ));
        }
        Ok(self.drain_channels(
            max_out,
            out_planes.iter_mut().map(|plane| &mut **plane),
            resample_channel_f32,
            resample_channel_f64,
        ))
    }

    /// Drain up to `max_out` resampled planar `f64` samples. Returns the number of samples written.
    pub fn drain_f64(&mut self, out_planes: &mut [&mut [f64]], max_out: usize) -> Result<usize> {
        if out_planes.len() != self.channels {
            return Err(Error::invalid_argument(
                "resample",
                format!(
                    "expected {} output channels, got {}",
                    self.channels,
                    out_planes.len()
                ),
            ));
        }
        Ok(self.drain_channels(
            max_out,
            out_planes.iter_mut().map(|plane| &mut **plane),
            resample_channel_f32,
            resample_channel_f64,
        ))
    }

    /// Drain up to `max_out` resampled samples into a flat planar `f32` slab (`ch * stride .. ch * stride + n`).
    pub fn drain_f32_slab(
        &mut self,
        slab: &mut [f32],
        stride: usize,
        max_out: usize,
    ) -> Result<usize> {
        if slab.len() < self.channels * stride || max_out > stride {
            return Err(Error::invalid_argument(
                "resample",
                "slab dimensions too small",
            ));
        }
        Ok(self.drain_channels(
            max_out,
            slab.chunks_mut(stride.max(1)),
            resample_channel_f32,
            resample_channel_f64,
        ))
    }

    /// Drain up to `max_out` resampled samples into a flat planar `f64` slab (`ch * stride .. ch * stride + n`).
    pub fn drain_f64_slab(
        &mut self,
        slab: &mut [f64],
        stride: usize,
        max_out: usize,
    ) -> Result<usize> {
        if slab.len() < self.channels * stride || max_out > stride {
            return Err(Error::invalid_argument(
                "resample",
                "slab dimensions too small",
            ));
        }
        Ok(self.drain_channels(
            max_out,
            slab.chunks_mut(stride.max(1)),
            resample_channel_f32,
            resample_channel_f64,
        ))
    }
    fn drain_channels<'a, T: FilterOutput + 'a>(
        &mut self,
        max_out: usize,
        output: impl Iterator<Item = &'a mut [T]>,
        from_f32: impl Fn(&[f32], &mut [T], &[f32], FilterStep) -> (usize, i64, i64),
        from_f64: impl Fn(&[f64], &mut [T], &[f64], FilterStep) -> (usize, i64, i64),
    ) -> usize {
        let n = self.available_out_samples(max_out);
        if n == 0 {
            return 0;
        }
        let step = FilterStep {
            filter_length: self.filter_length,
            filter_alloc: self.filter_alloc,
            phase_count: self.phase_count as i64,
            src_incr: self.src_incr,
            dst_incr_div: self.dst_incr_div,
            dst_incr_mod: self.dst_incr_mod,
            index: self.index,
            frac: self.frac,
            initial_end: self.initial_end,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            avx2: self.avx2,
            use_linear: self.linear_interp && (self.frac != 0 || self.dst_incr_mod != 0),
        };
        let input = self.in_offset..self.in_offset + self.in_len;
        let mut advanced = None;
        for (ch, plane) in output.take(self.channels).enumerate() {
            let dst = &mut plane[..n];
            if self.skipped.get(ch) == Some(&true) {
                dst.fill(T::from_f32(0.0));
                continue;
            }
            advanced = Some(match &self.storage {
                ResampleStorage::Q15 {
                    filter_bank,
                    in_planes,
                } => resample_q15(&in_planes[ch][input.clone()], dst, filter_bank, step),
                ResampleStorage::F32 {
                    filter_bank,
                    in_planes,
                } => from_f32(&in_planes[ch][input.clone()], dst, filter_bank, step),
                ResampleStorage::F64 {
                    filter_bank,
                    in_planes,
                } => from_f64(&in_planes[ch][input.clone()], dst, filter_bank, step),
            });
        }
        let (consumed, index, frac) = advanced.unwrap_or_else(|| step.advance(n));
        self.index = index;
        self.frac = frac;
        self.initial_end = self.initial_end.saturating_sub(consumed);
        self.in_offset += consumed;
        self.in_len -= consumed;
        if self.in_len == 0 && self.started {
            self.in_offset = 0;
        }
        self.advance_compensation(n);
        n
    }
}

#[derive(Clone, Copy)]
struct FilterStep {
    filter_length: usize,
    filter_alloc: usize,
    phase_count: i64,
    src_incr: i64,
    dst_incr_div: i64,
    dst_incr_mod: i64,
    index: i64,
    frac: i64,
    use_linear: bool,
    initial_end: usize,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    avx2: Option<fearless_simd::x86::Avx2>,
}

// The same phase clock drives all precisions and CPU kernels. Filters are
// padded to eight taps; the last source window can end at the logical tap count.
impl FilterStep {
    fn advance(self, n: usize) -> (usize, i64, i64) {
        let frac = i128::from(self.frac) + n as i128 * i128::from(self.dst_incr_mod);
        let index = i128::from(self.index)
            + n as i128 * i128::from(self.dst_incr_div)
            + frac / i128::from(self.src_incr);
        (
            (index / i128::from(self.phase_count)) as usize,
            (index % i128::from(self.phase_count)) as i64,
            (frac % i128::from(self.src_incr)) as i64,
        )
    }

    #[inline(always)]
    fn run<F, C, T>(
        self,
        src: &[F],
        dst: &mut [T],
        bank: &[C],
        mut filter: impl FnMut(&[F], &[C], Option<&[C]>, i64) -> T,
    ) -> (usize, i64, i64) {
        let mut index = self.index % self.phase_count;
        let mut sample = (self.index / self.phase_count) as usize;
        let mut frac = self.frac;
        for out in dst {
            let base = self.filter_alloc * index as usize;
            let row = &bank[base..base + self.filter_alloc];
            let next = self
                .use_linear
                .then(|| &bank[base + self.filter_alloc..base + 2 * self.filter_alloc]);
            let limit = if sample + self.filter_length <= self.initial_end {
                self.initial_end.min(src.len())
            } else {
                src.len()
            };
            let end = (sample + self.filter_alloc).min(limit);
            *out = filter(&src[sample..end], row, next, frac);
            frac += self.dst_incr_mod;
            index += self.dst_incr_div;
            if frac >= self.src_incr {
                frac -= self.src_incr;
                index += 1;
            }
            while index >= self.phase_count {
                sample += 1;
                index -= self.phase_count;
            }
        }
        (sample, index, frac)
    }
}

trait FilterOutput: Copy {
    fn from_f32(x: f32) -> Self;
    fn from_f64(x: f64) -> Self;
}

impl FilterOutput for f32 {
    #[inline(always)]
    fn from_f32(x: f32) -> Self {
        x
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x as f32
    }
}
impl FilterOutput for f64 {
    #[inline(always)]
    fn from_f32(x: f32) -> Self {
        f64::from(x)
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x
    }
}

// libswresample's S16 kernel uses a half-unit rounding bias on the Q30
// dot product, and signed integer division for fractional phase interpolation.
fn resample_q15<T: FilterOutput>(
    src: &[i16],
    dst: &mut [T],
    bank: &[i16],
    step: FilterStep,
) -> (usize, i64, i64) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(simd) = step.avx2 {
        return x86::q15_channel(simd, src, dst, bank, step);
    }
    let taps = step.filter_length;
    step.run(src, dst, bank, |samples, row, next, frac| {
        let mut even = 16384i32;
        let mut odd = 0i32;
        let mut second = 16384i32;
        for (i, (&v, &weight)) in samples.iter().zip(row).take(taps).enumerate() {
            let sample = i32::from(v);
            let product = sample * i32::from(weight);
            if i % 2 == 0 {
                even = even.wrapping_add(product);
            } else {
                odd = odd.wrapping_add(product);
            }
            if let Some(next) = next {
                second = second.wrapping_add(sample * i32::from(next[i]));
            }
        }
        let a = even.wrapping_add(odd);
        let value = if next.is_some() {
            let delta = i64::from(second.wrapping_sub(a)) * frac / step.src_incr;
            i64::from(a.wrapping_add(delta as i32))
        } else {
            i64::from(even) + i64::from(odd)
        };
        let quantized = (value >> 15).clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        T::from_f32(quantized as f32 * (1.0 / 32768.0))
    })
}

macro_rules! scalar_filter {
    ($name:ident, $ty:ty, $convert:ident) => {
        fn $name<T: FilterOutput>(
            src: &[$ty],
            dst: &mut [T],
            bank: &[$ty],
            step: FilterStep,
        ) -> (usize, i64, i64) {
            let inv = 1.0_f64 / step.src_incr as f64;
            step.run(src, dst, bank, |samples, row, next, frac| {
                let samples = &samples[..step.filter_length];
                let (mut a, mut b) = (0.0, 0.0);
                let value = if let Some(next) = next {
                    for (i, &s) in samples.iter().enumerate() {
                        a += s * row[i];
                        b += s * next[i];
                    }
                    (f64::from(a) + f64::from(b - a) * inv * frac as f64) as $ty
                } else {
                    for (s, f) in samples.chunks_exact(2).zip(row.chunks_exact(2)) {
                        a += s[0] * f[0];
                        b += s[1] * f[1];
                    }
                    if samples.len() % 2 != 0 {
                        let i = samples.len() - 1;
                        a += samples[i] * row[i];
                    }
                    a + b
                };
                T::$convert(value)
            })
        }
    };
}
scalar_filter!(scalar_f32, f32, from_f32);
scalar_filter!(scalar_f64, f64, from_f64);

fn resample_channel_f32<T: FilterOutput>(
    src: &[f32],
    dst: &mut [T],
    bank: &[f32],
    step: FilterStep,
) -> (usize, i64, i64) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(simd) = step.avx2 {
        return x86::f32_channel(simd, src, dst, bank, step);
    }
    scalar_f32(src, dst, bank, step)
}

fn resample_channel_f64<T: FilterOutput>(
    src: &[f64],
    dst: &mut [T],
    bank: &[f64],
    step: FilterStep,
) -> (usize, i64, i64) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(simd) = step.avx2 {
        return x86::f64_channel(simd, src, dst, bank, step);
    }
    scalar_f64(src, dst, bank, step)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::{FilterOutput, FilterStep};
    use fearless_simd::{f32x8, f64x4, i16x8, i32x4, prelude::*, x86::Avx2};

    pub(super) fn q15_channel<T: FilterOutput>(
        simd: Avx2,
        src: &[i16],
        dst: &mut [T],
        bank: &[i16],
        step: FilterStep,
    ) -> (usize, i64, i64) {
        #[inline(always)]
        fn run<T: FilterOutput, const N: usize>(
            simd: Avx2,
            src: &[i16],
            dst: &mut [T],
            bank: &[i16],
            step: FilterStep,
        ) -> (usize, i64, i64) {
            let used = step.filter_length.next_multiple_of(8);
            step.run(src, dst, bank, |samples, row, next, frac| {
                let (data, tail) = samples[..used.min(samples.len())].as_chunks::<8>();
                let weights = row[..used].as_chunks::<8>().0;
                let mut a = i32x4::splat(simd, 0);
                let mut b = a;
                if N != 0
                    && let Some(data) = data.first_chunk::<N>()
                {
                    let weights = weights.first_chunk::<N>().unwrap();
                    for i in 0..N {
                        a += i16x8::from_slice(simd, &data[i])
                            .pairwise_dot_product(i16x8::from_slice(simd, &weights[i]));
                    }
                } else {
                    for (i, (s, f)) in data.iter().zip(weights).enumerate() {
                        let v = i16x8::from_slice(simd, s);
                        a += v.pairwise_dot_product(i16x8::from_slice(simd, f));
                        if let Some(n) = next {
                            b += v.pairwise_dot_product(i16x8::from_slice(
                                simd,
                                &n[8 * i..8 * i + 8],
                            ));
                        }
                    }
                }
                if !tail.is_empty() {
                    let mut padded = [0; 8];
                    padded[..tail.len()].copy_from_slice(tail);
                    let v = i16x8::from_slice(simd, &padded);
                    let i = data.len();
                    a += v.pairwise_dot_product(i16x8::from_slice(simd, &weights[i]));
                    if let Some(n) = next {
                        b += v.pairwise_dot_product(i16x8::from_slice(simd, &n[8 * i..8 * i + 8]));
                    }
                }
                let a = a.reduce_sum().wrapping_add(16384);
                let value = if N == 0 && next.is_some() {
                    let delta = b.reduce_sum().wrapping_add(16384).wrapping_sub(a);
                    a.wrapping_add((i64::from(delta) * frac / step.src_incr) as i32)
                } else {
                    a
                };
                T::from_f32(
                    (value >> 15).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as f32
                        * (1.0 / 32768.0),
                )
            })
        }
        simd.vectorize(|| match (step.use_linear, step.filter_length.div_ceil(8)) {
            (false, 4) => run::<T, 4>(simd, src, dst, bank, step),
            (false, 5) => run::<T, 5>(simd, src, dst, bank, step),
            _ => run::<T, 0>(simd, src, dst, bank, step),
        })
    }

    // Match libswresample/x86/resample.asm: fused lane accumulators,
    // add high and low halves, interpolate, then reduce the remaining lanes.
    macro_rules! channel {
        ($name:ident,$ty:ty,$vec:ident,$lanes:literal,$convert:ident,$reduce:expr) => {
            pub(super) fn $name<T: FilterOutput>(
                simd: Avx2,
                src: &[$ty],
                dst: &mut [T],
                bank: &[$ty],
                step: FilterStep,
            ) -> (usize, i64, i64) {
                #[inline(always)]
                fn run<T: FilterOutput, const GROUPS: usize>(
                    simd: Avx2,
                    src: &[$ty],
                    dst: &mut [T],
                    bank: &[$ty],
                    step: FilterStep,
                ) -> (usize, i64, i64) {
                    let inv = 1.0 / step.src_incr as $ty;
                    let used = step.filter_length.next_multiple_of($lanes);
                    step.run(src, dst, bank, |samples, row, next, frac| {
                        let (data, tail) = samples[..used.min(samples.len())].as_chunks::<$lanes>();
                        let weights = row[..used].as_chunks::<$lanes>().0;
                        let mut a = $vec::splat(simd, 0.0);
                        let mut b = a;
                        if GROUPS != 0
                            && let Some(full) = data.first_chunk::<GROUPS>()
                        {
                            // Fixed bounds for the most common filter lengths.
                            let weights = weights.first_chunk::<GROUPS>().unwrap();
                            for i in 0..GROUPS {
                                a = $vec::from_slice(simd, &full[i])
                                    .mul_add($vec::from_slice(simd, &weights[i]), a);
                            }
                        } else if let Some(next) = next {
                            for ((s, f), g) in
                                data.iter().zip(weights).zip(next.as_chunks::<$lanes>().0)
                            {
                                let v = $vec::from_slice(simd, s);
                                a = v.mul_add($vec::from_slice(simd, f), a);
                                b = v.mul_add($vec::from_slice(simd, g), b);
                            }
                        } else {
                            for (s, f) in data.iter().zip(weights) {
                                a = $vec::from_slice(simd, s).mul_add($vec::from_slice(simd, f), a);
                            }
                        }
                        if !tail.is_empty() {
                            let mut padded = [0.0; $lanes];
                            padded[..tail.len()].copy_from_slice(tail);
                            let v = $vec::from_slice(simd, &padded);
                            let i = data.len();
                            a = v.mul_add($vec::from_slice(simd, &weights[i]), a);
                            if let Some(n) = next {
                                b = v.mul_add(
                                    $vec::from_slice(simd, &n[i * $lanes..(i + 1) * $lanes]),
                                    b,
                                );
                            }
                        }
                        let (lo, hi) = a.split();
                        let mut sum = lo + hi;
                        if GROUPS == 0 && next.is_some() {
                            let (lo, hi) = b.split();
                            sum = (lo + hi - sum).mul_add(frac as $ty * inv, sum);
                        }
                        T::$convert(($reduce)(sum.into()))
                    })
                }
                simd.vectorize(
                    || match (step.use_linear, step.filter_length.div_ceil($lanes)) {
                        (false, 4) => run::<T, 4>(simd, src, dst, bank, step),
                        (false, 5) => run::<T, 5>(simd, src, dst, bank, step),
                        _ => run::<T, 0>(simd, src, dst, bank, step),
                    },
                )
            }
        };
    }
    channel!(f32_channel, f32, f32x8, 8, from_f32, |v: [f32; 4]| (v[0]
        + v[2])
        + (v[1] + v[3]));
    channel!(f64_channel, f64, f64x4, 4, from_f64, |v: [f64; 2]| v[0]
        + v[1]);
}
