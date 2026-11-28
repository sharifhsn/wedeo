//! **SBR reconstruction** (ISO/IEC 14496-3 §4.6.18): QMF analysis of the core
//! output, the frequency-band tables, envelope/noise decoding, HF generation by
//! patching with inverse filtering, HF adjustment (envelope gains, limiter,
//! smoothing, noise floor, sinusoids) and the 64-band synthesis — plus the hook
//! for Parametric Stereo.
//!
//! The QMF banks are evaluated directly from the standard's complex-exponential
//! definitions (in f64). The buffer timing (`X_low` with its 8-slot history, the
//! two-frame `Y` toggle, the envelope-adjustment offset of 2) is the standard's,
//! so frame boundaries line up with other conforming decoders.

use super::qmf::{qmf_analysis, qmf_synthesis, QmfSynthState};
use super::tables::{
    HUFF_ENV_1_5DB_F, HUFF_ENV_1_5DB_T, HUFF_ENV_3_0DB_F, HUFF_ENV_3_0DB_T, HUFF_ENV_BAL_1_5DB_F,
    HUFF_ENV_BAL_1_5DB_T, HUFF_ENV_BAL_3_0DB_F, HUFF_ENV_BAL_3_0DB_T, HUFF_NOISE_3_0DB_T,
    HUFF_NOISE_BAL_3_0DB_T, NOISE_TABLE, SBR_OFFSET,
};
use crate::bits::BitReader;
use crate::decode::layout::{TYPE_CCE, TYPE_CPE, TYPE_SCE};
use crate::decode::{Decoder, Element};
use crate::Result;
use std::sync::OnceLock;

/// A syntax-bounded count or position (envelope borders <= 38, band and
/// envelope counts <= 64, bit budgets within one frame) as `i64`.
#[allow(
    clippy::cast_possible_wrap,
    reason = "syntax-bounded values are far below 2^63"
)]
const fn sx64(v: usize) -> i64 {
    v as i64
}

/// A syntax-bounded count or position as `i32` (see [`sx64`]).
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    reason = "syntax-bounded values are far below 2^31"
)]
const fn sx32(v: usize) -> i32 {
    v as i32
}

/// A value the caller has made non-negative, as `usize`.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "callers clamp or check `v >= 0`; magnitudes are syntax-bounded"
)]
const fn ux(v: i64) -> usize {
    v as usize
}

/// `t_HFAdj`: the envelope adjuster runs two slots behind the HF generator.
const ENV_ADJ: usize = 2;
/// `t_HFGen`: slots of the previous frame kept in `X_low`.
const HF_GEN: usize = 8;
const NOISE_FLOOR_OFFSET: i32 = 6;

const FIXFIX: u32 = 0;
const VARFIX: u32 = 2;

type Cpx = [f32; 2];

// ---------------------------------------------------------------------------
// Huffman decoding of the SBR codebooks.
// ---------------------------------------------------------------------------

pub(super) struct SbrBook {
    /// (code, len, value), in canonical order.
    entries: Vec<(u32, u8, i32)>,
    /// Index into `entries` + 1 (0 = longer than the table), by the next bits.
    lut: Vec<u16>,
}

const SBR_LUT_BITS: u32 = 9;

impl SbrBook {
    pub(super) fn new(tab: &(&[(u8, u8)], i32)) -> Self {
        let (syms, off) = *tab;
        let mut acc: u64 = 0;
        let mut entries = Vec::with_capacity(syms.len());
        for &(s, l) in syms {
            let code = (acc >> (32 - u32::from(l))) as u32;
            entries.push((code, l, i32::from(s) + off));
            acc += 1u64 << (32 - u32::from(l));
        }
        let mut lut = vec![0u16; 1 << SBR_LUT_BITS];
        for (i, &(c, l, _)) in entries.iter().enumerate() {
            if u32::from(l) <= SBR_LUT_BITS {
                let span = 1usize << (SBR_LUT_BITS - u32::from(l));
                let base = (c as usize) << (SBR_LUT_BITS - u32::from(l));
                lut[base..base + span]
                    .iter_mut()
                    .for_each(|e| *e = i as u16 + 1);
            }
        }
        Self { entries, lut }
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    pub(super) fn decode(&self, r: &mut BitReader) -> Result<i32> {
        let i = self.lut[r.peek_bits(SBR_LUT_BITS) as usize];
        if i != 0 {
            let (_, l, v) = self.entries[i as usize - 1];
            r.skip(l as usize)?;
            return Ok(v);
        }
        let peek = r.peek_bits(24);
        for &(c, l, v) in &self.entries {
            if u32::from(l) > SBR_LUT_BITS && (peek >> (24 - u32::from(l))) == c {
                r.skip(l as usize)?;
                return Ok(v);
            }
        }
        Err(crate::Error::invalid("sbr: invalid Huffman codeword"))
    }
}

struct Books {
    env_1_5_t: SbrBook,
    env_1_5_f: SbrBook,
    bal_1_5_t: SbrBook,
    bal_1_5_f: SbrBook,
    env_3_0_t: SbrBook,
    env_3_0_f: SbrBook,
    bal_3_0_t: SbrBook,
    bal_3_0_f: SbrBook,
    noise_t: SbrBook,
    noise_bal_t: SbrBook,
}

fn books() -> &'static Books {
    static B: OnceLock<Books> = OnceLock::new();
    B.get_or_init(|| Books {
        env_1_5_t: SbrBook::new(&HUFF_ENV_1_5DB_T),
        env_1_5_f: SbrBook::new(&HUFF_ENV_1_5DB_F),
        bal_1_5_t: SbrBook::new(&HUFF_ENV_BAL_1_5DB_T),
        bal_1_5_f: SbrBook::new(&HUFF_ENV_BAL_1_5DB_F),
        env_3_0_t: SbrBook::new(&HUFF_ENV_3_0DB_T),
        env_3_0_f: SbrBook::new(&HUFF_ENV_3_0DB_F),
        bal_3_0_t: SbrBook::new(&HUFF_ENV_BAL_3_0DB_T),
        bal_3_0_f: SbrBook::new(&HUFF_ENV_BAL_3_0DB_F),
        noise_t: SbrBook::new(&HUFF_NOISE_3_0DB_T),
        noise_bal_t: SbrBook::new(&HUFF_NOISE_BAL_3_0DB_T),
    })
}

// ---------------------------------------------------------------------------
// State.
// ---------------------------------------------------------------------------

/// Per-channel SBR data and filterbank state.
#[derive(Clone)]
pub struct SbrChannel {
    bs_num_env: usize,
    bs_freq_res: [u8; 7],
    t_env: [usize; 7],
    t_env_num_env_old: usize,
    t_q: [usize; 3],
    bs_num_noise: usize,
    bs_amp_res: bool,
    e_a: [i32; 2],
    bs_df_env: [bool; 5],
    bs_df_noise: [bool; 2],
    bs_invf_mode: [[u8; 5]; 2],
    env_facs_q: [[i32; 48]; 6],
    env_facs: [[f32; 48]; 6],
    noise_facs_q: [[i32; 5]; 3],
    noise_facs: [[f32; 5]; 3],
    bs_add_harmonic_flag: bool,
    bs_add_harmonic: [bool; 48],
    s_indexmapped: [[bool; 48]; 8],
    bw_array: [f32; 5],
    /// QMF analysis input: 288 history samples, then room for a frame.
    ana_buf: Vec<f32>,
    w: Vec<[[Cpx; 32]; 32]>,
    ypos: usize,
    y: Vec<Vec<[Cpx; 64]>>,
    syn_v: QmfSynthState,
    g_temp: Vec<[f32; 48]>,
    q_temp: Vec<[f32; 48]>,
    f_indexnoise: usize,
    f_indexsine: usize,
}

impl SbrChannel {
    fn new() -> Self {
        Self {
            bs_num_env: 0,
            bs_freq_res: [0; 7],
            t_env: [0; 7],
            t_env_num_env_old: 0,
            t_q: [0; 3],
            bs_num_noise: 0,
            bs_amp_res: false,
            e_a: [-1, -1],
            bs_df_env: [false; 5],
            bs_df_noise: [false; 2],
            bs_invf_mode: [[0; 5]; 2],
            env_facs_q: [[0; 48]; 6],
            env_facs: [[0.0; 48]; 6],
            noise_facs_q: [[0; 5]; 3],
            noise_facs: [[0.0; 5]; 3],
            bs_add_harmonic_flag: false,
            bs_add_harmonic: [false; 48],
            s_indexmapped: [[false; 48]; 8],
            bw_array: [0.0; 5],
            ana_buf: vec![0.0; 288 + 1024],
            w: vec![[[[0.0; 2]; 32]; 32]; 2],
            ypos: 0,
            y: vec![vec![[[0.0; 2]; 64]; 38]; 2],
            syn_v: QmfSynthState::new(),
            g_temp: vec![[0.0; 48]; 42],
            q_temp: vec![[0.0; 48]; 42],
            f_indexnoise: 0,
            f_indexsine: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Spectrum {
    start_freq: i32,
    stop_freq: i32,
    xover_band: i32,
    freq_scale: i32,
    alter_scale: i32,
    noise_bands: i32,
}

const SPECTRUM_UNSET: Spectrum = Spectrum {
    start_freq: -1,
    stop_freq: -1,
    xover_band: -1,
    freq_scale: -1,
    alter_scale: -1,
    noise_bands: -1,
};

/// Element-level SBR state.
#[derive(Clone)]
pub struct SbrChannelState {
    /// The SBR rate (twice the core rate); 0 until the first SBR payload.
    sample_rate: u32,
    start: bool,
    reset: bool,
    ready_for_dequant: bool,
    id_aac: u8,
    spectrum: Spectrum,
    bs_amp_res_header: bool,
    bs_limiter_bands: i32,
    bs_limiter_gains: usize,
    bs_interpol_freq: bool,
    bs_smoothing_mode: bool,
    bs_coupling: bool,
    k: [usize; 3],
    kx: [usize; 2],
    m: [usize; 2],
    kx_and_m_pushed: bool,
    n_master: usize,
    n: [usize; 2],
    n_q: usize,
    n_lim: usize,
    f_master: [i32; 49],
    f_tablelow: [usize; 25],
    f_tablehigh: [usize; 49],
    f_tablenoise: [usize; 6],
    f_tablelim: [usize; 30],
    num_patches: usize,
    patch_num_subbands: [usize; 6],
    patch_start_subband: [usize; 6],
    data: [SbrChannel; 2],
    ps: Option<Box<super::ps::PsState>>,
    /// Processing scratch kept across frames: every read in a call hits a value
    /// written earlier in that call, so it never needs re-zeroing.
    wk: Option<Box<Work>>,
    /// The synthesis inputs X[38][64] per output channel, reused across frames.
    xs: Option<Box<[Vec<[Cpx; 64]>; 2]>>,
}

impl SbrChannelState {
    pub(crate) fn new(id_aac: u8) -> Self {
        let mut s = Self {
            sample_rate: 0,
            start: false,
            reset: false,
            ready_for_dequant: false,
            id_aac,
            spectrum: SPECTRUM_UNSET,
            bs_amp_res_header: false,
            bs_limiter_bands: 0,
            bs_limiter_gains: 0,
            bs_interpol_freq: false,
            bs_smoothing_mode: false,
            bs_coupling: false,
            k: [0; 3],
            kx: [0; 2],
            m: [0; 2],
            kx_and_m_pushed: false,
            n_master: 0,
            n: [0; 2],
            n_q: 0,
            n_lim: 0,
            f_master: [0; 49],
            f_tablelow: [0; 25],
            f_tablehigh: [0; 49],
            f_tablenoise: [0; 6],
            f_tablelim: [0; 30],
            num_patches: 0,
            patch_num_subbands: [0; 6],
            patch_start_subband: [0; 6],
            data: [SbrChannel::new(), SbrChannel::new()],
            ps: None,
            wk: None,
            xs: None,
        };
        s.turnoff();
        s
    }

    /// Pure-upsampling mode until the next valid header.
    fn turnoff(&mut self) {
        self.start = false;
        self.ready_for_dequant = false;
        self.kx[1] = 32;
        self.m[1] = 0;
        self.data[0].e_a[1] = -1;
        self.data[1].e_a[1] = -1;
        self.spectrum = SPECTRUM_UNSET;
    }
}

// ---------------------------------------------------------------------------
// Frequency band tables (§4.6.18.3).
// ---------------------------------------------------------------------------

fn lrintf(x: f32) -> i32 {
    x.round_ties_even() as i32
}

fn make_bands(start: i32, stop: i32, num_bands: usize) -> Vec<i32> {
    let mut bands = vec![0i32; num_bands];
    let base = (stop as f32 / start as f32).powf(1.0 / num_bands as f32);
    let mut prod = start as f32;
    let mut previous = start;
    for b in bands.iter_mut().take(num_bands - 1) {
        prod *= base;
        let present = lrintf(prod);
        *b = present - previous;
        previous = present;
    }
    bands[num_bands - 1] = stop - previous;
    bands
}

impl SbrChannelState {
    fn make_f_master(&mut self) -> bool {
        let sp = self.spectrum;
        let sr = self.sample_rate;
        let row = match sr {
            16000 => 0,
            22050 => 1,
            24000 => 2,
            32000 => 3,
            44100 | 48000 | 64000 => 4,
            88200 | 96000 | 128000 | 176400 | 192000 => 5,
            _ => return false,
        };
        let temp: u32 = if sr < 32000 {
            3000
        } else if sr < 64000 {
            4000
        } else {
            5000
        };
        let start_min = (((temp << 7) + (sr >> 1)) / sr) as i32;
        let stop_min = (((temp << 8) + (sr >> 1)) / sr) as i32;
        let k0 = start_min + i32::from(SBR_OFFSET[row][sp.start_freq as usize]);
        let k2 = match sp.stop_freq {
            0..=13 => {
                let mut dk = make_bands(stop_min, 64, 13);
                dk.sort_unstable();
                stop_min + dk[..sp.stop_freq as usize].iter().sum::<i32>()
            }
            14 => 2 * k0,
            15 => 3 * k0,
            _ => return false,
        }
        .min(64);
        let max_qmf: i32 = if sr <= 32000 {
            48
        } else if sr == 44100 {
            35
        } else {
            32
        };
        if k2 - k0 > max_qmf || k0 <= 0 {
            return false;
        }
        self.k[0] = k0 as usize;
        self.k[2] = k2 as usize;

        if sp.freq_scale == 0 {
            let dk = sp.alter_scale + 1;
            let n_master = ((k2 - k0 + (dk & 2)) >> dk) << 1;
            if n_master <= 0 || sp.xover_band >= n_master || n_master > 48 {
                return false;
            }
            let n_master = n_master as usize;
            for k in 1..=n_master {
                self.f_master[k] = dk;
            }
            let k2diff = k2 - k0 - n_master as i32 * dk;
            if k2diff < 0 {
                self.f_master[1] -= 1;
                self.f_master[2] -= i32::from(k2diff < -1);
            } else if k2diff != 0 {
                self.f_master[n_master] += 1;
            }
            self.f_master[0] = k0;
            for k in 1..=n_master {
                self.f_master[k] += self.f_master[k - 1];
            }
            self.n_master = n_master;
        } else {
            let half_bands = (7 - sp.freq_scale) as f32;
            let two_regions = 49 * k2 > 110 * k0;
            let k1 = if two_regions { 2 * k0 } else { k2 };
            self.k[1] = k1 as usize;
            let num_bands_0 = lrintf(half_bands * (k1 as f32 / k0 as f32).log2()) * 2;
            if num_bands_0 <= 0 || num_bands_0 > 48 {
                return false;
            }
            let nb0 = num_bands_0 as usize;
            let mut vk0 = make_bands(k0, k1, nb0);
            vk0.sort_unstable();
            let vdk0_max = vk0[nb0 - 1];
            let mut vk0c = vec![k0; nb0 + 1];
            for k in 1..=nb0 {
                if vk0[k - 1] <= 0 {
                    return false;
                }
                vk0c[k] = vk0c[k - 1] + vk0[k - 1];
            }
            if two_regions {
                let invwarp = if sp.alter_scale != 0 {
                    0.769_230_77f32
                } else {
                    1.0
                };
                let num_bands_1 = lrintf(half_bands * invwarp * (k2 as f32 / k1 as f32).log2()) * 2;
                if num_bands_1 <= 0 {
                    return false;
                }
                let nb1 = num_bands_1 as usize;
                let mut vk1 = make_bands(k1, k2, nb1);
                // Cannot fail: `num_bands_1 > 0` was checked above, so `vk1` is non-empty.
                let vdk1_min = *vk1.iter().min().unwrap();
                if vdk1_min < vdk0_max {
                    vk1.sort_unstable();
                    let change = (vdk0_max - vk1[0]).min((vk1[nb1 - 1] - vk1[0]) >> 1);
                    vk1[0] += change;
                    vk1[nb1 - 1] -= change;
                }
                vk1.sort_unstable();
                let mut vk1c = vec![k1; nb1 + 1];
                for k in 1..=nb1 {
                    if vk1[k - 1] <= 0 {
                        return false;
                    }
                    vk1c[k] = vk1c[k - 1] + vk1[k - 1];
                }
                let n_master = nb0 + nb1;
                if n_master > 48 || sp.xover_band as usize >= n_master {
                    return false;
                }
                self.f_master[..=nb0].copy_from_slice(&vk0c);
                self.f_master[nb0 + 1..=n_master].copy_from_slice(&vk1c[1..]);
                self.n_master = n_master;
            } else {
                if sp.xover_band as usize >= nb0 {
                    return false;
                }
                self.f_master[..=nb0].copy_from_slice(&vk0c);
                self.n_master = nb0;
            }
        }
        true
    }

    fn calc_patches(&mut self) -> bool {
        let (mut last_k, mut last_msb) = (-1i64, -1i64);
        let mut sb: i32;
        let k0 = self.k[0] as i32;
        let mut msb = k0;
        let mut usb = self.kx[1] as i32;
        let goal_sb = (((1000u32 << 11) + (self.sample_rate >> 1)) / self.sample_rate) as i32;
        let top = (self.kx[1] + self.m[1]) as i32;
        self.num_patches = 0;
        let mut k = if goal_sb < top {
            let mut k = 0;
            while self.f_master[k] < goal_sb {
                k += 1;
            }
            k
        } else {
            self.n_master
        };
        loop {
            let mut odd;
            if k as i64 == last_k && i64::from(msb) == last_msb {
                return false;
            }
            last_k = k as i64;
            last_msb = i64::from(msb);
            let mut i = k as i64;
            loop {
                sb = self.f_master[i as usize];
                odd = (sb + k0) & 1;
                i -= 1;
                if (sb <= k0 - 1 + msb - odd) || i < 0 {
                    break;
                }
            }
            if self.num_patches > 5 {
                return false;
            }
            let nsub = (sb - usb).max(0);
            self.patch_num_subbands[self.num_patches] = nsub as usize;
            self.patch_start_subband[self.num_patches] = (k0 - odd - nsub).max(0) as usize;
            if nsub > 0 {
                usb = sb;
                msb = sb;
                self.num_patches += 1;
            } else {
                msb = self.kx[1] as i32;
            }
            if self.f_master[k] - sb < 3 {
                k = self.n_master;
            }
            if sb == top {
                break;
            }
        }
        if self.num_patches > 1 && self.patch_num_subbands[self.num_patches - 1] < 3 {
            self.num_patches -= 1;
        }
        true
    }

    fn make_f_tablelim(&mut self) {
        if self.bs_limiter_bands > 0 {
            let warped =
                [1.327_151_8f32, 1.185_092_8, 1.119_871_6][self.bs_limiter_bands as usize - 1];
            let np = self.num_patches;
            let mut borders = [0usize; 7];
            borders[0] = self.kx[1];
            for k in 1..=np {
                borders[k] = borders[k - 1] + self.patch_num_subbands[k - 1];
            }
            let mut lim: Vec<usize> = self.f_tablelow[..=self.n[0]].to_vec();
            if np > 1 {
                lim.extend_from_slice(&borders[1..np]);
            }
            lim.sort_unstable();
            let is_border = |v: usize| borders[..=np].contains(&v);
            // Merge bands narrower than the limiter resolution, keeping patch
            // borders where possible.
            let mut n_lim = (self.n[0] + np).saturating_sub(1);
            let (mut out, mut inp) = (0usize, 1usize);
            while out < n_lim {
                if lim[inp] as f32 >= lim[out] as f32 * warped {
                    out += 1;
                    lim[out] = lim[inp];
                    inp += 1;
                } else if lim[inp] == lim[out] || !is_border(lim[inp]) {
                    inp += 1;
                    n_lim -= 1;
                } else if !is_border(lim[out]) {
                    lim[out] = lim[inp];
                    inp += 1;
                    n_lim -= 1;
                } else {
                    out += 1;
                    lim[out] = lim[inp];
                    inp += 1;
                }
            }
            self.f_tablelim[..=n_lim].copy_from_slice(&lim[..=n_lim]);
            self.n_lim = n_lim;
        } else {
            self.f_tablelim[0] = self.f_tablelow[0];
            self.f_tablelim[1] = self.f_tablelow[self.n[0]];
            self.n_lim = 1;
        }
    }

    fn make_f_derived(&mut self) -> bool {
        let xover = self.spectrum.xover_band as usize;
        self.n[1] = self.n_master - xover;
        self.n[0] = (self.n[1] + 1) >> 1;
        for k in 0..=self.n[1] {
            self.f_tablehigh[k] = self.f_master[xover + k] as usize;
        }
        self.m[1] = self.f_tablehigh[self.n[1]] - self.f_tablehigh[0];
        self.kx[1] = self.f_tablehigh[0];
        if self.kx[1] + self.m[1] > 64 || self.kx[1] > 32 || self.kx[1] == 0 {
            return false;
        }
        self.f_tablelow[0] = self.f_tablehigh[0];
        let odd = self.n[1] & 1;
        for k in 1..=self.n[0] {
            self.f_tablelow[k] = self.f_tablehigh[2 * k - odd];
        }
        let nq = lrintf(
            self.spectrum.noise_bands as f32 * (self.k[2] as f32 / self.kx[1] as f32).log2(),
        )
        .max(1);
        if nq > 5 {
            self.n_q = 1;
            return false;
        }
        self.n_q = nq as usize;
        self.f_tablenoise[0] = self.f_tablelow[0];
        let mut temp = 0usize;
        for k in 1..=self.n_q {
            temp += (self.n[0] - temp) / (self.n_q + 1 - k);
            self.f_tablenoise[k] = self.f_tablelow[temp];
        }
        if !self.calc_patches() {
            return false;
        }
        self.make_f_tablelim();
        self.data[0].f_indexnoise = 0;
        self.data[1].f_indexnoise = 0;
        true
    }

    fn sbr_reset(&mut self) {
        if !(self.make_f_master() && self.make_f_derived()) {
            self.turnoff();
        }
    }
}

// ---------------------------------------------------------------------------
// Bitstream (§4.4.2.8).
// ---------------------------------------------------------------------------

impl SbrChannelState {
    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_header(&mut self, r: &mut BitReader) -> Result<()> {
        self.start = true;
        self.ready_for_dequant = false;
        let old = self.spectrum;
        let old_lim = self.bs_limiter_bands;
        self.bs_amp_res_header = r.read_bool()?;
        let mut sp = Spectrum {
            start_freq: r.read_i32(4)?,
            stop_freq: r.read_i32(4)?,
            xover_band: r.read_i32(3)?,
            ..old
        };
        r.skip(2)?;
        let extra1 = r.read_bool()?;
        let extra2 = r.read_bool()?;
        if extra1 {
            sp.freq_scale = r.read_i32(2)?;
            sp.alter_scale = r.read_i32(1)?;
            sp.noise_bands = r.read_i32(2)?;
        } else {
            sp.freq_scale = 2;
            sp.alter_scale = 1;
            sp.noise_bands = 2;
        }
        self.spectrum = sp;
        if sp != old {
            self.reset = true;
        }
        if extra2 {
            self.bs_limiter_bands = r.read_i32(2)?;
            self.bs_limiter_gains = r.read_bits(2)? as usize;
            self.bs_interpol_freq = r.read_bool()?;
            self.bs_smoothing_mode = r.read_bool()?;
        } else {
            self.bs_limiter_bands = 2;
            self.bs_limiter_gains = 2;
            self.bs_interpol_freq = true;
            self.bs_smoothing_mode = true;
        }
        if self.bs_limiter_bands != old_lim && !self.reset {
            self.make_f_tablelim();
        }
        Ok(())
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_grid(&mut self, r: &mut BitReader, ch: usize, num_time_slots: usize) -> Result<bool> {
        const CEIL_LOG2: [u32; 6] = [0, 1, 2, 2, 3, 3];
        let d = &mut self.data[ch];
        let mut bs_pointer = 0usize;
        let mut abs_bord_trail = num_time_slots;
        let bs_num_env_old = d.bs_num_env;
        d.bs_freq_res[0] = d.bs_freq_res[d.bs_num_env];
        d.bs_amp_res = self.bs_amp_res_header;
        d.t_env_num_env_old = d.t_env[bs_num_env_old];
        let class = r.read_bits(2)?;
        // Relative borders count back from the trailing border; an underflow
        // is caught by the monotonicity check below.
        let mut t_env = d.t_env.map(sx64);
        let n = match class {
            FIXFIX => {
                let n = 1usize << r.read_bits(2)?;
                if n > 5 {
                    return Ok(false);
                }
                if n == 1 {
                    d.bs_amp_res = false;
                }
                t_env[0] = 0;
                t_env[n] = sx64(abs_bord_trail);
                let step = sx64((abs_bord_trail + (n >> 1)) / n);
                for i in 0..n - 1 {
                    t_env[i + 1] = t_env[i] + step;
                }
                d.bs_freq_res[1] = r.read_u8(1)?;
                for i in 1..n {
                    d.bs_freq_res[i + 1] = d.bs_freq_res[1];
                }
                n
            }
            1 => {
                abs_bord_trail += r.read_bits(2)? as usize;
                let num_rel_trail = r.read_bits(2)? as usize;
                let n = num_rel_trail + 1;
                t_env[0] = 0;
                t_env[n] = sx64(abs_bord_trail);
                for i in 0..num_rel_trail {
                    t_env[n - 1 - i] = t_env[n - i] - 2 * i64::from(r.read_bits(2)?) - 2;
                }
                bs_pointer = r.read_bits(CEIL_LOG2[n])? as usize;
                for i in 0..n {
                    d.bs_freq_res[n - i] = r.read_u8(1)?;
                }
                n
            }
            VARFIX => {
                t_env[0] = i64::from(r.read_bits(2)?);
                let num_rel_lead = r.read_bits(2)? as usize;
                let n = num_rel_lead + 1;
                t_env[n] = sx64(abs_bord_trail);
                for i in 0..num_rel_lead {
                    t_env[i + 1] = t_env[i] + 2 * i64::from(r.read_bits(2)?) + 2;
                }
                bs_pointer = r.read_bits(CEIL_LOG2[n])? as usize;
                for i in 0..n {
                    d.bs_freq_res[i + 1] = r.read_u8(1)?;
                }
                n
            }
            _ => {
                t_env[0] = i64::from(r.read_bits(2)?);
                abs_bord_trail += r.read_bits(2)? as usize;
                let num_rel_lead = r.read_bits(2)? as usize;
                let num_rel_trail = r.read_bits(2)? as usize;
                let n = num_rel_lead + num_rel_trail + 1;
                if n > 5 {
                    return Ok(false);
                }
                t_env[n] = sx64(abs_bord_trail);
                for i in 0..num_rel_lead {
                    t_env[i + 1] = t_env[i] + 2 * i64::from(r.read_bits(2)?) + 2;
                }
                for i in 0..num_rel_trail {
                    t_env[n - 1 - i] = t_env[n - i] - 2 * i64::from(r.read_bits(2)?) - 2;
                }
                bs_pointer = r.read_bits(CEIL_LOG2[n])? as usize;
                for i in 0..n {
                    d.bs_freq_res[i + 1] = r.read_u8(1)?;
                }
                n
            }
        };
        if bs_pointer > n + 1 {
            return Ok(false);
        }
        for i in 1..=n {
            if t_env[i - 1] >= t_env[i] || t_env[i - 1] < 0 {
                return Ok(false);
            }
        }
        for (dst, &src) in d.t_env.iter_mut().zip(&t_env) {
            *dst = ux(src.max(0));
        }
        d.bs_num_env = n;
        d.bs_num_noise = usize::from(n > 1) + 1;
        d.t_q[0] = d.t_env[0];
        d.t_q[d.bs_num_noise] = d.t_env[n];
        if d.bs_num_noise > 1 {
            let idx = if class == FIXFIX {
                n >> 1
            } else if class & 1 == 1 {
                n - bs_pointer.saturating_sub(1).max(1)
            } else if bs_pointer == 0 {
                1
            } else if bs_pointer == 1 {
                n - 1
            } else {
                bs_pointer - 1
            };
            d.t_q[1] = d.t_env[idx];
        }
        d.e_a[0] = -i32::from(d.e_a[1] != sx32(bs_num_env_old));
        d.e_a[1] = -1;
        if class & 1 == 1 && bs_pointer != 0 {
            d.e_a[1] = sx32(n + 1 - bs_pointer);
        } else if class == VARFIX && bs_pointer > 1 {
            d.e_a[1] = sx32(bs_pointer) - 1;
        }
        Ok(true)
    }

    fn copy_grid(&mut self) {
        let [src, dst] = &mut self.data;
        dst.bs_freq_res[0] = dst.bs_freq_res[dst.bs_num_env];
        dst.t_env_num_env_old = dst.t_env[dst.bs_num_env];
        dst.e_a[0] = -i32::from(dst.e_a[1] != dst.bs_num_env as i32);
        dst.bs_freq_res[1..].copy_from_slice(&src.bs_freq_res[1..]);
        dst.t_env = src.t_env;
        dst.t_q = src.t_q;
        dst.bs_num_env = src.bs_num_env;
        dst.bs_amp_res = src.bs_amp_res;
        dst.bs_num_noise = src.bs_num_noise;
        dst.e_a[1] = src.e_a[1];
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_dtdf(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let d = &mut self.data[ch];
        for i in 0..d.bs_num_env {
            d.bs_df_env[i] = r.read_bool()?;
        }
        for i in 0..d.bs_num_noise {
            d.bs_df_noise[i] = r.read_bool()?;
        }
        Ok(())
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_invf(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let n_q = self.n_q;
        let d = &mut self.data[ch];
        d.bs_invf_mode[1] = d.bs_invf_mode[0];
        for i in 0..n_q {
            d.bs_invf_mode[0][i] = r.read_u8(2)?;
        }
        Ok(())
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_envelope(&mut self, r: &mut BitReader, ch: usize) -> Result<bool> {
        let b = books();
        let coupled = self.bs_coupling && ch == 1;
        let delta = if coupled { 2 } else { 1 };
        let odd = self.n[1] & 1;
        let n = self.n;
        let d = &mut self.data[ch];
        let (bits, t_huff, f_huff) = match (coupled, d.bs_amp_res) {
            (true, true) => (5, &b.bal_3_0_t, &b.bal_3_0_f),
            (true, false) => (6, &b.bal_1_5_t, &b.bal_1_5_f),
            (false, true) => (6, &b.env_3_0_t, &b.env_3_0_f),
            (false, false) => (7, &b.env_1_5_t, &b.env_1_5_f),
        };
        for i in 0..d.bs_num_env {
            let res = d.bs_freq_res[i + 1] as usize;
            if d.bs_df_env[i] {
                for j in 0..n[res] {
                    // Map to the previous envelope's resolution.
                    let k = if d.bs_freq_res[i + 1] == d.bs_freq_res[i] {
                        j
                    } else if res == 1 {
                        (j + odd) >> 1
                    } else if j == 0 {
                        0
                    } else {
                        2 * j - odd
                    };
                    let v = d.env_facs_q[i][k] + delta * t_huff.decode(r)?;
                    if !(0..=127).contains(&v) {
                        return Ok(false);
                    }
                    d.env_facs_q[i + 1][j] = v;
                }
            } else {
                d.env_facs_q[i + 1][0] = delta * r.read_i32(bits)?;
                for j in 1..n[res] {
                    let v = d.env_facs_q[i + 1][j - 1] + delta * f_huff.decode(r)?;
                    if !(0..=127).contains(&v) {
                        return Ok(false);
                    }
                    d.env_facs_q[i + 1][j] = v;
                }
            }
        }
        d.env_facs_q[0] = d.env_facs_q[d.bs_num_env];
        Ok(true)
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_noise(&mut self, r: &mut BitReader, ch: usize) -> Result<bool> {
        let b = books();
        let coupled = self.bs_coupling && ch == 1;
        let delta = if coupled { 2 } else { 1 };
        let n_q = self.n_q;
        let d = &mut self.data[ch];
        let (t_huff, f_huff) = if coupled {
            (&b.noise_bal_t, &b.bal_3_0_f)
        } else {
            (&b.noise_t, &b.env_3_0_f)
        };
        for i in 0..d.bs_num_noise {
            if d.bs_df_noise[i] {
                for j in 0..n_q {
                    let v = d.noise_facs_q[i][j] + delta * t_huff.decode(r)?;
                    if !(0..=30).contains(&v) {
                        return Ok(false);
                    }
                    d.noise_facs_q[i + 1][j] = v;
                }
            } else {
                d.noise_facs_q[i + 1][0] = delta * r.read_i32(5)?;
                for j in 1..n_q {
                    let v = d.noise_facs_q[i + 1][j - 1] + delta * f_huff.decode(r)?;
                    if !(0..=30).contains(&v) {
                        return Ok(false);
                    }
                    d.noise_facs_q[i + 1][j] = v;
                }
            }
        }
        d.noise_facs_q[0] = d.noise_facs_q[d.bs_num_noise];
        Ok(true)
    }

    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_harmonics(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let n1 = self.n[1];
        let d = &mut self.data[ch];
        d.bs_add_harmonic_flag = r.read_bool()?;
        if d.bs_add_harmonic_flag {
            for i in 0..n1 {
                d.bs_add_harmonic[i] = r.read_bool()?;
            }
        }
        Ok(())
    }

    /// `sbr_data()`; Ok(false) = invalid data (SBR turns off).
    #[warn(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn read_data(
        &mut self,
        r: &mut BitReader,
        id_aac: u8,
        nts: usize,
        ps_allowed: bool,
    ) -> Result<bool> {
        self.id_aac = id_aac;
        self.ready_for_dequant = true;
        if id_aac == TYPE_SCE || id_aac == TYPE_CCE {
            if r.read_bool()? {
                r.skip(4)?; // bs_reserved
            }
            if !self.read_grid(r, 0, nts)? {
                return Ok(false);
            }
            self.read_dtdf(r, 0)?;
            self.read_invf(r, 0)?;
            if !self.read_envelope(r, 0)? || !self.read_noise(r, 0)? {
                return Ok(false);
            }
            self.read_harmonics(r, 0)?;
        } else if id_aac == TYPE_CPE {
            if r.read_bool()? {
                r.skip(8)?; // bs_reserved
            }
            self.bs_coupling = r.read_bool()?;
            if self.bs_coupling {
                if !self.read_grid(r, 0, nts)? {
                    return Ok(false);
                }
                self.copy_grid();
                self.read_dtdf(r, 0)?;
                self.read_dtdf(r, 1)?;
                self.read_invf(r, 0)?;
                self.data[1].bs_invf_mode[1] = self.data[1].bs_invf_mode[0];
                self.data[1].bs_invf_mode[0] = self.data[0].bs_invf_mode[0];
                for ch in 0..2 {
                    if !self.read_envelope(r, ch)? || !self.read_noise(r, ch)? {
                        return Ok(false);
                    }
                }
            } else {
                if !self.read_grid(r, 0, nts)? || !self.read_grid(r, 1, nts)? {
                    return Ok(false);
                }
                self.read_dtdf(r, 0)?;
                self.read_dtdf(r, 1)?;
                self.read_invf(r, 0)?;
                self.read_invf(r, 1)?;
                if !self.read_envelope(r, 0)? || !self.read_envelope(r, 1)? {
                    return Ok(false);
                }
                if !self.read_noise(r, 0)? || !self.read_noise(r, 1)? {
                    return Ok(false);
                }
            }
            self.read_harmonics(r, 0)?;
            self.read_harmonics(r, 1)?;
        } else {
            return Ok(false);
        }
        if r.read_bool()? {
            // bs_extended_data: sbr_extension() elements (PS is id 2).
            let mut cnt = i64::from(r.read_bits(4)?);
            if cnt == 15 {
                cnt += i64::from(r.read_bits(8)?);
            }
            let mut bits_left = cnt * 8;
            while bits_left > 7 {
                bits_left -= 2;
                let id = r.read_bits(2)?;
                if id == 2 && ps_allowed {
                    let ps = self
                        .ps
                        .get_or_insert_with(|| Box::new(super::ps::PsState::new()));
                    bits_left -= sx64(ps.read_data(r, ux(bits_left), 2 * nts));
                } else {
                    r.skip(ux(bits_left))?;
                    bits_left = 0;
                }
            }
            if bits_left > 0 {
                r.skip(ux(bits_left))?;
            }
        }
        Ok(true)
    }

    /// `sbr_extension_data()` from a fill element payload (after its 4-bit
    /// extension type): `bits` payload bits, `crc` = `EXT_SBR_DATA_CRC`.
    #[allow(clippy::too_many_arguments)]
    fn decode_extension(
        &mut self,
        payload: &[u8],
        bits: usize,
        crc: bool,
        id_aac: u8,
        nts: usize,
        ps_allowed: bool,
        rate: u32,
    ) {
        if self.sample_rate == 0 {
            self.sample_rate = rate;
        }
        let mut r = BitReader::new(payload);
        self.reset = false;
        let res = (|| -> Result<bool> {
            if crc {
                r.skip(10)?; // bs_sbr_crc_bits
            }
            self.kx[0] = self.kx[1];
            self.m[0] = self.m[1];
            self.kx_and_m_pushed = true;
            if r.read_bool()? {
                self.read_header(&mut r)?;
            }
            if self.reset {
                self.sbr_reset();
            }
            if self.start {
                return self.read_data(&mut r, id_aac, nts, ps_allowed);
            }
            Ok(true)
        })();
        match res {
            Ok(true) if r.position() <= bits => {}
            _ => self.turnoff(),
        }
    }
}

// ---------------------------------------------------------------------------
// Processing (§4.6.18.5-4.6.18.7).
// ---------------------------------------------------------------------------

#[inline]
fn exp2i(x: i32) -> f32 {
    2f32.powi(x)
}

/// 2^(q/2) for the 1.5 dB resolution: the odd half-step is √2, applied in double.
#[inline]
fn exp2_half(q: i32, base: i32) -> f32 {
    let odd = if q & 1 == 1 {
        std::f64::consts::SQRT_2
    } else {
        1.0
    };
    (f64::from(exp2i((q >> 1) + base)) * odd) as f32
}

impl SbrChannelState {
    fn dequant(&mut self, id_aac: u8) {
        let n = self.n;
        let n_q = self.n_q;
        if id_aac == TYPE_CPE && self.bs_coupling {
            let amp = self.data[0].bs_amp_res;
            let pan_offset = if amp { 12 } else { 24 };
            let [d0, d1] = &mut self.data;
            for e in 1..=d0.bs_num_env {
                for k in 0..n[d0.bs_freq_res[e] as usize] {
                    let (q0, q1) = (d0.env_facs_q[e][k], d1.env_facs_q[e][k]);
                    let (mut t1, t2) = if amp {
                        (exp2i(q0 + 7), exp2i(pan_offset - q1))
                    } else {
                        (exp2_half(q0, 7), exp2_half(pan_offset - q1, 0))
                    };
                    if t1 > 1e20 {
                        t1 = 1.0;
                    }
                    let fac = t1 / (1.0 + t2);
                    d0.env_facs[e][k] = fac;
                    d1.env_facs[e][k] = fac * t2;
                }
            }
            for e in 1..=d0.bs_num_noise {
                for k in 0..n_q {
                    let t1 = exp2i(NOISE_FLOOR_OFFSET - d0.noise_facs_q[e][k] + 1);
                    let t2 = exp2i(12 - d1.noise_facs_q[e][k]);
                    let fac = t1 / (1.0 + t2);
                    d0.noise_facs[e][k] = fac;
                    d1.noise_facs[e][k] = fac * t2;
                }
            }
        } else {
            let nch = usize::from(id_aac == TYPE_CPE) + 1;
            for d in self.data.iter_mut().take(nch) {
                for e in 1..=d.bs_num_env {
                    for k in 0..n[d.bs_freq_res[e] as usize] {
                        let q = d.env_facs_q[e][k];
                        let v = if d.bs_amp_res {
                            exp2i(q + 6)
                        } else {
                            exp2_half(q, 6)
                        };
                        d.env_facs[e][k] = if v > 1e20 { 1.0 } else { v };
                    }
                }
                for e in 1..=d.bs_num_noise {
                    for k in 0..n_q {
                        d.noise_facs[e][k] = exp2i(NOISE_FLOOR_OFFSET - d.noise_facs_q[e][k]);
                    }
                }
            }
        }
    }
}

/// Scratch shared by one element's processing.
#[derive(Clone)]
struct Work {
    x_low: Vec<[Cpx; 40]>,
    /// Rows of `x_low` at and above this are all zero (see `lf_gen`).
    x_low_rows: usize,
    x_high: Vec<[Cpx; 40]>,
    alpha0: [Cpx; 64],
    alpha1: [Cpx; 64],
    e_origmapped: [[f32; 48]; 7],
    q_mapped: [[f32; 48]; 7],
    s_mapped: [[bool; 48]; 7],
    e_curr: [[f32; 48]; 7],
    q_m: [[f32; 48]; 7],
    s_m: [[f32; 48]; 7],
    gain: [[f32; 48]; 7],
}

impl Work {
    fn new() -> Self {
        Self {
            x_low: vec![[[0.0; 2]; 40]; 32],
            x_low_rows: 0,
            x_high: vec![[[0.0; 2]; 40]; 64],
            alpha0: [[0.0; 2]; 64],
            alpha1: [[0.0; 2]; 64],
            e_origmapped: [[0.0; 48]; 7],
            q_mapped: [[0.0; 48]; 7],
            s_mapped: [[false; 48]; 7],
            e_curr: [[0.0; 48]; 7],
            q_m: [[0.0; 48]; 7],
            s_m: [[0.0; 48]; 7],
            gain: [[0.0; 48]; 7],
        }
    }
}

/// Covariance-method LPC of order 2 per low band (§4.6.18.6.2).
fn hf_inverse_filter(
    x_low: &[[Cpx; 40]],
    k0: usize,
    alpha0: &mut [Cpx; 64],
    alpha1: &mut [Cpx; 64],
) {
    // The window sums of every band first: eight bands per AVX pass where the
    // CPU has it (each lane one band's own sequential sums), the rest scalar.
    let mut sums = [[0f32; 5]; 64];
    let k0 = k0.min(64).min(x_low.len());
    // `k`: the bands the AVX pass covered.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let k = {
        let mut k = 0;
        if std::is_x86_feature_detected!("avx") {
            while k + 8 <= k0 {
                let (rows, out) = (&x_low[k..k + 8], &mut sums[k..k + 8]);
                // SAFETY: AVX detected just above; `rows` and `out` are exactly
                // the eight entries `hf_sums_avx` reads and writes.
                unsafe { hf_sums_avx(rows, out) };
                k += 8;
            }
        }
        k
    };
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let k = 0;
    for (x, out) in x_low[k..k0].iter().zip(&mut sums[k..k0]) {
        *out = hf_sums_scalar(x);
    }
    for k in 0..k0 {
        let x = &x_low[k];
        let [r0, r1, i1, r2, i2] = sums[k];
        // phi(i, j) over the window, in the standard's notation.
        let phi01 = [
            r2 + x[0][0] * x[2][0] + x[0][1] * x[2][1],
            i2 + x[0][0] * x[2][1] - x[0][1] * x[2][0],
        ];
        let phi22 = r0 + x[0][0] * x[0][0] + x[0][1] * x[0][1];
        let phi11 = r0 + x[38][0] * x[38][0] + x[38][1] * x[38][1];
        let phi12 = [
            r1 + x[0][0] * x[1][0] + x[0][1] * x[1][1],
            i1 + x[0][0] * x[1][1] - x[0][1] * x[1][0],
        ];
        let phi00 = [
            r1 + x[38][0] * x[39][0] + x[38][1] * x[39][1],
            i1 + x[38][0] * x[39][1] - x[38][1] * x[39][0],
        ];

        (alpha0[k], alpha1[k]) = solve_predictor(phi00, phi01, phi11, phi12, phi22);
    }
}

/// Solve the two-lag predictor from its complex covariance entries.
fn solve_predictor(phi00: Cpx, phi01: Cpx, phi11: f32, phi12: Cpx, phi22: f32) -> (Cpx, Cpx) {
    let dk = phi22 * phi11 - (phi12[0] * phi12[0] + phi12[1] * phi12[1]) / 1.000_001;
    let a1 = if dk == 0.0 {
        [0.0, 0.0]
    } else {
        let tr = phi00[0] * phi12[0] - phi00[1] * phi12[1] - phi01[0] * phi11;
        let ti = phi00[0] * phi12[1] + phi00[1] * phi12[0] - phi01[1] * phi11;
        [tr / dk, ti / dk]
    };
    let a0 = if phi11 == 0.0 {
        [0.0, 0.0]
    } else {
        let tr = phi00[0] + a1[0] * phi12[0] + a1[1] * phi12[1];
        let ti = phi00[1] + a1[1] * phi12[0] - a1[0] * phi12[1];
        [-tr / phi11, -ti / phi11]
    };
    if a1[0] * a1[0] + a1[1] * a1[1] >= 16.0 || a0[0] * a0[0] + a0[1] * a0[1] >= 16.0 {
        ([0.; 2], [0.; 2])
    } else {
        (a0, a1)
    }
}

/// Accumulate the two real power terms and the four cross-product lanes
/// separately. Nearly tonal bands can have a near-singular covariance matrix.
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave")
)]
unsafe fn reference_predictors(
    precision: crate::he_transform::HePrecision,
    rows: &[[Cpx; 40]; 32],
    limit: usize,
    alpha0: &mut [Cpx; 64],
    alpha1: &mut [Cpx; 64],
) {
    use fearless_simd::{f32x8, prelude::*};
    // Each lane carries one band through the same ordered recurrence. W points
    // come in rows of 40; loading two future slots once keeps both lags live.
    let limit = limit.min(rows.len());
    for (index, group) in rows.chunks_exact(8).take(limit.div_ceil(8)).enumerate() {
        let base = index * 8;
        let take = (limit - base).min(8);
        let load = |i: usize| {
            let re = f32x8::from_fn(precision.simd(), |lane| group[lane][i][0]);
            let im = f32x8::from_fn(precision.simd(), |lane| group[lane][i][1]);
            (re, im)
        };
        let (r0, i0) = load(0);
        let (r1, i1) = load(1);
        let (mut re, mut im) = load(2);
        let (mut next, mut ni) = load(3);
        let mut power = [r1 * r1, i1 * i1];
        let mut one = [r1 * re, i1 * im, r1 * im, i1 * re];
        let mut two = [
            r0 * re + r1 * next,
            i0 * im + i1 * ni,
            r0 * im + r1 * ni,
            i0 * re + i1 * next,
        ];
        for i in 2..38 {
            let (last, li) = load(i + 2);
            power[0] += re * re;
            power[1] += im * im;
            one[0] += re * next;
            one[1] += im * ni;
            one[2] += re * ni;
            one[3] += im * next;
            two[0] += re * last;
            two[1] += im * li;
            two[2] += re * li;
            two[3] += im * last;
            (re, im, next, ni) = (next, ni, last, li);
        }
        let phi01 = [two[0] + two[1], two[2] - two[3]];
        let phi22 = (power[0] + r0 * r0) + (power[1] + i0 * i0);
        let phi11 = (power[0] + re * re) + (power[1] + im * im);
        let phi12 = [
            (one[0] + r0 * r1) + (one[1] + i0 * i1),
            (one[2] + r0 * i1) - (one[3] + i0 * r1),
        ];
        let phi00 = [
            (one[0] + re * next) + (one[1] + im * ni),
            (one[2] + re * ni) - (one[3] + im * next),
        ];
        for k in base..base + take {
            let l = k - base;
            (alpha0[k], alpha1[k]) = solve_predictor(
                [phi00[0][l], phi00[1][l]],
                [phi01[0][l], phi01[1][l]],
                phi11[l],
                [phi12[0][l], phi12[1][l]],
                phi22[l],
            );
        }
    }
}

/// One band's covariance window sums `[r0, r1, i1, r2, i2]`: `Σ x[i]·x[i]*`,
/// `Σ x[i]·x[i+1]*` (real and imaginary) and `Σ x[i]·x[i+2]*` over
/// `i = 1..38`, accumulated in that order (the scalar oracle of
/// [`hf_sums_avx`]).
#[inline]
fn hf_sums_scalar(x: &[Cpx; 40]) -> [f32; 5] {
    let (mut r0, mut r1, mut i1, mut r2, mut i2) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for i in 1..38 {
        r0 += x[i][0] * x[i][0] + x[i][1] * x[i][1];
        r1 += x[i][0] * x[i + 1][0] + x[i][1] * x[i + 1][1];
        i1 += x[i][0] * x[i + 1][1] - x[i][1] * x[i + 1][0];
        r2 += x[i][0] * x[i + 2][0] + x[i][1] * x[i + 2][1];
        i2 += x[i][0] * x[i + 2][1] - x[i][1] * x[i + 2][0];
    }
    [r0, r1, i1, r2, i2]
}

/// AVX twin of [`hf_sums_scalar`] for eight bands at once: lane `l` carries
/// band `LANE_BAND[l]`, whose slot `i` is gathered from its row, so every lane
/// performs exactly that band's scalar sequence (the same two products, one
/// sum or difference and one accumulation per step, no FMA, no reordering
/// across steps). Bit-identical (`hf_sums_avx_matches_scalar`). Slots
/// `i + 1` and `i + 2` are carried in registers, so each step gathers one.
///
/// # Safety
/// AVX must be available; `rows.len() >= 8` and `out.len() >= 8`. Reads
/// `rows[r][i]` for `r < 8`, `i < 40`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn hf_sums_avx(rows: &[[Cpx; 40]], out: &mut [[f32; 5]]) {
    use std::arch::x86_64::*;
    /// The band each lane holds after the even/odd split below.
    const LANE_BAND: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
    debug_assert!(rows.len() >= 8 && out.len() >= 8);
    let base = rows.as_ptr().cast::<u8>();
    // Slot `i` of all eight bands as (re, im) vectors; a row is 40 complex
    // values of 8 bytes, read with unaligned 64-bit loads (`Cpx` is only
    // 4-aligned).
    let slot = |i: usize| {
        let pair = |a: usize, b: usize| {
            _mm_castsi128_ps(_mm_unpacklo_epi64(
                _mm_loadu_si64(base.add(8 * (40 * a + i))),
                _mm_loadu_si64(base.add(8 * (40 * b + i))),
            ))
        };
        let lo = _mm256_set_m128(pair(2, 3), pair(0, 1));
        let hi = _mm256_set_m128(pair(6, 7), pair(4, 5));
        (
            _mm256_shuffle_ps::<0b10_00_10_00>(lo, hi),
            _mm256_shuffle_ps::<0b11_01_11_01>(lo, hi),
        )
    };
    let z = _mm256_setzero_ps();
    let (mut r0, mut r1, mut i1, mut r2, mut i2) = (z, z, z, z, z);
    let (mut a, mut b, mut c) = (slot(1), slot(2), slot(3));
    for i in 1..38 {
        r0 = _mm256_add_ps(
            r0,
            _mm256_add_ps(_mm256_mul_ps(a.0, a.0), _mm256_mul_ps(a.1, a.1)),
        );
        r1 = _mm256_add_ps(
            r1,
            _mm256_add_ps(_mm256_mul_ps(a.0, b.0), _mm256_mul_ps(a.1, b.1)),
        );
        i1 = _mm256_add_ps(
            i1,
            _mm256_sub_ps(_mm256_mul_ps(a.0, b.1), _mm256_mul_ps(a.1, b.0)),
        );
        r2 = _mm256_add_ps(
            r2,
            _mm256_add_ps(_mm256_mul_ps(a.0, c.0), _mm256_mul_ps(a.1, c.1)),
        );
        i2 = _mm256_add_ps(
            i2,
            _mm256_sub_ps(_mm256_mul_ps(a.0, c.1), _mm256_mul_ps(a.1, c.0)),
        );
        if i + 3 < 40 {
            (a, b, c) = (b, c, slot(i + 3));
        }
    }
    let mut lanes = [[0f32; 8]; 5];
    for (dst, v) in lanes.iter_mut().zip([r0, r1, i1, r2, i2]) {
        _mm256_storeu_ps(dst.as_mut_ptr(), v);
    }
    for (l, &band) in LANE_BAND.iter().enumerate() {
        out[band] = [
            lanes[0][l],
            lanes[1][l],
            lanes[2][l],
            lanes[3][l],
            lanes[4][l],
        ];
    }
}

#[inline]
fn sum_square(row: &[Cpx; 40], lo: usize, hi: usize) -> f32 {
    let (mut s0, mut s1) = (0f32, 0f32);
    let mut i = lo;
    while i + 1 < hi {
        s0 += row[i][0] * row[i][0];
        s1 += row[i][1] * row[i][1];
        s0 += row[i + 1][0] * row[i + 1][0];
        s1 += row[i + 1][1] * row[i + 1][1];
        i += 2;
    }
    if i < hi {
        s0 += row[i][0] * row[i][0];
        s1 += row[i][1] * row[i][1];
    }
    s0 + s1
}

impl SbrChannelState {
    fn chirp(&mut self, ch: usize) {
        const BW_TAB: [f32; 4] = [0.0, 0.75, 0.9, 0.98];
        let n_q = self.n_q;
        let d = &mut self.data[ch];
        for i in 0..n_q {
            let mut nb = if d.bs_invf_mode[0][i] + d.bs_invf_mode[1][i] == 1 {
                0.6
            } else {
                BW_TAB[d.bs_invf_mode[0][i] as usize]
            };
            if nb < d.bw_array[i] {
                nb = 0.75 * nb + 0.25 * d.bw_array[i];
            } else {
                nb = 0.90625 * nb + 0.09375 * d.bw_array[i];
            }
            d.bw_array[i] = if nb < 0.015625 { 0.0 } else { nb };
        }
    }

    /// `X_low`: this frame's slots for bands < kx', plus 8 slots of the previous
    /// frame for bands < kx (the previous frame's crossover).
    fn lf_gen(&self, wk: &mut Work, ch: usize, buf_idx: usize, nts: usize) {
        let d = &self.data[ch];
        let i_f = 2 * nts;
        // Every element gets exactly one write, data or zero: in each row the
        // spans the copies below leave alone are zeroed, and rows past both
        // crossovers only if an earlier call left data there (`x_low_rows`).
        // A blanket zero fill of all 32x40 first was ~10 KB of memset per
        // channel per frame, most of it overwritten at once.
        let (kx0, kx1) = (self.kx[0], self.kx[1]);
        let live = kx0.max(kx1);
        let rows = live.max(wk.x_low_rows).min(wk.x_low.len());
        for (k, row) in wk.x_low[..rows].iter_mut().enumerate() {
            if k >= kx0 {
                row[..HF_GEN].fill([0.0; 2]);
            }
            if k >= kx1 {
                row[HF_GEN..i_f + HF_GEN].fill([0.0; 2]);
            }
            row[i_f + HF_GEN..].fill([0.0; 2]);
        }
        wk.x_low_rows = live;
        for k in 0..self.kx[1] {
            for i in HF_GEN..i_f + HF_GEN {
                wk.x_low[k][i] = d.w[buf_idx][i - HF_GEN][k];
            }
        }
        for k in 0..self.kx[0] {
            for i in 0..HF_GEN {
                wk.x_low[k][i] = d.w[1 - buf_idx][i + i_f - HF_GEN][k];
            }
        }
    }

    fn hf_gen(&self, wk: &mut Work, ch: usize) -> bool {
        let d = &self.data[ch];
        let mut g = 0usize;
        let mut k = self.kx[1];
        let (start, end) = (2 * d.t_env[0], 2 * d.t_env[d.bs_num_env]);
        for j in 0..self.num_patches {
            for x in 0..self.patch_num_subbands[j] {
                let p = self.patch_start_subband[j] + x;
                while g <= self.n_q && k >= self.f_tablenoise[g] {
                    g += 1;
                }
                if g == 0 {
                    return false;
                }
                g -= 1;
                let bw = d.bw_array[g];
                let (a0, a1) = (wk.alpha0[p], wk.alpha1[p]);
                let al = [a1[0] * bw * bw, a1[1] * bw * bw, a0[0] * bw, a0[1] * bw];
                // Borrowed, not copied: `let xl = wk.x_low[p]` moved a 320-byte
                // row per patched band through memcpy just to read it.
                let (xl, xh) = (&wk.x_low[p], &mut wk.x_high[k]);
                for i in start + ENV_ADJ..end + ENV_ADJ {
                    xh[i] = [
                        xl[i - 2][0] * al[0] - xl[i - 2][1] * al[1] + xl[i - 1][0] * al[2]
                            - xl[i - 1][1] * al[3]
                            + xl[i][0],
                        xl[i - 2][1] * al[0]
                            + xl[i - 2][0] * al[1]
                            + xl[i - 1][1] * al[2]
                            + xl[i - 1][0] * al[3]
                            + xl[i][1],
                    ];
                }
                k += 1;
            }
        }
        while k < self.m[1] + self.kx[1] {
            wk.x_high[k] = [[0.0; 2]; 40];
            k += 1;
        }
        true
    }

    fn mapping(&mut self, wk: &mut Work, ch: usize) -> bool {
        let kx = self.kx[1];
        let d = &mut self.data[ch];
        let e_a = d.e_a;
        for e in 1..8 {
            d.s_indexmapped[e] = [false; 48];
        }
        for e in 0..d.bs_num_env {
            let res = d.bs_freq_res[e + 1] as usize;
            let ilim = self.n[res];
            let table: &[usize] = if res == 1 {
                &self.f_tablehigh
            } else {
                &self.f_tablelow
            };
            if kx != table[0] {
                return false;
            }
            for i in 0..ilim {
                for m in table[i]..table[i + 1] {
                    wk.e_origmapped[e][m - kx] = d.env_facs[e + 1][i];
                }
            }
            let k = usize::from(d.bs_num_noise > 1 && d.t_env[e] >= d.t_q[1]);
            for i in 0..self.n_q {
                for m in self.f_tablenoise[i]..self.f_tablenoise[i + 1] {
                    wk.q_mapped[e][m - kx] = d.noise_facs[k + 1][i];
                }
            }
            if d.bs_add_harmonic_flag {
                for i in 0..self.n[1] {
                    let mid = (self.f_tablehigh[i] + self.f_tablehigh[i + 1]) >> 1;
                    d.s_indexmapped[e + 1][mid - kx] = d.bs_add_harmonic[i]
                        && (e as i32 >= e_a[1] || d.s_indexmapped[0][mid - kx]);
                }
            }
            for i in 0..ilim {
                let present = (table[i]..table[i + 1]).any(|m| d.s_indexmapped[e + 1][m - kx]);
                for m in table[i]..table[i + 1] {
                    wk.s_mapped[e][m - kx] = present;
                }
            }
        }
        d.s_indexmapped[0] = d.s_indexmapped[d.bs_num_env];
        true
    }

    fn env_estimate(&self, wk: &mut Work, ch: usize) {
        let d = &self.data[ch];
        let kx = self.kx[1];
        for e in 0..d.bs_num_env {
            let ilb = d.t_env[e] * 2 + ENV_ADJ;
            let iub = (d.t_env[e + 1] * 2 + ENV_ADJ).min(40);
            if self.bs_interpol_freq {
                let recip = 0.5f32 / (d.t_env[e + 1] - d.t_env[e]) as f32;
                for m in 0..self.m[1] {
                    wk.e_curr[e][m] = sum_square(&wk.x_high[m + kx], ilb, iub) * recip;
                }
            } else {
                let env_size = 2 * (d.t_env[e + 1] - d.t_env[e]);
                let res = d.bs_freq_res[e + 1] as usize;
                let table: &[usize] = if res == 1 {
                    &self.f_tablehigh
                } else {
                    &self.f_tablelow
                };
                for p in 0..self.n[res] {
                    let den = (env_size * (table[p + 1] - table[p])) as f32;
                    let mut sum = 0f32;
                    for k in table[p]..table[p + 1] {
                        sum += sum_square(&wk.x_high[k], ilb, iub);
                    }
                    sum /= den;
                    for k in table[p]..table[p + 1] {
                        wk.e_curr[e][k - kx] = sum;
                    }
                }
            }
        }
    }

    fn gain_calc(&self, wk: &mut Work, ch: usize) {
        // Limiter: -3 dB, 0 dB, +3 dB, off.
        const LIMGAIN: [f32; 4] = [0.70795, 1.0, 1.41254, 10_000_000_000.0];
        let d = &self.data[ch];
        let kx = self.kx[1];
        for e in 0..d.bs_num_env {
            let delta = !(e as i32 == d.e_a[1] || e as i32 == d.e_a[0]);
            let deltaf = f32::from(u8::from(delta));
            for k in 0..self.n_lim {
                let (lo, hi) = (self.f_tablelim[k] - kx, self.f_tablelim[k + 1] - kx);
                for m in lo..hi {
                    let (eo, qm, ec) = (wk.e_origmapped[e][m], wk.q_mapped[e][m], wk.e_curr[e][m]);
                    let temp = eo / (1.0 + qm);
                    wk.q_m[e][m] = (temp * qm).sqrt();
                    wk.s_m[e][m] = (temp * f32::from(u8::from(d.s_indexmapped[e + 1][m]))).sqrt();
                    let g = if !wk.s_mapped[e][m] {
                        (eo / ((1.0 + ec) * (1.0 + qm * deltaf))).sqrt()
                    } else {
                        (eo * qm / ((1.0 + ec) * (1.0 + qm))).sqrt()
                    };
                    wk.gain[e][m] = g + f32::MIN_POSITIVE;
                }
                let (mut s0, mut s1) = (0f32, 0f32);
                for m in lo..hi {
                    s0 += wk.e_origmapped[e][m];
                    s1 += wk.e_curr[e][m];
                }
                let gain_max = (LIMGAIN[self.bs_limiter_gains]
                    * ((f32::EPSILON + s0) / (f32::EPSILON + s1)).sqrt())
                .min(100_000.0);
                for m in lo..hi {
                    let q_m_max = wk.q_m[e][m] * gain_max / wk.gain[e][m];
                    wk.q_m[e][m] = wk.q_m[e][m].min(q_m_max);
                    wk.gain[e][m] = wk.gain[e][m].min(gain_max);
                }
                let (mut s0, mut s1) = (0f32, 0f32);
                for m in lo..hi {
                    s0 += wk.e_origmapped[e][m];
                    let noise = if delta && wk.s_m[e][m] == 0.0 {
                        wk.q_m[e][m] * wk.q_m[e][m]
                    } else {
                        0.0
                    };
                    s1 += wk.e_curr[e][m] * wk.gain[e][m] * wk.gain[e][m]
                        + wk.s_m[e][m] * wk.s_m[e][m]
                        + noise;
                }
                let boost = ((f32::EPSILON + s0) / (f32::EPSILON + s1))
                    .sqrt()
                    .min(1.584_893_2);
                for m in lo..hi {
                    wk.gain[e][m] *= boost;
                    wk.q_m[e][m] *= boost;
                    wk.s_m[e][m] *= boost;
                }
            }
        }
    }

    fn hf_assemble(&mut self, wk: &Work, ch: usize) {
        const H_SMOOTH: [f32; 5] = [
            0.333_333_33,
            0.301_502_83,
            0.218_169_5,
            0.115_163_83,
            0.031_830_5,
        ];
        let h_sl = if self.bs_smoothing_mode { 0 } else { 4 };
        let kx = self.kx[1];
        let m_max = self.m[1];
        let reset = self.reset;
        let d = &mut self.data[ch];
        let e_a = d.e_a;
        let mut indexnoise = d.f_indexnoise;
        let mut indexsine = d.f_indexsine;
        let t0 = 2 * d.t_env[0];
        if reset {
            for i in 0..h_sl {
                d.g_temp[i + t0][..m_max].copy_from_slice(&wk.gain[0][..m_max]);
                d.q_temp[i + t0][..m_max].copy_from_slice(&wk.q_m[0][..m_max]);
            }
        } else if h_sl > 0 {
            let old = 2 * d.t_env_num_env_old;
            for i in 0..4 {
                d.g_temp[i + t0] = d.g_temp[i + old];
                d.q_temp[i + t0] = d.q_temp[i + old];
            }
        }
        for e in 0..d.bs_num_env {
            for i in 2 * d.t_env[e]..2 * d.t_env[e + 1] {
                d.g_temp[h_sl + i][..m_max].copy_from_slice(&wk.gain[e][..m_max]);
                d.q_temp[h_sl + i][..m_max].copy_from_slice(&wk.q_m[e][..m_max]);
            }
        }
        let ypos = d.ypos;
        for e in 0..d.bs_num_env {
            let transient = e as i32 == e_a[0] || e as i32 == e_a[1];
            let s_m = &wk.s_m[e];
            for i in 2 * d.t_env[e]..2 * d.t_env[e + 1] {
                let (mut g_sm, mut q_sm) = ([0f32; 48], [0f32; 48]);
                // Unsmoothed, the filtered gains ARE history rows: borrow them
                // rather than copy them out (two memcpy calls per slot).
                let (g_filt, q_filt): (&[f32; 48], &[f32; 48]) = if h_sl > 0 && !transient {
                    for m in 0..m_max {
                        for (j, h) in H_SMOOTH.iter().enumerate() {
                            g_sm[m] += d.g_temp[i + h_sl - j][m] * h;
                            q_sm[m] += d.q_temp[i + h_sl - j][m] * h;
                        }
                    }
                    (&g_sm, &q_sm)
                } else {
                    (&d.g_temp[i + h_sl], &d.q_temp[i])
                };
                let y = &mut d.y[ypos][i];
                for m in 0..m_max {
                    let xh = wk.x_high[kx + m][i + ENV_ADJ];
                    y[kx + m] = [xh[0] * g_filt[m], xh[1] * g_filt[m]];
                }
                if !transient {
                    // Sinusoid phase φ_sin[indexsine]; the imaginary part
                    // alternates sign per band, starting from (-1)^kx.
                    let alt = 1.0 - 2.0 * (kx & 1) as f32;
                    let (p0, mut p1): (f32, f32) = match indexsine {
                        0 => (1.0, 0.0),
                        1 => (0.0, alt),
                        2 => (-1.0, 0.0),
                        _ => (0.0, -alt),
                    };
                    let mut noise = indexnoise;
                    for m in 0..m_max {
                        noise = (noise + 1) & 0x1ff;
                        let yy = &mut y[kx + m];
                        if s_m[m] != 0.0 {
                            yy[0] += s_m[m] * p0;
                            yy[1] += s_m[m] * p1;
                        } else {
                            yy[0] += q_filt[m] * NOISE_TABLE[2 * noise];
                            yy[1] += q_filt[m] * NOISE_TABLE[2 * noise + 1];
                        }
                        p1 = -p1;
                    }
                } else {
                    // Transient envelope: sinusoids only, on one component.
                    let idx = indexsine & 1;
                    let a: f32 = 1.0 - ((indexsine + (kx & 1)) & 2) as f32;
                    let b = if idx == 1 { -a } else { a };
                    let mut m = 0;
                    while m + 1 < m_max {
                        y[kx + m][idx] += s_m[m] * a;
                        y[kx + m + 1][idx] += s_m[m + 1] * b;
                        m += 2;
                    }
                    if m_max & 1 == 1 {
                        y[kx + m][idx] += s_m[m] * a;
                    }
                }
                indexnoise = (indexnoise + m_max) & 0x1ff;
                indexsine = (indexsine + 1) & 3;
            }
        }
        d.f_indexnoise = indexnoise;
        d.f_indexsine = indexsine;
    }

    /// The synthesis input X[38][64]: low band from `X_low`, high band from the
    /// adjusted Y of this frame and (for the first slots) the previous one.
    fn x_gen(&self, wk: &Work, ch: usize, nts: usize, x: &mut [[Cpx; 64]]) {
        let d = &self.data[ch];
        let i_f = 2 * nts;
        let i_temp = (2 * d.t_env_num_env_old).saturating_sub(i_f);
        // Zero exactly the entries the copies below leave alone (every element
        // gets one value, data or zero): above kx0+m0 in the carried-over
        // slots, above kx1+m1 in this frame's slots, above kx1 in the lookahead.
        let hi0 = (self.kx[0] + self.m[0]).min(64);
        let hi1 = (self.kx[1] + self.m[1]).min(64);
        let i_f_c = i_f.min(38);
        for (i, row) in x.iter_mut().enumerate().take(38) {
            let from = if i < i_temp {
                hi0
            } else if i < i_f_c {
                hi1
            } else {
                self.kx[1]
            };
            row[from..].fill([0.0; 2]);
        }
        let (y0, y1) = (&d.y[1 - d.ypos], &d.y[d.ypos]);
        for k in 0..self.kx[0] {
            for i in 0..i_temp {
                x[i][k] = wk.x_low[k][i + ENV_ADJ];
            }
        }
        for k in self.kx[0]..(self.kx[0] + self.m[0]).min(64) {
            for i in 0..i_temp {
                x[i][k] = y0[i + i_f][k];
            }
        }
        for k in 0..self.kx[1] {
            for i in i_temp..38 {
                x[i][k] = wk.x_low[k][i + ENV_ADJ];
            }
        }
        for k in self.kx[1]..(self.kx[1] + self.m[1]).min(64) {
            for i in i_temp..i_f {
                x[i][k] = y1[i][k];
            }
        }
    }
}

/// Apply SBR (and PS) to an element after the core synthesis. `n` is the
/// core frame length; the element's outputs are replaced with the SBR rate
/// output (2n samples, or n when downsampled).
pub fn apply(dec: &Decoder, el: &mut Element, ty: u8, n: usize) {
    let nts = n / 64;
    let core_rate = dec.stream_config().sample_rate;
    let ext_rate = dec.sbr_ext_rate();
    let ps_on = dec.ps_on();
    let sbr = el
        .sbr
        .get_or_insert_with(|| Box::new(SbrChannelState::new(ty)));
    if let Some((payload, bits, crc)) = el.sbr_payload.take() {
        sbr.decode_extension(&payload, bits, crc, ty, nts, ps_on, 2 * core_rate);
    }
    let downsampled = ext_rate < sbr.sample_rate;
    let nch = if ty == TYPE_CPE { 2 } else { 1 };
    if ty != sbr.id_aac {
        sbr.turnoff();
    }
    if sbr.start && !sbr.ready_for_dequant {
        sbr.turnoff();
    }
    if !sbr.kx_and_m_pushed {
        sbr.kx[0] = sbr.kx[1];
        sbr.m[0] = sbr.m[1];
    } else {
        sbr.kx_and_m_pushed = false;
    }
    if sbr.start {
        sbr.dequant(ty);
        sbr.ready_for_dequant = false;
    }
    let mut wk = sbr.wk.take().unwrap_or_else(|| Box::new(Work::new()));
    let mut xs = sbr
        .xs
        .take()
        .unwrap_or_else(|| Box::new([vec![[[0f32; 2]; 64]; 38], vec![[[0f32; 2]; 64]; 38]]));
    for ch in 0..nch {
        let yp = sbr.data[ch].ypos;
        {
            let d = &mut sbr.data[ch];
            let _prof = crate::prof::scope(crate::prof::Stage::DecSbrAnalysis);
            if let Some(precision) = dec.he_precision() {
                super::qmf::reference_analysis(
                    precision,
                    &el.ch[ch].output[..n],
                    &mut d.ana_buf,
                    &mut d.w[yp],
                    nts,
                );
            } else {
                qmf_analysis(&el.ch[ch].output[..n], &mut d.ana_buf, &mut d.w[yp], nts);
            }
        }
        let prof_hf = crate::prof::scope(crate::prof::Stage::DecSbrHf);
        sbr.lf_gen(&mut wk, ch, yp, nts);
        sbr.data[ch].ypos ^= 1;
        if sbr.start {
            if let Some(precision) = dec.he_precision() {
                // SAFETY: the private token witnesses x86-64-v3 dispatch.
                unsafe {
                    reference_predictors(
                        precision,
                        wk.x_low.as_slice().try_into().expect("32 low bands"),
                        sbr.k[0],
                        &mut wk.alpha0,
                        &mut wk.alpha1,
                    );
                }
            } else {
                hf_inverse_filter(&wk.x_low, sbr.k[0], &mut wk.alpha0, &mut wk.alpha1);
            }
            sbr.chirp(ch);
            if sbr.data[ch].bs_num_env > 0 && sbr.hf_gen(&mut wk, ch) {
                if sbr.mapping(&mut wk, ch) {
                    sbr.env_estimate(&mut wk, ch);
                    sbr.gain_calc(&mut wk, ch);
                    sbr.hf_assemble(&wk, ch);
                } else {
                    sbr.turnoff();
                }
            }
        }
        sbr.x_gen(&wk, ch, nts, &mut xs[ch]);
        drop(prof_hf);
    }
    sbr.wk = Some(wk);
    let mut out_ch = nch;
    if ps_on {
        // PS writes every band of every synthesized slot of the right channel
        // without reading it, so it needs the left channel copied only when PS
        // has not started.
        let top = sbr.kx[1] + sbr.m[1];
        let [x0, x1] = &mut *xs;
        match sbr.ps.as_mut().filter(|p| p.started()) {
            Some(ps) => {
                let _prof = crate::prof::scope(crate::prof::Stage::DecPs);
                ps.apply(x0, x1, top);
            }
            None => x1.copy_from_slice(x0),
        }
        out_ch = 2;
    }
    let outn = if downsampled { n } else { 2 * n };
    for (ch, x) in xs.iter().enumerate().take(out_ch) {
        let _prof = crate::prof::scope(crate::prof::Stage::DecSbrSynthesis);
        if let Some(precision) = dec.he_precision().filter(|_| !downsampled) {
            super::qmf::reference_synthesis(
                precision,
                &mut el.ch[ch].output[..outn],
                x,
                &mut sbr.data[ch].syn_v,
                nts,
            );
        } else {
            qmf_synthesis(
                &mut el.ch[ch].output[..outn],
                x,
                &mut sbr.data[ch].syn_v,
                nts,
                downsampled,
            );
        }
    }
    sbr.xs = Some(xs);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The eight-band AVX window sums equal each band's scalar sums bit for
    /// bit, on rows mixing magnitudes over a wide exponent range.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn hf_sums_avx_matches_scalar() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let mut seed = 0x6a09_e667u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let e = (seed >> 24) as i32 - 128;
            (seed as i32 as f32) * 2f32.powi(e / 10 - 31)
        };
        for _ in 0..200 {
            let rows: Vec<[Cpx; 40]> = (0..8)
                .map(|_| std::array::from_fn(|_| [rnd(), rnd()]))
                .collect();
            let mut got = [[0f32; 5]; 8];
            // SAFETY: AVX checked above; eight rows and eight outputs.
            unsafe { hf_sums_avx(&rows, &mut got) };
            for (r, g) in rows.iter().zip(&got) {
                let want = hf_sums_scalar(r);
                assert_eq!(g.map(f32::to_bits), want.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn sbr_books_are_prefix_complete() {
        let b = books();
        for book in [
            &b.env_1_5_t,
            &b.env_1_5_f,
            &b.bal_1_5_t,
            &b.bal_1_5_f,
            &b.env_3_0_t,
            &b.env_3_0_f,
            &b.bal_3_0_t,
            &b.bal_3_0_f,
            &b.noise_t,
            &b.noise_bal_t,
        ] {
            let kraft: f64 = book
                .entries
                .iter()
                .map(|e| 0.5f64.powi(i32::from(e.1)))
                .sum();
            assert!((kraft - 1.0).abs() < 1e-9, "kraft {kraft}");
        }
    }
}
