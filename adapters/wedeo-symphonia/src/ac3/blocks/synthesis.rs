// Portions adapted from oxideav-ac3 0.0.11, Copyright (c) 2026 Karpelès Lab Inc.
// SPDX-License-Identifier: MIT. See LICENSE-OxideAV in this directory.
use super::*;
pub(super) fn synthesize(state: &mut Ac3State, bsi: &Signal) {
    let nfchans = bsi.nfchans as usize;
    let acmod = bsi.acmod;

    if state.cpl_in_use && !state.skip_decouple {
        let cpl_ch = MAX_FBW;
        let start = state.cpl_begf_mant;
        let end = state.cpl_endf_mant;
        // Build subband->band lookup. The §7.4.2 coupling region spans at
        // most 18 sub-bands (bins 37..253, 12 bins each), so `cpl_bndstrc`
        // / `cpl_coord` / `cpl_phsflg` / `sbnd2bnd` are all sized 18. A
        // malformed frame can decode `cpl_nsubbnd > 18` (e.g. an
        // enhanced-coupling span of up to 22 sub-bands threaded into the
        // standard decouple path); clamp the walk so it degrades to the
        // valid prefix instead of indexing out of bounds.
        let nsub = state.cpl_nsubbnd.min(18);
        let mut sbnd2bnd = [0usize; 18];
        let mut bnd = 0usize;
        for sbnd in 0..nsub {
            if sbnd > 0 && !state.cpl_bndstrc[sbnd] {
                bnd += 1;
            }
            sbnd2bnd[sbnd] = bnd;
        }
        for ch in 0..nfchans {
            if !state.channels[ch].in_coupling {
                continue;
            }
            for (sbnd_off, &band) in sbnd2bnd[..nsub].iter().enumerate() {
                let coord = state.cpl_coord[ch][band] * 8.0;
                let base = start + sbnd_off * 12;
                let limit = (base + 12).min(end);
                for bin in base..limit {
                    let mut v =
                        if !state.channels[ch].dithflag && state.channels[cpl_ch].bap[bin] == 0 {
                            0.0
                        } else {
                            state.channels[cpl_ch].coeffs[bin] * coord
                        };
                    // phase flag for right channel in 2/0.
                    if acmod == 0x2 && ch == 1 && state.cpl_phsflg[band] {
                        v = -v;
                    }
                    state.channels[ch].coeffs[bin] = v;
                }
            }
        }
    }

    // IMDCT rendered the wrong waveform, and overlap-add carried the
    // error into the next block. Fixing the upper edge to the spec's
    // cplbegf-dependent boundary restores burst-frame PSNR.
    if acmod == 0x2 {
        let last_high = if state.cpl_in_use {
            // A = 36 + 12 * cplbegf per Tables 7.26 / 7.27.
            // For cplbegf = 0 (Table 7.28), the last band actually ends
            // at bin 36 — but with only 2 rematrix bands it never reaches
            // band index 3, so the value of `last_high` for index 3 is
            // unused. Compute A unconditionally.
            36 + 12 * state.cpl_begf as usize
        } else {
            252 // Table 7.25 fixed last band high.
        };
        // Convert to exclusive upper bound for our `lo..hi` ranges.
        let last_hi_excl = last_high + 1;
        let remat_bands: [(usize, usize); 4] =
            [(13, 25), (25, 37), (37, 61), (61, last_hi_excl.max(61))];
        let n = rematrix_bands(state.cpl_in_use, state.cpl_begf);
        for (i, (lo, hi)) in remat_bands.iter().take(n).enumerate() {
            if !state.rematflg[i] {
                continue;
            }
            let end_lo = state.channels[0].end_mant.min(*hi);
            let end_hi = state.channels[1].end_mant.min(*hi);
            let end = end_lo.min(end_hi);
            for bin in *lo..end {
                let l = state.channels[0].coeffs[bin];
                let r = state.channels[1].coeffs[bin];
                state.channels[0].coeffs[bin] = l + r;
                state.channels[1].coeffs[bin] = l - r;
            }
        }
    }

    let window = window();
    let lfe = bsi.lfeon.then_some(MAX_FBW + 1);
    for ch in (0..nfchans).chain(lfe) {
        let channel = &mut state.channels[ch];
        if channel.dynrng != 1.0 && ch != MAX_FBW + 1 {
            for bin in &mut channel.coeffs[..channel.end_mant] {
                *bin *= channel.dynrng;
            }
        }
        let mut time = [0.0; 512];
        if ch != MAX_FBW + 1 && channel.blksw {
            oxideav_ac3::imdct::imdct_256_pair_fft(&channel.coeffs, &mut time);
        } else {
            oxideav_ac3::imdct::imdct_512_fft(&channel.coeffs, &mut time);
        }
        for n in 0..256 {
            channel.coeffs[n] = 2.0 * (time[n] * window[n] + channel.delay[n]);
            channel.delay[n] = time[256 + n] * window[255 - n];
        }
    }
}

// Kaiser-Bessel-derived half window, alpha 5 (libavcodec/kbdwin.c).
// Accumulate in binary64 before rounding each window coefficient to binary32.
pub(crate) fn window() -> &'static [f32; 256] {
    static WINDOW: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    WINDOW.get_or_init(|| {
        let alpha = (5.0 * std::f64::consts::PI / 256.0).powi(2);
        let kaiser: [f64; 129] = std::array::from_fn(|k| {
            let x = (k * (256 - k)) as f64 * alpha;
            let (mut sum, mut term) = (1.0, 1.0);
            for n in 1..64 {
                term *= x / f64::from(n * n);
                sum += term;
                if term <= f64::EPSILON * sum {
                    break;
                }
            }
            sum
        });
        let scale =
            1.0 / (1.0 + kaiser[0] + kaiser[128] + 2.0 * kaiser[1..128].iter().sum::<f64>());
        let mut sum = 0.0;
        std::array::from_fn(|k| {
            sum += kaiser[k.min(256 - k)];
            (sum * scale).sqrt() as f32
        })
    })
}
