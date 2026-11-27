// Portions adapted from oxideav-ac3 0.0.11, Copyright (c) 2026 Karpelès Lab Inc.
// SPDX-License-Identifier: MIT. See LICENSE-OxideAV in this directory.
use super::*;
#[allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "ATSC bit allocation spans indexed spectral bands with independent masks and boundaries"
)]
pub(crate) fn run_bit_allocation(
    state: &mut Ac3State,
    ch: usize,
    start: usize,
    end: usize,
    fscod: u8,
    rate_shift: u8,
    fsnroffst: u8,
    fgaincod: u8,
    is_coupling: bool,
) {
    if end <= start {
        return;
    }
    // 1) Map exponents into PSD (§7.2.2.2).
    for bin in start..end {
        let e = state.channels[ch].exp[bin] as i32;
        state.channels[ch].psd[bin] = (3072 - (e << 7)) as i16;
    }
    // 2) PSD integration (§7.2.2.3).
    let bndstrt = MASKTAB[start] as usize;
    let bndend = MASKTAB[end - 1] as usize + 1;
    {
        let mut j = start;
        let mut k = bndstrt;
        loop {
            let lastbin = (BNDTAB[k] as usize + BNDSZ[k] as usize).min(end);
            state.channels[ch].bndpsd[k] = state.channels[ch].psd[j];
            j += 1;
            while j < lastbin {
                let a = state.channels[ch].bndpsd[k] as i32;
                let b = state.channels[ch].psd[j] as i32;
                state.channels[ch].bndpsd[k] = logadd(a, b) as i16;
                j += 1;
            }
            k += 1;
            if end <= lastbin {
                break;
            }
        }
    }

    // 3) Excitation / masking (§7.2.2.4-7.2.2.5).
    let sdecay = SLOWDEC[state.sdcycod as usize] >> rate_shift;
    let fdecay = FASTDEC[state.fdcycod as usize] >> rate_shift;
    let sgain = SLOWGAIN[state.sgaincod as usize];
    let dbknee = DBPBTAB[state.dbpbcod as usize];
    let floor = FLOORTAB[state.floorcod as usize];
    let fgain = FASTGAIN[fgaincod as usize];
    let snroffset = (((state.snroffst_coarse as i32 - 15) << 4) + fsnroffst as i32) << 2;

    let (fastleak_init, slowleak_init) = if is_coupling {
        ((state.cpl_fleak as i32) << 8, (state.cpl_sleak as i32) << 8)
    } else {
        (0i32, 0i32)
    };
    let mut fastleak = fastleak_init + 768;
    let mut slowleak = slowleak_init + 768;

    let mut excite = [0i32; 50];
    let mut lowcomp = 0i32;
    let mut begin;

    if is_coupling {
        begin = bndstrt;
        for bin in bndstrt..bndend {
            fastleak -= fdecay;
            fastleak = fastleak.max(state.channels[ch].bndpsd[bin] as i32 - fgain);
            slowleak -= sdecay;
            slowleak = slowleak.max(state.channels[ch].bndpsd[bin] as i32 - sgain);
            excite[bin] = fastleak.max(slowleak);
        }
        let _ = begin;
    } else if bndstrt == 0 {
        // fbw channel path (and LFE with same start=0)
        let lfe_last = end == 7;
        let bpsd = |i: usize| -> i32 { state.channels[ch].bndpsd[i.min(49)] as i32 };
        if 0 < bndend {
            lowcomp = calc_lowcomp(lowcomp, bpsd(0), bpsd(1), 0);
            excite[0] = bpsd(0) - fgain - lowcomp;
        }
        if 1 < bndend {
            lowcomp = calc_lowcomp(lowcomp, bpsd(1), bpsd(2), 1);
            excite[1] = bpsd(1) - fgain - lowcomp;
        }
        begin = 7.min(bndend);
        for bin in 2..7.min(bndend) {
            if !(lfe_last && bin == 6) {
                lowcomp = calc_lowcomp(lowcomp, bpsd(bin), bpsd(bin + 1), bin);
            }
            fastleak = bpsd(bin) - fgain;
            slowleak = bpsd(bin) - sgain;
            excite[bin] = fastleak - lowcomp;
            if !(lfe_last && bin == 6) && bpsd(bin) <= bpsd(bin + 1) {
                begin = bin + 1;
                break;
            }
        }
        for bin in begin..22.min(bndend) {
            if !(lfe_last && bin == 6) {
                lowcomp = calc_lowcomp(lowcomp, bpsd(bin), bpsd(bin + 1), bin);
            }
            fastleak -= fdecay;
            fastleak = fastleak.max(bpsd(bin) - fgain);
            slowleak -= sdecay;
            slowleak = slowleak.max(bpsd(bin) - sgain);
            excite[bin] = (fastleak - lowcomp).max(slowleak);
        }
        // 22..bndend path (with coupling-channel-style rule).
        if bndend > 22 {
            for bin in 22..bndend {
                fastleak -= fdecay;
                fastleak = fastleak.max(bpsd(bin) - fgain);
                slowleak -= sdecay;
                slowleak = slowleak.max(bpsd(bin) - sgain);
                excite[bin] = fastleak.max(slowleak);
            }
        }
    } else {
        // Shouldn't really hit this path for non-coupling in our data, but
        // cover it: behave like decoupled fbw starting at bndstrt.
        begin = bndstrt;
        for bin in begin..bndend {
            fastleak -= fdecay;
            fastleak = fastleak.max(state.channels[ch].bndpsd[bin] as i32 - fgain);
            slowleak -= sdecay;
            slowleak = slowleak.max(state.channels[ch].bndpsd[bin] as i32 - sgain);
            excite[bin] = fastleak.max(slowleak);
        }
    }

    // Compute masking curve (§7.2.2.5).
    let mut mask = [0i32; 50];
    let hth_row = &HTH[fscod as usize];
    for bin in bndstrt..bndend {
        let mut exc = excite[bin];
        if (state.channels[ch].bndpsd[bin] as i32) < dbknee {
            exc += (dbknee - state.channels[ch].bndpsd[bin] as i32) >> 2;
        }
        // Three 44.1 kHz threshold entries in OxideAV 0.0.11 differ
        // from FFmpeg's ac3_hearing_threshold_tab.
        let band = bin >> rate_shift;
        let threshold = match (fscod, band) {
            (1, 25) => 0x350,
            (1, 28) => 0x320,
            (1, 34) => 0x2f0,
            _ => hth_row[band],
        };
        mask[bin] = exc.max(i32::from(threshold));
    }

    // Apply delta bit allocation (§7.2.2.6). Per-band ±6 dB mask offsets
    // signalled by the encoder. Critical for transient blocks: the §7.2.2.6
    // mechanism BOOSTs the masking floor (less bits assigned) in low-energy
    // bands during a burst frame, freeing bit budget for the burst peak.
    // Without applying these offsets, our decoder ends up with a different
    // mask shape than the encoder used — and therefore a different bap[]
    // assignment, which causes our mantissa unpacking to read wrong-width
    // codes from the bitstream. The downstream symptom is wildly wrong
    // coefficients in burst frames (PSNR ≈ 5–15 dB). The dba code below
    // is the literal §7.2.2.6 pseudocode; the per-block deltba state is
    // maintained by the parser per Table 5.16 semantics.
    // LFE has no delta bit allocation per spec syntax (Table 5.3 lists
    // only cpldeltbae + per-fbw deltbae[ch]). Skip when ch is the LFE
    // pseudo-channel (index MAX_FBW+1 in our channel array).
    let is_lfe = !is_coupling && ch > MAX_FBW;
    let dba_idx = if is_coupling { MAX_FBW } else { ch };
    if !is_lfe && state.deltnseg[dba_idx] > 0 {
        let mut band = 0usize;
        for seg in 0..state.deltnseg[dba_idx] {
            band += state.deltoffst[dba_idx][seg] as usize;
            let dba_raw = state.deltba[dba_idx][seg] as i32;
            let delta = if dba_raw >= 4 {
                (dba_raw - 3) << 7
            } else {
                (dba_raw - 4) << 7
            };
            let len = state.deltlen[dba_idx][seg] as usize;
            for _ in 0..len {
                if band < 50 {
                    mask[band] += delta;
                }
                band += 1;
            }
        }
    }

    // Persist masking curve onto the channel state for diagnostics.
    for bin in bndstrt..bndend {
        state.channels[ch].mask[bin] = mask[bin] as i16;
    }

    // The minimum SNR offset promises zero mantissa bits even for loud bins.
    // Keep the masking curve above: the encoder reuses it during rate control.
    if snroffset == -960 {
        state.channels[ch].bap[start..end].fill(0);
        return;
    }

    // 4) Compute bit allocation pointers (§7.2.2.7).
    {
        let mut i = start;
        let mut j = MASKTAB[start] as usize;
        loop {
            let lastbin = (BNDTAB[j] as usize + BNDSZ[j] as usize).min(end);
            let mut m = mask[j];
            m -= snroffset;
            m -= floor;
            if m < 0 {
                m = 0;
            }
            m &= 0x1fe0;
            m += floor;
            while i < lastbin {
                let addr = ((state.channels[ch].psd[i] as i32 - m) >> 5).clamp(0, 63) as usize;
                state.channels[ch].bap[i] = BAPTAB[addr];
                i += 1;
            }
            if i >= end {
                break;
            }
            j += 1;
        }
    }
}

/// Log-addition (§7.2.2.3 logadd).
fn logadd(a: i32, b: i32) -> i32 {
    let c = a - b;
    let addr = ((c.abs() >> 1) as usize).min(255);
    if c >= 0 {
        a + LATAB[addr] as i32
    } else {
        b + LATAB[addr] as i32
    }
}

/// calc_lowcomp (§7.2.2.4).
fn calc_lowcomp(a: i32, b0: i32, b1: i32, bin: usize) -> i32 {
    let mut a = a;
    if bin < 7 {
        if b0 + 256 == b1 {
            a = 384;
        } else if b0 > b1 {
            a = (a - 64).max(0);
        }
    } else if bin < 20 {
        if b0 + 256 == b1 {
            a = 320;
        } else if b0 > b1 {
            a = (a - 64).max(0);
        }
    } else {
        a = (a - 128).max(0);
    }
    a
}
