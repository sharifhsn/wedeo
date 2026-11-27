// Portions adapted from oxideav-ac3 0.0.11, Copyright (c) 2026 Karpelès Lab Inc.
// SPDX-License-Identifier: MIT. See LICENSE-OxideAV in this directory.
use super::*;
pub(super) fn unpack_mantissas(
    state: &mut Ac3State,
    bsi: &Signal,
    br: &mut BitReader,
    noise: &mut Dither,
) -> Result<()> {
    let nfchans = bsi.nfchans as usize;
    // Zero any leftover coefficient slots so stale data from prior blocks
    // can never bleed into the IMDCT input. Unpacked mantissas overwrite
    // bins 0..end_mant, decoupling overwrites bins in the coupling range,
    // but all other bins (e.g. end_mant..N_COEFFS on an uncoupled or
    // narrow-band channel) must read as exactly zero.
    for channel in &mut state.channels {
        channel.coeffs.fill(0.0);
    }
    let mut got_cplchan = false;
    // Grouped-mantissa buffers per bap: values 1,2,4 have triples/pairs
    // shared across channels in frequency order. The spec says groups
    // are *shared across exponent sets*, meaning once a group is started
    // for bap=1 (5-bit triple), subsequent mantissas of bap=1 consume
    // from that group, even if a different channel emits them. We
    // implement this per-bap buffer state.
    let mut grp1: [f32; 3] = [0.0; 3];
    let mut grp1_n = 0usize; // remaining in buffer
    let mut grp2: [f32; 3] = [0.0; 3];
    let mut grp2_n = 0usize;
    let mut grp4: [f32; 2] = [0.0; 2];
    let mut grp4_n = 0usize;

    for ch in 0..nfchans {
        let end = state.channels[ch].end_mant;
        let dith = state.channels[ch].dithflag;
        for bin in 0..end {
            let bap = state.channels[ch].bap[bin];
            let val = fetch_mantissa(
                br,
                bap,
                &mut grp1,
                &mut grp1_n,
                &mut grp2,
                &mut grp2_n,
                &mut grp4,
                &mut grp4_n,
                false,
            )?;
            // Dither for bap=0 mantissas (§7.3.4): when dithflag is
            // set, replace the zero-level mantissa with an LFSR-driven
            // pseudo-random value scaled by 0.707 before the standard
            // `>> exponent` coefficient reconstruction. This fills
            // inaudible masked bands with near-noise instead of
            // silence, preventing coloration of subsequent DSP stages
            // (especially rematrix and the IMDCT post-chain).
            let final_val = if bap == 0 && dith { noise.next() } else { val };
            let e = state.channels[ch].exp[bin] as i32;
            state.channels[ch].coeffs[bin] = final_val * 2f32.powi(-e);
        }
        if state.cpl_in_use && state.channels[ch].in_coupling && !got_cplchan {
            let start = state.cpl_begf_mant;
            let end_c = state.cpl_endf_mant;
            let cplc = MAX_FBW;
            for bin in start..end_c {
                let bap = state.channels[cplc].bap[bin];
                let val = fetch_mantissa(
                    br,
                    bap,
                    &mut grp1,
                    &mut grp1_n,
                    &mut grp2,
                    &mut grp2_n,
                    &mut grp4,
                    &mut grp4_n,
                    false,
                )?;
                let val = if bap == 0 { noise.next() } else { val };
                let e = state.channels[cplc].exp[bin] as i32;
                state.channels[cplc].coeffs[bin] = val * 2f32.powi(-e);
            }
            got_cplchan = true;
        }
    }
    if bsi.lfeon {
        let lfe_ch = MAX_FBW + 1;
        let dith = state.channels[lfe_ch].dithflag;
        for bin in 0..7 {
            let bap = state.channels[lfe_ch].bap[bin];
            let val = fetch_mantissa(
                br,
                bap,
                &mut grp1,
                &mut grp1_n,
                &mut grp2,
                &mut grp2_n,
                &mut grp4,
                &mut grp4_n,
                false,
            )?;
            let final_val = if bap == 0 && dith { noise.next() } else { val };
            let e = state.channels[lfe_ch].exp[bin] as i32;
            state.channels[lfe_ch].coeffs[bin] = final_val * 2f32.powi(-e);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fetch_mantissa(
    br: &mut BitReader,
    bap: u8,
    g1: &mut [f32; 3],
    g1n: &mut usize,
    g2: &mut [f32; 3],
    g2n: &mut usize,
    g4: &mut [f32; 2],
    g4n: &mut usize,
    dithflag: bool,
) -> Result<f32> {
    let _ = dithflag;
    match bap {
        0 => {
            // Dither replacement for bap=0 is handled by the caller
            // (unpack_mantissas) after we return. Here we just signal
            // "no bits consumed" by returning 0.
            Ok(0.0)
        }
        1 => {
            if *g1n == 0 {
                let code = br.read_u32(5)? as i32;
                let m1 = code / 9;
                let m2 = (code % 9) / 3;
                let m3 = code % 3;
                g1[0] = symmetric(m1.clamp(0, 2) as usize, 3);
                g1[1] = symmetric(m2.clamp(0, 2) as usize, 3);
                g1[2] = symmetric(m3.clamp(0, 2) as usize, 3);
                *g1n = 3;
            }
            let v = g1[3 - *g1n];
            *g1n -= 1;
            Ok(v)
        }
        2 => {
            if *g2n == 0 {
                let code = br.read_u32(7)? as i32;
                let m1 = code / 25;
                let m2 = (code % 25) / 5;
                let m3 = code % 5;
                g2[0] = symmetric(m1.clamp(0, 4) as usize, 5);
                g2[1] = symmetric(m2.clamp(0, 4) as usize, 5);
                g2[2] = symmetric(m3.clamp(0, 4) as usize, 5);
                *g2n = 3;
            }
            let v = g2[3 - *g2n];
            *g2n -= 1;
            Ok(v)
        }
        3 => {
            let code = br.read_u32(3)? as usize;
            Ok(symmetric(code.min(6), 7))
        }
        4 => {
            if *g4n == 0 {
                let code = br.read_u32(7)? as i32;
                let m1 = code / 11;
                let m2 = code % 11;
                g4[0] = symmetric(m1.clamp(0, 10) as usize, 11);
                g4[1] = symmetric(m2.clamp(0, 10) as usize, 11);
                *g4n = 2;
            }
            let v = g4[2 - *g4n];
            *g4n -= 1;
            Ok(v)
        }
        5 => {
            let code = br.read_u32(4)? as usize;
            Ok(symmetric(code.min(14), 15))
        }
        b if (6..=15).contains(&b) => {
            let nbits = QUANTIZATION_BITS[b as usize] as u32;
            let raw = br.read_u32(nbits)? as i32;
            // Sign-extend the top bit as a signed two's-complement fraction.
            let shift = 32 - nbits;
            let signed = (raw << shift) >> shift;
            // Normalize to (-1, 1): divide by 2^(nbits-1).
            let scale = 2f32.powi(-(nbits as i32 - 1));
            Ok(signed as f32 * scale)
        }
        _ => Ok(0.0),
    }
}

// FFmpeg constructs its grouped mantissa tables in signed Q23, truncating
// before applying the per-bin exponent (libavcodec/ac3dec_data.c).
fn symmetric(index: usize, levels: i32) -> f32 {
    (((index as i32 - levels / 2) * (1 << 24)) / levels) as f32 / 8388608.0
}
