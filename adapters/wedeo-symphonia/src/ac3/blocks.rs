// Portions adapted from oxideav-ac3 0.0.11, Copyright (c) 2026 Karpelès Lab Inc.
// SPDX-License-Identifier: MIT. See LICENSE-OxideAV in this directory.
use oxideav_core::bits::BitReader;
use oxideav_core::{Error, Result};

use oxideav_ac3::bsi::Bsi;
use oxideav_ac3::eac3::{
    audfrm::{self, AudFrm},
    bsi as ebsi,
};
use oxideav_ac3::syncinfo::SyncInfo;
use oxideav_ac3::tables::{
    BAPTAB, BNDSZ, BNDTAB, DBPBTAB, FASTDEC, FASTGAIN, FLOORTAB, HTH, LATAB, MASKTAB,
    QUANTIZATION_BITS, SLOWDEC, SLOWGAIN,
};
pub(super) mod allocation;
mod coefficients;
pub(super) mod synthesis;
use super::noise::Dither;
use oxideav_ac3::audblk::{Ac3State, BLOCKS_PER_FRAME, MAX_FBW, N_COEFFS};

struct Signal {
    acmod: u8,
    nfchans: u8,
    nchans: u8,
    lfeon: bool,
    rate_code: u8,
    rate_shift: u8,
    compr: Option<u8>,
    compr_ch2: Option<u8>,
}
struct Enhanced<'a> {
    frame: &'a AudFrm,
    first_coords: [bool; MAX_FBW],
    first_leak: bool,
    first_bands: bool,
    independent: bool,
}
pub(super) fn decode_enhanced(
    state: &mut Ac3State,
    noise: &mut Dither,
    raw: &[u8],
    out: &mut [f32],
) -> Result<()> {
    let mut br = BitReader::new(&raw[2..]);
    let b = ebsi::parse_with(&mut br)?;
    let f = audfrm::parse_with(&mut br, &b)?;
    // The Annex E parser can synthesize spectral extension, enhanced
    // coupling and hybrid transforms. Keep its overlap state for streams
    // announcing hybrid transforms or transient-processing metadata.
    if f.aht_phase_b_pending || f.transproce || f.spxattene {
        return oxideav_ac3::eac3::dsp::decode_indep_audblks(
            &b,
            &f,
            &mut br,
            state,
            out,
            &mut Vec::new(),
        );
    }
    // SPX and enhanced coupling can first appear partway through a frame.
    // Restoring overlap, dither and the bit cursor makes retry transparent.
    let saved = state.clone();
    let saved_noise = noise.clone();
    let block_start = br.bit_position();
    let sig = Signal {
        acmod: b.acmod,
        nfchans: b.nfchans,
        nchans: b.nchans,
        lfeon: b.lfeon,
        rate_code: if b.fscod == 3 { b.fscod2 } else { b.fscod },
        rate_shift: u8::from(b.fscod == 3),
        compr: b.compr.map(|v| v.raw()),
        compr_ch2: b.compr_ch2.map(|v| v.raw()),
    };
    let mut flags = Enhanced {
        frame: &f,
        first_coords: [true; MAX_FBW],
        first_leak: true,
        first_bands: true,
        independent: b.strmtyp == ebsi::StreamType::Independent,
    };
    state.sdcycod = 2;
    state.fdcycod = 1;
    state.sgaincod = 1;
    state.dbpbcod = 2;
    state.floorcod = 7;
    state.snroffst_coarse = f.frmcsnroffst;
    state.fsnroffst.fill(f.frmfsnroffst);
    state.lfefsnroffst = f.frmfsnroffst;
    state.cpl_fsnroffst = f.frmfsnroffst;
    state.fgaincod.fill(4);
    state.lfefgaincod = 4;
    state.cpl_fgaincod = 4;
    let result = decode_blocks(
        state,
        noise,
        &sig,
        &mut br,
        usize::from(b.num_blocks),
        Some(&mut flags),
        out,
    );
    if matches!(result, Err(Error::Unsupported(_))) {
        *state = saved;
        *noise = saved_noise;
        let mut reader = BitReader::new(&raw[2..]);
        reader.skip(block_start as u32)?;
        return oxideav_ac3::eac3::dsp::decode_indep_audblks(
            &b,
            &f,
            &mut reader,
            state,
            out,
            &mut Vec::new(),
        );
    }
    result
}
pub(super) fn decode_frame(
    state: &mut Ac3State,
    noise: &mut Dither,
    si: &SyncInfo,
    bsi: &Bsi,
    raw: &[u8],
    out: &mut [f32],
) -> Result<()> {
    let mut br = BitReader::new(&raw[5..]);
    br.skip(bsi.bits_consumed as u32)?;
    let sig = Signal {
        acmod: bsi.acmod,
        nfchans: bsi.nfchans,
        nchans: bsi.nchans,
        lfeon: bsi.lfeon,
        rate_code: si.fscod,
        rate_shift: bsi.bsid.saturating_sub(8),
        compr: bsi.compr.map(|v| v.raw()),
        compr_ch2: bsi.compr_ch2.map(|v| v.raw()),
    };
    decode_blocks(state, noise, &sig, &mut br, BLOCKS_PER_FRAME, None, out)
}
fn decode_blocks(
    state: &mut Ac3State,
    noise: &mut Dither,
    bsi: &Signal,
    br: &mut BitReader<'_>,
    blocks: usize,
    mut enhanced: Option<&mut Enhanced<'_>>,
    out: &mut [f32],
) -> Result<()> {
    state.deltnseg.fill(0);
    let channels = bsi.nchans as usize;
    for block in 0..blocks {
        state.blkidx = block;
        parse_block(noise, state, bsi, br, enhanced.as_deref_mut())?;
        synthesis::synthesize(state, bsi);
        for (i, dst) in out[block * 256 * channels..][..256 * channels]
            .chunks_exact_mut(channels)
            .enumerate()
        {
            for (j, value) in dst.iter_mut().enumerate() {
                let ch = if j == bsi.nfchans as usize {
                    MAX_FBW + 1
                } else {
                    j
                };
                *value = state.channels[ch].coeffs[i];
            }
        }
    }
    Ok(())
}
fn rematrix_bands(coupled: bool, begin: u8) -> usize {
    if !coupled || begin > 2 {
        4
    } else if begin > 0 {
        3
    } else {
        2
    }
}
fn parse_block(
    noise: &mut Dither,
    state: &mut Ac3State,
    bsi: &Signal,
    br: &mut BitReader,
    mut enhanced: Option<&mut Enhanced>,
) -> Result<()> {
    let e = enhanced.as_ref().map(|x| x.frame);
    let nfchans = bsi.nfchans as usize;
    let acmod = bsi.acmod;
    let blk = state.blkidx;

    // §5.4.3.1 blksw[ch] — per-channel block-switch flag (1 bit each).
    for channel in &mut state.channels[..nfchans] {
        channel.blksw = e.is_none_or(|f| f.blkswe) && br.read_u32(1)? != 0;
    }
    // §5.4.3.2 dithflag[ch] — per-channel dither flag (1 bit each).
    for channel in &mut state.channels[..nfchans] {
        channel.dithflag = e.is_some_and(|f| !f.dithflage) || br.read_u32(1)? != 0;
    }

    // The frame-level §5.4.2.10 heavy-compression words, consulted only
    // when the DRC control surface is in RF mode (§7.7.2.1). `compr`
    // drives ch1 (and every fbw channel for acmod != 0); `compr_ch2`
    // drives ch2 in 1+1 dual mono.
    let compr_ch1 = bsi.compr;
    let compr_ch2 = bsi.compr_ch2;
    // §5.4.3.3 dynrnge — dynamic-range word present (1 bit).
    let dynrnge = br.read_u32(1)? != 0;
    if dynrnge {
        // §5.4.3.4 dynrng — 8-bit dynamic-range gain word. The DRC
        // control surface (§7.7.1.2 partial compression / §7.7.2 heavy
        // compression) maps the raw word to the applied linear gain;
        // line-out (the default) reproduces the bare §7.7.1.2 word.
        let dynrng = br.read_u32(8)? as u8;
        let g = state.drc.resolve_block_gain(dynrng, compr_ch1);
        for channel in &mut state.channels[..nfchans] {
            channel.dynrng = g;
        }
    } else if blk == 0 {
        // §7.7.1.2 — block 0 with no dynrng word uses '0000 0000' (0 dB).
        // In RF mode that 0 dB dynrng still yields to the frame's compr
        // word, so route the block-0 default through the same resolver.
        let g = state.drc.resolve_block_gain(0x00, compr_ch1);
        for channel in &mut state.channels[..nfchans] {
            channel.dynrng = g;
        }
    }
    // §5.4.3.5 dynrng2e — dual-mono ch2 dynamic-range present (1 bit),
    // §5.4.3.6 dynrng2 — dual-mono ch2 dynamic-range word (8 bits).
    if acmod == 0 {
        let dynrng2e = br.read_u32(1)? != 0;
        if dynrng2e {
            let d2 = br.read_u32(8)? as u8;
            state.channels[1].dynrng = state.drc.resolve_block_gain(d2, compr_ch2);
        } else if blk == 0 {
            state.channels[1].dynrng = state.drc.resolve_block_gain(0x00, compr_ch2);
        }
    }

    // §5.4.3.7 cplstre — coupling strategy present (1 bit).
    if e.is_some() && (blk == 0 || br.read_u32(1)? != 0) && br.read_u32(1)? != 0 {
        return Err(Error::Unsupported("E-AC-3 spectral extension".into()));
    }
    let cplstre = if let Some(f) = e {
        f.cplstre_blk[blk]
    } else {
        br.read_u32(1)? != 0
    };
    if cplstre {
        // §5.4.3.8 cplinu — coupling in use (1 bit).
        state.cpl_in_use = if let Some(f) = e {
            f.cplinu_blk[blk]
        } else {
            br.read_u32(1)? != 0
        };
        if state.cpl_in_use {
            // §5.4.3.9 chincpl[ch] — per-channel coupling membership (1 bit).
            if e.is_some() && br.read_u32(1)? != 0 {
                return Err(Error::Unsupported("E-AC-3 enhanced coupling".into()));
            }
            for channel in &mut state.channels[..nfchans] {
                let v = e.is_some() && acmod == 2 || br.read_u32(1)? != 0;
                channel.in_coupling = v;
            }
            // §5.4.3.10 phsflginu — phase flags in use (only in 2/0 mode).
            state.phsflginu = if acmod == 0x2 {
                br.read_u32(1)? != 0
            } else {
                false
            };
            // §5.4.3.11 cplbegf (4 bits), §5.4.3.12 cplendf (4 bits).
            state.cpl_begf = br.read_u32(4)? as u8;
            state.cpl_endf = br.read_u32(4)? as u8;
            // Per A/52 §5.4.3.12 the upper sub-band index is `cplendf+2`,
            // so the spec's validity envelope is `cplbegf <= cplendf+2`
            // (equivalently `ncplsubnd = 3 + cplendf - cplbegf >= 1`).
            // The earlier strict `cplendf < cplbegf` rejection bombed out
            // of valid 5.0 (acmod=7 lfeon=0) frames whose bitstreams pick
            // narrow-coupling configs like (cplbegf=11, cplendf=10), which
            // place coupling on sub-bands 11..=12 (tc bins 169..193) — a
            // perfectly legal 2-sub-band coupling channel. Using signed
            // arithmetic also dodges the usize underflow that the previous
            // branch would have hit before the explicit check.
            let nsub = 3i32 + state.cpl_endf as i32 - state.cpl_begf as i32;
            if nsub < 1 {
                return Err(Error::invalid(
                    "ac3: §5.4.3.11/12 cplbegf > cplendf+2 — malformed coupling range",
                ));
            }
            state.cpl_nsubbnd = nsub as usize;
            // §5.4.3.13 cplbndstrc[sbnd] — 1 bit per subband for sbnd >= 1.
            state.cpl_bndstrc[0] = false;
            let explicit = e.is_none() || br.read_u32(1)? != 0;
            for i in 1..state.cpl_nsubbnd {
                if explicit {
                    state.cpl_bndstrc[i] = br.read_u32(1)? != 0;
                } else if enhanced.as_ref().is_some_and(|x| x.first_bands) {
                    state.cpl_bndstrc[i] =
                        matches!(usize::from(state.cpl_begf) + i, 8 | 10 | 11 | 13..=17);
                }
            }
            if let Some(x) = enhanced.as_deref_mut() {
                x.first_bands = false;
            }
            // Mantissa-domain coupling range: bins [37 + 12*cplbegf,
            // 37 + 12*(cplendf+3)) per §7.4.2.
            state.cpl_begf_mant = 37 + 12 * state.cpl_begf as usize;
            state.cpl_endf_mant = 37 + 12 * (state.cpl_endf as usize + 3);
            // Derive ncplbnd by merging sub-bands whose cplbndstrc=1.
            state.cpl_nbnd = 1 + state.cpl_bndstrc[1..state.cpl_nsubbnd]
                .iter()
                .filter(|&&joined| !joined)
                .count();
        }
    }

    if let Some(x) = enhanced.as_deref_mut() {
        if !state.cpl_in_use {
            x.first_leak = true;
        }
        for (first, ch) in x.first_coords.iter_mut().zip(&state.channels[..nfchans]) {
            if !state.cpl_in_use || !ch.in_coupling {
                *first = true;
            }
        }
    }
    // §5.4.3.14 cplcoe[ch], §5.4.3.15 mstrcplco[ch], §5.4.3.16 cplcoexp,
    // §5.4.3.17 cplcomant, §5.4.3.18 phsflg[bnd].
    if state.cpl_in_use {
        let mut any = false;
        for ch in 0..nfchans {
            if state.channels[ch].in_coupling {
                // §5.4.3.14 cplcoe[ch] — coupling coordinates present (1 bit).
                let cplcoe = enhanced
                    .as_deref_mut()
                    .is_some_and(|x| std::mem::take(&mut x.first_coords[ch]))
                    || br.read_u32(1)? != 0;
                if cplcoe {
                    any = true;
                    // §5.4.3.15 mstrcplco[ch] — master coupling coord (2 bits).
                    let mstrcplco = br.read_u32(2)? as i32;
                    for bnd in 0..state.cpl_nbnd {
                        // §5.4.3.16 cplcoexp[ch][bnd] — 4 bits.
                        let cplcoexp = br.read_u32(4)? as i32;
                        // §5.4.3.17 cplcomant[ch][bnd] — 4 bits.
                        let cplcomant = br.read_u32(4)? as i32;
                        let mant = if cplcoexp == 15 {
                            cplcomant as f32 / 16.0
                        } else {
                            (cplcomant + 16) as f32 / 32.0
                        };
                        let shift = cplcoexp + 3 * mstrcplco;
                        state.cpl_coord[ch][bnd] = mant * 2f32.powi(-shift);
                    }
                    state.cpl_coord_valid[ch] = true;
                }
            }
        }
        // §5.4.3.18 phsflg[bnd] — only when 2/0, phsflginu, and at
        // least one channel emitted coupling coordinates this block.
        if acmod == 0x2 && state.phsflginu && any {
            for bnd in 0..state.cpl_nbnd {
                state.cpl_phsflg[bnd] = br.read_u32(1)? != 0;
            }
        }
    }

    // §5.4.3.19 rematstr — rematrix strategy (only in 2/0 mode).
    // §5.4.3.20 rematflg[rbnd] — per-band rematrix flag.
    if acmod == 0x2 {
        let rematstr = e.is_some() && blk == 0 || br.read_u32(1)? != 0;
        if rematstr {
            let n_remat = rematrix_bands(state.cpl_in_use, state.cpl_begf);
            for flag in &mut state.rematflg[..n_remat] {
                *flag = br.read_u32(1)? != 0;
            }
        }
    }

    // §5.4.3.21 cplexpstr — coupling exponent strategy (2 bits).
    // §5.4.3.22 chexpstr[ch] — fbw channel exponent strategy (2 bits).
    // §5.4.3.23 lfeexpstr — LFE exponent strategy (1 bit).
    // §5.4.3.24 chbwcod[ch] — channel bandwidth code (6 bits).
    let mut cplexpstr = 0u8;
    let mut chexpstr = [0u8; MAX_FBW];
    let mut lfeexpstr = 0u8;
    if let Some(f) = e {
        cplexpstr = f.cplexpstr_blk[blk];
        chexpstr = f.chexpstr_blk_ch[blk];
        lfeexpstr = f.lfeexpstr[blk];
    } else {
        if state.cpl_in_use {
            cplexpstr = br.read_u32(2)? as u8;
        }
        for value in &mut chexpstr[..nfchans] {
            *value = br.read_u32(2)? as u8;
        }
        if bsi.lfeon {
            lfeexpstr = br.read_u32(1)? as u8;
        }
    }
    // chbwcod — only for non-coupled independent fbw channels with new exponents.
    let mut chbwcod = [0u8; MAX_FBW];
    for ch in 0..nfchans {
        if chexpstr[ch] != 0 && !state.channels[ch].in_coupling {
            chbwcod[ch] = br.read_u32(6)? as u8;
            if chbwcod[ch] > 60 {
                return Err(Error::invalid("ac3: chbwcod > 60"));
            }
        }
    }

    // --- unpack coupling exponents ---
    if state.cpl_in_use && cplexpstr != 0 {
        let cplabsexp = br.read_u32(4)? as i32;
        let cpl_start = state.cpl_begf_mant;
        let cpl_end = state.cpl_endf_mant;
        let grpsize = match cplexpstr {
            1 => 1,
            2 => 2,
            3 => 4,
            _ => 1,
        };
        let ncplgrps = (cpl_end - cpl_start) / (grpsize * 3);
        // Absolute exponent for coupling: cplabsexp << 1 (from 4-bit range 0..15 to full 5-bit 0..30).
        let mut raw_exp = vec![0i32; ncplgrps * 3];
        decode_exponents(
            br,
            cplabsexp << 1,
            ncplgrps,
            cplexpstr as usize,
            &mut raw_exp,
        )?;
        let ch_idx = MAX_FBW;
        // Offset for coupling per spec: cplexp[n + cplstrtmant] = exp[n+1],
        // i.e. the absolute exponent is used as a reference only and the
        // actual exponents start at index 1.
        for (i, e) in raw_exp.iter().enumerate() {
            let idx = cpl_start + i * grpsize;
            for j in 0..grpsize {
                if idx + j < N_COEFFS {
                    state.channels[ch_idx].exp[idx + j] = (*e).clamp(0, 24) as u8;
                }
            }
        }
    }

    // --- unpack fbw channel exponents + gainrng ---
    for ch in 0..nfchans {
        if chexpstr[ch] != 0 {
            let strt = 0usize;
            let end = if state.channels[ch].in_coupling {
                state.cpl_begf_mant
            } else {
                37 + 3 * (chbwcod[ch] as usize + 12)
            };
            state.channels[ch].end_mant = end;

            let absexp = br.read_u32(4)? as i32;
            let grpsize = match chexpstr[ch] {
                1 => 1,
                2 => 2,
                3 => 4,
                _ => 1,
            };
            // Guard against `end == 0` (rare: a fully-coupled channel
            // whose cpl_begf_mant lands at 0 has no independent
            // exponents). Without this guard the `(end - 1) / k` term
            // would underflow under debug arithmetic and panic the
            // decoder mid-frame.
            let nchgrps = if end == 0 {
                0usize
            } else {
                match chexpstr[ch] {
                    1 => (end - 1) / 3,
                    2 => (end - 1 + 3) / 6,
                    3 => (end - 1 + 9) / 12,
                    _ => 0,
                }
            };
            let mut raw_exp = vec![0i32; nchgrps * 3];
            decode_exponents(br, absexp, nchgrps, chexpstr[ch] as usize, &mut raw_exp)?;
            // Place: exp[0] = absexp; exp[i*grpsize + 1 + j] = raw_exp[i]
            state.channels[ch].exp[strt] = absexp.clamp(0, 24) as u8;
            for (i, e) in raw_exp.iter().enumerate() {
                let base = i * grpsize + 1;
                for j in 0..grpsize {
                    if base + j < end {
                        state.channels[ch].exp[base + j] = (*e).clamp(0, 24) as u8;
                    }
                }
            }
            let _gainrng = br.read_u32(2)?;
        } else if blk == 0 {
            return Err(Error::invalid("ac3: chexpstr=0 in block 0"));
        }
    }

    // --- unpack LFE exponents ---
    if bsi.lfeon {
        let lfe_ch = MAX_FBW + 1;
        state.channels[lfe_ch].end_mant = 7;
        if lfeexpstr != 0 {
            let absexp = br.read_u32(4)? as i32;
            let nlfegrps = 2usize;
            let mut raw_exp = vec![0i32; nlfegrps * 3];
            decode_exponents(br, absexp, nlfegrps, 1, &mut raw_exp)?;
            state.channels[lfe_ch].exp[0] = absexp.clamp(0, 24) as u8;
            for (i, e) in raw_exp.iter().enumerate() {
                if i + 1 < 7 {
                    state.channels[lfe_ch].exp[i + 1] = (*e).clamp(0, 24) as u8;
                }
            }
        }
    }

    // §5.4.3.30 baie — bit-allocation info exists (1 bit).
    // §5.4.3.31-35 sdcycod/fdcycod/sgaincod/dbpbcod/floorcod parametric
    // masking words, present iff baie.
    let baie = e.is_none_or(|f| f.bamode) && br.read_u32(1)? != 0;
    if baie {
        state.sdcycod = br.read_u32(2)? as u8;
        state.fdcycod = br.read_u32(2)? as u8;
        state.sgaincod = br.read_u32(2)? as u8;
        state.dbpbcod = br.read_u32(2)? as u8;
        state.floorcod = br.read_u32(3)? as u8;
    }
    // §5.4.3.36 snroffste — SNR-offset block flag (1 bit).
    if let Some(f) = e {
        if f.snroffststr != 0 && (blk == 0 || br.read_u32(1)? != 0) {
            state.snroffst_coarse = br.read_u32(6)? as u8;
            if f.snroffststr == 1 {
                let fine = br.read_u32(4)? as u8;
                state.fsnroffst.fill(fine);
                state.cpl_fsnroffst = fine;
                state.lfefsnroffst = fine;
            } else {
                if state.cpl_in_use {
                    state.cpl_fsnroffst = br.read_u32(4)? as u8;
                }
                for v in &mut state.fsnroffst[..nfchans] {
                    *v = br.read_u32(4)? as u8;
                }
                if bsi.lfeon {
                    state.lfefsnroffst = br.read_u32(4)? as u8;
                }
            }
        }
        if f.frmfgaincode && br.read_u32(1)? != 0 {
            if state.cpl_in_use {
                state.cpl_fgaincod = br.read_u32(3)? as u8;
            }
            for v in &mut state.fgaincod[..nfchans] {
                *v = br.read_u32(3)? as u8;
            }
            if bsi.lfeon {
                state.lfefgaincod = br.read_u32(3)? as u8;
            }
        }
        if enhanced.as_ref().is_some_and(|x| x.independent) && br.read_u32(1)? != 0 {
            br.skip(10)?;
        }
    } else {
        let snroffste = br.read_u32(1)? != 0;
        if snroffste {
            // §5.4.3.37 csnroffst — coarse SNR offset (6 bits).
            state.snroffst_coarse = br.read_u32(6)? as u8;
            if state.cpl_in_use {
                // §5.4.3.38 cplfsnroffst (4 bits), §5.4.3.39 cplfgaincod (3 bits).
                state.cpl_fsnroffst = br.read_u32(4)? as u8;
                state.cpl_fgaincod = br.read_u32(3)? as u8;
            }
            for ch in 0..nfchans {
                // §5.4.3.40 fsnroffst[ch] (4 bits), §5.4.3.41 fgaincod[ch] (3 bits).
                state.fsnroffst[ch] = br.read_u32(4)? as u8;
                state.fgaincod[ch] = br.read_u32(3)? as u8;
            }
            if bsi.lfeon {
                // §5.4.3.42 lfefsnroffst (4 bits), §5.4.3.43 lfefgaincod (3 bits).
                state.lfefsnroffst = br.read_u32(4)? as u8;
                state.lfefgaincod = br.read_u32(3)? as u8;
            }
        }
    }
    // §5.4.3.44 cplleake — coupling leak init flag (1 bit).
    // §5.4.3.45 cplfleak (3 bits), §5.4.3.46 cplsleak (3 bits).
    if state.cpl_in_use {
        let cplleake =
            enhanced.is_some_and(|x| std::mem::take(&mut x.first_leak)) || br.read_u32(1)? != 0;
        if cplleake {
            state.cpl_fleak = br.read_u32(3)? as u8;
            state.cpl_sleak = br.read_u32(3)? as u8;
        }
    }

    // §5.4.3.47 deltbaie — delta bit allocation info exists (1 bit).
    // §5.4.3.48-57 — per-channel + coupling delta bit allocation segments.
    // §7.2.2.6 — apply per-band ±6 dB mask offsets BEFORE final bit
    // allocation. Critical for transient blocks where the encoder uses
    // dba to lift the masking floor in low-energy bands so they don't
    // get assigned mantissa bits the encoder needs for the burst peak.
    let deltbaie = e.is_none_or(|f| f.dbaflde) && br.read_u32(1)? != 0;
    if deltbaie {
        let cpl_idx = MAX_FBW;
        let mut cpldeltbae = 0u32;
        if state.cpl_in_use {
            cpldeltbae = br.read_u32(2)?;
        }
        let mut deltbae = [0u32; MAX_FBW];
        for value in &mut deltbae[..nfchans] {
            *value = br.read_u32(2)?;
        }
        // Per Table 5.16: 0=reuse, 1=new info, 2=no delta this block, 3=reserved.
        if state.cpl_in_use {
            match cpldeltbae {
                1 => {
                    let nseg = (br.read_u32(3)? + 1) as usize;
                    state.deltnseg[cpl_idx] = nseg.min(8);
                    for seg in 0..state.deltnseg[cpl_idx] {
                        state.deltoffst[cpl_idx][seg] = br.read_u32(5)? as u8;
                        state.deltlen[cpl_idx][seg] = br.read_u32(4)? as u8;
                        state.deltba[cpl_idx][seg] = br.read_u32(3)? as u8;
                    }
                }
                2 => {
                    // "perform no delta alloc" — clear segments for this block.
                    state.deltnseg[cpl_idx] = 0;
                }
                _ => {
                    // 0 = reuse previous; 3 = reserved (treat as reuse to stay
                    // robust against malformed streams).
                }
            }
        }
        for ch in 0..nfchans {
            match deltbae[ch] {
                1 => {
                    let nseg = (br.read_u32(3)? + 1) as usize;
                    state.deltnseg[ch] = nseg.min(8);
                    for seg in 0..state.deltnseg[ch] {
                        state.deltoffst[ch][seg] = br.read_u32(5)? as u8;
                        state.deltlen[ch][seg] = br.read_u32(4)? as u8;
                        state.deltba[ch][seg] = br.read_u32(3)? as u8;
                    }
                }
                2 => {
                    state.deltnseg[ch] = 0;
                }
                _ => {}
            }
        }
    } else if blk == 0 {
        // §5.4.3.47 spec: "If deltbaie is '0' in block 0, then cpldeltbae
        // and deltbae[ch] are set to the binary value '10', and no delta
        // bit allocation is applied." This means clear all segments.
        state.deltnseg.fill(0);
    }

    // §5.4.3.58 skiple — skip-length-exists flag (1 bit).
    // §5.4.3.59 skipl — skip length in *bytes* (9 bits).
    // §5.4.3.60 skipfld — `skipl × 8` skip-data bits.
    let skiple = e.is_none_or(|f| f.skipflde) && br.read_u32(1)? != 0;
    if skiple {
        let skipl = br.read_u32(9)?;
        br.skip(skipl * 8)?;
    }

    // --- run bit allocation per channel ---
    for ch in 0..nfchans {
        let end = state.channels[ch].end_mant;
        allocation::run_bit_allocation(
            state,
            ch,
            0,
            end,
            bsi.rate_code,
            bsi.rate_shift,
            state.fsnroffst[ch],
            state.fgaincod[ch],
            false,
        );
    }
    if state.cpl_in_use {
        let start = state.cpl_begf_mant;
        let end = state.cpl_endf_mant;
        allocation::run_bit_allocation(
            state,
            MAX_FBW,
            start,
            end,
            bsi.rate_code,
            bsi.rate_shift,
            state.cpl_fsnroffst,
            state.cpl_fgaincod,
            true,
        );
    }
    if bsi.lfeon {
        let lfe_ch = MAX_FBW + 1;
        allocation::run_bit_allocation(
            state,
            lfe_ch,
            0,
            7,
            bsi.rate_code,
            bsi.rate_shift,
            state.lfefsnroffst,
            state.lfefgaincod,
            false,
        );
    }

    coefficients::unpack_mantissas(state, bsi, br, noise)?;

    Ok(())
}
pub(crate) fn decode_exponents(
    br: &mut BitReader,
    absexp: i32,
    ngrps: usize,
    _expstr: usize,
    out: &mut [i32],
) -> Result<()> {
    // Spec §7.1.3 pseudo-code: unpack mapped values, convert to dexp
    // (subtract 2), then prefix-sum with the seeding absolute exponent.
    let mut prev = absexp;
    for grp in 0..ngrps {
        let gexp = br.read_u32(7)? as i32;
        let m1 = gexp / 25;
        let m2 = (gexp % 25) / 5;
        let m3 = (gexp % 25) % 5;
        let dexp0 = m1 - 2;
        let dexp1 = m2 - 2;
        let dexp2 = m3 - 2;
        let e0 = prev + dexp0;
        let e1 = e0 + dexp1;
        let e2 = e1 + dexp2;
        out[grp * 3] = e0;
        out[grp * 3 + 1] = e1;
        out[grp * 3 + 2] = e2;
        prev = e2;
    }
    // Post-chain, clamp each exponent to the valid 0..=24 range. Encoders
    // that overshoot (e.g. when encoding an exactly-zero channel after
    // rematrix) rely on this for sane decoder output.
    for v in out.iter_mut() {
        *v = (*v).clamp(0, 24);
    }
    Ok(())
}
