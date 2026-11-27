//! Extract ALACSpecificConfig from the transport representations accepted by
//! FFmpeg's CAF and MOV readers. A raw cookie may include channel layout data.

use wedeo_core::{Error, Result};

pub fn magic_cookie(mut data: &[u8]) -> Result<&[u8]> {
    if data.get(4..12) == Some(b"frmaalac") {
        if data.get(..4) != Some(&12u32.to_be_bytes()) || data.get(16..20) != Some(b"alac") {
            return Err(Error::invalid_data("alac", "invalid CAF ALAC cookie"));
        }
        data = &data[12..];
    }
    if data.get(4..8) == Some(b"alac") {
        let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        if !matches!(size, 36 | 60) || size > data.len() {
            return Err(Error::invalid_data("alac", "invalid ALAC atom size"));
        }
        data = &data[8..size];
    }
    match data.len() {
        24 | 48 => Ok(data),
        28 | 52 if data.starts_with(&[0; 4]) => Ok(&data[4..]),
        _ => Err(Error::invalid_data(
            "alac",
            "invalid ALAC configuration length or version",
        )),
    }
}

/// FFmpeg alac_data.c, indexed by channel count minus one. ALAC element
/// order is independent of interleaved WAVE speaker order.
pub const SPEAKER_MASKS: [u32; 8] = [4, 3, 7, 0x107, 0x37, 0x3f, 0x13f, 0xff];

pub fn apply_cookie(params: &mut wedeo_core::AudioStreamParams, bytes: &[u8]) -> Result<()> {
    let c = magic_cookie(bytes)?;
    let count = usize::from(c[9]);
    let frame = u32::from_be_bytes(c[..4].try_into().unwrap());
    let rate = u32::from_be_bytes(c[20..24].try_into().unwrap());
    if !(1..=8).contains(&count)
        || !matches!(c[5], 16 | 20 | 24 | 32)
        || c[4] != 0
        || !(1..=4096 * 4096).contains(&frame)
        || rate == 0
        || rate > i32::MAX as u32
    {
        return Err(Error::invalid_data(
            "alac",
            "invalid Apple Lossless configuration",
        ));
    }
    params.sample_rate = rate;
    params.bits_per_coded_sample = u32::from(c[5]);
    // The cookie states the maximum packet length. Only a container declaration
    // can establish a fixed packet duration (CAF desc or Matroska DefaultDuration).
    params.channel_layout =
        wedeo_core::ChannelLayout::from_wav_channel_mask(SPEAKER_MASKS[count - 1]);
    Ok(())
}

/// Rank ALAC's eight legal layouts using the channel substitutions and LFE
/// treatment from libavfilter/avfiltergraph.c (swap_channel_layouts_on_filter).
pub fn encoder_layout(src: &wedeo_core::ChannelLayout) -> wedeo_core::ChannelLayout {
    let Some(mask) = src.wav_channel_mask() else {
        return wedeo_core::ChannelLayout::from_wav_channel_mask(
            SPEAKER_MASKS[src.nb_channels.clamp(1, 8) as usize - 1],
        );
    };
    if SPEAKER_MASKS.contains(&mask) {
        return src.clone();
    }
    let best = SPEAKER_MASKS
        .into_iter()
        .max_by_key(|&target| {
            let (mut input, mut out) = (mask, target);
            let mut score = 0i32;
            for (from, to) in [
                (3, 0xc0),
                (3, 4),
                (0xc0, 3),
                (0xc0, 4),
                (4, 3),
                (4, 0xc0),
                (0x600, 0x30),
                (0x600, 0x100),
                (0x30, 0x600),
                (0x30, 0x100),
                (0x100, 0x30),
                (0x100, 0x600),
            ] {
                if input & from != 0 && out & from == 0 && out & to != 0 && input & to == 0 {
                    input &= !from;
                    out &= !to;
                    score += 10 * to.count_ones() as i32 - 2;
                }
            }
            score += 10 * (input & out).count_ones() as i32
                - 5 * (out & !input & !8).count_ones() as i32;
            (score, -(target.count_ones() as i32))
        })
        .unwrap();
    wedeo_core::ChannelLayout::from_wav_channel_mask(best)
}

/// The first SCE or CPE carries the exact count on a partial ALAC packet.
pub fn packet_frames(packet: &[u8], block: u32) -> Result<u32> {
    let mut bits = wedeo_core::BitReader::new(packet);
    if bits.read_bits(3)? > 1 {
        return Err(Error::invalid_data("alac", "expected an audio element"));
    }
    bits.skip_bits(16)?;
    let partial = bits.read_bool()?;
    bits.skip_bits(3)?;
    let frames = if partial { bits.read_bits(32)? } else { block };
    if frames == 0 || frames > block {
        return Err(Error::invalid_data("alac", "invalid frame sample count"));
    }
    Ok(frames)
}
