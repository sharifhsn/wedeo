//! Bounded, file-fed signed PCM conversion for short audio clips.
use wedeo_core::{Error, Result};

use crate::{PolyphaseResampler, SwrPolyphaseConfig};

const OUTPUT_RATE: u32 = 16_000;
const MAX_SECONDS: usize = 12;

/// Maximum input bytes for a 12-second interleaved s16le clip.
pub fn input_limit(rate: u32, channels: u16) -> Result<usize> {
    if !(8_000..=96_000).contains(&rate) || !(1..=2).contains(&channels) {
        return Err(Error::invalid_argument(
            "pcm16k",
            "expected 8000–96000 Hz and one or two channels",
        ));
    }
    Ok(rate as usize * MAX_SECONDS * usize::from(channels) * 2)
}

/// Convert one complete raw clip to little-endian mono 16 kHz PCM.
/// Validation finishes before returning output. A clip too short to initialize the
/// rate converter after EOS reflection can legitimately produce zero samples.
pub fn convert(input: &[u8], rate: u32, channels: u16) -> Result<Vec<u8>> {
    let limit = input_limit(rate, channels)?;
    let stride = usize::from(channels) * 2;
    if input.is_empty() || input.len() > limit || !input.len().is_multiple_of(stride) {
        return Err(Error::invalid_argument(
            "pcm16k",
            "expected 1 frame to 12 seconds of complete s16le frames",
        ));
    }
    if rate == OUTPUT_RATE && channels == 1 {
        return Ok(input.to_vec());
    }
    let sums = input.chunks_exact(stride).map(|frame| {
        frame
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| i32::from(i16::from_le_bytes(*s)))
            .sum::<i32>()
    });
    if rate == OUTPUT_RATE {
        return Ok(sums
            .flat_map(|sum| (((sum + 1) >> 1) as i16).to_le_bytes())
            .collect());
    }

    let mut mono: Vec<f32> = sums.map(|sum| sum as f32 / f32::from(channels)).collect();
    let mut resampler =
        PolyphaseResampler::new(SwrPolyphaseConfig::new(rate, OUTPUT_RATE), 1, false)?;
    let taps = resampler.filter_length();
    let short = mono.len() <= taps;
    if short {
        // swresample reflects the right boundary before initializing the left
        // boundary if the complete input fits in the initial filter window.
        let n = mono.len();
        let reflected = n.div_ceil(2);
        if n + reflected <= taps {
            return Ok(Vec::new());
        }
        for i in 0..reflected {
            mono.push(mono[n - 1 - i]);
        }
    }
    resampler.push_f32(&[&mono], mono.len())?;
    let mut out = Vec::with_capacity(
        (input.len() / stride * OUTPUT_RATE as usize).div_ceil(rate as usize) * 2,
    );
    let mut slab = [0.0_f32; 1024];
    let mut drain = |r: &mut PolyphaseResampler| -> Result<()> {
        loop {
            let n = r.drain_f32_slab(&mut slab, 1024, 1024)?;
            if n == 0 {
                break;
            }
            out.extend(
                slab[..n]
                    .iter()
                    .flat_map(|s| (s.round_ties_even() as i16).to_le_bytes()),
            );
        }
        Ok(())
    };
    drain(&mut resampler)?;
    if !short {
        resampler.flush();
        drain(&mut resampler)?;
    }
    Ok(out)
}
