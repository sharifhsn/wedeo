//! Full-width integer FLAC. flacenc's prediction path supports up to 24 bits.
//! Compare constant, fixed predictor and verbatim representations per channel.
use oxideav_core::bits::BitWriter;
use wedeo_core::Result;

fn rate_code(rate: u32) -> (u8, u16) {
    const RATES: [u32; 11] = [
        88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
    ];
    if let Some(i) = RATES.iter().position(|&r| r == rate) {
        (1 + i as u8, 0)
    } else if rate.is_multiple_of(1000) && rate < 255000 {
        (12, (rate / 1000) as u16)
    } else if rate.is_multiple_of(10) && rate < 655350 {
        (14, (rate / 10) as u16)
    } else if rate < 65535 {
        (13, rate as u16)
    } else {
        (0, 0)
    }
}

pub(super) fn encode(
    pcm: &[i32],
    channels: usize,
    bits: u8,
    rate: u32,
    number: u32,
) -> Result<Vec<u8>> {
    let n = pcm.len() / channels;
    let size_code = if n <= 256 { 6 } else { 7 };
    // The raw parser uses the frame's rate when assigning packet durations.
    let (rate_code, extra) = rate_code(rate);
    let precision = match bits {
        16 => 4,
        24 => 6,
        32 => 7,
        _ => 0,
    };
    let mut frame = vec![
        0xff,
        0xf8,
        size_code << 4 | rate_code,
        (((channels - 1) as u8) << 4) | precision << 1,
    ];
    if number < 128 {
        frame.push(number as u8);
    } else {
        let used = 32 - number.leading_zeros();
        let bytes = (used - 1).div_ceil(5).max(2);
        frame.push((0xffu8 << (8 - bytes)) | ((number >> (6 * (bytes - 1))) as u8));
        for shift in (0..bytes - 1).rev() {
            frame.push(0x80 | ((number >> (6 * shift)) & 63) as u8);
        }
    }
    if size_code == 6 {
        frame.push((n - 1) as u8);
    } else {
        frame.extend_from_slice(&((n - 1) as u16).to_be_bytes());
    }
    match rate_code {
        12 => frame.push(extra as u8),
        13 | 14 => frame.extend_from_slice(&extra.to_be_bytes()),
        _ => {}
    }
    frame.push(oxideav_flac::crc::crc8(&frame));
    let mut body = BitWriter::new();
    let mut samples = Vec::with_capacity(n);
    for ch in 0..channels {
        samples.clear();
        samples.extend(pcm.chunks_exact(channels).map(|x| x[ch]));
        subframe(&mut body, &mut samples, bits);
    }
    body.align_to_byte_zero();
    frame.extend(body.into_bytes());
    let crc = oxideav_flac::crc::crc16(&frame);
    frame.extend_from_slice(&crc.to_be_bytes());
    Ok(frame)
}

fn subframe(out: &mut BitWriter, samples: &mut [i32], bits: u8) {
    let first = samples[0];
    if samples.iter().all(|&x| x == first) {
        out.write_u32(0, 8);
        out.write_u32(first as u32, u32::from(bits));
        return;
    }
    let wasted = samples
        .iter()
        .copied()
        .fold(0, |mask, v| mask | v)
        .trailing_zeros()
        .min(u32::from(bits) - 1);
    let width = u32::from(bits) - wasted;
    if wasted != 0 {
        for s in &mut *samples {
            *s >>= wasted;
        }
    }
    let mut best = u64::from(width) * samples.len() as u64;
    let mut codes = Vec::with_capacity(samples.len());
    let mut selected = None;
    for order in 0..=4.min(samples.len() - 1) {
        codes.clear();
        let mut sum = 0u64;
        for i in order..samples.len() {
            let x = |lag: usize| i64::from(samples[i - lag]);
            let diff = match order {
                0 => x(0),
                1 => x(0) - x(1),
                2 => x(0) - 2 * x(1) + x(2),
                3 => x(0) - 3 * x(1) + 3 * x(2) - x(3),
                _ => x(0) - 4 * x(1) + 6 * x(2) - 4 * x(3) + x(4),
            };
            if !(-i64::from(i32::MAX)..=i64::from(i32::MAX)).contains(&diff) {
                break;
            }
            let u = ((diff << 1) ^ (diff >> 63)) as u32;
            codes.push(u);
            sum += u64::from(u);
        }
        if codes.len() != samples.len() - order {
            continue;
        }
        let count = codes.len() as u64;
        let mid = (sum / count + 1).ilog2().min(30);
        for k in mid.saturating_sub(1)..=(mid + 1).min(30) {
            let param = if k < 15 { 4 } else { 5 };
            let size = order as u64 * u64::from(width)
                + 6
                + param
                + count * u64::from(k + 1)
                + codes.iter().map(|u| u64::from(u >> k)).sum::<u64>();
            if size < best {
                best = size;
                selected = Some((order, k, codes.clone()));
            }
        }
    }
    let typ = selected
        .as_ref()
        .map_or(1, |(order, _, _)| 8 + *order as u32);
    out.write_u32((typ << 1) | u32::from(wasted != 0), 8);
    if wasted != 0 {
        out.write_u32(1, wasted);
    }
    if let Some((order, k, codes)) = selected {
        for &s in &samples[..order] {
            out.write_u32(s as u32, width);
        }
        let method = u32::from(k >= 15);
        out.write_u32(method, 2);
        out.write_u32(0, 4);
        out.write_u32(k, 4 + method);
        for u in codes {
            let mut q = u >> k;
            while q >= 32 {
                out.write_u32(0, 32);
                q -= 32;
            }
            out.write_u32(1, q + 1);
            if k != 0 {
                out.write_u32(u, k);
            }
        }
    } else {
        for &s in samples.iter() {
            out.write_u32(s as u32, width);
        }
    }
}
