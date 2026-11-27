//! Weighted, packed floating-point accumulation for audio composition.
use wedeo_core::{AudioBlock, Buffer, Error, Result, SampleFormat};
pub fn mix_packed_float(weights: &[f64], blocks: &[AudioBlock]) -> Result<AudioBlock> {
    let first = blocks
        .first()
        .ok_or_else(|| Error::invalid_argument("amix", "empty input"))?;
    if weights.len() != blocks.len()
        || !matches!(first.format, SampleFormat::F32 | SampleFormat::F64)
    {
        return Err(Error::invalid_argument(
            "amix",
            "expected weighted packed float inputs",
        ));
    }
    let size = first.bytes_per_plane();
    let mut output = Buffer::new(size);
    let dst = output.try_data_mut().unwrap();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let fma = std::is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let fma = false;
    for (b, &w) in blocks.iter().zip(weights) {
        if b.format != first.format
            || b.channel_layout != first.channel_layout
            || b.nb_samples != first.nb_samples
            || b.sample_rate != first.sample_rate
            || b.planes.len() != 1
        {
            return Err(Error::invalid_argument("amix", "incompatible mix block"));
        }
        let src = b.planes[0]
            .data()
            .get(..size)
            .ok_or_else(|| Error::invalid_data("amix", "short PCM plane"))?;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let consumed = if let Some(simd) = fearless_simd::Level::new().as_avx2() {
            accumulate_avx2(simd, dst, src, b.format, w)
        } else {
            0
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let consumed = 0;
        let src = &src[consumed..];
        let dst = &mut dst[consumed..];
        if b.format == SampleFormat::F32 {
            for (word, sample) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                let v = f32::from_ne_bytes(*sample);
                let a = f32::from_ne_bytes(*word);
                *word = if fma {
                    v.mul_add(w as f32, a)
                } else {
                    v * w as f32 + a
                }
                .to_ne_bytes();
            }
        } else {
            for (word, sample) in dst
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<8>().0)
            {
                let v = f64::from_ne_bytes(*sample);
                let a = f64::from_ne_bytes(*word);
                *word = if fma { v.mul_add(w, a) } else { v * w + a }.to_ne_bytes();
            }
        }
    }
    let mut result = first.clone();
    result.planes = vec![output];
    Ok(result)
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn accumulate_avx2(
    simd: fearless_simd::x86::Avx2,
    dst: &mut [u8],
    src: &[u8],
    fmt: SampleFormat,
    weight: f64,
) -> usize {
    use fearless_simd::{f32x8, f64x4, prelude::*, u8x32};
    simd.vectorize(|| {
        let out = dst.as_chunks_mut::<32>().0;
        let count = out.len() * 32;
        if fmt == SampleFormat::F32 {
            let w = f32x8::splat(simd, weight as f32);
            for (d, s) in out.iter_mut().zip(src.as_chunks::<32>().0) {
                let x = f32x8::from_bytes(u8x32::from_slice(simd, s));
                let a = f32x8::from_bytes(u8x32::from_slice(simd, d));
                x.mul_add(w, a).to_bytes().store_slice(d);
            }
        } else {
            let w = f64x4::splat(simd, weight);
            for (d, s) in out.iter_mut().zip(src.as_chunks::<32>().0) {
                let x = f64x4::from_bytes(u8x32::from_slice(simd, s));
                let a = f64x4::from_bytes(u8x32::from_slice(simd, d));
                x.mul_add(w, a).to_bytes().store_slice(d);
            }
        }
        count
    })
}

/// Direct packed S16/float conversion used at the boundaries of the mixer.
/// Return the same clipping count as the ordinary float/dither packing path.
pub(crate) fn cast_packed(
    src: &[u8],
    dst: &mut [u8],
    from: SampleFormat,
    to: SampleFormat,
) -> Option<u64> {
    if !matches!(
        (from, to),
        (SampleFormat::S16, SampleFormat::F32) | (SampleFormat::F32, SampleFormat::S16)
    ) {
        return None;
    }
    let count = dst.len() / to.bytes_per_sample();
    let src = &src[..count * from.bytes_per_sample()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (i, mut clipped) = if let Some(simd) = fearless_simd::Level::new().as_avx2() {
        use fearless_simd::{f32x8, i16x16, i32x8, prelude::*, u8x32};
        simd.vectorize(|| {
            let chunks = count / 16;
            let mut clipped = 0;
            if from == SampleFormat::S16 {
                for (s, d) in src
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<64>().0)
                {
                    let (lo, hi) = i16x16::from_bytes(u8x32::from_slice(simd, s)).widen();
                    (f32x8::float_from(lo) * (1. / 32768.))
                        .to_bytes()
                        .store_slice(&mut d[..32]);
                    (f32x8::float_from(hi) * (1. / 32768.))
                        .to_bytes()
                        .store_slice(&mut d[32..]);
                }
            } else {
                let mut quantize = |s: &[u8]| {
                    let x = f32x8::from_bytes(u8x32::from_slice(simd, s));
                    let finite = x.abs().simd_le(f32::MAX);
                    let v = finite.select(x, f32x8::splat(simd, 0.));
                    let inside =
                        v.simd_ge(-32768.5 / 32768.) & v.simd_lt(32767.5 / 32768.) & finite;
                    clipped += 8 - u64::from(inside.to_bitmask().count_ones());
                    i32x8::truncate_from(
                        (v.max(-1.).min(32767. / 32768.) * 32768.).round_ties_even(),
                    )
                };
                for (s, d) in src
                    .as_chunks::<64>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<32>().0)
                {
                    let lo = quantize(&s[..32]);
                    let hi = quantize(&s[32..]);
                    lo.saturating_narrow(hi).to_bytes().store_slice(d);
                }
            }
            (chunks * 16, clipped)
        })
    } else {
        (0, 0)
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (i, mut clipped) = (0, 0);
    if from == SampleFormat::S16 {
        for (s, d) in src[i * 2..]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst[i * 4..].as_chunks_mut::<4>().0)
        {
            *d = (f32::from(i16::from_ne_bytes(*s)) * (1. / 32768.)).to_ne_bytes();
        }
    } else {
        for (s, d) in src[i * 4..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst[i * 2..].as_chunks_mut::<2>().0)
        {
            let v = (f64::from(f32::from_ne_bytes(*s)) * 32768.).round_ties_even();
            if !v.is_finite() || !(-32768. ..=32767.).contains(&v) {
                clipped += 1;
            }
            *d = (if v.is_finite() { v as i16 } else { 0 }).to_ne_bytes();
        }
    }
    Some(clipped)
}
