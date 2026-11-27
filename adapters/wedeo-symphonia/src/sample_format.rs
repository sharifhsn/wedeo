use std::sync::Arc;

use symphonia::core::{
    audio::{AudioBuffer, AudioBufferRef, Signal},
    sample::Sample,
};
use wedeo_core::{
    AudioBlock, BufferPool, ChannelLayout, Rational, Result, SampleFormat, Timestamp,
};

/// Convert directly into a pooled packed plane. Hoist the channel lookup out
/// of the sample loop, preserving the existing last-channel fallback.
fn interleave<S: Sample, const N: usize>(
    src: &AudioBuffer<S>,
    channels: usize,
    pool: &Arc<BufferPool>,
    bytes: impl Fn(S) -> [u8; N],
) -> Result<wedeo_core::Buffer> {
    let count = src
        .frames()
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(N))
        .ok_or_else(|| wedeo_core::Error::invalid_data("audio", "decoded PCM size overflow"))?;
    let mut buffer = pool.acquire_reused(count);
    let output = buffer
        .try_data_mut()
        .ok_or_else(|| wedeo_core::Error::internal("audio", "output buffer is not writable"))?;
    let words = output.as_chunks_mut::<N>().0;
    let available = src.spec().channels.count();
    if available == 0 && count != 0 {
        return Err(wedeo_core::Error::invalid_data(
            "audio",
            "no decoded channels",
        ));
    }
    if count != 0 {
        match channels {
            1 => {
                for (dst, &value) in words.iter_mut().zip(src.chan(0)) {
                    *dst = bytes(value);
                }
            }
            2 => {
                let left = src.chan(0);
                let right = src.chan(1.min(available - 1));
                for ((dst, &l), &r) in words.as_chunks_mut::<2>().0.iter_mut().zip(left).zip(right)
                {
                    *dst = [bytes(l), bytes(r)];
                }
            }
            _ => {
                for ch in 0..channels {
                    let input = src.chan(ch.min(available - 1));
                    for (dst, &value) in words[ch..].iter_mut().step_by(channels).zip(input) {
                        *dst = bytes(value);
                    }
                }
            }
        }
    }
    Ok(buffer)
}

/// Convert a symphonia `AudioBufferRef` to a wedeo `AudioBlock`.
///
/// Symphonia decodes into planar typed buffers. We interleave them into a
/// single packed buffer matching FFmpeg's default packed output format.
pub fn audio_buffer_to_block(
    buf: &AudioBufferRef<'_>,
    sample_rate: u32,
    channel_layout: ChannelLayout,
    pts: Timestamp,
    pkt_duration: i64,
    time_base: Rational,
    pool: &Arc<BufferPool>,
) -> Result<AudioBlock> {
    let spec_channels = buf.spec().channels.count();
    let nb_channels = (channel_layout.nb_channels as usize)
        .max(spec_channels)
        .max(1);
    let nb_samples = buf.frames() as u32;
    let (sample_format, plane) = match buf {
        AudioBufferRef::U8(b) => (SampleFormat::U8, interleave(b, nb_channels, pool, |v| [v])?),
        AudioBufferRef::S8(b) => (
            SampleFormat::U8,
            interleave(b, nb_channels, pool, |v| [(v as u8) ^ 128])?,
        ),
        AudioBufferRef::S16(b) => (
            SampleFormat::S16,
            interleave(b, nb_channels, pool, i16::to_ne_bytes)?,
        ),
        AudioBufferRef::U16(b) => (
            SampleFormat::S16,
            interleave(b, nb_channels, pool, |v| (v ^ 0x8000).to_ne_bytes())?,
        ),
        AudioBufferRef::S24(b) => (
            SampleFormat::S32,
            interleave(b, nb_channels, pool, |v| (v.0 << 8).to_ne_bytes())?,
        ),
        AudioBufferRef::U24(b) => (
            SampleFormat::S32,
            interleave(b, nb_channels, pool, |v| {
                ((v.0 << 8) ^ 0x80000000).to_ne_bytes()
            })?,
        ),
        AudioBufferRef::S32(b) => (
            SampleFormat::S32,
            interleave(b, nb_channels, pool, i32::to_ne_bytes)?,
        ),
        AudioBufferRef::U32(b) => (
            SampleFormat::S32,
            interleave(b, nb_channels, pool, |v| (v ^ 0x80000000).to_ne_bytes())?,
        ),
        AudioBufferRef::F32(b) => (
            SampleFormat::F32,
            interleave(b, nb_channels, pool, f32::to_ne_bytes)?,
        ),
        AudioBufferRef::F64(b) => (
            SampleFormat::F64,
            interleave(b, nb_channels, pool, f64::to_ne_bytes)?,
        ),
    };
    let mut block = AudioBlock::new(
        vec![plane],
        nb_samples,
        sample_format,
        sample_rate,
        channel_layout,
    );
    set_packet_time(&mut block, pts, pkt_duration, time_base);
    Ok(block)
}

pub(crate) fn packed_f32_block(
    pcm: &[f32],
    frames: usize,
    rate: u32,
    layout: ChannelLayout,
    pool: &Arc<BufferPool>,
) -> symphonia::core::errors::Result<AudioBlock> {
    use symphonia::core::errors::{Error, decode_error};
    if pcm.len() != frames * layout.nb_channels as usize {
        return decode_error("invalid decoded PCM size");
    }
    let mut plane = pool.acquire_reused(std::mem::size_of_val(pcm));
    let output = plane
        .try_data_mut()
        .ok_or(Error::DecodeError("shared PCM output buffer"))?;
    for (word, v) in output.as_chunks_mut::<4>().0.iter_mut().zip(pcm) {
        *word = v.to_ne_bytes();
    }
    Ok(AudioBlock::new(
        vec![plane],
        frames as u32,
        SampleFormat::F32,
        rate,
        layout,
    ))
}

pub(crate) fn set_packet_time(
    block: &mut AudioBlock,
    pts: Timestamp,
    pkt_duration: i64,
    time_base: Rational,
) {
    block.pts = pts;
    block.duration = if pkt_duration > 0 {
        pkt_duration
    } else {
        i64::from(block.nb_samples)
    };
    block.time_base = if time_base.is_valid() {
        time_base
    } else {
        Rational::new(1, block.sample_rate.max(1) as i32)
    };
}
