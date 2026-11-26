//! Sample-width and packing conversions from libswresample/audioconvert.c.
//! Aligning the most significant bit preserves signed arithmetic shifts,
//! including all 64 source bits across a packing-only conversion.

use wedeo_core::SampleFormat;

#[derive(Clone, Copy)]
pub(super) struct IntegerCast {
    source: SampleFormat,
    destination: SampleFormat,
    channels: usize,
}

impl IntegerCast {
    pub fn new(source: SampleFormat, destination: SampleFormat, channels: usize) -> Option<Self> {
        let integer = |fmt: SampleFormat| {
            matches!(
                fmt.packed(),
                SampleFormat::U8 | SampleFormat::S16 | SampleFormat::S32 | SampleFormat::S64
            )
        };
        (integer(source) && integer(destination)).then_some(Self {
            source,
            destination,
            channels,
        })
    }

    pub fn write_plane<'a>(
        &self,
        plane: usize,
        start: usize,
        count: usize,
        source: &impl Fn(usize) -> &'a [u8],
        dst: &mut [u8],
    ) {
        let dst_channels = if self.destination.is_planar() {
            1
        } else {
            self.channels
        };
        let dst_width = self.destination.bytes_per_sample();
        let src_width = self.source.bytes_per_sample();
        let src_stride = if self.source.is_planar() {
            src_width
        } else {
            src_width * self.channels
        };
        for lane in 0..dst_channels {
            let channel = plane * dst_channels + lane;
            let (input, offset) = if self.source.is_planar() {
                (source(channel), 0)
            } else {
                (source(0), channel * src_width)
            };
            let frames = &input[start * src_stride..(start + count) * src_stride];
            for (frame, out) in frames
                .chunks_exact(src_stride)
                .zip(dst.chunks_exact_mut(dst_channels * dst_width))
            {
                let s = &frame[offset..offset + src_width];
                let value = match src_width {
                    1 => i64::from((s[0] ^ 128) as i8) << 56,
                    2 => i64::from(i16::from_ne_bytes(s.try_into().unwrap())) << 48,
                    4 => i64::from(i32::from_ne_bytes(s.try_into().unwrap())) << 32,
                    8 => i64::from_ne_bytes(s.try_into().unwrap()),
                    _ => unreachable!(),
                };
                let d = &mut out[lane * dst_width..(lane + 1) * dst_width];
                match dst_width {
                    1 => d[0] = (value >> 56) as u8 ^ 128,
                    2 => d.copy_from_slice(&((value >> 48) as i16).to_ne_bytes()),
                    4 => d.copy_from_slice(&((value >> 32) as i32).to_ne_bytes()),
                    8 => d.copy_from_slice(&value.to_ne_bytes()),
                    _ => unreachable!(),
                }
            }
        }
    }
}
