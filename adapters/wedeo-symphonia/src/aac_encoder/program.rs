//! AAC-LC spatial element assignment and default element bitrate budgets.
use super::*;
use std::ops::Range;

struct Program {
    front: &'static [u8],
    side: &'static [u8],
    back: &'static [u8],
    lfe: &'static [u8],
    /// Contiguous input speakers assigned to an additional SCE or CPE.
    additional: Range<usize>,
}

impl Program {
    fn layout(layout: &ChannelLayout, force_pce: bool) -> Result<Option<Self>> {
        let channels = layout.nb_channels;
        if !force_pce
            && (1..=6).contains(&channels)
            && layout.channels
                == wedeo_syntax::aac::channel_layout_from_config(channels as u8).channels
        {
            return Ok(None);
        }
        // A pair uses bit 4. Tags 0..3 belong to the bed; tag 4 is the
        // additional element. Entries in each group follow AAC speaker order.
        let (front, side, back, lfe, additional): (&[u8], &[u8], &[u8], &[u8], _) =
            match layout.wav_channel_mask() {
                Some(0x04) => (&[0], &[], &[], &[], 0..0),
                Some(0x03) => (&[0x10], &[], &[], &[], 0..0),
                Some(0x07) => (&[0, 0x11], &[], &[], &[], 0..0),
                Some(0x107) => (&[0, 0x11], &[], &[2], &[], 0..0),
                Some(0x37) => (&[0, 0x11], &[], &[0x12], &[], 0..0),
                Some(0x3f) => (&[0, 0x11], &[], &[0x12], &[3], 0..0),
                Some(0x103) => (&[0x11], &[], &[0], &[], 0..0), // 3.0(back)
                Some(0x33) => (&[0x10], &[], &[0x14], &[], 2..4), // quad
                Some(0x603) => (&[0x10], &[0x14], &[], &[], 2..4), // quad(side)
                Some(0x607) => (&[0, 0x11], &[0x12], &[], &[], 0..0), // 5.0(side)
                Some(0x60f) => (&[0, 0x11], &[0x12], &[], &[3], 0..0), // 5.1(side)
                Some(0x707) => (&[0, 0x11], &[0x12], &[4], &[], 3..4), // 6.0
                Some(0x137) => (&[0, 0x11], &[], &[0x12, 4], &[], 5..6), // hexagonal
                Some(0x70f) => (&[0, 0x11], &[0x12], &[4], &[3], 4..5), // 6.1
                Some(0x13f) => (&[0, 0x11], &[], &[0x12, 4], &[3], 6..7), // 6.1(back)
                Some(0x637) => (&[0, 0x11], &[0x14], &[0x12], &[], 5..7), // 7.0
                Some(0x6c7) => (&[0, 0x14, 0x11], &[0x12], &[], &[], 3..5), // 7.0(front)
                Some(0x63f) => (&[0, 0x11], &[0x14], &[0x12], &[3], 6..8), // 7.1
                Some(0xff) => (&[0, 0x14, 0x11], &[], &[0x12], &[3], 6..8), // 7.1(wide)
                Some(0x6cf) => (&[0, 0x14, 0x11], &[0x12], &[], &[3], 4..6), // 7.1(wide-side)
                _ => {
                    return Err(Error::unsupported(
                        "aac",
                        "speaker assignments require an unsupported AAC program configuration",
                    ));
                }
            };
        Ok(Some(Self {
            front,
            side,
            back,
            lfe,
            additional,
        }))
    }

    fn budget(&self) -> u32 {
        let full_range: u32 = self
            .front
            .iter()
            .chain(self.side)
            .chain(self.back)
            .map(|&tag| if tag & 0x10 != 0 { 128000 } else { 69000 })
            .sum();
        full_range + self.lfe.len() as u32 * 16000
    }

    fn config(&self, rate: u32) -> Result<Vec<u8>> {
        let index = rusty_aac::sf_index_for_rate(rate)
            .ok_or_else(|| Error::unsupported("aac", "nonindexed sample rate"))?;
        let mut b = BitWriter::new();
        b.write_bits(2, 5); // AAC-LC
        b.write_bits(u32::from(index), 4);
        b.write_bits(0, 7); // explicit program and GASpecificConfig
        b.write_bits(0, 4); // program tag
        b.write_bits(1, 2); // AAC-LC profile
        b.write_bits(u32::from(index), 4);
        for group in [self.front, self.side, self.back] {
            b.write_bits(group.len() as u32, 4);
        }
        b.write_bits(self.lfe.len() as u32, 2);
        b.write_bits(0, 10); // data, coupling and mixdown flags
        for &tag in self.front.iter().chain(self.side).chain(self.back) {
            b.write_bits(u32::from(tag), 5);
        }
        for &tag in self.lfe {
            b.write_bits(u32::from(tag), 4);
        }
        b.write_bits(0, ((8 - b.bit_len() % 8) % 8) as u32);
        b.write_bits(0, 8); // empty comment
        Ok(b.finish())
    }
}

pub(super) struct Config {
    pub header: Vec<u8>,
    pub bitrate: u32,
    pub extra_rate: u32,
    pub extra: Range<usize>,
}

impl Config {
    pub fn new(rate: u32, layout: &ChannelLayout, requested: i64, force_pce: bool) -> Result<Self> {
        let program = Program::layout(layout, force_pce)?;
        let requested = if requested == 0 {
            program.as_ref().map_or(0, |p| i64::from(p.budget()))
        } else {
            requested
        };
        let bitrate = wedeo_syntax::aac::encoder_bitrate(rate, layout.nb_channels, requested)?;
        let (mut header, extra_rate, extra) = if let Some(p) = program {
            let weight = match p.additional.len() {
                1 => 69000,
                2 => 128000,
                _ => 0,
            };
            let share = u64::from(bitrate) * weight / u64::from(p.budget());
            (p.config(rate)?, share as u32, p.additional)
        } else {
            (
                rusty_aac::audio_specific_config_bytes(rate, layout.nb_channels as u16),
                0,
                0..0,
            )
        };
        // Explicit sbrPresentFlag=0, as in put_audio_specific_config in aacenc.c.
        header.extend_from_slice(&[0x56, 0xe5, 0x00]);
        Ok(Self {
            header,
            bitrate,
            extra_rate,
            extra,
        })
    }
}
