//! AAC-LC spatial element assignment and default element bitrate budgets.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Added {
    Single(usize),
    Pair([usize; 2]),
    Lfe(usize),
}

impl Added {
    pub fn inputs(&self) -> &[usize] {
        match self {
            Self::Single(i) | Self::Lfe(i) => std::slice::from_ref(i),
            Self::Pair(pair) => pair,
        }
    }
    fn weight(self) -> u32 {
        match self {
            Self::Single(_) => 69000,
            Self::Pair(_) => 128000,
            Self::Lfe(_) => 16000,
        }
    }
}

#[derive(Default)]
struct Program {
    front: Vec<u8>,
    side: Vec<u8>,
    back: Vec<u8>,
    lfe: Vec<u8>,
    additional: Vec<Added>,
    elevated_tags: u16,
}

impl Program {
    fn layout(layout: &ChannelLayout, indexed: bool) -> Result<Self> {
        use Channel::*;
        let channels = layout.nb_channels;
        let unsupported = || {
            Error::unsupported(
                "aac",
                "speaker assignments require an unsupported AAC program configuration",
            )
        };
        let mask = layout.wav_channel_mask().unwrap_or(0);
        let mut program = Self::default();

        // Preserve the ordinary backend's element sequence for indexed beds
        // and the previously supported alternate assignments of those elements.
        if indexed || matches!(mask, 0x103 | 0x607 | 0x60f) {
            // Use the indexed sequence (center SCE, front CPE, surround,
            // LFE), while giving each full-range element its own rate loop.
            if channels >= 3 {
                program.additional.push(Added::Pair([0, 1]));
            }
            match channels {
                4 => program.additional.push(Added::Single(3)),
                5 => program.additional.push(Added::Pair([3, 4])),
                6 => program
                    .additional
                    .extend([Added::Pair([4, 5]), Added::Lfe(3)]),
                _ => {}
            }
            match channels {
                1 => program.front.push(0),
                2 => program.front.push(0x10),
                3 if mask == 0x103 => {
                    program.front.push(0x11);
                    program.back.push(0);
                }
                _ => {
                    program.front.extend([0, 0x11]);
                    if channels == 4 {
                        program.back.push(2);
                    }
                    if channels >= 5 {
                        if mask & 0x600 != 0 {
                            program.side.push(0x12);
                        } else {
                            program.back.push(0x12);
                        }
                    }
                    if channels == 6 {
                        program.lfe.push(3);
                    }
                }
            }
        } else {
            // FL/FR form the bed CPE. Give the other speakers their own
            // elements, gathering actual source indices for each pair.
            if !layout.channels.starts_with(&[FrontLeft, FrontRight]) {
                return Err(unsupported());
            }
            // PCE order within each layer is defined by speaker role; WAVE
            // order instead follows speaker bit positions.
            for (group, height, left, right) in [
                (0, false, FrontCenter, None),
                (0, false, FrontLeftOfCenter, Some(FrontRightOfCenter)),
                (0, false, FrontLeft, Some(FrontRight)),
                (0, true, TopFrontCenter, None),
                (0, true, TopFrontLeft, Some(TopFrontRight)),
                (1, false, SideLeft, Some(SideRight)),
                (1, true, TopSideLeft, Some(TopSideRight)),
                (1, true, TopCenter, None),
                (2, false, BackLeft, Some(BackRight)),
                (2, false, BackCenter, None),
                (2, true, TopBackLeft, Some(TopBackRight)),
                (2, true, TopBackCenter, None),
                (3, false, LowFrequency, None),
                (3, false, LowFrequency2, None),
            ] {
                let Some(i) = layout.channels.iter().position(|&ch| ch == left) else {
                    continue;
                };
                let tags = match group {
                    0 => &mut program.front,
                    1 => &mut program.side,
                    2 => &mut program.back,
                    _ => &mut program.lfe,
                };
                if left == FrontLeft {
                    tags.push(0x10); // bed CPE
                    continue;
                }
                let mut add = |part: Added| {
                    let tag = 1 + program.additional.len() as u8;
                    if height {
                        program.elevated_tags |= 1 << tag;
                    }
                    tags.push(if matches!(part, Added::Pair(_)) {
                        tag | 0x10
                    } else {
                        tag
                    });
                    program.additional.push(part);
                };
                if let Some(right) = right {
                    let j = layout
                        .channels
                        .iter()
                        .position(|&ch| ch == right)
                        .ok_or_else(unsupported)?;
                    if i + 1 == j {
                        add(Added::Pair([i, j]));
                    } else {
                        // A decoder outputs a CPE's two channels consecutively.
                        // Two SCEs allow a top center speaker between the pair.
                        add(Added::Single(i));
                        add(Added::Single(j));
                    }
                } else if matches!(left, LowFrequency | LowFrequency2) {
                    add(Added::Lfe(i));
                } else {
                    add(Added::Single(i));
                }
            }
            if 2 + program
                .additional
                .iter()
                .map(|p| p.inputs().len())
                .sum::<usize>()
                != channels as usize
            {
                return Err(unsupported());
            }
        }
        Ok(program)
    }

    fn budget(&self) -> u32 {
        let full_range: u32 = self
            .front
            .iter()
            .chain(&self.side)
            .chain(&self.back)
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
        for group in [&self.front, &self.side, &self.back] {
            b.write_bits(group.len() as u32, 4);
        }
        b.write_bits(self.lfe.len() as u32, 2);
        b.write_bits(0, 10); // data, coupling and mixdown flags
        for &tag in self.front.iter().chain(&self.side).chain(&self.back) {
            b.write_bits(u32::from(tag), 5);
        }
        for &tag in &self.lfe {
            b.write_bits(u32::from(tag), 4);
        }
        b.write_bits(0, ((8 - b.bit_len() % 8) % 8) as u32);
        if self.elevated_tags == 0 {
            b.write_bits(0, 8); // empty comment
        } else {
            // MPEG-4 PCE height extension: two bits per non-LFE element,
            // followed by CRC-8/ATM (initial state 0xff) over the aligned bytes.
            let mut height = BitWriter::new();
            height.write_bits(0xac, 8);
            for tag in self.front.iter().chain(&self.side).chain(&self.back) {
                height.write_bits(u32::from(self.elevated_tags & (1 << (tag & 15)) != 0), 2);
            }
            let bytes = height.finish();
            b.write_bits((bytes.len() + 1) as u32, 8);
            let mut crc = 0xffu8;
            for byte in bytes {
                b.write_bits(u32::from(byte), 8);
                crc ^= byte;
                for _ in 0..8 {
                    crc = if crc & 0x80 != 0 {
                        (crc << 1) ^ 7
                    } else {
                        crc << 1
                    };
                }
            }
            b.write_bits(u32::from(crc), 8);
        }
        Ok(b.finish())
    }
}

#[derive(Clone, Copy)]
pub(super) struct ElementBudget {
    pub bitrate: u32,
    pub max_bits: Option<usize>,
}

pub(super) struct Config {
    pub header: Vec<u8>,
    pub bitrate: u32,
    pub bed: ElementBudget,
    pub added: Vec<(Added, ElementBudget)>,
}

impl Config {
    pub fn new(
        rate: u32,
        layout: &ChannelLayout,
        requested: i64,
        factory: Factory,
    ) -> Result<Self> {
        let channels = layout.nb_channels;
        let indexed = (1..=6).contains(&channels)
            && layout.channels
                == wedeo_syntax::aac::channel_layout_from_config(channels as u8).channels;
        let program = Program::layout(layout, indexed)?;
        let budget = program.budget();
        let requested = if requested == 0 {
            i64::from(budget)
        } else {
            requested
        };
        let mut header = if indexed && !factory.force_pce {
            rusty_aac::audio_specific_config_bytes(rate, channels as u16)
        } else {
            let header = program.config(rate)?;
            let decoded =
                wedeo_syntax::aac::parse_audio_specific_config(&header)?.output_layout(&header)?;
            if decoded.channels != layout.channels {
                return Err(Error::unsupported(
                    "aac",
                    "speaker assignments require an unsupported AAC program configuration",
                ));
            }
            header
        };
        // Explicit sbrPresentFlag=0, as in put_audio_specific_config in aacenc.c.
        header.extend_from_slice(&[0x56, 0xe5, 0x00]);
        let mut bitrate = wedeo_syntax::aac::encoder_bitrate(rate, channels, requested)?;
        // Most layouts fit even a full 6144-bit/channel AAC access unit in ADTS.
        // For wider programs reserve the first-frame PCE and the final ID_END,
        // then constrain both the average rate and every element's reservoir.
        let payload = if factory.adts && channels > 10 {
            let bits = (wedeo_syntax::aac::adts_payload_limit(&header)? * 8 - 3) as u32;
            bitrate = bitrate.min((u64::from(bits) * u64::from(rate) / 1024) as u32);
            Some(bits)
        } else {
            None
        };
        let limit = |weight| {
            payload.map(|bits| (u64::from(bits) * u64::from(weight) / u64::from(budget)) as usize)
        };
        let mut bed_rate = bitrate;
        let mut bed_weight = budget;
        let added = program
            .additional
            .iter()
            .map(|&part| {
                let weight = part.weight();
                let share = (u64::from(bitrate) * u64::from(weight) / u64::from(budget)) as u32;
                bed_rate -= share;
                bed_weight -= weight;
                (
                    part,
                    ElementBudget {
                        bitrate: share,
                        max_bits: limit(weight),
                    },
                )
            })
            .collect();
        Ok(Self {
            header,
            bitrate,
            added,
            bed: ElementBudget {
                bitrate: bed_rate,
                max_bits: limit(bed_weight),
            },
        })
    }
}
