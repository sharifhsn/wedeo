//! Base AC-3 syncframe header and the ISO BMFF AC3SpecificBox (dac3).
use wedeo_core::{AudioStreamParams, ChannelLayout, Error, Result, SampleFormat};

const RATES: [u32; 3] = [48000, 44100, 32000];
const KBPS: [u32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];
// Per AC-3 acmod in WAVE speaker order (the two surround speakers are side L/R).
const MASK: [u32; 8] = [3, 4, 3, 7, 0x103, 0x107, 0x603, 0x607];
fn invalid() -> Error {
    Error::invalid_data("ac3", "invalid base AC-3 header")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    rate_code: u8,
    pub bsid: u8,
    bsmod: u8,
    pub mode: u8,
    pub lfe: bool,
    bitrate_code: u8,
}
impl Config {
    pub fn for_encode(rate: u32, layout: &ChannelLayout, bitrate: u32) -> Result<Self> {
        let rate_code = RATES.iter().position(|&r| r == rate).ok_or_else(|| {
            Error::unsupported("ac3", "sample rate must be 32000, 44100 or 48000 Hz")
        })? as u8;
        let mut mask = layout
            .wav_channel_mask()
            .ok_or_else(|| Error::unsupported("ac3", "speaker assignments required"))?;
        // FFmpeg accepts back-surround input as the equivalent two-surround AC-3 mode.
        if mask & 0x30 == 0x30 && mask & 0x600 == 0 {
            mask = (mask & !0x30) | 0x600;
        }
        let mode = (1usize..8)
            .find(|&m| MASK[m] == mask & !8)
            .ok_or_else(|| Error::unsupported("ac3", "unsupported speaker layout"))?
            as u8;
        let fbw = (mask & !8).count_ones() as usize;
        let target = if bitrate == 0 {
            [96, 192, 320, 384, 448][fbw - 1] * 1000
        } else {
            bitrate
        };
        let bitrate_code = KBPS
            .iter()
            .enumerate()
            .min_by_key(|(_, k)| (**k * 1000).abs_diff(target))
            .unwrap()
            .0 as u8;
        Ok(Self {
            rate_code,
            bsid: 8,
            bsmod: 0,
            mode,
            lfe: mask & 8 != 0,
            bitrate_code,
        })
    }
    /// Closest supported base AC-3 rate when the caller omitted an output rate.
    pub fn nearest_rate(rate: u32) -> u32 {
        *RATES.iter().min_by_key(|r| r.abs_diff(rate)).unwrap()
    }
    pub fn rate_code(self) -> u8 {
        self.rate_code
    }
    pub fn bitrate_code(self) -> u8 {
        self.bitrate_code
    }
    pub fn frame_bytes(self, large: bool) -> usize {
        let k = KBPS[self.bitrate_code as usize];
        2 * (match self.rate_code {
            0 => 2 * k,
            1 => 320 * k / 147 + u32::from(large),
            _ => 3 * k,
        }) as usize
    }

    pub fn from_dac3(b: &[u8]) -> Result<Self> {
        let &[a, b, c] = b else {
            return Err(invalid());
        };
        let config = Self {
            rate_code: a >> 6,
            bsid: (a >> 1) & 31,
            bsmod: (a & 1) << 2 | b >> 6,
            mode: (b >> 3) & 7,
            lfe: b & 4 != 0,
            bitrate_code: (b & 3) << 3 | c >> 5,
        };
        if config.rate_code >= 3 || config.bsid > 10 || config.bitrate_code as usize >= KBPS.len() {
            return Err(invalid());
        }
        Ok(config)
    }
    pub fn dac3(self) -> [u8; 3] {
        [
            self.rate_code << 6 | self.bsid << 1 | self.bsmod >> 2,
            self.bsmod << 6 | self.mode << 3 | u8::from(self.lfe) << 2 | self.bitrate_code >> 3,
            self.bitrate_code << 5,
        ]
    }
    pub fn rate(self) -> u32 {
        RATES[self.rate_code as usize] >> self.bsid.saturating_sub(8)
    }
    pub fn bitrate(self) -> u32 {
        (1000 * KBPS[self.bitrate_code as usize]) >> self.bsid.saturating_sub(8)
    }
    pub fn layout(self) -> ChannelLayout {
        ChannelLayout::from_wav_channel_mask(
            MASK[self.mode as usize] | if self.lfe { 8 } else { 0 },
        )
    }
    pub fn params(self) -> AudioStreamParams {
        let mut a = AudioStreamParams::new(self.rate(), SampleFormat::F32Planar, self.layout());
        a.frame_size = 1536;
        a.bit_rate = i64::from(self.bitrate());
        a.extradata = self.dac3().to_vec();
        a
    }
}
#[derive(Clone, Copy)]
pub struct Header {
    pub config: Config,
    pub bytes: usize,
    pub swapped: bool,
}
impl Header {
    /// Container syncframes use network byte order. Raw files may instead
    /// contain little-endian 16-bit words.
    pub fn canonical(self, data: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>> {
        canonical(data, self.bytes, self.swapped)
    }
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut head: [u8; 8] = data.get(..8).ok_or_else(invalid)?.try_into().unwrap();
        let swapped = head.starts_with(&[0x77, 0x0b]);
        if swapped {
            for word in head.as_chunks_mut::<2>().0 {
                word.swap(0, 1);
            }
        }
        if !head.starts_with(&[0x0b, 0x77]) {
            return Err(invalid());
        }
        let code = head[4] & 63;
        let rate_code = head[4] >> 6;
        let bsid = head[5] >> 3;
        let mode = head[6] >> 5;
        if bsid > 10 || code >= 38 || rate_code == 3 {
            return Err(invalid());
        }
        let optional = 2 * u32::from(mode & 1 != 0 && mode != 1)
            + 2 * u32::from(mode & 4 != 0)
            + 2 * u32::from(mode == 2);
        let lfe = u16::from_be_bytes([head[6], head[7]]) & (1 << (12 - optional)) != 0;
        let config = Config {
            rate_code,
            bsid,
            bsmod: head[5] & 7,
            mode,
            lfe,
            bitrate_code: code / 2,
        };
        Ok(Self {
            config,
            bytes: config.frame_bytes(code & 1 != 0),
            swapped,
        })
    }
}

/// E-AC-3 frame geometry from the independent syncframe header (A/52 Annex E).
#[derive(Clone, Copy)]
pub struct EnhancedHeader {
    pub bsid: u8,
    pub bytes: usize,
    pub rate: u32,
    pub blocks: usize,
    pub mode: u8,
    pub lfe: bool,
    pub stream_type: u8,
    pub substream: u8,
    pub swapped: bool,
}
impl EnhancedHeader {
    pub fn canonical(self, data: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>> {
        canonical(data, self.bytes, self.swapped)
    }
    pub fn parse(b: &[u8]) -> Result<Self> {
        let mut h: [u8; 6] = b
            .get(..6)
            .ok_or_else(|| Error::invalid_data("eac3", "short syncframe header"))?
            .try_into()
            .unwrap();
        let swapped = h[..2] == [0x77, 0x0b];
        if swapped {
            for w in h.as_chunks_mut::<2>().0 {
                w.swap(0, 1);
            }
        }
        let bsid = h[5] >> 3;
        let code = usize::from(h[4] >> 6);
        let n = usize::from((h[4] >> 4) & 3);
        let size = 2 * (1 + usize::from(u16::from_be_bytes([h[2] & 7, h[3]])));
        if h[..2] != [0x0b, 0x77]
            || !(11..=16).contains(&bsid)
            || h[2] >> 6 == 3
            || size < 8
            || (code == 3 && n == 3)
        {
            return Err(Error::invalid_data(
                "eac3",
                "invalid enhanced syncframe header",
            ));
        }
        Ok(Self {
            bsid,
            bytes: size,
            rate: if code == 3 { RATES[n] / 2 } else { RATES[code] },
            blocks: if code == 3 { 6 } else { [1, 2, 3, 6][n] },
            mode: (h[4] >> 1) & 7,
            lfe: h[4] & 1 != 0,
            stream_type: h[2] >> 6,
            substream: (h[2] >> 3) & 7,
            swapped,
        })
    }
    pub fn dec3(self, bsmod: u8, complexity: u8) -> Vec<u8> {
        let kbps = self.bytes as u32 * 8 * self.rate / (self.blocks as u32 * 256) / 1000;
        Self::config_box(
            self.rate, self.bsid, self.mode, self.lfe, kbps, bsmod, complexity,
        )
    }
    pub fn config_box(
        rate: u32,
        bsid: u8,
        mode: u8,
        lfe: bool,
        kbps: u32,
        bsmod: u8,
        complexity: u8,
    ) -> Vec<u8> {
        let mut out = ((kbps.min(8191) as u16) << 3).to_be_bytes().to_vec();
        let fscod = RATES.iter().position(|&r| r == rate).unwrap_or(3) as u8;
        out.extend_from_slice(&[
            fscod << 6 | bsid << 1,
            (bsmod & 7) << 4 | mode << 1 | u8::from(lfe),
            0,
        ]);
        if complexity != 0 {
            out.extend_from_slice(&[1, complexity]);
        }
        out
    }
    /// Return one temporal access unit, including any immediately following
    /// dependent substreams. A second independent header starts a new unit.
    pub fn unit_bytes(self, data: &[u8]) -> Result<usize> {
        if self.stream_type == 1 || self.substream != 0 {
            return Err(Error::unsupported(
                "eac3",
                "expected independent program zero",
            ));
        }
        let mut at = self.bytes;
        let mut dependent = 0;
        while at < data.len() {
            let h = Self::parse(&data[at..])?;
            if h.stream_type != 1 {
                break;
            }
            if h.rate != self.rate
                || h.blocks != self.blocks
                || h.swapped != self.swapped
                || dependent >= 8
            {
                return Err(Error::invalid_data(
                    "eac3",
                    "inconsistent dependent substream",
                ));
            }
            at += h.bytes;
            dependent += 1;
        }
        if at > data.len() {
            return Err(Error::invalid_data("eac3", "short access unit"));
        }
        Ok(at)
    }
    pub fn canonical_unit(self, data: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>> {
        canonical(data, self.unit_bytes(data)?, self.swapped)
    }
    pub fn speaker_bits(self, data: &[u8]) -> Result<Vec<u32>> {
        let data = data
            .get(..self.bytes)
            .ok_or_else(|| Error::invalid_data("eac3", "short substream"))?;
        let mut mask = MASK[self.mode as usize] | if self.lfe { 8 } else { 0 };
        if self.stream_type == 1
            && let Some(map) = oxideav_ac3::eac3::bsi::parse(&data[2..])
                .map_err(|e| Error::invalid_data("eac3", e.to_string()))?
                .chanmap
        {
            use oxideav_ac3::eac3::chanmap::{ChannelLocation::*, expand_chanmap_locations};
            return expand_chanmap_locations(map, mask.count_ones() as u8)
                .map_err(|e| Error::invalid_data("eac3", e.to_string()))?
                .into_iter()
                .map(|loc| {
                    Ok(1u32
                        << match loc {
                            Left => 0,
                            Right => 1,
                            Center => 2,
                            Lfe => 3,
                            LeftRearSurround => 4,
                            RightRearSurround => 5,
                            LeftCenter => 6,
                            RightCenter => 7,
                            CenterSurround => 8,
                            LeftSurround => 9,
                            RightSurround => 10,
                            TopSurround => 11,
                            VerticalHeightLeft => 12,
                            VerticalHeightCenter => 13,
                            VerticalHeightRight => 14,
                            _ => {
                                return Err(Error::unsupported(
                                    "eac3",
                                    "speaker has no WAVE channel-mask assignment",
                                ));
                            }
                        })
                })
                .collect();
        }
        let order = oxideav_ac3::wave_order::wave_to_bitstream_map(self.mode, self.lfe);
        let mut bits = vec![0; mask.count_ones() as usize];
        for &src in &order[..bits.len()] {
            bits[src as usize] = 1 << mask.trailing_zeros();
            mask &= mask - 1;
        }
        Ok(bits)
    }
    pub fn params_for_unit(self, data: &[u8]) -> Result<AudioStreamParams> {
        let canonical = self.canonical_unit(data)?;
        let mut a = self.params();
        let mut at = self.bytes;
        let mut mask = a.channel_layout.wav_channel_mask().unwrap_or(0);
        while at < canonical.len() {
            let h = Self::parse(&canonical[at..])?;
            for bit in h.speaker_bits(&canonical[at..at + h.bytes])? {
                mask |= bit;
            }
            at += h.bytes;
        }
        a.channel_layout = ChannelLayout::from_wav_channel_mask(mask);
        a.bit_rate = (data.len() as i64 * 8 * i64::from(self.rate)) / i64::from(a.frame_size);
        a.extradata = self.config_from_frame(&canonical)?;
        Ok(a)
    }
    pub fn config_from_frame(self, data: &[u8]) -> Result<Vec<u8>> {
        let parse_bsi = |bytes: &[u8]| {
            oxideav_ac3::eac3::bsi::parse(&bytes[2..])
                .map_err(|e| Error::invalid_data("dec3", e.to_string()))
        };
        let first = data
            .get(..self.bytes)
            .ok_or_else(|| Error::invalid_data("dec3", "short independent frame"))?;
        let b = parse_bsi(first)?;
        let complexity = b
            .addbsi
            .as_ref()
            .and_then(|x| x.payload().get(..2))
            .filter(|v| v[0] & 1 != 0)
            .map_or(0, |v| v[1]);
        let mut config = self.dec3(b.bsmod.unwrap_or(0), complexity);
        let mut at = self.bytes;
        let mut count = 0;
        let mut loc = 0u16;
        while at < data.len() {
            let h = Self::parse(&data[at..])?;
            if h.stream_type != 1 || at + h.bytes > data.len() || count == 8 {
                return Err(Error::invalid_data("dec3", "invalid dependent syncframe"));
            }
            let b = parse_bsi(&data[at..at + h.bytes])?;
            if let Some(map) = b.chanmap {
                for j in 0..8 {
                    loc |= ((map >> (10 - j)) & 1) << j;
                }
                loc |= ((map >> 1) & 1) << 8;
            } else {
                loc |= u16::from(b.acmod);
            }
            count += 1;
            at += h.bytes;
        }
        if count > 0 {
            config[4] = count << 1 | (loc >> 8) as u8;
            config.insert(5, loc as u8);
        }
        Ok(config)
    }
    pub fn params_from_dec3(b: &[u8], sample_rate: u32) -> Result<AudioStreamParams> {
        if b.len() < 5 || b[1] & 7 != 0 {
            return Err(Error::unsupported(
                "dec3",
                "expected one independent EC3 program",
            ));
        }
        let fscod = usize::from(b[2] >> 6);
        let bsid = (b[2] >> 1) & 31;
        if !(11..=16).contains(&bsid) || fscod == 3 && ![16000, 22050, 24000].contains(&sample_rate)
        {
            return Err(Error::invalid_data(
                "dec3",
                "invalid sampling rate or bitstream id",
            ));
        }
        let mut a = AudioStreamParams::new(
            RATES.get(fscod).copied().unwrap_or(sample_rate),
            SampleFormat::F32Planar,
            ChannelLayout::from_wav_channel_mask(
                MASK[usize::from((b[3] >> 1) & 7)] | if b[3] & 1 != 0 { 8 } else { 0 },
            ),
        );
        if b[4] & 0x1e != 0 {
            let lo = *b.get(5).ok_or_else(|| {
                Error::invalid_data("dec3", "missing dependent speaker locations")
            })?;
            let loc = (u16::from(b[4] & 1) << 8) | u16::from(lo);
            let mut mask = a.channel_layout.wav_channel_mask().unwrap_or(0);
            for (j, bits) in [
                (0, 0xc0),
                (1, 0x30),
                (2, 0x100),
                (3, 0x800),
                (6, 0x5000),
                (7, 0x2000),
            ] {
                if loc & (1 << j) != 0 {
                    mask |= bits;
                }
            }
            if loc & 0x130 != 0 {
                return Err(Error::unsupported(
                    "dec3",
                    "unrepresentable dependent speaker layout",
                ));
            }
            a.channel_layout = ChannelLayout::from_wav_channel_mask(mask);
        }
        a.frame_size = 1536;
        a.bit_rate = i64::from(u16::from_be_bytes([b[0], b[1]]) >> 3) * 1000;
        a.extradata = b.to_vec();
        Ok(a)
    }
    pub fn params(self) -> AudioStreamParams {
        let mut a = AudioStreamParams::new(
            self.rate,
            SampleFormat::F32Planar,
            ChannelLayout::from_wav_channel_mask(
                MASK[self.mode as usize] | if self.lfe { 8 } else { 0 },
            ),
        );
        a.extradata = self.dec3(0, 0);
        a.frame_size = self.blocks as u32 * 256;
        a.bit_rate = (self.bytes as i64 * 8 * i64::from(self.rate)) / i64::from(a.frame_size);
        a
    }
    /// (number of blocks, byte size before fractional-word adjustment), as in ac3enc.c.
    pub fn encode_geometry(rate: u32, bitrate: u32) -> Result<(usize, usize)> {
        if !RATES.contains(&rate) {
            return Err(Error::invalid_argument(
                "eac3",
                "expected 32000, 44100 or 48000 Hz",
            ));
        }
        for blocks in [6, 3, 2, 1] {
            let samples = 256 * blocks;
            if bitrate <= 2048 * rate / samples * 16 && bitrate >= rate.div_ceil(samples) * 16 {
                let words = u64::from(bitrate / 16) * u64::from(samples) / u64::from(rate);
                return Ok((blocks as usize, 2 * words as usize));
            }
        }
        Err(Error::invalid_argument(
            "eac3",
            "bitrate outside the E-AC-3 frame-size range",
        ))
    }
}

fn canonical(data: &[u8], size: usize, swapped: bool) -> Result<std::borrow::Cow<'_, [u8]>> {
    if size != data.len() {
        return Err(invalid());
    }
    if !swapped {
        return Ok(std::borrow::Cow::Borrowed(data));
    }
    let mut bytes = data.to_vec();
    for word in bytes.as_chunks_mut::<2>().0 {
        word.swap(0, 1);
    }
    Ok(std::borrow::Cow::Owned(bytes))
}
