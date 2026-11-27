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
        if self.bytes != data.len() {
            return Err(invalid());
        }
        if !self.swapped {
            return Ok(std::borrow::Cow::Borrowed(data));
        }
        let mut bytes = data.to_vec();
        for word in bytes.as_chunks_mut::<2>().0 {
            word.swap(0, 1);
        }
        Ok(std::borrow::Cow::Owned(bytes))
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
        let kbps = KBPS[usize::from(code / 2)];
        let words = match rate_code {
            0 => 2 * kbps,
            1 => 320 * kbps / 147 + u32::from(code & 1),
            _ => 3 * kbps,
        };
        Ok(Self {
            config: Config {
                rate_code,
                bsid,
                bsmod: head[5] & 7,
                mode,
                lfe,
                bitrate_code: code / 2,
            },
            bytes: 2 * words as usize,
            swapped,
        })
    }
}
