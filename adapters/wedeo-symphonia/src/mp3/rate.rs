//! Rate selection for independently coded Layer III frames.
use super::{bad, parse};
use rusty_mp3::{
    decode::sideinfo,
    encode::Mp3Encode,
    header::{FrameHeader, MpegVersion},
    tables::{BITRATE_V1_L3, BITRATE_V2_L3},
};
use wedeo_core::Result;

pub(super) struct AverageRate {
    target: f32,
    adjustment: f32,
}
impl AverageRate {
    pub(super) fn new(bitrate: i64, version: MpegVersion) -> Self {
        let min = rusty_mp3::snap_bitrate(version, 0);
        let max = rusty_mp3::snap_bitrate(version, 320);
        Self {
            target: (bitrate / 1000).clamp(i64::from(min), i64::from(max)) as f32,
            adjustment: 0.0,
        }
    }
    pub(super) fn reset(&mut self) {
        self.adjustment = 0.0;
    }

    pub(super) fn budget(&self) -> f32 {
        self.target + self.adjustment
    }
    pub(super) fn observe(&mut self, bytes: usize, rate: u32, samples: usize) {
        let actual = bytes as f32 * 8.0 * rate as f32 / (1000.0 * samples as f32);
        // Spread the coding error over several frames. A quiet interval may
        // bank a larger budget for a transient, within one target rate.
        self.adjustment =
            (self.adjustment + (self.target - actual) / 8.0).clamp(-self.target * 0.5, self.target);
    }
}
/// Quantize to a legal frame budget, then remove only ancillary stuffing.
/// rusty_mp3 1.2.2's high-level VBR packer selects from the MPEG-1 table
/// at every rate. MPEG-2/2.5 includes 8–24 kb/s and has a different ceiling.
pub(super) fn encode(
    state: &mut Mp3Encode,
    header: &FrameHeader,
    planes: &[Vec<f32>],
    budget: f32,
) -> Result<Vec<u8>> {
    let mut h = header.clone();
    h.bitrate_kbps = rusty_mp3::snap_bitrate(h.version, budget.round() as u32);
    h.padding = false;
    let mut data = state.encode_frame(&h, planes, None).map_err(bad)?;
    // The encoder chooses stereo mode per frame; retain its exact mode bits.
    let mut h = parse(&data)?;
    let side_end = 4 + h.side_info_len();
    let side = data
        .get(4..side_end)
        .ok_or_else(|| bad("short MP3 side information"))?;
    let info = sideinfo::parse(&h, side).map_err(bad)?;
    let bits: usize = info
        .granules
        .iter()
        .flatten()
        .map(|g| usize::from(g.part2_3_length))
        .sum();
    let used = side_end + bits.div_ceil(8);
    if info.main_data_begin != 0 || h.crc_protected || used > data.len() {
        return Err(bad("invalid independent MP3 encoder frame"));
    }
    let table = if h.version == MpegVersion::V1 {
        &BITRATE_V1_L3
    } else {
        &BITRATE_V2_L3
    };
    for &kbps in &table[1..15] {
        h.bitrate_kbps = kbps;
        if h.frame_size() >= used {
            data[..4].copy_from_slice(&h.to_bytes());
            data.truncate(h.frame_size());
            return Ok(data);
        }
    }
    Err(bad("coded granules exceed MPEG bitrate table"))
}
