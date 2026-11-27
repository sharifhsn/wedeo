//! Core Audio channel layout payload used in MOV, CAF and AIFF CHAN chunks.
use wedeo_core::{Channel, ChannelLayout, ChannelOrder};

/// Core Audio tag values and interleaving order from FFmpeg libavformat/mov_chan.h and mov_chan.c.
const TAGS: &[(u32, &str)] = &[
    (0x00640001, "FC"),
    (0x00650002, "FL+FR"),
    (0x00660002, "FL+FR"),
    (0x00670002, "DL+DR"),
    (0x00680002, "FL+FR"),
    (0x00690002, "FL+FR"),
    (0x006a0002, "FL+FR"),
    (0x006c0004, "FL+FR+BL+BR"),
    (0x006d0005, "FL+FR+BL+BR+FC"),
    (0x006e0006, "FL+FR+BL+BR+FC+BC"),
    (0x006f0008, "FL+FR+BL+BR+FC+BC+SL+SR"),
    (0x00700008, "FL+FR+BL+BR+TFL+TFR+TBL+TBR"),
    (0x00710003, "FL+FR+FC"),
    (0x00720003, "FC+FL+FR"),
    (0x00730004, "FL+FR+FC+BC"),
    (0x00740004, "FC+FL+FR+BC"),
    (0x00750005, "FL+FR+FC+SL+SR"),
    (0x00760005, "FL+FR+SL+SR+FC"),
    (0x00770005, "FL+FC+FR+SL+SR"),
    (0x00780005, "FC+FL+FR+SL+SR"),
    (0x00790006, "FL+FR+FC+LFE+SL+SR"),
    (0x007a0006, "FL+FR+SL+SR+FC+LFE"),
    (0x007b0006, "FL+FC+FR+SL+SR+LFE"),
    (0x007c0006, "FC+FL+FR+SL+SR+LFE"),
    (0x007d0007, "FL+FR+FC+LFE+SL+SR+BC"),
    (0x007e0008, "FL+FR+FC+LFE+SL+SR+FLC+FRC"),
    (0x007f0008, "FC+FLC+FRC+FL+FR+SL+SR+LFE"),
    (0x00800008, "FL+FR+FC+LFE+SL+SR+BL+BR"),
    (0x00810008, "FL+FR+SL+SR+FC+LFE+FLC+FRC"),
    (0x00820008, "FL+FR+FC+LFE+SL+SR+DL+DR"),
    (0x00830003, "FL+FR+BC"),
    (0x00840004, "FL+FR+SL+SR"),
    (0x00850003, "FL+FR+LFE"),
    (0x00860004, "FL+FR+LFE+BC"),
    (0x00870005, "FL+FR+LFE+SL+SR"),
    (0x00880004, "FL+FR+FC+LFE"),
    (0x00890005, "FL+FR+FC+LFE+BC"),
    (0x008a0005, "FL+FR+SL+SR+LFE"),
    (0x008b0006, "FL+FR+SL+SR+FC+BC"),
    (0x008c0007, "FL+FR+SL+SR+FC+BL+BR"),
    (0x008d0006, "FC+FL+FR+SL+SR+BC"),
    (0x008e0007, "FC+FL+FR+SL+SR+BC+LFE"),
    (0x008f0007, "FC+FL+FR+SL+SR+BL+BR"),
    (0x00900008, "FC+FL+FR+SL+SR+BL+BR+BC"),
    (0x00940007, "FL+FR+SL+SR+FC+FLC+FRC"),
    (0x00950002, "FC+LFE"),
    (0x00960003, "FL+FC+FR"),
    (0x00970004, "FL+FC+FR+BC"),
    (0x00980004, "FL+FC+FR+LFE"),
    (0x00990004, "FL+FR+BC+LFE"),
    (0x009a0005, "FL+FC+FR+BC+LFE"),
    (0x009b0006, "FL+FC+FR+SL+SR+BC"),
    (0x009c0007, "FL+FC+FR+SL+SR+BL+BR"),
    (0x009d0007, "FL+FC+FR+SL+SR+LFE+BC"),
    (0x009e0007, "FL+FC+FR+SL+SR+LFE+TC"),
    (0x009f0007, "FL+FC+FR+SL+SR+LFE+TFC"),
    (0x00a00008, "FL+FC+FR+SL+SR+LFE+BL+BR"),
    (0x00a10008, "FL+FC+FR+SL+SR+LFE+FLC+FRC"),
    (0x00a20008, "FL+FC+FR+SL+SR+LFE+SDL+SDR"),
    (0x00a30008, "FL+FC+FR+SL+SR+LFE+WL+WR"),
    (0x00a40008, "FL+FC+FR+SL+SR+LFE+TFL+TFR"),
    (0x00a50008, "FL+FC+FR+SL+SR+LFE+BC+TC"),
    (0x00a60008, "FL+FC+FR+SL+SR+LFE+BC+TFC"),
    (0x00a70008, "FL+FC+FR+SL+SR+LFE+TC+TFC"),
    (0x00a80004, "FC+FL+FR+LFE"),
    (0x00a90005, "FC+FL+FR+BC+LFE"),
    (0x00aa0006, "FLC+FRC+FL+FR+SL+SR"),
    (0x00ab0006, "FC+FL+FR+BL+BR+TC"),
    (0x00ac0006, "FC+BC+FL+FR+BL+BR"),
    (0x00ad0007, "FLC+FRC+FL+FR+SL+SR+LFE"),
    (0x00ae0007, "FC+FL+FR+BL+BR+TC+LFE"),
    (0x00af0007, "FC+BC+FL+FR+BL+BR+LFE"),
    (0x00b00007, "FLC+FC+FRC+FL+FR+SL+SR"),
    (0x00b10008, "FLC+FC+FRC+FL+FR+SL+SR+LFE"),
    (0x00b20008, "FLC+FRC+FL+FR+SL+SR+BL+BR"),
    (0x00b30008, "FLC+FC+FRC+FL+FR+SL+BC+SR"),
    (0x00b40009, "FLC+FRC+FL+FR+SL+SR+BL+BR+LFE"),
    (0x00b50009, "FLC+FC+FRC+FL+FR+SL+BC+SR+LFE"),
    (0x00b60007, "FC+FL+FR+SL+SR+LFE+BC"),
];

pub fn write(layout: &ChannelLayout) -> Option<Vec<u8>> {
    if let Some(mask) = layout.wav_channel_mask() {
        let mut bytes = 0x10000u32.to_be_bytes().to_vec();
        bytes.extend(mask.to_be_bytes());
        bytes.extend([0; 4]);
        return Some(bytes);
    }
    if layout.channels.is_empty() || layout.channels.len() != layout.nb_channels as usize {
        return None;
    }
    let mut bytes = vec![0; 8];
    bytes.extend(layout.nb_channels.to_be_bytes());
    for &ch in &layout.channels {
        let label = match ch {
            Channel::WideLeft => 35,
            Channel::WideRight => 36,
            Channel::LowFrequency2 => 37,
            Channel::StereoLeft => 38,
            Channel::StereoRight => 39,
            v if (v as u8) <= 17 => u32::from(v as u8) + 1,
            _ => return None,
        };
        bytes.extend(label.to_be_bytes());
        bytes.extend([0; 16]);
    }
    Some(bytes)
}

pub fn read(data: &[u8], count: u32) -> Option<ChannelLayout> {
    let word = |i| {
        data.get(i..i + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_be_bytes)
    };
    let tag = word(0)?;
    let mask = word(4)?;
    let descriptions = word(8)?;
    let layout = match tag {
        0x10000 if mask & !0x3ffff == 0 && mask != 0 => ChannelLayout::from_wav_channel_mask(mask),
        0 if descriptions == count && count != 0 => {
            let bytes = data
                .get(12..)?
                .get(..usize::try_from(count).ok()?.checked_mul(20)?)?;
            let mut channels = Vec::with_capacity(count as usize);
            for desc in bytes.as_chunks::<20>().0 {
                let bit = match u32::from_be_bytes(desc[..4].try_into().ok()?) {
                    n @ 1..=18 => n - 1,
                    35 => 31,
                    36 => 32,
                    37 => 35,
                    38 => 29,
                    39 => 30,
                    _ => return None,
                };
                channels.push(ChannelLayout::from_native_mask(1u64 << bit).channels[0]);
            }
            let native = channels.windows(2).all(|p| (p[0] as u8) < p[1] as u8);
            ChannelLayout {
                order: if native {
                    ChannelOrder::Native
                } else {
                    ChannelOrder::Custom
                },
                nb_channels: count,
                channels,
            }
        }
        _ => ChannelLayout::parse(TAGS.iter().find(|(v, _)| *v == tag)?.1)?,
    };
    (layout.nb_channels == count).then_some(layout)
}
