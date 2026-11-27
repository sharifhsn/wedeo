//! Named native layouts in FFmpeg standard-layout order (libavutil/channel_layout.c).
use super::{Channel, ChannelLayout, ChannelOrder};

pub(super) const SPEAKERS: &[(Channel, &str)] = {
    use Channel::*;
    &[
        (FrontLeft, "front left"),
        (FrontRight, "front right"),
        (FrontCenter, "front center"),
        (LowFrequency, "low frequency"),
        (BackLeft, "back left"),
        (BackRight, "back right"),
        (FrontLeftOfCenter, "front left-of-center"),
        (FrontRightOfCenter, "front right-of-center"),
        (BackCenter, "back center"),
        (SideLeft, "side left"),
        (SideRight, "side right"),
        (TopCenter, "top center"),
        (TopFrontLeft, "top front left"),
        (TopFrontCenter, "top front center"),
        (TopFrontRight, "top front right"),
        (TopBackLeft, "top back left"),
        (TopBackCenter, "top back center"),
        (TopBackRight, "top back right"),
        (StereoLeft, "downmix left"),
        (StereoRight, "downmix right"),
        (WideLeft, "wide left"),
        (WideRight, "wide right"),
        (SurroundDirectLeft, "surround direct left"),
        (SurroundDirectRight, "surround direct right"),
        (LowFrequency2, "low frequency 2"),
        (TopSideLeft, "top side left"),
        (TopSideRight, "top side right"),
        (BottomFrontCenter, "bottom front center"),
        (BottomFrontLeft, "bottom front left"),
        (BottomFrontRight, "bottom front right"),
        (SideSurroundLeft, "side surround left"),
        (SideSurroundRight, "side surround right"),
        (TopSurroundLeft, "top surround left"),
        (TopSurroundRight, "top surround right"),
        (BinauralLeft, "binaural left"),
        (BinauralRight, "binaural right"),
    ]
};

const STANDARD: &[(&str, u64)] = &[
    ("mono", 0x4),                    // FC
    ("stereo", 0x3),                  // FL+FR
    ("2.1", 0xb),                     // FL+FR+LFE
    ("3.0", 0x7),                     // FL+FR+FC
    ("3.0(back)", 0x103),             // FL+FR+BC
    ("4.0", 0x107),                   // FL+FR+FC+BC
    ("quad", 0x33),                   // FL+FR+BL+BR
    ("quad(side)", 0x603),            // FL+FR+SL+SR
    ("3.1", 0xf),                     // FL+FR+FC+LFE
    ("5.0", 0x37),                    // FL+FR+FC+BL+BR
    ("5.0(side)", 0x607),             // FL+FR+FC+SL+SR
    ("4.1", 0x10f),                   // FL+FR+FC+LFE+BC
    ("5.1", 0x3f),                    // FL+FR+FC+LFE+BL+BR
    ("5.1(side)", 0x60f),             // FL+FR+FC+LFE+SL+SR
    ("6.0", 0x707),                   // FL+FR+FC+BC+SL+SR
    ("6.0(front)", 0x6c3),            // FL+FR+FLC+FRC+SL+SR
    ("3.1.2", 0x500f),                // FL+FR+FC+LFE+TFL+TFR
    ("hexagonal", 0x137),             // FL+FR+FC+BL+BR+BC
    ("6.1", 0x70f),                   // FL+FR+FC+LFE+BC+SL+SR
    ("6.1(back)", 0x13f),             // FL+FR+FC+LFE+BL+BR+BC
    ("6.1(front)", 0x6cb),            // FL+FR+LFE+FLC+FRC+SL+SR
    ("7.0", 0x637),                   // FL+FR+FC+BL+BR+SL+SR
    ("7.0(front)", 0x6c7),            // FL+FR+FC+FLC+FRC+SL+SR
    ("7.1", 0x63f),                   // FL+FR+FC+LFE+BL+BR+SL+SR
    ("7.1(wide)", 0xff),              // FL+FR+FC+LFE+BL+BR+FLC+FRC
    ("7.1(wide-side)", 0x6cf),        // FL+FR+FC+LFE+FLC+FRC+SL+SR
    ("5.1.2", 0x560f),                // FL+FR+FC+LFE+SL+SR+TFL+TFR
    ("5.1.2(back)", 0x503f),          // FL+FR+FC+LFE+BL+BR+TFL+TFR
    ("octagonal", 0x737),             // FL+FR+FC+BL+BR+BC+SL+SR
    ("cube", 0x2d033),                // FL+FR+BL+BR+TFL+TFR+TBL+TBR
    ("5.1.4", 0x2d60f),               // FL+FR+FC+LFE+SL+SR+TFL+TFR+TBL+TBR
    ("5.1.6", 0x2fe0f),               // FL+FR+FC+LFE+SL+SR+TC+TFL+TFC+TFR+TBL+TBR
    ("7.1.2", 0x563f),                // FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR
    ("7.1.4", 0x2d63f),               // FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR+TBL+TBR
    ("7.1.6", 0x2fe3f),               // FL+FR+FC+LFE+BL+BR+SL+SR+TC+TFL+TFC+TFR+TBL+TBR
    ("7.2.3", 0x80001563f),           // FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR+TBC+LFE2
    ("9.1.4", 0x2d6ff),               // FL+FR+FC+LFE+BL+BR+FLC+FRC+SL+SR+TFL+TFR+TBL+TBR
    ("9.1.6", 0x300002d6ff),          // FL+FR+FC+LFE+BL+BR+FLC+FRC+SL+SR+TFL+TFR+TBL+TBR+TSL+TSR
    ("hexadecagonal", 0x18003f737),   // FL+FR+FC+BL+BR+BC+SL+SR+TFL+TFC+TFR+TBL+TBC+TBR+WL+WR
    ("binaural", 0x6000000000000000), // BIL+BIR
    ("downmix", 0x60000000),          // DL+DR
    ("22.2", 0x1f80003ffff), // FL+FR+FC+LFE+BL+BR+FLC+FRC+BC+SL+SR+TC+TFL+TFC+TFR+TBL+TBC+TBR+LFE2+TSL+TSR+BFC+BFL+BFR
];

impl ChannelLayout {
    /// Speaker abbreviations and named layouts accepted by the FFmpeg interface.
    pub fn catalog() -> String {
        use std::fmt::Write;
        let mut out = String::from(
            "Individual channels:
NAME           DESCRIPTION
",
        );
        for &(ch, desc) in SPEAKERS {
            writeln!(out, "{:<15}{desc}", ch.name()).unwrap();
        }
        out.push_str(
            "
Standard channel layouts:
NAME           DECOMPOSITION
",
        );
        for &(name, mask) in STANDARD {
            let layout = Self::from_native_mask(mask);
            let speakers = layout
                .channels
                .iter()
                .map(|ch| ch.name())
                .collect::<Vec<_>>()
                .join("+");
            writeln!(out, "{name:<15}{speakers}").unwrap();
        }
        out
    }
    /// First standard FFmpeg layout of this size, if one exists.
    pub fn standard_for_count(count: u32) -> Option<Self> {
        STANDARD
            .iter()
            .find(|(_, mask)| mask.count_ones() == count)
            .map(|(_, mask)| Self::from_native_mask(*mask))
    }

    /// Canonical name for the speakers in their native interleaved order.
    pub fn standard_name(&self) -> Option<&'static str> {
        let mut mask = 0;
        for &speaker in &self.channels {
            let bit = 1u64 << speaker as u8;
            if bit <= mask {
                return None;
            }
            mask |= bit;
        }
        STANDARD
            .iter()
            .find(|(_, candidate)| *candidate == mask)
            .map(|(name, _)| *name)
    }

    /// Parse a standard name, speaker list, native mask or FFmpeg channel-count notation.
    pub fn parse(text: &str) -> Option<Self> {
        if let Some((count, list)) = text.split_once(" channels (") {
            let layout = Self::parse_plain(list.strip_suffix(')')?)?;
            return (count.parse::<u32>().ok()? == layout.nb_channels).then_some(layout);
        }
        Self::parse_plain(text)
    }

    fn parse_plain(text: &str) -> Option<Self> {
        if let Some((_, mask)) = STANDARD.iter().find(|(name, _)| *name == text) {
            return Some(Self::from_native_mask(*mask));
        }
        if let Some(n) = text.strip_suffix('c').and_then(|s| s.parse::<u32>().ok()) {
            return Self::standard_for_count(n);
        }
        if let Some(n) = text
            .strip_suffix('C')
            .or_else(|| text.strip_suffix(" channels"))
            .and_then(|s| s.parse::<u32>().ok())
        {
            return (n > 0).then(|| Self::unspec(n));
        }
        let mask = if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok()
        } else if text.len() > 1 && text.starts_with('0') {
            u64::from_str_radix(text, 8).ok()
        } else {
            text.parse::<u64>().ok()
        };
        if let Some(mask) = mask {
            let layout = Self::from_native_mask(mask);
            return (!layout.channels.is_empty()).then_some(layout);
        }
        let mut channels = Vec::new();
        let mut mask = 0;
        let mut order = ChannelOrder::Native;
        for name in text.split('+') {
            let name = match name {
                "BinL" => "BIL",
                "BinR" => "BIR",
                other => other,
            };
            let speaker = SPEAKERS
                .iter()
                .map(|&(ch, _)| ch)
                .find(|ch| ch.name() == name)?;
            let bit = 1u64 << speaker as u8;
            if bit & mask != 0 {
                return None;
            }
            if bit < mask {
                order = ChannelOrder::Custom;
            }
            mask |= bit;
            channels.push(speaker);
        }
        Some(Self {
            order,
            nb_channels: channels.len() as u32,
            channels,
        })
    }
}
