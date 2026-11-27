//! ISO/IEC 23001-8 speaker positions and channel configurations in PCM sample entries.
use wedeo_core::{Channel, ChannelLayout, ChannelOrder};

const POSITIONS: &[(u8, Channel)] = {
    use Channel::*;
    &[
        (0, FrontLeft),
        (1, FrontRight),
        (2, FrontCenter),
        (3, LowFrequency),
        (4, SideLeft),
        (5, SideRight),
        (6, FrontLeftOfCenter),
        (7, FrontRightOfCenter),
        (8, BackLeft),
        (9, BackRight),
        (10, BackCenter),
        (11, SurroundDirectLeft),
        (12, SurroundDirectRight),
        (13, SideSurroundLeft),
        (14, SideSurroundRight),
        (15, WideLeft),
        (16, WideRight),
        (17, TopFrontLeft),
        (18, TopFrontRight),
        (19, TopFrontCenter),
        (20, TopBackLeft),
        (21, TopBackRight),
        (22, TopBackCenter),
        (23, TopSideLeft),
        (24, TopSideRight),
        (25, TopCenter),
        (26, LowFrequency2),
        (27, BottomFrontLeft),
        (28, BottomFrontRight),
        (29, BottomFrontCenter),
        (31, TopSurroundRight),
        (30, TopSurroundLeft),
    ]
};

pub(crate) fn representable(layout: &ChannelLayout) -> bool {
    layout.nb_channels as usize == layout.channels.len()
        && layout
            .channels
            .iter()
            .all(|s| POSITIONS.iter().any(|(_, ch)| ch == s))
}

pub(crate) fn write(layout: &ChannelLayout) -> Option<Vec<u8>> {
    if layout.channels.len() != layout.nb_channels as usize || layout.channels.is_empty() {
        return None;
    }
    let mut data = vec![1, 0]; // channel structure with explicit ordered positions
    for ch in &layout.channels {
        data.push(POSITIONS.iter().find(|(_, speaker)| speaker == ch)?.0);
    }
    Some(super::atoms::full_box(b"chnl", 0, 0, &data))
}

pub(crate) fn read(data: &[u8], channels: u16) -> Option<ChannelLayout> {
    let (&version, _) = data.split_first()?;
    let mut fields = data.get(4..)?.iter().copied();
    let flags = fields.next()?;
    let (structure, base) = match version {
        0 => (flags, u32::from(channels)),
        1 => (flags >> 4, u32::from(fields.next()?)),
        _ => return None,
    };
    if structure & 1 == 0 {
        return None;
    }
    let config = fields.next()?;
    let mut speakers = Vec::new();
    if config == 0 {
        let count = if version == 1 {
            u32::from(fields.next()?)
        } else {
            base
        };
        if count > base || count != u32::from(channels) {
            return None;
        }
        for _ in 0..count {
            let pos = fields.next()?;
            speakers.push(POSITIONS.iter().find(|(id, _)| *id == pos)?.1);
        }
    } else {
        let positions: &[u8] = match config {
            1 => &[2],
            2 => &[0, 1],
            3 => &[2, 0, 1],
            4 => &[2, 0, 1, 10],
            5 => &[2, 0, 1, 4, 5],
            6 => &[2, 0, 1, 4, 5, 3],
            7 => &[2, 6, 7, 0, 1, 4, 5, 3],
            9 => &[0, 1, 10],
            10 => &[0, 1, 4, 5],
            11 => &[2, 0, 1, 4, 5, 10, 3],
            12 => &[2, 0, 1, 4, 5, 8, 9, 3],
            13 => &[
                2, 6, 7, 0, 1, 13, 14, 8, 9, 10, 3, 26, 19, 17, 18, 23, 24, 25, 20, 21, 22, 29, 27,
                28,
            ],
            14 => &[2, 0, 1, 4, 5, 3, 17, 18],
            _ => return None,
        };
        let options = if version == 1 { fields.next()? } else { 1 };
        if options & 14 != 0 {
            return None;
        } // unspecified or custom ordering
        let mut omit = 0u64;
        if options & 1 != 0 {
            for _ in 0..8 {
                omit = (omit << 8) | u64::from(fields.next()?);
            }
        }
        if omit >> positions.len() != 0 {
            return None;
        }
        for (i, pos) in positions.iter().enumerate() {
            if omit & (1 << i) == 0 {
                speakers.push(POSITIONS.iter().find(|(id, _)| id == pos)?.1);
            }
        }
    }
    if speakers.is_empty() || speakers.len() != usize::from(channels) {
        return None;
    }
    let native = speakers.windows(2).all(|p| (p[0] as u8) < p[1] as u8);
    Some(ChannelLayout {
        order: if native {
            ChannelOrder::Native
        } else {
            ChannelOrder::Custom
        },
        nb_channels: u32::from(channels),
        channels: speakers,
    })
}
