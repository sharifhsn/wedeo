//! MPEG-4 Visual packet clock signals shared by RIFF and Matroska readers.
use wedeo_core::BitReader;

/// VOL control flag from ISO/IEC 14496-2 §6.2.3. Absent control parameters
/// leave the reorder depth unknown until a B-VOP is observed.
pub fn low_delay(data: &[u8]) -> Option<bool> {
    let (_, unit) =
        crate::mpeg12::units(data).find(|(_, u)| matches!(u.first(), Some(0x20..=0x2f)))?;
    let mut bits = BitReader::new(&unit[1..]);
    bits.read_bits(9).ok()?;
    if bits.read_bits(1).ok()? != 0 {
        bits.read_bits(7).ok()?;
    }
    if bits.read_bits(4).ok()? == 15 {
        bits.read_bits(16).ok()?;
    }
    if bits.read_bits(1).ok()? == 0 {
        return None;
    }
    bits.read_bits(2).ok()?;
    Some(bits.read_bits(1).ok()? != 0)
}

pub fn picture_type(data: &[u8]) -> Option<u8> {
    let (_, unit) = crate::mpeg12::units(data).find(|(_, u)| u.first() == Some(&0xb6))?;
    Some(*unit.get(1)? >> 6)
}
