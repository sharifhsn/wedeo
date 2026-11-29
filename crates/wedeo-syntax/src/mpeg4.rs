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

/// Queue the second VOP from a DivX packed packet and return it on the next
/// packet clock. A subsequent tiny N-VOP consumes the queue, as in FFmpeg's
/// mpeg4_unpack_bframes bitstream filter. The compressed image bytes are shared.
#[derive(Default)]
pub struct PackedVops {
    pending: Option<wedeo_core::Buffer>,
}
impl PackedVops {
    pub fn next(&mut self, data: &wedeo_core::Buffer) -> wedeo_core::Result<wedeo_core::Buffer> {
        let mut vops = crate::mpeg12::units(data.data()).filter(|(_, u)| u.first() == Some(&0xb6));
        let first = vops.next();
        if let Some((cut, _)) = vops.next() {
            if vops.next().is_some() || self.pending.is_some() {
                return Err(wedeo_core::Error::invalid_data(
                    "mpeg4/packed",
                    "overlapping packed picture groups",
                ));
            }
            self.pending = data.subslice(cut..data.len());
            return data.subslice(0..cut).ok_or_else(|| {
                wedeo_core::Error::invalid_data("mpeg4/packed", "invalid picture boundary")
            });
        }
        if first.is_some()
            && let Some(held) = self.pending.take()
        {
            if data.len() > 19 {
                self.pending = Some(data.clone());
            }
            return Ok(held);
        }
        Ok(data.clone())
    }
    /// A final packed tail has no AVI presentation slot when no later packet
    /// arrives. FFmpeg drops that tail and drains the last scheduled anchor.
    pub fn finish(&mut self) {
        self.pending = None;
    }
}

/// Position of the packed-mode suffix in DivX user data, when present.
pub fn packed_marker(data: &[u8]) -> Option<usize> {
    for (at, u) in crate::mpeg12::units(data) {
        if u.starts_with(b"\xb2DivX") {
            let text = &u[1..u.len().min(256)];
            if let Some(i) = text.iter().position(|&b| b == 0)
                && i > 0
                && text[i - 1] == b'p'
            {
                return Some(at + 4 + i - 1);
            }
        }
    }
    None
}
