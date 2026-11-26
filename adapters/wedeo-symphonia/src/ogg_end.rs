//! Symphonia 0.5 exposes the final Ogg granule through its seek index.
//! For forward-only inputs, read it from the CRC-checked EOS page instead.
//! The Ogg reader still handles packet splitting, metadata and recovery.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use symphonia::core::{checksum::Crc32, io::Monitor};

pub(crate) type EndSlot = Arc<OnceLock<u64>>;
pub(crate) type SharedEnds = Arc<Mutex<HashMap<u32, EndSlot>>>;

struct FinalPage {
    slot: EndSlot,
    granule: u64,
    expected_crc: u32,
    crc: Crc32,
}

pub(crate) struct PageObserver {
    header: Vec<u8>,
    body_left: usize,
    final_page: Option<FinalPage>,
    at_bos: bool,
    ends: SharedEnds,
}

impl PageObserver {
    pub(crate) fn new(ends: SharedEnds) -> Self {
        Self {
            header: Vec::new(),
            body_left: 0,
            final_page: None,
            at_bos: true,
            ends,
        }
    }

    /// Buffer at most 27 header bytes and 255 laces, regardless of packet
    /// length or input chunking. Ordinary page payloads pass untouched.
    pub(crate) fn observe(&mut self, mut input: &[u8]) -> bool {
        while !input.is_empty() {
            if self.body_left == 0 {
                if !fill(&mut self.header, &mut input, 27) {
                    break;
                }
                if !self.header.starts_with(b"OggS\0") || self.header[5] & !7 != 0 {
                    return false;
                }
                let size = 27 + usize::from(self.header[26]);
                if !fill(&mut self.header, &mut input, size) {
                    break;
                }

                let flags = self.header[5];
                self.at_bos &= flags & 2 != 0;
                self.body_left = self.header[27..].iter().map(|&s| usize::from(s)).sum();
                if self.at_bos || flags & 4 != 0 {
                    let id = u32::from_le_bytes(self.header[14..18].try_into().unwrap());
                    let mut streams = self
                        .ends
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if self.at_bos {
                        streams.entry(id).or_default();
                    }
                    if flags & 4 != 0
                        && let Some(slot) = streams.get(&id)
                    {
                        let granule = u64::from_le_bytes(self.header[6..14].try_into().unwrap());
                        let expected_crc =
                            u32::from_le_bytes(self.header[22..26].try_into().unwrap());
                        self.header[22..26].fill(0);
                        let mut crc = Crc32::new(0);
                        crc.process_buf_bytes(&self.header);
                        self.final_page = Some(FinalPage {
                            slot: Arc::clone(slot),
                            granule,
                            expected_crc,
                            crc,
                        });
                    }
                }
                self.header.clear();
            }

            let take = self.body_left.min(input.len());
            if let Some(page) = &mut self.final_page {
                page.crc.process_buf_bytes(&input[..take]);
            }
            self.body_left -= take;
            input = &input[take..];
            if self.body_left == 0
                && let Some(page) = self.final_page.take()
                && page.crc.crc() == page.expected_crc
                && page.granule <= i64::MAX as u64
            {
                let _ = page.slot.set(page.granule);
            }
        }
        true
    }
}

fn fill(header: &mut Vec<u8>, input: &mut &[u8], size: usize) -> bool {
    let take = size.saturating_sub(header.len()).min(input.len());
    header.extend_from_slice(&input[..take]);
    *input = &input[take..];
    header.len() >= size
}

#[cfg(test)]
mod tests {
    use super::*;

    // An Ogg page with one packet; the zero lace terminates exact multiples of 255.
    fn page(serial: u32, flags: u8, granule: u64, payload: &[u8]) -> Vec<u8> {
        let mut page = vec![0; 27];
        page[..4].copy_from_slice(b"OggS");
        page[5] = flags;
        page[6..14].copy_from_slice(&granule.to_le_bytes());
        page[14..18].copy_from_slice(&serial.to_le_bytes());
        page[26] = (payload.len() / 255 + 1) as u8;
        page.resize(27 + payload.len() / 255, 255);
        page.push((payload.len() % 255) as u8);
        page.extend_from_slice(payload);
        let mut crc = Crc32::new(0);
        crc.process_buf_bytes(&page);
        page[22..26].copy_from_slice(&crc.crc().to_le_bytes());
        page
    }

    #[test]
    fn eos_requires_a_complete_valid_page_for_its_own_stream() {
        let ends = SharedEnds::default();
        let mut observer = PageObserver::new(ends.clone());
        let nested = page(7, 4, 1, b"payload bytes");
        let mut corrupt = page(7, 4, 2, &[0; 510]);
        *corrupt.last_mut().unwrap() ^= 1;
        for bytes in [
            page(7, 2, 0, b"OpusHead"),
            page(8, 2, 0, b"OpusHead"),
            page(7, 0, 0, &nested),
            page(8, 4, 42, &[]),
            corrupt,
        ] {
            for chunk in bytes.chunks(3) {
                assert!(observer.observe(chunk));
            }
        }
        let slot = ends.lock().unwrap()[&7].clone();
        assert_eq!(ends.lock().unwrap()[&8].get(), Some(&42));
        assert_eq!(slot.get(), None);
        let valid = page(7, 4, 961, &[1; 510]);
        for byte in &valid[..valid.len() - 1] {
            assert!(observer.observe(std::slice::from_ref(byte)));
        }
        assert_eq!(slot.get(), None);
        assert!(observer.observe(valid.last_chunk::<1>().unwrap()));
        assert_eq!(slot.get(), Some(&961));
    }
}
