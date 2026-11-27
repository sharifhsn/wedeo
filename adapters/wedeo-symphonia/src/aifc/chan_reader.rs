//! Collect CHAN while the aifc library consumes a forward-only FORM header.
use super::*;

pub(super) struct ChanReader<'a> {
    pub source: &'a mut Source,
    pub data: Vec<u8>,
    header: Vec<u8>,
    skip: usize,
    collect: usize,
    done: bool,
}
impl<'a> ChanReader<'a> {
    pub fn new(source: &'a mut Source) -> Self {
        Self {
            source,
            data: Vec::new(),
            header: Vec::with_capacity(8),
            skip: 12,
            collect: 0,
            done: false,
        }
    }
    fn observe(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() && !self.done {
            if self.collect > 0 {
                let n = self.collect.min(bytes.len());
                self.data.extend_from_slice(&bytes[..n]);
                self.collect -= n;
                bytes = &bytes[n..];
            } else if self.skip > 0 {
                let n = self.skip.min(bytes.len());
                self.skip -= n;
                bytes = &bytes[n..];
            } else {
                let n = (8 - self.header.len()).min(bytes.len());
                self.header.extend_from_slice(&bytes[..n]);
                bytes = &bytes[n..];
                if self.header.len() == 8 {
                    let len = u32::from_be_bytes(self.header[4..].try_into().unwrap()) as usize;
                    self.done = &self.header[..4] == b"SSND";
                    if &self.header[..4] == b"CHAN" && (12..=12 + 20 * 65535).contains(&len) {
                        self.data.clear();
                        self.collect = len;
                        self.skip = len % 2;
                    } else {
                        self.skip = len.saturating_add(len % 2);
                    }
                    self.header.clear();
                }
            }
        }
    }
}
impl Read for ChanReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.source.read(buf)?;
        self.observe(&buf[..n]);
        Ok(n)
    }
}
