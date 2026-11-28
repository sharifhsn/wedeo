//! Retain a forward input from its current byte position for packet-index replay.
use super::{BufByteSource, ByteSource, MemorySource};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub struct ReplayRetention(Arc<AtomicBool>);

impl ReplayRetention {
    /// Replay the remaining saved prefix, then read directly from the input.
    pub fn release(&self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

struct Replay<S> {
    input: BufByteSource,
    saved: Option<S>,
    base: u64,
    pos: u64,
    end: u64,
    retain: Arc<AtomicBool>,
    eof: bool,
}
impl<S: Read + Write + Seek> Read for Replay<S> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.pos < self.end {
            let n = dst
                .len()
                .min(usize::try_from(self.end - self.pos).unwrap_or(usize::MAX));
            let store = self.saved.as_mut().ok_or(io::ErrorKind::Unsupported)?;
            store.seek(SeekFrom::Start(self.pos - self.base))?;
            let n = store.read(&mut dst[..n])?;
            self.pos += n as u64;
            return Ok(n);
        }
        if !self.retain.load(Ordering::Relaxed) {
            self.saved.take();
        }
        let n = self.input.read(dst)?;
        self.eof = n == 0;
        if let Some(store) = &mut self.saved
            && n > 0
        {
            store.seek(SeekFrom::Start(self.end - self.base))?;
            store.write_all(&dst[..n])?;
        }
        self.end += n as u64;
        self.pos = self.end;
        Ok(n)
    }
}
impl<S: Read + Write + Seek + Send> ByteSource for Replay<S> {
    fn is_seekable(&self) -> bool {
        self.retain.load(Ordering::Relaxed)
    }
    fn size_hint(&self) -> Option<u64> {
        self.input.size_hint().or(self.eof.then_some(self.end))
    }
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        if !self.is_seekable() {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let target = match from {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(n) => self.pos.checked_add_signed(n),
            SeekFrom::End(n) => {
                if !self.eof {
                    self.pos = self.end;
                    io::copy(self, &mut io::sink())?;
                }
                self.end.checked_add_signed(n)
            }
        }
        .filter(|&n| n >= self.base)
        .ok_or(io::ErrorKind::InvalidInput)?;
        if target > self.end {
            self.pos = self.end;
            let n = target - self.end;
            if io::copy(&mut self.take(n), &mut io::sink())? != n {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        }
        self.pos = target;
        Ok(target)
    }
}
impl BufByteSource {
    /// Save bytes consumed from here into the supplied empty seekable store.
    /// Dropping the handle keeps retention enabled; release it after a one-shot seek.
    pub fn retain_for_replay<S: Read + Write + Seek + Send + 'static>(
        &mut self,
        store: S,
    ) -> ReplayRetention {
        let base = self.tell();
        let input = std::mem::replace(self, Self::new(Box::new(MemorySource::new(Vec::new()))));
        let retain = Arc::new(AtomicBool::new(true));
        *self = Self::new(Box::new(Replay {
            input,
            saved: Some(store),
            base,
            pos: base,
            end: base,
            retain: retain.clone(),
            eof: false,
        }));
        self.stream_pos = base;
        ReplayRetention(retain)
    }
}
