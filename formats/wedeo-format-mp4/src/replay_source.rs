//! Retain consumed input on disk when MOV indexes need to revisit a pipe.
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, Read, Seek, SeekFrom, Write};
use wedeo_core::{BufByteSource, Error, Result};

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn enable(source: BufByteSource) -> Result<BufByteSource> {
    use wedeo_core::ByteSource;
    struct Replay {
        input: BufByteSource,
        file: std::fs::File,
        base: u64,
        position: u64,
        end: u64,
        eof: bool,
    }
    impl Read for Replay {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            if dst.is_empty() {
                return Ok(0);
            }
            let bytes = if self.position < self.end {
                let n = dst
                    .len()
                    .min((self.end - self.position).try_into().unwrap_or(usize::MAX));
                self.file.seek(SeekFrom::Start(self.position - self.base))?;
                self.file.read(&mut dst[..n])?
            } else {
                let n = self.input.read(dst)?;
                self.eof = n == 0;
                if n > 0 {
                    self.file.seek(SeekFrom::Start(self.end - self.base))?;
                    self.file.write_all(&dst[..n])?;
                    self.end += n as u64;
                }
                n
            };
            self.position += bytes as u64;
            Ok(bytes)
        }
    }
    impl ByteSource for Replay {
        fn is_seekable(&self) -> bool {
            true
        }
        fn size_hint(&self) -> Option<u64> {
            self.input.size_hint().or(self.eof.then_some(self.end))
        }
        fn seek(&mut self, value: SeekFrom) -> io::Result<u64> {
            let target = match value {
                SeekFrom::Start(n) => Some(n),
                SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
                SeekFrom::End(delta) => {
                    if !self.eof {
                        self.position = self.end;
                        io::copy(self, &mut io::sink())?;
                    }
                    self.end.checked_add_signed(delta)
                }
            }
            .filter(|&n| n >= self.base)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "seek before retained input")
            })?;
            if target > self.end {
                self.position = self.end;
                let n = target - self.end;
                if io::copy(&mut self.take(n), &mut io::sink())? != n {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            }
            self.position = target;
            Ok(target)
        }
    }
    let base = source.tell();
    let file = tempfile::tempfile().map_err(|e| Error::io("mp4/replay", &e))?;
    let mut io = BufByteSource::new(Box::new(Replay {
        input: source,
        file,
        base,
        position: base,
        end: base,
        eof: false,
    }));
    io.seek_abs(base).map_err(|e| Error::io("mp4/replay", &e))?;
    Ok(io)
}
#[cfg(target_arch = "wasm32")]
pub(super) fn enable(_: BufByteSource) -> Result<BufByteSource> {
    Err(Error::not_seekable(
        "mp4/replay",
        "supply a seekable input for MOV edits requiring replay",
    ))
}
