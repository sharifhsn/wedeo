//! Shared storage for animated image output and lossless delta rectangles.
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use wedeo_core::{BorderedPlane, ByteSink, Error, Result};

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn spool() -> Result<File> {
    tempfile::tempfile().map_err(|e| Error::io("animation/spool", &e))
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn spool() -> Result<File> {
    Err(Error::not_seekable(
        "animation",
        "rewinding a pipe requires temporary-file storage",
    ))
}

/// Patch a completed file in place when possible. Publish a pipe only after
/// its length or animation count has been finalized.
pub(crate) struct Output {
    sink: Box<dyn ByteSink>,
    temp: Option<File>,
}
impl Output {
    pub(crate) fn new(sink: Box<dyn ByteSink>) -> Result<Self> {
        let temp = if sink.is_seekable() {
            None
        } else {
            Some(spool()?)
        };
        Ok(Self { sink, temp })
    }
    pub(crate) fn finish(mut self) -> io::Result<()> {
        if let Some(mut f) = self.temp.take() {
            f.rewind()?;
            io::copy(&mut f, &mut self.sink)?;
        } else {
            self.sink.seek(SeekFrom::End(0))?;
        }
        self.sink.flush()
    }
}
impl Write for Output {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if let Some(f) = &mut self.temp {
            f.write(b)
        } else {
            self.sink.write(b)
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        if let Some(f) = &mut self.temp {
            f.flush()
        } else {
            self.sink.flush()
        }
    }
}
impl Seek for Output {
    fn seek(&mut self, p: SeekFrom) -> io::Result<u64> {
        if let Some(f) = &mut self.temp {
            f.seek(p)
        } else {
            self.sink.seek(p)
        }
    }
}
fn visible_row(plane: &BorderedPlane, y: usize, bytes: usize) -> Result<&[u8]> {
    plane
        .row(y)
        .and_then(|r| r.get(..bytes))
        .ok_or_else(|| Error::invalid_data("animation", "short packed reference row"))
}
/// Keep the full presentation timeline while compressing only changed pixels.
/// Invisible RGB is part of the comparison for straight-alpha rasters.
pub(crate) fn changed_rectangle(
    current: &BorderedPlane,
    previous: Option<&BorderedPlane>,
    width: usize,
    height: usize,
    bpp: usize,
) -> Result<(usize, usize, usize, usize)> {
    let Some(previous) = previous else {
        return Ok((0, 0, width, height));
    };
    let (mut left, mut right, mut top, mut bottom) = (width, 0, height, 0);
    for y in 0..height {
        let a = visible_row(current, y, width * bpp)?;
        let b = visible_row(previous, y, width * bpp)?;
        if a == b {
            continue;
        }
        let mut changed = a
            .chunks_exact(bpp)
            .zip(b.chunks_exact(bpp))
            .enumerate()
            .filter(|(_, (x, y))| x != y);
        if let Some((first, _)) = changed.next() {
            left = left.min(first);
            right = right.max(changed.next_back().map_or(first, |(i, _)| i) + 1);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    if bottom == 0 {
        Ok((0, 0, 1, 1))
    } else {
        Ok((left, top, right - left, bottom - top))
    }
}
