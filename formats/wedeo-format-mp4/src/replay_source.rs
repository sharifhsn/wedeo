//! Retain consumed input on disk when MOV indexes need to revisit a pipe.
use wedeo_core::{BufByteSource, Error, Result};

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn enable(mut source: BufByteSource) -> Result<BufByteSource> {
    let file = tempfile::tempfile().map_err(|e| Error::io("mp4/replay", &e))?;
    source.retain_for_replay(file);
    Ok(source)
}
#[cfg(target_arch = "wasm32")]
pub(super) fn enable(_: BufByteSource) -> Result<BufByteSource> {
    Err(Error::not_seekable(
        "mp4/replay",
        "supply a seekable input for MOV edits requiring replay",
    ))
}
