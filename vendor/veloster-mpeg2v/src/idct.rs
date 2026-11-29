//! MPEG-1/2 and MPEG-4 Visual share the same FFmpeg-compatible 8-bit transform.
pub(crate) fn idct(block: &mut [i32; 64], _dc_only: bool) {
    wedeo_video_ops::mpeg_idct::inverse_8x8(block);
}
