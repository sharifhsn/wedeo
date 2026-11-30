//! VP8 keyframes specify the current coded geometry before the compressed header.
use wedeo_core::VideoStreamParams;

pub fn refine_video_params(video: &mut VideoStreamParams, payload: &[u8]) {
    let Some(header) = payload.get(..10) else {
        return;
    };
    if header[0] & 1 != 0 || header[3..6] != [0x9d, 0x01, 0x2a] {
        return;
    }
    let width = u16::from_le_bytes([header[6], header[7]]) & 0x3fff;
    let height = u16::from_le_bytes([header[8], header[9]]) & 0x3fff;
    if width != 0 && height != 0 {
        let size = (u32::from(width), u32::from(height));
        video.first_picture_size = (size != (video.width, video.height)).then_some(size);
    }
}
