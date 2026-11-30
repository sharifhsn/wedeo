//! High 4:4:4 Predictive and transform-bypass reconstruction. Tag coded pictures with a serial
//! independent of PTS, since missing or repeated container PTS are legal.
use super::{Clock, Pixels, bad};
use oxideav_core as ox;
use std::collections::{BTreeMap, VecDeque};
use wedeo_core::*;

pub(super) struct PredictiveDecoder {
    backend: Box<dyn ox::Decoder>,
    annexb: Vec<u8>,
    current: Option<Clock>,
    serial: i64,
    pending: BTreeMap<i64, Clock>,
}
impl PredictiveDecoder {
    pub fn new() -> Result<Self> {
        let p = ox::CodecParameters::video(ox::CodecId::new("h264"));
        let backend = oxideav_h264::h264_decoder::make_decoder(&p).map_err(bad)?;
        Ok(Self {
            backend,
            annexb: Vec::new(),
            current: None,
            serial: 0,
            pending: BTreeMap::new(),
        })
    }
    pub fn push_nal(&mut self, raw: &[u8], clock: Option<Clock>) -> Result<()> {
        if self
            .annexb
            .len()
            .saturating_add(raw.len())
            .saturating_add(4)
            > 256 * 1024 * 1024
        {
            return Err(bad("AVC access unit exceeds 256 MiB"));
        }
        self.annexb.extend_from_slice(&[0, 0, 0, 1]);
        self.annexb.extend_from_slice(raw);
        if self.current.is_none() {
            self.current = clock;
        }
        Ok(())
    }
    pub fn submit(&mut self, out: &mut VecDeque<VideoFrame>) -> Result<()> {
        if self.annexb.is_empty() {
            return Ok(());
        }
        let mut packet =
            ox::Packet::new(0, ox::TimeBase::new(1, 1), std::mem::take(&mut self.annexb));
        if let Some(m) = self.current.take() {
            if self.pending.len() >= 64 {
                return Err(bad("AVC picture reorder window exceeded"));
            }
            packet.pts = Some(self.serial);
            packet.flags.keyframe = m.key;
            self.pending.insert(self.serial, m);
            self.serial = self
                .serial
                .checked_add(1)
                .ok_or_else(|| bad("AVC picture count overflow"))?;
        }
        self.backend.send_packet(&packet).map_err(bad)?;
        // Reuse the access-unit allocation for the next picture.
        self.annexb = packet.data;
        self.annexb.clear();
        self.drain(out, false)
    }
    pub fn finish(&mut self, out: &mut VecDeque<VideoFrame>) -> Result<()> {
        self.backend.flush().map_err(bad)?;
        self.drain(out, true)?;
        if !self.pending.is_empty() {
            return Err(bad("AVC decoder did not emit every submitted picture"));
        }
        Ok(())
    }
    fn drain(&mut self, out: &mut VecDeque<VideoFrame>, end: bool) -> Result<()> {
        loop {
            let frame = match self.backend.receive_frame() {
                Ok(ox::Frame::Video(f)) => f,
                Err(ox::Error::NeedMore) if !end => return Ok(()),
                Err(ox::Error::Eof) if end => return Ok(()),
                Err(e) => return Err(bad(e)),
                _ => return Err(bad("expected AVC video picture")),
            };
            let m = frame
                .pts
                .and_then(|id| self.pending.remove(&id))
                .ok_or_else(|| bad("AVC output has no corresponding submitted picture"))?;
            if m.discard {
                continue;
            }
            if frame.image_planes().len() != m.layout.plane_count() {
                return Err(bad("AVC plane count disagrees with SPS"));
            }
            let mut planes = Vec::with_capacity(m.layout.plane_count());
            for (i, p) in frame
                .planes
                .into_iter()
                .take(m.layout.plane_count())
                .enumerate()
            {
                let (w, h) = m
                    .layout
                    .plane_dims(m.width, m.height, i)
                    .ok_or_else(|| bad("invalid full-chroma plane"))?;
                if p.stride < w || p.stride.checked_mul(h).is_none_or(|n| n > p.data.len()) {
                    return Err(bad("short full-chroma plane"));
                }
                planes.push(BorderedPlane::from_buffer(
                    Buffer::from_external(Box::new(Pixels(p.data))),
                    0,
                    p.stride as isize,
                    w,
                    h,
                ));
            }
            out.push_back(m.frame(m.width, m.height, planes));
        }
    }
}
