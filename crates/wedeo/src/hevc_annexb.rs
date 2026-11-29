//! Untimed Annex B elementary streams. HEVC's display queue decides picture order.
use rust_h265::{DecodeLimits, Decoder as Hevc, Frame, PixelData};
use std::collections::VecDeque;
use wedeo_core::*;

fn invalid(d: impl ToString) -> Error {
    Error::invalid_data("hevc/annexb", d.to_string())
}

pub(super) struct Pictures {
    inner: Hevc,
    ready: VecDeque<Frame>,
    draining: bool,
    health: StreamHealth,
    color: ColorDesc,
    time_base: Rational,
}
impl Pictures {
    pub(super) fn new(color: ColorDesc, time_base: Rational) -> Self {
        Self {
            inner: Hevc::with_limits(DecodeLimits {
                max_picture_pixels: 32 * 1024 * 1024,
                ..Default::default()
            })
            .with_display_order(),
            ready: VecDeque::new(),
            draining: false,
            health: StreamHealth::new(),
            color,
            time_base,
        }
    }
    fn picture(&self, f: Frame) -> Result<MediaUnit> {
        let base = match f.chroma_format_idc {
            1 => PixelLayout::YUV420P,
            3 => PixelLayout::YUV444P,
            _ => {
                return Err(Error::unsupported(
                    "hevc/annexb",
                    "unsupported chroma sampling",
                ));
            }
        };
        let depth = match f.bit_depth {
            8 => SampleDepth::U8,
            10 => SampleDepth::U10,
            12 => SampleDepth::U12,
            _ => {
                return Err(Error::unsupported(
                    "hevc/annexb",
                    "unsupported picture depth",
                ));
            }
        };
        let layout = PixelLayout { depth, ..base };
        let mut planes = Vec::with_capacity(3);
        for (i, samples) in [f.y, f.u, f.v].into_iter().enumerate() {
            let (width, height) = layout
                .plane_dims(f.width, f.height, i)
                .ok_or_else(|| invalid("invalid decoded plane"))?;
            let buffer = match samples {
                PixelData::U8(v) if depth == SampleDepth::U8 && v.len() == width * height => {
                    Buffer::from_slice(&v)
                }
                PixelData::U16(v)
                    if depth != SampleDepth::U8 && v.len() == (width / 2) * height =>
                {
                    let mut buf = Buffer::new(width * height);
                    let bytes = buf
                        .try_data_mut()
                        .ok_or_else(|| invalid("shared picture plane"))?;
                    for (dst, s) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(v) {
                        *dst = s.to_le_bytes();
                    }
                    buf
                }
                _ => return Err(invalid("decoded plane precision or size differs from SPS")),
            };
            planes.push(BorderedPlane::from_buffer(
                buffer,
                0,
                width as isize,
                width,
                height,
            ));
        }
        let mut frame = VideoFrame::from_planes(f.width, f.height, layout, planes);
        frame.color = self.color;
        frame.time_base = self.time_base;
        Ok(MediaUnit::Video(frame))
    }
}
impl Decoder for Pictures {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if !self.ready.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            self.draining = true;
            return Ok(SendStatus::Accepted);
        };
        if self.draining {
            return Err(invalid("packet after EOS"));
        }
        if p.pts.is_known() || p.dts.is_known() {
            return Err(Error::unsupported(
                "hevc/annexb",
                "expected untimed elementary packets",
            ));
        }
        let mut any = false;
        for unit in wedeo_syntax::hevc::iter_annexb_nals(p.data.data()) {
            let unit = unit?;
            if unit.header.nuh_layer_id != 0 {
                return Err(Error::unsupported("hevc/annexb", "layered stream"));
            }
            let nal =
                rust_h265::parse_nal(unit.raw).ok_or_else(|| invalid("invalid NAL header"))?;
            if let Some(f) = self.inner.decode_nal(&nal).map_err(invalid)? {
                self.ready.push_back(f);
            }
            while let Some(f) = self.inner.next_output() {
                self.ready.push_back(f);
            }
            any = true;
        }
        if !any {
            return Err(invalid("empty elementary access unit"));
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        if let Some(f) = self.ready.pop_front() {
            return self.picture(f).map(RecvStatus::Ready);
        }
        if !self.draining {
            return Ok(RecvStatus::NeedMore);
        }
        if let Some(f) = self.inner.flush() {
            return self.picture(f).map(RecvStatus::Ready);
        }
        if let Some(e) = self.inner.next_error() {
            return Err(invalid(e));
        }
        Ok(RecvStatus::Eof)
    }
    fn flush(&mut self) {
        *self = Self::new(self.color, self.time_base);
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
