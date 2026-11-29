//! HEVC picture reconstruction and display from Annex B or length-prefixed movie samples.
use rust_h265::{DecodeLimits, Decoder as Hevc, Frame, PixelData};
use std::{collections::VecDeque, sync::Arc};
use wedeo_core::*;
use wedeo_syntax::hevc::Geometry;

fn invalid(d: impl ToString) -> Error {
    Error::invalid_data("hevc", d.to_string())
}

struct Movie {
    config: Vec<Vec<u8>>,
    length_size: Option<usize>,
    geometry: Geometry,
}

struct Clock {
    pts: Timestamp,
    dts: Timestamp,
    duration: i64,
    flags: PacketFlags,
}

pub(super) struct Pictures {
    movie: Option<Movie>,
    needs_config: bool,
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
            movie: None,
            needs_config: false,
            inner: Hevc::with_limits(DecodeLimits {
                max_picture_pixels: 32 * 1024 * 1024,
                ..Default::default()
            })
            .with_capped_transform_skip_limit()
            .with_display_order(),
            ready: VecDeque::new(),
            draining: false,
            health: StreamHealth::new(),
            color,
            time_base,
        }
    }
    pub(super) fn movie(
        color: ColorDesc,
        time_base: Rational,
        config: Vec<Vec<u8>>,
        length_size: Option<usize>,
        geometry: Geometry,
    ) -> Result<Self> {
        let mut decoder = Self::new(color, time_base);
        decoder.movie = Some(Movie {
            config,
            length_size,
            geometry,
        });
        decoder.configure()?;
        Ok(decoder)
    }

    fn configure(&mut self) -> Result<()> {
        if let Some(movie) = &self.movie {
            for raw in &movie.config {
                let nal =
                    rust_h265::parse_nal(raw).ok_or_else(|| invalid("invalid hvcC NAL header"))?;
                if nal.nal_unit_type.is_vcl() {
                    return Err(invalid("picture in hvcC parameter sets"));
                }
                self.inner.decode_nal(&nal).map_err(invalid)?;
            }
        }
        self.needs_config = false;
        Ok(())
    }

    fn submit_nal(&mut self, raw: &[u8], packet: &Packet, first_seen: &mut bool) -> Result<()> {
        let nal = rust_h265::parse_nal(raw).ok_or_else(|| invalid("invalid NAL header"))?;
        if nal.nuh_layer_id != 0 {
            return Err(Error::unsupported("hevc", "layered stream"));
        }
        let mut tag = None;
        if let Some(movie) = &self.movie {
            if nal.nal_unit_type == rust_h265::NalUnitType::Sps
                && Geometry::from_sps(&nal.rbsp)? != movie.geometry
            {
                return Err(Error::unsupported("hevc", "sequence geometry changed"));
            }
            if nal.nal_unit_type.is_vcl()
                && nal
                    .rbsp
                    .first()
                    .ok_or_else(|| invalid("empty coded slice"))?
                    & 0x80
                    != 0
            {
                if *first_seen {
                    return Err(Error::unsupported(
                        "hevc",
                        "multiple pictures in one sample",
                    ));
                }
                *first_seen = true;
                tag = Some(Arc::new(Clock {
                    pts: packet.pts,
                    dts: packet.dts,
                    duration: packet.duration,
                    flags: packet.flags,
                }) as rust_h265::decoder::PictureTag);
            }
        }
        if let Some(f) = self.inner.decode_tagged_nal(&nal, tag).map_err(invalid)? {
            self.ready.push_back(f);
        }
        while let Some(f) = self.inner.next_output() {
            self.ready.push_back(f);
        }
        Ok(())
    }
    fn picture(&self, f: Frame) -> Result<MediaUnit> {
        let base = match f.chroma_format_idc {
            1 => PixelLayout::YUV420P,
            3 => PixelLayout::YUV444P,
            _ => {
                return Err(Error::unsupported("hevc", "unsupported chroma sampling"));
            }
        };
        let depth = match f.bit_depth {
            8 => SampleDepth::U8,
            10 => SampleDepth::U10,
            12 => SampleDepth::U12,
            _ => {
                return Err(Error::unsupported("hevc", "unsupported picture depth"));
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
        if let Some(movie) = &self.movie {
            if layout != movie.geometry.layout
                || (frame.width, frame.height) != (movie.geometry.width, movie.geometry.height)
            {
                return Err(invalid("decoded picture differs from hvcC geometry"));
            }
            let clock = f
                .tag
                .as_ref()
                .and_then(|t| t.downcast_ref::<Clock>())
                .ok_or_else(|| invalid("missing movie sample clock"))?;
            frame.pts = clock.pts;
            frame.pkt_dts = clock.dts;
            frame.duration = clock.duration;
            if clock.flags.contains(PacketFlags::KEY) {
                frame.flags.insert(FrameFlags::KEY);
            }
        }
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
        if self.needs_config {
            self.configure()?;
        }
        if p.data.is_empty() {
            return Err(invalid("empty access unit"));
        }
        let mut first_seen = false;
        if self.movie.is_some() && p.time_base != self.time_base {
            return Err(Error::unsupported("hevc", "changing packet clock"));
        }
        if let Some(length) = self.movie.as_ref().and_then(|m| m.length_size) {
            let mut bytes = p.data.data();
            while !bytes.is_empty() {
                let (prefix, rest) = bytes
                    .split_at_checked(length)
                    .ok_or_else(|| invalid("truncated NAL length"))?;
                let size = prefix
                    .iter()
                    .fold(0usize, |n, &b| (n << 8) | usize::from(b));
                let (nal, tail) = rest
                    .split_at_checked(size)
                    .ok_or_else(|| invalid("short NAL unit"))?;
                self.submit_nal(nal, p, &mut first_seen)?;
                bytes = tail;
            }
        } else {
            if self.movie.is_none() && (p.pts.is_known() || p.dts.is_known()) {
                return Err(Error::unsupported(
                    "hevc",
                    "expected untimed elementary packets",
                ));
            }
            let mut units = wedeo_syntax::hevc::iter_annexb_nals(p.data.data()).peekable();
            if units.peek().is_none() {
                return Err(invalid("empty elementary access unit"));
            }
            for unit in units {
                self.submit_nal(unit?.raw, p, &mut first_seen)?;
            }
        }
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        loop {
            let frame = self
                .ready
                .pop_front()
                .or_else(|| self.draining.then(|| self.inner.flush()).flatten());
            if let Some(frame) = frame {
                if frame
                    .tag
                    .as_ref()
                    .and_then(|t| t.downcast_ref::<Clock>())
                    .is_some_and(|c| c.flags.contains(PacketFlags::DISCARD))
                {
                    continue;
                }
                return self.picture(frame).map(RecvStatus::Ready);
            }
            if !self.draining {
                return Ok(RecvStatus::NeedMore);
            }
            if let Some(e) = self.inner.next_error() {
                return Err(invalid(e));
            }
            return Ok(RecvStatus::Eof);
        }
    }
    fn flush(&mut self) {
        let movie = self.movie.take();
        *self = Self::new(self.color, self.time_base);
        self.needs_config = movie.is_some();
        self.movie = movie;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
