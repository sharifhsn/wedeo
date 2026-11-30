//! Single-pass video encoders using the synchronous OxideAV frame interface.
use oxideav_core as ox;
use wedeo_core::*;

pub(crate) enum Factory {
    #[cfg(feature = "mjpeg-encode")]
    Mjpeg,
    #[cfg(feature = "prores")]
    Prores,
    #[cfg(feature = "hevc-encode")]
    Hevc,
    #[cfg(feature = "vp8-encode")]
    Vp8,
    #[cfg(feature = "vp9-encode")]
    Vp9,
    #[cfg(feature = "ffv1-encode")]
    Ffv1,
}

type MakeEncoder = Box<dyn Fn(&ox::CodecParameters) -> ox::Result<Box<dyn ox::Encoder>> + Send>;

fn invalid(detail: impl ToString) -> Error {
    Error::invalid_data("video encoder", detail.to_string())
}

#[cfg(feature = "ffv1-encode")]
fn ffv1_encoder(params: &ox::CodecParameters) -> ox::Result<Box<dyn ox::Encoder>> {
    let mut codecs = ox::CodecRegistry::new();
    oxideav_ffv1::register_codecs(&mut codecs);
    codecs.first_encoder(params)
}

#[cfg(any(feature = "vp8-encode", feature = "vp9-encode"))]
mod vpx;

impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        match self {
            #[cfg(feature = "mjpeg-encode")]
            Self::Mjpeg => &EncoderDescriptor {
                codec_id: CodecId::Mjpeg,
                name: "mjpeg",
                long_name: "Motion JPEG intra pictures (OxideAV)",
                media_type: MediaType::Video,
            },
            #[cfg(feature = "prores")]
            Self::Prores => &EncoderDescriptor {
                codec_id: CodecId::Prores,
                name: "prores",
                long_name: "ProRes 422 / 4444 editing master",
                media_type: MediaType::Video,
            },
            #[cfg(feature = "hevc-encode")]
            Self::Hevc => &EncoderDescriptor {
                codec_id: CodecId::Hevc,
                name: "hevc",
                long_name: "HEVC low-delay inter and range-extension intra (OxideAV)",
                media_type: MediaType::Video,
            },
            #[cfg(feature = "vp8-encode")]
            Self::Vp8 => &EncoderDescriptor {
                codec_id: CodecId::Vp8,
                name: "vp8",
                long_name: "VP8 low-delay inter (8-bit YUV420P, OxideAV)",
                media_type: MediaType::Video,
            },
            #[cfg(feature = "vp9-encode")]
            Self::Vp9 => &EncoderDescriptor {
                codec_id: CodecId::Vp9,
                name: "vp9",
                long_name: "VP9 lossless 8-bit or constant-quality 8/10/12-bit (OxideAV)",
                media_type: MediaType::Video,
            },
            #[cfg(feature = "ffv1-encode")]
            Self::Ffv1 => &EncoderDescriptor {
                codec_id: CodecId::Ffv1,
                name: "ffv1",
                long_name: "FFV1 version 3 (OxideAV)",
                media_type: MediaType::Video,
            },
        }
    }
    fn open(
        &self,
        track: &TrackDescriptor,
        ctx: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        self.open_with_options(track, ctx, pass, &[])
    }
    fn open_with_options(
        &self,
        track: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
        options: &[(&str, &str)],
    ) -> Result<Box<dyn Encoder>> {
        if !matches!(
            self.descriptor().codec_id,
            CodecId::Mjpeg | CodecId::Hevc | CodecId::Vp8 | CodecId::Vp9 | CodecId::Prores
        ) && !options.is_empty()
        {
            return Err(Error::unsupported(
                "video encoder",
                "unsupported encoder settings",
            ));
        }
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("expected video parameters"))?;
        if !matches!(pass, PassMode::Single) {
            return Err(Error::unsupported("video encoder", "requires single pass"));
        }
        if v.width == 0
            || v.height == 0
            || u64::from(v.width) * u64::from(v.height) > 32 * 1024 * 1024
        {
            return Err(invalid("unsupported dimensions"));
        }
        let mut params = ox::CodecParameters::video(ox::CodecId::new(self.descriptor().name));
        params.width = Some(v.width);
        params.height = Some(v.height);
        let (make, key_interval): (MakeEncoder, Option<u32>) = match self {
            #[cfg(feature = "mjpeg-encode")]
            Self::Mjpeg => {
                if v.color.range != ColorRange::Full {
                    return Err(invalid("MJPEG encoder requires full-range samples"));
                }
                if v.bit_rate > 0 {
                    return Err(invalid("target bitrate is unsupported for MJPEG"));
                }
                params.pixel_format = Some(match v.layout {
                    PixelLayout::YUV420P => ox::PixelFormat::YuvJ420P,
                    PixelLayout::YUV422P => ox::PixelFormat::YuvJ422P,
                    PixelLayout::YUV444P => ox::PixelFormat::YuvJ444P,
                    PixelLayout::GRAY8 => ox::PixelFormat::Gray8,
                    _ => {
                        return Err(invalid(
                            "MJPEG encoder accepts eight-bit gray, 4:2:0, 4:2:2 or 4:4:4",
                        ));
                    }
                });
                let mut quality = None;
                for &(key, value) in options {
                    let q = match key {
                        "jpeg_quality" => {
                            value.parse::<u32>().ok().filter(|q| (1..=100).contains(q))
                        }
                        "q" => value
                            .parse::<u32>()
                            .ok()
                            .filter(|q| (2..=31).contains(q))
                            .map(|q| 100 - 3 * q),
                        _ => {
                            return Err(invalid(format!("unsupported MJPEG encoder option {key}")));
                        }
                    }
                    .ok_or_else(|| invalid(format!("invalid {key} setting")))?;
                    if quality.replace(q).is_some() {
                        return Err(invalid("specify only one MJPEG quality setting"));
                    }
                }
                params
                    .options
                    .insert("quality", quality.unwrap_or(85).to_string());
                (Box::new(oxideav_mjpeg::registry::make_encoder), None)
            }
            #[cfg(feature = "prores")]
            Self::Prores => {
                let config = super::prores::encode_config(track, v, options)?;
                // Supply the coded alpha plane separately from the deep color planes.
                let layout = if config.alpha_channel_type.is_some() {
                    PixelLayout {
                        alpha: AlphaMode::None,
                        ..v.layout
                    }
                } else {
                    v.layout
                };
                params.pixel_format = Some(
                    planar_pixel_format(layout)
                        .ok_or_else(|| invalid("unsupported ProRes source layout"))?,
                );
                params.bit_rate = u64::try_from(v.bit_rate).ok().filter(|&n| n > 0);
                if v.avg_frame_rate.is_valid() {
                    params.frame_rate = Some(ox::Rational::new(
                        v.avg_frame_rate.num.into(),
                        v.avg_frame_rate.den.into(),
                    ));
                }
                (
                    Box::new(move |p| {
                        let mut cfg = config.clone();
                        if let Some(top) = p.options.get("source_field_top") {
                            cfg.interlace_mode = if top == "1" { 1 } else { 2 };
                        }
                        oxideav_prores::encoder::make_encoder_with_config(p, cfg)
                    }),
                    None,
                )
            }
            #[cfg(feature = "hevc-encode")]
            Self::Hevc => {
                hevc::configure(&mut params, v, options)?;
                (Box::new(oxideav_h265::encoder::make_movie_encoder), None)
            }
            #[cfg(feature = "vp8-encode")]
            Self::Vp8 => {
                vpx::configure_vp8(&mut params, v, options)?;
                (Box::new(vpx::vp8_encoder), None)
            }
            #[cfg(feature = "vp9-encode")]
            Self::Vp9 => {
                let gop = vpx::configure_vp9(&mut params, v, options)?;
                (Box::new(oxideav_vp9::make_encoder), gop)
            }
            #[cfg(feature = "ffv1-encode")]
            Self::Ffv1 => {
                let packed = gbra_indices(v.layout).is_some();
                params.pixel_format = Some(if packed {
                    ox::PixelFormat::Gbrap10Le
                } else {
                    planar_pixel_format(v.layout).ok_or_else(|| {
                        Error::unsupported("ffv1 encoder", "unsupported pixel format")
                    })?
                });
                params.options.insert("version", "3");
                params.options.insert("ec", "true");
                params.options.insert("gop", "12");
                if packed {
                    // OxideAV carries 8-bit RGB+alpha in four 16-bit-word planes.
                    // Its configuration must explicitly signal the significant 8 bits.
                    let template = ffv1_encoder(&params).map_err(invalid)?;
                    let mut setup = oxideav_ffv1::parse_quantization_table_sets(
                        &template.output_params().extradata,
                    )
                    .map_err(invalid)?;
                    setup.record.bits_per_raw_sample = 8;
                    params.extradata = oxideav_ffv1::encode_configuration_record_with_quant_tables(
                        &setup.record,
                        &setup.quant_table_sets,
                    )
                    .map_err(invalid)?;
                }
                (Box::new(ffv1_encoder), None)
            }
        };
        let encoder = make(&params).map_err(invalid)?;
        let headers = &encoder.output_params().extradata;
        let (packing, extradata) = match self {
            #[cfg(feature = "hevc-encode")]
            Self::Hevc => {
                let config = wedeo_syntax::hevc::configuration_from_annexb(headers)?;
                let bytes = wedeo_syntax::hevc::build_hvcc(&config)?;
                (Packing::Hevc(config), bytes)
            }
            #[cfg(any(
                feature = "mjpeg-encode",
                feature = "vp8-encode",
                feature = "vp9-encode",
                feature = "prores",
                feature = "ffv1-encode"
            ))]
            _ => (Packing::Native, headers.clone()),
        };
        Ok(Box::new(Writer {
            packing,
            follow_field_order: self.descriptor().codec_id == CodecId::Prores
                && options
                    .iter()
                    .any(|(k, v)| *k == "flags" && matches!(*v, "+ildct" | "ildct"))
                && !options.iter().any(|(k, _)| *k == "field_order"),
            prores_alpha_bits: if self.descriptor().codec_id == CodecId::Prores
                && v.layout.alpha != AlphaMode::None
            {
                Some(if options.contains(&("alpha_bits", "8")) {
                    8
                } else {
                    16
                })
            } else {
                None
            },
            prores_vendor: options
                .iter()
                .find(|(k, _)| *k == "vendor")
                .and_then(|(_, v)| v.as_bytes().try_into().ok()),
            key_interval: key_interval.map(|period| (period, 0)),
            params,
            backend: Some(encoder),
            make,
            extradata,
            layout: v.layout,
            id: track.id,
            ready: None,
            drained: false,
        }))
    }
}

#[cfg(feature = "hevc-encode")]
mod hevc;

enum Packing {
    #[cfg(any(
        feature = "mjpeg-encode",
        feature = "vp8-encode",
        feature = "vp9-encode",
        feature = "prores",
        feature = "ffv1-encode"
    ))]
    Native,
    #[cfg(feature = "hevc-encode")]
    Hevc(wedeo_syntax::hevc::HevcDecoderConfig),
}

struct Writer {
    follow_field_order: bool,
    prores_alpha_bits: Option<u8>,
    prores_vendor: Option<[u8; 4]>,
    // A backend without its own configurable GOP can re-key after this many submissions.
    key_interval: Option<(u32, u32)>,
    packing: Packing,
    params: ox::CodecParameters,
    backend: Option<Box<dyn ox::Encoder>>,
    make: MakeEncoder,
    extradata: Vec<u8>,
    layout: PixelLayout,
    id: TrackId,
    ready: Option<Packet>,
    drained: bool,
}

impl Encoder for Writer {
    fn extradata(&self) -> &[u8] {
        &self.extradata
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, hint: EncodeHint) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(invalid("picture after end of stream"));
        }
        let MediaUnit::Video(frame) = unit else {
            return Err(invalid("expected video picture"));
        };
        if self.params.width != Some(frame.width)
            || self.params.height != Some(frame.height)
            || frame.layout != self.layout
        {
            return Err(invalid("picture layout or size changed"));
        }
        let unsupported_qp = match &self.packing {
            #[cfg(feature = "hevc-encode")]
            Packing::Hevc(_) => hint.target_qp.is_some(),
            #[cfg(any(
                feature = "mjpeg-encode",
                feature = "vp8-encode",
                feature = "vp9-encode",
                feature = "prores",
                feature = "ffv1-encode"
            ))]
            Packing::Native => hint.target_qp.is_some_and(|q| q != 0),
        };
        if unsupported_qp {
            return Err(Error::unsupported(
                "video encoder",
                "unsupported per-picture QP override",
            ));
        }
        let src = frame
            .planes()
            .ok_or_else(|| invalid("expected CPU picture"))?;
        if src.len() != self.layout.plane_count() {
            return Err(invalid("incorrect plane count"));
        }
        let planes = encoder_planes(frame, src, self.prores_alpha_bits)?;
        let field_changed = if self.follow_field_order {
            let top = if frame.flags.contains(FrameFlags::TOP_FIELD_FIRST) {
                "1"
            } else {
                "0"
            };
            let changed = self.params.options.get("source_field_top") != Some(top);
            if changed {
                self.params.options.insert("source_field_top", top);
            }
            changed
        } else {
            false
        };
        let restart = field_changed
            || hint.force_keyframe
            || self.backend.is_none()
            || self
                .key_interval
                .is_some_and(|(period, count)| count == period);
        if restart {
            if let Some((_, count)) = &mut self.key_interval {
                *count = 0;
            }
            self.backend = Some((self.make)(&self.params).map_err(invalid)?);
        }
        let encoder = self
            .backend
            .as_mut()
            .ok_or_else(|| invalid("missing encoder"))?;
        encoder
            .send_frame(&ox::Frame::Video(ox::VideoFrame {
                pts: (!frame.pts.is_none()).then(|| frame.pts.raw()),
                planes,
            }))
            .map_err(invalid)?;
        // This backend emits exactly one packet synchronously for every submitted frame.
        let mut packet = encoder.receive_packet().map_err(invalid)?;
        if let Some(vendor) = self.prores_vendor {
            packet
                .data
                .get_mut(12..16)
                .ok_or_else(|| invalid("short ProRes frame header"))?
                .copy_from_slice(&vendor);
        }
        let data = match &self.packing {
            #[cfg(feature = "hevc-encode")]
            Packing::Hevc(config) => hevc::movie_sample(&packet.data, config)?,
            #[cfg(any(
                feature = "mjpeg-encode",
                feature = "vp8-encode",
                feature = "vp9-encode",
                feature = "prores",
                feature = "ffv1-encode"
            ))]
            Packing::Native => Buffer::from_slice(&packet.data),
        };
        let mut out = Packet::new(data, self.id, frame.time_base);
        out.pts = frame.pts;
        out.dts = frame.pts;
        out.duration = frame.duration;
        if packet.flags.keyframe {
            out.flags.insert(PacketFlags::KEY)
        }
        if let Some((_, count)) = &mut self.key_interval {
            *count += 1;
        }
        self.ready = Some(out);
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        Ok(if let Some(p) = self.ready.take() {
            RecvStatus::Ready(p)
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.backend = None;
        self.ready = None;
        self.drained = false;
    }
}

fn gbra_indices(layout: PixelLayout) -> Option<[usize; 4]> {
    Some(match layout {
        PixelLayout::BGRA8 => [1, 0, 2, 3],
        PixelLayout::RGBA8 => [1, 2, 0, 3],
        PixelLayout::ARGB8 => [2, 3, 1, 0],
        PixelLayout::ABGR8 => [2, 1, 3, 0],
        _ => return None,
    })
}

fn encoder_planes(
    frame: &VideoFrame,
    src: &[BorderedPlane],
    coded_alpha: Option<u8>,
) -> Result<Vec<ox::VideoPlane>> {
    if let Some(indices) = gbra_indices(frame.layout) {
        let width = frame.width as usize;
        let h = frame.height as usize;
        let mut planes = indices.map(|_| ox::VideoPlane {
            stride: width * 2,
            data: Vec::with_capacity(width * h * 2),
        });
        for y in 0..h {
            let row = src[0]
                .row(y)
                .and_then(|r| r.get(..width * 4))
                .ok_or_else(|| invalid("short packed color plane"))?;
            for px in row.as_chunks::<4>().0 {
                for (plane, i) in planes.iter_mut().zip(indices) {
                    plane.data.extend_from_slice(&[px[i], 0]);
                }
            }
        }
        return Ok(planes.into());
    }
    let mut planes = Vec::with_capacity(src.len());
    for (i, plane) in src.iter().enumerate() {
        let (width, height) = frame
            .layout
            .plane_dims(frame.width, frame.height, i)
            .ok_or_else(|| invalid("missing plane geometry"))?;
        let alpha = if i == 3 { coded_alpha } else { None };
        let stride = alpha.map_or(width, |bits| frame.width as usize * usize::from(bits / 8));
        let mut data = Vec::with_capacity(stride * height);
        let bits = frame.layout.depth.bits();
        for y in 0..height {
            let row = plane
                .row(y)
                .and_then(|r| r.get(..width))
                .ok_or_else(|| invalid("short plane"))?;
            match alpha {
                Some(8) if bits > 8 => data.extend(
                    row.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| (u16::from_le_bytes(*v) >> (bits - 8)) as u8),
                ),
                Some(16) if bits == 8 => data.extend(row.iter().flat_map(|&v| [v, v])),
                Some(16) if bits < 16 => {
                    // libavcodec/proresenc_kostya.c:get_alpha_data repeats the high bits.
                    for word in row.as_chunks::<2>().0 {
                        let value = u16::from_le_bytes(*word);
                        data.extend_from_slice(
                            &((value << (16 - bits)) | (value >> (2 * bits - 16))).to_le_bytes(),
                        );
                    }
                }
                _ => data.extend_from_slice(row),
            }
        }
        planes.push(ox::VideoPlane { stride, data });
    }
    Ok(planes)
}

#[cfg(any(
    feature = "prores",
    feature = "ffv1-encode",
    feature = "hevc-encode",
    feature = "vp9-encode"
))]
fn planar_pixel_format(layout: PixelLayout) -> Option<ox::PixelFormat> {
    Some(match layout {
        PixelLayout::GRAY8 => ox::PixelFormat::Gray8,
        PixelLayout::GRAY10LE => ox::PixelFormat::Gray10Le,
        PixelLayout::GRAY12LE => ox::PixelFormat::Gray12Le,
        PixelLayout::GRAY16LE => ox::PixelFormat::Gray16Le,
        PixelLayout::GBRP => ox::PixelFormat::Gbrp8,
        PixelLayout::GBRAP10LE => ox::PixelFormat::Gbrap10Le,
        PixelLayout::GBRAP12LE => ox::PixelFormat::Gbrap12Le,
        PixelLayout::GBRAP16LE => ox::PixelFormat::Gbrap16Le,
        PixelLayout::YUV420P => ox::PixelFormat::Yuv420P,
        PixelLayout::YUV420P10LE => ox::PixelFormat::Yuv420P10Le,
        PixelLayout::YUV420P12LE => ox::PixelFormat::Yuv420P12Le,
        PixelLayout::YUV420P16LE => ox::PixelFormat::Yuv420P16Le,
        PixelLayout::YUVA420P => ox::PixelFormat::Yuva420P,
        PixelLayout::YUVA420P10LE => ox::PixelFormat::Yuva420P10Le,
        PixelLayout::YUVA420P12LE => ox::PixelFormat::Yuva420P12Le,
        PixelLayout::YUVA420P16LE => ox::PixelFormat::Yuva420P16Le,
        PixelLayout::YUV422P => ox::PixelFormat::Yuv422P,
        PixelLayout::YUV422P10LE => ox::PixelFormat::Yuv422P10Le,
        PixelLayout::YUV422P12LE => ox::PixelFormat::Yuv422P12Le,
        PixelLayout::YUV422P16LE => ox::PixelFormat::Yuv422P16Le,
        PixelLayout::YUVA422P => ox::PixelFormat::Yuva422P,
        PixelLayout::YUVA422P10LE => ox::PixelFormat::Yuva422P10Le,
        PixelLayout::YUVA422P12LE => ox::PixelFormat::Yuva422P12Le,
        PixelLayout::YUVA422P16LE => ox::PixelFormat::Yuva422P16Le,
        PixelLayout::YUV444P => ox::PixelFormat::Yuv444P,
        PixelLayout::YUV444P10LE => ox::PixelFormat::Yuv444P10Le,
        PixelLayout::YUV444P12LE => ox::PixelFormat::Yuv444P12Le,
        PixelLayout::YUV444P16LE => ox::PixelFormat::Yuv444P16Le,
        PixelLayout::YUVA444P => ox::PixelFormat::Yuva444P,
        PixelLayout::YUVA444P10LE => ox::PixelFormat::Yuva444P10Le,
        PixelLayout::YUVA444P12LE => ox::PixelFormat::Yuva444P12Le,
        PixelLayout::YUVA444P16LE => ox::PixelFormat::Yuva444P16Le,
        PixelLayout::GBRP10LE => ox::PixelFormat::Gbrp10Le,
        PixelLayout::GBRP12LE => ox::PixelFormat::Gbrp12Le,
        PixelLayout::GBRP16LE => ox::PixelFormat::Gbrp16Le,
        _ => return None,
    })
}
