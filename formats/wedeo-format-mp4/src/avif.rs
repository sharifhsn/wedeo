//! Still-image AVIF muxer. Keep the coded item until EOS so pipes require no backpatch.
use crate::atoms::{full_box, mp4_box, write_clap, write_colr, write_pasp};
use wedeo_core::*;
use wedeo_syntax::av1::{self, Av1SequenceHeader, ObuType};

fn bad(detail: &'static str) -> Error {
    Error::invalid_data("avif", detail)
}
pub(super) struct Factory;
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "avif",
            long_name: "AV1 still image",
            extensions: &["avif"],
            mime_types: &["image/avif"],
            default_video: CodecId::Av1,
            default_audio: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer {
            sink,
            track: None,
            picture: None,
        }))
    }
}

struct Picture {
    bytes: Vec<u8>,
    config: Vec<u8>,
    sequence: Av1SequenceHeader,
}
impl Picture {
    fn parse(packet: &Packet, video: &VideoStreamParams) -> Result<Self> {
        if packet.len() > 256 * 1024 * 1024 {
            return Err(bad("coded image exceeds 256 MiB"));
        }
        let data = packet.data.data();
        let mut bytes = Vec::with_capacity(data.len());
        let record = if video.extradata.first() == Some(&0x81) {
            Some(av1::parse_av1c(&video.extradata)?)
        } else {
            None
        };
        let config_obus = record
            .as_ref()
            .map_or(video.extradata.as_slice(), |c| c.config_obus.as_slice());
        let mut sequence = av1::packet_sequence(config_obus);
        let mut in_band = false;
        let mut frame = false;
        for obu in av1::iter_obus(data) {
            let obu = obu?;
            match obu.header.obu_type {
                ObuType::TemporalDelimiter | ObuType::Padding => continue,
                ObuType::SequenceHeader => {
                    if in_band || frame {
                        return Err(bad("more than one sequence header"));
                    }
                    in_band = true;
                    sequence = Some(av1::parse_sequence_header(obu.payload)?);
                }
                ObuType::Frame | ObuType::FrameHeader => {
                    let s = sequence
                        .as_ref()
                        .ok_or_else(|| bad("image lacks a sequence header"))?;
                    if frame
                        || !av1::is_av1_frame_keyframe(obu.payload, s.reduced_still_picture_header)
                    {
                        return Err(bad(
                            "still image requires one independently decodable picture",
                        ));
                    }
                    frame = true;
                }
                _ => {}
            }
            bytes.extend_from_slice(&data[obu.raw_range]);
        }
        if !frame {
            return Err(bad("missing coded picture"));
        }
        if !in_band {
            // Keep independently decodable coded items for readers which do not
            // prepend configuration OBUs. Only the framing changes.
            let mut standalone = Vec::with_capacity(config_obus.len() + bytes.len());
            standalone.extend_from_slice(config_obus);
            standalone.extend(bytes);
            bytes = standalone;
        }
        let config = av1::av1c_from_obus(&bytes, false)?;
        Ok(Self {
            bytes,
            config,
            sequence: sequence.ok_or_else(|| bad("missing sequence header"))?,
        })
    }
}

// HEIF stores a counter-clockwise rotation followed by a horizontal/vertical mirror.
fn orientation(matrix: [i32; 9]) -> Result<Vec<(&'static [u8; 4], Vec<u8>)>> {
    for (angle, (c, s)) in [(1, 0), (0, 1), (-1, 0), (0, -1)].into_iter().enumerate() {
        for flip in [false, true] {
            let x = if flip { -65536 } else { 65536 };
            if matrix == [c * x, -s * 65536, 0, s * x, c * 65536, 0, 0, 0, 1 << 30] {
                let mut out = Vec::new();
                if angle != 0 {
                    out.push((b"irot", vec![angle as u8]));
                }
                if flip {
                    out.push((b"imir", vec![1]));
                }
                return Ok(out);
            }
        }
    }
    Err(Error::unsupported("avif", "non-orthogonal image matrix"))
}

fn metadata(v: &VideoStreamParams, pic: &Picture, offset: u32) -> Result<Vec<u8>> {
    let mut handler = vec![0; 4];
    handler.extend_from_slice(b"pict");
    handler.extend_from_slice(&[0; 12]);
    handler.extend_from_slice(b"PictureHandler\0");
    let mut meta = full_box(b"hdlr", 0, 0, &handler);
    meta.extend(full_box(b"pitm", 0, 0, &1u16.to_be_bytes()));
    let mut loc = vec![0x44, 0, 0, 1, 0, 1, 0, 0, 0, 1];
    loc.extend(offset.to_be_bytes());
    loc.extend((pic.bytes.len() as u32).to_be_bytes());
    meta.extend(full_box(b"iloc", 0, 0, &loc));
    let mut info = 1u16.to_be_bytes().to_vec();
    info.extend(full_box(b"infe", 2, 0, b"\x00\x01\x00\x00av01Color\x00"));
    meta.extend(full_box(b"iinf", 0, 0, &info));
    let mut dims = v.width.to_be_bytes().to_vec();
    dims.extend(v.height.to_be_bytes());
    let s = &pic.sequence;
    let channels = if s.monochrome { 1 } else { 3 };
    let mut precision = vec![channels];
    precision.resize(usize::from(channels) + 1, s.bit_depth);
    let mut props = vec![
        full_box(b"ispe", 0, 0, &dims),
        full_box(b"pixi", 0, 0, &precision),
        mp4_box(b"av1C", &pic.config),
        write_colr(if v.color == ColorDesc::UNSPECIFIED {
            s.color
        } else {
            v.color
        }),
    ];
    if v.crop != CropRect::ZERO {
        props.push(write_clap(v.width, v.height, v.crop));
    }
    if v.sar.is_valid() && v.sar.num != v.sar.den {
        props.push(write_pasp(v.sar));
    }
    if let Some(m) = v.display_matrix {
        for (tag, data) in orientation(m)? {
            props.push(mp4_box(tag, &data));
        }
    }
    let mut assoc = vec![0, 0, 0, 1, 0, 1, props.len() as u8];
    assoc.extend((1..=props.len() as u8).map(|i| if i == 3 { i | 0x80 } else { i }));
    let mut group = mp4_box(b"ipco", &props.concat());
    group.extend(full_box(b"ipma", 0, 0, &assoc));
    meta.extend(mp4_box(b"iprp", &group));
    Ok(full_box(b"meta", 0, 0, &meta))
}

struct Writer {
    sink: Box<dyn ByteSink>,
    track: Option<(TrackId, VideoStreamParams)>,
    picture: Option<Picture>,
}
impl Muxer for Writer {
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        let [t] = header.tracks.as_slice() else {
            return Err(bad("still AVIF requires one color track"));
        };
        let v = t
            .params
            .video()
            .filter(|_| t.codec_id == CodecId::Av1)
            .ok_or_else(|| bad("requires AV1 video"))?;
        self.track = Some((t.id, v.clone()));
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.picture.is_some() {
            return Err(Error::unsupported(
                "avif",
                "multiple pictures require an animated AVIF writer",
            ));
        }
        let (id, video) = self
            .track
            .as_ref()
            .ok_or_else(|| bad("missing output header"))?;
        if *id != p.track_id {
            return Err(bad("unexpected image track"));
        }
        self.picture = Some(Picture::parse(p, video)?);
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        let (_, v) = self.track.take().ok_or_else(|| bad("missing header"))?;
        let pic = self.picture.take().ok_or_else(|| bad("missing image"))?;
        let mut brands = b"avif\0\0\0\0avifmif1miaf".to_vec();
        if pic.sequence.bit_depth <= 10 {
            if pic.sequence.monochrome
                || (!pic.sequence.subsampling_x && !pic.sequence.subsampling_y)
            {
                brands.extend(b"MA1A");
            } else {
                brands.extend(b"MA1B");
            }
        }
        let ftyp = mp4_box(b"ftyp", &brands);
        let start = ftyp.len() + metadata(&v, &pic, 0)?.len() + 8;
        let meta = metadata(&v, &pic, start as u32)?;
        for b in [
            &ftyp[..],
            &meta,
            &(pic.bytes.len() as u32 + 8).to_be_bytes(),
            b"mdat",
            &pic.bytes,
        ] {
            self.sink.write_all(b).map_err(|e| Error::io("avif", &e))?;
        }
        self.sink.flush().map_err(|e| Error::io("avif", &e))
    }
}
