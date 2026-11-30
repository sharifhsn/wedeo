//! Single-layer HEVC from hvcC-signalled MP4 and Matroska.
//! Keep native presentation timestamps in the track clock; the CLI applies container edits.
use oxideav_h265::{DecodedFrame, NalUnit, SequenceDecoder, hvcc};
use std::collections::BTreeMap;
use wedeo_core::*;

fn invalid(d: impl ToString) -> Error {
    Error::invalid_data("hevc", d.to_string())
}
fn unsupported(d: &'static str) -> Error {
    Error::unsupported("hevc", d)
}

use wedeo_syntax::hevc::Geometry;

pub(crate) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::Hevc,
            name: "hevc",
            long_name: "HEVC hvcC tracks and Annex B elementary video",
            media_type: MediaType::Video,
        }
    }
    fn open(&self, track: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        let v = track
            .params
            .video()
            .ok_or_else(|| invalid("missing video parameters"))?;
        if v.extradata.is_empty() {
            if matches!(
                v.layout.subsampling,
                Subsampling::Cs400 | Subsampling::Cs422
            ) {
                return Ok(Box::new(Pictures::new(
                    v.color,
                    track.time_base,
                    Vec::new(),
                    None,
                )?));
            }
            return Ok(Box::new(super::hevc_annexb::Pictures::new(
                v.color,
                track.time_base,
            )));
        }
        let (nal_units, length) = if v.extradata.first() == Some(&1) {
            let (record, used) = hvcc::parse_hvcc_with_len(&v.extradata).map_err(invalid)?;
            if used != v.extradata.len() {
                return Err(unsupported("layered track configuration"));
            }
            (record.nal_units, Some(record.length_size))
        } else {
            let mut config = Vec::new();
            for n in wedeo_syntax::hevc::iter_annexb_nals(&v.extradata) {
                let n = n?;
                if matches!(n.header.nal_unit_type.code(), 32..=34) {
                    config.push(hvcc::nal_unit_from_coded(n.raw).map_err(invalid)?);
                }
            }
            if config.is_empty() {
                return Err(unsupported("requires hvcC or Annex B parameter sets"));
            }
            (config, None)
        };
        let mut has_sps = false;
        for n in &nal_units {
            if n.header.nuh_layer_id != 0 {
                return Err(unsupported("layered parameter sets"));
            }
            if n.header.nal_unit_type == 33 {
                Geometry::from_sps(&n.rbsp)?;
                has_sps = true;
            }
        }
        if !has_sps {
            return Err(invalid("missing sequence parameter set"));
        }
        let config = nal_units
            .iter()
            .map(|n| {
                let mut coded = Vec::with_capacity(n.escaped.len() + 2);
                coded.extend_from_slice(&[n.header.nal_unit_type << 1, n.header.temporal_id + 1]);
                coded.extend_from_slice(&n.escaped);
                coded
            })
            .collect();
        // Some optional extensions are supported by only one of the Rust
        // decoders. Select at configuration time, before consuming any samples.
        if let Ok(decoder) =
            super::hevc_annexb::Pictures::movie(v.color, track.time_base, config, length)
        {
            return Ok(Box::new(decoder));
        }
        Ok(Box::new(Pictures::new(
            v.color,
            track.time_base,
            nal_units,
            length,
        )?))
    }
}

fn sequence(config: &[NalUnit]) -> Result<SequenceDecoder> {
    let mut decoder = SequenceDecoder::new();
    for unit in config {
        decoder.push_nal_unit(unit.clone()).map_err(invalid)?;
    }
    Ok(decoder)
}

struct Clock {
    pts: Timestamp,
    dts: Timestamp,
    duration: i64,
    key: bool,
    discard: bool,
}
struct Pictures {
    color: ColorDesc,
    config: Vec<NalUnit>,
    decoder: Option<SequenceDecoder>,
    length: Option<usize>,
    time_base: Rational,
    clocks: BTreeMap<u64, Clock>,
    reorder: Vec<(DecodedFrame, Clock)>,
    next_au: u64,
    draining: bool,
    health: StreamHealth,
}

impl Pictures {
    fn new(
        color: ColorDesc,
        time_base: Rational,
        config: Vec<NalUnit>,
        length: Option<usize>,
    ) -> Result<Self> {
        let decoder = sequence(&config)?;
        Ok(Self {
            color,
            time_base,
            config,
            length,
            decoder: Some(decoder),
            clocks: BTreeMap::new(),
            reorder: Vec::new(),
            next_au: 0,
            draining: false,
            health: StreamHealth::new(),
        })
    }

    fn submit_unit(&mut self, nal: &[u8], picture: &mut bool) -> Result<()> {
        let unit = hvcc::nal_unit_from_coded(nal).map_err(invalid)?;
        if unit.header.nuh_layer_id != 0 {
            return Err(unsupported("multiple HEVC layers"));
        }
        if unit.header.nal_unit_type == 33 {
            Geometry::from_sps(&unit.rbsp)?;
        }
        if unit.header.nal_unit_type < 32 {
            let start = unit
                .rbsp
                .first()
                .ok_or_else(|| invalid("empty coded slice"))?
                & 0x80
                != 0;
            if start && *picture {
                return Err(unsupported("multiple pictures in one sample"));
            }
            *picture |= start;
        }
        self.decoder
            .as_mut()
            .ok_or_else(|| invalid("uninitialized sequence"))?
            .push_nal_unit(unit)
            .map_err(invalid)
    }

    fn submit(&mut self, p: &Packet) -> Result<()> {
        let mut bytes = p.data.data();
        let mut picture = false;
        if let Some(length) = self.length {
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
                self.submit_unit(nal, &mut picture)?;
                bytes = tail;
            }
        } else {
            let mut units = wedeo_syntax::hevc::iter_annexb_nals(bytes).peekable();
            if units.peek().is_none() {
                return Err(invalid("empty elementary access unit"));
            }
            for unit in units {
                self.submit_unit(unit?.raw, &mut picture)?;
            }
        }
        if picture {
            if self.clocks.len() >= 64 {
                return Err(invalid("excess unmatched access units"));
            }
            self.clocks.insert(
                self.next_au,
                Clock {
                    pts: p.pts,
                    dts: p.dts,
                    duration: p.duration,
                    key: p.flags.contains(PacketFlags::KEY),
                    discard: p.flags.contains(PacketFlags::DISCARD),
                },
            );
            self.next_au += 1;
        }
        Ok(())
    }

    // au_index follows coded input order. Match packet metadata here, before
    // display reordering. A container edit can hide a reference picture, and
    // a packet PTS can repeat or decrease across otherwise valid samples.
    fn collect(&mut self) -> Result<()> {
        let decoder = self
            .decoder
            .as_mut()
            .ok_or_else(|| invalid("uninitialized sequence"))?;
        for frame in decoder.take_decoded() {
            let clock = self
                .clocks
                .remove(&frame.au_index)
                .ok_or_else(|| invalid("missing clock for decoded access unit"))?;
            self.reorder.push((frame, clock));
        }
        if decoder
            .max_num_reorder_pics()
            .is_some_and(|limit| limit > 16)
        {
            return Err(invalid("reorder depth exceeds single-layer HEVC DPB limit"));
        }
        if self.draining && !self.clocks.is_empty() {
            return Err(invalid("missing decoded access units at end of stream"));
        }
        self.reorder.sort_by_key(|(f, _)| (f.cvs_index, f.poc));
        Ok(())
    }

    fn output(&self, f: DecodedFrame, c: Clock) -> Result<MediaUnit> {
        let pic = if f.crop.is_whole(&f.picture) {
            f.picture
        } else {
            f.output_picture()
        };
        // The output picture carries its own cropped SPS geometry, including
        // delayed pictures emitted after the next configuration has arrived.
        let g = Geometry {
            width: u32::try_from(pic.width_luma()).map_err(invalid)?,
            height: u32::try_from(pic.height_luma()).map_err(invalid)?,
            layout: Geometry::pixel_layout(
                u32::from(pic.chroma_array_type()),
                pic.bit_depth_luma(),
            )?,
        };
        let wide = g.layout.depth != SampleDepth::U8;
        let bytes_per_sample = if wide { 2 } else { 1 };
        let (y, u, v) = pic.into_planes();
        let mut planes = Vec::with_capacity(3);
        for (i, samples) in [y, u, v]
            .into_iter()
            .take(g.layout.plane_count())
            .enumerate()
        {
            let (w, h) = g
                .layout
                .plane_dims(g.width, g.height, i)
                .ok_or_else(|| invalid("missing plane geometry"))?;
            if samples.len() != w * h / bytes_per_sample {
                return Err(invalid("decoder picture differs from SPS geometry"));
            }
            let mut buffer = Buffer::new(w * h);
            let dest = buffer
                .try_data_mut()
                .ok_or_else(|| invalid("shared picture plane"))?;
            if wide {
                for (dst, s) in dest.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                    *dst = s.to_le_bytes();
                }
            } else {
                for (dst, s) in dest.iter_mut().zip(samples) {
                    *dst = s as u8;
                }
            }
            planes.push(BorderedPlane::from_buffer(buffer, 0, w as isize, w, h));
        }
        let mut frame = VideoFrame::from_planes(g.width, g.height, g.layout, planes);
        frame.color = self.color;
        frame.time_base = self.time_base;
        frame.pts = c.pts;
        frame.pkt_dts = c.dts;
        frame.duration = c.duration;
        if c.key {
            frame.flags.insert(FrameFlags::KEY);
        }
        Ok(MediaUnit::Video(frame))
    }
    fn reorder_depth(&self) -> usize {
        if self.draining {
            return 0;
        }
        self.decoder
            .as_ref()
            .and_then(|s| s.max_num_reorder_pics())
            .unwrap_or(8) as usize
    }
}

impl Decoder for Pictures {
    fn send_packet(&mut self, packet: Option<&Packet>) -> Result<SendStatus> {
        if self.reorder.len() > self.reorder_depth() {
            return Ok(SendStatus::Full);
        }
        if self.decoder.is_none() {
            self.decoder = Some(sequence(&self.config)?);
        }
        if let Some(p) = packet {
            if self.draining || p.data.is_empty() {
                return Err(invalid("empty sample or packet after EOS"));
            }
            if p.time_base != self.time_base {
                return Err(unsupported("changing packet clock"));
            }
            self.submit(p)?;
            // One packet contains a complete access unit. Reconstruct its last
            // slice now, retaining reference pictures for subsequent packets.
            self.decoder
                .as_mut()
                .expect("initialized above")
                .flush()
                .map_err(invalid)?;
        } else if !self.draining {
            let decoder = self.decoder.as_mut().expect("initialized above");
            decoder.flush().map_err(invalid)?;
            decoder.release_references();
            self.draining = true;
        }
        self.collect()?;
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        let depth = self.reorder_depth();
        while self.reorder.len() > depth {
            let (f, c) = self.reorder.remove(0);
            if f.output && !c.discard {
                return self.output(f, c).map(RecvStatus::Ready);
            }
        }
        Ok(if self.draining {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.decoder = None;
        self.next_au = 0;
        self.clocks.clear();
        self.reorder.clear();
        self.draining = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
