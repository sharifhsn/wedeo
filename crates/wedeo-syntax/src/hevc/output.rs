//! MPEG-4 HEVC samples to Annex B. The dependency order matches FFmpeg's
//! hevc_mp4toannexb filter, including in-band parameter sets and prefix SEI.
use super::parse_hvcc;
use std::collections::BTreeSet;
use wedeo_core::*;

const START: &[u8] = &[0, 0, 0, 1];
fn bad(msg: &'static str) -> Error {
    Error::invalid_data("hevc/annexb", msg)
}

fn units(mut data: &[u8], width: usize) -> impl Iterator<Item = Result<&[u8]>> {
    std::iter::from_fn(move || {
        if data.is_empty() {
            return None;
        }
        let parsed = data.split_at_checked(width).and_then(|(prefix, rest)| {
            let size = prefix.iter().fold(0usize, |n, &b| n << 8 | usize::from(b));
            rest.split_at_checked(size)
                .filter(|(unit, _)| unit.len() >= 2)
        });
        Some(match parsed {
            Some((unit, tail)) => {
                data = tail;
                Ok(unit)
            }
            None => {
                data = &[];
                Err(bad("invalid length-prefixed HEVC packet"))
            }
        })
    })
}

pub struct AnnexBOutput {
    width: usize,
    // VPS, SPS, PPS, prefix SEI, suffix SEI in dependency order.
    sets: [Vec<Vec<u8>>; 5],
}
impl AnnexBOutput {
    pub fn new(data: &[u8]) -> Result<Self> {
        let cfg = parse_hvcc(data)?;
        let mut sets: [Vec<Vec<u8>>; 5] = Default::default();
        let mut count = 0;
        for a in cfg.arrays {
            let kind = a.nal_unit_type.code();
            let index = match kind {
                32..=34 => kind - 32,
                39..=40 => kind - 36,
                _ => return Err(bad("unsupported hvcC array type")),
            };
            count += a.nalus.len();
            if count > 2048
                || a.nalus
                    .iter()
                    .any(|n| n.len() < 2 || (n[0] >> 1) & 63 != kind)
            {
                return Err(bad("invalid hvcC parameter sets"));
            }
            sets[usize::from(index)].extend(a.nalus);
        }
        Ok(Self {
            width: usize::from(cfg.nal_length_size),
            sets,
        })
    }

    pub fn packet(&self, data: &[u8]) -> Result<Vec<u8>> {
        let mut irap = false;
        let mut order = 32;
        let mut checked = 0;
        let mut matched = BTreeSet::new();
        for unit in units(data, self.width) {
            let n = unit?;
            let kind = (n[0] >> 1) & 63;
            if !irap {
                if kind == 39 {
                    order = 34;
                }
                if (32..=34).contains(&kind) && kind >= order {
                    order = kind;
                    if checked < 128 {
                        matched.insert(n);
                        checked += 1;
                    }
                }
                irap = (16..=23).contains(&kind);
            }
        }

        let mut out = Vec::with_capacity(data.len());
        let mut emitted = 0;
        let pending_sps = self.sets[1].iter().any(|p| !matched.contains(p.as_slice()));
        let mut seen_sps = false;
        for unit in units(data, self.width) {
            let n = unit?;
            let kind = (n[0] >> 1) & 63;
            if irap {
                let end = match kind {
                    32 => 1,
                    33 => 2,
                    34 => 3,
                    39 if seen_sps || (emitted <= 1 && pending_sps) => 3,
                    39 => 2,
                    40 => 5,
                    0..=31 => 4,
                    _ => 0,
                };
                while emitted < end {
                    for p in &self.sets[emitted] {
                        if emitted >= 3 || !matched.contains(p.as_slice()) {
                            out.extend_from_slice(START);
                            out.extend_from_slice(p);
                            seen_sps |= emitted == 1;
                        }
                    }
                    emitted += 1;
                }
            }
            out.extend_from_slice(START);
            out.extend_from_slice(n);
            seen_sps |= kind == 33;
        }
        if irap && emitted < 5 {
            for p in &self.sets[4] {
                out.extend_from_slice(START);
                out.extend_from_slice(p);
            }
        }
        Ok(out)
    }
}

pub struct Factory;
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "hevc",
            long_name: "Raw HEVC/H.265 Annex B elementary stream",
            extensions: &["hevc", "h265", "265"],
            mime_types: &["video/hevc"],
            default_video: CodecId::Hevc,
            default_audio: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer {
            sink,
            track: None,
            converter: None,
        }))
    }
}
struct Writer {
    sink: Box<dyn ByteSink>,
    track: Option<TrackId>,
    converter: Option<AnnexBOutput>,
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(bad("requires exactly one video track"));
        };
        let v = t
            .params
            .video()
            .filter(|_| t.codec_id == CodecId::Hevc)
            .ok_or_else(|| bad("requires an HEVC track"))?;
        if v.extradata.first() == Some(&1) {
            self.converter = Some(AnnexBOutput::new(&v.extradata)?);
        }
        self.track = Some(t.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.track != Some(p.track_id) {
            return Err(bad("unexpected output track"));
        }
        for s in &p.side_data {
            if let SideData::NewExtradata(b) = s
                && b.data().first() == Some(&1)
            {
                self.converter = Some(AnnexBOutput::new(b.data())?);
            }
        }
        let converted;
        let data = if let Some(c) = &self.converter {
            converted = c.packet(p.data.data())?;
            &converted
        } else {
            p.data.data()
        };
        self.sink
            .write_all(data)
            .map_err(|e| Error::io("hevc output", &e))
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(|e| Error::io("hevc output", &e))
    }
}
