//! Ogg audio muxing. The ogg crate owns lacing, continuation pages and CRCs.
use ::ogg::writing::{
    PacketWriteEndInfo::{EndPage, EndStream, NormalPacket},
    PacketWriter,
};
use std::{collections::BTreeMap, hash::BuildHasher};
use wedeo_core::*;
use wedeo_syntax::vorbis::{Headers, PacketClock};
pub(crate) struct Factory(pub bool);
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        if self.0 {
            &MuxerDescriptor {
                name: "opus",
                long_name: "Ogg Opus",
                extensions: &["opus"],
                mime_types: &["audio/ogg"],
                default_audio: CodecId::Opus,
                default_video: CodecId::None,
            }
        } else {
            &MuxerDescriptor {
                name: "ogg",
                long_name: "Ogg audio",
                extensions: &["ogg", "oga"],
                mime_types: &["audio/ogg"],
                default_audio: CodecId::Vorbis,
                default_video: CodecId::None,
            }
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Writer {
            out: PacketWriter::new(sink),
            tracks: BTreeMap::new(),
            opus_only: self.0,
        }))
    }
}
enum Clock {
    Opus(i64),
    Vorbis(PacketClock),
}
struct Track {
    clock: Clock,
    input_rate: u32,
    header_pages: u32,
    tb: Rational,
    serial: u32,
    next: i64,
    first: bool,
    page_start: i64,
    pending: Option<(Vec<u8>, u64, Option<bool>)>,
}
struct Writer {
    out: PacketWriter<'static, Box<dyn ByteSink>>,
    tracks: BTreeMap<u32, Track>,
    opus_only: bool,
}
fn io(e: std::io::Error) -> Error {
    Error::io("ogg", &e)
}
fn tags(opus: bool, global: &Metadata, t: &TrackDescriptor) -> Result<Vec<u8>> {
    let mut m = global.clone();
    for (k, v) in t.metadata.iter() {
        m.set(k, v);
    }
    if let Some(lang) = &t.language {
        m.set("language", lang);
    }
    let mut out = if opus {
        b"OpusTags".to_vec()
    } else {
        b"\x03vorbis".to_vec()
    };
    out.extend(5u32.to_le_bytes());
    out.extend(b"Wedeo");
    out.extend((m.iter().count() as u32).to_le_bytes());
    for (k, v) in m.iter() {
        let s = format!("{k}={v}");
        let len =
            u32::try_from(s.len()).map_err(|_| Error::invalid_data("ogg", "comment too long"))?;
        out.extend(len.to_le_bytes());
        out.extend(s.as_bytes());
    }
    if !opus {
        out.push(1);
    }
    Ok(out)
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        if h.tracks.is_empty() || !self.tracks.is_empty() {
            return Err(Error::invalid_argument("ogg", "expected audio tracks"));
        }
        let base =
            std::collections::hash_map::RandomState::new().hash_one("wedeo ogg serial") as u32;
        let mut headers = Vec::new();
        for (i, t) in h.tracks.iter().enumerate() {
            let a = t
                .params
                .audio()
                .ok_or_else(|| Error::unsupported("ogg", "expected audio"))?;
            let (clock, rate, first, rest) = match t.codec_id {
                CodecId::Opus
                    if a.extradata.len() >= 19 && a.extradata.starts_with(b"OpusHead") =>
                {
                    (
                        Clock::Opus(i64::from(u16::from_le_bytes([
                            a.extradata[10],
                            a.extradata[11],
                        ]))),
                        48000,
                        a.extradata.clone(),
                        vec![tags(true, &h.metadata, t)?],
                    )
                }
                CodecId::Vorbis if !self.opus_only => {
                    let v = Headers::parse(&a.extradata)?;
                    let rate = u32::from_le_bytes(v.ident[12..16].try_into().unwrap());
                    (
                        Clock::Vorbis(PacketClock::new(&v)?),
                        rate,
                        v.ident.to_vec(),
                        vec![tags(false, &h.metadata, t)?, v.setup.to_vec()],
                    )
                }
                _ => {
                    return Err(Error::unsupported(
                        "ogg",
                        "expected Opus or Vorbis with codec headers",
                    ));
                }
            };
            if rate == 0 || rate > i32::MAX as u32 {
                return Err(Error::invalid_data("ogg", "invalid sample rate"));
            }
            let serial = base.wrapping_add(i as u32);
            if self
                .tracks
                .insert(
                    t.id.0,
                    Track {
                        clock,
                        input_rate: a.sample_rate,
                        header_pages: 1 + rest
                            .iter()
                            .map(|v| v.len() / 255 + 1)
                            .sum::<usize>()
                            .div_ceil(255) as u32,
                        tb: Rational::new(1, rate as i32),
                        serial,
                        next: 0,
                        first: true,
                        page_start: 0,
                        pending: None,
                    },
                )
                .is_some()
            {
                return Err(Error::invalid_argument("ogg", "duplicate track id"));
            }
            headers.push((serial, first, rest));
        }
        // All BOS pages precede all remaining headers in a multiplexed file.
        for (serial, first, _) in &mut headers {
            self.out
                .write_packet(std::mem::take(first), *serial, EndPage, 0)
                .map_err(io)?;
        }
        for (serial, _, rest) in headers {
            let n = rest.len();
            for (i, data) in rest.into_iter().enumerate() {
                self.out
                    .write_packet(
                        data,
                        serial,
                        if i + 1 == n { EndPage } else { NormalPacket },
                        0,
                    )
                    .map_err(io)?;
            }
        }
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let t = self
            .tracks
            .get_mut(&p.track_id.0)
            .ok_or_else(|| Error::invalid_argument("ogg", "unknown track"))?;
        if let Some((data, g, boundary)) = t.pending.take() {
            let close = boundary.unwrap_or_else(|| g as i64 - t.page_start >= i64::from(t.tb.den));
            self.out
                .write_packet(
                    data,
                    t.serial,
                    if close { EndPage } else { NormalPacket },
                    g,
                )
                .map_err(io)?;
            if close {
                t.page_start = g as i64;
            }
        }
        let data = p.data.data();
        let pts = p.pts.rescale(p.time_base, t.tb, Rounding::NearInf).get();
        let skip_end = p
            .side_data
            .iter()
            .filter_map(|s| match s {
                SideData::SampleTrim { skip_end, .. } => Some(i64::from(*skip_end)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let end = match &mut t.clock {
            Clock::Opus(pre) => {
                let n = opus1::packet::nb_samples(data, opus1::SampleRate::Hz48000)
                    .map_err(|e| Error::invalid_data("ogg/opus", e.to_string()))?
                    as i64;
                if t.first {
                    let start = pts.unwrap_or(-*pre).saturating_add(*pre);
                    t.next = if start.unsigned_abs()
                        <= rescale_q(1, p.time_base, t.tb).unsigned_abs() / 2
                    {
                        0
                    } else {
                        start
                    };
                    t.page_start = t.next.saturating_sub(*pre);
                }
                t.next = t.next.saturating_add(n);
                t.next.saturating_sub(rescale_q(
                    skip_end,
                    Rational::new(1, t.input_rate.max(1) as i32),
                    t.tb,
                ))
            }
            Clock::Vorbis(clock) => {
                let n = clock.duration(data)?;
                if t.first {
                    t.next = 0;
                } else {
                    t.next = t.next.saturating_add(n);
                }
                t.next.saturating_sub(skip_end)
            }
        };
        let page = p.side_data.iter().find_map(|s| match s {
            SideData::OggPage { end_granule } => Some(*end_granule),
            _ => None,
        });
        let boundary = page
            .map(|g| g.is_some())
            .or_else(|| (t.first && matches!(t.clock, Clock::Vorbis(_))).then_some(true));
        t.first = false;
        t.pending = Some((
            data.to_vec(),
            page.flatten().unwrap_or(end.max(0) as u64),
            boundary,
        ));
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        use symphonia::core::{checksum::Crc32, io::Monitor};
        for t in self.tracks.values_mut() {
            if let Some((data, g, _)) = t.pending.take() {
                self.out
                    .write_packet(data, t.serial, EndStream, g)
                    .map_err(io)?;
            } else {
                // Close a headers-only logical stream with zero laces. An
                // empty packet would instead pretend to be a codec access unit.
                let mut page = [0u8; 27];
                page[..4].copy_from_slice(b"OggS");
                page[5] = 4;
                page[14..18].copy_from_slice(&t.serial.to_le_bytes());
                page[18..22].copy_from_slice(&t.header_pages.to_le_bytes());
                let mut crc = Crc32::new(0);
                crc.process_buf_bytes(&page);
                page[22..26].copy_from_slice(&crc.crc().to_le_bytes());
                self.out.inner_mut().write_all(&page).map_err(io)?;
            }
        }
        self.out.inner_mut().flush().map_err(io)
    }
}
