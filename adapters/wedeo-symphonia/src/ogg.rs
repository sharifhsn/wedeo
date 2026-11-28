//! Ogg audio muxing. The ogg crate owns lacing, continuation pages and CRCs.
use ::ogg::writing::{
    PacketWriteEndInfo::{EndPage, EndStream, NormalPacket},
    PacketWriter,
};
use std::{collections::BTreeMap, hash::BuildHasher};
use wedeo_core::*;
use wedeo_syntax::vorbis::{Headers, PacketClock};
pub(crate) enum Factory {
    Ogg,
    Oga,
    Opus,
}
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        match self {
            Self::Ogg => &MuxerDescriptor {
                name: "ogg",
                long_name: "Ogg audio",
                extensions: &["ogg"],
                mime_types: &["audio/ogg"],
                default_audio: CodecId::Vorbis,
                default_video: CodecId::None,
            },
            Self::Oga => &MuxerDescriptor {
                name: "oga",
                long_name: "Ogg audio",
                extensions: &["oga"],
                mime_types: &["audio/ogg"],
                default_audio: CodecId::Flac,
                default_video: CodecId::None,
            },
            Self::Opus => &MuxerDescriptor {
                name: "opus",
                long_name: "Ogg Opus",
                extensions: &["opus"],
                mime_types: &["audio/ogg"],
                default_audio: CodecId::Opus,
                default_video: CodecId::None,
            },
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(writer(
            sink,
            matches!(self, Self::Opus),
            Vec::new(),
            AvoidNegativeTs::Auto,
        ))
    }
}

/// Write limited Vorbis encoder packets using Ogg's packet-end granules and normal audio page packing.
pub fn frame_limited_vorbis_muxer(
    sink: Box<dyn ByteSink>,
    tracks: Vec<TrackId>,
    timestamp_mode: AvoidNegativeTs,
) -> Box<dyn Muxer> {
    writer(sink, false, tracks, timestamp_mode)
}

fn writer(
    sink: Box<dyn ByteSink>,
    opus_only: bool,
    limited_vorbis: Vec<TrackId>,
    timestamp_mode: AvoidNegativeTs,
) -> Box<dyn Muxer> {
    Box::new(Writer {
        out: Some(PacketWriter::new(sink)),
        serial_base: std::collections::hash_map::RandomState::new().hash_one("wedeo ogg serial")
            as u32,
        link_origin: 0,
        tracks: BTreeMap::new(),
        opus_only,
        limited_vorbis,
        timestamp_mode,
        origin: None,
    })
}

enum Clock {
    Flac(super::ogg_flac::Stream),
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
    page_segments: usize,
    page_bytes: usize,
    shift: i64,
    pending: Option<(Vec<u8>, u64, Option<bool>)>,
}
struct Writer {
    out: Option<PacketWriter<'static, Box<dyn ByteSink>>>,
    serial_base: u32,
    link_origin: i64,
    tracks: BTreeMap<u32, Track>,
    opus_only: bool,
    limited_vorbis: Vec<TrackId>,
    timestamp_mode: AvoidNegativeTs,
    origin: Option<(i64, Rational)>,
}
fn io(e: std::io::Error) -> Error {
    Error::io("ogg", &e)
}
fn metadata(global: &Metadata, t: &TrackDescriptor) -> Metadata {
    let mut m = global.clone();
    for (k, v) in t.metadata.iter() {
        m.set(k, v);
    }
    if let Some(lang) = &t.language {
        m.set("language", lang);
    }
    m
}

fn tags(opus: bool, global: &Metadata, t: &TrackDescriptor) -> Result<Vec<u8>> {
    let m = metadata(global, t);
    let mut out = if opus {
        b"OpusTags".to_vec()
    } else {
        b"\x03vorbis".to_vec()
    };
    out.extend(wedeo_syntax::flac::comment(m.iter())?);
    if !opus {
        out.push(1);
    }
    Ok(out)
}
impl Muxer for Writer {
    fn needs_dts_order(&self) -> bool {
        matches!(
            self.timestamp_mode,
            AvoidNegativeTs::MakeZero | AvoidNegativeTs::MakeNonNegative
        )
    }
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        if h.tracks.is_empty() || !self.tracks.is_empty() {
            return Err(Error::invalid_argument("ogg", "expected audio tracks"));
        }
        let base = self.serial_base;
        self.serial_base = base.wrapping_add(h.tracks.len() as u32);
        let out = self.out.as_mut().unwrap();
        let mut headers = Vec::new();
        let mut art = super::ogg_flac::unassigned_art(h)?;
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
                CodecId::Flac if !self.opus_only => {
                    let (first, rest, rate) =
                        super::ogg_flac::headers(a, metadata(&h.metadata, t), &art)?;
                    art.clear();
                    let state = super::ogg_flac::Stream::new(&a.extradata, rest.len() as u16)?;
                    (Clock::Flac(state), rate, first, rest)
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
                        "expected FLAC, Opus or Vorbis with codec headers",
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
                        page_segments: 0,
                        page_bytes: 0,
                        shift: t.single_media_edit().map_or(0, |(delay, e)| {
                            rescale_q(
                                delay.saturating_sub(e.media_time.raw()),
                                t.time_base,
                                Rational::new(1, rate as i32),
                            )
                        }),
                        pending: None,
                    },
                )
                .is_some()
            {
                return Err(Error::invalid_argument("ogg", "duplicate track id"));
            }
            headers.push((t.id, serial, first, rest));
        }
        // All BOS pages precede all remaining headers in a multiplexed file.
        for (id, serial, first, _) in &mut headers {
            if let Clock::Flac(state) = &mut self.tracks.get_mut(&id.0).unwrap().clock {
                if out.inner_mut().is_seekable() {
                    state.bos = Some(
                        out.inner_mut()
                            .seek(std::io::SeekFrom::Current(0))
                            .map_err(io)?,
                    );
                }
                first[17..].copy_from_slice(&state.info.provisional());
            }
            out.write_packet(std::mem::take(first), *serial, EndPage, 0)
                .map_err(io)?;
        }
        for (_, serial, _, rest) in headers {
            let n = rest.len();
            for (i, data) in rest.into_iter().enumerate() {
                out.write_packet(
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
    fn write_empty_ogg_link(&mut self, link: &EmptyOggLink) -> Result<()> {
        self.replace_link(&link.header, link.track_id, link.origin)?;
        // This complete link has no subsequent payload to trigger an EOS write.
        self.finish_link()
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if let Some((header, origin)) = p.side_data.iter().find_map(|s| match s {
            SideData::OggLink { header, origin } => Some((header, *origin)),
            _ => None,
        }) {
            self.replace_link(header, p.track_id, origin)?;
        }
        let out = self.out.as_mut().unwrap();
        let t = self
            .tracks
            .get_mut(&p.track_id.0)
            .ok_or_else(|| Error::invalid_argument("ogg", "unknown track"))?;
        if let Clock::Flac(state) = &t.clock
            && !state.present(p)?
        {
            return Ok(());
        }
        if let Some((data, g, boundary)) = t.pending.take() {
            let full = t.page_segments + data.len() / 255 + 1;
            t.page_segments = full % 255;
            t.page_bytes = if full < 255 {
                t.page_bytes + data.len()
            } else if t.page_segments > 0 {
                (t.page_segments - 1) * 255 + data.len() % 255
            } else {
                0
            };
            // oggenc flushes a partially filled page before a packet that
            // would not fit. Truly large packets still use continued pages.
            let close = boundary.unwrap_or_else(|| {
                g as i64 - t.page_start >= i64::from(t.tb.den)
                    || (matches!(t.clock, Clock::Flac(_))
                        && t.page_bytes > 0
                        && p.len() > 65025 - t.page_bytes)
            });
            out.write_packet(
                data,
                t.serial,
                if close { EndPage } else { NormalPacket },
                g,
            )
            .map_err(io)?;
            if close || t.page_segments == 0 {
                t.page_segments = 0;
                t.page_bytes = 0;
                t.page_start = g as i64;
            }
        }
        let data = p.data.data();
        if self.origin.is_none()
            && matches!(
                self.timestamp_mode,
                AvoidNegativeTs::MakeZero | AvoidNegativeTs::MakeNonNegative
            )
            && let Some(dts) = p.dts.get().or(p.pts.get())
        {
            self.origin = Some((self.timestamp_mode.explicit_origin(dts), p.time_base));
        }
        let offset = self.origin.map_or(0, |(ts, tb)| {
            rescale_q_rnd(ts, tb, t.tb, Rounding::Down, false)
        });
        let pts = p
            .pts
            .rescale(p.time_base, t.tb, Rounding::NearInf)
            .get()
            .map(|v| v.saturating_sub(self.link_origin).saturating_sub(offset));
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
            Clock::Flac(state) => {
                let samples = i64::from(state.info.observe(p)?);
                let start = pts.map_or(t.next, |n| n.saturating_add(t.shift));
                if t.first {
                    t.page_start = start;
                }
                let span = if p.duration > 0 {
                    rescale_q(p.duration, p.time_base, t.tb)
                } else {
                    samples
                };
                t.next = start
                    .checked_add(span)
                    .ok_or_else(|| Error::invalid_data("ogg/flac", "sample clock overflow"))?;
                t.next
            }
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
                if self.limited_vorbis.contains(&p.track_id)
                    && let Some(start) = pts
                {
                    if t.first {
                        t.page_start = start;
                    }
                    start.saturating_add(rescale_q(p.duration, p.time_base, t.tb))
                } else {
                    if t.first {
                        t.next = 0;
                    } else {
                        t.next = t.next.saturating_add(n);
                    }
                    t.next.saturating_sub(skip_end)
                }
            }
        };
        let page = p.side_data.iter().find_map(|s| match s {
            SideData::OggPage { end_granule } => Some(*end_granule),
            _ => None,
        });
        let boundary = page.map(|g| g.is_some()).or_else(|| {
            (t.first
                && matches!(t.clock, Clock::Vorbis(_))
                && !self.limited_vorbis.contains(&p.track_id))
            .then_some(true)
        });
        t.first = false;
        t.pending = Some((
            data.to_vec(),
            page.flatten().unwrap_or_else(|| {
                if self.limited_vorbis.contains(&p.track_id) {
                    end as u64
                } else {
                    end.max(0) as u64
                }
            }),
            boundary,
        ));
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.finish_link()
    }
}
impl Writer {
    fn replace_link(&mut self, header: &ContainerHeader, id: TrackId, origin: i64) -> Result<()> {
        if self.tracks.len() > 1 {
            return Err(Error::unsupported(
                "ogg",
                "a chained packet copy requires a single output track",
            ));
        }
        let mut next = header.clone();
        let [track] = next.tracks.as_mut_slice() else {
            return Err(Error::invalid_data(
                "ogg",
                "expected one logical track in replacement link",
            ));
        };
        track.id = id;
        self.finish_link()?;
        // A finished ogg::PacketWriter retains per-serial page buffers.
        // Reuse only its byte sink so streaming memory is bounded per link.
        let previous = self.out.take().unwrap();
        self.out = Some(PacketWriter::new(previous.into_inner()));
        self.write_header(&next)?;
        self.link_origin = origin;
        Ok(())
    }
    fn finish_link(&mut self) -> Result<()> {
        let out = self.out.as_mut().unwrap();
        use symphonia::core::{checksum::Crc32, io::Monitor};
        // oggenc writes the outstanding EOS pages in granule-time order.
        // Track order breaks ties, including headers-only streams at time zero.
        let mut ending: Vec<_> = self.tracks.values_mut().collect();
        if ending.len() > 1
            && ending
                .iter()
                .all(|t| t.pending.as_ref().is_none_or(|(_, g, _)| *g != u64::MAX))
        {
            ending.sort_by_key(|t| {
                t.pending
                    .as_ref()
                    .map_or(0, |(_, g, _)| rescale_q(*g as i64, t.tb, TIME_BASE_Q))
            });
        }
        for t in ending {
            if let Some((data, g, _)) = t.pending.take() {
                out.write_packet(data, t.serial, EndStream, g).map_err(io)?;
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
                out.inner_mut().write_all(&page).map_err(io)?;
            }
        }
        for t in self.tracks.values() {
            if let Clock::Flac(state) = &t.clock
                && let Some(pos) = state.bos
            {
                let dst = out.inner_mut();
                let end = dst.seek(std::io::SeekFrom::Current(0)).map_err(io)?;
                dst.seek(std::io::SeekFrom::Start(pos)).map_err(io)?;
                // A fresh logical writer rebuilds the fixed-size BOS page
                // including its CRC, without changing any other page.
                PacketWriter::new(&mut *dst)
                    .write_packet(
                        super::ogg_flac::ident(&state.info.final_info(), state.header_count),
                        t.serial,
                        EndPage,
                        0,
                    )
                    .map_err(io)?;
                dst.seek(std::io::SeekFrom::Start(end)).map_err(io)?;
            }
        }
        self.tracks.clear();
        out.inner_mut().flush().map_err(io)
    }
}
