//! Reassemble PES and assign its timestamps to the access units that start in it.
use crate::framing::{Framer, Unit};
use crate::{CLOCK, bad, psi::Stream};
use mpeg2ts_reader::pes::{PesContents, PesError, PesHeader, PesParsedContents, PtsDts};
use std::collections::VecDeque;
use wedeo_core::*;

const WRAP: i64 = 1 << 33;

struct Anchor {
    offset: u64,
    position: u64,
    stream_id: Option<u8>,
    pts: Option<i64>,
    dts: Option<i64>,
}
pub(crate) struct PesStream {
    pub batches_seen: u8,
    video_duration: i64,
    program: bool,
    has_b: bool,
    ac3_preroll: Option<bool>,
    pub stream: Stream,
    framer: Framer,
    seek_clock: Option<i64>,
    output_from: Option<u64>,
    pes: Vec<u8>,
    pes_pos: Option<u64>,
    es: Vec<u8>,
    offset: u64,
    anchors: VecDeque<Anchor>,
    stream_id: Option<u8>,
    pts: Option<i64>,
    dts: Option<i64>,
}
pub(crate) fn unwrap_clock(value: u64, previous: Option<i64>) -> i64 {
    let raw = value as i64;
    if let Some(p) = previous {
        p.saturating_add(raw.wrapping_sub(p).wrapping_add(WRAP / 2).rem_euclid(WRAP) - WRAP / 2)
    } else if raw >= WRAP - 60 * 90000 {
        raw - WRAP
    } else {
        raw
    }
}
fn advance(ts: i64, duration: i64, tb: Rational) -> i64 {
    // FFmpeg demux.c advances cur_dts with av_add_stable. Preserve the phase
    // of each incoming PES timestamp when the sample rate does not divide 90 kHz.
    let step = Rational::new(duration as i32, tb.den);
    let i = rescale_q(ts, CLOCK, step);
    ts + rescale_q(i + 1, step, CLOCK) - rescale_q(i, step, CLOCK)
}
fn timestamps(fields: &PesParsedContents<'_>) -> Result<(Option<u64>, Option<u64>)> {
    Ok(match fields.pts_dts() {
        Ok(PtsDts::PtsOnly(Ok(p))) => (Some(p.value()), Some(p.value())),
        Ok(PtsDts::Both {
            pts: Ok(p),
            dts: Ok(d),
        }) => (Some(p.value()), Some(d.value())),
        Err(PesError::FieldNotPresent) | Ok(PtsDts::None) => (None, None),
        _ => return Err(bad("invalid PES timestamp")),
    })
}
/// Collect just the optional PES header across TS packets during file probes.
#[derive(Default)]
pub(super) struct TimestampProbe {
    pub start: Option<u64>,
    header: Vec<u8>,
}

impl TimestampProbe {
    pub fn observe(&mut self, pusi: bool, pos: u64, payload: &[u8]) -> Option<(u64, u64, u64)> {
        if pusi {
            self.start = Some(pos);
            self.header.clear();
        }
        let start = self.start?;
        self.header
            .extend_from_slice(&payload[..payload.len().min(264 - self.header.len())]);
        if self.header.len() < 9 || self.header.len() < 9 + usize::from(self.header[8]) {
            return None;
        }
        self.start = None;
        let pes = PesHeader::from_bytes(&self.header)?;
        let PesContents::Parsed(Some(fields)) = pes.contents() else {
            return None;
        };
        let (pts, dts) = timestamps(&fields).ok()?;
        Some((start, pts?, dts?))
    }
}

/// demux.c:update_wrap_reference fixes a 33-bit timestamp epoch from the
/// first stream clock. A far beyond-end request must not choose the epoch.
pub(super) fn indexed_clock(raw: u64, first: i64) -> i64 {
    let ts = raw as i64;
    let origin = first.rem_euclid(WRAP);
    let threshold = origin - 60 * 90000;
    if origin >= WRAP - 60 * 90000 {
        if ts >= threshold { ts - WRAP } else { ts }
    } else if ts < threshold {
        ts + WRAP
    } else {
        ts
    }
}

impl PesStream {
    pub fn new(stream: Stream, report: bool) -> Result<(Self, TrackDescriptor)> {
        let framer = Framer::new(stream.codec_kind, stream.pid, report)?;
        let mut desc = TrackDescriptor::new(
            TrackId(u32::from(stream.pid)),
            framer.inner.codec_id(),
            CLOCK,
            framer.inner.initial_params(),
        );
        desc.codec_tag = stream.kind.into();
        desc.language = stream.language.clone();
        Ok((
            Self {
                stream,
                video_duration: 0,
                program: false,
                has_b: false,
                ac3_preroll: None,
                batches_seen: 0,
                framer,
                seek_clock: None,
                output_from: None,
                pes: Vec::new(),
                pes_pos: None,
                es: Vec::new(),
                offset: 0,
                anchors: VecDeque::new(),
                stream_id: None,
                pts: None,
                dts: None,
            },
            desc,
        ))
    }

    /// Drop position-dependent assembly state, retaining discovered codec configuration.
    pub(super) fn restart_at(&mut self, clock: i64) {
        self.pes.clear();
        self.pes_pos = None;
        self.es.clear();
        self.offset = 0;
        self.anchors.clear();
        self.stream_id = None;
        self.pts = None;
        self.dts = None;
        self.seek_clock = Some(clock);
        self.batches_seen = 0;
        self.output_from = None;
    }

    pub(super) fn program_audio_preroll(&mut self, decode: bool) {
        if self.stream.codec_kind == 0x81 {
            self.ac3_preroll = Some(decode);
        }
    }
    pub(super) fn output_from(&mut self, pos: u64) {
        self.output_from = Some(pos);
    }

    pub fn report_codec(&self) -> Option<&'static str> {
        (self.framer.inner.format_name() == "loas").then_some("aac_latm")
    }

    pub fn push(
        &mut self,
        start: bool,
        data: &[u8],
        pos: u64,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
    ) -> Result<()> {
        if start {
            self.finish_pes(desc, out, false)?;
            self.pes_pos = Some(pos);
        }
        if self.pes_pos.is_none() {
            return Ok(());
        } // may enter a broadcast mid-PES
        if self.pes.len() + data.len() > 16 * 1024 * 1024 {
            return Err(bad("unbounded PES exceeds 16 MiB"));
        }
        self.pes.extend_from_slice(data);
        if self.pes.len() >= 6 {
            let len = usize::from(u16::from_be_bytes([self.pes[4], self.pes[5]]));
            if len != 0 && self.pes.len() >= 6 + len {
                self.finish_pes(desc, out, false)?;
            }
        }
        Ok(())
    }

    pub fn discontinuity(
        &mut self,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
    ) -> Result<()> {
        self.finish(desc, out, ErrorPolicy::Strict)?;
        self.anchors.clear();
        self.pts = None;
        self.dts = None;
        Ok(())
    }

    fn finish_pes(
        &mut self,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
        partial_tail: bool,
    ) -> Result<()> {
        let Some(position) = self.pes_pos.take() else {
            return Ok(());
        };
        let data = &self.pes;
        if data.len() < 9 {
            return Err(bad("short PES header"));
        }
        let len = usize::from(u16::from_be_bytes([data[4], data[5]]));
        let used = if len == 0 {
            data.len()
        } else if partial_tail {
            (len + 6).min(data.len())
        } else {
            len + 6
        };
        if used > data.len() || data[used..].iter().any(|&b| b != 0xff) {
            return Err(bad("PES length mismatch"));
        }
        let pes = PesHeader::from_bytes(&data[..used]).ok_or_else(|| bad("invalid PES prefix"))?;
        let PesContents::Parsed(Some(fields)) = pes.contents() else {
            return Err(bad("invalid PES header"));
        };
        let (pts, dts) = timestamps(&fields)?;
        let payload = fields.payload();
        if !payload.is_empty() {
            self.anchors.push_back(Anchor {
                offset: self.offset + self.es.len() as u64,
                position,
                stream_id: Some(data[3]),
                pts: pts.map(|v| unwrap_clock(v, self.pts.or(self.seek_clock))),
                dts: dts.map(|v| unwrap_clock(v, self.dts.or(self.seek_clock))),
            });
            self.es.extend_from_slice(payload);
        }
        self.pes.clear();
        self.drain(desc, out, false)
    }

    /// Program-stream PES payloads share the transport access-unit parser and clock.
    pub fn program_payload(
        &mut self,
        payload: &[u8],
        position: u64,
        pts: Option<u64>,
        dts: Option<u64>,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
    ) -> Result<()> {
        self.program = true;
        if !payload.is_empty() {
            self.anchors.push_back(Anchor {
                offset: self.offset + self.es.len() as u64,
                position,
                stream_id: None,
                pts: pts.map(|v| unwrap_clock(v, self.pts.or(self.seek_clock))),
                dts: dts.map(|v| unwrap_clock(v, self.dts.or(self.seek_clock))),
            });
            self.es.extend_from_slice(payload);
        }
        self.drain(desc, out, false)
    }

    fn drain(
        &mut self,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
        eof: bool,
    ) -> Result<()> {
        let mut consumed = 0;
        while self.es.len() - consumed >= 3 {
            let b = &self.es[consumed..];
            let video = matches!(self.stream.codec_kind, 1 | 2 | 0x1b);
            if self.program
                && self.stream.codec_kind == 0x81
                && !eof
                && b.len() >= 8
                && let Ok(h) = wedeo_syntax::ac3::Header::parse(b)
                && b.len() < h.bytes + 7
            {
                // AC-3 parsing confirms the following sync header or flushes at EOS.
                break;
            }
            let mut discard = false;
            let unit =
                if self.program && self.ac3_preroll.is_some() && !b.starts_with(&[0x0b, 0x77]) {
                    // A PES seek can land inside a Dolby frame. The reference parser emits the
                    // leading fragment as a timed packet. Decoding drops it, but its duration
                    // advances the clock of the first complete frame.
                    let sync = b.windows(2).enumerate().find_map(|(i, h)| {
                        if h == [0x0b, 0x77] {
                            wedeo_syntax::ac3::Header::parse(&b[i..])
                                .ok()
                                .map(|s| (i, s))
                        } else {
                            None
                        }
                    });
                    let Some((size, h)) = sync else {
                        if eof || b.len() > 65536 {
                            return Err(bad("missing AC-3 sync after seek"));
                        }
                        break;
                    };
                    discard = self.ac3_preroll == Some(true);
                    let mut packet = Packet::from_slice(&b[..size]);
                    packet.track_id = desc.id;
                    packet.time_base = CLOCK;
                    packet.flags = PacketFlags::KEY;
                    Some(Unit {
                        size,
                        packet,
                        ticks: 1536,
                        time_base: Rational::new(1, h.config.params().sample_rate as i32),
                    })
                } else {
                    self.ac3_preroll = None;
                    self.framer.next(b, desc, eof)?
                };
            let Some(Unit {
                size,
                packet: mut pkt,
                ticks: mut n,
                time_base: mut tb,
            }) = unit
            else {
                break;
            };
            let mut mark = None;
            while self
                .anchors
                .front()
                .is_some_and(|a| a.offset <= self.offset + consumed as u64)
            {
                mark = self.anchors.pop_front();
            }
            let has_pts = mark.as_ref().is_some_and(|a| a.pts.is_some());
            if let Some(anchor) = mark {
                self.pts = anchor.pts.or(self.pts);
                self.dts = anchor.dts.or(self.dts);
                pkt.pos = Some(anchor.position);
                self.stream_id = anchor.stream_id;
                self.batches_seen = self.batches_seen.saturating_add(1);
            }
            if let Some(id) = self.stream_id {
                pkt.side_data.push(SideData::MpegTsStreamId(id));
            }
            pkt.pts = Timestamp::from_option(self.pts);
            pkt.dts = Timestamp::from_option(self.dts);
            if self.program
                && matches!(desc.codec_id, CodecId::Mpeg1video | CodecId::Mpeg2video)
                && let Some(kind) =
                    wedeo_syntax::mpeg12::units(pkt.data.data()).find_map(|(_, u)| {
                        (u[0] == 0)
                            .then(|| u.get(2).map(|b| (b >> 3) & 7))
                            .flatten()
                    })
            {
                self.has_b |= kind == 3;
                if !has_pts && self.has_b {
                    pkt.pts = if kind == 3 { pkt.dts } else { Timestamp::NONE };
                }
            }
            if desc.start_time.is_none() {
                desc.start_time = pkt.pts;
            }
            if video {
                let step = self
                    .anchors
                    .front()
                    .filter(|a| a.offset == self.offset + (consumed + size) as u64)
                    .and_then(|a| a.dts.zip(self.dts))
                    .map(|(next, now)| next - now)
                    .filter(|&d| d > 0);
                if let Some(step) = step {
                    self.video_duration = step;
                }
                if n == 0 {
                    n = self.video_duration;
                    tb = CLOCK;
                }
            }
            pkt.duration = rescale_q_rnd(n, tb, CLOCK, Rounding::Down, false);
            let next = |v: i64| {
                if matches!(self.stream.codec_kind, 3 | 4 | 0x81 | 0x87) {
                    v.saturating_add(pkt.duration)
                } else if n > 0 {
                    advance(v, n, tb)
                } else {
                    v
                }
            };
            self.pts = self.pts.map(next);
            self.dts = self.dts.map(next);
            if self
                .output_from
                .is_some_and(|cut| pkt.pos.is_some_and(|p| p >= cut))
            {
                self.output_from = None;
            }
            if self.output_from.is_none() && !discard {
                out.push_back(pkt);
            }
            consumed += size;
        }
        self.es.drain(..consumed);
        self.offset += consumed as u64;
        Ok(())
    }
    pub fn finish(
        &mut self,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
        policy: ErrorPolicy,
    ) -> Result<bool> {
        let mut partial = self
            .pes
            .get(4..6)
            .is_some_and(|n| usize::from(u16::from_be_bytes([n[0], n[1]])) + 6 > self.pes.len());
        // In a recording cut mid-PES, complete pictures can still precede the last
        // partial one. Preserve them on resilient playback and flag physical damage.
        self.finish_pes(desc, out, partial && policy == ErrorPolicy::Resilient)?;
        self.drain(desc, out, true)?;
        if !self.es.is_empty() {
            if policy == ErrorPolicy::Strict {
                return Err(bad("incomplete elementary frame at transport EOF"));
            }
            partial = true;
            self.es.clear();
        }
        Ok(partial)
    }
}
