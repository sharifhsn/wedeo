//! Reassemble PES and assign its timestamps to the access units that start in it.
use crate::framing::{Framer, Unit};
use crate::{CLOCK, bad, psi::Stream};
use mpeg2ts_reader::pes::{PesContents, PesError, PesHeader, PtsDts};
use std::collections::VecDeque;
use wedeo_core::*;

const WRAP: i64 = 1 << 33;

struct Anchor {
    offset: u64,
    position: u64,
    stream_id: u8,
    pts: Option<i64>,
    dts: Option<i64>,
}
pub(crate) struct PesStream {
    pub batches_seen: u8,
    video_duration: i64,
    pub stream: Stream,
    framer: Framer,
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
        p + (raw - p + WRAP / 2).rem_euclid(WRAP) - WRAP / 2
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
                batches_seen: 0,
                framer,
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
            self.finish_pes(desc, out)?;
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
                self.finish_pes(desc, out)?;
            }
        }
        Ok(())
    }

    pub fn discontinuity(
        &mut self,
        desc: &mut TrackDescriptor,
        out: &mut VecDeque<Packet>,
    ) -> Result<()> {
        self.finish(desc, out)?;
        self.anchors.clear();
        self.pts = None;
        self.dts = None;
        Ok(())
    }

    fn finish_pes(&mut self, desc: &mut TrackDescriptor, out: &mut VecDeque<Packet>) -> Result<()> {
        let Some(position) = self.pes_pos.take() else {
            return Ok(());
        };
        let data = &self.pes;
        if data.len() < 9 {
            return Err(bad("short PES header"));
        }
        let len = usize::from(u16::from_be_bytes([data[4], data[5]]));
        let used = if len == 0 { data.len() } else { len + 6 };
        if used > data.len() || data[used..].iter().any(|&b| b != 0xff) {
            return Err(bad("PES length mismatch"));
        }
        let pes = PesHeader::from_bytes(&data[..used]).ok_or_else(|| bad("invalid PES prefix"))?;
        let PesContents::Parsed(Some(fields)) = pes.contents() else {
            return Err(bad("invalid PES header"));
        };
        let (pts, dts) = match fields.pts_dts() {
            Ok(PtsDts::PtsOnly(Ok(p))) => (Some(p.value()), Some(p.value())),
            Ok(PtsDts::Both {
                pts: Ok(p),
                dts: Ok(d),
            }) => (Some(p.value()), Some(d.value())),
            Err(PesError::FieldNotPresent) | Ok(PtsDts::None) => (None, None),
            _ => return Err(bad("invalid PES timestamp")),
        };
        if !fields.payload().is_empty() {
            self.anchors.push_back(Anchor {
                offset: self.offset + self.es.len() as u64,
                position,
                stream_id: data[3],
                pts: pts.map(|v| unwrap_clock(v, self.pts)),
                dts: dts.map(|v| unwrap_clock(v, self.dts)),
            });
            self.es.extend_from_slice(fields.payload());
        }
        self.pes.clear();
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
            let video = self.stream.kind == 0x1b;
            let Some(Unit {
                size,
                packet: mut pkt,
                ticks: mut n,
                time_base: mut tb,
            }) = self.framer.next(b, desc, eof)?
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
            if let Some(anchor) = mark {
                self.pts = anchor.pts.or(self.pts);
                self.dts = anchor.dts.or(self.dts);
                pkt.pos = Some(anchor.position);
                self.stream_id = Some(anchor.stream_id);
                self.batches_seen = self.batches_seen.saturating_add(1);
            }
            if let Some(id) = self.stream_id {
                pkt.side_data.push(SideData::MpegTsStreamId(id));
            }
            pkt.pts = Timestamp::from_option(self.pts);
            pkt.dts = Timestamp::from_option(self.dts);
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
            out.push_back(pkt);
            consumed += size;
        }
        self.es.drain(..consumed);
        self.offset += consumed as u64;
        Ok(())
    }
    pub fn finish(&mut self, desc: &mut TrackDescriptor, out: &mut VecDeque<Packet>) -> Result<()> {
        self.finish_pes(desc, out)?;
        self.drain(desc, out, true)?;
        if !self.es.is_empty() {
            return Err(bad("incomplete elementary frame at transport EOF"));
        }
        Ok(())
    }
}
