//! Variable-bitrate MPEG-TS output with program tables, bounded audio PES
//! aggregation, a common A/V clock, and optional LOAS/LATM carriage.
mod elementary;
mod options;
use options::{Options, Service};
mod tables;
mod wire;

use super::{CLOCK, bad, unsupported};
use elementary::Framer;
use std::{
    collections::BTreeMap,
    io::{BufWriter, Write},
};
use wedeo_core::*;
use wire::{Channel, PesInfo};

pub struct Factory;
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "mpegts",
            long_name: "MPEG transport stream",
            extensions: &["ts"],
            mime_types: &["video/mp2t"],
            default_audio: CodecId::Mp2,
            default_video: CodecId::H264,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        create(sink, &[])
    }
}

struct Stream {
    kind: u8,
    framer: Framer,
    pid: Channel,
    shift: i64,
    tb: Rational,
    next: i64,
    rate: u32,
    frame: u32,
    pending: Vec<u8>,
    pts: i64,
    dts: i64,
    key: bool,
    prev_key: bool,
    pcr_period: Option<i64>,
    last_pcr: Option<i64>,
    last_input_dts: Option<i64>,
}
struct Writer {
    out: BufWriter<Box<dyn ByteSink>>,
    opts: Options,
    streams: Vec<Stream>,
    ids: BTreeMap<u32, usize>,
    tables: Vec<(Channel, Vec<u8>)>,
    last_pat: Option<i64>,
    last_sdt: Option<i64>,
    bias: Option<i64>,
}
pub fn uses_adts(options: &[(String, String)]) -> Result<bool> {
    Ok(!Options::parse(options)?.latm)
}
pub fn create(sink: Box<dyn ByteSink>, options: &[(String, String)]) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Writer {
        out: BufWriter::new(sink),
        opts: Options::parse(options)?,
        streams: vec![],
        ids: BTreeMap::new(),
        tables: vec![],
        last_pat: None,
        last_sdt: None,
        bias: None,
    }))
}
impl Writer {
    fn emit(&mut self, i: usize, data: &[u8], pts: i64, dts: i64, key: bool) -> Result<()> {
        let s = &mut self.streams[i];
        let video = matches!(s.kind, 1 | 2 | 0x1b);
        let pcr = dts
            .checked_sub(self.opts.delay)
            .and_then(|v| v.checked_mul(300))
            .ok_or_else(|| bad("PCR overflow"))?;
        let due =
            |last: Option<i64>, period: i64| last.is_none_or(|v| pcr.saturating_sub(v) >= period);
        if due(self.last_sdt, self.opts.sdt_ticks * 300) {
            let (pid, section) = &mut self.tables[0];
            pid.section(&mut self.out, section)?;
            self.last_sdt = Some(pcr);
        }
        let repeat = video && (self.opts.pat_at_frames || key && !s.prev_key);
        if repeat || due(self.last_pat, self.opts.pat_ticks * 300) {
            for (pid, section) in &mut self.tables[1..] {
                pid.section(&mut self.out, section)?;
            }
            self.last_pat = Some(self.last_pat.map_or(pcr, |x| x.max(pcr)));
        }
        let random = key && !self.opts.omit_rai;
        let scheduled = s.pcr_period.is_some_and(|period| due(s.last_pcr, period));
        if let Some(period) = s.pcr_period.filter(|_| scheduled) {
            s.last_pcr = Some(s.last_pcr.map_or(pcr, |last| {
                pcr.saturating_sub(period).max(last.saturating_add(period))
            }));
        }
        s.pid.pes(
            &mut self.out,
            data,
            PesInfo {
                id: if video {
                    0xe0
                } else if matches!(s.kind, 0x81 | 0x87) {
                    0xbd
                } else {
                    0xc0
                },
                pts,
                dts,
                random,
                pcr: (scheduled || s.pcr_period.is_some() && random).then_some(pcr),
                unbounded: video && (self.opts.omit_video_len || data.len() > 65522),
            },
        )?;
        s.prev_key = key;
        self.out.flush().map_err(super::io_error)
    }
    fn flush_stream(&mut self, i: usize) -> Result<()> {
        let s = &mut self.streams[i];
        if s.pending.is_empty() {
            return Ok(());
        }
        let mut data = std::mem::take(&mut s.pending);
        let (pts, dts, key) = (s.pts, s.dts, s.key);
        self.emit(i, &data, pts, dts, key)?;
        data.clear();
        self.streams[i].pending = data;
        Ok(())
    }
}
impl Muxer for Writer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        if !self.streams.is_empty() || h.tracks.is_empty() {
            return Err(bad("expected a nonempty fresh program"));
        }
        let mut program = Vec::new();
        let mut pids = std::collections::BTreeSet::from([self.opts.pmt_pid]);
        if self.opts.programs.is_empty() {
            self.opts.programs.push(Service {
                number: self.opts.service,
                title: h
                    .metadata
                    .get("service_name")
                    .or_else(|| h.metadata.get("title"))
                    .unwrap_or("Service01")
                    .to_owned(),
                members: (0..h.tracks.len()).collect(),
            });
        }
        let mut numbers = std::collections::BTreeSet::new();
        let mut pcr_tracks = Vec::new();
        for (i, service) in self.opts.programs.iter().enumerate() {
            if !numbers.insert(service.number)
                || service.members.iter().any(|&j| j >= h.tracks.len())
            {
                return Err(bad(
                    "duplicate program number or invalid program stream index",
                ));
            }
            let table_pid = usize::from(self.opts.pmt_pid) + i;
            if table_pid >= 8191 {
                return Err(bad("PMT PID exceeds permitted range"));
            }
            pids.insert(table_pid as u16);
            pcr_tracks.push(
                service
                    .members
                    .iter()
                    .copied()
                    .find(|&j| h.tracks[j].params.video().is_some())
                    .unwrap_or(service.members[0]),
            );
        }
        for (i, t) in h.tracks.iter().enumerate() {
            let pid = self
                .opts
                .pids
                .get(&i)
                .copied()
                .or_else(|| self.opts.start_pid.checked_add(u16::try_from(i).ok()?))
                .filter(|p| *p < 0x1fff && pids.insert(*p))
                .ok_or_else(|| bad("invalid or duplicate elementary PID"))?;
            let (framer, kind) = Framer::new(t, self.opts.latm)?;
            if self.ids.insert(t.id.0, i).is_some() {
                return Err(bad("duplicate output track"));
            }
            let a = t.params.audio();
            let frame = a.map_or(0, |a| a.frame_size);
            let rate = a.map_or(0, |a| a.sample_rate);
            let period = if pcr_tracks.contains(&i) {
                let period = if let Some(ms) = self.opts.pcr_ms {
                    i64::from(ms) * 27000
                } else {
                    let (n, den) = if let Some(v) = t.params.video() {
                        (v.avg_frame_rate.den as i64, v.avg_frame_rate.num as i64)
                    } else {
                        (
                            i64::from(if frame == 0 { 512 } else { frame }),
                            i64::from(rate),
                        )
                    };
                    let unit = if n > 0 && den > 0 {
                        (n * 27000000 + den - 1) / den
                    } else {
                        0
                    };
                    if (1..=2700000).contains(&unit) {
                        unit * (2700000 / unit)
                    } else {
                        1
                    }
                };
                (period > 0).then_some(period)
            } else {
                None
            };
            let shift = t
                .single_media_edit()
                .map_or(0, |(delay, e)| delay.saturating_sub(e.media_time.raw()));
            self.streams.push(Stream {
                kind,
                framer,
                pid: Channel::new(pid, self.opts.discontinuity)?,
                shift,
                tb: t.time_base,
                next: 0,
                rate,
                frame,
                pending: vec![],
                pts: 0,
                dts: 0,
                key: false,
                prev_key: false,
                pcr_period: period,
                last_pcr: period.map(|p| {
                    (if self.opts.copyts {
                        0
                    } else {
                        self.opts.delay * 300
                    }) - p
                }),
                last_input_dts: None,
            });
            program.push((kind, pid, t.language.clone()));
        }
        if self.opts.pids.keys().any(|&i| i >= program.len()) {
            return Err(bad("streamid refers to an unmapped output"));
        }
        let o = &self.opts;
        if (0..program.len()).any(|i| !o.programs.iter().any(|s| s.members.contains(&i))) {
            return Err(bad("selected stream is missing from the program map"));
        }
        let provider = h.metadata.get("service_provider").unwrap_or("Wedeo");
        self.tables = vec![
            (
                Channel::new(17, o.discontinuity)?,
                tables::sdt(o, provider)?,
            ),
            (Channel::new(0, o.discontinuity)?, tables::pat(o)?),
        ];
        for (i, service) in o.programs.iter().enumerate() {
            let members = service
                .members
                .iter()
                .map(|&j| program[j].clone())
                .collect::<Vec<_>>();
            self.tables.push((
                Channel::new(o.pmt_pid + i as u16, o.discontinuity)?,
                tables::pmt(o, service.number, program[pcr_tracks[i]].1, &members)?,
            ));
        }
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        let i = *self
            .ids
            .get(&p.track_id.0)
            .ok_or_else(|| bad("packet for unknown PID"))?;
        let s = &mut self.streams[i];
        // Subtract the media edit before rounding to transport ticks. Rounding
        // each term independently introduces a one-tick error at 44.1 kHz.
        let shift = rescale_q(s.shift, s.tb, p.time_base);
        let ts = |v: Timestamp| -> Result<Option<i64>> {
            v.get()
                .map(|n| {
                    n.checked_add(shift)
                        .map(|x| rescale_q(x, p.time_base, CLOCK))
                        .ok_or_else(|| bad("edited timestamp overflow"))
                })
                .transpose()
        };
        let supplied_dts = ts(p.dts)?.or(ts(p.pts)?);
        let dts = supplied_dts
            .unwrap_or_else(|| rescale_q(s.next, Rational::new(1, s.rate.max(1) as i32), CLOCK));
        let raw_pts = ts(p.pts)?.unwrap_or(dts);
        if matches!(s.kind, 1 | 2 | 0x1b) && supplied_dts.is_none() {
            return Err(unsupported("untimed AVC transport copy"));
        }
        let bias = *self
            .bias
            .get_or_insert_with(|| match self.opts.avoid_negative {
                Some(true) => dts.saturating_neg(),
                Some(false) => dts.saturating_neg().max(0),
                None => 0,
            });
        let offset = bias
            .checked_add(if self.opts.copyts {
                0
            } else {
                self.opts.delay * 2
            })
            .ok_or_else(|| bad("timestamp offset overflow"))?;
        let dts = dts.checked_add(offset).ok_or_else(|| bad("DTS overflow"))?;
        let pts = raw_pts
            .checked_add(offset)
            .ok_or_else(|| bad("PTS overflow"))?;
        if s.last_input_dts.is_some_and(|old| dts < old) {
            return Err(bad("nonmonotonic transport DTS"));
        }
        s.last_input_dts = Some(dts);
        let duration = if p.duration > 0 {
            rescale_q(
                p.duration,
                p.time_base,
                Rational::new(1, s.rate.max(1) as i32),
            )
        } else {
            i64::from(s.frame)
        };
        s.next = s.next.saturating_add(duration);
        let data = s.framer.frame(p)?;
        let key = p.flags.contains(PacketFlags::KEY);
        let video = matches!(s.kind, 1 | 2 | 0x1b);
        if data.is_empty() {
            return Ok(());
        }
        if !s.pending.is_empty()
            && (s.pending.len() + data.len() > self.opts.pes_size
                || dts.saturating_sub(s.dts) >= self.opts.delay / 2)
        {
            self.flush_stream(i)?;
        }
        if video || data.len() > self.opts.pes_size {
            return self.emit(i, &data, pts, dts, key);
        }
        let s = &mut self.streams[i];
        if s.pending.is_empty() {
            s.pts = pts;
            s.dts = dts;
            s.key = key;
        }
        s.pending.extend(data);
        Ok(())
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        for i in 0..self.streams.len() {
            self.flush_stream(i)?;
        }
        self.out.flush().map_err(super::io_error)
    }
}
