//! Serialize 188-byte packets. The mpeg2ts crate owns PES syntax, lacing into
//! an adaptation field, timestamp marker bits and transport headers.
use crate::bad;
use mpeg2ts::es::StreamId;
use mpeg2ts::pes::PesHeader;
use mpeg2ts::time::{ClockReference, Timestamp};
use mpeg2ts::ts::payload::{Bytes, Pes, Section};
use mpeg2ts::ts::{
    AdaptationField, ContinuityCounter, Pid, TransportScramblingControl, TsHeader, TsPacket,
    TsPacketWriter, TsPayload, WriteTsPacket,
};
use std::io::Write;
use wedeo_core::{Error, Result};

fn invalid(e: mpeg2ts::Error) -> Error {
    bad(e.to_string())
}

pub(super) struct Channel {
    id: Pid,
    cc: ContinuityCounter,
    discontinuity: bool,
}
impl Channel {
    pub fn new(pid: u16, discontinuity: bool) -> Result<Self> {
        Ok(Self {
            id: Pid::new(pid).map_err(invalid)?,
            cc: ContinuityCounter::new(),
            discontinuity,
        })
    }
    fn packet(
        &mut self,
        out: &mut dyn Write,
        payload: TsPayload,
        random: bool,
        pcr: Option<i64>,
    ) -> Result<()> {
        let adaptation_field = if random || self.discontinuity || pcr.is_some() {
            Some(AdaptationField {
                discontinuity_indicator: self.discontinuity,
                random_access_indicator: random,
                es_priority_indicator: false,
                pcr: pcr
                    .map(|v| ClockReference::new(v.rem_euclid((1i64 << 33) * 300) as u64))
                    .transpose()
                    .map_err(invalid)?,
                opcr: None,
                splice_countdown: None,
                transport_private_data: Vec::new(),
                extension: None,
            })
        } else {
            None
        };
        let packet = TsPacket {
            header: TsHeader {
                transport_error_indicator: false,
                transport_priority: false,
                pid: self.id,
                transport_scrambling_control: TransportScramblingControl::NotScrambled,
                continuity_counter: self.cc,
            },
            adaptation_field,
            payload: Some(payload),
        };
        let mut bytes = [0u8; 188];
        TsPacketWriter::new(&mut bytes[..])
            .write_ts_packet(&packet)
            .map_err(invalid)?;
        // ISO 13818-1 reserves the six bits between PCR base and extension as ones.
        if pcr.is_some() {
            bytes[10] |= 0x7e;
        }
        out.write_all(&bytes).map_err(|e| Error::io("mpegts", &e))?;
        self.cc.increment();
        self.discontinuity = false;
        Ok(())
    }
    pub fn section(&mut self, out: &mut dyn Write, mut body: &[u8]) -> Result<()> {
        let mut first = true;
        while !body.is_empty() {
            let mut padded = [0xff; 184];
            let cap = 184 - usize::from(first) - 2 * usize::from(self.discontinuity);
            let n = body.len().min(cap);
            padded[..n].copy_from_slice(&body[..n]);
            let data = Bytes::new(&padded[..cap]).map_err(invalid)?;
            let p = if first {
                TsPayload::Section(Section {
                    pointer_field: 0,
                    data,
                })
            } else {
                TsPayload::Raw(data)
            };
            self.packet(out, p, false, None)?;
            body = &body[n..];
            first = false;
        }
        Ok(())
    }
    pub fn pes(&mut self, out: &mut dyn Write, data: &[u8], info: PesInfo) -> Result<()> {
        let stamp = |v: i64| Timestamp::new(v.rem_euclid(1i64 << 33) as u64).map_err(invalid);
        let separate = info.pts != info.dts;
        let header_len = 14 + 5 * usize::from(separate);
        let length = if info.unbounded {
            0
        } else {
            u16::try_from(data.len() + header_len - 6)
                .map_err(|_| bad("PES exceeds the 16-bit length field"))?
        };
        let flags = info.random || self.discontinuity || info.pcr.is_some();
        let cap = 184 - header_len - 2 * usize::from(flags) - 6 * usize::from(info.pcr.is_some());
        let n = cap.min(data.len());
        let header = PesHeader {
            stream_id: StreamId::new(info.id),
            priority: false,
            data_alignment_indicator: false,
            copyright: false,
            original_or_copy: false,
            pts: Some(stamp(info.pts)?),
            dts: if separate {
                Some(stamp(info.dts)?)
            } else {
                None
            },
            escr: None,
        };
        let start = Pes {
            header,
            pes_packet_len: length,
            data: Bytes::new(&data[..n]).map_err(invalid)?,
        };
        self.packet(out, TsPayload::PesStart(start), info.random, info.pcr)?;
        for chunk in data[n..].chunks(184) {
            self.packet(
                out,
                TsPayload::PesContinuation(Bytes::new(chunk).map_err(invalid)?),
                false,
                None,
            )?;
        }
        Ok(())
    }
}

pub(super) struct PesInfo {
    pub id: u8,
    pub pts: i64,
    pub dts: i64,
    pub random: bool,
    pub pcr: Option<i64>,
    pub unbounded: bool,
}
