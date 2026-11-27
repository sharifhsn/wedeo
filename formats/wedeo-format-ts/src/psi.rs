//! Assemble PAT/PMT sections independently of TS packet boundaries.
use crate::bad;
use mpeg2ts_reader::{
    descriptor::CoreDescriptors,
    mpegts_crc,
    psi::{
        pat::{PatSection, ProgramDescriptor},
        pmt::PmtSection,
    },
};
use wedeo_core::Result;

#[derive(Default)]
pub(crate) struct Sections(Vec<u8>);

impl Sections {
    pub fn reset(&mut self) {
        self.0.clear();
    }
    pub fn unfinished(&self) -> bool {
        !self.0.is_empty()
    }

    fn append(&mut self, mut data: &[u8], out: &mut Vec<Vec<u8>>) -> Result<()> {
        while !data.is_empty() {
            if self.0.is_empty() && data[0] == 0xff {
                break;
            }
            if self.0.len() < 3 {
                let n = (3 - self.0.len()).min(data.len());
                self.0.extend_from_slice(&data[..n]);
                data = &data[n..];
                if self.0.len() < 3 {
                    break;
                }
            }
            let len = usize::from(u16::from_be_bytes([self.0[1] & 15, self.0[2]]));
            if !(9..=1021).contains(&len) || self.0[1] & 0x80 == 0 {
                return Err(bad("invalid PAT/PMT section length or syntax"));
            }
            let n = (3 + len - self.0.len()).min(data.len());
            self.0.extend_from_slice(&data[..n]);
            data = &data[n..];
            if self.0.len() == 3 + len {
                if mpegts_crc::sum32(&self.0) != 0 {
                    return Err(bad("PAT/PMT section CRC mismatch"));
                }
                out.push(std::mem::take(&mut self.0));
            }
        }
        Ok(())
    }

    pub fn push(&mut self, start: bool, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        if start {
            let (&pointer, rest) = data
                .split_first()
                .ok_or_else(|| bad("missing PSI pointer"))?;
            let (tail, next) = rest
                .split_at_checked(pointer.into())
                .ok_or_else(|| bad("invalid PSI pointer"))?;
            if self.unfinished() {
                self.append(tail, &mut out)?;
                if self.unfinished() {
                    return Err(bad("truncated PSI section at pointer"));
                }
            }
            self.append(next, &mut out)?;
        } else if self.unfinished() {
            self.append(data, &mut out)?;
        }
        Ok(out)
    }
}

pub(crate) fn programs(section: &[u8]) -> Result<Vec<(u16, u16)>> {
    let body = &section[8..section.len() - 4];
    if !body.len().is_multiple_of(4) {
        return Err(bad("truncated program association"));
    }
    Ok(PatSection::new(body)
        .programs()
        .filter_map(|p| match p {
            ProgramDescriptor::Program {
                program_number,
                pid,
            } => Some((program_number, pid.into())),
            _ => None,
        })
        .collect())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stream {
    pub pid: u16,
    pub kind: u8,
    pub codec_kind: u8,
    pub language: Option<String>,
}

pub(crate) fn streams(section: &[u8]) -> Result<Vec<Stream>> {
    let body = &section[8..section.len() - 4];
    let pmt = PmtSection::from_bytes(body).map_err(|_| bad("invalid PMT"))?;
    // The dependency's iterator stops at an incomplete elementary-stream entry.
    // Validate the end so a damaged final PID cannot quietly disappear.
    let mut rest = &body[4 + usize::from(u16::from_be_bytes([body[2] & 15, body[3]]))..];
    while !rest.is_empty() {
        let es = rest
            .get(..5)
            .ok_or_else(|| bad("truncated PMT stream entry"))?;
        rest = rest
            .get(5 + usize::from(u16::from_be_bytes([es[3] & 15, es[4]]))..)
            .ok_or_else(|| bad("truncated PMT descriptors"))?;
    }
    let mut out = Vec::new();
    for info in pmt.streams() {
        let mut language = None;
        let kind = info.stream_type().0;
        let mut codec_kind = kind;
        for desc in info.descriptors::<CoreDescriptors>() {
            match desc.map_err(|_| bad("invalid PMT descriptor"))? {
                CoreDescriptors::ISO639Language(d) => {
                    if let Some(lang) = d.languages().next() {
                        language = Some(
                            lang.map_err(|_| bad("invalid ISO 639 language"))?
                                .code()
                                .into_owned(),
                        );
                    }
                }
                CoreDescriptors::Registration(d) if kind == 6 => {
                    let ident = d.format_identifier();
                    codec_kind = match <&[u8]>::from(&ident) {
                        b"AC-3" => 0x81,
                        b"EAC3" => 0x87,
                        _ => kind,
                    };
                }
                _ => {}
            }
        }
        out.push(Stream {
            pid: info.elementary_pid().into(),
            kind,
            codec_kind,
            language,
        });
    }
    Ok(out)
}

/// PAT sections may repeat and arrive out of order. Register the described PMTs
/// immediately, but wait for every section before finalizing the stream map.
#[derive(Default)]
pub(crate) struct Pat {
    version: Option<(u16, u8)>,
    sections: Vec<Option<Vec<(u16, u16)>>>,
    pub complete: bool,
}
impl Pat {
    pub fn observe(
        &mut self,
        b: &[u8],
        known: &mut std::collections::BTreeMap<u16, u16>,
        sealed: bool,
    ) -> Result<()> {
        let id = (u16::from_be_bytes([b[3], b[4]]), b[5] >> 1 & 31);
        let number = usize::from(b[6]);
        let count = usize::from(b[7]) + 1;
        if number >= count {
            return Err(bad("PAT section number out of range"));
        }
        if self.version != Some(id) {
            self.version = Some(id);
            self.sections = vec![None; count];
            self.complete = false;
        } else if self.sections.len() != count {
            return Err(bad("inconsistent PAT section count"));
        }
        let entries = programs(b)?;
        if let Some(old) = &self.sections[number] {
            return if old == &entries {
                Ok(())
            } else {
                Err(bad("PAT changed without a version update"))
            };
        }
        for &(program, pid) in &entries {
            if !(0x10..0x1fff).contains(&pid) {
                return Err(bad("reserved PMT PID"));
            }
            if let Some(n) = known.get(&pid) {
                if *n != program {
                    return Err(bad("conflicting program on PMT PID"));
                }
            } else if sealed {
                return Err(crate::unsupported(
                    "program association changed during input",
                ));
            } else {
                known.insert(pid, program);
            }
        }
        self.sections[number] = Some(entries);
        if self.sections.iter().all(Option::is_some) {
            let entries = self.sections.iter().flatten().flatten();
            let mut pids = std::collections::BTreeSet::new();
            let mut numbers = std::collections::BTreeSet::new();
            for &(program, pid) in entries {
                if !pids.insert(pid) || !numbers.insert(program) {
                    return Err(bad("duplicate PAT entry"));
                }
            }
            if pids.len() != known.len() {
                return Err(crate::unsupported("program removed during input"));
            }
            self.complete = true;
        }
        Ok(())
    }
}
