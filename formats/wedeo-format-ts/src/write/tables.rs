//! DVB service and program tables, in the section order used by mpegtsenc.
use super::Options;
use crate::bad;
use mpeg2ts_reader::mpegts_crc::sum32;
use wedeo_core::Result;

fn section(id: u8, extension: u16, version: u8, body: Vec<u8>) -> Result<Vec<u8>> {
    let size = u16::try_from(9 + body.len())
        .ok()
        .filter(|&n| n <= 1021)
        .ok_or_else(|| bad("program table exceeds 1021 bytes"))?;
    let flags = if id == 0x42 { 0xf000 } else { 0xb000 };
    let mut bytes = vec![id];
    bytes.extend((flags | size).to_be_bytes());
    bytes.extend(extension.to_be_bytes());
    bytes.extend([0xc1 | (version << 1), 0, 0]);
    bytes.extend(body);
    bytes.extend(sum32(&bytes).to_be_bytes());
    Ok(bytes)
}
fn dvb(name: &str) -> Result<Vec<u8>> {
    let utf8 = !name.is_ascii();
    let len = name.len() + usize::from(utf8);
    let mut bytes = vec![u8::try_from(len).map_err(|_| bad("DVB service string too long"))?];
    if utf8 {
        bytes.push(0x15);
    }
    bytes.extend(name.as_bytes());
    Ok(bytes)
}
pub(super) fn sdt(o: &Options, provider: &str) -> Result<Vec<u8>> {
    let mut body = o.network.to_be_bytes().to_vec();
    body.push(0xff);
    for service in &o.programs {
        let mut desc = vec![o.service_type];
        desc.extend(dvb(provider)?);
        desc.extend(dvb(&service.title)?);
        let n = u8::try_from(desc.len()).map_err(|_| bad("DVB service descriptor too long"))?;
        body.extend(service.number.to_be_bytes());
        body.push(0xfc);
        body.extend((0x8000 | (u16::from(n) + 2)).to_be_bytes());
        body.extend([0x48, n]);
        body.extend(desc);
    }
    section(0x42, o.transport, o.version, body)
}
pub(super) fn pat(o: &Options) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    for (i, service) in o.programs.iter().enumerate() {
        body.extend(service.number.to_be_bytes());
        body.extend((0xe000 | (o.pmt_pid + i as u16)).to_be_bytes());
    }
    section(0, o.transport, o.version, body)
}
pub(super) fn pmt(
    o: &Options,
    service: u16,
    pcr_pid: u16,
    streams: &[(u8, u16, Option<String>)],
) -> Result<Vec<u8>> {
    let mut body = (0xe000 | pcr_pid).to_be_bytes().to_vec();
    body.extend([0xf0, 0]);
    for (kind, pid, language) in streams {
        let mut langs = Vec::new();
        if let Some(value) = language {
            for lang in value.split(',').filter(|s| s.len() == 3 && s.is_ascii()) {
                langs.extend(lang.as_bytes());
                langs.push(0);
            }
        }
        let mut descriptors = Vec::new();
        if matches!(kind, 0x81 | 0x87) {
            descriptors.extend([5, 4]);
            descriptors.extend(if *kind == 0x81 { b"AC-3" } else { b"EAC3" });
            if o.system_b {
                descriptors.extend([if *kind == 0x81 { 0x6a } else { 0x7a }, 1, 0]);
            }
        }
        if !langs.is_empty() {
            descriptors.extend([
                10,
                u8::try_from(langs.len()).map_err(|_| bad("too many language tags"))?,
            ]);
            descriptors.extend(langs);
        }
        body.push(if o.system_b && matches!(kind, 0x81 | 0x87) {
            6
        } else {
            *kind
        });
        body.extend((0xe000 | pid).to_be_bytes());
        body.extend((0xf000 | descriptors.len() as u16).to_be_bytes());
        body.extend(descriptors);
    }
    section(2, service, o.version, body)
}
