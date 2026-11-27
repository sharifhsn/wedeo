use super::{bad, unsupported};
use std::collections::BTreeMap;
use wedeo_core::Result;

pub(super) struct Service {
    pub(super) number: u16,
    pub(super) title: String,
    pub(super) members: Vec<usize>,
}
impl Service {
    fn parse(value: &str, idx: usize) -> Result<Self> {
        let mut service = Self {
            number: u16::try_from(idx + 1).map_err(|_| bad("too many programs"))?,
            title: format!("Service{:02}", idx + 1),
            members: vec![],
        };
        for element in value.split(':') {
            let (k, v) = element
                .split_once('=')
                .ok_or_else(|| bad("expected key=value in program"))?;
            match k {
                "title" | "service_name" => service.title = v.to_owned(),
                "program_num" => service.number = id(v)?,
                "st" => {
                    let i = number(v)? as usize;
                    if service.members.contains(&i) {
                        return Err(bad("stream listed twice in one program"));
                    }
                    service.members.push(i);
                }
                _ => return Err(unsupported(format!("program key {k}"))),
            }
        }
        if service.members.is_empty() {
            return Err(bad("empty transport program"));
        }
        Ok(service)
    }
}

pub(super) struct Options {
    pub(super) delay: i64,
    pub(super) copyts: bool,
    pub(super) avoid_negative: Option<bool>,
    pub(super) latm: bool,
    pub(super) system_b: bool,
    pub(super) discontinuity: bool,
    pub(super) pat_at_frames: bool,
    pub(super) omit_rai: bool,
    pub(super) omit_video_len: bool,
    pub(super) pes_size: usize,
    pub(super) pcr_ms: Option<u32>,
    pub(super) pat_ticks: i64,
    pub(super) sdt_ticks: i64,
    pub(super) transport: u16,
    pub(super) network: u16,
    pub(super) service: u16,
    pub(super) version: u8,
    pub(super) start_pid: u16,
    pub(super) pmt_pid: u16,
    pub(super) pids: BTreeMap<usize, u16>,
    pub(super) programs: Vec<Service>,
    pub(super) service_type: u8,
}
fn number(s: &str) -> Result<u32> {
    if let Some(h) = s.strip_prefix("0x") {
        u32::from_str_radix(h, 16).map_err(|_| bad("invalid hexadecimal transport option"))
    } else {
        s.parse().map_err(|_| bad(format!("invalid integer: {s}")))
    }
}
fn id(v: &str) -> Result<u16> {
    u16::try_from(number(v)?)
        .ok()
        .filter(|&v| v != 0)
        .ok_or_else(|| bad("service identifier out of range"))
}
fn pid(v: &str) -> Result<u16> {
    id(v).and_then(|n| {
        if (0x20..0x1fff).contains(&n) {
            Ok(n)
        } else {
            Err(bad("reserved or invalid output PID"))
        }
    })
}
fn boolean(v: &str) -> Result<bool> {
    match v {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(bad("expected a boolean transport option")),
    }
}
fn ticks(v: &str) -> Result<i64> {
    let (s, scale) = if let Some(s) = v.strip_suffix("ms") {
        (s, 90.0)
    } else if let Some(s) = v.strip_suffix("us") {
        (s, 0.09)
    } else {
        (v.trim_end_matches('s'), 90000.0)
    };
    let n = s
        .parse::<f64>()
        .map_err(|_| bad("invalid transport duration"))?
        * scale;
    if !n.is_finite() || !(0.0..=i32::MAX as f64).contains(&n) {
        return Err(bad("transport duration out of range"));
    }
    Ok(n.round() as i64)
}
impl Options {
    pub(super) fn parse(opts: &[(String, String)]) -> Result<Self> {
        let mut o = Self {
            delay: 63000,
            copyts: false,
            avoid_negative: Some(false),
            latm: false,
            system_b: false,
            discontinuity: false,
            pat_at_frames: false,
            omit_rai: false,
            omit_video_len: true,
            pes_size: 2930,
            pcr_ms: None,
            pat_ticks: 9000,
            sdt_ticks: 45000,
            transport: 1,
            network: 0xff01,
            service: 1,
            version: 0,
            start_pid: 256,
            pmt_pid: 4096,
            pids: BTreeMap::new(),
            programs: vec![],
            service_type: 1,
        };
        for (k, v) in opts {
            match k.as_str() {
                "program" => o.programs.push(Service::parse(v, o.programs.len())?),
                "mpegts_service_type" => {
                    o.service_type = match v.as_str() {
                        "digital_tv" => 1,
                        "digital_radio" => 2,
                        "advanced_codec_digital_radio" => 10,
                        "mpeg2_digital_hdtv" => 17,
                        "advanced_codec_digital_sdtv" => 22,
                        "advanced_codec_digital_hdtv" => 25,
                        _ => u8::try_from(number(v)?)
                            .map_err(|_| bad("service type out of range"))?,
                    }
                }
                "avoid_negative_ts" => {
                    o.avoid_negative = match v.as_str() {
                        "-1" | "auto" | "1" | "make_non_negative" => Some(false),
                        "0" | "disabled" => None,
                        "2" | "make_zero" => Some(true),
                        _ => return Err(bad("invalid avoid_negative_ts mode")),
                    }
                }
                "muxdelay" => o.delay = ticks(v)?,
                "mpegts_copyts" => o.copyts = v != "-1" && boolean(v)?,
                "mpegts_transport_stream_id" => o.transport = id(v)?,
                "mpegts_original_network_id" => o.network = id(v)?,
                "mpegts_service_id" => o.service = id(v)?,
                "mpegts_start_pid" => o.start_pid = pid(v)?,
                "mpegts_pmt_start_pid" => o.pmt_pid = pid(v)?,
                "streamid" => {
                    let (i, n) = v
                        .split_once(':')
                        .ok_or_else(|| bad("streamid expects index:PID"))?;
                    o.pids.insert(number(i)? as usize, pid(n)?);
                }
                "tables_version" => {
                    let n = number(v)?;
                    if n > 31 {
                        return Err(bad("invalid table version"));
                    }
                    o.version = n as u8;
                }
                "pcr_period" => o.pcr_ms = if v == "-1" { None } else { Some(number(v)?) },
                "pat_period" => o.pat_ticks = ticks(v)?,
                "sdt_period" => o.sdt_ticks = ticks(v)?,
                "omit_video_pes_length" => o.omit_video_len = boolean(v)?,
                "pes_payload_size" => {
                    let n = number(v)? as usize;
                    if n > 65298 {
                        return Err(bad("audio PES target too large"));
                    }
                    o.pes_size = (n + 14).div_ceil(184) * 184 - 14;
                }
                "mpegts_flags" => {
                    let mut flags = v.as_str();
                    if !flags.starts_with(['+', '-']) {
                        o.latm = false;
                        o.system_b = false;
                        o.discontinuity = false;
                        o.pat_at_frames = false;
                        o.omit_rai = false;
                    }
                    while !flags.is_empty() {
                        let enabled = !flags.starts_with('-');
                        flags = flags.strip_prefix(['+', '-']).unwrap_or(flags);
                        let n = flags.find(['+', '-']).unwrap_or(flags.len());
                        match &flags[..n] {
                            "system_b" => o.system_b = enabled,
                            "latm" => o.latm = enabled,
                            "initial_discontinuity" => o.discontinuity = enabled,
                            "pat_pmt_at_frames" => o.pat_at_frames = enabled,
                            "omit_rai" => o.omit_rai = enabled,
                            "resend_headers" | "0" => {}
                            x => return Err(unsupported(format!("mpegts_flags {x}"))),
                        }
                        flags = &flags[n..];
                    }
                }
                "muxrate" if number(v)? > 1 => {
                    return Err(unsupported("constant transport mux rate"));
                }
                "mpegts_m2ts_mode" if v == "1" => return Err(unsupported("192-byte M2TS output")),
                _ => {}
            }
        }
        Ok(o)
    }
}
