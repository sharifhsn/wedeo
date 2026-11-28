//! FFmpeg MOV fragment cutting rules (movenc.c). Durations are microseconds
//! at the output stream clock; size limits count compressed media bytes.
use super::Mp4Muxer;
use wedeo_core::{ByteSink, Error, Rational, Result, Rounding, rescale_q_rnd};

#[derive(Default, Clone, Copy)]
pub struct FragmentPolicy {
    max_us: u32,
    min_us: u32,
    bytes: u32,
    flags: u8,
    pub(super) separate_origins: bool,
    pub(super) omit_edits: bool,
    pub(super) timestamp_mode: wedeo_core::AvoidNegativeTs,
}

const FASTSTART: u8 = 1;
const EMPTY: u8 = 2;
const KEY: u8 = 4;
const EVERY: u8 = 8;
const DELAY: u8 = 16;

impl FragmentPolicy {
    pub fn parse(options: &[(String, String)]) -> Result<Option<Self>> {
        let mut policy = Self::default();
        let mut edit_lists = None;

        for (key, value) in options {
            match key.as_str() {
                "frag_duration" => policy.max_us = integer(key, value)?,
                "min_frag_duration" => policy.min_us = integer(key, value)?,
                "frag_size" => policy.bytes = integer(key, value)?,
                "use_editlist" => {
                    edit_lists = match value.to_ascii_lowercase().as_str() {
                        "true" | "y" | "yes" | "enable" | "enabled" | "on" => Some(true),
                        "" | "false" | "n" | "no" | "disable" | "disabled" | "off" => Some(false),
                        "auto" if value == "auto" => None,
                        _ => match value.trim_start().parse::<i32>() {
                            Ok(-1) => None,
                            Ok(0) => Some(false),
                            Ok(1) => Some(true),
                            _ => {
                                return Err(Error::invalid_argument(
                                    "mp4",
                                    "invalid use_editlist value",
                                ));
                            }
                        },
                    }
                }
                "avoid_negative_ts" => {
                    policy.timestamp_mode = wedeo_core::AvoidNegativeTs::parse(value)?;
                }
                "movflags" => {
                    let mut rest = value.as_str();
                    if !rest.starts_with(['+', '-']) {
                        policy.flags = 0;
                    }
                    while !rest.is_empty() {
                        let remove = rest.starts_with('-');
                        rest = rest.strip_prefix(['+', '-']).unwrap_or(rest);
                        let n = rest.find(['+', '-']).unwrap_or(rest.len());
                        let bit = match &rest[..n] {
                            "faststart" => FASTSTART,
                            "empty_moov" => EMPTY,
                            "frag_keyframe" => KEY,
                            "frag_every_frame" => EVERY,
                            "delay_moov" => DELAY,
                            _ => 0,
                        };
                        if remove {
                            policy.flags &= !bit;
                        } else {
                            policy.flags |= bit;
                        }
                        rest = &rest[n..];
                    }
                }
                _ => {}
            }
        }
        policy.omit_edits = edit_lists == Some(false);
        policy.separate_origins = !matches!(
            policy.timestamp_mode,
            wedeo_core::AvoidNegativeTs::Auto | wedeo_core::AvoidNegativeTs::MakeZero
        ) || edit_lists.unwrap_or(policy.flags & DELAY != 0);
        Ok((policy.timestamp_mode != wedeo_core::AvoidNegativeTs::Auto
            || policy.omit_edits
            || policy.flags != 0
            || policy.max_us != 0
            || policy.min_us != 0
            || policy.bytes != 0)
            .then_some(policy))
    }

    pub fn shifts_origin(self) -> bool {
        matches!(
            self.timestamp_mode,
            wedeo_core::AvoidNegativeTs::MakeZero | wedeo_core::AvoidNegativeTs::MakeNonNegative
        )
    }

    pub fn writes_edits(self) -> bool {
        !self.omit_edits
    }

    pub fn open(self, sink: Box<dyn ByteSink>, quicktime: bool) -> Mp4Muxer {
        let fragmented = self.max_us != 0
            || self.bytes != 0
            || self.flags & (EMPTY | KEY | EVERY | DELAY) != 0
            || (self.flags & FASTSTART == 0 && !sink.is_seekable());
        let mut muxer = Mp4Muxer::with_fragmentation(sink, quicktime, fragmented);
        muxer.policy = self;
        muxer
    }

    /// movenc starts each track at zero without an edit list. With make_zero,
    /// a later track carries the common clock offset in its first sample.
    pub(super) fn first_sample_lead(
        self,
        first: i64,
        tb: Rational,
        origin: Option<(i64, Rational)>,
    ) -> Result<u32> {
        let Some((at, clock)) = origin.filter(|_| !self.separate_origins) else {
            return Ok(0);
        };
        u32::try_from(
            first
                .saturating_sub(rescale_q_rnd(at, clock, tb, Rounding::Down, false))
                .max(0),
        )
        .map_err(|_| Error::invalid_data("mp4", "initial sample delay exceeds 32-bit duration"))
    }

    pub(super) fn indexed_first(self) -> bool {
        self.flags & (EMPTY | DELAY) == 0
            && (self.max_us != 0 || self.bytes != 0 || self.flags & (KEY | EVERY) != 0)
    }

    pub(super) fn empty_init(self) -> bool {
        self.flags & (EMPTY | DELAY) != 0
    }

    pub(super) fn delayed(self) -> bool {
        self.flags & DELAY != 0
    }

    pub(super) fn automatic(self) -> bool {
        self.max_us == 0 && self.bytes == 0 && self.flags & EVERY == 0
    }

    pub(super) fn needs_clock(self) -> bool {
        self.max_us != 0 || self.min_us != 0
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn needs_spool(self) -> bool {
        self.min_us != 0
            || self.delayed()
            || self.indexed_first()
            || (self.flags & EVERY == 0
                && (self.bytes > 1_048_576 || self.bytes == 0 && self.max_us != 0))
    }

    pub(super) fn cut(
        self,
        elapsed_us: i64,
        accumulated: usize,
        incoming: usize,
        key: bool,
        track_has_data: bool,
    ) -> bool {
        if accumulated == 0 || elapsed_us < i64::from(self.min_us) {
            return false;
        }
        let automatic = self.automatic();
        (self.max_us != 0 && elapsed_us >= i64::from(self.max_us))
            || (self.bytes != 0 && accumulated.saturating_add(incoming) >= self.bytes as usize)
            || self.flags & EVERY != 0
            || (key
                && ((self.flags & KEY != 0 && track_has_data)
                    || (automatic && self.flags & KEY == 0)))
            || (automatic && accumulated >= 1_048_576)
    }
}

fn integer(key: &str, value: &str) -> Result<u32> {
    let bad = || {
        Error::invalid_argument(
            "mp4/muxer",
            format!("{key} needs a nonnegative 32-bit integer"),
        )
    };
    let s = value.trim();
    let n = if let Some(hex) = s.strip_prefix("0x") {
        u32::from_str_radix(hex, 16).map_err(|_| bad())? as f64
    } else {
        let (s, bits) = s.strip_suffix('B').map_or((s, 1.), |v| (v, 8.));
        let (v, base) = s.strip_suffix('i').map_or((s, 1000f64), |v| (v, 1024.));
        let (v, exp) = match v.as_bytes().last() {
            Some(b'K' | b'k') => (&v[..v.len() - 1], 1),
            Some(b'M') => (&v[..v.len() - 1], 2),
            Some(b'G') => (&v[..v.len() - 1], 3),
            _ if base == 1024. => return Err(bad()),
            _ => (v, 0),
        };
        v.parse::<f64>().map_err(|_| bad())? * base.powi(exp) * bits
    };
    if !(0.0..=f64::from(i32::MAX)).contains(&n) {
        return Err(bad());
    }
    Ok(n.round_ties_even() as u32)
}
