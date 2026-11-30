//! Select the active SPS and VPS using the PPS named by the first slice.
//! Parameter sets may precede their first use by several access units.
use super::*;
use oxideav_h265::{BitReader, SeqParameterSet, hvcc::nal_unit_from_coded, vps::HevcVps};
use wedeo_core::{Rational, Rounding, reduce, rescale_q_rnd};

#[derive(Debug)]
pub(super) struct Parameters {
    vps: [Option<Rational>; 16],
    sps: [Option<(u8, VideoStreamParams)>; 16],
    pps: [Option<u8>; 64],
    pub(super) rate: Rational,
    active_sps: Option<u8>,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            vps: [None; 16],
            sps: std::array::from_fn(|_| None),
            pps: [None; 64],
            rate: Rational::new(0, 1),
            active_sps: None,
        }
    }
}

fn rate(scale: u32, tick: u32) -> Option<Rational> {
    if scale == 0 || tick == 0 {
        return None;
    }
    let (num, den, _) = reduce(i64::from(scale), i64::from(tick), 1 << 30);
    Some(Rational::new(num, den))
}

impl Parameters {
    fn sps(&mut self, raw: &[u8]) -> Option<VideoStreamParams> {
        let nal = nal_unit_from_coded(raw).ok()?;
        let sps = SeqParameterSet::parse(&nal.rbsp).ok()?;
        let g = Geometry::from_parsed(&sps).ok()?;
        let mut video = VideoStreamParams::new(g.width, g.height, g.layout);
        if let Some(t) = sps
            .vui_parameters
            .as_ref()
            .and_then(|v| v.timing_info.as_ref())
        {
            video.avg_frame_rate = rate(t.time_scale, t.num_units_in_tick).unwrap_or_default();
        }
        fill_sps_color(&sps, &mut video.color);
        *self.sps.get_mut(usize::from(sps.sps_id))? = Some((sps.vps_id, video.clone()));
        if let Some(r) = self.vps[usize::from(sps.vps_id)] {
            video.avg_frame_rate = r;
        }
        Some(video)
    }

    pub(super) fn access_unit(&mut self, unit: &[u8]) -> (Option<VideoStreamParams>, i64) {
        let mut video = None;
        for n in iter_annexb_nals(unit)
            .flatten()
            .filter(|n| n.header.nuh_layer_id == 0)
        {
            let kind = n.header.nal_unit_type;
            match kind {
                HevcNalUnitType::Vps => {
                    if let Some(v) = nal_unit_from_coded(n.raw)
                        .ok()
                        .and_then(|n| HevcVps::parse(&n.rbsp).ok())
                    {
                        self.vps[usize::from(v.vps_id)] = v
                            .timing_info
                            .and_then(|t| rate(t.time_scale, t.num_units_in_tick));
                    }
                }
                HevcNalUnitType::Sps => video = self.sps(n.raw),
                HevcNalUnitType::Pps => {
                    // Valid PPS/SPS IDs require at most 13 + 9 bits. Their
                    // Exp-Golomb codes cannot contain 16 consecutive zeroes,
                    // so emulation-prevention bytes cannot intervene.
                    let mut bits = BitReader::new(&n.raw[2..]);
                    if let (Ok(p), Ok(s)) = (bits.ue(), bits.ue())
                        && s < 16
                        && let Some(slot) = self.pps.get_mut(p as usize)
                    {
                        *slot = Some(s as u8);
                    }
                }
                k if k.is_coded_slice() => {
                    // The flags and PPS ID occupy at most the first 15 bits.
                    let mut bits = BitReader::new(&n.raw[2..]);
                    if bits.skip(1 + usize::from(k.is_irap())).is_ok()
                        && let Ok(p) = bits.ue()
                        && let Some(&Some(s)) = self.pps.get(p as usize)
                        && let Some((vps, info)) = &self.sps[usize::from(s)]
                    {
                        let selected = self.vps[usize::from(*vps)].unwrap_or(info.avg_frame_rate);
                        if selected.is_valid() {
                            self.rate = selected;
                        }
                        if video.is_some() || self.active_sps != Some(s) {
                            let mut active = info.clone();
                            active.avg_frame_rate = self.rate;
                            video = Some(active);
                        }
                        self.active_sps = Some(s);
                    }
                    break;
                }
                _ => {}
            }
        }
        let duration = rescale_q_rnd(
            1,
            if self.rate.is_valid() {
                self.rate.invert()
            } else {
                Rational::new(1, 25)
            },
            ELEMENTARY_TIME_BASE,
            Rounding::Down,
            false,
        );
        (video, duration)
    }
}
