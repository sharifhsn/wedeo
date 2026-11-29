//! Frame POC for AVC Annex B samples. AVI has no composition-offset table.
use super::{bad, picture_clock::Order};
use wedeo_core::Result;
use wedeo_syntax::h264::{self, NalUnitType, ParamSetStore, SliceHeaderPrefix};

pub(super) struct Avc {
    params: ParamSetStore,
    scratch: Vec<u8>,
    last_poc: i64,
    last_frame: u32,
    frame_base: i64,
}
impl Avc {
    pub fn new() -> Self {
        Self {
            params: ParamSetStore::new(),
            scratch: Vec::new(),
            last_poc: 0,
            last_frame: 0,
            frame_base: 0,
        }
    }
}
impl Order for Avc {
    fn parse(&mut self, data: &[u8]) -> Result<Option<(i32, usize, bool)>> {
        let mut picture = None;
        for item in h264::iter_annexb_nals(data) {
            let nal = item?;
            match nal.header.nal_unit_type {
                NalUnitType::Sps => {
                    self.params.parse_sps_nal(nal.raw)?;
                }
                NalUnitType::Pps => {
                    self.params.parse_pps_nal(nal.raw)?;
                }
                ty if ty.has_slice_header() => {
                    let h = SliceHeaderPrefix::parse_nal(nal.raw, &self.params, &mut self.scratch)?;
                    if h.first_mb_in_slice != 0 {
                        continue;
                    }
                    if picture.is_some() {
                        return Err(bad("multiple AVC pictures in one AVI chunk"));
                    }
                    let id = h
                        .pic_id
                        .ok_or_else(|| bad("missing AVC picture identity"))?;
                    if id.field_pic_flag {
                        return Err(wedeo_core::Error::unsupported(
                            "avi/avc",
                            "separately stored fields need a field clock",
                        ));
                    }
                    let s = self
                        .params
                        .pps(h.pps_id)
                        .and_then(|p| self.params.sps(p.sps_id))
                        .ok_or_else(|| bad("missing active AVC SPS"))?;
                    let key = ty == NalUnitType::IdrSlice;
                    if key {
                        self.frame_base = 0;
                        self.last_poc = 0;
                        self.last_frame = 0;
                    }
                    if id.frame_num < self.last_frame {
                        self.frame_base += 1i64 << s.log2_max_frame_num;
                    }
                    let non_ref = h.nal_ref_idc == 0;
                    let absolute = self.frame_base + i64::from(id.frame_num);
                    let poc = match id.pic_order_cnt_type {
                        0 => {
                            let range = 1i64 << s.log2_max_pic_order_cnt_lsb;
                            let lsb = i64::from(id.pic_order_cnt_lsb);
                            let prev = self.last_poc.rem_euclid(range);
                            let wrap = if lsb < prev && prev - lsb >= range / 2 {
                                range
                            } else if lsb > prev && lsb - prev > range / 2 {
                                -range
                            } else {
                                0
                            };
                            let top = self.last_poc - prev + wrap + lsb;
                            if !non_ref {
                                self.last_poc = top;
                            }
                            top + i64::from(id.delta_pic_order_cnt_bottom.min(0))
                        }
                        1 => {
                            let index = (absolute - i64::from(non_ref)).max(0);
                            let offsets = &s.offset_for_ref_frame;
                            let mut expected = 0;
                            if index > 0 && !offsets.is_empty() {
                                let len = offsets.len() as i64;
                                expected = (index - 1) / len
                                    * offsets.iter().map(|&x| i64::from(x)).sum::<i64>()
                                    + offsets[..=((index - 1) % len) as usize]
                                        .iter()
                                        .map(|&x| i64::from(x))
                                        .sum::<i64>();
                            }
                            if non_ref {
                                expected += i64::from(s.offset_for_non_ref_pic);
                            }
                            expected
                                + i64::from(id.delta_pic_order_cnt[0])
                                + (i64::from(s.offset_for_top_to_bottom_field)
                                    + i64::from(id.delta_pic_order_cnt[1]))
                                .min(0)
                        }
                        2 => 2 * absolute - i64::from(non_ref),
                        _ => return Err(bad("unknown AVC picture order mode")),
                    };
                    self.last_frame = id.frame_num;
                    let depth = if s.vui.bitstream_restriction_flag {
                        s.num_reorder_frames.clamp(0, 16) as usize
                    } else if h.slice_type == 1 {
                        1
                    } else {
                        0
                    };
                    picture = Some((i32::try_from(poc).map_err(bad)?, depth, key));
                }
                _ => (),
            }
        }
        Ok(picture)
    }
}
