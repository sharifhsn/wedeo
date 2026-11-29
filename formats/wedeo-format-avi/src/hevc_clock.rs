//! Derive HEVC picture order from its active parameter sets and first slice.
use super::{bad, picture_clock::Order};
use oxideav_h265::{NalKind, PicParameterSet, PocState, SeqParameterSet, SliceSegmentHeader};
use std::collections::BTreeMap;
use wedeo_core::{BitReader, Result};
use wedeo_syntax::hevc::iter_annexb_nals;
#[derive(Default)]
pub(super) struct Hevc {
    sps: BTreeMap<u8, SeqParameterSet>,
    pps: BTreeMap<u8, PicParameterSet>,
    poc: PocState,
    seen: bool,
}
impl Order for Hevc {
    fn parse(&mut self, data: &[u8]) -> Result<Option<(i32, usize, bool)>> {
        let mut picture = None;
        for n in iter_annexb_nals(data) {
            let n = n?;
            if n.header.nuh_layer_id != 0 {
                return Err(bad("layered HEVC AVI"));
            }
            let typ = n.header.nal_unit_type.code();
            let kind = NalKind::new(typ);
            if !matches!(typ, 32..=34)
                && (!kind.is_vcl() || n.raw.get(2).is_none_or(|b| b & 128 == 0))
            {
                continue;
            }
            let nal = oxideav_h265::hvcc::nal_unit_from_coded(n.raw).map_err(bad)?;
            match typ {
                33 => {
                    let s = SeqParameterSet::parse(&nal.rbsp).map_err(bad)?;
                    self.sps.insert(s.sps_id, s);
                }
                34 => {
                    let p = PicParameterSet::parse(&nal.rbsp).map_err(bad)?;
                    self.pps.insert(p.pps_id, p);
                }
                0..=31 => {
                    if picture.is_some() {
                        return Err(bad("multiple HEVC pictures in one AVI chunk"));
                    }
                    let mut bits = BitReader::new(&nal.rbsp);
                    bits.skip_bits(if kind.is_irap() { 2 } else { 1 })?;
                    let pps_id = u8::try_from(bits.read_ue()?).map_err(bad)?;
                    let p = self
                        .pps
                        .get(&pps_id)
                        .ok_or_else(|| bad("HEVC slice has no PPS"))?;
                    let s = self
                        .sps
                        .get(&p.sps_id)
                        .ok_or_else(|| bad("HEVC slice has no SPS"))?;
                    let sh = SliceSegmentHeader::parse(&nal.rbsp, typ, s, p).map_err(bad)?;
                    if !sh.pic_output_flag {
                        return Err(bad("HEVC AVI picture has no presentation slot"));
                    }
                    let reset = kind.is_idr() || kind.is_bla() || (!self.seen && kind.is_irap());
                    let order = self
                        .poc
                        .decode_picture_poc(
                            kind,
                            n.header.nuh_temporal_id_plus1 - 1,
                            reset,
                            sh.slice_pic_order_cnt_lsb.unwrap_or(0),
                            1u32 << (s.log2_max_pic_order_cnt_lsb_minus4 + 4),
                        )
                        .val;
                    let depth = s.sub_layer_ordering_info[usize::from(s.max_sub_layers_minus1)]
                        .max_num_reorder_pics as usize;
                    if depth > 16 {
                        return Err(bad("unsupported HEVC reorder depth"));
                    }
                    picture = Some((order, depth, reset));
                    self.seen = true;
                }
                _ => (),
            }
        }
        Ok(picture)
    }
}
