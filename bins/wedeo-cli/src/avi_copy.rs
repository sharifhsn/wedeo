//! Recover presentation timestamps for packet-copying reordered AVI video.
//! An anchor is displayed after its following B-VOPs. Keep that bounded
//! group in decode order until the next anchor supplies the missing PTS.
use std::any::Any;
use wedeo::core::*;
use wedeo::graph::{GraphItem, GraphNode, PacketContract, PortContract};
use wedeo::syntax::mpeg4::{PackedVops, picture_type};

pub(crate) struct AviVisualCopy {
    recover_clock: bool,
    port: [PortContract; 1],
    unpack: PackedVops,
    group: Vec<Packet>,
    bytes: usize,
}
impl AviVisualCopy {
    pub fn new(contract: PacketContract, recover_clock: bool) -> Self {
        Self {
            recover_clock,
            port: [PortContract::Packet(contract)],
            unpack: PackedVops::default(),
            group: Vec::new(),
            bytes: 0,
        }
    }
    fn release(&mut self, pts: Timestamp) -> Vec<(usize, GraphItem)> {
        if let Some(anchor) = self.group.first_mut() {
            anchor.pts = pts;
        }
        self.bytes = 0;
        self.group
            .drain(..)
            .map(|p| (0, GraphItem::Packet(p)))
            .collect()
    }
}
impl GraphNode for AviVisualCopy {
    fn name(&self) -> &str {
        "avi_mpeg4_presentation"
    }
    fn input_contracts(&self) -> &[PortContract] {
        &self.port
    }
    fn output_contracts(&self) -> &[PortContract] {
        &self.port
    }
    fn process(
        &mut self,
        _: usize,
        item: GraphItem,
        _: &BufferPool,
    ) -> Result<Vec<(usize, GraphItem)>> {
        let GraphItem::Packet(mut p) = item else {
            return Err(Error::invalid_data("avi/mpeg4", "expected a packet"));
        };
        p.data = self.unpack.next(&p.data)?;
        if let Some(offset) = wedeo::syntax::mpeg4::packed_marker(p.data.data()) {
            let mut bytes = p.data.data().to_vec();
            bytes[offset] = 0;
            p.data = Buffer::from_slice(&bytes);
        }
        if !self.recover_clock {
            return Ok(vec![(0, GraphItem::Packet(p))]);
        }
        let kind = picture_type(p.data.data());
        let mut out = Vec::new();
        if kind != Some(2) {
            out = self.release(p.dts);
            if p.pts.is_known() {
                out.push((0, GraphItem::Packet(p)));
                return Ok(out);
            }
        } else {
            p.pts = p.dts;
            if self.group.is_empty() {
                return Ok(vec![(0, GraphItem::Packet(p))]);
            }
        }
        if self.group.len() >= 512 || self.bytes.saturating_add(p.data.len()) > 128 * 1024 * 1024 {
            return Err(Error::invalid_data("avi/mpeg4", "unbounded anchor group"));
        }
        p.flags.set(PacketFlags::KEY, kind == Some(0));
        self.bytes += p.data.len();
        self.group.push(p);
        Ok(out)
    }
    fn flush(&mut self, _: &BufferPool) -> Result<Vec<(usize, GraphItem)>> {
        self.unpack.finish();
        let end = self
            .group
            .last()
            .and_then(|p| p.dts.checked_add(p.duration))
            .unwrap_or(Timestamp::NONE);
        Ok(self.release(end))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
