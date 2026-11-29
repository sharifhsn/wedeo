//! Timestamp AVI NAL samples by presentation order, preserving compressed decode order.
use super::bad;
use std::collections::VecDeque;
use wedeo_core::{CodecId, Packet, Result, Timestamp};
pub(super) trait Order: Send {
    fn parse(&mut self, data: &[u8]) -> Result<Option<(i32, usize, bool)>>;
}
struct Entry {
    p: Packet,
    order: i32,
}
pub(super) struct Clock {
    parser: Box<dyn Order>,
    queue: VecDeque<Entry>,
    next: Option<i64>,
    last_dts: Option<i64>,
    interval: i64,
    bytes: usize,
}
impl Clock {
    pub fn new(codec: CodecId, config: &[u8]) -> Result<Self> {
        let mut parser: Box<dyn Order> = match codec {
            CodecId::H264 => Box::new(super::avc_clock::Avc::new()),
            #[cfg(feature = "hevc")]
            CodecId::Hevc => Box::<super::hevc_clock::Hevc>::default(),
            _ => return Err(bad("unsupported AVI picture clock")),
        };
        parser.parse(config)?;
        Ok(Self {
            parser,
            queue: VecDeque::new(),
            next: None,
            last_dts: None,
            interval: 0,
            bytes: 0,
        })
    }
    fn assign(&mut self, pts: i64) -> Result<()> {
        let entry = self
            .queue
            .iter_mut()
            .filter(|e| e.p.pts.is_none())
            .min_by_key(|e| e.order)
            .ok_or_else(|| bad("missing video display slot"))?;
        entry.p.duration = self.interval.max(entry.p.duration);
        entry.p.pts = Timestamp::new(pts);
        self.next = Some(
            pts.checked_add(entry.p.duration)
                .ok_or_else(|| bad("AVI presentation time overflow"))?,
        );
        Ok(())
    }
    fn release(&mut self, out: &mut VecDeque<Packet>) {
        while self.queue.front().is_some_and(|e| e.p.pts.is_known()) {
            let entry = self.queue.pop_front().expect("checked front");
            self.bytes -= entry.p.data.len();
            out.push_back(entry.p);
        }
    }
    pub fn drain(&mut self, out: &mut VecDeque<Packet>) -> Result<()> {
        let initial = self.queue.front().and_then(|e| e.p.dts.get()).unwrap_or(0);
        while self.queue.iter().any(|e| e.p.pts.is_none()) {
            self.assign(self.next.unwrap_or(initial))?;
        }
        self.release(out);
        Ok(())
    }
    pub fn push(&mut self, mut p: Packet, out: &mut VecDeque<Packet>) -> Result<()> {
        let Some((order, depth, reset)) = self.parser.parse(p.data.data())? else {
            return Err(bad("AVI chunk contains no picture"));
        };
        if reset {
            self.drain(out)?;
        }
        let dts = p.dts.get().ok_or_else(|| bad("missing AVI decode clock"))?;
        if let Some(last) = self.last_dts
            && dts > last
        {
            self.interval = dts - last;
        }
        self.last_dts = Some(dts);
        p.pts = Timestamp::NONE;
        self.bytes = self.bytes.saturating_add(p.data.len());
        if self.queue.len() >= 64 || self.bytes > 128 * 1024 * 1024 {
            return Err(bad("unbounded video reorder queue"));
        }
        self.queue.push_back(Entry { p, order });
        if self.queue.iter().filter(|e| e.p.pts.is_none()).count() > depth {
            self.assign(dts)?;
        }
        self.release(out);
        Ok(())
    }
}
