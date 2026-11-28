//! FFmpeg limits encoded streams before drain and stream copies on the mux packet clock.
use crate::input_clock::EncoderBlockSize;
use std::any::Any;
use std::cmp::Ordering;
use std::collections::VecDeque;
use wedeo::graph::{GraphBuilder, GraphItem, GraphNode, NodeId, PortContract};
use wedeo::{BufferPool, Error, MediaUnit, Rational, Result};

#[derive(Clone, Copy)]
struct Time(i64, Rational);
impl Time {
    fn cmp(self, other: Self) -> Ordering {
        (i128::from(self.0) * i128::from(self.1.num) * i128::from(other.1.den))
            .cmp(&(i128::from(other.0) * i128::from(other.1.num) * i128::from(self.1.den)))
    }
    fn us(self) -> i64 {
        wedeo::core::rescale_q(self.0, self.1, wedeo::core::TIME_BASE_Q)
    }
}
fn end(item: &GraphItem, samples: Option<u32>) -> Option<Time> {
    let (pts, tb, duration) = match item {
        GraphItem::Unit(MediaUnit::Audio(a)) => {
            let d = wedeo::core::rescale_q(
                i64::from(samples.unwrap_or(a.nb_samples)),
                Rational::new(1, a.sample_rate as i32),
                a.time_base,
            );
            (a.pts, a.time_base, d)
        }
        GraphItem::Unit(u) => (u.pts(), u.time_base(), u.duration()),
        GraphItem::Packet(p) => (p.pts, p.time_base, p.duration),
        GraphItem::EmptyOggLink(_) => return None,
    };
    pts.get().map(|v| Time(v.saturating_add(duration), tb))
}

pub(crate) struct Link {
    pub from: (NodeId, usize),
    pub to: (NodeId, usize),
    pub contract: PortContract,
    pub limit: Option<u64>,
    pub size: EncoderBlockSize,
}
pub(crate) fn connect(
    builder: &mut GraphBuilder,
    links: Vec<Link>,
    shortest: bool,
    buffer_us: i64,
) -> Result<()> {
    let all_limiting = shortest && links.len() > 1;
    if !all_limiting && !links.iter().any(|l| l.limit.is_some()) {
        for l in links {
            builder.connect(l.from.0, l.from.1, l.to.0, l.to.1)?;
        }
        return Ok(());
    }
    let contracts = links.iter().map(|l| l.contract.clone()).collect();
    let edges: Vec<_> = links.iter().map(|l| (l.from, l.to)).collect();
    let streams = links
        .into_iter()
        .map(|l| Stream {
            limit: l.limit.or(all_limiting.then_some(u64::MAX)),
            size: l.size,
            total_samples: 0,
            blocks: 0,
            queued_samples: 0,
            done: l.limit == Some(0),
            head: None,
            items: VecDeque::new(),
        })
        .collect();
    let node = builder.add_node(Box::new(Queue {
        contracts,
        streams,
        buffer_us,
    }));
    for (i, (from, to)) in edges.into_iter().enumerate() {
        builder.connect(from.0, from.1, node, i)?;
        builder.connect(node, i, to.0, to.1)?;
    }
    Ok(())
}
struct Stream {
    limit: Option<u64>,
    size: EncoderBlockSize,
    total_samples: u64,
    blocks: u64,
    queued_samples: u64,
    done: bool,
    head: Option<Time>,
    items: VecDeque<GraphItem>,
}
impl Stream {
    fn received(&mut self, item: GraphItem) {
        if self.done || matches!(&item, GraphItem::Unit(MediaUnit::Audio(a)) if a.nb_samples == 0) {
            return;
        }
        if let Some(ts) = end(&item, None)
            && self.head.is_none_or(|h| ts.cmp(h).is_gt())
        {
            self.head = Some(ts);
        }
        if let GraphItem::Unit(MediaUnit::Audio(a)) = &item {
            self.total_samples += u64::from(a.nb_samples);
            self.queued_samples += u64::from(a.nb_samples);
        }
        if !matches!(item, GraphItem::EmptyOggLink(_)) {
            self.blocks += 1;
        }
        let count = self
            .size
            .samples()
            .map_or(self.blocks, |n| self.total_samples / n as u64);
        self.done = self.limit.is_some_and(|max| count >= max);
        self.items.push_back(item);
    }
    fn release(
        &mut self,
        port: usize,
        head: Option<Time>,
        fixed: bool,
        out: &mut Vec<(usize, GraphItem)>,
    ) -> Result<()> {
        while let Some(front) = self.items.front() {
            let size = if fixed { self.size.samples() } else { None };
            let samples = if let Some(n) = size {
                if !self.done && self.queued_samples < n as u64 {
                    break;
                }
                Some(self.queued_samples.min(n as u64) as u32)
            } else {
                None
            };
            if let Some(t) = end(front, samples)
                && head.is_none_or(|h| t.cmp(h).is_gt())
            {
                break;
            }
            let Some(mut left) = samples else {
                let item = self.items.pop_front().unwrap();
                if let GraphItem::Unit(MediaUnit::Audio(a)) = &item {
                    self.queued_samples -= u64::from(a.nb_samples);
                }
                out.push((port, item));
                continue;
            };
            while left > 0 {
                let Some(GraphItem::Unit(MediaUnit::Audio(mut a))) = self.items.pop_front() else {
                    return Err(Error::internal("frame limit", "expected queued audio"));
                };
                let take = left.min(a.nb_samples);
                if take < a.nb_samples {
                    let mut rest = a.clone();
                    let stride = a.bytes_per_plane() / a.nb_samples as usize;
                    let offset = take as usize * stride;
                    for (part, tail) in a.planes.iter_mut().zip(&mut rest.planes) {
                        *part = part.subslice(0..offset).ok_or_else(|| {
                            Error::invalid_data("frame limit", "short audio plane")
                        })?;
                        *tail = tail.subslice(offset..tail.len()).ok_or_else(|| {
                            Error::invalid_data("frame limit", "short audio plane")
                        })?;
                    }
                    let tb = Rational::new(1, a.sample_rate as i32);
                    a.nb_samples = take;
                    a.duration = wedeo::core::rescale_q(i64::from(take), tb, a.time_base);
                    rest.nb_samples -= take;
                    rest.duration =
                        wedeo::core::rescale_q(i64::from(rest.nb_samples), tb, rest.time_base);
                    rest.pts = rest
                        .pts
                        .checked_add(a.duration)
                        .unwrap_or(wedeo::Timestamp::NONE);
                    self.items
                        .push_front(GraphItem::Unit(MediaUnit::Audio(rest)));
                }
                self.queued_samples -= u64::from(take);
                left -= take;
                out.push((port, GraphItem::Unit(MediaUnit::Audio(a))));
            }
        }
        Ok(())
    }
}
struct Queue {
    buffer_us: i64,
    contracts: Vec<PortContract>,
    streams: Vec<Stream>,
}
impl Queue {
    // FFmpeg advances lagging clocks only when receive cannot release the
    // next item and the most advanced stream exceeds its buffering window.
    fn heartbeat(&mut self) -> bool {
        let Some((ahead_index, ahead)) = self
            .streams
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.head.map(|head| (i, head)))
            .max_by(|a, b| a.1.cmp(b.1))
        else {
            return false;
        };
        let stream = &self.streams[ahead_index];
        let size = stream.size.samples();
        let tail = stream.items.iter().find_map(|item| {
            let chunk = match (item, size) {
                (GraphItem::Unit(MediaUnit::Audio(a)), Some(n)) if i64::from(a.nb_samples) < n => {
                    Some(n as u32)
                }
                _ => None,
            };
            end(item, chunk)
        });
        let Some(tail) = tail else {
            return false;
        };
        if ahead.us().saturating_sub(tail.us()) < self.buffer_us {
            return false;
        }
        let beat = Time(tail.0.saturating_add(1), tail.1);
        let mut advanced = false;
        for (i, stream) in self.streams.iter_mut().enumerate() {
            if i != ahead_index && !stream.done && stream.head.is_none_or(|h| beat.cmp(h).is_gt()) {
                stream.head = Some(stream.head.map_or(beat, |h| {
                    Time(
                        wedeo::core::rescale_q(beat.0, beat.1, h.1).max(h.0.saturating_add(1)),
                        h.1,
                    )
                }));
                advanced = true;
            }
        }
        advanced
    }
    fn head(&self) -> Option<Time> {
        let mut limits = self.streams.iter().filter(|s| s.limit.is_some());
        let mut head = limits.next()?.head?;
        for stream in limits {
            let t = stream.head?;
            if t.cmp(head).is_lt() {
                head = t;
            }
        }
        Some(head)
    }
    fn drain(&mut self) -> Result<Vec<(usize, GraphItem)>> {
        let mut out = Vec::new();
        loop {
            let head = self.head();
            let stop = self
                .streams
                .iter()
                .filter(|s| s.done && s.limit.is_some())
                .filter_map(|s| s.head)
                .min_by(|a, b| a.cmp(*b));
            let multi = self.streams.len() > 1;
            for (port, s) in self.streams.iter_mut().enumerate() {
                if let (Some(last), Some(t)) = (stop, s.head)
                    && !t.cmp(last).is_lt()
                {
                    s.done = true;
                }
                s.release(port, head, multi, &mut out)?;
                if s.done && stop.is_some_and(|last| head.is_some_and(|h| !h.cmp(last).is_lt())) {
                    s.items.clear();
                    s.queued_samples = 0;
                }
            }
            if self.streams.iter().all(|s| s.done) || !self.heartbeat() {
                break;
            }
        }
        Ok(out)
    }
}
impl GraphNode for Queue {
    fn name(&self) -> &str {
        "frame limit"
    }
    fn input_contracts(&self) -> &[PortContract] {
        &self.contracts
    }
    fn output_contracts(&self) -> &[PortContract] {
        &self.contracts
    }
    fn input_finished(&self) -> Option<bool> {
        Some(self.streams.iter().any(|s| s.limit == Some(0)) || self.streams.iter().all(|s| s.done))
    }
    fn process(
        &mut self,
        port: usize,
        item: GraphItem,
        _: &BufferPool,
    ) -> Result<Vec<(usize, GraphItem)>> {
        self.streams[port].received(item);
        self.drain()
    }
    fn needs_port_eof(&self) -> bool {
        self.streams.len() > 1
    }
    fn finish_port(&mut self, port: usize) -> Result<Vec<(usize, GraphItem)>> {
        self.streams[port].done = true;
        self.drain()
    }
    fn flush(&mut self, _: &BufferPool) -> Result<Vec<(usize, GraphItem)>> {
        for s in &mut self.streams {
            s.done = true;
        }
        self.drain()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
