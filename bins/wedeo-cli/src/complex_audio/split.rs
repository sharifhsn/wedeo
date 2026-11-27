//! One forward reader per shared source. Each outlet retains references only to
//! the packets or decoded blocks it has yet to consume.
use super::*;
use std::sync::Mutex;

enum Reader {
    Audio(Box<GraphStream>, VecDeque<GraphItem>),
    Packets(Box<dyn Demuxer>),
}

impl Reader {
    fn next(&mut self) -> Result<RecvStatus<GraphItem>> {
        match self {
            Self::Packets(demux) => Ok(match demux.read_packet()? {
                RecvStatus::Ready(packet) => RecvStatus::Ready(GraphItem::Packet(packet)),
                RecvStatus::NeedMore => RecvStatus::NeedMore,
                RecvStatus::Eof => RecvStatus::Eof,
            }),
            Self::Audio(stream, batch) => {
                if batch.is_empty()
                    && let Some(items) = stream.next_batch()?
                {
                    *batch = items.into();
                }
                Ok(batch.pop_front().map_or(RecvStatus::Eof, RecvStatus::Ready))
            }
        }
    }

    fn health(&self) -> StreamHealth {
        match self {
            Self::Packets(demux) => demux.health().clone(),
            Self::Audio(stream, _) => stream.health(),
        }
    }
}

struct Lane {
    tracks: Vec<TrackId>,
    pending: VecDeque<(usize, GraphItem)>,
}

struct Shared {
    source: Reader,
    lanes: Vec<Option<Lane>>,
    eof: bool,
}

pub(super) struct Source(Arc<Mutex<Shared>>);

impl Source {
    fn new(source: Reader) -> Self {
        Self(Arc::new(Mutex::new(Shared {
            source,
            lanes: Vec::new(),
            eof: false,
        })))
    }

    pub fn packets(demux: Box<dyn Demuxer>) -> Self {
        Self::new(Reader::Packets(demux))
    }

    pub fn connect(
        &self,
        builder: &mut GraphBuilder,
        tracks: Vec<TrackId>,
        out: Vec<PortContract>,
    ) -> Result<NodeId> {
        let mut shared = self
            .0
            .lock()
            .map_err(|_| bad("shared source lock poisoned"))?;
        let index = shared.lanes.len();
        shared.lanes.push(Some(Lane {
            tracks,
            pending: VecDeque::new(),
        }));
        Ok(builder.add_node(Box::new(Output {
            shared: Arc::clone(&self.0),
            index,
            out,
            health: StreamHealth::new(),
        })))
    }
}

struct Output {
    shared: Arc<Mutex<Shared>>,
    index: usize,
    out: Vec<PortContract>,
    health: StreamHealth,
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Ok(mut shared) = self.shared.lock() {
            shared.lanes[self.index] = None;
        }
    }
}

impl GraphNode for Output {
    fn name(&self) -> &str {
        if matches!(self.out[0], PortContract::Packet(_)) {
            "mapped packet source"
        } else {
            "asplit"
        }
    }
    fn input_contracts(&self) -> &[PortContract] {
        &[]
    }
    fn output_contracts(&self) -> &[PortContract] {
        &self.out
    }
    fn process(
        &mut self,
        _: usize,
        _: GraphItem,
        _: &BufferPool,
    ) -> Result<Vec<(usize, GraphItem)>> {
        Err(bad("cannot push to a shared source"))
    }
    fn pull(&mut self, _: &BufferPool) -> Result<RecvStatus<(usize, GraphItem)>> {
        let mut s = self
            .shared
            .lock()
            .map_err(|_| bad("shared source lock poisoned"))?;
        if let Some(item) = s.lanes[self.index]
            .as_mut()
            .and_then(|l| l.pending.pop_front())
        {
            return Ok(RecvStatus::Ready(item));
        }
        while !s.eof {
            let item = match s.source.next()? {
                RecvStatus::Ready(item) => item,
                RecvStatus::NeedMore => return Ok(RecvStatus::NeedMore),
                RecvStatus::Eof => {
                    s.eof = true;
                    self.health = s.source.health();
                    break;
                }
            };
            let track = match &item {
                GraphItem::Packet(p) => Some(p.track_id),
                _ => None,
            };
            let mut wanted = None;
            for (index, lane) in s.lanes.iter_mut().enumerate() {
                let Some(lane) = lane else { continue };
                let port = match track {
                    None => Some(0),
                    Some(track) => lane.tracks.iter().position(|&id| id == track),
                };
                if let Some(port) = port {
                    if index == self.index {
                        wanted = Some(port);
                    } else {
                        lane.pending.push_back((port, item.clone()));
                    }
                }
            }
            if let Some(port) = wanted {
                return Ok(RecvStatus::Ready((port, item)));
            }
        }
        Ok(RecvStatus::Eof)
    }
    fn flush(&mut self, _: &BufferPool) -> Result<Vec<(usize, GraphItem)>> {
        Ok(vec![])
    }
    fn health(&self) -> Option<&StreamHealth> {
        Some(&self.health)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(super) fn branches(
    branch: Branch,
    n: usize,
    pool: &Arc<BufferPool>,
    strict: bool,
) -> Result<Vec<Option<Branch>>> {
    let mut params = branch.params.clone();
    let c = contract(&params);
    params.format = c.format;
    let stream = branch.compile(&c, pool, strict)?;
    let source = Source::new(Reader::Audio(Box::new(stream), VecDeque::new()));
    (0..n)
        .map(|_| {
            let mut builder = GraphBuilder::new();
            let node = source.connect(
                &mut builder,
                Vec::new(),
                vec![PortContract::Audio(c.clone())],
            )?;
            Ok(Some(Branch {
                builder,
                node,
                params: params.clone(),
            }))
        })
        .collect()
}
