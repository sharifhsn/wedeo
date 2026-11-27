//! Pull one decoded stream and retain references to its blocks for each live output.
use super::*;
use std::sync::Mutex;

struct Shared {
    stream: GraphStream,
    queues: Vec<Option<VecDeque<GraphItem>>>,
    eof: bool,
}

struct Output {
    shared: Arc<Mutex<Shared>>,
    index: usize,
    out: [PortContract; 1],
    health: StreamHealth,
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Ok(mut shared) = self.shared.lock() {
            shared.queues[self.index] = None;
        }
    }
}

impl GraphNode for Output {
    fn name(&self) -> &str {
        "asplit"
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
        Err(bad("cannot push to a split branch source"))
    }
    fn pull(&mut self, _: &BufferPool) -> Result<RecvStatus<(usize, GraphItem)>> {
        let mut s = self
            .shared
            .lock()
            .map_err(|_| bad("split stream lock poisoned"))?;
        loop {
            if let Some(item) = s.queues[self.index].as_mut().and_then(VecDeque::pop_front) {
                return Ok(RecvStatus::Ready((0, item)));
            }
            if s.eof {
                return Ok(RecvStatus::Eof);
            }
            if let Some(batch) = s.stream.next_batch()? {
                for queue in s.queues.iter_mut().flatten() {
                    queue.extend(batch.iter().cloned());
                }
            } else {
                s.eof = true;
                self.health = s.stream.health();
            }
        }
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
    let shared = Arc::new(Mutex::new(Shared {
        stream,
        queues: (0..n).map(|_| Some(VecDeque::new())).collect(),
        eof: false,
    }));
    Ok((0..n)
        .map(|index| {
            let mut builder = GraphBuilder::new();
            let node = builder.add_node(Box::new(Output {
                shared: Arc::clone(&shared),
                index,
                out: [PortContract::Audio(c.clone())],
                health: StreamHealth::new(),
            }));
            Some(Branch {
                builder,
                node,
                params: params.clone(),
            })
        })
        .collect())
}
