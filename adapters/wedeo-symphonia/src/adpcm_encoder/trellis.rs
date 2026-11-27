//! Bounded beam search from libavcodec/adpcmenc.c. Heap iteration order,
//! tie handling and 128-sample traceback boundaries affect the output bytes.
use super::{ADAPT, ima_step};
use crate::ima::STEPS;
use wedeo_core::{Error, Result};

#[derive(Clone, Copy)]
struct Node {
    cost: u32,
    path: usize,
    sample: i32,
    step: i32,
}
struct Link {
    prev: usize,
    code: u8,
}
pub(super) struct Search {
    width: usize,
    seen: Vec<u8>,
    nodes: Vec<Node>,
    next: Vec<Node>,
    paths: Vec<Link>,
}
impl Search {
    pub fn new(depth: u8) -> Result<Self> {
        if !(1..=16).contains(&depth) {
            return Err(Error::invalid_argument(
                "adpcm",
                "trellis depth must be in 0..=16",
            ));
        }
        Ok(Self {
            width: 1 << depth,
            seen: vec![255; 65536],
            nodes: Vec::new(),
            next: Vec::new(),
            paths: Vec::new(),
        })
    }
    pub fn encode(
        &mut self,
        samples: impl ExactSizeIterator<Item = i16>,
        start: i32,
        step: i32,
        ms: bool,
    ) -> Result<(Vec<u8>, i32, i32)> {
        self.seen.fill(255);
        self.nodes.clear();
        self.paths.clear();
        self.nodes.push(Node {
            cost: 0,
            path: 0,
            sample: start,
            step,
        });
        let mut codes = vec![0; samples.len()];
        let mut generation = 0;
        let mut frozen = 0;
        for (i, x) in samples.enumerate() {
            self.next.clear();
            let mut slot = 0;
            let x = i32::from(x);
            for (rank, parent) in self.nodes.iter().copied().enumerate() {
                let range = i32::from(rank < self.width / 2);
                let (lo, hi) = if ms {
                    let center = (x - parent.sample) / parent.step;
                    ((center - range).clamp(-8, 6), (center + range).clamp(-7, 7))
                } else {
                    let center = (x - parent.sample) * 4 / STEPS[parent.step as usize];
                    let lo = (center - range).clamp(-7, 6);
                    let hi = (center + range).clamp(-6, 7);
                    (lo - i32::from(lo <= 0), hi - i32::from(hi < 0))
                };
                for v in lo..=hi {
                    let (code, sample, step) = if ms {
                        let code = (v & 15) as u8;
                        (
                            code,
                            (parent.sample + v * parent.step).clamp(-32768, 32767),
                            ((ADAPT[code as usize] * parent.step) >> 8).max(16),
                        )
                    } else {
                        let code = if v < 0 { 7 - v } else { v } as u8;
                        let (sample, step) = ima_step(parent.sample, parent.step as usize, code);
                        (code, sample, step as i32)
                    };
                    let Some(cost) = parent.cost.checked_add((x - sample).unsigned_abs().pow(2))
                    else {
                        continue;
                    };
                    let seen = &mut self.seen[sample as u16 as usize];
                    if *seen == generation {
                        continue;
                    }
                    let mut pos = if slot < self.width {
                        slot
                    } else {
                        self.width / 2 + (slot & (self.width / 2 - 1))
                    };
                    if pos < self.next.len() && self.next[pos].cost < cost {
                        continue;
                    }
                    *seen = generation;
                    slot += 1;
                    let link = Link {
                        prev: parent.path,
                        code,
                    };
                    let path = if pos == self.next.len() {
                        let path = self.paths.len();
                        self.paths.push(link);
                        path
                    } else {
                        let path = self.next[pos].path;
                        self.paths[path] = link;
                        path
                    };
                    let node = Node {
                        cost,
                        path,
                        sample,
                        step,
                    };
                    if pos == self.next.len() {
                        self.next.push(node);
                    } else {
                        self.next[pos] = node;
                    }
                    while pos > 0 {
                        let above = (pos - 1) / 2;
                        if self.next[above].cost <= cost {
                            break;
                        }
                        self.next.swap(above, pos);
                        pos = above;
                    }
                }
            }
            std::mem::swap(&mut self.nodes, &mut self.next);
            let best = self
                .nodes
                .first()
                .copied()
                .ok_or_else(|| Error::invalid_data("adpcm", "no representable trellis path"))?;
            if best.cost > 1 << 28 {
                for node in &mut self.nodes {
                    node.cost -= best.cost;
                }
            }
            generation += 1;
            if generation == 255 {
                generation = 0;
                self.seen.fill(255);
            }
            if i + 1 - frozen == 128 || i + 1 == codes.len() {
                let mut path = best.path;
                for output in codes[frozen..=i].iter_mut().rev() {
                    let link = &self.paths[path];
                    *output = link.code;
                    path = link.prev;
                }
                frozen = i + 1;
                self.paths.clear();
                self.nodes.truncate(1);
                self.nodes[0].path = 0;
            }
        }
        Ok((codes, self.nodes[0].sample, self.nodes[0].step))
    }
}
