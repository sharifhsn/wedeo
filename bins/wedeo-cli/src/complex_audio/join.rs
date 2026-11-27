use super::*;
use wedeo::graph::envelope::{Curve, blend};
#[derive(Clone, Copy)]
pub(super) enum MergeLayout {
    Legacy,
    Normal,
    Reset,
}
pub(super) enum Mode {
    Concat,
    Mix(MixSettings),
    Crossfade(Crossfade),
    Merge {
        layout: MergeLayout,
        route: Vec<(usize, usize)>,
    },
}
impl Mode {
    pub(super) fn parse(name: &str, args: &str) -> Result<(usize, Option<Self>)> {
        let count = |s: &str| {
            s.parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| bad("expected a positive input count"))
        };
        let (n, mode) = match name {
            "concat" => {
                let p = audio_filters::options(args, &["n", "v", "a"], &["n", "v", "a"])?;
                if p.get("v") != Some(&"0") || p.get("a") != Some(&"1") {
                    return Err(bad("audio concat requires v=0:a=1"));
                }
                (count(p.get("n").copied().unwrap_or("2"))?, Self::Concat)
            }
            "amix" => {
                let m = MixSettings::parse(args)?;
                (m.weights.len(), Self::Mix(m))
            }
            "amerge" => {
                let p = audio_filters::options(
                    args,
                    &["inputs", "layout_mode"],
                    &["inputs", "layout_mode"],
                )?;
                let layout = match p.get("layout_mode").copied().unwrap_or("legacy") {
                    "legacy" | "0" => MergeLayout::Legacy,
                    "reset" | "1" => MergeLayout::Reset,
                    "normal" | "2" => MergeLayout::Normal,
                    _ => return Err(bad("unsupported amerge layout mode")),
                };
                (
                    count(p.get("inputs").copied().unwrap_or("2"))?,
                    Self::Merge {
                        layout,
                        route: vec![],
                    },
                )
            }
            "acrossfade" => {
                let p = audio_filters::options(
                    args,
                    &[
                        "inputs",
                        "nb_samples",
                        "duration",
                        "overlap",
                        "curve1",
                        "curve2",
                    ],
                    &[
                        "inputs",
                        "n",
                        "nb_samples",
                        "ns",
                        "duration",
                        "d",
                        "overlap",
                        "o",
                        "curve1",
                        "c1",
                        "curve2",
                        "c2",
                    ],
                )?;
                let v = |long, short, default| {
                    p.get(long)
                        .or_else(|| p.get(short))
                        .copied()
                        .unwrap_or(default)
                };
                let n = count(v("inputs", "n", "2"))?;
                let samples = count(v("nb_samples", "ns", "44100"))?;
                let overlap = match v("overlap", "o", "1") {
                    "1" | "true" | "on" => true,
                    "0" | "false" | "off" => false,
                    _ => return Err(bad("invalid acrossfade overlap")),
                };
                let fade = Crossfade {
                    samples,
                    duration: p
                        .get("duration")
                        .or_else(|| p.get("d"))
                        .map(|v| v.to_string()),
                    overlap,
                    out: v("curve1", "c1", "tri").parse()?,
                    input: v("curve2", "c2", "tri").parse()?,
                    pending: None,
                };
                (n, Self::Crossfade(fade))
            }
            _ => return Ok((1, None)),
        };
        Ok((n, Some(mode)))
    }
    pub(super) fn is_mix(&self) -> bool {
        matches!(self, Self::Mix(_))
    }
    pub(super) fn is_merge(&self) -> bool {
        matches!(self, Self::Merge { .. })
    }
    pub(super) fn is_crossfade(&self) -> bool {
        matches!(self, Self::Crossfade(_))
    }
    pub(super) fn configure_fade(&mut self, rate: u32) -> Result<()> {
        if let Self::Crossfade(f) = self {
            if let Some(d) = &f.duration {
                let n = audio_filters::samples(d, rate)?;
                if n < 0 {
                    return Err(bad("negative crossfade duration"));
                }
                if n > 0 {
                    f.samples =
                        usize::try_from(n).map_err(|_| bad("invalid acrossfade duration"))?;
                }
            }
            if f.samples > (i32::MAX / 10) as usize {
                return Err(bad("crossfade window exceeds the supported sample range"));
            }
        }
        Ok(())
    }
    pub(super) fn merge_layout(&mut self, contracts: &[AudioContract]) -> Result<ChannelLayout> {
        let Self::Merge { layout, route } = self else {
            unreachable!()
        };
        let mut mask = 0u32;
        let mut explicit = true;
        let mut ids = Vec::new();
        for (i, c) in contracts.iter().enumerate() {
            for ch in 0..c.channel_layout.nb_channels as usize {
                route.push((i, ch));
            }
            if let Some(bits) = c.channel_layout.wav_channel_mask() {
                explicit &= mask & bits == 0;
                mask |= bits;
                ids.extend((0..32).filter(|i| bits & (1 << i) != 0));
            } else {
                explicit = false;
            }
        }
        let n = u32::try_from(route.len()).map_err(|_| bad("too many output channels"))?;
        if n > 64 {
            return Err(bad("amerge supports at most 64 output channels"));
        }
        if matches!(layout, MergeLayout::Normal) {
            let channels: Vec<_> = contracts
                .iter()
                .flat_map(|c| c.channel_layout.channels.iter().copied())
                .collect();
            if channels.len() != n as usize {
                return Ok(ChannelLayout::unspec(n));
            }
            let mut layout = ChannelLayout {
                order: ChannelOrder::Custom,
                nb_channels: n,
                channels,
            };
            if layout.wav_channel_mask().is_some() {
                layout.order = ChannelOrder::Native;
            }
            return Ok(layout);
        }
        if matches!(layout, MergeLayout::Reset) {
            return Ok(ChannelLayout::unspec(n));
        }
        if explicit && mask.count_ones() == n {
            let mut ordered: Vec<_> = ids.into_iter().zip(route.iter().copied()).collect();
            ordered.sort_by_key(|x| x.0);
            *route = ordered.into_iter().map(|x| x.1).collect();
            Ok(ChannelLayout::from_wav_channel_mask(mask))
        } else {
            Ok(ChannelLayout::default_for_count(n))
        }
    }
}
pub(super) struct Crossfade {
    duration: Option<String>,
    samples: usize,
    overlap: bool,
    out: Curve,
    input: Curve,
    pending: Option<AudioBlock>,
}
impl Crossfade {
    fn next(&mut self, lanes: &mut [Lane], index: &mut usize) -> Result<Option<AudioBlock>> {
        if let Some(p) = self.pending.take() {
            return Ok(Some(p));
        }
        while *index < lanes.len() {
            let intermediate = *index + 2 < lanes.len();
            let (old, next) = lanes.split_at_mut(*index + 1);
            let left = old.last_mut().unwrap();
            let Some(right) = next.first_mut() else {
                left.fill(1)?;
                return if left.buffered == 0 {
                    Ok(None)
                } else {
                    left.take(left.front_samples()).map(Some)
                };
            };
            left.fill(self.samples + 1)?;
            if left.buffered > self.samples {
                return left
                    .take((left.buffered - self.samples).min(left.front_samples()))
                    .map(Some);
            }
            right.fill(if intermediate {
                self.samples * 2
            } else {
                self.samples
            })?;
            let nleft = left.buffered;
            let nright = self.samples.min(if intermediate && right.eof {
                right.buffered / 2
            } else {
                right.buffered
            });
            if self.overlap {
                let n = nleft.min(nright);
                if nleft > n {
                    return left.take(nleft - n).map(Some);
                }
                *index += 1;
                if n == 0 {
                    continue;
                }
                let a = left.take(n)?;
                let b = right.take(n)?;
                return blend(a, Some(&b), |i| {
                    (
                        self.out.gain((n - 1 - i) as f64 / n as f64),
                        self.input.gain(i as f64 / n as f64),
                    )
                })
                .map(Some);
            }
            *index += 1;
            if nright > 0 {
                self.pending = Some(blend(right.take(nright)?, None, |i| {
                    (self.input.gain(i as f64 / nright as f64), 0.)
                })?);
            }
            if nleft > 0 {
                return blend(left.take(nleft)?, None, |i| {
                    (self.out.gain((nleft - 1 - i) as f64 / nleft as f64), 0.)
                })
                .map(Some);
            }
            if let Some(b) = self.pending.take() {
                return Ok(Some(b));
            }
        }
        Ok(None)
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Duration {
    Longest,
    Shortest,
    First,
}
pub(super) struct MixSettings {
    duration: Duration,
    weights: Vec<f32>,
    norm: Vec<f32>,
    weight_sum: f32,
    transition: f32,
    normalize: bool,
}
impl MixSettings {
    fn parse(args: &str) -> Result<Self> {
        let p = audio_filters::options(
            args,
            &[
                "inputs",
                "duration",
                "dropout_transition",
                "weights",
                "normalize",
            ],
            &[
                "inputs",
                "duration",
                "dropout_transition",
                "weights",
                "normalize",
            ],
        )?;
        let n = p
            .get("inputs")
            .copied()
            .unwrap_or("2")
            .parse::<usize>()
            .map_err(|_| bad("invalid amix input count"))?;
        if !(1..=32767).contains(&n) {
            return Err(bad("amix input count disagrees with connected labels"));
        }
        let duration = match p.get("duration").copied().unwrap_or("longest") {
            "longest" | "0" => Duration::Longest,
            "shortest" | "1" => Duration::Shortest,
            "first" | "2" => Duration::First,
            _ => return Err(bad("unknown amix duration")),
        };
        let transition = p
            .get("dropout_transition")
            .copied()
            .unwrap_or("2")
            .parse::<f32>()
            .map_err(|_| bad("invalid dropout transition"))?;
        if !transition.is_finite() || transition < 0. {
            return Err(bad("invalid dropout transition"));
        }
        let normalize = match p.get("normalize").copied().unwrap_or("1") {
            "1" | "true" | "on" => true,
            "0" | "false" | "off" => false,
            _ => return Err(bad("invalid normalize switch")),
        };
        let mut weights = p
            .get("weights")
            .copied()
            .unwrap_or("1")
            .trim_matches('\'')
            .split_whitespace()
            .map(|s| s.parse::<f32>().map_err(|_| bad("invalid mix weight")))
            .collect::<Result<Vec<_>>>()?;
        if weights.is_empty() || weights.iter().any(|w| !w.is_finite()) {
            return Err(bad("expected finite mix weights"));
        }
        weights.resize(n, *weights.last().unwrap());
        let weight_sum = weights.iter().map(|v| v.abs()).sum::<f32>();
        let norm = weights.iter().map(|v| weight_sum / v.abs()).collect();
        Ok(Self {
            duration,
            weights,
            norm,
            weight_sum,
            transition,
            normalize,
        })
    }
    fn scales(&mut self, active: &[usize], n: u32, rate: u32) -> Vec<f64> {
        let total = active.iter().map(|&i| self.weights[i].abs()).sum::<f32>();
        active
            .iter()
            .map(|&i| {
                let w = self.weights[i];
                if !self.normalize {
                    return f64::from(w.abs());
                }
                if w == 0. {
                    return 0.;
                }
                let target = total / w.abs();
                if self.norm[i] > target {
                    self.norm[i] = (self.norm[i]
                        - (self.weight_sum / w.abs()) / self.weights.len() as f32 * n as f32
                            / (self.transition * rate as f32))
                        .max(target);
                }
                f64::from(w.signum() / self.norm[i])
            })
            .collect()
    }
}
struct Lane {
    stream: GraphStream,
    blocks: VecDeque<AudioBlock>,
    batches: VecDeque<usize>,
    buffered: usize,
    offset: u32,
    eof: bool,
}
impl Lane {
    fn fill(&mut self, want: usize) -> Result<()> {
        while self.buffered < want && !self.eof {
            let Some(items) = self.stream.next_batch()? else {
                self.eof = true;
                break;
            };
            let mut batch = 0;
            for item in items {
                let GraphItem::Unit(MediaUnit::Audio(b)) = item else {
                    return Err(bad("audio branch emitted non-audio data"));
                };
                if b.nb_samples == 0 {
                    continue;
                }
                if b.format.is_planar()
                    || b.planes.len() != 1
                    || b.planes[0].len() < b.bytes_per_plane()
                {
                    return Err(bad("invalid packed audio branch"));
                }
                batch += b.nb_samples as usize;
                self.blocks.push_back(b);
            }
            if batch != 0 {
                self.buffered += batch;
                self.batches.push_back(batch);
            }
        }
        Ok(())
    }
    fn consume_batch(&mut self, mut n: usize) {
        while n != 0 {
            let first = self.batches.front_mut().unwrap();
            let used = n.min(*first);
            *first -= used;
            n -= used;
            if *first == 0 {
                self.batches.pop_front();
            }
        }
    }
    fn front_samples(&self) -> usize {
        self.blocks
            .front()
            .map_or(0, |b| (b.nb_samples - self.offset) as usize)
    }
    fn take(&mut self, n: usize) -> Result<AudioBlock> {
        let mut out = self.blocks.front().unwrap().clone();
        let stride = out.format.bytes_per_sample() * out.channel_layout.nb_channels as usize;
        let tb = Rational::new(1, out.sample_rate as i32);
        out.pts = out
            .pts
            .rescale(out.time_base, tb, Rounding::NearInf)
            .checked_add(i64::from(self.offset))
            .unwrap_or(Timestamp::NONE);
        out.nb_samples = n as u32;
        out.duration = n as i64;
        out.time_base = tb;
        let mut joined = if n > self.front_samples() {
            let mut bytes = Vec::new();
            let len = n
                .checked_mul(stride)
                .ok_or_else(|| bad("mixed block size overflow"))?;
            bytes
                .try_reserve_exact(len)
                .map_err(|_| bad("mixed block is too large"))?;
            Some(bytes)
        } else {
            None
        };
        let mut remaining = n;
        while remaining != 0 {
            let size = remaining.min(self.front_samples());
            let b = self.blocks.front().unwrap();
            let from = self.offset as usize * stride;
            let end = from + size * stride;
            if let Some(dst) = &mut joined {
                dst.extend_from_slice(&b.planes[0].data()[from..end]);
            } else {
                out.planes[0] = b.planes[0]
                    .subslice(from..end)
                    .ok_or_else(|| bad("short mix input"))?;
            }
            self.offset += size as u32;
            if self.offset == b.nb_samples {
                self.blocks.pop_front();
                self.offset = 0;
            }
            remaining -= size;
        }
        if let Some(bytes) = joined {
            out.planes[0] = Buffer::from_slice(&bytes);
        }
        self.buffered -= n;
        self.consume_batch(n);
        Ok(out)
    }
}
pub(super) struct Join {
    lanes: Vec<Lane>,
    out: [PortContract; 1],
    mode: Mode,
    index: usize,
    next_pts: i64,
    segment_start: i64,
    health: StreamHealth,
}
impl Join {
    pub(super) fn new(streams: Vec<GraphStream>, contract: AudioContract, mode: Mode) -> Self {
        Self {
            lanes: streams
                .into_iter()
                .map(|stream| Lane {
                    stream,
                    buffered: 0,
                    blocks: VecDeque::new(),
                    batches: VecDeque::new(),
                    offset: 0,
                    eof: false,
                })
                .collect(),
            out: [PortContract::Audio(contract)],
            mode,
            index: 0,
            next_pts: 0,
            segment_start: 0,
            health: StreamHealth::new(),
        }
    }
    fn next(&mut self) -> Result<Option<AudioBlock>> {
        if let Mode::Mix(m) = &mut self.mode {
            self.lanes[0].fill(1)?;
            let primary = self.lanes[0].batches.front().copied().unwrap_or(0);
            if primary == 0 && m.duration != Duration::Longest {
                return Ok(None);
            }
            for lane in &mut self.lanes[1..] {
                lane.fill(primary.max(1))?;
            }
            let active: Vec<_> = self
                .lanes
                .iter()
                .enumerate()
                .filter(|(_, l)| l.buffered > 0)
                .map(|(i, _)| i)
                .collect();
            if active.is_empty()
                || (m.duration == Duration::Shortest && active.len() != self.lanes.len())
            {
                return Ok(None);
            }
            let n = active
                .iter()
                .map(|&i| self.lanes[i].buffered)
                .min()
                .unwrap()
                .min(if primary > 0 { primary } else { usize::MAX });
            let blocks = active
                .iter()
                .map(|&i| self.lanes[i].take(n))
                .collect::<Result<Vec<_>>>()?;
            let weights = m.scales(&active, n as u32, blocks[0].sample_rate);
            let mut out = AmixFilter::mix_packed_float(&weights, &blocks)?;
            if active[0] == 0
                && let Some(t) = blocks[0].pts.get()
            {
                self.next_pts = t;
            }
            out.pts = Timestamp::new(self.next_pts);
            self.next_pts += n as i64;
            Ok(Some(out))
        } else if let Mode::Merge { route, .. } = &self.mode {
            for lane in &mut self.lanes {
                lane.fill(1)?;
            }
            let n = self.lanes.iter().map(|l| l.buffered).min().unwrap_or(0);
            if n == 0 {
                return Ok(None);
            }
            let blocks = self
                .lanes
                .iter_mut()
                .map(|l| l.take(n))
                .collect::<Result<Vec<_>>>()?;
            let PortContract::Audio(c) = &self.out[0] else {
                unreachable!()
            };
            let w = c.format.bytes_per_sample();
            let stride = route.len() * w;
            let mut plane = Buffer::new(
                n.checked_mul(stride)
                    .ok_or_else(|| bad("merged block size overflow"))?,
            );
            let dst = plane.try_data_mut().unwrap();
            for (src, (lane, ch)) in route.iter().enumerate() {
                let block = &blocks[*lane];
                let input_stride = block.channel_layout.nb_channels as usize * w;
                for (frame, target) in block.planes[0]
                    .data()
                    .chunks_exact(input_stride)
                    .zip(dst.chunks_exact_mut(stride))
                {
                    target[src * w..(src + 1) * w].copy_from_slice(&frame[*ch * w..(*ch + 1) * w]);
                }
            }
            let mut out = AudioBlock::new(
                vec![plane],
                n as u32,
                c.format,
                c.sample_rate,
                c.channel_layout.clone(),
            );
            out.pts = blocks[0].pts;
            out.duration = n as i64;
            Ok(Some(out))
        } else if let Mode::Crossfade(settings) = &mut self.mode {
            let result = settings.next(&mut self.lanes, &mut self.index)?;
            Ok(result.map(|mut b| {
                b.pts = Timestamp::new(self.next_pts);
                b.time_base = Rational::new(1, b.sample_rate as i32);
                b.duration = i64::from(b.nb_samples);
                self.next_pts = self.next_pts.saturating_add(b.duration);
                b
            }))
        } else {
            while let Some(lane) = self.lanes.get_mut(self.index) {
                lane.fill(1)?;
                if let Some(block) = lane.blocks.pop_front() {
                    lane.buffered -= block.nb_samples as usize;
                    lane.consume_batch(block.nb_samples as usize);
                    let mut b = block;
                    let tb = Rational::new(1, b.sample_rate as i32);
                    let start = b
                        .pts
                        .rescale(b.time_base, tb, Rounding::NearInf)
                        .get()
                        .map_or(self.next_pts, |p| self.segment_start.saturating_add(p));
                    b.pts = Timestamp::new(start);
                    b.duration = i64::from(b.nb_samples);
                    b.time_base = tb;
                    self.next_pts = start.saturating_add(b.duration);
                    return Ok(Some(b));
                }
                self.index += 1;
                self.segment_start = self.next_pts;
            }
            Ok(None)
        }
    }
}
impl GraphNode for Join {
    fn name(&self) -> &str {
        match self.mode {
            Mode::Mix(_) => "amix",
            Mode::Concat => "concat",
            Mode::Merge { .. } => "amerge",
            Mode::Crossfade(_) => "acrossfade",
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
        Err(bad("cannot push to an audio branch source"))
    }
    fn pull(&mut self, _: &BufferPool) -> Result<RecvStatus<(usize, GraphItem)>> {
        if self.lanes.is_empty() {
            return Ok(RecvStatus::Eof);
        }
        if let Some(block) = self.next()? {
            return Ok(RecvStatus::Ready((
                0,
                GraphItem::Unit(MediaUnit::Audio(block)),
            )));
        }
        // A shortest mix can finish while a sibling still needs the shared input.
        // Release this consumer's lanes immediately so the splitter stops queueing for it.
        for lane in self.lanes.drain(..) {
            self.health.merge(&lane.stream.health());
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
