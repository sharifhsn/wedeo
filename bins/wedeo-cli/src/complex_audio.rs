//! Labelled, file-fed audio graphs. Each input is pulled only as far as the
//! current concat segment or mix output needs, including its decoder/filter tail.
use crate::{
    audio_filters,
    ffmpeg_compat::FfmpegInputSpec,
    ops::{self, TranscodeReq},
};
use std::{
    any::Any,
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};
use wedeo::{
    audio_ops::AudioContract,
    core::*,
    graph::{
        AmixFilter, CompileOpts, GraphBuilder, GraphItem, GraphNode, NodeId, PortContract,
        TrimFilter, dag::GraphStream, filter::on_sample_clock,
    },
};

fn bad(msg: impl Into<String>) -> Error {
    Error::invalid_argument("audio graph", msg.into())
}
#[derive(Clone, Debug)]
pub struct Request {
    pub inputs: Vec<FfmpegInputSpec>,
    pub graph: String,
    pub mapped: Option<String>,
}

struct Chain {
    inputs: Vec<String>,
    filters: String,
}
struct Branch {
    builder: GraphBuilder,
    node: NodeId,
    params: AudioStreamParams,
}
impl Branch {
    fn filter(
        mut self,
        text: &str,
        pool: &Arc<BufferPool>,
        out: &AudioContract,
        limit: Option<f64>,
    ) -> Result<Self> {
        if !text.is_empty() {
            let (id, contract) = audio_filters::attach(
                &mut self.builder,
                self.node,
                &self.params,
                out,
                text,
                limit,
                pool,
            )?;
            self.node = id;
            self.params.format = contract.format;
        }
        Ok(self)
    }
    fn compile(
        mut self,
        c: &AudioContract,
        pool: &Arc<BufferPool>,
        strict: bool,
    ) -> Result<GraphStream> {
        let sink = self
            .builder
            .add_sink("audio branch", PortContract::Audio(c.clone()));
        self.builder.connect(self.node, 0, sink, 0)?;
        let (graph, _) = self
            .builder
            .compile(CompileOpts::default().with_strict(strict))?;
        graph.into_stream(sink, Arc::clone(pool))
    }
}
fn contract(p: &AudioStreamParams) -> AudioContract {
    AudioContract::new(p.format.packed(), p.sample_rate, p.channel_layout.clone())
}
fn clip(s: &FfmpegInputSpec) -> Result<Option<wedeo::graph::ClipRange>> {
    ops::build_clip_range_from_sec(
        s.ss,
        s.t.or_else(|| s.to.map(|end| (end - s.ss.unwrap_or(0.)).max(0.))),
    )
}
struct OpenInput {
    header: ContainerHeader,
    demux: Option<Box<dyn Demuxer>>,
}
fn open_input(
    spec: &FfmpegInputSpec,
    reg: &Registry,
    policy: ErrorPolicy,
) -> Result<Box<dyn Demuxer>> {
    if matches!(spec.path.as_str(), "-" | "pipe:0" | "pipe:") {
        wedeo::open_demuxer(reg, Box::new(std::io::stdin()), None, policy)
    } else {
        ops::open_demuxer_path(reg, &spec.path, policy)
    }
}
fn port(label: &str, opened: &[OpenInput]) -> Result<(usize, usize)> {
    let mut parts = label.split(':');
    let index = parts
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| {
            bad(format!(
                "unknown, cyclic or already consumed label [{label}]"
            ))
        })?;
    let tracks = &opened
        .get(index)
        .ok_or_else(|| bad(format!("no input {index}")))?
        .header
        .tracks;
    let selector = parts.next();
    let port = if selector.is_none() || selector == Some("a") {
        let n = parts
            .next()
            .unwrap_or("0")
            .parse::<usize>()
            .map_err(|_| bad("invalid audio stream index"))?;
        tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.params.audio().is_some())
            .nth(n)
            .map(|(i, _)| i)
    } else {
        selector
            .and_then(|n| n.parse::<usize>().ok())
            .filter(|&i| tracks.get(i).is_some_and(|t| t.params.audio().is_some()))
    };
    if parts.next().is_some() {
        return Err(bad(format!("unsupported input label [{label}]")));
    }
    port.map(|p| (index, p))
        .ok_or_else(|| bad(format!("no audio track matches [{label}]")))
}
struct Compiler<'a> {
    reg: &'a Registry,
    inputs: &'a [FfmpegInputSpec],
    chains: BTreeMap<String, Chain>,
    pool: Arc<BufferPool>,
    policy: ErrorPolicy,
    opened: Vec<OpenInput>,
    format: Option<SampleFormat>,
    rate: Option<u32>,
    channels: Option<u32>,

    limit: Option<f64>,
}
impl Compiler<'_> {
    fn input(&mut self, label: &str) -> Result<Branch> {
        let (index, port) = port(label, &self.opened)?;
        let spec = &self.inputs[index];
        let open = &mut self.opened[index];
        let demux = if let Some(d) = open.demux.take() {
            d
        } else if matches!(spec.path.as_str(), "-" | "pipe:0" | "pipe:") {
            return Err(bad("cannot reopen stdin for a second branch"));
        } else {
            open_input(spec, self.reg, self.policy)?
        };
        let t = &open.header.tracks[port];
        let params = t
            .params
            .audio()
            .ok_or_else(|| bad("expected an audio input"))?
            .clone();
        let mut ctx = CodecContext::new(Arc::clone(&self.pool));
        ctx.error_policy = self.policy;
        let dec = self
            .reg
            .find_decoder(t.codec_id)
            .ok_or_else(|| bad(format!("no decoder for {}", t.codec_id.name())))?
            .open(t, ctx)?;
        let pkt = ops::packet_contract_from_track(t);
        let c = AudioContract::new(
            params.format,
            params.sample_rate,
            params.channel_layout.clone(),
        );
        let mut builder = GraphBuilder::new();
        let source = builder.add_demuxer(demux);
        let mut node = builder.add_decoder(dec, pkt, PortContract::Audio(c.clone()));
        builder.connect(source, port, node, 0)?;
        if let Some(range) = clip(spec)? {
            let trim = builder.add_audio_filter(
                "input trim",
                c,
                on_sample_clock(TrimFilter::new(range, true)),
            )?;
            builder.connect(node, 0, trim, 0)?;
            node = trim;
        }
        Ok(Branch {
            builder,
            node,
            params,
        })
    }
    fn branch(&mut self, label: &str, depth: usize) -> Result<Branch> {
        if depth > 128 {
            return Err(bad("audio graph is too deeply nested"));
        }
        let Some(chain) = self.chains.remove(label) else {
            return self.input(label);
        };
        let mut inputs = chain
            .inputs
            .iter()
            .map(|s| self.branch(s, depth + 1))
            .collect::<Result<Vec<_>>>()?;
        if inputs.is_empty() {
            return Err(bad("audio filterchain has no input"));
        }
        let (first, tail) = chain
            .filters
            .split_once(',')
            .unwrap_or((&chain.filters, ""));
        let (name, args) = first.split_once('=').unwrap_or((first, ""));
        let mut c = contract(&inputs[0].params);
        if c.format == SampleFormat::S32
            && (1..=16).contains(&inputs[0].params.bits_per_coded_sample)
        {
            c.format = SampleFormat::S16;
        }

        let branch = if matches!(name, "concat" | "amix") {
            let mix = if name == "amix" {
                Some(MixSettings::parse(args, inputs.len())?)
            } else {
                let mut n = 2;
                let mut video = 1;
                let mut audio = 0;
                for (k, v) in audio_filters::options(args, &["n", "v", "a"], &["n", "v", "a"])? {
                    let val = v
                        .parse::<usize>()
                        .map_err(|_| bad("invalid concat option"))?;
                    match k {
                        "n" => n = val,
                        "v" => video = val,
                        "a" => audio = val,
                        _ => unreachable!(),
                    }
                }
                if n != inputs.len() || video != 0 || audio != 1 {
                    return Err(bad("concat requires n audio inputs, v=0 and a=1"));
                }
                None
            };
            // libavfilter negotiates a common input clock/layout before the
            // join. Requested output conversion runs after mixing or concatenation.
            if mix.is_some() {
                let needs_conversion = inputs.iter().all(|b| {
                    !matches!(
                        b.params.format.packed(),
                        SampleFormat::F32 | SampleFormat::F64
                    )
                });
                let output_float = self
                    .format
                    .filter(|f| matches!(f, SampleFormat::F32 | SampleFormat::F64));
                let compatible_layout = self
                    .channels
                    .is_none_or(|ch| ChannelLayout::default_for_count(ch) == c.channel_layout);
                if needs_conversion && compatible_layout && output_float.is_some() {
                    c.sample_rate = self.rate.unwrap_or(c.sample_rate);
                    c.format = output_float.unwrap_or(SampleFormat::F32);
                } else if c.format != SampleFormat::F64 {
                    c.format = SampleFormat::F32;
                }
            }
            let streams = inputs
                .drain(..)
                .map(|b| b.compile(&c, &self.pool, self.policy == ErrorPolicy::Strict))
                .collect::<Result<Vec<_>>>()?;
            let params = AudioStreamParams::new(c.sample_rate, c.format, c.channel_layout.clone());
            let mut builder = GraphBuilder::new();
            let node = builder.add_node(Box::new(Join::new(streams, c.clone(), mix)));
            Branch {
                builder,
                node,
                params,
            }
            .filter(tail, &self.pool, &c, self.limit)?
        } else {
            if inputs.len() != 1 {
                return Err(bad(format!("{name} requires one input")));
            }
            if let Some(fmt) = self.format {
                c.format = fmt;
            }
            inputs
                .pop()
                .unwrap()
                .filter(&chain.filters, &self.pool, &c, self.limit)?
        };
        Ok(branch)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Duration {
    Longest,
    Shortest,
    First,
}
struct MixSettings {
    duration: Duration,
    weights: Vec<f32>,
    norm: Vec<f32>,
    weight_sum: f32,
    transition: f32,
    normalize: bool,
}
impl MixSettings {
    fn parse(args: &str, count: usize) -> Result<Self> {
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
        if n != count || n == 0 {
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
            Some(Vec::with_capacity(n * stride))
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
struct Join {
    lanes: Vec<Lane>,
    out: [PortContract; 1],
    mix: Option<MixSettings>,
    index: usize,
    next_pts: i64,
    segment_start: i64,
    health: StreamHealth,
}
impl Join {
    fn new(streams: Vec<GraphStream>, contract: AudioContract, mix: Option<MixSettings>) -> Self {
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
            mix,
            index: 0,
            next_pts: 0,
            segment_start: 0,
            health: StreamHealth::new(),
        }
    }
    fn next(&mut self) -> Result<Option<AudioBlock>> {
        if let Some(m) = &mut self.mix {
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
        if self.mix.is_some() { "amix" } else { "concat" }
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
        Ok(self.next()?.map_or(RecvStatus::Eof, |b| {
            RecvStatus::Ready((0, GraphItem::Unit(MediaUnit::Audio(b))))
        }))
    }
    fn flush(&mut self, _: &BufferPool) -> Result<Vec<(usize, GraphItem)>> {
        for lane in &self.lanes {
            self.health.merge(&lane.stream.health());
        }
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

pub fn build(
    req: &TranscodeReq,
    spec: &Request,
    reg: &Registry,
    policy: ErrorPolicy,
) -> Result<(ContainerHeader, Box<dyn GraphNode>)> {
    let mut chains = BTreeMap::new();
    let mut order = Vec::new();
    for chain in spec.graph.split(';') {
        let mut text = chain.trim();
        let mut inputs = Vec::new();
        while let Some(after) = text.strip_prefix('[') {
            let (label, rest) = after
                .split_once(']')
                .ok_or_else(|| bad("unclosed graph input"))?;
            inputs.push(label.to_string());
            text = rest.trim_start();
        }
        let (filters, label) = if let Some(s) = text.strip_suffix(']') {
            s.rsplit_once('[')
                .ok_or_else(|| bad("invalid output label"))?
        } else {
            (text, "")
        };
        if filters.contains(['[', ']']) || filters.trim().is_empty() {
            return Err(bad("invalid labelled audio chain"));
        }
        if chains
            .insert(
                label.to_string(),
                Chain {
                    inputs,
                    filters: filters.trim().to_string(),
                },
            )
            .is_some()
        {
            return Err(bad("duplicate graph output"));
        }
        order.push(label.to_owned());
    }
    let mut opened = Vec::new();
    let mut stdin = false;
    for spec in &spec.inputs {
        if matches!(spec.path.as_str(), "-" | "pipe:0" | "pipe:")
            && std::mem::replace(&mut stdin, true)
        {
            return Err(bad("multiple stdin inputs"));
        }
        let demux = open_input(spec, reg, policy)?;
        opened.push(OpenInput {
            header: demux.header().clone(),
            demux: Some(demux),
        });
    }
    let mut slots = Vec::new();
    for (i, inp) in opened.iter().enumerate() {
        for (j, t) in inp.header.tracks.iter().enumerate() {
            if t.params.audio().is_some() {
                slots.push((i, j));
            }
        }
    }
    for chain in chains.values() {
        for l in &chain.inputs {
            if !chains.contains_key(l) {
                let key = port(l, &opened)?;
                slots.retain(|&x| x != key);
            }
        }
    }
    let mut unused = slots.into_iter();
    for label in order {
        let chain = chains.get_mut(&label).unwrap();
        let stage = chain.filters.split(',').next().unwrap();
        let (name, args) = stage.split_once('=').unwrap_or((stage, ""));
        let required = match name {
            "amix" => audio_filters::options(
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
            )?
            .get("inputs")
            .copied()
            .unwrap_or("2")
            .parse::<usize>()
            .map_err(|_| bad("invalid amix count"))?,
            "concat" => audio_filters::options(args, &["n", "v", "a"], &["n", "v", "a"])?
                .get("n")
                .copied()
                .unwrap_or("2")
                .parse::<usize>()
                .map_err(|_| bad("invalid concat count"))?,
            _ => 1,
        };
        while chain.inputs.len() < required {
            let (i, p) = unused
                .next()
                .ok_or_else(|| bad("no unused audio stream for unlabelled input"))?;
            chain.inputs.push(format!("{i}:{p}"));
        }
    }
    let metadata = opened[0].header.metadata.clone();
    let pool = BufferPool::new();
    let mut compiler = Compiler {
        reg,
        inputs: &spec.inputs,
        chains,
        pool: Arc::clone(&pool),
        policy,
        opened,
        format: req
            .audio_codec
            .as_deref()
            .and_then(CodecId::from_name)
            .and_then(wedeo::codecs::pcm::codec_id_to_sample_format),

        limit: req.duration_sec,
        rate: req.sample_rate,
        channels: req.channels,
    };
    let branch = compiler.branch(spec.mapped.as_deref().unwrap_or(""), 0)?;
    if !compiler.chains.is_empty() {
        return Err(bad("unconnected output label"));
    }
    let c = contract(&branch.params);
    let id = match c.format {
        SampleFormat::U8 => CodecId::PcmU8,
        SampleFormat::S16 => CodecId::PcmS16le,
        SampleFormat::S32 => CodecId::PcmS32le,
        SampleFormat::F32 => CodecId::PcmF32le,
        SampleFormat::F64 => CodecId::PcmF64le,
        _ => return Err(bad("invalid packed format")),
    };
    let mut hdr = ContainerHeader::new("audio graph");
    hdr.metadata = metadata;
    hdr.tracks.push(TrackDescriptor::new(
        TrackId(0),
        id,
        Rational::new(1, c.sample_rate as i32),
        StreamParams::Audio(AudioStreamParams::new(
            c.sample_rate,
            c.format,
            c.channel_layout.clone(),
        )),
    ));
    let stream = branch.compile(&c, &pool, req.strict)?;
    Ok((hdr, Box::new(Join::new(vec![stream], c, None))))
}
