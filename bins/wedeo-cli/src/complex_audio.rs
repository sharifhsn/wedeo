//! Labelled, file-fed audio graphs. Each input is pulled only as far as the
//! current concat segment or mix output needs, including its decoder/filter tail.
mod join;
use crate::{
    audio_filters,
    ffmpeg_compat::FfmpegInputSpec,
    ops::{self, TranscodeReq},
};
use join::{Join, Mode};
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
    pub graph: Option<String>,
    pub mapped: Option<String>,
    pub label_position: usize,
    pub physical: Vec<crate::stream_map::Rule>,
}

struct Chain {
    inputs: Vec<String>,
    filters: String,
    join: Option<Mode>,
    count: usize,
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
        let mut c = contract(&inputs[0].params);
        if c.format == SampleFormat::S32
            && (1..=16).contains(&inputs[0].params.bits_per_coded_sample)
        {
            c.format = SampleFormat::S16;
        }

        let branch = if let Some(mut mode) = chain.join {
            if inputs.len() != chain.count {
                return Err(bad("audio join input count disagrees with its labels"));
            }
            let mut contracts = vec![c.clone(); inputs.len()];
            if mode.is_mix() {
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
                contracts.fill(c.clone());
            } else if mode.is_merge() {
                for (contract, input) in contracts.iter_mut().zip(&inputs) {
                    contract.channel_layout = input.params.channel_layout.clone();
                }
                c.channel_layout = mode.merge_layout(&contracts)?;
            } else if mode.is_crossfade() {
                mode.configure_fade(c.sample_rate)?;
                if !matches!(
                    c.format,
                    SampleFormat::S16 | SampleFormat::S32 | SampleFormat::F32 | SampleFormat::F64
                ) {
                    c.format = SampleFormat::S16;
                }
                contracts.fill(c.clone());
            }
            let streams = inputs
                .drain(..)
                .zip(&contracts)
                .map(|(b, fmt)| b.compile(fmt, &self.pool, self.policy == ErrorPolicy::Strict))
                .collect::<Result<Vec<_>>>()?;
            let params = AudioStreamParams::new(c.sample_rate, c.format, c.channel_layout.clone());
            let mut builder = GraphBuilder::new();
            let node = builder.add_node(Box::new(Join::new(streams, c.clone(), mode)));
            Branch {
                builder,
                node,
                params,
            }
            .filter(&chain.filters, &self.pool, &c, self.limit)?
        } else {
            if inputs.len() != 1 {
                return Err(bad("single-input filter has extra input labels"));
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

pub(crate) struct Port {
    pub node: NodeId,
    pub port: usize,
    pub decoded: bool,
    pub format: &'static str,
    pub input_clip: Option<wedeo::graph::ClipRange>,
}
pub fn build(
    req: &TranscodeReq,
    spec: &Request,
    reg: &Registry,
    policy: ErrorPolicy,
    builder: &mut GraphBuilder,
) -> Result<(ContainerHeader, Vec<Port>)> {
    let mut chains = BTreeMap::new();
    let mut order = Vec::new();
    for chain in spec.graph.iter().flat_map(|g| g.split(';')) {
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
        let (first, rest) = filters
            .trim()
            .split_once(',')
            .unwrap_or((filters.trim(), ""));
        let (name, args) = first.split_once('=').unwrap_or((first, ""));
        let (count, join) = Mode::parse(name, args)?;
        let tail = if join.is_some() { rest } else { filters.trim() };
        if chains
            .insert(
                label.to_string(),
                Chain {
                    inputs,
                    filters: tail.to_string(),
                    count,
                    join,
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
        let required = chain.count;
        while chain.inputs.len() < required {
            let (i, p) = unused
                .next()
                .ok_or_else(|| bad("no unused audio stream for unlabelled input"))?;
            chain.inputs.push(format!("{i}:{p}"));
        }
    }
    let physical = crate::stream_map::ordered(&spec.physical, opened.iter().map(|i| &i.header))?
        .unwrap_or_else(|| {
            if spec.graph.is_some() {
                Vec::new()
            } else {
                opened
                    .iter()
                    .enumerate()
                    .flat_map(|(i, s)| (0..s.header.tracks.len()).map(move |p| (0, i, p)))
                    .collect()
            }
        });
    let mut hdr = opened[0].header.clone();
    hdr.tracks.clear();
    if spec.graph.is_none() {
        let ports = physical_ports(&mut hdr, &mut opened, &physical, spec, reg, policy, builder)?;
        return Ok((hdr, ports));
    }
    let output_at = physical.partition_point(|(position, _, _)| *position < spec.label_position);
    let audio_ordinal = physical[..output_at]
        .iter()
        .filter(|(_, i, p)| opened[*i].header.tracks[*p].params.audio().is_some())
        .count();
    let audio_codec = req.audio_encoder(audio_ordinal);
    if audio_codec == Some("copy") {
        return Err(bad("a filtered audio track requires an encoder"));
    }
    let pool = BufferPool::new();
    let mut compiler = Compiler {
        reg,
        inputs: &spec.inputs,
        chains,
        pool: Arc::clone(&pool),
        policy,
        opened,
        format: audio_codec
            .and_then(CodecId::from_name)
            .and_then(wedeo::codecs::pcm::codec_id_to_sample_format),

        limit: req.duration_sec,
        rate: req.audio_rate(audio_ordinal)?,
        channels: req.audio_channels(audio_ordinal)?,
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

    let filtered_track = TrackDescriptor::new(
        TrackId(0),
        id,
        Rational::new(1, c.sample_rate as i32),
        StreamParams::Audio(AudioStreamParams::new(
            c.sample_rate,
            c.format,
            c.channel_layout.clone(),
        )),
    );
    let stream = branch.compile(&c, &pool, req.strict)?;
    let joined = builder.add_node(Box::new(Join::new(vec![stream], c, Mode::Concat)));
    let mut ports = physical_ports(
        &mut hdr,
        &mut compiler.opened,
        &physical,
        spec,
        reg,
        policy,
        builder,
    )?;
    hdr.tracks.insert(output_at, filtered_track);
    ports.insert(
        output_at,
        Port {
            node: joined,
            port: 0,
            decoded: true,
            format: "audio graph",
            input_clip: None,
        },
    );
    for (i, t) in hdr.tracks.iter_mut().enumerate() {
        t.id = TrackId(i as u32);
    }
    Ok((hdr, ports))
}

fn physical_ports(
    hdr: &mut ContainerHeader,
    opened: &mut [OpenInput],
    physical: &[(usize, usize, usize)],
    spec: &Request,
    reg: &Registry,
    policy: ErrorPolicy,
    builder: &mut GraphBuilder,
) -> Result<Vec<Port>> {
    let mut source_nodes = BTreeMap::new();
    let mut ports = Vec::new();
    for &(_, i, p) in physical {
        let input = &mut opened[i];
        let node = if let Some(&id) = source_nodes.get(&i) {
            id
        } else {
            let demux = if let Some(d) = input.demux.take() {
                d
            } else {
                if matches!(spec.inputs[i].path.as_str(), "-" | "pipe:0" | "pipe:") {
                    return Err(bad("cannot reopen stdin for a mapped track"));
                }
                open_input(&spec.inputs[i], reg, policy)?
            };
            let id = builder.add_demuxer(demux);
            source_nodes.insert(i, id);
            id
        };
        hdr.tracks.push(input.header.tracks[p].clone());
        ports.push(Port {
            node,
            port: p,
            decoded: false,
            format: input.header.format_name,
            input_clip: clip(&spec.inputs[i])?,
        });
    }
    for (i, t) in hdr.tracks.iter_mut().enumerate() {
        t.id = TrackId(i as u32);
    }
    Ok(ports)
}
