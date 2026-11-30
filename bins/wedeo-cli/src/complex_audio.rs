//! Labelled, file-fed audio graphs. Each input is pulled only as far as the
//! current concat segment or mix output needs, including its decoder/filter tail.
mod join;
mod plan;
mod split;
use crate::{
    audio_filters,
    ffmpeg_compat::FfmpegInputSpec,
    ops::{self, TranscodeReq},
};
use join::{Join, Mode};
use plan::{Hint, Input, Pad, Plan};
use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
};
use wedeo::{
    audio_ops::AudioContract,
    core::*,
    graph::{
        AmixFilter, CompileOpts, GraphBuilder, GraphItem, GraphNode, NodeId, PortContract,
        dag::GraphStream,
    },
};

fn bad(msg: impl Into<String>) -> Error {
    Error::invalid_argument("audio graph", msg.into())
}
#[derive(Clone, Debug)]
pub struct Request {
    pub inputs: Vec<FfmpegInputSpec>,
    pub graph: Option<String>,
    /// Number of preceding physical map rules and name, in command-line order.
    pub mapped: Vec<(usize, String)>,
    pub physical: Vec<crate::stream_map::Rule>,
}

struct Chain {
    inputs: Vec<Input>,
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
        out: &[AudioContract],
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
            if !audio_filters::preserves_sample_bits(text) {
                self.params.bits_per_coded_sample = 0;
            }
            self.params.format = contract.format;
            self.params.sample_rate = contract.sample_rate;
            self.params.channel_layout = contract.channel_layout;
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
    timing: Vec<crate::input_clock::SourceAudio>,
    trim_clock: crate::input_clock::InputTrimClock,
    header: ContainerHeader,
    packets: split::Source,
}
impl OpenInput {
    fn add_tracks(&self, builder: &mut GraphBuilder, ports: &[usize]) -> Result<NodeId> {
        let (ids, contracts) = ports
            .iter()
            .map(|&port| {
                let t = &self.header.tracks[port];
                (
                    t.id,
                    PortContract::Packet(ops::packet_contract_from_track(t)),
                )
            })
            .unzip();
        self.packets.connect(builder, ids, contracts)
    }
}
fn port(label: &str, headers: &[ContainerHeader]) -> Result<(usize, usize)> {
    let mut parts = label.split(':');
    let index = parts
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| {
            bad(format!(
                "unknown, cyclic or already consumed label [{label}]"
            ))
        })?;
    let tracks = &headers
        .get(index)
        .ok_or_else(|| bad(format!("no input {index}")))?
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
    pcm_errors: Option<crate::pcm_errors::PcmErrors>,
    reg: &'a Registry,
    inputs: &'a [FfmpegInputSpec],
    plan: Plan,
    pool: Arc<BufferPool>,
    policy: ErrorPolicy,
    opened: Vec<OpenInput>,
    limit: Option<f64>,
}
impl Compiler<'_> {
    fn input(&mut self, index: usize, port: usize) -> Result<Branch> {
        let spec = &self.inputs[index];
        let open = &self.opened[index];
        let t = &open.header.tracks[port];
        let params = t
            .params
            .audio()
            .ok_or_else(|| bad("expected an audio input"))?
            .clone();
        let mut ctx = CodecContext::new(Arc::clone(&self.pool));
        ctx.error_policy = self.policy;
        let factory = self
            .reg
            .find_decoder(t.codec_id)
            .ok_or_else(|| bad(format!("no decoder for {}", t.codec_id.name())))?;
        let dec = open.timing[port].open_decoder(factory, t, ctx)?;
        let dec = crate::pcm_errors::for_decoder(dec, t.codec_id, self.pcm_errors);
        let pkt = ops::packet_contract_from_track(t);
        let c = AudioContract::new(
            params.format,
            params.sample_rate,
            params.channel_layout.clone(),
        );
        let mut builder = GraphBuilder::new();
        let source = open.add_tracks(&mut builder, &[port])?;
        let mut node = builder.add_sample_clocked_decoder_at(
            dec,
            pkt,
            c.clone(),
            open.trim_clock.decoder_origin_us,
        );
        builder.connect(source, 0, node, 0)?;
        if let Some(range) = clip(spec)? {
            let trim = builder.add_audio_filter("input trim", c, open.trim_clock.filter(range))?;
            builder.connect(node, 0, trim, 0)?;
            node = trim;
        }
        Ok(Branch {
            builder,
            node,
            params,
        })
    }
    fn compile_stages(&mut self, sinks: Vec<(Pad, Vec<Hint>)>) -> Result<()> {
        for (index, hints) in self.plan.schedule(sinks)? {
            let stage = &mut self.plan.stages[index];
            let count = stage.branches.len();
            let chain = stage.chain.take().unwrap();
            let branch = self.compile_chain(chain, &hints)?;
            self.plan.stages[index].branches = if count == 1 {
                vec![Some(branch)]
            } else {
                split::branches(
                    branch,
                    count,
                    &self.pool,
                    self.policy == ErrorPolicy::Strict,
                )?
            };
        }
        Ok(())
    }
    fn compile_chain(&mut self, chain: Chain, hints: &[Hint]) -> Result<Branch> {
        let mut inputs = chain
            .inputs
            .into_iter()
            .map(|input| match input {
                Input::Pad(pad) => self.plan.take(pad),
                Input::Track(i, p) => self.input(i, p),
                Input::Label(_) => Err(bad("unresolved input label")),
            })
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
                let target = hints.iter().find(|h| {
                    matches!(h.format, Some(SampleFormat::F32 | SampleFormat::F64))
                        && h.layout.as_ref().is_none_or(|l| *l == c.channel_layout)
                });
                if needs_conversion && let Some(hint) = target {
                    c.sample_rate = hint.rate.unwrap_or(c.sample_rate);
                    c.format = hint.format.unwrap();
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
        } else {
            if inputs.len() != 1 {
                return Err(bad("single-input filter has extra input labels"));
            }
            let outputs: Vec<_> = hints
                .iter()
                .map(|h| {
                    AudioContract::new(
                        h.format.unwrap_or(c.format),
                        h.rate.unwrap_or(c.sample_rate),
                        h.layout.clone().unwrap_or_else(|| c.channel_layout.clone()),
                    )
                })
                .collect();
            inputs
                .pop()
                .unwrap()
                .filter(&chain.filters, &self.pool, &outputs, self.limit)?
        };
        Ok(branch)
    }
    fn output(
        &mut self,
        req: &TranscodeReq,
        pad: Pad,
        builder: &mut GraphBuilder,
    ) -> Result<(TrackDescriptor, Port)> {
        let branch = self.plan.take(pad)?;
        let c = contract(&branch.params);
        let id = match c.format {
            SampleFormat::U8 => CodecId::PcmU8,
            SampleFormat::S16 => CodecId::PcmS16le,
            SampleFormat::S32 => CodecId::PcmS32le,
            SampleFormat::F32 => CodecId::PcmF32le,
            SampleFormat::F64 => CodecId::PcmF64le,
            _ => return Err(bad("invalid packed format")),
        };
        let mut params = AudioStreamParams::new(c.sample_rate, c.format, c.channel_layout.clone());
        params.bits_per_coded_sample = branch.params.bits_per_coded_sample;
        let track = TrackDescriptor::new(
            TrackId(0),
            id,
            Rational::new(1, c.sample_rate as i32),
            StreamParams::Audio(params),
        );
        let stream = branch.compile(&c, &self.pool, req.strict)?;
        let node = builder.add_node(Box::new(Join::new(vec![stream], c, Mode::Concat)));
        Ok((
            track,
            Port {
                node,
                port: 0,
                decoded: true,
                format: "audio graph",
                timing: Default::default(),
                input_clip: None,
                trim_clock: Default::default(),
                copy_window: None,
            },
        ))
    }
}

pub(crate) struct Port {
    pub node: NodeId,
    pub port: usize,
    pub decoded: bool,
    pub format: &'static str,
    pub timing: crate::input_clock::SourceAudio,
    pub input_clip: Option<wedeo::graph::ClipRange>,
    pub trim_clock: crate::input_clock::InputTrimClock,
    pub copy_window: Option<wedeo::graph::ClipRange>,
}
pub fn build(
    req: &TranscodeReq,
    spec: &Request,
    reg: &Registry,
    policy: ErrorPolicy,
    builder: &mut GraphBuilder,
    out_fmt: &str,
) -> Result<(ContainerHeader, Vec<Port>)> {
    let mut plan = Plan::parse(spec.graph.as_deref())?;
    let mut demuxers = Vec::new();
    let mut headers = Vec::new();
    let mut stdin = false;
    let auto_probe = spec
        .graph
        .is_none()
        .then(|| crate::stream_map::selection_probe(out_fmt, &spec.physical))
        .flatten();
    let automatic = spec.graph.is_none() && spec.physical.is_empty() && spec.mapped.is_empty();
    for spec in &spec.inputs {
        if matches!(spec.path.as_str(), "-" | "pipe:0" | "pipe:")
            && std::mem::replace(&mut stdin, true)
        {
            return Err(bad("multiple stdin inputs"));
        }
        let demux = crate::input_clock::open_input(
            spec.clock.raw.as_ref(),
            reg,
            &spec.path,
            crate::input_clock::stdin_source(&spec.path),
            policy,
            req.input_purpose(Some(&spec.clock)),
            spec.clock.demux_options.with_probe(auto_probe),
        )?;
        let demux = crate::ops::prepare_image_input(reg, demux, req, automatic, out_fmt)?;
        let demux = crate::input_clock::video_probe::transcode_input(
            demux,
            req,
            spec.clock.demux_options.probe,
            out_fmt,
        )?;
        let mut header = demux.header().clone();
        spec.layouts.apply_input(&mut header)?;
        headers.push(header);
        demuxers.push(demux);
    }
    plan.bind_inputs(&headers, &spec.inputs)?;
    let mut outputs: Vec<_> = plan.implicit.drain(..).map(|pad| (0, pad)).collect();
    for (position, label) in &spec.mapped {
        let pad = plan
            .labels
            .get(label)
            .ok_or_else(|| bad(format!("missing graph output [{label}]")))?;
        outputs.push((*position, *pad));
    }
    let mut physical =
        crate::stream_map::ordered_enabled(&spec.physical, headers.iter(), |file, t| {
            match t.params.media_type() {
                MediaType::Audio => !spec.inputs[file].no_audio,
                MediaType::Video => !spec.inputs[file].no_video,
                _ => true,
            }
        })?
        .unwrap_or_else(|| {
            if spec.graph.is_some() {
                Vec::new()
            } else if crate::stream_map::single_audio_output(out_fmt) {
                crate::stream_map::best_audio(
                    headers
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !spec.inputs[*i].no_audio),
                )
                .map(|(file, port)| (0, file, port))
                .into_iter()
                .collect()
            } else {
                headers
                    .iter()
                    .enumerate()
                    .flat_map(|(i, s)| (0..s.tracks.len()).map(move |p| (0, i, p)))
                    .collect()
            }
        });
    physical.retain(
        |&(_, i, p)| match headers[i].tracks[p].params.media_type() {
            MediaType::Video => !req.no_video && !spec.inputs[i].no_video,
            MediaType::Audio => !req.no_audio && !spec.inputs[i].no_audio,
            _ => true,
        },
    );
    // Resolve the visible stream map first. A physical copy branch may need a
    // second cursor over the same source as a decoded filtergraph input.
    let limited = if req.shortest
        || req
            .codec_options
            .iter()
            .any(|(key, _)| key.split(':').next() == Some("frames"))
    {
        let mut mapped: Vec<_> = physical
            .iter()
            .map(|&(pos, i, p)| (pos, true, headers[i].tracks[p].params.media_type()))
            .chain(
                outputs
                    .iter()
                    .map(|(pos, _)| (*pos, false, MediaType::Audio)),
            )
            .collect();
        mapped.sort_by_key(|&(pos, physical, _)| (pos, physical));
        req.needs_output_sync(mapped.into_iter().map(|(_, _, kind)| kind))
    } else {
        false
    };
    if !limited && req.start_sec.is_none() && req.duration_sec.is_none() {
        let mut aliases = BTreeMap::new();
        let stores_edits = crate::ops::audio_edit_tracks(out_fmt, &req.codec_options)?;
        let mut audio = 0;
        for (position, i, p) in &mut physical {
            let track = &headers[*i].tracks[*p];
            if track.params.audio().is_none() {
                continue;
            }
            let ordinal = audio + outputs.iter().filter(|(pos, _)| pos <= position).count();
            audio += 1;
            if stores_edits(track, spec.inputs[*i].clock.offset_us != 0)
                && req.audio_encoder(ordinal) == Some("copy")
                && clip(&spec.inputs[*i])?.is_none()
            {
                let key = (*i, *p);
                let alias = match aliases.entry(key) {
                    std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        *e.insert(demuxers[*i].add_stored_edit_track(track.id)?)
                    }
                };
                if let Some(port) = alias {
                    *p = port;
                }
            }
        }
    }
    let mut copy_windows = vec![None; demuxers.len()];
    let mut copy_only = vec![spec.graph.is_none(); demuxers.len()];
    if spec.graph.is_none() {
        let mut audio = 0;
        for &(_, i, port) in &physical {
            match demuxers[i].header().tracks[port].params.media_type() {
                MediaType::Audio => {
                    copy_only[i] &= req.audio_encoder(audio) == Some("copy");
                    audio += 1;
                }
                MediaType::Video => copy_only[i] &= req.video_codec.as_deref() == Some("copy"),
                _ => {}
            }
        }
    }
    for (i, input) in spec.inputs.iter().enumerate() {
        if input.ss.is_some()
            && let Some(range) = clip(input)?
        {
            copy_windows[i] =
                input
                    .clock
                    .position_input(demuxers[i].as_mut(), range, copy_only[i])?;
        }
    }
    let mut opened = Vec::new();
    let mut enabled = vec![BTreeSet::new(); demuxers.len()];
    for &(_, file, port) in &physical {
        enabled[file].insert(port);
    }
    for stage in &plan.stages {
        if let Some(chain) = &stage.chain {
            for input in &chain.inputs {
                if let Input::Track(file, port) = input {
                    enabled[*file].insert(*port);
                }
            }
        }
    }
    for (((input, demux), ports), copy) in
        spec.inputs.iter().zip(demuxers).zip(enabled).zip(copy_only)
    {
        let source = demux.header();
        let timing = crate::input_clock::SourceAudio::for_input(
            source,
            out_fmt,
            headers[opened.len()].tracks.len(),
            Some(&input.clock),
        )?;
        let trim_clock = input.clock.trim_clock(source);
        let demux = input.clock.apply(demux, ports.into_iter(), copy)?;
        let mut header = demux.header().clone();
        input.layouts.apply_input(&mut header)?;
        opened.push(OpenInput {
            timing,
            trim_clock,
            header,
            packets: split::Source::packets(demux),
        });
    }
    let mut hdr = opened[0].header.clone();
    hdr.tracks.clear();
    let mut compiler = Compiler {
        pcm_errors: req.pcm_errors,
        reg,
        inputs: &spec.inputs,
        plan,
        pool: BufferPool::new(),
        policy,
        opened,
        limit: req.duration_sec,
    };
    let mut mapped_tracks: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &(_, i, p) in &physical {
        mapped_tracks.entry(i).or_default().insert(p);
    }
    let mut physical_sources = BTreeMap::new();
    for (i, tracks) in mapped_tracks {
        let tracks: Vec<_> = tracks.into_iter().collect();
        let node = compiler.opened[i].add_tracks(builder, &tracks)?;
        for (port, track) in tracks.into_iter().enumerate() {
            physical_sources.insert((i, track), (node, port));
        }
    }
    let mut mapped = physical.iter().peekable();
    let mut stream = 0;
    let mut ordinal = 0;
    let mut sinks = Vec::new();
    for &(position, pad) in &outputs {
        while let Some(&(_, i, p)) = mapped.next_if(|(pos, _, _)| *pos < position) {
            stream += 1;
            ordinal += usize::from(compiler.opened[i].header.tracks[p].params.audio().is_some());
        }
        sinks.push((pad, Hint::output(req, stream, ordinal)?));
        stream += 1;
        ordinal += 1;
    }
    compiler.compile_stages(sinks)?;
    let mut physical = physical.into_iter().peekable();
    let mut outputs = outputs.into_iter().peekable();
    let mut ports = Vec::new();
    loop {
        let next_map = physical.peek().map_or(usize::MAX, |(pos, _, _)| *pos);
        let (mut track, port) =
            if let Some((_, chain)) = outputs.next_if(|(pos, _)| *pos <= next_map) {
                compiler.output(req, chain, builder)?
            } else if let Some((_, i, p)) = physical.next() {
                let input = &compiler.opened[i];
                let (node, port) = physical_sources[&(i, p)];
                (
                    input.header.tracks[p].clone(),
                    Port {
                        node,
                        port,
                        decoded: false,
                        format: input.header.format_name,
                        timing: input.timing[p].clone(),
                        input_clip: clip(&spec.inputs[i])?,
                        trim_clock: compiler.opened[i].trim_clock,
                        copy_window: copy_windows[i],
                    },
                )
            } else {
                break;
            };
        track.id = TrackId(ports.len() as u32);
        hdr.tracks.push(track);
        ports.push(port);
    }
    Ok((hdr, ports))
}
