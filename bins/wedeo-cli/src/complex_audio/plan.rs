//! Resolve labelled and adjacent filter pads in declaration order.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Pad {
    pub stage: usize,
    index: usize,
}

#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct Hint {
    pub format: Option<SampleFormat>,
    pub rate: Option<u32>,
    pub layout: Option<ChannelLayout>,
}

impl Hint {
    pub fn output(req: &TranscodeReq, stream: usize, ordinal: usize) -> Result<Vec<Self>> {
        let codec = req.audio_encoder(ordinal);
        if codec == Some("copy") || audio_filters::expression(&req.codec_options, ordinal).is_some()
        {
            return Err(bad(
                "a filtered output requires an encoder and cannot use a separate simple filter",
            ));
        }
        let base = Self {
            format: None,
            rate: req.audio_rate(ordinal)?,
            layout: req.audio_layout(stream, ordinal)?,
        };
        let Some(codec) = codec.and_then(CodecId::from_name) else {
            return Ok(vec![base]);
        };
        // Offer every packed format the native encoder path can select. A float
        // filter may then satisfy the encoder's rate before the shared output.
        let mut hints = Vec::new();
        for source in [
            SampleFormat::F32,
            SampleFormat::F64,
            SampleFormat::S32,
            SampleFormat::S16,
            SampleFormat::U8,
            SampleFormat::S64,
        ] {
            let format = ops::compatible_audio_encoder_format(codec, source);
            Self {
                format: Some(format),
                ..base.clone()
            }
            .merge(&mut hints);
        }
        Ok(hints)
    }
    fn merge(self, choices: &mut Vec<Self>) {
        if let Some(other) = choices.iter_mut().find(|h| {
            h.format == self.format
                && (h.layout == self.layout || h.layout.is_none() || self.layout.is_none())
        }) {
            other.rate = other.rate.or(self.rate);
            if other.layout.is_none() {
                other.layout = self.layout;
            }
        } else {
            choices.push(self);
        }
    }
}

pub(super) enum Input {
    Label(String),
    Pad(Pad),
    Track(usize, usize),
}

pub(super) struct Stage {
    pub chain: Option<Chain>,
    pub branches: Vec<Option<Branch>>,
}

pub(super) struct Plan {
    pub stages: Vec<Stage>,
    pub labels: BTreeMap<String, Pad>,
    pub implicit: Vec<Pad>,
}

impl Plan {
    pub fn parse(graph: Option<&str>) -> Result<Self> {
        let mut plan = Self {
            stages: Vec::new(),
            labels: BTreeMap::new(),
            implicit: Vec::new(),
        };
        for chain in graph.into_iter().flat_map(|g| g.split(';')) {
            let mut adjacent = VecDeque::new();
            for filter in chain.split(',') {
                let mut text = filter.trim();
                let mut inputs = Vec::new();
                while text.starts_with('[') {
                    inputs.push(Input::Label(label(&mut text)?.to_owned()));
                }
                let (filter, mut trailing) = text.split_at(text.find('[').unwrap_or(text.len()));
                let filter = filter.trim();
                if filter.is_empty() || filter.contains(']') {
                    return Err(bad("invalid labelled audio filter"));
                }
                let (name, args) = filter.split_once('=').unwrap_or((filter, ""));
                let (count, join) = Mode::parse(name, args)?;
                let split = name == "asplit";
                let n = if split {
                    audio_filters::options(args, &["outputs"], &["outputs"])?
                        .get("outputs")
                        .unwrap_or(&"2")
                        .parse::<usize>()
                        .ok()
                        .filter(|n| (1..=1024).contains(n))
                        .ok_or_else(|| bad("asplit requires 1 to 1024 outputs"))?
                } else {
                    1
                };
                if inputs.len() > count {
                    return Err(bad(format!("{name} has too many input labels")));
                }
                while inputs.len() < count {
                    let Some(pad) = adjacent.pop_front() else {
                        break;
                    };
                    inputs.push(Input::Pad(pad));
                }
                plan.implicit.extend(adjacent.drain(..));
                let stage = plan.stages.len();
                for index in 0..n {
                    let pad = Pad { stage, index };
                    if trailing.is_empty() {
                        adjacent.push_back(pad);
                    } else if plan
                        .labels
                        .insert(label(&mut trailing)?.to_owned(), pad)
                        .is_some()
                    {
                        return Err(bad("duplicate graph output"));
                    }
                }
                if !trailing.is_empty() {
                    return Err(bad(format!("{name} has too many output labels")));
                }
                let filters = if split || join.is_some() { "" } else { filter };
                plan.stages.push(Stage {
                    chain: Some(Chain {
                        inputs,
                        filters: filters.to_owned(),
                        join,
                        count,
                    }),
                    branches: (0..n).map(|_| None).collect(),
                });
            }
            plan.implicit.extend(adjacent);
        }
        Ok(plan)
    }

    pub fn bind_inputs(
        &mut self,
        headers: &[ContainerHeader],
        inputs: &[FfmpegInputSpec],
    ) -> Result<()> {
        let mut unused = BTreeSet::new();
        for (i, header) in headers.iter().enumerate() {
            for (p, track) in header.tracks.iter().enumerate() {
                if !inputs[i].no_audio && track.params.audio().is_some() {
                    unused.insert((i, p));
                }
            }
        }
        for stage in &mut self.stages {
            for input in &mut stage.chain.as_mut().unwrap().inputs {
                if let Input::Label(name) = input {
                    *input = if let Some(&pad) = self.labels.get(name) {
                        Input::Pad(pad)
                    } else {
                        let (i, p) = port(name, headers)?;
                        if inputs[i].no_audio {
                            return Err(bad(format!(
                                "cannot decode disabled audio input [{name}]"
                            )));
                        }
                        unused.remove(&(i, p));
                        Input::Track(i, p)
                    };
                }
            }
        }
        let mut unused = unused.into_iter();
        for stage in &mut self.stages {
            let chain = stage.chain.as_mut().unwrap();
            while chain.inputs.len() < chain.count {
                let (i, p) = unused
                    .next()
                    .ok_or_else(|| bad("no unused audio stream for unlabelled input"))?;
                chain.inputs.push(Input::Track(i, p));
            }
        }
        // Several filter inputs can name the same demuxed track. Decode it once,
        // including a non-seekable input, and share its blocks like an explicit asplit.
        let mut readers: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (stage, desc) in self.stages.iter().enumerate() {
            for (i, input) in desc.chain.as_ref().unwrap().inputs.iter().enumerate() {
                if let Input::Track(file, port) = input {
                    readers.entry((*file, *port)).or_default().push((stage, i));
                }
            }
        }
        for ((file, port), consumers) in readers {
            if consumers.len() == 1 {
                continue;
            }
            let stage = self.stages.len();
            self.stages.push(Stage {
                chain: Some(Chain {
                    inputs: vec![Input::Track(file, port)],
                    filters: String::new(),
                    join: None,
                    count: 1,
                }),
                branches: (0..consumers.len()).map(|_| None).collect(),
            });
            for (index, (consumer, slot)) in consumers.into_iter().enumerate() {
                self.stages[consumer].chain.as_mut().unwrap().inputs[slot] =
                    Input::Pad(Pad { stage, index });
            }
        }
        Ok(())
    }

    /// Visit consumers before producers so all pad requirements are known before
    /// negotiating a shared format. Independent sinks may be mapped in either order.
    pub fn schedule(&self, mut pending: Vec<(Pad, Vec<Hint>)>) -> Result<Vec<(usize, Vec<Hint>)>> {
        let mut remaining: Vec<_> = self.stages.iter().map(|s| s.branches.len()).collect();
        let mut demands: Vec<Vec<Option<Vec<Hint>>>> =
            remaining.iter().map(|&n| vec![None; n]).collect();
        let mut order = Vec::new();
        while let Some((pad, hints)) = pending.pop() {
            if demands[pad.stage][pad.index].replace(hints).is_some() {
                return Err(bad("already consumed graph output label"));
            }
            remaining[pad.stage] -= 1;
            if remaining[pad.stage] != 0 {
                continue;
            }
            let mut choices = Vec::new();
            for hint in demands[pad.stage].iter().flatten().flatten() {
                hint.clone().merge(&mut choices);
            }
            for input in &self.stages[pad.stage].chain.as_ref().unwrap().inputs {
                if let Input::Pad(source) = input {
                    pending.push((*source, choices.clone()));
                }
            }
            order.push((pad.stage, choices));
        }
        if order.len() != self.stages.len() {
            return Err(bad("unconnected output label or cycle in audio graph"));
        }
        order.reverse();
        Ok(order)
    }

    pub fn take(&mut self, pad: Pad) -> Result<Branch> {
        self.stages[pad.stage].branches[pad.index]
            .take()
            .ok_or_else(|| bad("cyclic or already consumed graph output label"))
    }
}

fn label<'a>(text: &mut &'a str) -> Result<&'a str> {
    let (name, rest) = text
        .strip_prefix('[')
        .and_then(|s| s.split_once(']'))
        .filter(|(name, _)| !name.is_empty() && !name.contains('['))
        .ok_or_else(|| bad("invalid audio graph label"))?;
    *text = rest.trim_start();
    Ok(name)
}
