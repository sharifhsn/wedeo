//! Re-evaluate the user filter sequence when decoded pictures change geometry.
use super::{FieldMode, Step, operation, steps};
use std::sync::Arc;
use wedeo::core::*;
use wedeo::graph::VideoFilter;
use wedeo::video_ops::{CompiledSws, CpuSwsBackend, SwsOpList, VideoContract};

pub(crate) struct Request {
    pub expression: Option<String>,
    pub size: Option<(u32, u32)>,
    pub flags: Option<String>,
    pub range: Option<String>,
    pub strict: bool,
    pub elementary_clock: Option<Rational>,
}

enum Stage {
    Repack(PixelLayout, ColorDesc),
    Geometry(super::geometry::Filter),
    Field(FieldMode),
    Scale(Box<dyn CompiledSws>),
}

#[derive(Default)]
struct Program {
    stages: Vec<Stage>,
    ops: Vec<SwsOpList>,
}

impl Program {
    fn append(&mut self, mut input: VideoContract, sequence: &[Step]) -> Result<VideoContract> {
        for step in sequence {
            if let Some(mut geometry) = step.geometry.clone() {
                input = geometry.negotiate(&input)?;
                self.stages.push(Stage::Geometry(geometry));
            } else if let Some(field) = step.field {
                self.stages.push(Stage::Field(field));
            } else {
                let mut unpacked = step.clone();
                let final_color = wedeo::video_ops::planar::rgb::output_color(
                    input.layout,
                    step.layout,
                    ColorDesc {
                        matrix: step.output_matrix,
                        range: step.output_range,
                        chroma_location: step.output_location,
                        ..input.color
                    },
                );
                let original_layout = input.layout;
                let packed_output = super::packing::working(step.layout);
                if let Some(planar) = super::packing::working(input.layout)
                    && (step.layout != input.layout
                        || step.size != (input.width, input.height)
                        || step.input_range != step.output_range)
                {
                    let planar = if matches!(input.layout, PixelLayout::YA8 | PixelLayout::YA16LE)
                        && step.layout.alpha == AlphaMode::None
                        && step.layout.model != ColorModel::Rgb
                    {
                        PixelLayout {
                            depth: input.layout.depth,
                            ..PixelLayout::GRAY8
                        }
                    } else {
                        planar
                    };
                    if input.layout == PixelLayout::XYZ12LE {
                        input.color = wedeo::video_ops::planar::rgb::output_color(
                            input.layout,
                            planar,
                            input.color,
                        );
                        unpacked.input_range = input.color.range;
                        unpacked.input_matrix = input.color.matrix;
                    }
                    self.stages.push(Stage::Repack(planar, input.color));
                    input.layout = planar;
                }
                if let Some(planar) = packed_output.filter(|_| input.layout != step.layout) {
                    unpacked.layout = planar;
                    if step.layout == PixelLayout::XYZ12LE {
                        unpacked.output_range = ColorRange::Full;
                        unpacked.output_matrix = MatrixCoefficients::Identity;
                    }
                }
                if let Some((output, ops, backend)) = operation(
                    &input,
                    &unpacked,
                    false,
                    matches!(original_layout, PixelLayout::NV12 | PixelLayout::NV21),
                    matches!(
                        step.layout,
                        PixelLayout::YUYV422
                            | PixelLayout::UYVY422
                            | PixelLayout::YA16LE
                            | PixelLayout::YA8
                            | PixelLayout::NV12
                            | PixelLayout::NV21
                    )
                    .then_some(step.layout),
                )? {
                    let default = CpuSwsBackend::new();
                    let compiled = backend.as_deref().unwrap_or(&default).compile(&ops)?;
                    self.stages.push(Stage::Scale(compiled));
                    self.ops.push(ops);
                    input = output;
                }
                if packed_output.is_some() && input.layout != step.layout {
                    input.color = final_color;
                    self.stages.push(Stage::Repack(step.layout, final_color));
                    input.layout = step.layout;
                }
            }
        }
        Ok(input)
    }
}

pub(super) struct CpuChain {
    request: Request,
    input: VideoContract,
    output: VideoContract,
    reported: Vec<SwsOpList>,
    stages: Vec<Stage>,
    pool: Arc<BufferPool>,
}

impl CpuChain {
    pub fn new(input: VideoContract, sequence: &[Step], request: Request) -> Result<Self> {
        let mut program = Program::default();
        let output = program.append(input.clone(), sequence)?;
        Ok(Self {
            request,
            input,
            output,
            reported: program.ops,
            stages: program.stages,
            pool: BufferPool::new(),
        })
    }

    fn rebuild(&mut self, frame: &VideoFrame) -> Result<()> {
        let req = &self.request;
        let mut v = VideoStreamParams::new(frame.width, frame.height, frame.layout);
        v.color = frame.color;
        v.crop = frame.crop;
        v.sar = frame.sar;
        v.display_matrix = Some(self.input.display_matrix);
        let mut input = VideoContract::new(v.width, v.height, v.layout)
            .with_color(v.color)
            .with_crop(v.crop);
        input.display_matrix = self.input.display_matrix;
        // FFmpeg rebuilds scaler_out after a format change, even if the input
        // later returns to its original size. User filters negotiate first;
        // the output scaler negotiates the encoder's fixed format and size.
        let fixed_size = (self.output.width, self.output.height);
        if req.strict && req.size.is_none() {
            let user = steps(
                req.expression.as_deref(),
                None,
                req.flags.as_deref(),
                &v,
                Some(self.output.layout),
                req.range.as_deref(),
            )?;
            let mut intermediate = input.clone();
            if let Some(step) = user.last() {
                (intermediate.width, intermediate.height) = step.size;
                intermediate.layout = step.layout;
            }
            let losses = wedeo::graph::classify_video_conversion_loss(&intermediate, &self.output);
            if !losses.is_empty() {
                return Err(Error::invalid_argument(
                    "scale",
                    format!(
                        "strict mode rejected implicit resize: {}",
                        losses.join(", ")
                    ),
                ));
            }
        }
        let sequence = steps(
            req.expression.as_deref(),
            Some(req.size.unwrap_or(fixed_size)),
            req.flags.as_deref(),
            &v,
            Some(self.output.layout),
            req.range.as_deref(),
        )?;
        let mut program = Program::default();
        program.append(input.clone(), &sequence)?;
        self.stages = program.stages;
        self.input = input;
        Ok(())
    }
}

impl VideoFilter for CpuChain {
    fn negotiate(&mut self, _: &VideoContract) -> Result<VideoContract> {
        Ok(self.output.clone())
    }
    fn scaling_operations(&self) -> &[SwsOpList] {
        &self.reported
    }
    fn process(&mut self, mut frame: VideoFrame, _: &BufferPool) -> Result<Option<VideoFrame>> {
        if (frame.width, frame.height, frame.layout)
            != (self.input.width, self.input.height, self.input.layout)
        {
            self.rebuild(&frame)?;
        }
        if let Some(base) = self.request.elementary_clock {
            frame.pts = frame.pts.rescale(frame.time_base, base, Rounding::NearInf);
            frame.duration = rescale_q(frame.duration, frame.time_base, base).max(1);
            frame.time_base = base;
        }
        for stage in &mut self.stages {
            match stage {
                Stage::Repack(target, color) => {
                    frame = super::packing::convert(frame, *target)?;
                    frame.color = *color;
                }
                Stage::Geometry(filter) => frame = filter.apply(frame, Some(&self.pool))?,
                Stage::Field(mode) => mode.apply(&mut frame),
                Stage::Scale(scale) => {
                    frame = scale.execute(&frame, &self.pool)?;
                }
            }
        }
        Ok(Some(frame))
    }
}
