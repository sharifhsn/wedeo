//! Field-aware planar scaling using independent top and bottom filter plans.
use super::PlanarBackend;
use crate::{CompiledSws, SwsBackend, SwsOpList};
use std::sync::Arc;
use wedeo_core::*;

pub struct FieldBackend {
    pub planar: PlanarBackend,
    pub force: bool,
}
impl SwsBackend for FieldBackend {
    fn compile(&self, ops: &SwsOpList) -> Result<Box<dyn CompiledSws>> {
        let fits = |c: &crate::VideoContract| {
            // swscale.c validates that the stored chroma lines cover both
            // fields; in 4:2:0, a height of 4n+2 is one bottom line short.
            c.height >= 2
                && (0..c.layout.plane_count()).all(|i| {
                    let (_, h) = c.layout.plane_dims(c.width, c.height, i).unwrap();
                    (0..2).all(|p| {
                        let top = usize::from(p == 0);
                        let field_h = (c.height + top as u32) / 2;
                        c.layout
                            .plane_dims(c.width, field_h, i)
                            .is_some_and(|(_, need)| need <= (h + top) / 2)
                    })
                })
        };
        let field = |p: usize| {
            let mut plan = ops.clone();
            plan.src.height = (ops.src.height + u32::from(p == 0)) / 2;
            plan.dst.height = (ops.dst.height + u32::from(p == 0)) / 2;
            plan.ops = SwsOpList::build(&plan.src, &plan.dst, ops.options)?.ops;
            self.planar.compile_field(&plan, Some(p))
        };
        Ok(Box::new(Fields {
            progressive: self.planar.compile(ops)?,
            fields: if fits(&ops.src) && fits(&ops.dst) {
                Some([field(0)?, field(1)?])
            } else {
                None
            },
            force: self.force,
            height: ops.dst.height,
        }))
    }
}
struct Fields {
    progressive: Box<dyn CompiledSws>,
    fields: Option<[Box<dyn CompiledSws>; 2]>,
    force: bool,
    height: u32,
}
fn view(frame: &VideoFrame, p: usize) -> Result<VideoFrame> {
    let mut part = frame.clone();
    part.height = (frame.height + u32::from(p == 0)) / 2;
    let planes = part
        .planes_mut()
        .ok_or_else(|| Error::unsupported("scale", "expected CPU field planes"))?;
    for (i, plane) in planes.iter_mut().enumerate() {
        let (w, h) = frame
            .layout
            .plane_dims(frame.width, (frame.height + u32::from(p == 0)) / 2, i)
            .ok_or_else(|| Error::invalid_data("scale", "bad field geometry"))?;
        let offset = plane
            .origin_offset
            .checked_add_signed(if p == 0 { 0 } else { plane.stride })
            .ok_or_else(|| Error::invalid_data("scale", "invalid field offset"))?;
        let stride = plane
            .stride
            .checked_mul(2)
            .ok_or_else(|| Error::invalid_data("scale", "invalid field stride"))?;
        *plane = BorderedPlane::from_buffer(plane.buffer.clone(), offset, stride, w, h);
    }
    Ok(part)
}
impl CompiledSws for Fields {
    fn execute(&mut self, frame: &VideoFrame, pool: &Arc<BufferPool>) -> Result<VideoFrame> {
        if !self.force && !frame.flags.contains(FrameFlags::INTERLACED) {
            return self.progressive.execute(frame, pool);
        }
        let fields = self
            .fields
            .as_mut()
            .ok_or_else(|| Error::invalid_data("scale", "insufficient rows for separate fields"))?;
        let top = fields[0].execute(&view(frame, 0)?, pool)?;
        let bottom = fields[1].execute(&view(frame, 1)?, pool)?;
        let fields = [
            top.planes()
                .ok_or_else(|| Error::internal("scale", "missing top field"))?,
            bottom
                .planes()
                .ok_or_else(|| Error::internal("scale", "missing bottom field"))?,
        ];
        let mut output = Vec::with_capacity(fields[0].len());
        for (i, (even, odd)) in fields[0].iter().zip(fields[1]).enumerate() {
            let source = [even, odd];
            let (w, h) = top
                .layout
                .plane_dims(top.width, self.height, i)
                .ok_or_else(|| Error::invalid_data("scale", "invalid output field"))?;
            let mut target = BorderedPlane::new_reused(pool, w, h, BorderPadding::NONE);
            for y in 0..h {
                let src = source[y % 2]
                    .row(y / 2)
                    .ok_or_else(|| Error::invalid_data("scale", "short output field"))?;
                target.row_mut(y).unwrap().copy_from_slice(src);
            }
            output.push(target);
        }
        let mut out = top;
        out.height = self.height;
        out.storage = VideoStorage::Cpu(output);
        out.flags.insert(FrameFlags::INTERLACED);
        Ok(out)
    }
    fn blend_overlay(
        &mut self,
        dst: &mut VideoFrame,
        overlays: &[PositionedPlane],
        pool: &Arc<BufferPool>,
    ) -> Result<()> {
        self.progressive.blend_overlay(dst, overlays, pool)
    }
}
