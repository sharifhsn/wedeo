//! AC-3 syncframes and E-AC-3 access units (independent plus dependent frames).
use crate::bad;
use wedeo_core::*;
use wedeo_syntax::{
    ac3::{EnhancedHeader, Header},
    raw::{ElementaryFramer, FrameParams, FrameStep},
};

pub(crate) struct Dolby {
    codec: CodecId,
    geometry: Option<(u32, ChannelLayout)>,
}
impl Dolby {
    pub fn new(codec: CodecId) -> Self {
        Self {
            codec,
            geometry: None,
        }
    }
}
impl ElementaryFramer for Dolby {
    fn format_name(&self) -> &'static str {
        self.codec.name()
    }
    fn codec_id(&self) -> CodecId {
        self.codec
    }
    fn initial_params(&self) -> StreamParams {
        StreamParams::Audio(AudioStreamParams::new(
            0,
            SampleFormat::F32Planar,
            ChannelLayout::unspec(0),
        ))
    }
    fn probe(_: &[u8]) -> u8 {
        0
    }
    fn next_unit(&mut self, b: &[u8], eof: bool) -> Result<FrameStep> {
        if b.len() < 8 {
            return Ok(FrameStep::NeedMore);
        }
        let (size, samples, params) = if self.codec == CodecId::Ac3 {
            let h = Header::parse(b)?;
            if b.len() < h.bytes {
                return Ok(FrameStep::NeedMore);
            }
            (h.bytes, 1536, h.config.params())
        } else {
            let h = EnhancedHeader::parse(b)?;
            if h.stream_type == 1 || h.substream != 0 {
                return Err(bad("expected independent E-AC-3 program zero"));
            }
            let mut at = h.bytes;
            let mut dependent = 0;
            loop {
                if at > b.len() {
                    return Ok(FrameStep::NeedMore);
                }
                if at == b.len() && eof {
                    break;
                }
                if b.len() - at < 8 {
                    return Ok(FrameStep::NeedMore);
                }
                let next = EnhancedHeader::parse(&b[at..])?;
                if next.stream_type != 1 {
                    break;
                }
                dependent += 1;
                if dependent > 8 || next.rate != h.rate || next.blocks != h.blocks {
                    return Err(bad("inconsistent dependent E-AC-3 frame"));
                }
                at += next.bytes;
            }
            (at, h.blocks as i64 * 256, h.params_for_unit(&b[..at])?)
        };
        let rate = params.sample_rate;
        let key = (rate, params.channel_layout.clone());
        if self.geometry.as_ref().is_some_and(|old| old != &key) {
            return Err(crate::unsupported(
                "Dolby audio configuration changed within a PID",
            ));
        }
        let stream_params = self
            .geometry
            .is_none()
            .then_some(StreamParams::Audio(params));
        self.geometry = Some(key);
        Ok(FrameStep::Emit {
            range: 0..size,
            consume: size,
            is_key: true,
            params: Some(FrameParams {
                duration: Some(samples),
                time_base: Some(Rational::new(1, rate as i32)),
                stream_params,
            }),
        })
    }
    fn reset(&mut self) {
        self.geometry = None;
    }
}

pub(crate) fn canonical(codec: CodecId, mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    while !data.is_empty() {
        let n = if codec == CodecId::Ac3 {
            let h = Header::parse(data)?;
            out.extend_from_slice(&h.canonical(data)?);
            h.bytes
        } else {
            let h = EnhancedHeader::parse(data)?;
            let n = h.unit_bytes(data)?;
            out.extend_from_slice(&h.canonical_unit(&data[..n])?);
            n
        };
        data = &data[n..];
    }
    Ok(out)
}
