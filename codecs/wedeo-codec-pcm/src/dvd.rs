use wedeo_core::*;
use wedeo_syntax::dvd_pcm::Header;

pub(super) struct Factory;
impl DecoderFactory for Factory {
    fn descriptor(&self) -> &DecoderDescriptor {
        &DecoderDescriptor {
            codec_id: CodecId::PcmDvd,
            name: "pcm_dvd",
            long_name: "DVD-Video linear PCM",
            media_type: MediaType::Audio,
        }
    }
    fn open(&self, _: &TrackDescriptor, _: CodecContext) -> Result<Box<dyn Decoder>> {
        Ok(Box::new(Reader {
            header: None,
            tail: Vec::new(),
            ready: None,
            drained: false,
            health: StreamHealth::new(),
        }))
    }
}
struct Reader {
    header: Option<[u8; 3]>,
    tail: Vec<u8>,
    ready: Option<AudioBlock>,
    drained: bool,
    health: StreamHealth,
}
impl Decoder for Reader {
    fn send_packet(&mut self, p: Option<&Packet>) -> Result<SendStatus> {
        if self.ready.is_some() {
            return Ok(SendStatus::Full);
        }
        let Some(p) = p else {
            self.drained = true;
            return Ok(SendStatus::Accepted);
        };
        if self.drained {
            return Err(Error::invalid_data("pcm_dvd", "packet after EOS"));
        }
        let b = p.data.data();
        let h = Header::parse(b)?;
        let config = [b[0] & 0xe0, b[1], b[2]];
        if self.header != Some(config) {
            self.tail.clear();
            self.header = Some(config);
        }
        self.tail.extend_from_slice(&b[3..]);
        let blocks = self.tail.len() / h.block_bytes;
        if blocks == 0 {
            return Ok(SendStatus::Accepted);
        }
        let used = blocks * h.block_bytes;
        let input = &self.tail[..used];
        let frames = blocks * h.block_frames;
        let params = h.params();
        let mut output =
            Buffer::new(frames * h.channels as usize * params.format.bytes_per_sample());
        let dst = output
            .try_data_mut()
            .ok_or_else(|| Error::internal("pcm_dvd", "shared PCM buffer"))?;
        if h.bits == 16 {
            for (wire, sample) in input
                .as_chunks::<2>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<2>().0)
            {
                *sample = i16::from_be_bytes(*wire).to_ne_bytes();
            }
        } else {
            let group = if h.channels == 1 { 2 } else { 4 };
            let mut samples = dst.as_chunks_mut::<4>().0.iter_mut();
            for wire in input.chunks_exact(group * h.bits as usize / 8) {
                let (high, low) = wire.split_at(group * 2);
                for (i, hi) in high.as_chunks::<2>().0.iter().enumerate() {
                    let top = i32::from(i16::from_be_bytes(*hi)) << 16;
                    let value = if h.bits == 24 {
                        top | (i32::from(low[i]) << 8)
                    } else {
                        let nibble = if i % 2 == 0 {
                            low[i / 2] >> 4
                        } else {
                            low[i / 2] & 15
                        };
                        top | (i32::from(nibble) << 12)
                    };
                    *samples.next().expect("one output per coded sample") = value.to_ne_bytes();
                }
            }
        }
        self.tail.drain(..used);
        let mut block = AudioBlock::new(
            vec![output],
            frames as u32,
            params.format,
            h.rate,
            params.channel_layout,
        );
        block.pts = p.pts;
        block.time_base = p.time_base;
        block.duration = rescale_q(frames as i64, Rational::new(1, h.rate as i32), p.time_base);
        self.ready = Some(block);
        Ok(SendStatus::Accepted)
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        Ok(if let Some(b) = self.ready.take() {
            RecvStatus::Ready(MediaUnit::Audio(b))
        } else if self.drained {
            RecvStatus::Eof
        } else {
            RecvStatus::NeedMore
        })
    }
    fn flush(&mut self) {
        self.tail.clear();
        self.ready = None;
        self.header = None;
        self.drained = false;
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
}
