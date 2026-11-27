//! Streaming aoTuV encoder. Its public API delivers complete Ogg pages;
//! recover the access units here so every Wedeo muxer can use the encoder.
use ::ogg::reading::{BasePacketReader, PageParser};
use std::{
    collections::VecDeque,
    io,
    num::{NonZeroU8, NonZeroU32},
    sync::{Arc, Mutex},
};
use vorbis_enc::{BitrateManagementStrategy as Strategy, EncoderBuilder};
use wedeo_core::*;
use wedeo_syntax::vorbis::{Headers, PacketClock};
fn bad(e: impl std::fmt::Display) -> Error {
    Error::invalid_argument("vorbis", e.to_string())
}
struct PageSink(Arc<Mutex<VecDeque<::ogg::Packet>>>, BasePacketReader);
impl io::Write for PageSink {
    fn write(&mut self, page: &[u8]) -> io::Result<usize> {
        let invalid =
            || io::Error::new(io::ErrorKind::InvalidData, "incomplete Vorbis encoder page");
        let (header, rest) = page.split_at_checked(27).ok_or_else(invalid)?;
        let (mut parser, n) =
            PageParser::new(header.try_into().unwrap()).map_err(io::Error::other)?;
        let (laces, body) = rest.split_at_checked(n).ok_or_else(invalid)?;
        if parser.parse_segments(laces.to_vec()) != body.len() {
            return Err(invalid());
        }
        let parsed = parser
            .parse_packet_data(body.to_vec())
            .map_err(io::Error::other)?;
        let reader = &mut self.1;
        reader.push_page(parsed).map_err(io::Error::other)?;
        let mut out = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while let Some(packet) = reader.read_packet() {
            out.push_back(packet);
        }
        Ok(page.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
#[derive(Default)]
pub struct Config {
    pub quality: Option<f32>,
}
impl EncoderFactory for Config {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::Vorbis,
            name: "vorbis",
            long_name: "Vorbis (aoTuV)",
            media_type: MediaType::Audio,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        let a = t.params.audio().ok_or_else(|| bad("expected audio"))?;
        let ch = a.channel_layout.nb_channels as usize;
        if !matches!(pass, PassMode::Single)
            || a.format != SampleFormat::F32
            || !(1..=8).contains(&ch)
            || a.sample_rate == 0
            || a.sample_rate > i32::MAX as u32
        {
            return Err(bad("expected interleaved F32 audio with 1–8 channels"));
        }
        if a.channel_layout.wav_channel_mask() != Some(super::opus_encoder::MASKS[ch - 1]) {
            return Err(bad("unsupported Vorbis speaker layout"));
        }
        let strategy = if self.quality.is_some() || a.bit_rate == 0 {
            let q = self.quality.unwrap_or(3.0);
            if !(-1.0..=10.0).contains(&q) {
                return Err(bad("Vorbis quality must be -1 through 10"));
            }
            Strategy::QualityVbr {
                target_quality: q / 10.,
            }
        } else {
            Strategy::Abr {
                average_bitrate: NonZeroU32::new(u32::try_from(a.bit_rate).map_err(bad)?)
                    .ok_or_else(|| bad("invalid bitrate"))?,
            }
        };
        let mut stream = Stream {
            enc: None,
            packets: Arc::new(Mutex::new(VecDeque::new())),
            strategy,
            config: Vec::new(),
            clock: None,
            id: t.id,
            rate: a.sample_rate,
            ch,
            first: true,
            origin: None,
            next: 0,
            eos: false,
        };
        stream.init()?;
        Ok(Box::new(stream))
    }
}
struct Stream {
    enc: Option<vorbis_enc::Encoder<PageSink>>,
    packets: Arc<Mutex<VecDeque<::ogg::Packet>>>,
    strategy: Strategy,
    config: Vec<u8>,
    clock: Option<PacketClock>,
    id: TrackId,
    rate: u32,
    ch: usize,
    first: bool,
    origin: Option<i64>,
    next: i64,
    eos: bool,
}
impl Stream {
    fn init(&mut self) -> Result<()> {
        self.packets = Arc::new(Mutex::new(VecDeque::new()));
        let sink = PageSink(self.packets.clone(), BasePacketReader::new());
        self.enc = Some(
            EncoderBuilder::new(
                NonZeroU32::new(self.rate).unwrap(),
                NonZeroU8::new(self.ch as u8).unwrap(),
                sink,
            )
            .stream_serial(1)
            .bitrate_management_strategy(self.strategy)
            .build()
            .map_err(bad)?,
        );
        let headers: Vec<_> = self
            .packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
            .collect();
        let [id, tags, setup] = headers.as_slice() else {
            return Err(bad("missing aoTuV headers"));
        };
        let h = Headers {
            ident: &id.data,
            comment: Some(&tags.data),
            setup: &setup.data,
        };
        self.config = h.xiph_config();
        self.clock = Some(PacketClock::new(&h)?);
        Ok(())
    }
}
impl Encoder for Stream {
    fn extradata(&self) -> &[u8] {
        &self.config
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self
            .packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
        {
            return Ok(SendStatus::Full);
        }
        if self.eos {
            return if unit.is_none() {
                Ok(SendStatus::Accepted)
            } else {
                Err(bad("encoder at EOF"))
            };
        }
        if self.enc.is_none() {
            self.init()?;
        }
        let Some(unit) = unit else {
            self.enc.take().unwrap().finish().map_err(bad)?;
            self.eos = true;
            return Ok(SendStatus::Accepted);
        };
        let a = unit.as_audio().ok_or_else(|| bad("expected audio"))?;
        if a.sample_rate != self.rate
            || a.channel_layout.wav_channel_mask() != Some(super::opus_encoder::MASKS[self.ch - 1])
            || a.format != SampleFormat::F32
            || a.planes.len() != 1
        {
            return Err(bad("incompatible PCM block"));
        }
        let n = (a.nb_samples as usize)
            .checked_mul(self.ch * 4)
            .ok_or_else(|| bad("PCM size overflow"))?;
        let data = a.planes[0]
            .data()
            .get(..n)
            .ok_or_else(|| bad("truncated PCM"))?;
        if !data.is_empty() {
            self.origin.get_or_insert_with(|| {
                a.pts
                    .rescale(
                        a.time_base,
                        Rational::new(1, self.rate as i32),
                        Rounding::NearInf,
                    )
                    .get()
                    .unwrap_or(0)
            });
        }
        for chunk in data.chunks(1024 * self.ch * 4) {
            let mut planes = vec![Vec::with_capacity(chunk.len() / (self.ch * 4)); self.ch];
            for frame in chunk.chunks_exact(self.ch * 4) {
                for (ch, &src) in frame.as_chunks::<4>().0.iter().enumerate() {
                    planes[super::opus::VORBIS_ORDER[self.ch - 1][ch]]
                        .push(f32::from_ne_bytes(src));
                }
            }
            self.enc
                .as_mut()
                .unwrap()
                .encode_audio_block(&planes)
                .map_err(bad)?;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let p = self
            .packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        let Some(p) = p else {
            return Ok(if self.eos {
                RecvStatus::Eof
            } else {
                RecvStatus::NeedMore
            });
        };
        let dur = self.clock.as_mut().unwrap().duration(&p.data)?;
        if self.first {
            self.next = -dur;
            self.first = false;
        }
        let start = self.next;
        let end = if p.last_in_page() {
            i64::try_from(p.absgp_page()).map_err(bad)?
        } else {
            start + dur
        };
        if end < start {
            return Err(bad("nonmonotonic Vorbis granule"));
        }
        self.next = end;
        let mut out = Packet::new(
            Buffer::from_slice(&p.data),
            self.id,
            Rational::new(1, self.rate as i32),
        );
        out.pts = Timestamp::new(self.origin.unwrap_or(0).saturating_add(start));
        out.dts = out.pts;
        out.duration = end - start;
        out.flags |= PacketFlags::KEY;
        if p.last_in_stream() && out.duration < dur {
            out.side_data.push(SideData::SampleTrim {
                skip_start: 0,
                skip_end: (dur - out.duration) as u32,
            });
        }
        Ok(RecvStatus::Ready(out))
    }
    fn flush(&mut self) {
        self.enc = None;
        self.packets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.first = true;
        self.origin = None;
        self.next = 0;
        self.eos = false;
    }
}
