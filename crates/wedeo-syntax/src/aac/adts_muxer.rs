//! ADTS carriage of raw MPEG-4 AAC access units (libavformat/adtsenc.c).
use super::*;
use wedeo_core::{
    ByteSink, ContainerHeader, MediaType, Muxer, MuxerDescriptor, MuxerFactory, Packet, SideData,
    TrackId,
};

const MAX_FRAME_BYTES: usize = (1 << 13) - 1;

/// Space for a raw access unit after the transport header and in-band
/// program configuration. Reserving the prefix also covers the first frame.
pub fn adts_payload_limit(asc: &[u8]) -> Result<usize> {
    Ok(MAX_FRAME_BYTES - ADTS_HEADER_SIZE - Config::parse(asc)?.pce.len())
}

pub struct AdtsMuxerFactory;
impl MuxerFactory for AdtsMuxerFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "adts",
            long_name: "Audio Data Transport Stream",
            extensions: &["aac", "adts"],
            mime_types: &["audio/aac"],
            default_audio: CodecId::Aac,
            default_video: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(AdtsMuxer {
            sink,
            track: None,
            config: None,
        }))
    }
}

struct Config {
    header: AdtsHeader,
    pce: Vec<u8>,
    wrote_pce: bool,
    asc: Vec<u8>,
    counter: Option<Box<rusty_aac::decode::Decoder>>,
}
impl Config {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut br = BitReader::new(data);
        let mut object_type = read_object_type(&mut br)?;
        let (sampling_index, sample_rate) = read_sample_rate(&mut br)?;
        let channel_config = br.read_bits(4)? as u8;
        if matches!(object_type, aot::SBR | aot::PS) {
            read_sample_rate(&mut br)?;
            object_type = read_object_type(&mut br)?;
        }
        if !(1..=4).contains(&object_type) || sampling_index > 12 || channel_config > 7 {
            return Err(Error::unsupported(
                "aac/adts",
                "AAC object type, explicit rate or channel configuration cannot be represented in ADTS",
            ));
        }
        if br.read_bits(3)? != 0 {
            return Err(Error::unsupported(
                "aac/adts",
                "960-sample windows, core dependencies and GA extensions cannot be represented in ADTS",
            ));
        }
        let pce = if channel_config == 0 {
            let mut out = BitWriter::new();
            out.write_bits(5, 3); // ID_PCE
            copy_pce(&mut br, &mut out)?;
            out.finish()
        } else {
            Vec::new()
        };
        let header = AdtsHeader {
            mpeg_version: 0,
            protection_absent: true,
            object_type,
            sampling_index,
            sample_rate,
            private_bit: false,
            channel_config,
            channels: MPEG4_AUDIO_CHANNELS[usize::from(channel_config)],
            original_copy: false,
            home: false,
            frame_length: 7,
            buffer_fullness: 0x7ff,
            num_raw_data_blocks: 1,
        };
        Ok(Self {
            header,
            pce,
            wrote_pce: false,
            asc: data.to_vec(),
            counter: None,
        })
    }
    fn raw_blocks(&mut self, packet: &Packet) -> Result<u8> {
        if let Some(n) = packet.side_data.iter().find_map(|s| match s {
            SideData::AacRawBlocks(n) => Some(*n),
            _ => None,
        }) {
            return Ok(n);
        }
        // Container timestamps can describe one AU even when the sample
        // physically carries several. Only AAC syntax determines the count.
        if self.counter.is_none() {
            let asc = rusty_aac::config::parse(&self.asc)
                .map_err(|e| Error::invalid_data("adts", e.to_string()))?;
            let decoder = rusty_aac::decode::Decoder::with_stream_config(asc)
                .map_err(|e| Error::unsupported("adts", e.to_string()))?;
            self.counter = Some(Box::new(decoder));
        }
        decode_raw_blocks(self.counter.as_mut().unwrap(), packet.data.data())
            .map(|(_, count)| count)
            .map_err(|e| Error::invalid_data("adts", e.to_string()))
    }

    fn matches_original(&self, frame: &[u8], data: &[u8]) -> bool {
        let Ok(h) = parse_adts_header(frame) else {
            return false;
        };
        if usize::from(h.frame_length) != frame.len()
            || (h.num_raw_data_blocks != 1 && !h.protection_absent)
            || (h.object_type, h.sampling_index, h.channel_config)
                != (
                    self.header.object_type,
                    self.header.sampling_index,
                    self.header.channel_config,
                )
        {
            return false;
        }
        // A caller may replace a packet payload (even with one of equal size).
        // Reuse a CRC or transport prefix only if it covers the actual output.
        let Some(prefix) = frame
            .get(h.header_size()..)
            .and_then(|body| body.strip_suffix(data))
        else {
            return false;
        };
        prefix == self.pce || (self.wrote_pce && prefix.is_empty())
    }
}

struct AdtsMuxer {
    sink: Box<dyn ByteSink>,
    track: Option<TrackId>,
    config: Option<Config>,
}
impl Muxer for AdtsMuxer {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [track] = h.tracks.as_slice() else {
            return Err(Error::unsupported(
                "adts",
                "one AAC audio track is required",
            ));
        };
        if self.track.is_some()
            || track.codec_id != CodecId::Aac
            || track.params.media_type() != MediaType::Audio
        {
            return Err(Error::invalid_argument(
                "adts",
                "expected one AAC audio track",
            ));
        }
        let a = track.params.audio().unwrap();
        if !a.extradata.is_empty() {
            self.config = Some(Config::parse(&a.extradata)?);
        }
        self.track = Some(track.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.track != Some(p.track_id) {
            return Err(Error::invalid_argument("adts", "unexpected packet track"));
        }
        let data = p.data.data();
        if data.is_empty() {
            return Ok(());
        }
        for side in &p.side_data {
            if let SideData::NewExtradata(config) = side {
                self.config = Some(Config::parse(config.data())?);
            }
        }
        if let Some(config) = &mut self.config {
            if let Some(frame) = p.side_data.iter().find_map(|sd| match sd {
                SideData::OriginalAdtsFrame(raw) if config.matches_original(raw.data(), data) => {
                    Some(raw.data())
                }
                _ => None,
            }) {
                config.wrote_pce = true;
                return self
                    .sink
                    .write_all(frame)
                    .map_err(|e| Error::io("adts", &e));
            }
            let prefix_len = if config.wrote_pce {
                0
            } else {
                config.pce.len()
            };
            let size = data
                .len()
                .checked_add(ADTS_HEADER_SIZE + prefix_len)
                .filter(|n| *n <= MAX_FRAME_BYTES)
                .ok_or_else(|| {
                    Error::invalid_data("adts", "AAC frame exceeds 13-bit ADTS length")
                })?;
            config.header.num_raw_data_blocks = config.raw_blocks(p)?;
            let prefix = &config.pce[..prefix_len];
            config.header.frame_length = size as u16;
            self.sink
                .write_all(&build_adts_header(&config.header)?)
                .map_err(|e| Error::io("adts", &e))?;
            self.sink
                .write_all(prefix)
                .map_err(|e| Error::io("adts", &e))?;
            config.wrote_pce = true;
        } else {
            let header = parse_adts_header(data)?;
            if usize::from(header.frame_length) != data.len() {
                return Err(Error::invalid_data(
                    "adts",
                    "expected a complete ADTS frame when AudioSpecificConfig is absent",
                ));
            }
        }
        self.sink.write_all(data).map_err(|e| Error::io("adts", &e))
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(|e| Error::io("adts", &e))
    }
}
