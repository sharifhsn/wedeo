//! Wait for each FLAC encoder's first filtered frame before writing STREAMINFO.
use std::sync::{Arc, OnceLock};
use wedeo::core::*;

pub(crate) type BlockChoices = Vec<(TrackId, Arc<OnceLock<u32>>)>;

use crate::stream_map::output_option as option;

pub(crate) struct Precision {
    pub format: Option<SampleFormat>,
    bits: i32,
    experimental: bool,
}

impl Precision {
    pub fn parse(
        opts: &[(String, String)],
        track: TrackId,
        ordinal: usize,
        channels: u32,
    ) -> Result<Self> {
        let get = |name| option(opts, name, track.0, "a", ordinal);
        let format = match get("sample_fmt") {
            None => None,
            Some("s16") => Some(SampleFormat::S16),
            Some("s32") => Some(SampleFormat::S32),
            Some("s16p") if channels == 1 => Some(SampleFormat::S16),
            Some("s32p") if channels == 1 => Some(SampleFormat::S32),
            Some(fmt) => {
                return Err(Error::invalid_argument(
                    "flac",
                    format!("unsupported sample format {fmt}"),
                ));
            }
        };
        let bits = get("bits_per_raw_sample")
            .unwrap_or("0")
            .parse()
            .map_err(|_| Error::invalid_argument("flac", "invalid bits_per_raw_sample"))?;
        let compliance = match get("strict").unwrap_or("normal") {
            "experimental" => -2,
            "unofficial" => -1,
            "normal" => 0,
            "strict" | "true" => 1,
            "very" => 2,
            v => v
                .parse()
                .map_err(|_| Error::invalid_argument("flac", "invalid standard compliance"))?,
        };
        Ok(Self {
            format,
            bits,
            experimental: compliance <= -2,
        })
    }

    pub fn coded_bits(&self, format: SampleFormat, source_bits: u32) -> u32 {
        if format == SampleFormat::S16 {
            return 16;
        }
        // encode.c defaults an unknown raw width to the encoder's sample
        // format. flacenc.c admits more than 24 only in experimental mode.
        let bits = match (self.bits, source_bits) {
            (0, 0) => 32,
            (0, n) => n as i32,
            (n, _) => n,
        };
        if self.experimental && bits > 24 {
            32
        } else {
            24
        }
    }
}

pub(crate) fn frame_size(opts: &[(String, String)], stream: u32, ordinal: usize) -> Result<u32> {
    let Some(size) = option(opts, "frame_size", stream, "a", ordinal) else {
        return Ok(0);
    };
    size.parse()
        .ok()
        .filter(|&n| n == 0 || (16..=65535).contains(&n))
        .ok_or_else(|| {
            Error::invalid_argument(
                "flac",
                "frame_size must be zero (automatic) or 16 through 65535",
            )
        })
}

struct QueueLimit {
    packets: usize,
    bytes: usize,
    capacity: usize,
    max_packets: usize,
    threshold: usize,
}
impl QueueLimit {
    fn add(&mut self, bytes: usize) -> Result<()> {
        self.bytes = self.bytes.saturating_add(bytes);
        // ffmpeg_sched.c applies the byte threshold when growing a stream's FIFO.
        if self.packets == self.capacity {
            let next = self.capacity.saturating_mul(2);
            self.capacity = if self.bytes > self.threshold {
                next.min(self.max_packets)
            } else {
                next
            };
            if self.capacity <= self.packets {
                return Err(Error::invalid_data(
                    "flac",
                    "too many packets buffered for output stream before its header was ready",
                ));
            }
        }
        self.packets += 1;
        Ok(())
    }
}

pub(crate) fn muxer(
    inner: Box<dyn Muxer>,
    choices: BlockChoices,
    header: &ContainerHeader,
    opts: &[(String, String)],
) -> Result<Box<dyn Muxer>> {
    if choices.is_empty() {
        return Ok(inner);
    }
    let mut limits = Vec::new();
    for (i, t) in header.tracks.iter().enumerate() {
        let kind = match t.params.media_type() {
            MediaType::Video => "v",
            MediaType::Audio => "a",
            MediaType::Subtitle => "s",
            _ => "d",
        };
        let ordinal = header.tracks[..i]
            .iter()
            .filter(|other| other.params.media_type() == t.params.media_type())
            .count();
        let number = |name: &str, default| -> Result<usize> {
            option(opts, name, i as u32, kind, ordinal).map_or(Ok(default), |v| {
                v.parse::<u32>()
                    .ok()
                    .filter(|&n| n <= i32::MAX as u32)
                    .map(|n| n as usize)
                    .ok_or_else(|| Error::invalid_argument("mux", format!("invalid {name}: {v}")))
            })
        };
        limits.push((
            t.id,
            QueueLimit {
                packets: 0,
                bytes: 0,
                capacity: 8,
                max_packets: number("max_muxing_queue_size", 128)?,
                threshold: number("muxing_queue_data_threshold", 50 * 1024 * 1024)?,
            },
        ));
    }
    Ok(Box::new(Writer {
        inner,
        choices,
        header: None,
        pending: Vec::new(),
        limits,
    }))
}
struct Writer {
    inner: Box<dyn Muxer>,
    choices: BlockChoices,
    header: Option<ContainerHeader>,
    pending: Vec<Packet>,
    limits: Vec<(TrackId, QueueLimit)>,
}
impl Writer {
    fn start(
        &mut self,
        current: Option<&Packet>,
        upcoming: &mut dyn Iterator<Item = &Packet>,
    ) -> Result<()> {
        if let Some(mut header) = self.header.take() {
            for (id, choice) in &self.choices {
                let track = header
                    .tracks
                    .iter_mut()
                    .find(|t| t.id == *id)
                    .ok_or_else(|| Error::internal("flac", "missing encoder track"))?;
                let StreamParams::Audio(a) = &mut track.params else {
                    return Err(Error::internal("flac", "missing audio parameters"));
                };
                a.frame_size = choice.get().copied().unwrap_or(a.frame_size);
                let size = (a.frame_size as u16).to_be_bytes();
                // The native encoder supplies a bare 34-byte STREAMINFO.
                let block_sizes = a
                    .extradata
                    .get_mut(..4)
                    .ok_or_else(|| Error::invalid_data("flac", "missing STREAMINFO"))?;
                block_sizes.copy_from_slice(&[size[0], size[1], size[0], size[1]]);
            }
            self.inner.write_header(&header)?;
            let pending = std::mem::take(&mut self.pending);
            if pending.is_empty() {
                if let Some(p) = current {
                    self.inner.write_interleaved_packet(p, upcoming)?;
                }
            } else {
                let mut packets: Vec<&Packet> = pending.iter().collect();
                packets.extend(current);
                let ready = packets.len();
                for p in upcoming {
                    packets.push(p);
                }
                for i in 0..ready {
                    self.inner.write_interleaved_packet(
                        packets[i],
                        &mut packets[i + 1..].iter().copied(),
                    )?;
                }
            }
        }
        Ok(())
    }
}
impl Muxer for Writer {
    fn needs_dts_order(&self) -> bool {
        self.inner.needs_dts_order()
    }
    fn write_header(&mut self, header: &ContainerHeader) -> Result<()> {
        self.header = Some(header.clone());
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.write_interleaved_packet(packet, &mut std::iter::empty())
    }
    fn write_interleaved_packet(
        &mut self,
        packet: &Packet,
        queued: &mut dyn Iterator<Item = &Packet>,
    ) -> Result<()> {
        if self.header.is_some() {
            if self.choices.iter().any(|(_, c)| c.get().is_none()) {
                let (_, limit) = self
                    .limits
                    .iter_mut()
                    .find(|(id, _)| *id == packet.track_id)
                    .ok_or_else(|| Error::internal("mux", "unknown output track"))?;
                limit.add(packet.len())?;
                self.pending.push(packet.clone());
                return Ok(());
            }
            return self.start(Some(packet), queued);
        }
        self.inner.write_interleaved_packet(packet, queued)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.start(None, &mut std::iter::empty())?;
        self.inner.finalize()
    }
}
