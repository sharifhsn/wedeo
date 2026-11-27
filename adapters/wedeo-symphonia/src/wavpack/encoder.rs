//! Adapt OxideAV's lossless encoder, retaining separate packets for separate
//! WavPack channel groups and sample ticks across variable-size input frames.

use oxideav_core as ox;
use std::collections::VecDeque;
use wedeo_core::*;
use wedeo_syntax::wavpack::Header;

pub(super) struct Factory;
impl EncoderFactory for Factory {
    fn descriptor(&self) -> &EncoderDescriptor {
        &EncoderDescriptor {
            codec_id: CodecId::WavPack,
            name: "wavpack",
            long_name: "WavPack lossless [OxideAV]",
            media_type: MediaType::Audio,
        }
    }
    fn open(
        &self,
        t: &TrackDescriptor,
        _: CodecContext,
        pass: PassMode,
    ) -> Result<Box<dyn Encoder>> {
        if !matches!(pass, PassMode::Single) {
            return Err(Error::unsupported(
                "wv",
                "only single-pass lossless encoding is available",
            ));
        }
        let a = t
            .params
            .audio()
            .ok_or_else(|| super::bad("expected audio"))?;
        let channels = u16::try_from(a.channel_layout.nb_channels)
            .ok()
            .filter(|&n| n > 0 && n <= 255)
            .ok_or_else(|| super::bad("unsupported channel count"))?;
        if a.sample_rate == 0 || a.sample_rate > 0x00ff_ffff {
            return Err(super::bad("invalid encoder rate"));
        }
        let format = match a.format {
            SampleFormat::U8 => ox::SampleFormat::S8,
            SampleFormat::S16 => ox::SampleFormat::S16,
            SampleFormat::S32 if a.bits_per_coded_sample == 24 => ox::SampleFormat::S24,
            SampleFormat::S32 => ox::SampleFormat::S32,
            SampleFormat::F32 => ox::SampleFormat::F32,
            _ => {
                return Err(Error::unsupported(
                    "wv",
                    "expected interleaved integer or F32 PCM",
                ));
            }
        };
        let mut params = ox::CodecParameters::audio(ox::CodecId::new("wavpack"));
        params.channels = Some(channels);
        params.sample_rate = Some(a.sample_rate);
        params.sample_format = Some(format);
        let inner = oxideav_wavpack::encoder::make_encoder(&params)
            .map_err(|e| Error::unsupported("wv", format!("{e}")))?;
        Ok(Box::new(WvEncoder {
            inner: Some(inner),
            params,
            format: a.format,
            channels,
            mask: a.channel_layout.wav_channel_mask().unwrap_or(0),
            rate: a.sample_rate,
            id: t.id,
            packets: VecDeque::new(),
            eos: false,
        }))
    }
}
struct WvEncoder {
    inner: Option<Box<dyn ox::Encoder>>,
    params: ox::CodecParameters,
    format: SampleFormat,
    channels: u16,
    mask: u32,
    rate: u32,
    id: TrackId,
    packets: VecDeque<Packet>,
    eos: bool,
}
impl Encoder for WvEncoder {
    fn extradata(&self) -> &[u8] {
        &[0x10, 0x04]
    }
    fn send_unit(&mut self, unit: Option<&MediaUnit>, _: EncodeHint) -> Result<SendStatus> {
        if !self.packets.is_empty() {
            return Ok(SendStatus::Full);
        }
        let Some(unit) = unit else {
            self.eos = true;
            return Ok(SendStatus::Accepted);
        };
        if self.eos {
            return Err(super::bad("encoder was drained"));
        }
        let a = unit
            .as_audio()
            .ok_or_else(|| super::bad("expected audio frame"))?;
        if a.sample_rate != self.rate
            || a.format != self.format
            || a.channel_layout.nb_channels != u32::from(self.channels)
            || a.planes.len() != 1
        {
            return Err(super::bad("input differs from WavPack encoding contract"));
        }
        if a.nb_samples == 0 {
            return Ok(SendStatus::Accepted);
        }
        let len = (a.nb_samples as usize)
            .checked_mul(usize::from(self.channels) * self.format.bytes_per_sample())
            .ok_or_else(|| super::bad("PCM input is too large"))?;
        let plane = a.planes[0]
            .data()
            .get(..len)
            .ok_or_else(|| super::bad("truncated PCM input"))?;
        let data = if self.params.sample_format == Some(ox::SampleFormat::S24) {
            let mut packed = Vec::with_capacity(len / 4 * 3);
            for word in plane.as_chunks::<4>().0 {
                let bytes = i32::from_ne_bytes(*word).to_le_bytes();
                if bytes[0] != 0 {
                    return Err(super::bad("nonzero low bits in a declared 24-bit input"));
                }
                packed.extend_from_slice(&bytes[1..]);
            }
            packed
        } else {
            let mut data = plane.to_vec();
            if self.format == SampleFormat::U8 {
                for b in &mut data {
                    *b ^= 128;
                }
            }
            #[cfg(target_endian = "big")]
            for word in data.chunks_exact_mut(self.format.bytes_per_sample()) {
                word.reverse();
            }
            data
        };
        let tb = Rational::new(1, self.rate as i32);
        let pts = a.pts.rescale(a.time_base, tb, Rounding::NearInf).get();
        let frame = ox::Frame::Audio(ox::AudioFrame {
            samples: a.nb_samples,
            pts,
            data: vec![data],
        });
        let inner = match self.inner.as_mut() {
            Some(inner) => inner,
            None => self.inner.insert(
                oxideav_wavpack::encoder::make_encoder(&self.params)
                    .map_err(|e| Error::unsupported("wv", format!("{e}")))?,
            ),
        };
        inner
            .send_frame(&frame)
            .map_err(|e| Error::invalid_data("wv", format!("{e}")))?;
        let encoded = inner
            .receive_packet()
            .map_err(|e| Error::internal("wv", format!("{e}")))?;
        let raw_blocks = interoperable_blocks(&encoded.data, self.rate, self.mask)?;
        let mut raw = raw_blocks.as_slice();
        let mut elapsed = 0i64;
        while !raw.is_empty() {
            let h = Header::parse(raw)?;
            let mut rest = raw;
            loop {
                let member = Header::parse(rest)?;
                rest = rest
                    .get(member.len..)
                    .ok_or_else(|| super::bad("short encoded member"))?;
                if member.last() {
                    break;
                }
            }
            let group = &raw[..raw.len() - rest.len()];
            wedeo_syntax::wavpack::group_shape(group)?;
            let mut pkt = Packet::new(Buffer::from_slice(group), self.id, tb);
            pkt.duration = i64::from(h.frames);
            pkt.pts = Timestamp::new(pts.map_or(i64::from(h.index), |v| v.saturating_add(elapsed)));
            pkt.dts = pkt.pts;
            pkt.flags |= PacketFlags::KEY;
            elapsed += pkt.duration;
            self.packets.push_back(pkt);
            raw = rest;
        }
        Ok(SendStatus::Accepted)
    }
    fn receive_packet(&mut self) -> Result<RecvStatus<Packet>> {
        if let Some(p) = self.packets.pop_front() {
            Ok(RecvStatus::Ready(p))
        } else if self.eos {
            Ok(RecvStatus::Eof)
        } else {
            Ok(RecvStatus::NeedMore)
        }
    }
    fn flush(&mut self) {
        self.inner = None;
        self.packets.clear();
        self.eos = false;
    }
}

fn interoperable_blocks(mut raw: &[u8], rate: u32, mask: u32) -> Result<Vec<u8>> {
    let mut blocks = Vec::with_capacity(raw.len());
    while !raw.is_empty() {
        let (block, tail) = oxideav_wavpack::parse_block(raw).map_err(super::codec_error)?;
        let n = raw.len() - tail.len();
        let start = blocks.len();
        blocks.extend_from_slice(&raw[..32]);
        if !block.has_decorrelation() {
            // libavcodec's mono decoder assigns the reconstructed sample inside
            // the predictor loop. A zero-weight, zero-delta term passes the
            // residual through unchanged even when that decoder requires a term.
            blocks.extend_from_slice(&[0x42, 1, 6, 0, 3, 0, 4, 0]);
        }
        if block.sample_rate().map_err(super::codec_error)?.is_none() {
            // An independently decodable block needs its custom rate even
            // when the encoder has already signaled it in the first block.
            blocks.extend_from_slice(&[0x67, 2]);
            blocks.extend_from_slice(&rate.to_le_bytes());
        }
        // The backend leaves the multichannel speaker mask unassigned.
        // Preserve the input layout while retaining the original coded payload.
        let split = block
            .sub_blocks
            .iter()
            .find(|sub| sub.id == oxideav_wavpack::SubBlockId::Int32Info)
            .map(|sub| oxideav_wavpack::expand_int32_info(sub.payload))
            .transpose()
            .map_err(super::codec_error)?
            .filter(|info| info.requires_extension() && info.redundancy_bits() != 0);
        let mut metadata = &raw[32..n];
        for sub in &block.sub_blocks {
            let size = if sub.flags.large_size { 4 } else { 2 } + 2 * sub.size_words as usize;
            let (record, rest) = metadata.split_at(size);
            if mask != 0 && sub.is_multichannel_info_payload() {
                let bytes = mask.to_le_bytes();
                let mask_len = (32 - mask.leading_zeros()).div_ceil(8) as usize;
                let mut payload = [0; 5];
                payload[0] = sub.payload[0];
                payload[1..].copy_from_slice(&bytes);
                push_metadata(&mut blocks, 0x0d, &payload[..1 + mask_len]);
            } else if let Some(info) = split
                && sub.id == oxideav_wavpack::SubBlockId::Int32Info
            {
                push_metadata(&mut blocks, 9, &[info.total_shift() as u8, 0, 0, 0]);
            } else if let Some(info) = split
                && sub.id == oxideav_wavpack::SubBlockId::PackedOverflowBits
            {
                // FFmpeg verifies the extended integer CRC before restoring
                // implicit zeros/ones. Sending these bits literally lets both
                // decoders check the same full-width sample and stored CRC.
                let (crc, bits) = sub
                    .payload
                    .split_at_checked(4)
                    .ok_or_else(|| super::bad("short WavPack extension checksum"))?;
                let mut input = oxideav_wavpack::BitReader::new(bits);
                let mut output = oxideav_wavpack::BitWriter::new();
                let coded_channels = if block.header.flags.is_block_data_mono() {
                    1
                } else {
                    2
                };
                for _ in 0..block.header.block_samples * coded_channels {
                    let residual = input
                        .get_bits(u32::from(info.sent_bits))
                        .map_err(super::codec_error)?;
                    output.write_bits(
                        info.reinsert_redundancy(residual as i32) as u32,
                        info.total_shift(),
                    );
                }
                let mut payload = crc.to_vec();
                payload.extend(output.finish());
                push_metadata(&mut blocks, 12, &payload);
            } else {
                blocks.extend_from_slice(record);
            }
            metadata = rest;
        }
        let size = (blocks.len() - start - 8) as u32;
        blocks[start + 4..start + 8].copy_from_slice(&size.to_le_bytes());
        raw = tail;
    }
    Ok(blocks)
}

fn push_metadata(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    let odd = !payload.len().is_multiple_of(2);
    let words = payload.len().div_ceil(2);
    let large = words > 255;
    out.push(id | (u8::from(odd) << 6) | (u8::from(large) << 7));
    out.extend_from_slice(&(words as u32).to_le_bytes()[..if large { 3 } else { 1 }]);
    out.extend_from_slice(payload);
    if odd {
        out.push(0);
    }
}
