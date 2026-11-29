//! Streaming evidence from decoder output. No encoded packet bytes enter the hash.
use crate::json::JsonValue;
use sha2::{Digest, Sha256};
use wedeo::{
    AudioBlock, CodecId, Error, MediaType, MediaUnit, Result, SampleFormat, TrackDescriptor,
};

fn invalid(detail: &str) -> Error {
    Error::invalid_data("decoded proof", detail.to_string())
}

#[derive(Debug, Clone)]
pub struct TrackProof {
    id: u32,
    kind: MediaType,
    codec: CodecId,
    pub status: &'static str,
    pub units: u64,
    pictures: u64,
    picture_hash: Option<Sha256>,
    frames: u64,
    audio: Option<(SampleFormat, u32, u32)>,
    sha: Option<Sha256>,
    pub flac_crcs: u64,
}
impl TrackProof {
    pub fn new(track: &TrackDescriptor, hash_pictures: bool) -> Self {
        Self {
            id: track.id.0,
            kind: track.params.media_type(),
            codec: track.codec_id,
            status: "no_decoder",
            units: 0,
            pictures: 0,
            picture_hash: (hash_pictures && track.params.media_type() == MediaType::Video)
                .then(Sha256::new),
            frames: 0,
            audio: None,
            sha: None,
            flac_crcs: 0,
        }
    }

    pub fn observe(&mut self, unit: &MediaUnit) -> Result<()> {
        self.units += 1;
        match (self.kind, unit) {
            (MediaType::Video, MediaUnit::Video(frame)) => {
                if let Some(hash) = &mut self.picture_hash {
                    let planes = frame
                        .planes()
                        .ok_or_else(|| invalid("picture hash requires CPU planes"))?;
                    if planes.len() != frame.layout.plane_count() {
                        return Err(invalid("wrong picture plane count"));
                    }
                    for (idx, plane) in planes.iter().enumerate() {
                        let (width, height) = frame
                            .layout
                            .plane_dims(frame.width, frame.height, idx)
                            .ok_or_else(|| invalid("unknown picture plane geometry"))?;
                        for y in 0..height {
                            let row = plane
                                .row(y)
                                .and_then(|r| r.get(..width))
                                .ok_or_else(|| invalid("short picture plane"))?;
                            hash.update(row);
                        }
                    }
                }
                self.pictures += 1;
                self.status = "decoded";
                Ok(())
            }
            (MediaType::Audio, MediaUnit::Audio(block)) => self.observe_audio(block),
            _ => Err(invalid("decoder emitted an unexpected media kind")),
        }
    }

    fn observe_audio(&mut self, b: &AudioBlock) -> Result<()> {
        if b.nb_samples == 0 {
            return Ok(());
        }
        let metadata = (b.format, b.sample_rate, b.channel_layout.nb_channels);
        if b.sample_rate == 0 || metadata.2 == 0 || self.audio.is_some_and(|old| old != metadata) {
            return Err(invalid(
                "missing or changing decoded audio format, rate or channel count",
            ));
        }
        self.audio = Some(metadata);
        self.frames += u64::from(b.nb_samples);
        if canonical_format(b.format).is_none() {
            self.status = "unsupported_sample_format";
            return Ok(());
        }
        hash_block(self.sha.get_or_insert_with(Sha256::new), b)?;
        self.status = "decoded";
        Ok(())
    }

    pub fn json(&self) -> JsonValue {
        let mut fields = vec![
            ("id", self.id.into()),
            ("media_type", self.kind.to_string().into()),
            ("codec", self.codec.name().into()),
            ("status", self.status.into()),
            ("verified_flac_frame_crcs", self.flac_crcs.into()),
        ];
        match self.kind {
            MediaType::Video => {
                fields.push(("video_pictures", self.pictures.into()));
                if let Some(hash) = &self.picture_hash {
                    fields.push((
                        "picture_sha256",
                        (self.pictures > 0)
                            .then(|| format!("{:x}", hash.clone().finalize()))
                            .into(),
                    ));
                }
            }
            MediaType::Audio => {
                fields.extend([
                    ("audio_sample_frames", self.frames.into()),
                    ("sample_format", self.audio.map(|(f, _, _)| f.name()).into()),
                    (
                        "canonical_format",
                        self.audio.and_then(|(f, _, _)| canonical_format(f)).into(),
                    ),
                    ("sample_rate", self.audio.map(|(_, hz, _)| hz).into()),
                    ("channels", self.audio.map(|(_, _, ch)| ch).into()),
                    (
                        "pcm_sha256",
                        self.sha
                            .as_ref()
                            .map(|h| format!("{:x}", h.clone().finalize()))
                            .into(),
                    ),
                ]);
            }
            _ => {}
        }
        JsonValue::obj(fields)
    }
}

fn canonical_format(f: SampleFormat) -> Option<&'static str> {
    match f.packed() {
        SampleFormat::U8 => Some("u8"),
        SampleFormat::S16 => Some("s16le"),
        SampleFormat::S32 => Some("s32le"),
        SampleFormat::S64 => Some("s64le"),
        _ => None,
    }
}

fn hash_block(sha: &mut Sha256, b: &AudioBlock) -> Result<()> {
    let width = b.format.bytes_per_sample();
    let planar = b.format.is_planar();
    let channels = b.channel_layout.nb_channels as usize;
    let frames = b.nb_samples as usize;
    let plane_size = frames
        .checked_mul(width)
        .and_then(|n| n.checked_mul(if planar { 1 } else { channels }))
        .ok_or_else(|| invalid("decoded audio block too large"))?;
    if b.planes.len() != b.expected_plane_count() || b.planes.iter().any(|p| p.len() < plane_size) {
        return Err(invalid("incomplete decoded audio planes"));
    }
    if !planar && (cfg!(target_endian = "little") || width == 1) {
        sha.update(&b.planes[0].data()[..plane_size]);
        return Ok(());
    }
    // Interleave only active samples. Use fixed scratch even for large decoder blocks.
    let mut buf = [0u8; 4096];
    let mut used = 0;
    for i in 0..frames {
        for ch in 0..channels {
            let (plane, offset) = if planar {
                (ch, i * width)
            } else {
                (0, (i * channels + ch) * width)
            };
            let src = &b.planes[plane].data()[offset..offset + width];
            let dst = &mut buf[used..used + width];
            dst.copy_from_slice(src);
            if cfg!(target_endian = "big") {
                dst.reverse();
            }
            used += width;
            if used == buf.len() {
                sha.update(buf);
                used = 0;
            }
        }
    }
    sha.update(&buf[..used]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wedeo::{Buffer, ChannelLayout};

    #[test]
    fn planar_s32_hashes_every_bit_in_sample_then_channel_order() {
        // Cross the scratch-buffer boundary and exclude unused bytes after each plane.
        let n = 1027;
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut wire = Vec::new();
        for i in 0..n as i32 {
            let l = i * 65536 + 17;
            let r = -i * 65536 - 31;
            left.extend(l.to_ne_bytes());
            right.extend(r.to_ne_bytes());
            wire.extend(l.to_le_bytes());
            wire.extend(r.to_le_bytes());
        }
        left.extend([99, 88]);
        right.extend([22, 11]);
        let b = AudioBlock::new(
            vec![Buffer::from_slice(&left), Buffer::from_slice(&right)],
            n,
            SampleFormat::S32Planar,
            44100,
            ChannelLayout::stereo(),
        );
        let mut sha = Sha256::new();
        hash_block(&mut sha, &b).unwrap();
        assert_eq!(sha.finalize(), Sha256::digest(wire));
        let mut truncated = b;
        truncated.planes.pop();
        assert!(hash_block(&mut Sha256::new(), &truncated).is_err());
    }
}
