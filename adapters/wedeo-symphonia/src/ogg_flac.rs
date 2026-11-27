//! RFC 9639 section 10.1, corresponding to libavformat/oggenc.c.
use wedeo_core::*;
use wedeo_syntax::flac;

pub(crate) const MAGIC: &[u8; 5] = b"\x7fFLAC";

pub(super) struct Stream {
    pub info: super::flac::OutputInfo,
    pub header_count: u16,
    pub bos: Option<u64>,
    media_start: Option<i64>,
    edit_tb: Rational,
}
impl Stream {
    pub fn new(extra: &[u8], header_count: u16, track: &TrackDescriptor) -> Result<Self> {
        Ok(Self {
            info: super::flac::OutputInfo::new(extra)?,
            header_count,
            bos: None,
            media_start: track.single_media_edit().map(|(_, e)| e.media_time.raw()),
            edit_tb: track.time_base,
        })
    }
    /// FLAC frames are independently decodable. Preroll can be omitted
    /// losslessly, whereas trimming samples inside a frame requires encoding.
    pub fn present(&self, p: &Packet) -> Result<bool> {
        if p.flags.contains(PacketFlags::DISCARD) {
            return Ok(false);
        }
        if let (Some(start), Some(pts)) = (self.media_start, p.pts.get()) {
            let in_point = rescale_q(start, self.edit_tb, p.time_base);
            if pts < in_point && pts.saturating_add(p.duration) <= in_point {
                return Ok(false);
            }
            if pts < in_point {
                return Err(Error::unsupported(
                    "ogg/flac",
                    "edit starts inside a FLAC frame; encode with -c:a flac",
                ));
            }
        }
        if p.side_data.iter().any(|s|matches!(s,SideData::SampleTrim{skip_start,skip_end} if *skip_start!=0||*skip_end!=0)){
            return Err(Error::unsupported("ogg/flac","partial FLAC frame trim requires encoding with -c:a flac"));
        }
        Ok(true)
    }
}
pub(super) fn ident(info: &[u8], count: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(51);
    out.extend(MAGIC);
    out.extend([1, 0]);
    out.extend(count.to_be_bytes());
    out.extend(b"fLaC\0\0\0\x22");
    out.extend(info);
    out
}

/// Container attachments can also appear in a specific track's FLAC
/// metadata. Keep those pictures on their own logical stream.
pub(super) fn unassigned_art(header: &ContainerHeader) -> Result<Vec<Attachment>> {
    let mut art = header.attachments.clone();
    let flacs = header.tracks.iter().filter(|t| t.codec_id == CodecId::Flac);
    if !art.is_empty() && flacs.clone().count() > 1 {
        for t in flacs {
            let a = t
                .params
                .audio()
                .ok_or_else(|| Error::invalid_data("ogg/flac", "expected audio parameters"))?;
            super::flac::extra_blocks(a, &[], |kind, body| {
                if kind == 6 {
                    let picture = oxideav_flac::metadata::parse_picture(body)
                        .map_err(|e| Error::invalid_data("ogg/flac", e.to_string()))?;
                    art.retain(|a| a.data.data() != picture.data);
                }
                Ok(())
            })?;
        }
    }
    Ok(art)
}

pub(crate) fn headers(
    a: &AudioStreamParams,
    tags: Metadata,
    attachments: &[Attachment],
) -> Result<(Vec<u8>, Vec<Vec<u8>>, u32)> {
    let (rate, ch, _) = flac::geometry(&a.extradata)?;
    if rate != a.sample_rate || ch != a.channel_layout.nb_channels {
        return Err(Error::invalid_data(
            "ogg/flac",
            "STREAMINFO disagrees with audio geometry",
        ));
    }
    let text = super::flac::layout_comment(a, tags)?;
    let mut comment = vec![4];
    comment.extend_from_slice(&(text.len() as u32).to_be_bytes()[1..]);
    comment.extend(text);
    let mut packets = vec![comment];
    super::flac::extra_blocks(a, attachments, |kind, body| {
        let mut block = vec![kind];
        block.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        block.extend_from_slice(body);
        packets.push(block);
        Ok(())
    })?;
    packets.last_mut().unwrap()[0] |= 128;
    let count = u16::try_from(packets.len())
        .map_err(|_| Error::invalid_data("ogg/flac", "too many metadata packets"))?;
    let first = ident(flac::streaminfo(&a.extradata)?, count);
    Ok((first, packets, rate))
}

pub(crate) fn identification(data: &[u8]) -> Result<(AudioStreamParams, Option<u16>)> {
    if data.len() != 51 || !data.starts_with(b"\x7fFLAC\x01") || &data[9..17] != b"fLaC\0\0\0\x22" {
        return Err(Error::invalid_data("ogg/flac", "invalid mapping header"));
    }
    let (rate, channels, bits) = flac::geometry(&data[17..])?;
    let mut params = AudioStreamParams::new(rate, SampleFormat::S32, flac::native_layout(channels));
    params.bits_per_coded_sample = bits;
    params.extradata = data[9..].to_vec();
    let count = u16::from_be_bytes([data[7], data[8]]);
    Ok((params, (count != 0).then_some(count)))
}

/// Consume one metadata packet per block. A zero mapping header count means
/// unknown; in either case the final block flag ends the header sequence.
pub(crate) fn metadata(
    data: &[u8],
    track: &mut TrackDescriptor,
    left: &mut Option<u16>,
    attachments: &mut Vec<Attachment>,
) -> Result<bool> {
    let Some((head, body)) = data.split_first_chunk::<4>() else {
        return Err(Error::invalid_data("ogg/flac", "short metadata header"));
    };
    let last = head[0] & 128 != 0;
    let kind = head[0] & 127;
    let len = u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize;
    if len != body.len() || matches!(kind, 0 | 127) {
        return Err(Error::invalid_data("ogg/flac", "invalid metadata block"));
    }
    if let Some(n) = left {
        if *n == 0 || (*n == 1) != last {
            return Err(Error::invalid_data(
                "ogg/flac",
                "header count disagrees with last metadata flag",
            ));
        }
        *n -= 1;
    }
    if kind == 6 {
        let pic = oxideav_flac::metadata::parse_picture(body)
            .map_err(|e| Error::invalid_data("ogg/flac", e.to_string()))?;
        attachments.push(Attachment {
            name: pic.description,
            mime_type: pic.mime_type,
            data: Buffer::from_slice(&pic.data),
        });
    }
    if kind == 4 {
        super::ogg_vorbis::read_comments(body, &mut track.metadata)?;
        track.language = track.metadata.get("language").map(str::to_owned);
    }
    let StreamParams::Audio(a) = &mut track.params else {
        unreachable!()
    };
    if a.extradata.len() + data.len() > 64 * 1024 * 1024 {
        return Err(Error::unsupported(
            "ogg/flac",
            "retained metadata exceeds 64 MiB",
        ));
    }
    a.extradata.extend_from_slice(data);
    if last {
        a.channel_layout = flac::layout(&a.extradata)?;
    }
    Ok(last)
}
