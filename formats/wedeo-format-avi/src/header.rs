//! Map RIFF stream declarations onto Wedeo's typed tracks and clocks.
use super::{Stream, bad};
use oxideav_avi::demuxer::AviDemuxer;
use oxideav_core::{self as ox, Demuxer as _};
use std::sync::Mutex;
use wedeo_core::*;

#[derive(Default)]
pub(super) struct Tags {
    video: Mutex<Vec<(u16, bool)>>,
}
impl ox::CodecResolver for Tags {
    fn resolve_tag(&self, ctx: &ox::ProbeContext) -> Option<ox::CodecId> {
        if matches!(ctx.tag, ox::CodecTag::Fourcc(_)) {
            let bits = ctx
                .header
                .unwrap_or_default()
                .get(14..16)
                .and_then(|v| v.try_into().ok())
                .map(u16::from_le_bytes)
                .unwrap_or(0);
            let bottom = ctx
                .header
                .unwrap_or_default()
                .get(8..12)
                .and_then(|v| v.try_into().ok())
                .map(i32::from_le_bytes)
                .is_some_and(|h| h > 0);
            self.video.lock().ok()?.push((bits, bottom));
        }
        None
    }
}
pub(super) fn video_id(t: &[u8; 4]) -> CodecId {
    match t {
        b"XVID" | b"DIVX" | b"DX50" | b"FMP4" | b"MP4V" | b"M4S2" | b"MP4S" => CodecId::Mpeg4,
        b"DIV3" | b"MP43" => CodecId::Msmpeg4v3,
        b"FFV1" => CodecId::Ffv1,
        b"MJP2" | b"MJ2C" | b"LJ2C" | b"LJ2K" | b"IPJ2" | b"AVJ2" => CodecId::Jpeg2000,
        b"MJPG" | b"JPEG" => CodecId::Mjpeg,
        b"H264" | b"AVC1" | b"X264" => CodecId::H264,
        b"HEVC" | b"H265" => CodecId::Hevc,
        b"VP80" => CodecId::Vp8,
        b"VP90" => CodecId::Vp9,
        b"MPG2" | b"MPEG" => CodecId::Mpeg2video,
        b"MPG1" => CodecId::Mpeg1video,
        b"APCO" | b"APCS" | b"APCN" | b"APCH" | b"AP4H" | b"AP4X" => CodecId::Prores,
        [0, 0, 0, 0] => CodecId::Rawvideo,
        _ if PixelLayout::from_raw_fourcc(*t).is_some() => CodecId::Rawvideo,
        _ => CodecId::None,
    }
}
pub(super) fn streams(avi: &AviDemuxer, tags: Tags) -> Result<(ContainerHeader, Vec<Stream>)> {
    let mut header = ContainerHeader::new("avi");
    let mut states = Vec::new();
    let mut videos = tags.video.into_inner().map_err(bad)?.into_iter();
    for s in avi.streams() {
        let p = &s.params;
        let (scale, rate) = avi
            .stream_timebase(s.index)
            .ok_or_else(|| bad("missing AVI stream clock"))?;
        let mut tb = Rational::new(
            i32::try_from(scale).map_err(bad)?,
            i32::try_from(rate).map_err(bad)?,
        );
        if !tb.is_valid() {
            return Err(bad("invalid AVI time base"));
        }
        tb.reduce(i64::from(i32::MAX));
        let (codec, tag, params) = match &p.tag {
            Some(ox::CodecTag::Fourcc(tag)) => {
                let (bits, bottom) = videos
                    .next()
                    .ok_or_else(|| bad("missing bitmap information"))?;
                let mut codec = video_id(tag);
                let mut extra = p.extradata.clone();
                let layout = if codec == CodecId::Rawvideo && *tag == [0; 4] {
                    if bottom {
                        extra.extend_from_slice(b"BottomUp\0");
                    } else {
                        extra.extend_from_slice(b"TopDown\0");
                    }
                    match bits {
                        24 => PixelLayout::BGR24,
                        32 => PixelLayout::BGRA8,
                        _ => {
                            codec = CodecId::None;
                            PixelLayout::BGR24
                        }
                    }
                } else if codec == CodecId::Rawvideo {
                    PixelLayout::from_raw_fourcc(*tag).ok_or_else(|| bad("invalid raw FourCC"))?
                } else if codec == CodecId::Ffv1 && !extra.is_empty() {
                    #[cfg(feature = "ffv1")]
                    {
                        wedeo_syntax::ffv1::layout(&extra, false)?
                    }
                    #[cfg(not(feature = "ffv1"))]
                    {
                        PixelLayout::YUV420P
                    }
                } else {
                    PixelLayout::YUV420P
                };
                let (w, h) = (p.width.unwrap_or(0), p.height.unwrap_or(0));
                if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 64 * 1024 * 1024 {
                    return Err(bad("invalid AVI picture size"));
                }
                let mut v = VideoStreamParams::new(w, h, layout);
                if let Some((num, den)) = avi.vprp_frame_aspect_ratio(s.index)
                    && num > 0
                    && den > 0
                {
                    let (n, d, _) = reduce(
                        i64::from(num) * i64::from(h),
                        i64::from(den) * i64::from(w),
                        i64::from(i32::MAX),
                    );
                    v.sar = Rational::new(n, d);
                }
                v.avg_frame_rate = tb.invert();
                v.extradata = extra;
                let tag = if codec == CodecId::Prores {
                    tag.map(|c| c.to_ascii_lowercase())
                } else {
                    *tag
                };
                (codec, u32::from_be_bytes(tag), StreamParams::Video(v))
            }
            Some(ox::CodecTag::WaveFormat(tag)) => {
                let codec = CodecId::from_name(p.codec_id.as_str()).unwrap_or(match tag {
                    0x55 => CodecId::Mp3,
                    0x50 => CodecId::Mp2,
                    0xff => CodecId::Aac,
                    0x2000 => CodecId::Ac3,
                    6 => CodecId::PcmAlaw,
                    7 => CodecId::PcmMulaw,
                    _ => CodecId::None,
                });
                let nch = u32::from(p.channels.unwrap_or(0));
                let rate = p.sample_rate.unwrap_or(0);
                if nch == 0 || nch > 64 || rate == 0 {
                    return Err(bad("invalid AVI audio geometry"));
                }
                let mask = avi
                    .stream_channel_mask(s.index)
                    .filter(|m| m.count_ones() == nch);
                let layout = mask
                    .map(ChannelLayout::from_wav_channel_mask)
                    .unwrap_or_else(|| ChannelLayout::default_for_count(nch));
                let mut a = AudioStreamParams::new(
                    rate,
                    codec.pcm_sample_format().unwrap_or(SampleFormat::F32),
                    layout,
                );
                a.channel_layout_is_guess = mask.is_none();
                a.bits_per_coded_sample =
                    u32::from(avi.stream_bits_per_sample(s.index).unwrap_or(0));
                a.block_align = avi.stream_sample_size(s.index).unwrap_or(0);
                a.bit_rate = p.bit_rate.unwrap_or(0) as i64;
                a.extradata.clone_from(&p.extradata);
                (codec, u32::from(*tag), StreamParams::Audio(a))
            }
            _ => (
                CodecId::None,
                0,
                StreamParams::Data(DataStreamParams {
                    schema_tag: p.codec_id.as_str().to_owned(),
                    extradata: p.extradata.clone(),
                }),
            ),
        };
        let reorder = codec == CodecId::Mpeg4
            && params
                .video()
                .and_then(|v| wedeo_syntax::mpeg4::low_delay(&v.extradata))
                == Some(false);
        let start = i64::from(avi.stream_start(s.index).unwrap_or(0));
        let len = avi.stream_length(s.index);
        let mut track = TrackDescriptor::new(TrackId(s.index), codec, tb, params);
        track.codec_tag = tag;
        track.start_time = Timestamp::new(start);
        if let Some(len) = len {
            track.duration = i64::from(len);
            track.nb_frames = Some(u64::from(len));
            header.duration = Some(header.duration.unwrap_or(0).max(rescale_q(
                i64::from(len),
                tb,
                TIME_BASE_Q,
            )));
        }
        if let Some(name) = avi.stream_name(s.index) {
            track.metadata.set("title", name);
        }
        header.tracks.push(track);
        states.push(Stream {
            seek_anchor: None,
            bias: 0,
            sample_size: avi.stream_sample_size(s.index).unwrap_or(0),
            next: start,
            reorder,
        });
    }
    if states.is_empty() {
        return Err(bad("no AVI streams"));
    }
    header.start_time = Timestamp::new(0);
    Ok((header, states))
}
