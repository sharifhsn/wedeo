//! Indexed AVI output. The same OpenDML writer serves files and pipes. A pipe
//! gets the finalized index and corrected RIFF sizes from an anonymous spool.
use super::{bad, header::video_id, ioerr};
use oxideav_avi::muxer::{AviKind, AviMuxOptions, RiffSegmentLimit, VprpConfig, open_with_options};
use oxideav_core as ox;
use std::collections::BTreeMap;
use std::io::{self, Seek, SeekFrom, Write};
use wedeo_core::*;

pub(super) struct Factory;
impl MuxerFactory for Factory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "avi",
            long_name: "Audio Video Interleave (indexed OpenDML)",
            extensions: &["avi"],
            mime_types: &["video/x-msvideo"],
            default_video: CodecId::Ffv1,
            default_audio: CodecId::PcmS16le,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        create(sink, None)
    }
}
struct Direct(Box<dyn ByteSink>);
impl Write for Direct {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.write(b)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}
impl Seek for Direct {
    fn seek(&mut self, p: SeekFrom) -> io::Result<u64> {
        self.0.seek(p)
    }
}
pub fn create(sink: Box<dyn ByteSink>, segment_bytes: Option<u64>) -> Result<Box<dyn Muxer>> {
    let limit = match segment_bytes {
        None => RiffSegmentLimit::OneGiB,
        Some(n @ 4096..=1_073_741_824) => RiffSegmentLimit::Bytes(n),
        _ => {
            return Err(bad(
                "segment size must be between 4096 and 1073741824 bytes",
            ));
        }
    };
    let (output, spool): (Box<dyn ox::WriteSeek>, _) = if sink.is_seekable() {
        (Box::new(Direct(sink)), None)
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let file = tempfile::tempfile().map_err(ioerr)?;
            (
                Box::new(file.try_clone().map_err(ioerr)?),
                Some((file, sink)),
            )
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(Error::unsupported(
                "avi",
                "indexed AVI requires a seekable output on wasm",
            ));
        }
    };
    Ok(Box::new(Writer {
        output: Some(output),
        spool,
        mux: None,
        tracks: BTreeMap::new(),
        limit,
    }))
}
struct Writer {
    output: Option<Box<dyn ox::WriteSeek>>,
    spool: Option<(std::fs::File, Box<dyn ByteSink>)>,
    mux: Option<Box<dyn ox::Muxer>>,
    tracks: BTreeMap<TrackId, Stream>,
    limit: RiffSegmentLimit,
}
#[derive(Default)]
enum Payload {
    #[default]
    Copy,
    Avc(u8),
    Hevc(u8),
    Dib {
        row: usize,
        height: usize,
        stored: bool,
    },
    Pcm(usize),
}
struct Stream {
    index: u32,
    tb: Rational,
    payload: Payload,
    video: bool,
    next_tick: Option<i64>,
    final_hold: i64,
}
fn timebase(tb: Rational) -> ox::TimeBase {
    ox::TimeBase::new(tb.num.into(), tb.den.into())
}
fn parameters(
    t: &TrackDescriptor,
    index: u32,
    opts: &mut AviMuxOptions,
) -> Result<(ox::StreamInfo, Stream)> {
    let id = t.codec_id;
    let mut payload = Payload::Copy;
    let (p, tb) = match &t.params {
        StreamParams::Video(v) => {
            if v.width == 0
                || v.height == 0
                || u64::from(v.width) * u64::from(v.height) > 64 * 1024 * 1024
            {
                return Err(bad("invalid AVI dimensions"));
            }
            let mut p = ox::CodecParameters::video(ox::CodecId::new(id.name()));
            let stored_tag = t.codec_tag.to_be_bytes();
            let tag = match id {
                CodecId::Rawvideo if v.layout == PixelLayout::BGR24 => {
                    let mut prefix = v.extradata.as_slice();
                    let bottom = prefix.ends_with(b"BottomUp\0");
                    let stored = bottom || prefix.ends_with(b"TopDown\0");
                    if stored {
                        prefix = &prefix[..prefix.len() - if bottom { 9 } else { 8 }];
                    }
                    p.extradata = prefix.to_vec();
                    if !bottom {
                        *opts = std::mem::take(opts).with_top_down_video(index);
                    }
                    payload = Payload::Dib {
                        row: v.width as usize * 3,
                        height: v.height as usize,
                        stored,
                    };
                    [0; 4]
                }
                CodecId::Rawvideo
                    if v.extradata.ends_with(b"BottomUp\0")
                        || v.extradata.ends_with(b"TopDown\0") =>
                {
                    return Err(bad(
                        "only 24-bit BI_RGB storage is supported for AVI output",
                    ));
                }
                // The RIFF codec table registers the I440 alias for vertical-only chroma.
                CodecId::Rawvideo if v.layout == PixelLayout::YUV440P => *b"I440",
                CodecId::Rawvideo => v
                    .layout
                    .raw_fourcc()
                    .ok_or_else(|| bad("unsupported AVI raw pixel layout"))?,
                _ if video_id(&stored_tag.map(|c| c.to_ascii_uppercase())) == id
                    && id != CodecId::None =>
                {
                    stored_tag
                }
                CodecId::Mpeg4 => *b"FMP4",
                CodecId::Msmpeg4v3 => *b"DIV3",
                CodecId::Ffv1 => *b"FFV1",
                CodecId::H264 => *b"H264",
                CodecId::Hevc => *b"HEVC",
                CodecId::Vp8 => *b"VP80",
                CodecId::Vp9 => *b"VP90",
                CodecId::Mjpeg => *b"MJPG",
                CodecId::Jpeg2000 => *b"mjp2",
                CodecId::Mpeg1video => *b"mpg1",
                CodecId::Mpeg2video => *b"mpg2",
                _ => {
                    return Err(Error::unsupported(
                        "avi",
                        format!("unsupported AVI video codec or tag: {}", id.name()),
                    ));
                }
            };
            if !matches!(payload, Payload::Dib { .. }) {
                p.extradata = v.extradata.clone();
            }
            if p.extradata.first() == Some(&1) {
                if id == CodecId::H264 {
                    let cfg = wedeo_syntax::h264::parse_avcc(&p.extradata)?;
                    payload = Payload::Avc(cfg.nal_length_size);
                    p.extradata = wedeo_syntax::h264::avcc_extradata_to_annexb(&cfg);
                }
                if id == CodecId::Hevc {
                    let cfg = wedeo_syntax::hevc::parse_hvcc(&p.extradata)?;
                    payload = Payload::Hevc(cfg.nal_length_size);
                    p.extradata = wedeo_syntax::hevc::hvcc_extradata_to_annexb(&cfg);
                }
            }
            p.tag = Some(ox::CodecTag::Fourcc(tag));
            p.width = Some(v.width);
            p.height = Some(v.height);
            let fps = if v.avg_frame_rate.is_valid() {
                v.avg_frame_rate
            } else {
                t.time_base.invert()
            };
            if fps.num <= 0 || fps.den <= 0 {
                return Err(bad("AVI video requires a frame rate"));
            }
            p.frame_rate = Some(ox::Rational::new(fps.num.into(), fps.den.into()));
            let sar = if v.sar.is_valid() {
                v.sar
            } else {
                Rational::new(1, 1)
            };
            let (x, y, _) = reduce(
                i64::from(v.width) * i64::from(sar.num),
                i64::from(v.height) * i64::from(sar.den),
                65535,
            );
            *opts = std::mem::take(opts)
                .with_vprp(index, VprpConfig::default().with_aspect(x as u32, y as u32));
            (p, fps.invert())
        }
        StreamParams::Audio(a) => {
            use oxideav_avi::stream_format::{
                KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM,
            };
            let tag = match id {
                CodecId::PcmU8 | CodecId::PcmS16le | CodecId::PcmS24le | CodecId::PcmS32le => 1,
                CodecId::PcmF32le | CodecId::PcmF64le => 3,
                _ => {
                    return Err(Error::unsupported(
                        "avi",
                        format!("unsupported AVI audio codec: {}", id.name()),
                    ));
                }
            };
            let width = id
                .pcm_coded_bytes()
                .ok_or_else(|| bad("unknown PCM size"))?;
            let channels = u16::try_from(a.channel_layout.nb_channels).map_err(bad)?;
            let align = usize::from(channels) * width;
            if align == 0
                || align > 65535
                || a.sample_rate == 0
                || a.sample_rate > i32::MAX as u32
                || a.sample_rate.checked_mul(align as u32).is_none()
            {
                return Err(bad("invalid PCM geometry"));
            }
            payload = Payload::Pcm(align);
            let mut p = ox::CodecParameters::audio(ox::CodecId::new(id.name()));
            p.tag = Some(ox::CodecTag::WaveFormat(tag));
            p.channels = Some(channels);
            p.sample_rate = Some(a.sample_rate);
            if channels > 2
                && let Some(mask) = a.channel_layout.wav_channel_mask()
            {
                *opts = std::mem::take(opts).with_extensible_audio(
                    index,
                    mask,
                    (width * 8) as u16,
                    if tag == 1 {
                        KSDATAFORMAT_SUBTYPE_PCM
                    } else {
                        KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
                    },
                );
            }
            (p, Rational::new(1, a.sample_rate as i32))
        }
        _ => return Err(bad("AVI output supports only video and PCM audio tracks")),
    };
    if let Some(name) = t.metadata.get("title") {
        *opts = std::mem::take(opts).with_stream_name(index, name);
    }
    let start = t
        .start_time
        .rescale(t.time_base, tb, Rounding::NearInf)
        .get()
        .unwrap_or(0)
        .max(0);
    *opts = std::mem::take(opts).with_stream_start(index, u32::try_from(start).map_err(bad)?);
    let info = ox::StreamInfo {
        index,
        time_base: timebase(tb),
        duration: None,
        start_time: Some(start),
        params: p,
    };
    Ok((
        info,
        Stream {
            index,
            tb,
            payload,
            video: t.params.video().is_some(),
            next_tick: None,
            final_hold: 0,
        },
    ))
}
impl Muxer for Writer {
    fn needs_dts_order(&self) -> bool {
        true
    }
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let mut options = AviMuxOptions::default();
        let mut streams = Vec::new();
        for t in &h.tracks {
            let (info, state) = parameters(t, streams.len() as u32, &mut options)?;
            if self.tracks.insert(t.id, state).is_some() {
                return Err(bad("duplicate AVI track"));
            }
            streams.push(info);
        }
        let output = self
            .output
            .take()
            .ok_or_else(|| bad("header already written"))?;
        let mut mux = open_with_options(output, &streams, AviKind::OpenDml(self.limit), options)
            .map_err(bad)?;
        mux.write_header().map_err(bad)?;
        self.mux = Some(mux);
        Ok(())
    }
    fn write_packet(&mut self, pkt: &Packet) -> Result<()> {
        let mux = self.mux.as_mut().ok_or_else(|| bad("missing AVI header"))?;
        let s = self
            .tracks
            .get_mut(&pkt.track_id)
            .ok_or_else(|| bad("unknown AVI track"))?;
        let bytes = pkt
            .data
            .as_slice()
            .ok_or_else(|| bad("AVI requires a CPU packet"))?;
        let data = match s.payload {
            Payload::Avc(n) => wedeo_syntax::h264::avcc_to_annexb(bytes, n)?,
            Payload::Hevc(n) => wedeo_syntax::hevc::hvcc_to_annexb(bytes, n)?,
            Payload::Dib {
                row,
                height,
                stored,
            } => {
                let stride = row.next_multiple_of(4);
                if bytes.len() != height * if stored { stride } else { row } {
                    return Err(bad("wrong AVI DIB packet size"));
                }
                if stored || stride == row {
                    bytes.to_vec()
                } else {
                    let mut out = vec![0; stride * height];
                    for (src, dst) in bytes.chunks_exact(row).zip(out.chunks_exact_mut(stride)) {
                        dst[..row].copy_from_slice(src);
                    }
                    out
                }
            }
            Payload::Pcm(align) if bytes.len() % align != 0 => {
                return Err(bad("incomplete PCM sample frame"));
            }
            _ => bytes.to_vec(),
        };
        let tb = timebase(s.tb);
        if s.video
            && let Some(tick) = pkt
                .dts
                .rescale(pkt.time_base, s.tb, Rounding::NearInf)
                .get()
        {
            if let Some(next) = s.next_tick {
                let gap = tick.saturating_sub(next);
                if !(0..=60000).contains(&gap) {
                    return Err(bad("AVI decode timestamps exceed representable clock"));
                }
                for _ in 0..gap {
                    mux.write_packet(&ox::Packet::new(s.index, tb, Vec::new()))
                        .map_err(bad)?;
                }
            }
            s.final_hold = rescale_q(pkt.duration, pkt.time_base, s.tb)
                .saturating_sub(1)
                .max(0);
            if s.final_hold > 60000 {
                return Err(bad("AVI picture duration exceeds 60000 skipped ticks"));
            }
            s.next_tick = Some(
                tick.checked_add(1)
                    .ok_or_else(|| bad("AVI timestamp overflow"))?,
            );
        }
        let mut out = ox::Packet::new(s.index, tb, data);
        out.flags.keyframe = pkt.flags.contains(PacketFlags::KEY) || !s.video;
        mux.write_packet(&out).map_err(bad)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        let mut mux = self.mux.take().ok_or_else(|| bad("missing AVI header"))?;
        // AVI durations are implicit. Preserve a final long picture after EOS.
        for s in self.tracks.values() {
            for _ in 0..s.final_hold {
                mux.write_packet(&ox::Packet::new(s.index, timebase(s.tb), Vec::new()))
                    .map_err(bad)?;
            }
        }
        mux.write_trailer().map_err(bad)?;
        drop(mux);
        if let Some((mut file, mut sink)) = self.spool.take() {
            file.rewind().map_err(ioerr)?;
            io::copy(&mut file, &mut sink).map_err(ioerr)?;
            sink.flush().map_err(ioerr)?;
        }
        Ok(())
    }
}
