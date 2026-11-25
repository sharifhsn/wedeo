#![forbid(unsafe_code)]
use rusty_h264_common::YuvFrame;
use rusty_h264_encoder::{Encoder, EncoderConfig};
use std::{
    env,
    error::Error,
    io::{self, Read},
    path::Path,
    process::ExitCode,
};
use tempfile::NamedTempFile;
use wedeo_core::{
    BorderPadding, BorderedPlane, Buffer, BufferPool, CodecId, ColorDesc, ContainerHeader,
    FileSink, Muxer, Packet, PacketFlags, PixelLayout, Rational, StreamParams, Timestamp,
    TrackDescriptor, TrackId, VideoFrame, VideoStreamParams,
};
use wedeo_format_mp4::muxer::Mp4Muxer;
use wedeo_syntax::h264::{avcc_from_annexb, iter_annexb_nals};
use wedeo_video_ops::{CpuSwsBackend, SwsBackend, SwsOpList, SwsOptions, VideoContract};

type FilmResult<T> = Result<T, Box<dyn Error>>;
const TB: Rational = Rational::new(1, 24);
const TRACK: TrackId = TrackId(1);
const USAGE: &str = "Usage: wedeo-film rgb24|yuv420p WIDTH HEIGHT FRAME_COUNT OUTPUT.mp4\nRead exactly FRAME_COUNT packed RGB24 or planar Y/U/V frames on stdin. Produce one 24 fps H.264 video track. The output path must be new.";

fn packet(annexb: &[u8], index: usize) -> FilmResult<Packet> {
    let mut bytes = Vec::with_capacity(annexb.len());
    let mut key = false;
    let mut has_slice = false;
    for nal in iter_annexb_nals(annexb) {
        let nal = nal?;
        let kind = nal.raw[0] & 31;
        if matches!(kind, 7 | 8) {
            continue;
        }
        has_slice |= matches!(kind, 1 | 5);
        key |= kind == 5;
        bytes.extend_from_slice(&u32::try_from(nal.raw.len())?.to_be_bytes());
        bytes.extend_from_slice(nal.raw);
    }
    if !has_slice {
        return Err("encoder emitted no picture".into());
    }
    let mut p = Packet::new(Buffer::from_slice(&bytes), TRACK, TB);
    p.pts = Timestamp::new(index as i64);
    p.dts = p.pts;
    p.duration = 1;
    p.flags.set(PacketFlags::KEY, key);
    Ok(p)
}

fn write_film(
    format: &str,
    width: usize,
    height: usize,
    count: usize,
    output: &Path,
) -> FilmResult<()> {
    if !matches!(format, "rgb24" | "yuv420p")
        || !(16..=1920).contains(&width)
        || !(16..=1080).contains(&height)
        || !width.is_multiple_of(2)
        || !height.is_multiple_of(2)
        || !(1..=14400).contains(&count)
    {
        return Err(
            "expected rgb24 or yuv420p, even dimensions 16..1920 by 16..1080, and 1..14400 frames"
                .into(),
        );
    }
    if output.exists() {
        return Err("output already exists".into());
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = NamedTempFile::new_in(parent)?;
    let mut mux = Mp4Muxer::new(Box::new(FileSink::create(temp.path())?));
    let mut config = EncoderConfig::baseline(width, height);
    config.framerate = 24.0;
    config.gop_size = 24;
    let mut encoder = Encoder::new(config)?;
    let mut yuv = YuvFrame::black(width, height);
    let mut input = io::stdin().lock();
    let pool = BufferPool::new();
    let mut rgb = if format == "rgb24" {
        let plane = BorderedPlane::new(&pool, width * 3, height, BorderPadding::NONE);
        let mut frame =
            VideoFrame::from_planes(width as u32, height as u32, PixelLayout::RGB24, vec![plane]);
        frame.color = ColorDesc {
            transfer: ColorDesc::BT709_LIMITED.transfer,
            ..ColorDesc::SRGB
        };
        let dst = VideoContract::new(width as u32, height as u32, PixelLayout::YUV420P)
            .with_color(ColorDesc::BT709_LIMITED);
        let ops = SwsOpList::build(
            &VideoContract::from_frame(&frame),
            &dst,
            SwsOptions::default(),
        )?;
        Some((frame, CpuSwsBackend::new().compile(&ops)?))
    } else {
        None
    };
    let mut payload_bytes = 0;
    for index in 0..count {
        if let Some((source, ops)) = &mut rgb {
            let plane = &mut source.planes_mut().ok_or("RGB storage unavailable")?[0];
            for y in 0..height {
                input.read_exact(&mut plane.row_mut(y).ok_or("missing RGB row")?[..width * 3])?;
            }
            let converted = ops.execute(source, &pool)?;
            let planes = converted.planes().ok_or("missing CPU planes")?;
            for (i, dst) in [&mut yuv.y, &mut yuv.u, &mut yuv.v].into_iter().enumerate() {
                let stride = if i == 0 { width } else { width / 2 };
                for (y, line) in dst.chunks_exact_mut(stride).enumerate() {
                    line.copy_from_slice(&planes[i].row(y).ok_or("missing YUV row")?[..stride]);
                }
            }
        } else {
            input.read_exact(&mut yuv.y)?;
            input.read_exact(&mut yuv.u)?;
            input.read_exact(&mut yuv.v)?;
        }
        let au = encoder.try_encode(&yuv)?;
        if index == 0 {
            let mut params =
                VideoStreamParams::new(width as u32, height as u32, PixelLayout::YUV420P);
            params.color = ColorDesc::BT709_LIMITED;
            params.extradata = avcc_from_annexb(&au)?;
            let mut header = ContainerHeader::new("mp4");
            header.tracks.push(TrackDescriptor::new(
                TRACK,
                CodecId::H264,
                TB,
                StreamParams::Video(params),
            ));
            mux.write_header(&header)?;
        }
        let p = packet(&au, index)?;
        payload_bytes += p.data.len();
        if payload_bytes > 128 * 1024 * 1024 {
            return Err("encoded payload exceeds 128 MiB faststart limit".into());
        }
        mux.write_packet(&p)?;
    }
    if input.read(&mut [0])? != 0 {
        return Err("input exceeds declared frame count".into());
    }
    if !encoder.flush().is_empty() {
        return Err("unexpected delayed access unit".into());
    }
    Box::new(mux).finalize()?;
    temp.persist_noclobber(output)?;
    Ok(())
}

fn run() -> FilmResult<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [help] if help == "--help" || help == "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        [version] if version == "--version" => {
            println!("wedeo-film {} (interface 1)", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        [fmt, w, h, n, out] => write_film(
            fmt.to_str().ok_or(USAGE)?,
            w.to_str().ok_or(USAGE)?.parse()?,
            h.to_str().ok_or(USAGE)?.parse()?,
            n.to_str().ok_or(USAGE)?.parse()?,
            Path::new(out),
        ),
        _ => Err(USAGE.into()),
    }
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wedeo-film: {e}");
            ExitCode::FAILURE
        }
    }
}
