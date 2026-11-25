#![forbid(unsafe_code)]
use flacenc::{bitsink::ByteSink, component::BitRepr, error::Verify, source::MemSource};
use std::{env, error::Error, path::Path, process::ExitCode};
use wedeo_core::{
    AudioStreamParams, Buffer, CodecId, ContainerHeader, Demuxer, DemuxerFactory, ErrorPolicy,
    FileSink, FileSource, Muxer, Packet, PacketFlags, Rational, RecvStatus, SampleFormat,
    StreamParams, Timestamp, TrackDescriptor, TrackId,
};
use wedeo_format_mp4::{demuxer::Mp4Demuxer, muxer::Mp4Muxer};
use wedeo_format_wav::WavDemuxerFactory;
type R<T> = Result<T, Box<dyn Error>>;
const HELP: &str = "Usage: wedeo-presentation VIDEO_ONLY.mp4 PROGRAM.wav NEW_OUTPUT.mp4\nOne 24-fps, no-reorder H.264 video + duration-matched mono/stereo s16le WAV (8–48 kHz, up to 120 s). Output contains original AVC and lossless FLAC.";
fn local(path: &Path, max: u64) -> R<Box<FileSource>> {
    let m = path.metadata()?;
    if !m.is_file() || m.len() == 0 || m.len() > max {
        return Err("input must be a bounded nonempty regular file".into());
    }
    Ok(Box::new(FileSource::open(path)?))
}
fn next(source: &mut dyn Demuxer) -> R<Option<Packet>> {
    match source.read_packet()? {
        RecvStatus::Ready(p) => Ok(Some(p)),
        RecvStatus::Eof => Ok(None),
        RecvStatus::NeedMore => Err("incomplete file packet".into()),
    }
}
fn encode_wav(wav: &Path) -> R<(flacenc::component::Stream, AudioStreamParams, usize)> {
    let mut demux = WavDemuxerFactory.open(local(wav, 24 * 1024 * 1024)?, ErrorPolicy::Strict)?;
    let [track] = demux.header().tracks.as_slice() else {
        return Err("expected one WAV track".into());
    };
    let params = track.params.audio().ok_or("expected PCM audio")?.clone();
    let channels = params.channel_layout.nb_channels as usize;
    let rate = params.sample_rate as usize;
    if track.codec_id != CodecId::PcmS16le
        || !(1..=2).contains(&channels)
        || !(8000..=48000).contains(&rate)
        || params.block_align as usize != 2 * channels
    {
        return Err("expected 8–48 kHz mono/stereo s16le PCM WAV".into());
    }
    let count = usize::try_from(track.duration)?;
    if count == 0 || count > 120 * rate {
        return Err("expected 1 sample through 120 seconds".into());
    }
    let mut pcm = Vec::with_capacity(count * channels);
    while let Some(p) = next(demux.as_mut())? {
        let bytes = p.data.data();
        if !bytes.len().is_multiple_of(2 * channels)
            || bytes.len() / 2 > count * channels - pcm.len()
        {
            return Err("invalid PCM frame count".into());
        }
        pcm.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|s| i32::from(i16::from_le_bytes(*s))),
        );
    }
    if pcm.len() != count * channels {
        return Err("WAV ended before its declared sample count".into());
    }
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|_| "invalid FLAC configuration")?;
    let source = MemSource::from_samples(&pcm, channels, 16, rate);
    drop(pcm);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)?;
    Ok((stream, params, count))
}
fn presentation(video: &Path, wav: &Path, out: &Path) -> R<()> {
    if out.exists() {
        return Err("output already exists".into());
    }
    let mut avc = Mp4Demuxer::open(local(video, 128 * 1024 * 1024)?, ErrorPolicy::Strict)?;
    let [src] = avc.header().tracks.as_slice() else {
        return Err("expected video-only MP4".into());
    };
    if src.codec_id != CodecId::H264 || !src.edit_list.is_empty() {
        return Err("expected H.264 with no edit list".into());
    }
    let video_track = src.clone();
    let (stream, wav_params, count) = encode_wav(wav)?;
    let rate = wav_params.sample_rate;
    let audio_id = TrackId(if video_track.id.0 == 0 { 1 } else { 0 });
    let tb = Rational::new(1, rate as i32);
    let mut params = AudioStreamParams::new(rate, SampleFormat::S32, wav_params.channel_layout);
    params.bits_per_coded_sample = 16;
    let mut si = ByteSink::new();
    stream.stream_info().write(&mut si)?;
    if si.as_slice().len() != 34 {
        return Err("invalid FLAC STREAMINFO size".into());
    }
    params.extradata.extend_from_slice(si.as_slice());
    let audio = TrackDescriptor::new(audio_id, CodecId::Flac, tb, StreamParams::Audio(params));
    let mut header = ContainerHeader::new("mp4");
    header.tracks = vec![video_track.clone(), audio];
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let tmp = tempfile::NamedTempFile::new_in(parent)?;
    let mut mux = Box::new(Mp4Muxer::new(Box::new(FileSink::create(tmp.path())?)));
    mux.write_header(&header)?;
    let (mut vi, mut ai, mut sample) = (0_i64, 0_usize, 0_usize);
    while let Some(v) = next(&mut avc)? {
        if vi >= 24 * 120
            || v.track_id != video_track.id
            || v.pts != v.dts
            || v.time_base != video_track.time_base
            || !v.time_base.is_valid()
            || i128::from(v.pts.get().ok_or("missing PTS")?) * i128::from(v.time_base.num) * 24
                != i128::from(vi) * i128::from(v.time_base.den)
            || i128::from(v.duration) * i128::from(v.time_base.num) * 24
                != i128::from(v.time_base.den)
        {
            return Err("expected contiguous 24-fps video starting at zero, PTS = DTS".into());
        }
        mux.write_packet(&v)?;
        vi += 1;
        while (sample as i64) * 24 < vi * i64::from(rate) && ai < stream.frame_count() {
            let frame = stream.frame(ai).ok_or("missing FLAC block")?;
            let mut sink = ByteSink::new();
            frame.write(&mut sink)?;
            let mut p = Packet::new(Buffer::from_slice(sink.as_slice()), audio_id, tb);
            p.pts = Timestamp::new(sample as i64);
            p.dts = p.pts;
            p.duration = frame.block_size() as i64;
            p.flags = PacketFlags::KEY;
            mux.write_packet(&p)?;
            sample += frame.block_size();
            ai += 1;
        }
    }
    if vi * i64::from(rate) != count as i64 * 24 || ai != stream.frame_count() || sample != count {
        return Err("video and PCM lengths must match exactly".into());
    }
    mux.finalize()?;
    tmp.persist_noclobber(out)?;
    Ok(())
}
fn run() -> R<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [h] if h == "--help" || h == "-h" => {
            println!("{HELP}");
            Ok(())
        }
        [v] if v == "--version" => {
            println!(
                "wedeo-presentation {} (interface 1)",
                env!("CARGO_PKG_VERSION")
            );
            Ok(())
        }
        [v, w, o] => presentation(v.as_ref(), w.as_ref(), o.as_ref()),
        _ => Err(HELP.into()),
    }
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wedeo-presentation: {e}");
            ExitCode::FAILURE
        }
    }
}
