use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};
use wedeo_core::{
    CodecId, ContainerHeader, Demuxer, ErrorPolicy, FileSink, FileSource, Muxer, Rational,
    RecvStatus, Timestamp,
};
use wedeo_format_mp4::{demuxer::Mp4Demuxer, muxer::Mp4Muxer};

fn open(path: &Path) -> Mp4Demuxer {
    Mp4Demuxer::open(
        Box::new(FileSource::open(path).unwrap()),
        ErrorPolicy::Strict,
    )
    .unwrap()
}

// Use a real H.264 key picture from the repository's existing public studio clip.
fn single_frame(path: &Path) {
    let sample =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web/samples/h264_aac_320x240.mp4");
    let mut src = open(&sample);
    let mut t = src
        .header()
        .tracks
        .iter()
        .find(|t| t.codec_id == CodecId::H264)
        .unwrap()
        .clone();
    t.time_base = Rational::new(1, 24);
    t.edit_list.clear();
    t.duration = 1;
    t.nb_frames = Some(1);
    let mut p = loop {
        match src.read_packet().unwrap() {
            RecvStatus::Ready(p)
                if p.track_id == t.id && p.flags.contains(wedeo_core::PacketFlags::KEY) =>
            {
                break p;
            }
            RecvStatus::Eof => panic!("missing keyframe"),
            _ => (),
        }
    };
    p.time_base = t.time_base;
    p.pts = Timestamp::new(0);
    p.dts = p.pts;
    p.duration = 1;
    let mut header = ContainerHeader::new("mp4");
    header.tracks.push(t);
    let mut out = Box::new(Mp4Muxer::new(Box::new(FileSink::create(path).unwrap())));
    out.write_header(&header).unwrap();
    out.write_packet(&p).unwrap();
    out.finalize().unwrap();
}
fn write_wav(path: &Path, count: u32) {
    let mut b = b"RIFF".to_vec();
    b.extend((36 + count * 2).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(24000u32.to_le_bytes());
    b.extend(48000u32.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    b.extend(16u16.to_le_bytes());
    b.extend(b"data");
    b.extend((count * 2).to_le_bytes());
    for i in 0..count {
        b.extend((i as i16 - 500).to_le_bytes());
    }
    fs::write(path, b).unwrap()
}
fn run(v: &Path, w: &Path, o: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_wedeo-presentation"))
        .args([v, w, o])
        .output()
        .unwrap()
}

#[test]
fn copies_video_and_counts_final_audio_block_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let v = dir.path().join("v.mp4");
    let w = dir.path().join("a.wav");
    let out = dir.path().join("out.mp4");
    single_frame(&v);
    write_wav(&w, 999);
    assert!(!run(&v, &w, &out).status.success());
    assert!(!out.exists());
    write_wav(&w, 1000);
    let result = run(&v, &w, &out);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let before = fs::read(&out).unwrap();
    assert!(!run(&v, &w, &out).status.success());
    assert_eq!(before, fs::read(&out).unwrap());
    let mut src = open(&v);
    let RecvStatus::Ready(input) = src.read_packet().unwrap() else {
        panic!()
    };
    let mut output = open(&out);
    let tracks = &output.header().tracks;
    assert_eq!(tracks.len(), 2);
    assert_eq!(tracks[1].codec_id, CodecId::Flac);
    let audio_id = tracks[1].id;
    let mut seen = 0;
    while let RecvStatus::Ready(p) = output.read_packet().unwrap() {
        if p.track_id == audio_id {
            assert_eq!(p.pts, Timestamp::new(0));
            assert_eq!(p.duration, 1000);
            assert_eq!(p.time_base, Rational::new(1, 24000));
        } else {
            assert_eq!(p.data.data(), input.data.data());
            assert_eq!(
                (p.pts, p.dts, p.duration, p.time_base),
                (input.pts, input.dts, input.duration, input.time_base)
            );
        }
        seen += 1;
    }
    assert_eq!(seen, 2);
}
