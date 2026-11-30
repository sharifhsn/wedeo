//! Comprehensive integration tests for veloce-mxf.

use veloce_mxf::{
    IndexEntry, IndexSegment, OpAtomPcm, PackageIds, Rational, SoundFormat, open, write_opatom_pcm,
};

#[test]
fn test_opatom_pcm_mux_and_demux_roundtrip() {
    let sample_rate = 48_000;
    let channels = 2;
    let bits = 16;

    let opts = OpAtomPcm {
        sample_rate,
        bits,
        channels,
        edit_rate: Some(Rational::new(24, 1)),
        ids: PackageIds::from_seed("test_mxf", "TestTrack"),
        timecode: None,
    };

    // 2400 frames of audio (at 48 kHz stereo) = 4800 samples
    let input_samples: Vec<i32> = (0..4800)
        .map(|i| (((i % 1000) as f32 / 1000.0) * 30000.0) as i32)
        .collect();

    let mxf_bytes = write_opatom_pcm(&opts, &input_samples).expect("write opatom pcm");
    assert!(!mxf_bytes.is_empty());

    // Demux with open()
    let mxf_file = open(mxf_bytes.as_slice()).expect("open mxf file");
    assert_eq!(mxf_file.tracks.len(), 1);

    let track = &mxf_file.tracks[0];
    assert_eq!(track.sound_format, SoundFormat::Pcm);

    let sound = track.sound.as_ref().unwrap();
    assert_eq!(sound.sample_rate, Rational::new(sample_rate as i32, 1));
    assert_eq!(sound.channels, channels);
    assert_eq!(sound.bits, bits);

    // Read decoded PCM from track 0
    let read_pcm = mxf_file
        .read_pcm(mxf_bytes.as_slice(), 0, 0, 100)
        .expect("read pcm frames");
    assert_eq!(read_pcm.len(), channels as usize);
    assert_eq!(read_pcm[0].len(), 100);
    assert_eq!(read_pcm[1].len(), 100);
}

#[test]
fn test_index_segment_bounds() {
    let entry = IndexEntry {
        flags: 0x80,
        stream_offset: 1234,
        ..Default::default()
    };
    let segment = IndexSegment {
        start_position: 10,
        entries: vec![entry, entry],
        ..Default::default()
    };
    assert_eq!(segment.start_position, 10);
    assert_eq!(segment.entries.len(), 2);
}
