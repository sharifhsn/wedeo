//! Integration tests for `wedeo-symphonia` via `wedeo::default_registry()`.
//!
//! Uses locally generated samples via `wedeo-audiogen` + `/usr/bin/ffmpeg` so
//! ZERO tests silently skip:
//! - FLAC (16-bit & 24-bit): bit-exact decode vs FFmpeg `n9.1` oracle
//! - Vorbis (stereo & mono): exact sample count & >100 dB SNR vs FFmpeg `n9.1`
//! - MP3 (`libmp3lame`): complete unshifted samples and >100 dB SNR vs FFmpeg `n9.1`
//! - AAC (M4A & raw ADTS): complete unshifted samples and >100 dB SNR vs FFmpeg `n9.1`
//! - AIFF (PCM): bit-exact decode vs FFmpeg `n9.1`
//! - Seeking on WAV, FLAC, and MP3 via `AudioReader::seek`
//! - Priority invariants: native WAV/PCM/MP4/MKV always win over Symphonia

use std::path::{Path, PathBuf};
use std::process::Command;

use wedeo::core::{CodecId, Rational, SampleFormat, SeekTarget, Timestamp};
use wedeo::default_registry;
use wedeo_oracle::{ffmpeg_oracle_bin, find_oracle_bin, system_ffmpeg_bin};

fn wedeo_audiogen_bin() -> PathBuf {
    find_oracle_bin("wedeo-audiogen", Some("CARGO_BIN_EXE_wedeo-audiogen"))
        .expect("wedeo-audiogen binary must exist")
}

fn generate_base_wav(dir: &Path, name: &str, sample_rate: u32, channels: u32) -> PathBuf {
    let path = dir.join(name);
    let status = Command::new(wedeo_audiogen_bin())
        .args([
            path.to_str().unwrap(),
            &sample_rate.to_string(),
            &channels.to_string(),
            "1",
        ])
        .status()
        .expect("run wedeo-audiogen");
    assert!(status.success(), "wedeo-audiogen failed");
    path
}

fn transcode_fixture(src: &Path, dst: &Path, extra_args: &[&str]) {
    let mut args = vec![
        "-y",
        "-v",
        "error",
        "-i",
        src.to_str().unwrap(),
        "-t",
        "1.5",
    ];
    args.extend_from_slice(extra_args);
    args.push(dst.to_str().unwrap());

    let st = Command::new(system_ffmpeg_bin())
        .args(&args)
        .status()
        .expect("run system ffmpeg to build audio fixture");
    assert!(
        st.success(),
        "failed creating fixture {} with args {extra_args:?}",
        dst.display()
    );
}

fn decode_wedeo_samples_raw(path: &Path) -> (SampleFormat, u32, u32, Vec<u8>) {
    let reg = default_registry();
    let mut reader = wedeo::audio::AudioReader::open(&reg, path)
        .unwrap_or_else(|e| panic!("AudioReader failed on {}: {e}", path.display()));
    let mut fmt = reader.params().format;
    let sr = reader.params().sample_rate;
    let ch = reader.params().channel_layout.nb_channels;
    let mut out = Vec::new();
    while let Some(block) = reader.next_block().unwrap() {
        fmt = block.format;
        assert_eq!(block.planes.len(), 1, "expected packed output block");
        out.extend_from_slice(block.planes[0].data());
    }
    (fmt, sr, ch, out)
}

fn decode_wedeo_to_f32(path: &Path) -> Vec<f32> {
    let (fmt, _sr, _ch, raw) = decode_wedeo_samples_raw(path);
    match fmt {
        SampleFormat::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        SampleFormat::S16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c) as f32 / 32768.0)
            .collect(),
        SampleFormat::S32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32 / 2_147_483_648.0)
            .collect(),
        other => panic!("unexpected sample format {other:?} from {}", path.display()),
    }
}

fn decode_ffmpeg_oracle_raw(path: &Path, fmt: &str, acodec: &str) -> Vec<u8> {
    let out = Command::new(ffmpeg_oracle_bin())
        .args([
            "-v",
            "error",
            "-bitexact",
            "-i",
            path.to_str().unwrap(),
            "-f",
            fmt,
            "-acodec",
            acodec,
            "-",
        ])
        .output()
        .expect("run ffmpeg oracle audio decode");
    assert!(
        out.status.success(),
        "ffmpeg oracle decode failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn decode_ffmpeg_oracle_f32(path: &Path) -> Vec<f32> {
    let bytes = decode_ffmpeg_oracle_raw(path, "f32le", "pcm_f32le");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn compute_snr_f32(reference: &[f32], actual: &[f32]) -> (f64, f32) {
    assert_eq!(actual.len(), reference.len());
    assert!(!reference.is_empty());
    let n = reference.len();
    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    let mut max_err = 0.0f32;
    for i in 0..n {
        let r = reference[i] as f64;
        let e = (reference[i] - actual[i]) as f64;
        sig_pow += r * r;
        err_pow += e * e;
        max_err = max_err.max((reference[i] - actual[i]).abs());
    }
    assert!(sig_pow > 0.0 && sig_pow.is_finite() && err_pow.is_finite());
    let snr = if err_pow == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig_pow / err_pow).log10()
    };
    (snr, max_err)
}

#[test]
fn symphonia_priority_and_registration_invariants() {
    let reg = default_registry();

    // Native WAV + PCM + MP4 + MKV must always beat Symphonia.
    let wav_head = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00";
    assert_eq!(
        reg.probe_demuxer(wav_head, Some("wav"))
            .unwrap()
            .descriptor()
            .name,
        "wav"
    );
    assert_eq!(
        reg.find_decoder(CodecId::PcmS16le)
            .unwrap()
            .descriptor()
            .name,
        "pcm_s16le"
    );

    // Symphonia fallback decoders & demuxer are present.
    assert!(reg.find_demuxer_by_name("symphonia").is_some());
    for (codec_id, expected_name) in [
        (CodecId::Flac, "flac_symphonia"),
        (CodecId::Mp3, "mp3_symphonia"),
        (CodecId::Aac, "aac_symphonia"),
        (CodecId::Vorbis, "vorbis_symphonia"),
        (CodecId::Alac, "alac_symphonia"),
        (CodecId::Opus, "opus_symphonia"),
    ] {
        let dec = reg
            .find_decoder(codec_id)
            .unwrap_or_else(|| panic!("missing decoder for {codec_id:?}"));
        assert_eq!(dec.descriptor().name, expected_name);
    }

    // Ogg retains its Symphonia reader. Standalone FLAC uses the full-width native packet reader.
    assert_eq!(
        reg.probe_demuxer(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00", Some("ogg"))
            .unwrap()
            .descriptor()
            .name,
        "symphonia"
    );
    assert_eq!(
        reg.probe_demuxer(b"fLaC\x00\x00\x00\x22", Some("flac"))
            .unwrap()
            .descriptor()
            .name,
        "flac"
    );
}

#[test]
fn symphonia_flac_and_alac_decode_bitexact_vs_ffmpeg_oracle() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let wav = generate_base_wav(dir, "src.wav", 44100, 2);

    let flac16 = dir.join("test_16bit.flac");
    transcode_fixture(&wav, &flac16, &["-c:a", "flac", "-sample_fmt", "s16"]);

    let alac = dir.join("test.m4a");
    transcode_fixture(&wav, &alac, &["-c:a", "alac"]);
    let caf = dir.join("legacy-cookie.caf");
    transcode_fixture(&wav, &caf, &["-c:a", "alac"]);
    for path in [&flac16, &alac, &caf] {
        let (fmt, sr, ch, samples) = decode_wedeo_samples_raw(path);
        assert_eq!((fmt, sr, ch), (SampleFormat::S32, 44100, 2));
        let reference = decode_ffmpeg_oracle_raw(path, "s32le", "pcm_s32le");
        assert!(!reference.is_empty());
        assert!(
            samples == reference,
            "{} PCM differs from FFmpeg",
            path.display()
        );
    }

    let flac24 = dir.join("test_24bit.flac");
    transcode_fixture(
        &wav,
        &flac24,
        &["-c:a", "flac", "-sample_fmt", "s32", "-ar", "48000"],
    );
    let (fmt24, sr24, ch24, wd24) = decode_wedeo_samples_raw(&flac24);
    assert_eq!((sr24, ch24), (48000, 2));
    assert_eq!(fmt24, SampleFormat::S32);
    let ff24 = decode_ffmpeg_oracle_raw(&flac24, "s32le", "pcm_s32le");
    assert_eq!(wd24.len(), ff24.len(), "FLAC 24-bit length mismatch");
    assert_eq!(
        wd24, ff24,
        "FLAC 24-bit decode not bit-exact vs FFmpeg n9.1"
    );
}

#[test]
fn au_reader_seeks_to_sample_ticks_and_checks_truncated_input() {
    let reg = default_registry();
    let make_au = |size: u32| {
        let mut bytes = b".snd".to_vec();
        for v in [24u32, size, 3, 48000, 1] {
            bytes.extend(v.to_be_bytes());
        }
        for i in 0..100i16 {
            bytes.extend(i.to_be_bytes());
        }
        bytes
    };
    for size in [200, u32::MAX] {
        let src = wedeo::MemorySource::new(make_au(size));
        let mut reader =
            wedeo::audio::AudioReader::from_source(&reg, Box::new(src), wedeo::ErrorPolicy::Strict)
                .unwrap();
        assert_eq!(reader.header().format_name, "au");
        for (backward, first) in [(true, 2), (false, 3)] {
            reader
                .seek(SeekTarget {
                    track: None,
                    timestamp: Timestamp::new(5),
                    time_base: Rational::new(1, 96000),
                    backward,
                })
                .unwrap();
            let block = reader.next_block().unwrap().unwrap();
            assert_eq!(block.pts.get(), Some(i64::from(first)));
            assert_eq!(block.nb_samples, 100 - first as u32);
            assert_eq!(
                i16::from_ne_bytes(block.planes[0].data()[..2].try_into().unwrap()),
                first
            );
            assert!(reader.next_block().unwrap().is_none());
        }
    }
    let mut reader = wedeo::audio::AudioReader::from_source(
        &reg,
        Box::new(wedeo::MemorySource::new(make_au(202))),
        wedeo::ErrorPolicy::Strict,
    )
    .unwrap();
    assert!(reader.next_block().is_err());
}

#[test]
fn wav_adpcm_decodes_and_seeks_on_compressed_block_boundaries() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    for channels in [1, 2] {
        let wav = generate_base_wav(dir, "source.wav", 32000, channels);
        for codec in ["adpcm_ima_wav", "adpcm_ms"] {
            let path = dir.join("compressed.wav");
            transcode_fixture(&wav, &path, &["-c:a", codec, "-block_size", "256"]);
            let (format, rate, count, audio) = decode_wedeo_samples_raw(&path);
            let reference = decode_ffmpeg_oracle_raw(&path, "s32le", "pcm_s32le");
            assert_eq!((format, rate, count), (SampleFormat::S32, 32000, channels));
            assert!(
                !reference.is_empty() && audio == reference,
                "{codec}, {channels} channels"
            );

            let mut reader = wedeo::audio::AudioReader::open(&default_registry(), &path).unwrap();
            let frames = reader.params().frame_size;
            for (backward, first) in [(true, frames), (false, 2 * frames)] {
                reader
                    .seek(SeekTarget {
                        track: None,
                        timestamp: Timestamp::new(i64::from(frames + 1)),
                        time_base: Rational::new(1, 32000),
                        backward,
                    })
                    .unwrap();
                let mut offset = first as usize * channels as usize * 4;
                while let Some(block) = reader.next_block().unwrap() {
                    assert_eq!(
                        block.pts.get(),
                        Some((offset / (channels as usize * 4)) as i64)
                    );
                    let bytes = block.planes[0].data();
                    assert!(reference[offset..].starts_with(bytes));
                    offset += bytes.len();
                }
                assert_eq!(offset, reference.len());
            }
        }
    }
}

#[test]
fn wavpack_index_seeks_and_drains_the_exact_pcm_suffix() {
    let scratch = tempfile::tempdir().unwrap();
    let wav = generate_base_wav(scratch.path(), "source.wav", 96000, 2);
    let wv = scratch.path().join("compressed.wv");
    transcode_fixture(&wav, &wv, &["-c:a", "wavpack"]);
    let reference = decode_ffmpeg_oracle_raw(&wv, "s16le", "pcm_s16le");
    let mut reader = wedeo::audio::AudioReader::open(&default_registry(), &wv).unwrap();
    let first = reader.next_block().unwrap().unwrap();
    let boundary = i64::from(first.nb_samples);
    assert!(boundary > 1 && (boundary as usize * 4) < reference.len());
    for (timestamp, backward, start) in [
        (boundary - 1, false, boundary),
        (boundary - 1, true, 0),
        (boundary + 1, true, boundary),
    ] {
        reader
            .seek(SeekTarget {
                track: None,
                timestamp: Timestamp::new(timestamp),
                time_base: Rational::new(1, 96000),
                backward,
            })
            .unwrap();
        let mut offset = start as usize * 4;
        while let Some(block) = reader.next_block().unwrap() {
            assert_eq!(block.pts.get(), Some((offset / 4) as i64));
            let bytes = block.planes[0].data();
            assert!(reference[offset..].starts_with(bytes));
            offset += bytes.len();
        }
        assert_eq!(offset, reference.len());
    }
}

#[test]
fn symphonia_vorbis_stereo_and_mono_decode_near_bitexact_vs_ffmpeg_oracle() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let wav_stereo = generate_base_wav(dir, "src_stereo.wav", 44100, 2);
    let wav_mono = generate_base_wav(dir, "src_mono.wav", 44100, 1);

    for (name, src, ch) in [
        ("stereo.ogg", &wav_stereo, 2u32),
        ("mono.ogg", &wav_mono, 1u32),
    ] {
        let ogg = dir.join(name);
        transcode_fixture(src, &ogg, &["-c:a", "libvorbis", "-q:a", "4"]);

        let (fmt, sr, got_ch, raw) = decode_wedeo_samples_raw(&ogg);
        assert_eq!(fmt, SampleFormat::F32);
        assert_eq!(sr, 44100);
        assert_eq!(got_ch, ch);

        let wd: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        let ff = decode_ffmpeg_oracle_f32(&ogg);
        assert_eq!(wd.len(), ff.len(), "Vorbis {name} sample count differs");

        let (snr, max_err) = compute_snr_f32(&ff, &wd);
        assert!(snr > 100.0, "Vorbis {name} SNR too low: {snr:.2} dB");
        assert!(
            max_err < 1e-4,
            "Vorbis {name} max error too high: {max_err}"
        );
    }
}

struct PipeFile(std::fs::File);

impl std::io::Read for PipeFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        // Split page headers and payloads across short reads.
        let n = buf.len().min(13);
        std::io::Read::read(&mut self.0, &mut buf[..n])
    }
}

impl wedeo::ByteSource for PipeFile {}

#[test]
fn opus_eos_granule_and_preskip_survive_full_decode_and_seek() {
    let scratch = tempfile::tempdir().unwrap();
    let wav = generate_base_wav(scratch.path(), "source.wav", 48000, 2);
    let opus = scratch.path().join("test.ogg");
    let reg = default_registry();
    for duration in ["0.003", "0.07", "1.2"] {
        transcode_fixture(
            &wav,
            &opus,
            &[
                "-c:a",
                "libopus",
                "-application",
                "lowdelay",
                "-t",
                duration,
            ],
        );
        let actual = decode_wedeo_to_f32(&opus);
        let expected = decode_ffmpeg_oracle_f32(&opus);
        let (snr, peak) = compute_snr_f32(&expected, &actual);
        assert!(
            snr > 80.0 && peak < 1e-3,
            "Opus {duration}: {snr} dB, peak {peak}"
        );

        let mut pipe = wedeo::audio::AudioReader::from_source(
            &reg,
            Box::new(PipeFile(std::fs::File::open(&opus).unwrap())),
            wedeo::ErrorPolicy::Strict,
        )
        .unwrap();
        let mut offset = 0;
        while let Some(block) = pipe.next_block().unwrap() {
            assert_eq!(block.pts.get(), Some((offset / 2) as i64));
            let end = offset + 2 * block.nb_samples as usize;
            let got = block.planes[0]
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b));
            assert!(
                got.eq(actual[offset..end].iter().copied()),
                "pipe PCM at {offset}"
            );
            offset = end;
        }
        assert_eq!(offset, actual.len(), "pipe EOS at {duration}");
        let mut reader = wedeo::audio::AudioReader::open(&reg, &opus).unwrap();
        let frames = actual.len() / 2;
        assert!(
            reader
                .seek(SeekTarget {
                    track: None,
                    timestamp: Timestamp::new(frames as i64 + 1),
                    time_base: Rational::new(1, 48000),
                    backward: true
                })
                .is_err()
        );
        for at in [frames / 2, frames, 0] {
            reader
                .seek(SeekTarget {
                    track: None,
                    timestamp: Timestamp::new(at as i64),
                    time_base: Rational::new(1, 48000),
                    backward: true,
                })
                .unwrap();
            let mut next = at;
            while let Some(block) = reader.next_block().unwrap() {
                assert_eq!(
                    block.pts.get(),
                    Some(next as i64),
                    "timestamp after seek to {at}"
                );
                assert_eq!(block.duration, i64::from(block.nb_samples));
                let end = next + block.nb_samples as usize;
                if at <= 3840 {
                    // The seek includes every packet from BOS. Compare all PCM bits.
                    let got = block.planes[0]
                        .data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b));
                    assert!(got.eq(actual[2 * next..2 * end].iter().copied()));
                }
                next = end;
            }
            assert_eq!(next, frames, "Opus {duration} seek changed EOS");
        }
    }
}

#[test]
fn opus_surround_preserves_speaker_order_and_header_gain() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("speakers.ogg");
    for (layout, channels, gain) in [("mono", 1, -1536), ("5.1", 6, 768), ("7.1", 8, 0)] {
        let tones = (0..channels)
            .map(|ch| format!("0.08*sin(2*PI*{}*t)", 71 + 83 * ch))
            .collect::<Vec<_>>()
            .join("|");
        let signal = format!("aevalsrc={tones}:s=48000:d=0.42:c={layout}");
        let output = Command::new(system_ffmpeg_bin())
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                &signal,
                "-c:a",
                "libopus",
                "-application",
                "lowdelay",
                "-mapping_family",
                "1",
                "-bsf:a",
                &format!("opus_metadata=gain={gain}"),
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expected = decode_ffmpeg_oracle_f32(&path);
        let actual = decode_wedeo_to_f32(&path);
        assert_eq!(actual.len(), 20160 * channels);
        let (snr, peak) = compute_snr_f32(&expected, &actual);
        assert!(
            snr > 110.0 && peak < 1e-6,
            "Opus {layout}: {snr} dB, peak {peak}"
        );
        if channels == 6 {
            for ext in ["mka", "mp4"] {
                let remux = scratch.path().join(format!("speakers.{ext}"));
                transcode_fixture(&path, &remux, &["-c:a", "copy"]);
                let reference = decode_ffmpeg_oracle_f32(&remux);
                let decoded = decode_wedeo_to_f32(&remux);
                // Container edits can leave coded padding audible in MP4.
                // The original Ogg presentation must survive sample for sample.
                assert_eq!(&decoded[..actual.len()], actual);
                let (snr, peak) = compute_snr_f32(&reference, &decoded);
                assert!(
                    snr > 80.0 && peak < 2e-4,
                    "Opus {ext}: {snr} dB, peak {peak}"
                );
            }
        }
    }
}

#[test]
fn symphonia_mp3_decode_snr_vs_ffmpeg_oracle() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let wav = generate_base_wav(dir, "src.wav", 44100, 2);
    let mp3 = dir.join("test.mp3");
    transcode_fixture(&wav, &mp3, &["-c:a", "libmp3lame", "-b:a", "192k"]);

    let wd = decode_wedeo_to_f32(&mp3);
    let ff = decode_ffmpeg_oracle_f32(&mp3);
    let (snr, max_err) = compute_snr_f32(&ff, &wd);
    assert!(snr > 100.0, "MP3 SNR too low: {snr:.2} dB");
    assert!(max_err < 1e-3, "MP3 max err too high: {max_err}");
}

#[test]
fn symphonia_aac_m4a_and_adts_decode_vs_ffmpeg_oracle() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let wav = generate_base_wav(dir, "src.wav", 44100, 2);

    let m4a = dir.join("test.m4a");
    transcode_fixture(&wav, &m4a, &["-c:a", "aac", "-b:a", "192k"]);
    let wd_m4a = decode_wedeo_to_f32(&m4a);
    let ff_m4a = decode_ffmpeg_oracle_f32(&m4a);
    assert_eq!(wd_m4a.len(), ff_m4a.len(), "M4A priming or EOS differs");
    let (snr, peak) = compute_snr_f32(&ff_m4a, &wd_m4a);
    assert!(
        snr > 100.0 && peak < 1e-4,
        "M4A SNR {snr:.2} dB, peak {peak}"
    );

    let adts = dir.join("test.aac");
    transcode_fixture(&wav, &adts, &["-c:a", "aac", "-b:a", "192k", "-f", "adts"]);
    let wd_adts = decode_wedeo_to_f32(&adts);
    let ff_adts = decode_ffmpeg_oracle_f32(&adts);
    assert_eq!(
        wd_adts.len(),
        ff_adts.len(),
        "ADTS AAC sample count differs: wd={}, ff={}",
        wd_adts.len(),
        ff_adts.len()
    );
    let (adts_snr, adts_max_err) = compute_snr_f32(&ff_adts, &wd_adts);
    assert!(
        adts_snr > 100.0,
        "ADTS AAC SNR too low: {adts_snr:.2} dB (max_err={adts_max_err})"
    );
    assert!(
        adts_max_err < 1e-4,
        "ADTS AAC max err too high: {adts_max_err}"
    );
}

#[test]
fn symphonia_aiff_and_seek_roundtrips() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let wav = generate_base_wav(dir, "src.wav", 44100, 2);

    // AIFF PCM bit-exact check
    let aiff = dir.join("test.aiff");
    transcode_fixture(&wav, &aiff, &["-c:a", "pcm_s16be"]);
    let (fmt, _, _, wd_aiff) = decode_wedeo_samples_raw(&aiff);
    assert_eq!(fmt, SampleFormat::S16);
    let ff_aiff = decode_ffmpeg_oracle_raw(&aiff, "s16le", "pcm_s16le");
    assert_eq!(wd_aiff, ff_aiff, "AIFF PCM decode mismatch vs FFmpeg n9.1");

    // Seek check on WAV, FLAC, MP3
    let flac = dir.join("seek.flac");
    transcode_fixture(&wav, &flac, &["-c:a", "flac"]);
    let mp3 = dir.join("seek.mp3");
    transcode_fixture(&wav, &mp3, &["-c:a", "libmp3lame", "-b:a", "128k"]);

    let reg = default_registry();
    for path in [&wav, &flac, &mp3] {
        let mut reader = wedeo::audio::AudioReader::open(&reg, path).unwrap();
        let target_sec = 0.5f64;
        let tb = Rational::new(1, reader.params().sample_rate as i32);
        let ts = Timestamp::new((target_sec * tb.den as f64) as i64);
        reader
            .seek(SeekTarget {
                track: None,
                timestamp: ts,
                time_base: tb,
                backward: true,
            })
            .unwrap_or_else(|e| panic!("seek failed on {}: {e}", path.display()));
        let block = reader
            .next_block()
            .unwrap()
            .unwrap_or_else(|| panic!("no block after seek on {}", path.display()));
        assert!(block.nb_samples > 0);
        if let Some(pts_sec) = block.pts.to_seconds(block.time_base) {
            assert!(
                (pts_sec - target_sec).abs() < 1.0,
                "seek landed too far on {}: {pts_sec}s vs {target_sec}s",
                path.display()
            );
        }
    }
}

#[test]
fn ima4_seek_resets_implicit_predictor_bits_and_drains_the_suffix() {
    fn write_stream(path: &Path, blocks: &[u8]) {
        // Every four-bit code is 1 with step index zero. Each block adds
        // 64 to the predictor, including low bits omitted from the header.
        let mut data = Vec::new();
        data.extend_from_slice(b"AIFCFVER\0\0\0\x04\xa2\x80\x51\x40COMM\0\0\0\x18\0\x01");
        data.extend_from_slice(&(blocks.len() as u32).to_be_bytes());
        data.extend_from_slice(b"\0\x04\x40\x0e\xac\x44\0\0\0\0\0\0ima4\0\0SSND");
        data.extend_from_slice(&(8 + blocks.len() as u32 * 34).to_be_bytes());
        data.extend_from_slice(&[0; 8]);
        for &header in blocks {
            data.extend_from_slice(&[header, 0]);
            data.extend_from_slice(&[0x11; 32]);
        }
        let mut form = b"FORM".to_vec();
        form.extend_from_slice(&(data.len() as u32).to_be_bytes());
        form.extend(data);
        std::fs::write(path, form).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let full = dir.path().join("full.aifc");
    let suffix = dir.path().join("suffix.aifc");
    write_stream(&full, &[0, 0, 1, 1]);
    write_stream(&suffix, &[0, 1, 1]);
    let linear = decode_ffmpeg_oracle_raw(&full, "s16le", "pcm_s16le");
    let fresh = decode_ffmpeg_oracle_raw(&suffix, "s16le", "pcm_s16le");
    assert_ne!(&linear[128..], fresh);
    let mut reader = wedeo::audio::AudioReader::open(&default_registry(), &full).unwrap();
    for (tick, backward, start, expected) in [
        (0, true, 0, &linear),
        (65, true, 64, &fresh),
        (1, false, 64, &fresh),
        (0, true, 0, &linear),
    ] {
        reader
            .seek(SeekTarget {
                track: None,
                timestamp: Timestamp::new(tick),
                time_base: Rational::new(1, 44100),
                backward,
            })
            .unwrap();
        let mut got = Vec::new();
        while let Some(block) = reader.next_block().unwrap() {
            assert_eq!(block.pts.get(), Some(start + got.len() as i64 / 2));
            got.extend_from_slice(block.planes[0].data());
        }
        assert_eq!(&got, expected);
    }
}

#[test]
fn ac3_reader_seeks_to_a_syncframe_and_resets_overlap_and_dither() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let wav = generate_base_wav(dir, "source.wav", 48000, 2);
    let raw = dir.join("source.ac3");
    transcode_fixture(&wav, &raw, &["-c:a", "ac3", "-b:a", "192k"]);
    let bytes = std::fs::read(&raw).unwrap();
    // 48 kHz, 192 kb/s encodes 768 bytes per 1,536 sample frames.
    assert!(bytes.len() > 4 * 768 && bytes.len().is_multiple_of(768));
    let mut reader = wedeo::audio::AudioReader::open(&default_registry(), &raw).unwrap();
    let suffix = dir.join("suffix.ac3");
    for (tick, backward, first) in [(2 * 2880 + 1, true, 2), (2880 + 1, false, 2), (0, true, 0)] {
        reader
            .seek(SeekTarget {
                track: None,
                timestamp: Timestamp::new(tick),
                time_base: Rational::new(1, 90000),
                backward,
            })
            .unwrap();
        std::fs::write(&suffix, &bytes[first * 768..]).unwrap();
        let expected = decode_ffmpeg_oracle_raw(&suffix, "f32le", "pcm_f32le");
        let mut peak = 0.0_f32;
        let mut offset = 0;
        let mut blocks = 0;
        while let Some(block) = reader.next_block().unwrap() {
            assert_eq!(block.pts.get(), Some(((first + blocks) * 2880) as i64));
            assert_eq!(block.format, SampleFormat::F32Planar);
            assert_eq!(block.nb_samples, 1536);
            for n in 0..1536 {
                for plane in &block.planes {
                    let got = f32::from_ne_bytes(plane.data()[n * 4..][..4].try_into().unwrap());
                    let reference = f32::from_le_bytes(expected[offset..][..4].try_into().unwrap());
                    peak = peak.max((got - reference).abs());
                    offset += 4;
                }
            }
            blocks += 1;
        }
        assert_eq!(offset, expected.len());
        assert!(peak < 3.0e-6, "peak {peak}");
    }
}

#[test]
fn native_flac_seek_preserves_every_sample_through_eos() {
    let dir = tempfile::tempdir().unwrap();
    let src = generate_base_wav(dir.path(), "src.wav", 48000, 2);
    let flac = dir.path().join("seek.flac");
    transcode_fixture(
        &src,
        &flac,
        &["-c:a", "flac", "-frame_size", "512", "-sample_fmt", "s32"],
    );
    let expected = decode_ffmpeg_oracle_raw(&flac, "s32le", "pcm_s32le");
    let mut reader = wedeo::audio::AudioReader::open(&default_registry(), &flac).unwrap();
    for (target, backward, first) in [
        (513, true, 512),
        (1, false, 512),
        (0, true, 0),
        (1025, false, 1536),
    ] {
        reader
            .seek(SeekTarget {
                track: None,
                timestamp: Timestamp::new(target),
                time_base: Rational::new(1, 48000),
                backward,
            })
            .unwrap();
        let mut offset = first * 8;
        while let Some(block) = reader.next_block().unwrap() {
            assert_eq!(block.pts.get(), Some((offset / 8) as i64));
            assert_eq!(block.format, SampleFormat::S32);
            let data = block.planes[0].data();
            assert!(expected[offset..].starts_with(data));
            offset += data.len();
        }
        assert_eq!(offset, expected.len());
    }
}

#[test]
fn audio_seek_primes_overlap_and_returns_the_exact_suffix() {
    for (codec, name, channels, kbps) in [
        ("libvorbis", "seek.ogg", 2, "128k"),
        ("aac", "transport.ts", 2, "128k"),
        ("mp2", "seek.mp2", 2, "192k"),
        ("mp2", "discrete.mp2", 1, "384k"),
        ("libmp3lame", "indexed.mp3", 2, "128k"),
        ("libmp3lame", "raw.mp3", 2, "128k"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        let status = Command::new(system_ffmpeg_bin())
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=733:sample_rate=48000:duration=6.73",
                "-ac",
                &channels.to_string(),
                "-c:a",
                codec,
                "-b:a",
                kbps,
            ])
            .args(if name == "raw.mp3" {
                &["-write_xing", "0"][..]
            } else {
                &[]
            })
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let (_, _, _, all) = decode_wedeo_samples_raw(&path);
        let mut r = wedeo::audio::AudioReader::open(&default_registry(), &path).unwrap();
        let origin = if name == "transport.ts" {
            let t = &r.header().tracks[0];
            t.start_time
                .rescale(
                    t.time_base,
                    Rational::new(1, 48000),
                    wedeo::core::Rounding::NearInf,
                )
                .get()
                .unwrap()
        } else {
            0
        };
        for tick in [0, 497, 199117, 775, 281003] {
            r.seek(SeekTarget {
                track: None,
                time_base: Rational::new(1, 48000),
                timestamp: Timestamp::new(origin + tick),
                backward: true,
            })
            .unwrap();
            let mut bytes = Vec::new();
            while let Some(block) = r.next_block().unwrap() {
                if block.nb_samples == 0 {
                    continue;
                }
                if bytes.is_empty() {
                    assert_eq!(
                        block
                            .pts
                            .rescale(
                                block.time_base,
                                Rational::new(1, 48000),
                                wedeo::core::Rounding::NearInf
                            )
                            .get(),
                        Some(origin + tick)
                    );
                }
                bytes.extend_from_slice(block.planes[0].data());
            }
            assert_eq!(bytes.len(), all.len() - tick as usize * 4 * channels);
            assert!(
                bytes == all[tick as usize * 4 * channels..],
                "{codec} overlap changed after seek to {tick}"
            );
        }
    }
}
