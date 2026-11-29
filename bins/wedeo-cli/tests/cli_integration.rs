#![forbid(unsafe_code)]
//! End-to-end CLI & MCP subprocess integration tests for `wedeo-cli`.

use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use wedeo::{
    AudioStreamParams, Buffer, ChannelLayout, CodecId, ContainerHeader, FileSink, Packet,
    PacketFlags, Rational, SampleFormat, StreamParams, Timestamp, TrackDescriptor, TrackId,
    default_registry,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_path(name: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut p = env::temp_dir();
    p.push(format!("wedeo_cli_int_{}_{}_{}", process::id(), id, name));
    p
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn vp9_red_ivf() -> PathBuf {
    workspace_root().join("tests/wedeo-oracle/data/vp9_red_64x64.ivf")
}

fn ffprobe_bin() -> PathBuf {
    workspace_root().join("target/ffmpeg-oracle/ffprobe")
}

fn wedeo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_wedeo"))
}

fn create_synthetic_wav(path: &Path, sample_rate: u32, samples_per_ch: usize) {
    let reg = default_registry();
    let muxer_factory = reg.find_muxer_by_name("wav").unwrap();
    let sink = FileSink::create(path).unwrap();
    let mut muxer = muxer_factory.create(Box::new(sink)).unwrap();

    let tb = Rational::new(1, sample_rate as i32);
    let ap = AudioStreamParams::new(sample_rate, SampleFormat::S16, ChannelLayout::stereo());
    let mut hdr = ContainerHeader::new("wav");
    hdr.time_base = tb;
    hdr.tracks.push(TrackDescriptor::new(
        TrackId(0),
        CodecId::PcmS16le,
        tb,
        StreamParams::Audio(ap),
    ));
    muxer.write_header(&hdr).unwrap();

    let mut bytes = vec![0u8; samples_per_ch * 2 * 2];
    for i in 0..samples_per_ch {
        let v = ((i as i32 * 257) % 10000) as i16;
        bytes[i * 4..i * 4 + 2].copy_from_slice(&v.to_le_bytes());
        bytes[i * 4 + 2..i * 4 + 4].copy_from_slice(&(-v).to_le_bytes());
    }
    let mut pkt = Packet::new(Buffer::from_slice(&bytes), TrackId(0), tb);
    pkt.pts = Timestamp::new(0);
    pkt.dts = Timestamp::new(0);
    pkt.duration = samples_per_ch as i64;
    pkt.flags = PacketFlags::KEY;
    muxer.write_packet(&pkt).unwrap();
    muxer.finalize().unwrap();
}

#[test]
fn cli_inspect_json_and_verify_vp9_red_ivf() {
    let ivf = vp9_red_ivf();
    assert!(ivf.exists(), "missing test vector {}", ivf.display());

    let out = Command::new(wedeo_bin())
        .args(["inspect", "--json", "--verify", "--level", "nal"])
        .arg(&ivf)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "wedeo inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_str = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout_str.contains("\"format_name\": \"ivf\""),
        "{stdout_str}"
    );
    assert!(stdout_str.contains("\"verified\": true"), "{stdout_str}");
    assert!(stdout_str.contains("\"decoded_units\": 1"), "{stdout_str}");
    assert!(stdout_str.contains("\"is_clean\": true"), "{stdout_str}");
    assert!(stdout_str.contains("\"codec\": \"vp9\""), "{stdout_str}");
}

#[test]
fn cli_transcode_and_ffmpeg_av1_to_mp4_passes_ffprobe() {
    let ivf = vp9_red_ivf();
    let out_transcode = temp_path("cli_transcode_av1.mp4");
    let out_ffmpeg = temp_path("cli_ffmpeg_av1.mp4");

    let res1 = Command::new(wedeo_bin())
        .args(["transcode", "-i"])
        .arg(&ivf)
        .args(["--video", "av1", "-y", "-o"])
        .arg(&out_transcode)
        .output()
        .unwrap();
    assert!(
        res1.status.success(),
        "wedeo transcode failed: {}",
        String::from_utf8_lossy(&res1.stderr)
    );

    let res2 = Command::new(wedeo_bin())
        .args(["ffmpeg", "-i"])
        .arg(&ivf)
        .args(["-c:v", "av1", "-y"])
        .arg(&out_ffmpeg)
        .output()
        .unwrap();
    assert!(
        res2.status.success(),
        "wedeo ffmpeg failed: {}",
        String::from_utf8_lossy(&res2.stderr)
    );

    let ffprobe = ffprobe_bin();
    assert!(
        ffprobe.exists(),
        "expected ffprobe oracle at {}",
        ffprobe.display()
    );
    for mp4 in [&out_transcode, &out_ffmpeg] {
        let probe = Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt",
                "-show_entries",
                "format=format_name",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(mp4)
            .output()
            .unwrap();
        assert!(
            probe.status.success(),
            "ffprobe failed on {}: {}",
            mp4.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
        let txt = String::from_utf8_lossy(&probe.stdout);
        assert!(txt.contains("codec_name=av1"), "ffprobe output:\n{txt}");
        assert!(txt.contains("width=64"), "ffprobe output:\n{txt}");
        assert!(txt.contains("height=64"), "ffprobe output:\n{txt}");
        assert!(
            txt.contains("format_name=mov,mp4"),
            "ffprobe output:\n{txt}"
        );
    }

    let _ = std::fs::remove_file(&out_transcode);
    let _ = std::fs::remove_file(&out_ffmpeg);
}

#[test]
fn cli_explain_json_reports_auto_sws_bridge_without_writing_file() {
    let ivf = vp9_red_ivf();
    let dummy_out = temp_path("explain_never_written.mp4");

    let out = Command::new(wedeo_bin())
        .args(["explain", "--json", "-i"])
        .arg(&ivf)
        .args(["--video", "av1", "--size", "32x32", "-o"])
        .arg(&dummy_out)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "wedeo explain failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!dummy_out.exists());
    let stdout_str = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout_str.contains("\"name\": \"sws_op_list\""),
        "expected sws_op_list in explain output:\n{stdout_str}"
    );
    assert!(
        stdout_str.contains("\"is_lossy\": true"),
        "expected lossy note in explain output:\n{stdout_str}"
    );
}

#[test]
fn cli_mcp_stdio_initialize_tools_list_and_inspect_call() {
    let ivf = vp9_red_ivf();
    let mut child = Command::new(wedeo_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{}}}}"
        )
        .unwrap();
        writeln!(
            stdin,
            "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}}"
        )
        .unwrap();
        writeln!(
            stdin,
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}}"
        )
        .unwrap();
        let escaped = ivf
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        writeln!(
            stdin,
            "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"inspect\",\"arguments\":{{\"input\":\"{escaped}\",\"verify\":true}}}}}}"
        )
        .unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stdout_str = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(lines.len(), 3, "got:\n{stdout_str}");
    assert!(lines[0].contains("\"protocolVersion\""), "{}", lines[0]);
    assert!(lines[1].contains("\"inspect\""), "{}", lines[1]);
    assert!(lines[1].contains("\"explain\""), "{}", lines[1]);
    assert!(lines[1].contains("\"transcode\""), "{}", lines[1]);
    assert!(lines[1].contains("\"cut\""), "{}", lines[1]);
    assert!(lines[1].contains("\"mux\""), "{}", lines[1]);
    assert!(lines[2].contains("\"isError\":false"), "{}", lines[2]);
    assert!(lines[2].contains("vp9"), "{}", lines[2]);
}

#[test]
fn cli_mux_and_ffmpeg_vn_stream_index_remapping() {
    let ivf = vp9_red_ivf();
    let wav = temp_path("cli_audio.wav");
    let muxed = temp_path("cli_muxed.mkv");
    let audio_only = temp_path("cli_audio_only.mkv");

    create_synthetic_wav(&wav, 48_000, 4800);

    let res_mux = Command::new(wedeo_bin())
        .args(["mux", "--video"])
        .arg(&ivf)
        .args(["--audio"])
        .arg(&wav)
        .args(["--tag", "title=CliMux", "-y", "-o"])
        .arg(&muxed)
        .output()
        .unwrap();
    assert!(
        res_mux.status.success(),
        "wedeo mux failed: {}",
        String::from_utf8_lossy(&res_mux.stderr)
    );

    let res_vn = Command::new(wedeo_bin())
        .args(["ffmpeg", "-i"])
        .arg(&muxed)
        .args(["-vn", "-c:a", "copy", "-y"])
        .arg(&audio_only)
        .output()
        .unwrap();
    assert!(
        res_vn.status.success(),
        "wedeo ffmpeg -vn failed: {}",
        String::from_utf8_lossy(&res_vn.stderr)
    );

    let res_ins = Command::new(wedeo_bin())
        .args(["inspect", "--json", "--verify"])
        .arg(&audio_only)
        .output()
        .unwrap();
    assert!(res_ins.status.success());
    let txt = String::from_utf8(res_ins.stdout).unwrap();
    assert!(txt.contains("\"media_type\": \"audio\""), "{txt}");
    assert!(!txt.contains("\"media_type\": \"video\""), "{txt}");
    assert!(txt.contains("\"is_clean\": true"), "{txt}");

    let _ = std::fs::remove_file(&wav);
    let _ = std::fs::remove_file(&muxed);
    let _ = std::fs::remove_file(&audio_only);
}

#[test]
fn cli_multicall_ffmpeg_and_ffprobe_ytdlp_shim() {
    let shim_dir = temp_path("cli_shim_dir");
    let ivf = vp9_red_ivf();
    let wav = temp_path("cli_shim_audio.wav");
    let merged = temp_path("cli_shim_merged.mkv");
    let extracted = temp_path("cli_shim_extracted.wav");

    create_synthetic_wav(&wav, 48_000, 4800);

    let res_inst = Command::new(wedeo_bin())
        .args(["install-shim"])
        .arg(&shim_dir)
        .output()
        .unwrap();
    assert!(
        res_inst.status.success(),
        "install-shim failed: {}",
        String::from_utf8_lossy(&res_inst.stderr)
    );

    let ffmpeg_shim = shim_dir.join("ffmpeg");
    let ffprobe_shim = shim_dir.join("ffprobe");

    // 1. yt-dlp probes `-bsfs` for version + bitstream filter capabilities.
    let bsfs = Command::new(&ffmpeg_shim).arg("-bsfs").output().unwrap();
    assert!(bsfs.status.success());
    let bsfs_out = String::from_utf8(bsfs.stdout).unwrap();
    assert!(bsfs_out.contains("ffmpeg version 9.1-wedeo-"), "{bsfs_out}");
    assert!(bsfs_out.contains("aac_adtstoasc"), "{bsfs_out}");

    // 2. yt-dlp merges video + audio with `file:` URI prefixes and `-map 0:v:0 -map 1:a:0`.
    let merge = Command::new(&ffmpeg_shim)
        .args([
            "-y",
            "-loglevel",
            "repeat+info",
            "-i",
            &format!("file:{}", ivf.display()),
            "-i",
            &format!("file:{}", wav.display()),
            "-c",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-movflags",
            "+faststart",
            &format!("file:{}", merged.display()),
        ])
        .output()
        .unwrap();
    assert!(
        merge.status.success(),
        "shim merge failed: {}",
        String::from_utf8_lossy(&merge.stderr)
    );

    // 3. yt-dlp probes merged file via both JSON and default `[STREAM]` ffprobe output.
    let probe_json = Command::new(&ffprobe_shim)
        .args([
            "-hide_banner",
            "-show_format",
            "-show_streams",
            "-print_format",
            "json",
            &format!("file:{}", merged.display()),
        ])
        .output()
        .unwrap();
    assert!(probe_json.status.success());
    let pj = String::from_utf8(probe_json.stdout).unwrap();
    assert!(pj.contains("\"codec_name\": \"vp9\""), "{pj}");
    assert!(pj.contains("\"codec_name\": \"pcm_s16le\""), "{pj}");

    let probe_ini = Command::new(&ffprobe_shim)
        .args(["-show_streams", &format!("file:{}", merged.display())])
        .output()
        .unwrap();
    assert!(probe_ini.status.success());
    let pi = String::from_utf8(probe_ini.stdout).unwrap();
    assert!(pi.contains("[STREAM]"), "{pi}");
    assert!(pi.contains("codec_type=audio"), "{pi}");

    // 4. yt-dlp extracts audio with `-vn` -> `.wav`.
    let extract = Command::new(&ffmpeg_shim)
        .args([
            "-y",
            "-i",
            &format!("file:{}", merged.display()),
            "-vn",
            &format!("file:{}", extracted.display()),
        ])
        .output()
        .unwrap();
    assert!(
        extract.status.success(),
        "shim extract wav failed: {}",
        String::from_utf8_lossy(&extract.stderr)
    );
    assert!(std::fs::metadata(&extracted).unwrap().len() > 1000);

    let _ = std::fs::remove_dir_all(&shim_dir);
    let _ = std::fs::remove_file(&wav);
    let _ = std::fs::remove_file(&merged);
    let _ = std::fs::remove_file(&extracted);
}

#[test]
fn remux_report_counts_written_packets_across_tracks() {
    let input = workspace_root().join("web/samples/multitrack.mp4");
    let output = temp_path("reported.mkv");
    for json in [false, true] {
        let mut cmd = Command::new(wedeo_bin());
        cmd.args(["transcode", "-i"])
            .arg(&input)
            .args(["--video", "copy", "--audio", "copy", "-y", "-o"])
            .arg(&output);
        if json {
            cmd.arg("--json");
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let probe = Command::new(ffprobe_bin())
            .args([
                "-v",
                "error",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "csv=p=0",
            ])
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            probe.status.success(),
            "{}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let counts = String::from_utf8(probe.stdout).unwrap();
        assert_eq!(counts.lines().count(), 3);
        let written: u64 = counts.lines().map(|n| n.parse::<u64>().unwrap()).sum();
        assert!(written > 0);
        let text = String::from_utf8(result.stdout).unwrap();
        if json {
            assert!(
                text.contains(&format!("\"packets_written\": {written},")),
                "{text}"
            );
            assert!(text.contains("\"packets_processed\""));
        } else {
            assert!(text.contains(&format!("packets={written},")), "{text}");
        }
    }
    std::fs::remove_file(output).unwrap();
}

#[test]
fn inspect_verify_checks_the_flac_footer_before_counting_a_unit() {
    // One FLAC frame containing sixteen constant mono samples of 1234 at
    // 16 kHz. CRC-8 of the frame header is 0x96, CRC-16 of the body is 0x346a.
    let frame = [
        0xff, 0xf8, 0x60, 0x08, 0x00, 0x0f, 0x96, 0x00, 0x04, 0xd2, 0x34, 0x6a,
    ];
    let tb = Rational::new(1, 16000);
    let mut params = AudioStreamParams::new(16000, SampleFormat::S32, ChannelLayout::mono());
    params.bits_per_coded_sample = 16;
    params.extradata = vec![0; 34];
    params.extradata[..4].copy_from_slice(&[0, 16, 0, 16]);
    params.extradata[10..18].copy_from_slice(&((16000_u64 << 44) | (15 << 36) | 16).to_be_bytes());
    let id = TrackId(0);
    let mut hdr = ContainerHeader::new("mp4");
    hdr.tracks.push(TrackDescriptor::new(
        id,
        CodecId::Flac,
        tb,
        StreamParams::Audio(params),
    ));
    let registry = default_registry();
    let factory = registry.find_muxer_by_name("mp4").unwrap();
    for (name, mask) in [("valid", 0), ("bad-footer", 1)] {
        let path = temp_path(&format!("{name}.mp4"));
        let mut data = frame;
        data[11] ^= mask;
        let mut packet = Packet::new(Buffer::from_slice(&data), id, tb);
        packet.pts = Timestamp::new(0);
        packet.dts = packet.pts;
        packet.duration = 16;
        packet.flags = PacketFlags::KEY;
        let mut mux = factory
            .create(Box::new(FileSink::create(&path).unwrap()))
            .unwrap();
        mux.write_header(&hdr).unwrap();
        mux.write_packet(&packet).unwrap();
        mux.finalize().unwrap();
        let output = Command::new(wedeo_bin())
            .args(["inspect", "--verify", "--json"])
            .arg(&path)
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        if mask == 0 {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let json = String::from_utf8(output.stdout).unwrap();
            assert!(json.contains("\"verified_flac_frame_crcs\": 1"), "{json}");
            assert!(
                json.contains("\"decoded_units\": 1") && json.contains("\"is_clean\": true"),
                "{json}"
            );
        } else {
            assert!(!output.status.success());
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("stored 346b, calculated 346a")
            );
        }
    }
}

#[test]
fn decoded_proof_accounts_for_unrendered_subtitle_track() {
    use wedeo::core::{SubtitleFormat, SubtitleStreamParams};
    let reg = default_registry();
    let path = temp_path("subtitle-proof.mkv");
    let mut mux = reg
        .find_muxer_by_name("matroska")
        .unwrap()
        .create(Box::new(FileSink::create(&path).unwrap()))
        .unwrap();
    let tb = Rational::new(1, 1000);
    let id = TrackId(1);
    let mut hdr = ContainerHeader::new("mkv");
    hdr.tracks.push(TrackDescriptor::new(
        id,
        CodecId::SubText,
        tb,
        StreamParams::Subtitle(SubtitleStreamParams {
            format: SubtitleFormat::PlainText,
            canvas_width: 0,
            canvas_height: 0,
            header_script: Vec::new(),
        }),
    ));
    // A known codec without a decoder and a decodable track with no packets
    // must remain distinct from the unsupported subtitle and from decoded audio.
    assert!(reg.find_decoder(CodecId::Msmpeg4v3).is_none());
    hdr.tracks.push(TrackDescriptor::new(
        TrackId(2),
        CodecId::Msmpeg4v3,
        tb,
        StreamParams::Video(wedeo::core::VideoStreamParams::new(
            16,
            16,
            wedeo::core::PixelLayout::YUV420P,
        )),
    ));
    hdr.tracks.push(TrackDescriptor::new(
        TrackId(3),
        CodecId::PcmS16le,
        tb,
        StreamParams::Audio(AudioStreamParams::new(
            48000,
            SampleFormat::S16,
            ChannelLayout::mono(),
        )),
    ));
    mux.write_header(&hdr).unwrap();
    let mut packet = Packet::new(Buffer::from_slice(b"cue"), id, tb);
    packet.pts = Timestamp::new(0);
    packet.dts = packet.pts;
    packet.duration = 2000;
    packet.flags = PacketFlags::KEY;
    mux.write_packet(&packet).unwrap();
    mux.finalize().unwrap();
    let out = Command::new(wedeo_bin())
        .args(["inspect", "--decoded-proof"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8(out.stdout).unwrap();
    assert!(json.contains("\"media_type\": \"subtitle\""));
    assert!(json.contains("\"verified\": false"));
    assert!(json.contains("\"verification_status\": \"unsupported\""));
    for status in ["unsupported_media_type", "no_decoder", "no_output"] {
        assert!(
            json.contains(&format!("\"status\": \"{status}\"")),
            "{json}"
        );
    }
}

#[test]
fn frame_rgb24_file_fed_textures() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/textures");
    let decode = |name: &str, width, height| {
        let out = Command::new(wedeo_bin())
            .arg("frame-rgb24")
            .arg(fixtures.join(name))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let info: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(info["pixel_format"], "rgb24");
        assert_eq!(info["width"], width);
        assert_eq!(info["height"], height);
        assert_eq!(info["stride"], width * 3);
        assert_eq!(out.stdout.len(), width * height * 3);
        out.stdout
    };
    let png = decode("corners.png", 3usize, 2usize);
    // Third pixel is fully transparent blue in the source.
    assert_eq!(
        png,
        [
            255, 0, 0, 0, 255, 0, 0, 0, 255, 16, 32, 48, 64, 80, 96, 112, 128, 144
        ]
    );

    // Stored as 17x9 red-left/blue-right, oriented clockwise by EXIF.
    let jpeg = decode("oriented.jpg", 9, 17);
    for (i, pixel) in jpeg.as_chunks::<3>().0.iter().enumerate() {
        let expected = if i / 9 < 8 { [248, 8, 7] } else { [8, 7, 248] };
        assert_eq!(*pixel, expected, "pixel {i}");
    }

    // Two H.264 pictures invert the stripes. Only the first picture should be emitted.
    let mp4 = decode("stripes.mp4", 18, 10);
    for (i, value) in mp4.into_iter().enumerate() {
        let expected = if i < 18 * 5 * 3 { 0 } else { 255 };
        assert_eq!(value, expected, "byte {i}");
    }

    let truncated = temp_path("incomplete.png");
    std::fs::write(
        &truncated,
        &std::fs::read(fixtures.join("corners.png")).unwrap()[..25],
    )
    .unwrap();
    let out = Command::new(wedeo_bin())
        .arg("frame-rgb24")
        .arg(&truncated)
        .output()
        .unwrap();
    std::fs::remove_file(truncated).unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
}

#[test]
fn png_export_preserves_straight_alpha_and_verification_drains_one_picture() {
    let path = workspace_root().join("bins/wedeo-cli/tests/textures/corners.png");
    let decode = Command::new(wedeo_bin())
        .arg("frame-rgba8")
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        decode.status.success(),
        "{}",
        String::from_utf8_lossy(&decode.stderr)
    );
    assert_eq!(
        decode.stdout,
        [
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 16, 32, 48, 255, 64, 80, 96, 255, 112,
            128, 144, 255
        ]
    );
    let info: serde_json::Value = serde_json::from_slice(&decode.stderr).unwrap();
    assert_eq!(
        info,
        serde_json::json!({"width":3,"height":2,"stride":12,"pixel_format":"rgba8"})
    );
    let verify = Command::new(wedeo_bin())
        .args(["inspect", "--decoded-proof", "--json"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(verify.status.success());
    let j: serde_json::Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(j["format_name"], "png");
    assert_eq!(j["verified"], true);
    assert_eq!(j["decoded_units"], 1);
    assert_eq!(j["decoded_tracks"][0]["video_pictures"], 1);

    let damaged = temp_path("truncated.png");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.truncate(bytes.len() - 12); // all pixels present, terminal chunk absent
    std::fs::write(&damaged, bytes).unwrap();
    for args in [&["frame-rgba8"][..], &["inspect", "--verify", "--json"][..]] {
        let out = Command::new(wedeo_bin())
            .args(args)
            .arg(&damaged)
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
    }
    std::fs::remove_file(damaged).unwrap();
}

#[test]
fn rgba_png_preserves_every_alpha_value_and_rejects_partial_rasters() {
    let pixels: Vec<u8> = (0..=255u8).flat_map(|a| [255 - a, a ^ 85, 37, a]).collect();
    let header = b"P7\nWIDTH 16\nHEIGHT 16\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
    let pam = [header.as_slice(), &pixels].concat();
    let pipe = |args: &[&str], data: &[u8]| {
        let mut child = Command::new(wedeo_bin())
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(data).unwrap();
        child.wait_with_output().unwrap()
    };
    for (args, input) in [
        (vec!["frame-png", "pipe:0"], &pam),
        (vec!["frame-png", "--rgba8", "16x16", "-"], &pixels),
    ] {
        let png = pipe(&args, input);
        assert!(
            png.status.success(),
            "{}",
            String::from_utf8_lossy(&png.stderr)
        );
        let back = pipe(&["frame-rgba8", "pipe:0"], &png.stdout);
        assert!(back.status.success());
        assert_eq!(back.stdout, pixels);
    }
    for bad in [&pam[..pam.len() - 1], &[pam.as_slice(), &[1]].concat()] {
        let failed = pipe(&["frame-png", "-"], bad);
        assert!(!failed.status.success() && failed.stdout.is_empty());
    }
}

#[test]
fn inspect_verify_rejects_an_empty_audio_presentation() {
    let wav = temp_path("empty.wav");
    create_synthetic_wav(&wav, 16000, 0);
    let out = Command::new(wedeo_bin())
        .args(["inspect", "--verify", "--json"])
        .arg(&wav)
        .output()
        .unwrap();
    std::fs::remove_file(wav).unwrap();
    assert!(!out.status.success());
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["verification_status"], "no_output");
    assert_eq!(j["verified"], false);
    assert_eq!(j["decoded_units"], 0);
}

#[test]
fn ogg_flac_reader_seeks_to_the_requested_stereo_sample() {
    let wav = temp_path("seek-source.wav");
    let oga = temp_path("seek-output.oga");
    let rate = 16000;
    let frames = rate as usize * 12 + 37;
    create_synthetic_wav(&wav, rate, frames);
    let encode = Command::new(wedeo_bin())
        .args(["ffmpeg", "-i"])
        .arg(&wav)
        .arg(&oga)
        .output()
        .unwrap();
    assert!(
        encode.status.success(),
        "{}",
        String::from_utf8_lossy(&encode.stderr)
    );
    let chain = temp_path("seek-chain.oga");
    let second = temp_path("seek-second.oga");
    let result = Command::new(wedeo_bin())
        .args(["ffmpeg", "-i"])
        .arg(&wav)
        .arg(&second)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut output = std::fs::File::create(&chain).unwrap();
    for path in [&oga, &second] {
        std::io::copy(&mut std::fs::File::open(path).unwrap(), &mut output).unwrap();
    }
    drop(output);
    let count = frames as i64;
    for (path, positions) in [
        (&oga, vec![0, rate as i64 * 8 + 31, 1025, count - 1]),
        (
            &chain,
            vec![
                count + 31,
                count - 1,
                count,
                count + 8193,
                1025,
                2 * count - 1,
            ],
        ),
    ] {
        let mut reader = wedeo::audio::AudioReader::open(&default_registry(), path).unwrap();
        for pos in positions {
            reader
                .seek(wedeo::SeekTarget {
                    track: Some(TrackId(0)),
                    timestamp: Timestamp::new(pos),
                    time_base: Rational::new(1, rate as i32),
                    backward: true,
                })
                .unwrap();
            let block = reader.next_block().unwrap().unwrap();
            assert_eq!(block.pts, Timestamp::new(pos));
            assert_eq!(block.format, SampleFormat::S32);
            let value = (((pos % count) * 257) % 10000) as i32 * 65536;
            let pcm = block.planes[0].data();
            assert_eq!(i32::from_ne_bytes(pcm[..4].try_into().unwrap()), value);
            assert_eq!(i32::from_ne_bytes(pcm[4..8].try_into().unwrap()), -value);
        }
        assert!(reader.next_block().unwrap().is_none());
    }
    std::fs::remove_file(chain).unwrap();
    std::fs::remove_file(second).unwrap();
    std::fs::remove_file(oga).unwrap();
    std::fs::remove_file(wav).unwrap();
}
