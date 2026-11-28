"""Compare native Apple Lossless encoding, speaker order and EOS with FFmpeg n9.1."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from check_ac3 import failed_verification, run


def source(path, bits, mask, count, rate=44100):
    channels, width = mask.bit_count(), bits // 8
    rng = random.Random(718)
    raw = bytearray()
    for i in range(count):
        for ch in range(channels):
            tone = .4 * math.sin(2 * math.pi * (73 + 169 * ch) * i / rate)
            value = round((1 << (bits-1)) * tone) + rng.randrange(-9, 10)
            raw.extend(value.to_bytes(width, "little", signed=True))
    guid = bytes.fromhex("0100000000001000800000aa00389b71")
    fmt = struct.pack("<HHIIHHHHI", 65534, channels, rate, rate*channels*width,
                      channels*width, bits, 22, bits, mask) + guid
    data = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def read(path):
        return run(*ff, "-i", path, "-map", "0:a:0", "-f", "s32le", "-")

    def info(path):
        doc = json.loads(run(probe, "-v", "error", "-show_entries",
                             "stream=sample_rate,channels,channel_layout,bits_per_raw_sample,time_base:"
                             "packet=pts,dts,duration,data_hash", "-show_data_hash", "sha256", "-of", "json", path))
        return doc["streams"], [(p.get("pts"), p.get("dts"), p.get("duration"), p["data_hash"])
                                for p in doc.get("packets", [])]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, out, ref, extracted = [root / x for x in ("in.wav", "out", "ref", "read.wav")]
        # A zero-duration terminal Matroska packet survives FFmpeg's MP4 copy,
        # but the output edit ends before its 1,885 samples. Recover the stored
        # packet and all signed 24-bit values, then reopen through ordinary playback.
        source(wav, 24, 4, 96093, 48000)
        master, carrier = root / "master.mp4", root / "carrier.mkv"
        run(*ff, "-i", wav, "-c:a", "alac", master)
        run(*ff, "-i", master, "-c", "copy", carrier)
        run(*ff, "-i", carrier, "-c", "copy", "-movflags", "+faststart", "-f", "mp4", ref)
        expected = read(wav)
        assert len(expected) == 96093 * 4 and read(carrier) == expected
        assert read(ref) == expected[:94208 * 4]
        wire = ref.read_bytes()
        opts = ["-show_packets", "-show_entries", "packet=pts,dts,duration,data_hash",
                "-show_data_hash", "sha256", "-of", "json"]
        for path, data in ((ref, None), ("pipe:0", wire)):
            disabled = ["-ignore_editlist", "1", "-i", path]
            assert run(*wd, *disabled, "-f", "s32le", "-", data=data) == expected
            actual = json.loads(run(args.wedeo, "ffprobe", *opts, *disabled, data=data))["packets"]
            gold = json.loads(run(probe, "-v", "error", *opts, *disabled, data=data))["packets"]
            assert len(actual) == 24 and actual == gold
        run(*wd, "-ignore_editlist", "1", "-i", ref, "-c", "copy", "-f", "mp4", out)
        assert read(out) == expected
        assert [p[3] for p in info(out)[1]] == [p[3] for p in info(carrier)[1]]

        for bits, mask, fmt, level in [
            (16, 4, "mov", 2), (24, 3, "mp4", 2), (32, 3, "mp4", 1),
            (24, 7, "matroska", 1), (16, 0x107, "caf", 0), (16, 0x37, "mp4", 1),
            (24, 0x3f, "matroska", 2), (24, 0x13f, "caf", 2), (16, 0xff, "mp4", 2),
            (32, 0x0b, "mp4", 1), (32, 0x33, "matroska", 2), (16, 0x60f, "caf", 1),
        ]:
            source(wav, bits, mask, 8587)
            opts = ["-i", wav, "-c:a", "alac", "-compression_level", str(level), "-f", fmt]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            expected = read(ref)
            assert read(out) == expected, (bits, mask, fmt, level)
            assert info(out) == info(ref), (bits, mask, fmt, level)
            run(*wd, "-i", "-", "-c:a", "pcm_s32le", extracted, data=out.read_bytes())
            assert read(extracted) == expected
            if mask in (4, 3, 7, 0x107, 0x37, 0x3f, 0x13f, 0xff) and bits <= 24:
                assert read(wav) == expected
            proof = json.loads(run(args.wedeo, "inspect", out, "--json", "--decoded-proof", "--max-packets", "1"))
            assert proof["health"]["is_clean"]
            tracks = proof["decoded_tracks"]
            assert len(tracks) == 1 and tracks[0]["audio_sample_frames"] == 8587
            assert tracks[0]["pcm_sha256"] == hashlib.sha256(expected).hexdigest()

        for n in (1, 2, 6, 7, 4095, 4096, 4097, 8193):
            source(wav, 24, 3, n, 48000)
            original = read(wav)
            for fmt in ("mp4", "matroska", "caf"):
                run(*wd, "-i", wav, "-c:a", "alac", "-f", fmt, out)
                assert read(out) == original, (n, fmt)
                run(*wd, "-i", out, "-c:a", "pcm_s32le", extracted)
                assert read(extracted) == original, (n, fmt, "native")
        source(wav, 16, 3, 0)
        # movenc omits unused classic tracks. A fragmented initialization
        # still declares its empty ALAC track. Both must fail verification.
        for tool in (ff, wd):
            run(*tool, "-i", wav, "-c:a", "alac", "-f", "mp4", out)
            assert info(out) == ([], [])
            empty = failed_verification(args.wedeo, out, "no_output")
            assert empty["tracks"] == [] and empty["decoded_units"] == 0
        for fmt in ("mp4", "matroska", "caf"):
            flags = ["-movflags", "+empty_moov"] if fmt == "mp4" else []
            run(*wd, "-i", wav, "-c:a", "alac", *flags, "-f", fmt, out)
            report = failed_verification(args.wedeo, out, "no_output")
            assert report["decoded_units"] == 0 and len(report["tracks"]) == 1
            if fmt != "caf":
                streams, units = info(out)
                assert len(streams) == 1 and not units
        source(wav, 24, 0x3f, 12387)
        for fmt in ("mp4", "matroska"):
            out.write_bytes(run(*wd, "-i", "-", "-c:a", "alac", "-f", fmt, "-", data=wav.read_bytes()))
            assert read(out) == read(wav), fmt
        # A double-precision mix followed by 24-bit quantization exposes
        # rounding the automatic swresample coefficients at the wrong stage.
        double_wav = root / "double.wav"
        run(*ff, "-i", wav, "-c:a", "pcm_f64le", double_wav)
        for rate in ("44100", "48000"):
            opts = ["-i", double_wav, "-ac", "2", "-ar", rate, "-c:a", "alac", "-f", "mp4"]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            assert read(out) == read(ref), ("double mix", rate)
        # Check the other CAF paths through both readers.
        for codec in ("pcm_s8", "pcm_s16be", "pcm_f32le", "pcm_mulaw", "adpcm_ima_qt"):
            opts = ["-i", wav, "-ac", "2", "-c:a", codec, "-f", "caf"]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            run(*wd, "-i", out, "-c:a", "pcm_s32le", extracted)
            assert read(out) == read(ref) == read(extracted), codec
        failed = subprocess.run([*wd, "-i", wav, "-c:a", "alac", "-f", "caf", "-"], capture_output=True)
        assert failed.returncode and b"seekable" in failed.stderr
    print("Independent ALAC packet/PCM checks, all eight layouts, all three compression levels, "
          "24 short/EOS controls, decoded hashes and native pipe readback passed.")


if __name__ == "__main__":
    main()
