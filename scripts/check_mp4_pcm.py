"""Verify MP4 and QuickTime PCM sample descriptions, including full-precision cross-decoder readback."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from check_ac3 import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    def read(path):
        return run(*ff, "-i", path, "-f", "f64le", "pipe:1")

    samples = 2051
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        native = root / "native.wav"
        for rate, layout, channels in [(44100, "mono", 1), (96000, "stereo", 2), (192000, "5.1", 6)]:
            signal = b"".join(struct.pack("<d", 0.71 * math.sin((i + 1) * (c + 1) * 0.1337))
                              for i in range(samples) for c in range(channels))
            mask = {"mono": 4, "stereo": 3, "5.1": 0x3f}[layout]
            wav_fmt = struct.pack("<HHIIHHHHI", 0xfffe, channels, rate, rate * channels * 8,
                                  channels * 8, 64, 22, 64, mask)
            wav_fmt += bytes.fromhex("0300000000001000800000aa00389b71")  # IEEE float subformat
            wave = b"WAVEfmt " + struct.pack("<I", len(wav_fmt)) + wav_fmt + b"data" + struct.pack("<I", len(signal)) + signal
            source = root / "input.wav"
            source.write_bytes(b"RIFF" + struct.pack("<I", len(wave)) + wave)
            for container in ("mp4", "mov"):
                ref, copy = root / f"ref.{container}", root / f"copy.{container}"
                encoded = root / f"encoded.{container}"
                formats = [fmt + order for fmt in ("s16", "s24", "s32", "f32", "f64") for order in ("le", "be")]
                if container == "mov":
                    formats.extend(["s8", "u8"])
                for fmt in formats:
                    codec = f"pcm_{fmt}"
                    run(*ff, "-ch_layout", layout, "-i", source, "-c:a", codec, ref)
                    run(*wd, "-i", ref, "-c:a", "copy", copy)
                    run(*wd, "-i", source, "-c:a", codec, encoded)
                    for path in (ref, copy, encoded):
                        info = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                              "stream=codec_name,codec_tag_string,sample_rate,channels,channel_layout,time_base,duration_ts",
                                              "-of", "json", path))["streams"][0]
                        assert info["codec_name"] == codec and int(info["sample_rate"]) == rate, (codec, rate, info)
                        if container == "mp4":
                            assert info["codec_tag_string"] == ("fpcm" if fmt.startswith("f") else "ipcm"), info
                        assert info["channels"] == channels and info["time_base"] == f"1/{rate}", info
                        assert info["duration_ts"] == samples, info
                        if channels > 1:
                            assert info["channel_layout"] == layout, info
                    oracle = read(ref)
                    assert len(oracle) == samples * channels * 8
                    if fmt.startswith("f64"):
                        assert oracle == signal
                    assert read(copy) == oracle, (container, codec, rate, "remux")
                    assert read(encoded) == oracle, (container, codec, rate, "encode")
                    for path in (ref, copy):
                        run(*wd, "-i", path, "-c:a", "pcm_f64le", native)
                        assert read(native) == oracle, (container, codec, rate, "decode", path.name)
                    print(container, codec, rate, channels, samples, hashlib.sha256(oracle).hexdigest())

        # A delayed initialization may have timing runs without stored chunks.
        # Sample offsets and sizes must come from the following fragments.
        movie = root / "fragments.mp4"
        run(*ff, "-itsoffset", "-0.001", "-i", source, "-c:a", "pcm_s16le",
            "-movflags", "+empty_moov+delay_moov", "-frag_duration", "3000", movie)
        fields = ["-show_packets", "-show_entries", "packet=pts,dts,duration,size,data_hash:stream=start_pts",
                  "-show_data_hash", "sha256", "-of", "json"]
        actual = json.loads(run(args.wedeo, "ffprobe", *fields, movie))
        oracle = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", *fields, movie))
        assert actual["packets"] == oracle["packets"] and all(int(p["size"]) for p in actual["packets"])
        assert actual["streams"][0]["start_pts"] == oracle["streams"][0]["start_pts"]
        broken = bytearray(movie.read_bytes())
        at = broken.index(b"stsz") + 8
        assert struct.unpack_from(">II", broken, at) == (0, 0)
        struct.pack_into(">II", broken, at, channels * 2, 1)
        report = subprocess.run([args.wedeo, "inspect", "--verify", "--json", "pipe:0"],
                                input=broken, capture_output=True, timeout=10)
        assert report.returncode and b"no chunk offsets" in report.stderr


if __name__ == "__main__":
    main()
