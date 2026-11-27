"""Verify ISO PCM sample descriptions, including full-precision cross-decoder readback."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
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
        ref, copy, native = [root / filename for filename in ("ref.mp4", "copy.mp4", "native.wav")]
        for rate, layout, channels in [(44100, "mono", 1), (96000, "stereo", 2), (192000, "5.1", 6)]:
            signal = b"".join(struct.pack("<d", 0.71 * math.sin((i + 1) * (c + 1) * 0.1337))
                              for i in range(samples) for c in range(channels))
            wav_fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * channels * 8, channels * 8, 64)
            wave = b"WAVEfmt " + struct.pack("<I", len(wav_fmt)) + wav_fmt + b"data" + struct.pack("<I", len(signal)) + signal
            source = root / "input.wav"
            source.write_bytes(b"RIFF" + struct.pack("<I", len(wave)) + wave)
            for fmt in ("s16", "s24", "s32", "f32", "f64"):
                for endian in ("le", "be"):
                    codec = f"pcm_{fmt}{endian}"
                    run(*ff, "-ch_layout", layout, "-i", source, "-c:a", codec, ref)
                    run(*wd, "-i", ref, "-c:a", "copy", copy)
                    for path in (ref, copy):
                        info = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                              "stream=codec_name,codec_tag_string,sample_rate,channels,channel_layout",
                                              "-of", "json", path))["streams"][0]
                        assert info["codec_name"] == codec and int(info["sample_rate"]) == rate, (codec, rate, info)
                        assert info["codec_tag_string"] == ("fpcm" if fmt.startswith("f") else "ipcm"), info
                        assert info["channels"] == channels, info
                        if channels > 1:
                            assert info["channel_layout"] == layout, info
                    oracle = read(ref)
                    assert len(oracle) == samples * channels * 8
                    if fmt == "f64":
                        assert oracle == signal
                    assert read(copy) == oracle, (codec, rate, "MP4 write")
                    for path in (ref, copy):
                        run(*wd, "-i", path, "-c:a", "pcm_f64le", native)
                        assert read(native) == oracle, (codec, rate, "MP4 read", path.name)
                    print(codec, rate, channels, samples, hashlib.sha256(oracle).hexdigest())


if __name__ == "__main__":
    main()
