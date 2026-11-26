"""Compare complete S16 channel mixes and float quantization with a pinned FFmpeg."""
import argparse
import random
import struct
import subprocess
import tempfile
from pathlib import Path


def run(*cmd, data=None):
    return subprocess.run(cmd, check=True, input=data, stdout=subprocess.PIPE).stdout


def compare(wedeo, oracle, source, output, channels):
    run(wedeo, "transcode", "-y", "-i", source, "--no-video", "--audio", "pcm_s16le",
        "--channels", str(channels), "-o", output)
    expected = run(oracle, "-v", "error", "-i", source, "-ac", str(channels), "-f", "s16le", "-")
    actual = run(oracle, "-v", "error", "-i", output, "-f", "s16le", "-")
    assert expected and actual == expected, f"{source.stem} to {channels} channels differs"
    return len(actual) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True)
    parser.add_argument("--oracle", default="target/ffmpeg-oracle/ffmpeg")
    args = parser.parse_args()
    rng = random.Random(1205)
    layouts = [(1, "mono"), (2, "stereo"), (3, "3.0"), (4, "quad"), (5, "5.0"),
               (6, "5.1"), (6, "5.1(side)"), (7, "6.1"), (8, "7.1")]
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        output = directory / "out.wav"
        total = 0
        for channels, layout in layouts:
            source = directory / f"{layout}.wav"
            samples = [rng.randint(-32768, 32767) for _ in range(channels * 10001)]
            run("ffmpeg", "-v", "error", "-f", "s16le", "-ar", "48000", "-ch_layout", layout,
                "-i", "pipe:0", "-c:a", "pcm_s16le", source, data=struct.pack(f"<{len(samples)}h", *samples))
            for target in (1, 2, 6, 8):
                total += compare(args.wedeo, args.oracle, source, output, target)

        # All midpoint ties across the signed S16 range, at exactly representable F32 values.
        source = directory / "ties.wav"
        ties = [(v + 0.5) / 32768 for v in range(-32768, 32768)]
        run("ffmpeg", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "1",
            "-i", "pipe:0", "-c:a", "pcm_f32le", source, data=struct.pack("<65536f", *ties))
        assert compare(args.wedeo, args.oracle, source, output, 1) == len(ties)
        print(f"36 integer mixes, {total:,} output values and {len(ties):,} F32 midpoint ties matched FFmpeg")


if __name__ == "__main__":
    main()
