"""Compare complete PCM conversions and channel mixes with a pinned FFmpeg."""
import argparse
import os
import random
import struct
import subprocess
import tempfile
import wave
from pathlib import Path


def run(*cmd, data=None, env=None):
    result = subprocess.run(cmd, input=data, capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(f"{cmd}: {result.stderr.decode(errors='replace')}")
    return result.stdout


WIDTH = {"u8": 1, "s16le": 2, "s24le": 3, "s32le": 4, "f32le": 4, "f64le": 8}


def compare(wedeo, oracle, source, output, channels, fmt="s16le"):
    run(wedeo, "transcode", "-y", "-i", source, "--no-video", "--audio", "pcm_" + fmt,
        "--channels", str(channels), "-o", output)
    expected = run(oracle, "-v", "error", "-i", source, "-ac", str(channels), "-f", fmt, "-")
    actual = run(oracle, "-v", "error", "-i", output, "-f", fmt, "-")
    assert expected and actual == expected, f"{source.stem} to {fmt}, {channels} channels differs"
    return len(actual) // WIDTH[fmt]


def check_packed_float(wedeo, oracle, directory):
    # Cover the complete S16 domain, odd scalar tails, ties-to-even and
    # out-of-range finite PCM in the native mixer conversion path.
    samples = list(range(-32768, 32768))
    source, output = directory / "cast.wav", directory / "cast-out.wav"
    with wave.open(str(source), "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        w.writeframes(struct.pack("<65536h", *samples))
    compare(wedeo, oracle, source, output, 1, "f32le")
    values = [-2.0, -1.0000152587890625, -1.0, -0.0, 0.0, 0.5/32768,
              1.5/32768, 2.5/32768, 32766.5/32768, 32767.5/32768, 1.0, 1.5]
    for n in (1, 15, 16, 17, 31, 32, 33, 733):
        raw = struct.pack(f"<{n}f", *(values[i % len(values)] for i in range(n)))
        run("ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "1",
            "-i", "pipe:0", "-c:a", "pcm_f32le", source, data=raw)
        compare(wedeo, oracle, source, output, 1)
    print("Packed S16/F32 conversion, all integer values, clipping and SIMD tails matched FFmpeg.")


def check_short_streams(wedeo, oracle, directory):
    src = directory / "short.wav"
    dst = directory / "short-out.wav"
    lengths = [1, 3, 8, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129, 257, 1023]
    for source_rate, target_rate in [(48000, 16000), (16000, 48000), (22050, 16000), (48000, 44100)]:
        for count in lengths:
            with wave.open(str(src), "wb") as wav:
                wav.setparams((1, 2, source_rate, 0, "NONE", "not compressed"))
                wav.writeframes(b"".join(struct.pack("<h", i * 1213 % 32768 - 16384) for i in range(count)))
            compare_resample(wedeo, oracle, src, dst, target_rate, 1, "s16le")
    print("84 short resamples matched both FFmpeg backends, including EOS")


def compare_resample(wedeo, oracle, src, dst, rate, channels, fmt):
    for scalar in (False, True):
        env = dict(os.environ, WEDEO_SCALAR_RESAMPLE="1" if scalar else "0")
        flags = ["-cpuflags", "0"] if scalar else []
        run(wedeo, "transcode", "-y", "-i", src, "--no-video", "--audio", "pcm_" + fmt,
            "--channels", str(channels), "--sample-rate", str(rate), "-o", dst, env=env)
        expected = run(oracle, "-v", "error", *flags, "-i", src, "-ar", str(rate),
                       "-ac", str(channels), "-f", fmt, "-")
        actual = run(oracle, "-v", "error", "-i", dst, "-f", fmt, "-")
        assert actual == expected, (src.name, rate, channels, fmt, "scalar" if scalar else "native")


def check_fractional_rates(wedeo, oracle, directory, rng):
    dst = directory / "filtered.wav"
    for input_fmt, kind in [("f32le", "f"), ("f64le", "d")]:
        src = directory / f"resample-{kind}.wav"
        signal = [rng.uniform(-0.75, 0.75) for _ in range(20017 * 2)]
        run("ffmpeg", "-v", "error", "-f", input_fmt, "-ar", "48000", "-ac", "2",
            "-i", "pipe:0", "-c:a", "pcm_" + input_fmt, src, data=struct.pack(f"<{len(signal)}{kind}", *signal))
        for rate, channels in [(48001, 2), (32771, 2), (44100, 2), (16000, 1), (96000, 6)]:
            for fmt in ("s16le", "f32le", "f64le"):
                compare_resample(wedeo, oracle, src, dst, rate, channels, fmt)
    print("30 rate/layout/precision combinations matched native and scalar FFmpeg waveforms")


def check_low_bit_rates(wedeo, oracle, directory, rng):
    dst = directory / "filtered-8bit.wav"
    for input_fmt, width in [("u8", 1), ("s16le", 2)]:
        src = directory / f"low-{input_fmt}.wav"
        raw = b"".join(rng.getrandbits(width * 8).to_bytes(width, "little") for _ in range(16006))
        run("ffmpeg", "-v", "error", "-f", input_fmt, "-ar", "48000", "-ac", "2",
            "-i", "pipe:0", "-c:a", "pcm_" + input_fmt, src, data=raw)
        for rate, channels in [(48000, 1), (44100, 2), (16000, 1), (32771, 2), (96000, 6)]:
            for fmt in ("u8", "s16le"):
                compare_resample(wedeo, oracle, src, dst, rate, channels, fmt)
    print("20 low-bit-depth conversions matched native and scalar FFmpeg waveforms")


def check_ima_widths(wedeo, oracle, directory, rng):
    def chunk(tag, payload):
        return tag + struct.pack("<I", len(payload)) + payload + bytes(len(payload) % 2)

    for channels in (1, 2):
        for bits, group_bytes, frames in [(2, 4, 16), (3, 12, 32), (4, 4, 8), (5, 20, 32)]:
            block_bytes = channels * (4 + 7 * group_bytes)
            frames_per_block = 1 + 7 * frames
            # Complete headers and signed codes, with one code group in the last block.
            blocks = []
            for groups in (7, 7, 7, 7, 1):
                header = b"".join(struct.pack("<hBB", rng.randrange(-32768, 32768), rng.randrange(89), 0)
                                  for _ in range(channels))
                blocks.append(header + rng.randbytes(channels * groups * group_bytes))
            count = 4 * frames_per_block + 1 + frames
            fmt = struct.pack("<HHIIHHHH", 17, channels, 32000, 32000 * block_bytes // frames_per_block,
                              block_bytes, bits, 2, frames_per_block)
            riff = b"WAVE" + chunk(b"fmt ", fmt) + chunk(b"fact", struct.pack("<I", count)) + chunk(b"data", b"".join(blocks))
            source = directory / "ima.wav"
            source.write_bytes(chunk(b"RIFF", riff))
            assert compare(wedeo, oracle, source, directory / "decoded.wav", channels, "s32le") == count * channels
            copied = directory / "copied-ima.wav"
            run(wedeo, "ffmpeg", "-y", "-i", source, "-c", "copy", copied)
            pcm = lambda p: run(oracle, "-v", "error", "-xerror", "-i", p, "-f", "s32le", "-")
            assert pcm(source) == pcm(copied)
    print("Eight IMA WAV code-width/channel combinations matched every decoded S32 value through the partial block")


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
        for fmt, width in WIDTH.items():
            if fmt.startswith("f"):
                values = [rng.uniform(-0.995, 0.995) for _ in range(8193)]
                raw = struct.pack("<8193" + ("f" if width == 4 else "d"), *values)
            else:
                raw = b"".join(rng.getrandbits(width * 8).to_bytes(width, "little") for _ in range(8193))
            source = directory / f"{fmt}.wav"
            run("ffmpeg", "-v", "error", "-f", fmt, "-ar", "48000", "-ac", "1",
                "-i", "pipe:0", "-c:a", "pcm_" + fmt, source, data=raw)
            for target in WIDTH:
                assert compare(args.wedeo, args.oracle, source, output, 1, target) == 8193
        check_packed_float(args.wedeo,args.oracle,directory)
        check_short_streams(args.wedeo, args.oracle, directory)
        check_fractional_rates(args.wedeo, args.oracle, directory, rng)
        check_low_bit_rates(args.wedeo, args.oracle, directory, rng)
        check_ima_widths(args.wedeo, args.oracle, directory, rng)
        print(f"36 PCM format conversions, 36 integer mixes, {total:,} output values and {len(ties):,} F32 midpoint ties matched FFmpeg")


if __name__ == "__main__":
    main()
