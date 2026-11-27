"""Compare file-fed and streamed headerless PCM with the FFmpeg reference."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

FORMATS = (
    "u8 s8 s16le s16be u16le u16be s24le s24be u24le u24be "
    "s32le s32be u32le u32be f32le f32be f64le f64be alaw mulaw vidc"
).split()


def run(cmd, args, data=None):
    result = subprocess.run([*cmd, *args], input=data, capture_output=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f"{args}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd = [args.wedeo.resolve(), "ffmpeg"]
    ff = [args.oracle.resolve(), "-v", "error"]
    frames = 10037
    rng = random.Random(7826)
    ramp = struct.pack("<65536h", *range(-32768, 32768))
    reports = []
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.bin"
        for fmt in FORMATS:
            # A full signed ramp covers every companding decision and both extremes.
            encode = ["-f", "s16le", "-i", "pipe:0", "-f", fmt, "pipe:1"]
            expected = run(ff, encode, ramp)
            assert run(wd, encode, ramp) == expected, (fmt, "encode")
            width = len(expected) // 65536
            # Exercise bits lost by an intermediate signed-16 or float conversion.
            if fmt[0] == "f":
                endian = ">" if fmt.endswith("be") else "<"
                elem = "d" if width == 8 else "f"
                raw = struct.pack(endian + str(frames * 2) + elem,
                                  *(rng.uniform(-1, 1) for _ in range(frames * 2)))
                carrier = "f64le"
            else:
                raw = rng.randbytes(frames * 2 * width)
                carrier = "s32le"
            source.write_bytes(raw)
            input_args = ["-f", fmt, "-ar", "22050", "-ac", "2", "-i"]
            decode = ["-f", carrier, "pipe:1"]
            oracle_pcm = run(ff, [*input_args, source, *decode])
            assert run(wd, [*input_args, source, *decode]) == oracle_pcm, (fmt, "file decode")
            assert run(wd, [*input_args, "pipe:0", *decode], raw) == oracle_pcm, (fmt, "pipe decode")
            copy = [*input_args, "pipe:0", "-c:a", "copy", "-f", fmt, "pipe:1"]
            assert run(wd, copy, raw) == raw == run(ff, copy, raw), (fmt, "coded copy")
            reports.append({"format": fmt, "encoded_sha256": hashlib.sha256(expected).hexdigest(),
                            "decoded_sha256": hashlib.sha256(oracle_pcm).hexdigest()})

        # Exercise the raw-to-WAV and WAV-to-raw paths through separate readers.
        pcm = rng.randbytes(frames * 4)
        source.write_bytes(pcm)
        for inlet, data in [(source, None), ("pipe:0", pcm)]:
            wav = Path(tmp) / "output.wav"
            run(wd, ["-y", "-f", "s16le", "-ar", "22050", "-ac", "2", "-i", inlet, wav], data)
            export = ["-i", wav, "-f", "s16le", "pipe:1"]
            assert run(wd, export) == pcm == run(ff, export)

        # An isolated partial frame can be copied, but produces no decoded unit.
        # Compare process status as well as audio already emitted before the error.
        for size in (1, 5, 16387):
            for options in ([], ["-xerror"], ["-max_error_rate", "0"], ["-max_error_rate", "1"]):
                opts = [*options, "-f", "s16le", "-ac", "2", "-i", "pipe:0", "-f", "s16le", "pipe:1"]
                actual, reference = [subprocess.run([*cmd, *opts], input=pcm[:size], capture_output=True,
                                                    timeout=15) for cmd in (wd, ff)]
                assert (actual.returncode, actual.stdout) == (reference.returncode, reference.stdout), (size, options)

        # The second input has a different format and clock. Only its bytes are selected.
        source.write_bytes(ramp)
        second = Path(tmp) / "other.bin"
        second.write_bytes(rng.randbytes(8123 * 6))
        both = ["-f", "s16le", "-ar", "44100", "-i", source, "-f", "s24be",
                "-ar", "32000", "-ac", "2", "-i", second, "-map", "1:a",
                "-f", "s24be", "pipe:1"]
        assert run(wd, both) == second.read_bytes() == run(ff, both)

        for fmt, rate, channels, layout in [("s16le", 44100, 1, "mono"), ("sln", 8000, 1, "mono"),
                                             ("s32be", 32000, 4, "quad")]:
            extra = ["-sample_rate", str(rate), "-ch_layout", layout] if channels > 1 else []
            opts = ["-f", fmt, *extra, "-show_streams", "-of", "json", source]
            reference, actual = [json.loads(run(cmd, opts))["streams"][0] for cmd in
                                 ([args.oracle.resolve().with_name("ffprobe")], [wd[0], "ffprobe"])]
            for key in ("codec_name", "channels", "sample_rate", "sample_fmt", "channel_layout"):
                assert actual.get(key) == reference[key], (fmt, key, actual, reference)
            assert int(actual["sample_rate"]) == rate and actual["channels"] == channels
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
