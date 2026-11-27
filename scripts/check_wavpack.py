"""Compare WavPack file, pipe and Matroska workflows through both native CLIs."""

import argparse
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def run(*args, data=None):
    process = subprocess.run(args, input=data, capture_output=True, timeout=60)
    if process.returncode:
        raise RuntimeError(f"{args}: {process.stderr.decode(errors='replace')}")
    return process.stdout


def verify_case(wd, ff, directory, fmt, width, layout, channels, rate):
    src, reference = directory / "input.wav", directory / "reference.wv"
    rng = random.Random(125 + channels)
    count = 8193 * channels
    if fmt == "f32le":
        # Include out-of-range and very quiet finite floats which cannot
        # survive a silent F32 -> S32 -> F32 negotiation in Matroska.
        samples = [0.0, -0.0, 2**-50, 1.75, -2.25] + [rng.uniform(-2, 2) for _ in range(count - 5)]
        raw = bytearray(struct.pack(f"<{count}f", *samples))
        struct.pack_into("<5I", raw, 20, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc23456)
    else:
        raw = rng.randbytes(count * width)
    run("ffmpeg", "-v", "error", "-y", "-f", fmt, "-ar", str(rate), "-ch_layout", layout,
        "-i", "pipe:0", "-c:a", f"pcm_{fmt}", src, data=raw)
    run("ffmpeg", "-v", "error", "-y", "-i", src, "-c:a", "wavpack", "-metadata",
        "title=Audio fixture", reference)

    def pcm(path):
        return run(ff, "-v", "error", "-xerror", "-err_detect", "crccheck+explode",
                   "-i", path, "-f", fmt, "-")

    def probe(path, fields, packets=False):
        args = ["-show_data_hash", "sha256"] if packets else []
        return json.loads(run(ff.with_name("ffprobe"), "-v", "error", *args, "-show_entries",
                              fields, "-of", "json", path))

    assert pcm(reference) == raw, (fmt, layout, "reference")
    copied = directory / "copy.wv"
    run(wd, "ffmpeg", "-y", "-i", reference, "-c", "copy", copied)
    assert copied.read_bytes() == reference.read_bytes(), (fmt, layout, "file copy")
    ref_mkv, own_mkv = directory / "ref.mkv", directory / "copy.mkv"
    run(ff, "-v", "error", "-y", "-i", reference, "-c", "copy", ref_mkv)
    run(wd, "ffmpeg", "-y", "-i", reference, "-c", "copy", own_mkv)
    packet_fields = "packet=pts,dts,duration,flags,data_hash"
    assert probe(ref_mkv, packet_fields, True) == probe(own_mkv, packet_fields, True)
    run(wd, "ffmpeg", "-y", "-i", own_mkv, "-c", "copy", copied)
    assert pcm(copied) == raw
    out = directory / "decoded.wav"
    for source in (reference, ref_mkv):
        run(wd, "ffmpeg", "-y", "-i", "pipe:0", "-c:a", f"pcm_{fmt}", out, data=source.read_bytes())
        assert pcm(out) == raw, (fmt, layout, "native pipe decode", source)
    for suffix in (".wv", ".mkv"):
        encoded = directory / ("encoded" + suffix)
        run(wd, "ffmpeg", "-y", "-i", src, "-c:a", "wavpack", encoded)
        assert pcm(encoded) == raw, (fmt, layout, "independent decode", suffix)
        info = probe(encoded, "stream=sample_rate,channels,channel_layout,bits_per_raw_sample")["streams"][0]
        assert (int(info["sample_rate"]), int(info["channels"]), info["channel_layout"],
                int(info["bits_per_raw_sample"])) == (rate, channels, layout, width * 8), info
        run(wd, "ffmpeg", "-y", "-i", encoded, "-c:a", f"pcm_{fmt}", out)
        assert pcm(out) == raw, (fmt, layout, "native decode", suffix)
    if fmt == "f32le":
        run(wd, "ffmpeg", "-y", "-i", "pipe:0", "-c:a", "wavpack", copied, data=own_mkv.read_bytes())
        assert pcm(copied) == raw, (layout, "F32 Matroska re-encode")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        cases = 0
        for fmt, width in [("u8", 1), ("s16le", 2), ("s24le", 3), ("s32le", 4), ("f32le", 4)]:
            for layout, channels, rate in [("mono", 1, 16000), ("stereo", 2, 48001), ("5.1(side)", 6, 48000)]:
                verify_case(args.wedeo, args.oracle, directory, fmt, width, layout, channels, rate)
                cases += 1
        streamed = run(args.wedeo, "ffmpeg", "-i", directory / "reference.wv",
                       "-c", "copy", "-f", "wv", "pipe:1")
        assert streamed[:4] == b"wvpk" and streamed[12:16] == bytes([255]) * 4
        file = directory / "streamed.wv"
        file.write_bytes(streamed)
        native_pcm = lambda path: run(args.oracle, "-v", "error", "-xerror", "-i", path, "-f", "f32le", "-")
        assert native_pcm(file) == native_pcm(directory / "reference.wv")
        # An intact stream and one differing solely in the encoded sample CRC
        # must have different decoded verification outcomes.
        clean = directory / "reference.wv"
        changed = bytearray(clean.read_bytes())
        changed[28] ^= 1
        damaged = directory / "crc.wv"
        damaged.write_bytes(changed)
        for path, expected in [(clean, True), (damaged, False)]:
            audit = json.loads(run(args.wedeo, "inspect", path, "--verify", "--json"))
            assert audit["health"]["is_clean"] is expected, (path, audit)
        invalid = directory / "incomplete.wv"
        first_size = int.from_bytes(changed[4:8], "little") + 8
        invalid.write_bytes(clean.read_bytes()[:first_size - 1])
        failed = subprocess.run([args.wedeo, "inspect", invalid, "--verify", "--json"],
                                capture_output=True, timeout=60)
        assert failed.returncode != 0
        print(f"{cases} WavPack signal/layout combinations passed file, pipe, encode, copy and decode checks; CRC control passed")


if __name__ == "__main__":
    main()
