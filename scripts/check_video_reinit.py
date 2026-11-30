#!/usr/bin/env python3
"""Check FFmpeg's VP8/VP9 changing-size presentations and their unmodified packet copies."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def run(cmd, data=None):
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"{cmd}: {p.stderr.decode(errors='replace')[-400:]}")
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packet_table(file):
    data = file.read_bytes()
    assert data[:4] == b"DKIF"
    header = struct.unpack_from("<4sHHII", data, 8)
    at = 32
    packets = []
    while at < len(data):
        size, pts = struct.unpack_from("<IQ", data, at)
        at += 12
        payload = data[at:at + size]
        assert len(payload) == size
        packets.append((pts, sha(payload)))
        at += size
    return header, packets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "refs", "samples", "receipt"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    specs = [
        ("vp9-05-resize", "vp90-2-05-resize.ivf", ["-s", "352x288", "-sws_flags", "bitexact+bilinear"]),
        ("vp8-size-change", "frame_size_change.webm", ["-frames:v", "30", "-sws_flags", "bitexact+bilinear"]),
        ("vp8-sign-bias", "sintel-signbias.ivf", ["-fps_mode", "passthrough"]),
    ]
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        stock_copy, native_copy = [Path(directory) / name for name in ("stock.ivf", "native.ivf")]
        for name, filename, extra in specs:
            source = args.samples / filename
            wire = source.read_bytes()
            reference = (args.refs / name).read_bytes()
            raw = ["-map", "0:v:0", *extra, "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]
            copy = ["-map", "0:v:0", "-c:v", "copy", "-f", "ivf"]
            stock = [args.oracle, "-v", "error", "-threads", "1", "-y", "-i", source]
            pixels = run([*stock, *raw])
            checks = [x.split(",") for x in reference.decode().splitlines() if x and x[0] != "#"]
            at = 0
            for check in checks:
                length = int(check[-2])
                picture = pixels[at:at + length]
                assert len(picture) == length and hashlib.md5(picture).hexdigest() == check[-1].strip(), name
                at += length
            assert at == len(pixels)
            run([*stock, *copy, stock_copy])
            header, packets = packet_table(stock_copy)
            paths = []
            for pipe in (False, True):
                cli = [args.wedeo, "ffmpeg", "-y", "-i", "pipe:0" if pipe else source]
                data = wire if pipe else None
                assert run([*cli, *raw], data) == pixels, (name, pipe, "pixels")
                run([*cli, *copy, native_copy], data)
                assert packet_table(native_copy) == (header, packets), (name, pipe, "copy")
                paths.append(dict(stdin=pipe, pictures=len(checks), pixels_sha256=sha(pixels),
                                  copied_packets=len(packets)))
            rows.append(dict(name=name, source_sha256=sha(wire), reference_sha256=sha(reference),
                             copy_dimensions=header[1:3], packet_table_sha256=sha(json.dumps(packets).encode()),
                             paths=paths))
            print(name, len(checks), "pictures,", len(packets), "copied packets matched FFmpeg", flush=True)
    args.receipt.write_text(json.dumps(dict(binary_sha256=sha(args.wedeo.read_bytes()),
        oracle_sha256=sha(args.oracle.read_bytes()), cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
