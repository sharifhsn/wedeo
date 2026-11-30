#!/usr/bin/env python3
"""Qualify rav1e precision, GOP and quality controls through file and stdin."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(command, data=None, check=True):
    p = subprocess.run(command, input=data, capture_output=True, timeout=120)
    if check and p.returncode:
        raise RuntimeError(f"{command}: {p.stderr.decode(errors='replace')[-350:]}")
    return p


def samples(layout, depth, width, height, count):
    peak = (1 << depth) - 1
    cw = (width + 1) // 2 if layout in ("yuv420p", "yuv422p") else width
    ch = (height + 1) // 2 if layout == "yuv420p" else height
    planes = [(width, height)] if layout == "gray" else [(width, height), (cw, ch), (cw, ch)]
    return b"".join(((x * 5 + y * 9 + i * 21 + p * 79 + x*y % 23) % (peak + 1)).to_bytes(2, "little")
                    for i in range(count) for p, (pw, ph) in enumerate(planes) for y in range(ph) for x in range(pw))


def measure(args, movie, src, fmt, depth):
    info = json.loads(run([args.oracle.with_name("ffprobe"), "-v", "error", "-show_packets", "-show_frames",
                           "-show_streams", "-of", "json", movie]).stdout)
    frames = [f for f in info["packets_and_frames"] if f["type"] == "frame"]
    packets = [p for p in info["packets_and_frames"] if p["type"] == "packet"]
    st = info["streams"][0]
    tb = Fraction(st["time_base"])
    pts = [f["pts"] for f in frames]
    expected = [math.floor(Fraction(i * 1001, 24000) / tb + Fraction(1, 2)) for i in range(13)]
    opts = ["-i", movie, "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", fmt, "-f", "rawvideo", "pipe:1"]
    reference = run([args.oracle, "-v", "error", "-threads", "1", "-c:v", "libdav1d", *opts]).stdout
    native = run([args.wedeo, "ffmpeg", *opts]).stdout
    a, b = memoryview(src).cast("H"), memoryview(reference).cast("H")
    assert len(a) == len(b)
    mse = sum((x-y)**2 for x, y in zip(a, b)) / len(a)
    low_mask = (1 << (depth - 8)) - 1
    return dict(format=st["pix_fmt"], geometry=[st["width"], st["height"]], pictures=len(frames),
                bytes=sum(int(p["size"]) for p in packets), clock=pts, clock_exact=pts == expected,
                native_exact=native == reference, pixels=sha(reference),
                psnr=10 * math.log10(((1 << depth) - 1)**2 / mse) if mse else 120,
                lowbits=sum(bool(v & low_mask) for v in b), source_lowbits=sum(bool(v & low_mask) for v in a),
                keyframes=[i for i, p in enumerate(packets) if "K" in p["flags"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wedeo", "oracle", "receipt"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    cases, negative = [], []
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        path = folder / "source.raw"
        for depth in (10, 12):
            for layout in ("gray", "yuv420p", "yuv422p", "yuv444p"):
                fmt = f"{layout}{depth}le"
                src = samples(layout, depth, 97, 65, 13)
                path.write_bytes(src)
                opts = ["-f", "rawvideo", "-video_size", "97x65", "-pixel_format", fmt, "-framerate", "24000/1001"]
                for pipe in (False, True):
                    dest = folder / ("movie.mkv" if pipe else "movie.ivf")
                    for qp in (24, 154):
                        run([args.wedeo, "ffmpeg", "-y", *opts, "-i", "pipe:0" if pipe else path,
                             "-c:v", "librav1e", "-qp", str(qp), "-g", "6", "-fps_mode", "passthrough", dest],
                            src if pipe else None)
                        result = measure(args, dest, src, fmt, depth)
                        cases.append(dict(fmt=fmt, stdin=pipe, container=dest.suffix[1:], qp=qp, source=sha(src), **result))
                print(fmt, flush=True)
        for key, value in [("qp", "0"), ("qp", "256"), ("speed", "11"), ("g", "-2"), ("crf", "20")]:
            r = run([args.wedeo, "ffmpeg", "-y", *opts, "-i", path, "-c:v", "librav1e",
                     "-" + key, value, folder / "invalid.ivf"], check=False)
            negative.append(dict(key=key, value=value, refused=r.returncode != 0))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            cases=cases, negative=negative), indent=2) + "\n")
    assert all(r["refused"] for r in negative)
    for r in cases:
        assert r["clock_exact"] and r["native_exact"] and r["pictures"] == 13 and r["format"] == r["fmt"]
        assert r["geometry"] == [97, 65] and r["keyframes"] == [0, 6, 12]
        assert r["lowbits"] > 1000 and r["source_lowbits"] > 1000 and r["psnr"] >= 30
    for high, low in zip(cases[::2], cases[1::2]):
        assert high["bytes"] > low["bytes"] and high["psnr"] > low["psnr"]


if __name__ == "__main__":
    main()
