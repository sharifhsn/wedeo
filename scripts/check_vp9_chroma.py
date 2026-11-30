#!/usr/bin/env python3
"""Check VP9 chroma and partial transform blocks through file, pipe, archive and seek workflows."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def run(command, data=None):
    result = subprocess.run(command, input=data, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{command}: {result.stderr.decode(errors='replace')[-500:]}")
    return result.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def presentation(ffmpeg, path):
    output = json.loads(run([ffmpeg.with_name("ffprobe"), "-v", "error", "-show_entries",
                            "stream=time_base,width,height,pix_fmt:frame=pts", "-of", "json", path]))
    stream = output["streams"][0]
    base = Fraction(stream["time_base"])
    return stream, [f["pts"] * base for f in output["frames"]]


def compare(args, profile, suffix, chroma, bits, folder):
    reference = f"vp9p{profile}-{suffix}" if profile else f"vp9-{suffix}"
    ref = (args.refs / reference).read_bytes()
    source = args.samples / f"vp9{profile}-2-{suffix}.webm"
    wire = source.read_bytes()
    stream, pts = presentation(args.oracle, source)
    depth = "" if bits == 8 else f"{bits}le"
    fmt = f"yuv{chroma}p{depth}"
    assert stream["pix_fmt"] == fmt
    raw = ["-map", "0:v", "-pix_fmt", fmt, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    stock = [args.oracle, "-v", "error", "-threads", "1"]
    native = [args.wedeo, "ffmpeg"]
    pixels = run([*stock, "-i", source, *raw])
    rows = [line.split(",") for line in ref.decode().splitlines() if line and line[0] != "#"]
    assert len(rows) == len(pts) and rows
    at = 0
    for row in rows:
        size = int(row[-2])
        buf = pixels[at:at + size]
        assert len(buf) == size and hashlib.md5(buf).hexdigest() == row[-1].strip(), source
        at += size
    assert at == len(pixels)
    archive_fmt = "yuv444p" + depth
    convert = ["-map", "0:v", "-vf", "scale=96:64", "-pix_fmt", archive_fmt, "-fps_mode", "passthrough"]
    archive_pixels = run([*stock, "-i", source, *convert, "-f", "rawvideo", "pipe:1"])
    routes = []
    for pipe in (False, True):
        path, data = ("pipe:0", wire) if pipe else (source, None)
        assert run([*native, "-i", path, *raw], data) == pixels, (source, pipe, "pixels")
        proof = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", path], data))
        track = proof["decoded_tracks"][0]
        assert proof["verified"] and track["video_pictures"] == len(pts) and track["picture_sha256"] == sha(pixels)
        out = folder / "output.mkv"
        run([*native, "-y", "-i", path, *convert, "-c:v", "ffv1", out], data)
        decoded = run([args.archive_oracle, "-v", "error", "-threads", "1", "-i", out, "-map", "0:v",
                       "-pix_fmt", archive_fmt, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"])
        actual_stream, actual_pts = presentation(args.archive_oracle, out)
        assert (actual_stream["width"], actual_stream["height"], actual_stream["pix_fmt"]) == (96, 64, archive_fmt)
        assert actual_pts == pts, (source, actual_pts, pts)
        assert decoded == archive_pixels, (source, pipe, "converted pixels")
        routes.append(dict(stdin=pipe, decoded_count=len(pts), pixels_sha256=sha(pixels),
                           archive_pixels_sha256=sha(decoded), archive_pts=[str(v) for v in actual_pts]))
    seeks = []
    for index in (1, len(pts) // 2, len(pts) - 2):
        window = ["-ss", f"{float(pts[index]):.6f}", "-i", source, "-frames:v", "2", *raw]
        expected = run([*stock, *window])
        assert expected and run([*native, *window]) == expected, (source, index, "seek")
        seeks.append(dict(pts=str(pts[index]), sha256=sha(expected)))
    return dict(source=source.name, source_sha256=sha(wire), ref_sha256=sha(ref), pictures=len(pts),
                format=fmt, routes=routes, seeks=seeks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("wedeo", "oracle", "archive-oracle", "samples", "refs", "receipt"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        for bits in (8, 10, 12):
            for chroma in ("422", "440", "444"):
                profile = 1 if bits == 8 else 3
                suffix = ("04-yuv" if bits == 8 else f"20-{bits}bit-yuv") + chroma
                cases.append(compare(args, profile, suffix, chroma, bits, Path(temp)))
                print(cases[-1]["format"], cases[-1]["pictures"], flush=True)
        for suffix in ("03-size-210x198", "03-size-210x202", "15-segkey_adpq"):
            cases.append(compare(args, 0, suffix, "420", 8, Path(temp)))
            print(suffix, cases[-1]["pictures"], flush=True)
    receipt = dict(binary_sha256=sha(args.wedeo.read_bytes()), oracle_sha256=sha(args.oracle.read_bytes()),
                   archive_oracle_sha256=sha(args.archive_oracle.read_bytes()), cases=cases)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
