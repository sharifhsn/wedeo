#!/usr/bin/env python3
"""Compare changing HEVC sequences, including delayed pictures, in fixed-size FFV1 archives."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def run(command, data=None):
    proc = subprocess.run(command, input=data, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{command}: {proc.stderr.decode(errors='replace')[-450:]}")
    return proc.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frames(ffmpeg, movie):
    info = json.loads(run([ffmpeg.with_name("ffprobe"), "-v", "error", "-show_entries",
                           "frame=pts,width,height,pix_fmt:stream=time_base", "-of", "json", movie]))
    base = Fraction(info["streams"][0]["time_base"])
    return [(f["width"], f["height"], f["pix_fmt"], str(base*f["pts"]) if "pts" in f else None)
            for f in info["frames"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "wedeo", "receipt"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("movies", type=Path, nargs="+")
    args = p.parse_args()
    rows = []
    encode = ["-map", "0:v:0", "-vf", "scale=80:56:flags=bilinear", "-pix_fmt", "yuv444p10le",
              "-fps_mode", "passthrough", "-c:v", "ffv1"]
    stock = [args.oracle, "-v", "error", "-threads", "1"]
    read = ["-map", "0:v:0", "-pix_fmt", "yuv444p10le", "-fps_mode", "passthrough",
            "-f", "rawvideo", "pipe:1"]
    with tempfile.TemporaryDirectory() as folder:
        expected, actual = [Path(folder) / name for name in ("stock.mkv", "wedeo.mkv")]
        for movie in args.movies:
            wire = movie.read_bytes()
            source = frames(args.oracle, movie)
            assert len({f[:3] for f in source}) > 1, (movie, "static input")
            run([*stock, "-y", "-i", movie, *encode, expected])
            ref = run([*stock, "-i", expected, *read])
            clocks = frames(args.oracle, expected)
            assert len(clocks) == len(source) and len(ref) == len(clocks)*80*56*6
            paths = []
            for pipe in (False, True):
                path, data = ("pipe:0", wire) if pipe else (movie, None)
                proof = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", path], data))
                track = proof["decoded_tracks"][0]
                assert proof["verified"] and track["video_pictures"] == len(source)
                run([args.wedeo, "ffmpeg", "-y", "-i", path, *encode, actual], data)
                assert run([*stock, "-i", actual, *read]) == ref, (movie, pipe, "pixels")
                assert frames(args.oracle, actual) == clocks, (movie, pipe, "archive metadata")
                paths.append(dict(stdin=pipe, native_sha256=track["picture_sha256"], pictures=len(source)))
            rows.append(dict(file=movie.name, source_sha256=sha(wire), archive_sha256=sha(ref),
                             archive_frames=clocks, paths=paths))
            print(movie.name, len(clocks), "pictures", flush=True)
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()),
        oracle=sha(args.oracle.read_bytes()), cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
