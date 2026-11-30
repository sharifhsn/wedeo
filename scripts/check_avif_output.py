#!/usr/bin/env python3
"""Compare Wedeo still AVIF copy and rav1e encoding with an independent FFmpeg."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(command, data=None, check=True):
    result = subprocess.run(command, input=data, capture_output=True, timeout=90)
    if check and result.returncode:
        raise RuntimeError(f"{command}: {result.stderr.decode(errors='replace')[-350:]}")
    return result


def probe(ff, file):
    info = json.loads(run([ff.with_name("ffprobe"), "-v", "error", "-show_packets", "-show_streams",
                           "-show_data_hash", "sha256", "-of", "json", file]).stdout)
    assert len(info["streams"]) == 1 and len(info["packets"]) == 1
    return info["streams"][0], info["packets"][0]


def pixels(engine, path, fmt):
    return run([*engine, "-i", path, "-map", "0:v:0", "-pix_fmt", fmt,
                "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]).stdout


def psnr(original, decoded, fmt):
    assert len(original) == len(decoded) and original
    wide = "10" in fmt or "12" in fmt
    a, b = (memoryview(original).cast("H"), memoryview(decoded).cast("H")) if wide else (original, decoded)
    depth = 12 if "12" in fmt else 10 if wide else 8
    mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    return 10 * math.log10(((1 << depth) - 1) ** 2 / mse) if mse else None


def check_file(args, file, folder):
    ff = args.oracle
    ref = [ff, "-v", "error", "-threads", "1", "-c:v", "libdav1d"]
    stream, _ = probe(ff, file)
    fmt = stream["pix_fmt"]
    original = pixels(ref, file, fmt)
    reference_copy = folder / "reference.avif"
    run([ff, "-v", "error", "-y", "-i", file, "-map", "0:v:0", "-c:v", "copy", reference_copy])
    expected_stream, expected_packet = probe(ff, reference_copy)
    source = file.read_bytes()
    rows = []
    for mode in ("copy", "librav1e"):
        for pipe in (False, True):
            dest = folder / "native.avif"
            path, data = ("pipe:0", source) if pipe else (file, None)
            result = run([args.wedeo, "ffmpeg", "-y", "-i", path, "-map", "0:v:0", "-c:v", mode,
                          "-f", "avif", "pipe:1" if pipe else dest], data)
            if pipe:
                dest.write_bytes(result.stdout)
            desc, packet = probe(ff, dest)
            decoded = pixels(ref, dest, fmt)
            native = pixels([args.wedeo, "ffmpeg"], dest, fmt)
            wire = dest.read_bytes()
            row = dict(file=file.name, source=sha(source), mode=mode, pipe=pipe, format=fmt,
                       output=sha(wire), bytes=len(wire), decoded=sha(decoded), native_exact=native == decoded,
                       reference_pixels=decoded == original, actual_format=desc["pix_fmt"], psnr=psnr(original, decoded, fmt),
                       clock=[packet["pts"], packet["dts"], packet["duration"], desc["time_base"]],
                       copy_bytes=wire == reference_copy.read_bytes(),
                       copy_packet=packet["data_hash"] == expected_packet["data_hash"],
                       copy_config=desc.get("extradata_hash") == expected_stream.get("extradata_hash"))
            if file.name == "still_picture_rgb.obu" and mode == "copy":
                row["published_md5"] = hashlib.md5(wire).hexdigest() == "290ef2eafee354da0c92c5a9d5a9a545"
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "receipt"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--movies", type=Path, nargs="+", required=True)
    p.add_argument("--stills", type=Path, nargs="+", required=True)
    args = p.parse_args()
    rows, negative = [], []
    with tempfile.TemporaryDirectory() as td:
        for file in args.stills:
            rows.extend(check_file(args, file, Path(td)))
            print(file.name, flush=True)
    for movie in args.movies:
        for mode in ("copy", "librav1e"):
            for pipe in (False, True):
                for limit in ([], ["-frames:v", "0"]):
                    r = run([args.wedeo, "ffmpeg", "-i", "pipe:0" if pipe else movie,
                             *limit, "-c:v", mode, "-f", "avif", "pipe:1"],
                            movie.read_bytes() if pipe else None, check=False)
                    negative.append(dict(file=movie.name, mode=mode, limit=limit, stdin=pipe,
                                         refused=r.returncode != 0 and not r.stdout))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            cases=rows, negative=negative), indent=2) + "\n")
    assert all(r["refused"] for r in negative)
    for r in rows:
        assert r["native_exact"] and r["format"] == r["actual_format"] and r["clock"] == [0, 0, 1, "1/1"], r
        if r["mode"] == "copy":
            assert r["reference_pixels"] and r["copy_packet"] and r["copy_config"] and r.get("published_md5", True), r
        else:
            assert r["psnr"] is None or r["psnr"] >= 30, r


if __name__ == "__main__":
    main()
