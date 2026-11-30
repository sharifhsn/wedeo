#!/usr/bin/env python3
"""Compare native animated WebP on file/pipe, preserving source precision through format changes."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path


FATE = {"anim.webp": "webp-anim", "anim_rgb_yuv.webp": "webp-chfmt1", "anim_yuv_rgb.webp": "webp-chfmt2"}


def run(cmd, data=None):
    proc = subprocess.run(cmd, input=data, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{cmd}: {proc.stderr.decode(errors='replace')[-450:]}")
    return proc.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frames(probe, path):
    result = json.loads(run([*probe, "-show_entries", "stream=time_base:frame=pts,width,height,pix_fmt", "-of", "json", path]))
    clock = Fraction(result["streams"][0]["time_base"])
    return [(Fraction(f["pts"])*clock, f["width"], f["height"], f["pix_fmt"]) for f in result["frames"]]


def packets(cmd, path, data=None):
    result = json.loads(run([*cmd, "-show_packets", "-show_data_hash", "sha256", "-of", "json", path], data))
    return [(p["pts"], p["dts"], p["duration"], int(p["size"]), int(p["pos"]), p["flags"], p["data_hash"])
            for p in result["packets"]]


def check(args, source, temp):
    wire = source.read_bytes()
    ff = [args.oracle, "-v", "error", "-xerror", "-threads", "1"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]
    wd = [args.wedeo, "ffmpeg"]
    presentation = frames(fp, source)
    index = packets(fp, source)
    assert presentation and len(presentation) == len(index)
    true_pixels = run([*ff, "-reinit_filter", "0", "-i", source, "-map", "0:v", "-fps_mode", "passthrough",
                       "-f", "rawvideo", "pipe:1"])
    row = dict(file=source.name, input_sha256=sha(wire), pictures=len(presentation), native_sha256=sha(true_pixels),
               packet_table_sha256=sha(json.dumps(index).encode()), routes=[], seeks=[])
    subframes = []
    at = 0
    for _, w, h, fmt in presentation:
        assert fmt in ("argb", "yuva420p")
        n = 4*w*h if fmt == "argb" else 2*w*h + 2*((w+1)//2)*((h+1)//2)
        pixels = true_pixels[at:at+n]
        assert len(pixels) == n
        subframes.append((n, zlib.adler32(pixels, 0)))
        at += n
    assert at == len(true_pixels)
    if name := FATE.get(source.name):
        reference = (args.refs / name).read_bytes()
        lines = [line.split(",") for line in reference.decode().splitlines() if line and line[0] != "#"]
        assert [(int(line[-2]), int(line[-1], 16)) for line in lines] == subframes, (source, "reference checksum")
        row.update(published_pictures=len(lines), reference_sha256=sha(reference))
    raw = ["-map", "0:v", "-pix_fmt", "rgba", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    reference = run([*ff, "-i", source, *raw])
    for pipe in (False, True):
        path, data = ("pipe:0", wire) if pipe else (source, None)
        assert packets([args.wedeo, "ffprobe"], path, data) == index, (source, pipe, "packet table")
        j = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", path], data))
        track = j["decoded_tracks"][0]
        assert j["verified"] and track["video_pictures"] == len(presentation) and track["picture_sha256"] == sha(true_pixels)
        # Per-picture native CRCs for a source that changes pixel format:
        # verify each interval using the matching fixed-format raw export.
        for layout in sorted({fr[3] for fr in presentation}):
            data_out = run([*wd, "-i", path, "-map", "0:v", "-pix_fmt", layout, "-fps_mode", "passthrough",
                            "-f", "rawvideo", "pipe:1"], data)
            indices = [i for i, frame in enumerate(presentation) if frame[3] == layout]
            n = subframes[indices[0]][0]
            assert len(data_out) == n*len(presentation)
            assert all(zlib.adler32(data_out[i*n:(i+1)*n], 0) == subframes[i][1] for i in indices)
        assert run([*wd, "-i", path, *raw], data) == reference, (source, pipe, "normalized pixels")
        archive = temp / "native.mkv"
        run([*wd, "-y", "-i", path, "-map", "0:v", "-pix_fmt", "bgra", "-fps_mode", "passthrough",
             "-c:v", "ffv1", archive], data)
        assert run([*ff, "-i", archive, *raw]) == reference, (source, pipe, "archive pixels")
        archive_pts = [fr[0] for fr in frames(fp, archive)]
        assert archive_pts == [fr[0] for fr in presentation], (source, pipe, "presentation times")
        row["routes"].append(dict(stdin=pipe, rgba_sha256=sha(reference), pictures=len(archive_pts),
                                  archive_pts=[str(t) for t in archive_pts]))
    for i in sorted({0, len(index)//2, max(0, len(index)-2)}):
        time = f"{(index[i][0]+index[i][2]//3)/1000:.3f}"
        expected = run([*ff, "-i", source, "-ss", time, "-frames:v", "2", *raw])
        fast = run([*ff, "-ss", time, "-i", source, "-frames:v", "2", *raw])
        result = run([*wd, "-ss", time, "-i", source, "-frames:v", "2", *raw])
        assert result == expected, (source, time, "seek")
        row["seeks"].append(dict(time=time, sha256=sha(expected), bytes=len(expected), ffmpeg_input_seek_matches=fast==expected))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wedeo", "oracle", "refs", "receipt"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for file in args.files:
            rows.append(check(args, file, Path(folder)))
            print(file.name, rows[-1]["pictures"], "pictures", flush=True)
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                      cases=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
