#!/usr/bin/env python3
"""Verify real reconstructed frames at changing native sizes before fixed-size transcoding."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--wedeo", required=True, type=Path)
parser.add_argument("--receipt", required=True, type=Path)
parser.add_argument("--oracle", required=True, type=Path)
parser.add_argument("files", nargs="+", type=Path)
args = parser.parse_args()
ff = args.oracle
rows = []
def sha(data):
    return hashlib.sha256(data).hexdigest()

for file in args.files:
    wire = file.read_bytes()
    video = json.loads(subprocess.check_output([ff.with_name("ffprobe"), "-v", "error", "-show_entries",
            "frame=width,height,pts,pix_fmt,key_frame", "-of", "json", file]))["frames"]
    total = hashlib.sha256()
    changes = 0
    with subprocess.Popen([ff, "-v", "error", "-threads", "1", "-i", file, "-noautoscale",
            "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE) as stock:
        for i,frame in enumerate(video):
            w,h = frame["width"],frame["height"]
            fmt = frame["pix_fmt"]
            assert fmt in ("yuv420p","yuv422p","yuv440p","yuv444p")
            cw = (w+1)//2 if fmt in ("yuv420p","yuv422p") else w
            ch = (h+1)//2 if fmt in ("yuv420p","yuv440p") else h
            n = w*h + 2*cw*ch
            pixels = stock.stdout.read(n)
            assert len(pixels) == n
            total.update(pixels)
            frame["sha256"] = sha(pixels)
            frame["bytes"] = n
            if i and (video[i-1]["width"], video[i-1]["height"]) != (w,h):
                assert not frame["key_frame"], (file,i)
                changes += 1
        assert stock.stdout.read(1) == b"" and stock.wait() == 0
    assert changes >= 2
    routes = []
    for pipe in (False,True):
        cmd = [args.wedeo, "inspect", "--verify", "--picture-hash", "--json", "pipe:0" if pipe else file]
        result = subprocess.run(cmd,input=wire if pipe else None,capture_output=True,timeout=90)
        report = json.loads(result.stdout) if result.returncode == 0 else {}
        track = next(iter(report.get("decoded_tracks", [])), {})
        routes.append(dict(stdin=pipe, code=result.returncode, proof=track,
            exact=report.get("verified") is True and track.get("video_pictures")==len(video)
                  and track.get("picture_sha256")==total.hexdigest()))
    rows.append(dict(file=file.name,input_sha256=sha(wire),pictures=video,inter_size_changes=changes,
        raw_sha256=total.hexdigest(),routes=routes))
    print(file.name,len(video),changes,[r["exact"] for r in routes],flush=True)
args.receipt.write_text(json.dumps(dict(binary_sha256=sha(args.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows),indent=2)+"\n")
raise SystemExit(not all(r["exact"] for x in rows for r in x["routes"]))
