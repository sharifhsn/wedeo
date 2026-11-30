#!/usr/bin/env python3
"""Compare encoded geometry-filter results including clocks, dimensions, SAR and all samples."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd, wire=None, check=True):
    result = subprocess.run(cmd, input=wire, capture_output=True, timeout=90)
    if check and result.returncode:
        raise RuntimeError(f"{cmd}: {result.stderr.decode(errors='replace')[-350:]}")
    return result


def readback(ff, movie):
    info = json.loads(run([ff.with_name("ffprobe"), "-v", "error", "-show_entries",
                           "stream=codec_name,width,height,time_base,pix_fmt,sample_aspect_ratio:frame=pts,duration",
                           "-of", "json", movie]).stdout)
    data = run([ff, "-v", "error", "-threads", "1", "-i", movie, "-fps_mode", "passthrough",
                "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "pipe:1"]).stdout
    assert info["frames"] and data
    return dict(info=info, samples=sha(data), bytes=len(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "receipt", "source"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    wire = args.source.read_bytes()
    rows, negatives = [], []
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "archive.mkv"
        for vf in ("crop=24:16", "crop=24:32:keep_aspect=1", "crop=36:22:x=t*16:y=n",
                   "crop=24:16:x=if(isnan(x)\\,0\\,x+1):y=2", "hflip", "vflip", "transpose=clock",
                   "transpose=clock,transpose=cclock", "transpose=clock,crop=16:22:keep_aspect=1",
                   "crop=28:16:2:2,scale=32:24,hflip,transpose=clock"):
            opts = ["-vf", vf, "-fps_mode", "passthrough", "-c:v", "ffv1", archive]
            run([args.oracle, "-v", "error", "-threads", "1", "-y", "-i", args.source, *opts])
            reference = readback(args.oracle, archive)
            for pipe in (False, True):
                run([args.wedeo, "ffmpeg", "-y", "-i", "pipe:0" if pipe else args.source, *opts], wire if pipe else None)
                actual = readback(args.oracle, archive)
                rows.append(dict(expression=vf, stdin=pipe, reference=reference, actual=actual, exact=actual == reference))
        for vf in ("crop=200:2", "crop=0:4", "crop=7:-2", "crop=w=iw:h=ih:exact=bad", "crop=missing:2",
                   "crop=ow:ih", "crop=w=iw:typo=3", "crop=4:4:x=unknown", "hflip=1", "vflip=1",
                   "transpose=sideways", "transpose=clock:passthrough=bogus", "transpose=8"):
            for engine in ([args.wedeo, "ffmpeg"], [args.oracle, "-v", "error", "-threads", "1"]):
                result = run([*engine, "-i", args.source, "-vf", vf, "-f", "rawvideo", "pipe:1"], check=False)
                negatives.append(dict(expression=vf, engine=str(engine[0]), refused=result.returncode != 0 and not result.stdout))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            source=sha(wire), cases=rows, negative=negatives), indent=2) + "\n")
    assert all(r["exact"] for r in rows) and all(r["refused"] for r in negatives)


if __name__ == "__main__":
    main()
