#!/usr/bin/env python3
"""Compare padded pixels, border colors, aspect metadata and encoded clocks."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from check_geometry import compare
from check_geometry_movies import readback


def run(cmd, data=None, check=True):
    r = subprocess.run(cmd, input=data, capture_output=True, timeout=60)
    if check and r.returncode:
        raise RuntimeError(f"{cmd}: {r.stderr.decode(errors='replace')[-350:]}")
    return r


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wedeo", "oracle", "receipt", "movie"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    cases, movies, invalid = [], [], []
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for fmt in ("rgba", "rgb24", "bgra", "argb", "abgr", "bgr24", "rgba64le", "rgb48le",
                    "gray", "gray10le", "yuv420p", "yuva420p", "yuv420p10le", "yuv422p10le",
                    "yuva422p10le", "yuv444p12le", "gbrp", "gbrap16le", "nv12", "nv21", "p010le", "yuyv422"):
            vf = ["pad=20:18:2:2", "pad=21:19:-1:-1:color=red@0.5", "pad=24:24:40:40:0x319DCE7D",
                  "pad=w=2*iw:h=2*ih:x=(ow-iw)/2:y=(oh-ih)/2:color=AliceBlue@0x81",
                  "pad=w=oh+2:h=ih+10:x=y+2:y=2:color=gray:eval=frame",
                  "setsar=1,pad=iw+6:ih+6:0:0:white:aspect=16/9", "vflip,pad=20:20:-1:-1:green,hflip",
                  "pad=24:20:4:2:blue,crop=10:8:3:1:exact=1,transpose=clock"]
            for dims in ((14, 10), (11, 15)):
                for expr in vf:
                    cases.append(compare(a, folder, fmt, dims, fmt, expr))
            print(fmt, sum(not r["routes"][0]["exact"] for r in cases if r["source_format"] == fmt),
                  "differences", flush=True)
        encoded = folder / "export.mkv"
        for vf in ("setsar=1/1", "setsar=3/2", "setsar=1001/1000:max=10000", "setsar=ratio=4/3:max=3",
                   "setdar=16/9", "setdar=dar=2.39:max=1000", "setsar=dar", "setsar=0",
                   "setsar=2/1,pad=iw+12:ih+8:x=-1:y=-1:color=orange:aspect=16/9",
                   "setdar=4/3,transpose=clock,crop=16:22,pad=32:48:2:6:color=white@0.25",
                   "pad=2*iw:2*ih:(ow-iw)/2:(oh-ih)/2:goldenrod,scale=36:26,setsar=1/1"):
            opts = ["-vf", vf, "-fps_mode", "passthrough", "-c:v", "ffv1", encoded]
            run([a.oracle, "-v", "error", "-threads", "1", "-y", "-i", a.movie, *opts])
            expected = readback(a.oracle, encoded)
            for pipe in (False, True):
                r = run([a.wedeo, "ffmpeg", "-y", "-i", "pipe:0" if pipe else a.movie, *opts],
                        a.movie.read_bytes() if pipe else None, check=False)
                got = readback(a.oracle, encoded) if not r.returncode else None
                movies.append(dict(expression=vf, stdin=pipe, reference=expected, actual=got, exact=got == expected,
                                   error=r.stderr.decode(errors="replace")[-220:] if r.returncode else ""))
        for vf in ("pad=2:2", "pad=iw:ih:color=badname", "pad=iw:ih:color=red@1.5", "pad=-1:12",
                   "pad=iw+9:ih+8:eval=t", "setsar=-1", "setdar=1/0", "setsar=1:max=0"):
            for engine in ([a.wedeo, "ffmpeg"], [a.oracle, "-v", "error", "-threads", "1"]):
                r = run([*engine, "-i", a.movie, "-vf", vf, "-f", "rawvideo", "pipe:1"], check=False)
                invalid.append(dict(expression=vf, engine=str(engine[0]), refused=r.returncode != 0 and not r.stdout))
    a.receipt.write_text(json.dumps(dict(binary=sha(a.wedeo.read_bytes()), oracle=sha(a.oracle.read_bytes()),
                                         cases=cases, movies=movies, invalid=invalid), indent=2) + "\n")
    assert all(r["exact"] for c in cases for r in c["routes"])
    assert all(r["exact"] for r in movies) and all(r["refused"] for r in invalid)


if __name__ == "__main__":
    main()
