#!/usr/bin/env python3
"""Compare crop, flip and transpose on actual file/pipe input and FFV1 output."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from check_raw_video import frame_bytes


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(command, wire=None):
    return subprocess.run(command, input=wire, capture_output=True, timeout=60)


def raw(fmt, w, h):
    count = 5 * frame_bytes(fmt, w, h)
    if fmt in ("rgb48le", "rgba64le"):
        count = 5 * w * h * (6 if fmt == "rgb48le" else 8)
    if fmt.endswith("le"):
        depth = 10 if "10" in fmt else 12 if "12" in fmt else 16
        shift = 6 if fmt == "p010le" else 0
        return b"".join(((((i * 149 + i//9 * 17) % (1 << depth)) << shift) & 65535).to_bytes(2, "little")
                        for i in range(count//2))
    return bytes((i*59 + i//5*13 + i//11*31) & 255 for i in range(count))


def filters():
    return [
        "crop=8:6:2:2", "crop=w=7:h=5:x=3:y=3:exact=1", "crop=iw/2:ih/2",
        "crop=w=oh+2:h=ih/3:x=y+1:y=2:exact=1",
        "crop=6:4:x=mod(n*3\\,iw-ow+1):y=t*35", "hflip", "vflip", "vflip,vflip",
        "transpose=cclock_flip", "transpose=clock", "transpose=cclock", "transpose=clock_flip",
        "transpose=dir=cclock:passthrough=portrait", "transpose=1:2", "transpose=5",
        "hflip,vflip", "crop=8:6:2:2,transpose=clock,hflip", "vflip,crop=6:4:0:2,hflip",
    ]


def compare(args, folder, fmt, dims, target, vf):
    w, h = dims
    wire = raw(fmt, w, h)
    file = folder / "input.raw"
    file.write_bytes(wire)
    inp = ["-f", "rawvideo", "-video_size", f"{w}x{h}", "-pixel_format", fmt, "-framerate", "24000/1001", "-i"]
    opts = ["-vf", vf, "-pix_fmt", target, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    oracle = run([args.oracle, "-v", "error", "-threads", "1", *inp, file, *opts])
    assert not oracle.returncode and oracle.stdout, (fmt, dims, vf, oracle.stderr)
    row = dict(source_format=fmt, target=target, size=dims, source=sha(wire), expression=vf,
               reference=sha(oracle.stdout), bytes=len(oracle.stdout), routes=[])
    for pipe in (False, True):
        got = run([args.wedeo, "ffmpeg", *inp, "pipe:0" if pipe else file, *opts], wire if pipe else None)
        exact = got.returncode == 0 and got.stdout == oracle.stdout
        row["routes"].append(dict(stdin=pipe, exact=exact, sha256=sha(got.stdout), status=got.returncode,
                                  error=got.stderr.decode(errors="replace")[-240:] if not exact else ""))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "receipt"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for fmt in ("rgba", "rgb24", "bgra", "rgb48le", "rgba64le", "gray", "gray10le",
                    "yuv420p", "yuva420p", "yuv420p10le", "yuv444p12le", "gbrp", "gbrap16le",
                    "yuv422p", "yuv422p10le", "nv12", "p010le", "yuyv422", "uyvy422", "nv21", "abgr", "argb", "bgr24", "yuv444p16le", "yuva422p10le"):
            for dims in ((14, 10), (11, 15)):
                for vf in filters():
                    cases.append(compare(args, folder, fmt, dims, fmt, vf))
            print(fmt, sum(not all(x["exact"] for x in c["routes"]) for c in cases if c["source_format"] == fmt),
                  "differences", flush=True)
        for target in ("rgba", "yuv420p", "yuv444p12le"):
            for fmt in ("yuv422p10le", "yuv420p", "rgba"):
                for vf in ("transpose=clock", "crop=8:6:2:2,scale=13:9", "hflip,scale=9:13,vflip"):
                    cases.append(compare(args, folder, fmt, (13, 15), target, vf))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            cases=cases), indent=2) + "\n")
    assert all(x["exact"] for c in cases for x in c["routes"])


if __name__ == "__main__":
    main()
