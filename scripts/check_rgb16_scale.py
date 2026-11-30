#!/usr/bin/env python3
"""Compare packed 16-bit RGB conversion and resizing to the reference CLI."""
import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path


PACKED = ("rgb48le", "rgba64le")
NEIGHBORS = ("rgb24", "gbrap16le", "yuv420p", "yuv422p10le", "yuv444p12le", "yuv440p10le")


def pixels(fmt, w, h):
    if fmt in PACKED:
        channels = 4 if fmt == "rgba64le" else 3
        samples = ((x*7157 + y*2029 + c*11531 + 301*((x+y+c) % 7 == 0)) & 65535
                   for y in range(h) for x in range(w) for c in range(channels))
        return b"".join(struct.pack("<H", value) for value in samples)
    if fmt == "rgb24":
        return bytes((i*23 + i//5) % 256 for i in range(3*w*h))
    if fmt == "gbrap16le":
        return b"".join(struct.pack("<H", (i*9999+i//7) & 65535) for i in range(4*w*h))
    sub = fmt[3:6]
    depth = 8 if fmt.endswith("p") else 10 if "10le" in fmt else 12
    cw = w if sub in ("444", "440") else (w+1)//2
    ch = (h+1)//2 if sub in ("420", "440") else h
    return b"".join(((17*i+i//3+29) % (1 << depth)).to_bytes((depth+7)//8, "little")
                    for i in range(w*h + 2*cw*ch))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd, wire):
    p = subprocess.run(cmd, input=wire, capture_output=True, timeout=45)
    if p.returncode:
        raise RuntimeError(f"{cmd}: {p.stderr.decode(errors='replace')[-350:]}")
    return p.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wedeo", "ffmpeg", "receipt"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--edges", action="store_true", help="Also test mixed dimension parity and exact rounding")
    args = parser.parse_args()
    stock = [args.ffmpeg, "-v", "error", "-threads", "1"]
    native = [args.wedeo, "ffmpeg"]
    cases = []
    sizes = [(9, 7), (64, 48)]
    if args.edges:
        sizes += [(17, 12), (48, 37)]
    for w, h in sizes:
        for source in PACKED + NEIGHBORS:
            wire = pixels(source, w, h)
            targets = PACKED + NEIGHBORS if source in PACKED else PACKED
            for target in targets:
                transforms = [(w, h, "bilinear"), (96, 64, "bicubic"), (11, 13, "neighbor")]
                if args.edges:
                    transforms += [(w, h, "bilinear+accurate_rnd+bitexact"), (27, 26, "lanczos")]
                for dw, dh, flags in transforms:
                    options = ["-f", "rawvideo", "-pixel_format", source, "-video_size", f"{w}x{h}",
                               "-i", "pipe:0", "-vf", f"scale={dw}:{dh}:flags={flags}", "-pix_fmt", target,
                               "-frames:v", "1", "-f", "rawvideo", "pipe:1"]
                    ref = run([*stock, *options], wire)
                    got = run([*native, *options], wire)
                    cases.append(dict(src=source, dst=target, input_size=[w, h], output_size=[dw, dh],
                                      flags=flags, input_sha256=sha(wire), bytes=len(got),
                                      expected_sha256=sha(ref), output_sha256=sha(got), exact=got == ref))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.ffmpeg.read_bytes()),
                                            cases=cases), indent=2) + "\n")
    passed = sum(case["exact"] for case in cases)
    print(f"{passed}/{len(cases)} complete buffers matched")
    raise SystemExit(passed != len(cases))


if __name__ == "__main__":
    main()
