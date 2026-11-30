#!/usr/bin/env python3
"""Compare variable-cadence Annex B to FFV1 archives through Wedeo and FFmpeg."""
import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd, data=None):
    return subprocess.run(cmd, input=data, capture_output=True, check=True, timeout=90)


def readback(ff, movie, fmt):
    data = json.loads(run([ff.with_name("ffprobe"), "-v", "error", "-show_entries",
                           "stream=time_base:frame=pts,duration", "-of", "json", movie]).stdout)
    raw = run([ff, "-v", "error", "-threads", "1", "-i", movie, "-pix_fmt", fmt,
               "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]).stdout
    return dict(base=data["streams"][0]["time_base"], frames=data["frames"], pixels=sha(raw))


def workflows(range_extensions):
    orderings = list(itertools.permutations(("ntsc", "sixty", "film")))
    for sequence in orderings + [
        ("low-ntsc", "low-sixty", "low-film"), ("ntsc", "low-sixty", "film"),
        ("low-film", "ntsc", "low-sixty"), ("no-timing", "sixty", "film"),
        ("ntsc", "no-timing", "sixty"), ("sixty", "film", "no-timing"),
        ("unused-sps", "low-sixty", "unused-sps"), ("slow", "seven", "ntsc"), ("film", "seven", "slow"),
        ("ntsc", "sixty", "film") * 4, ("film",) * 6 + ("sixty",),
        ("no-timing",) * 7, ("twenty-five",) * 7,
    ]:
        yield sequence, [], "yuv420p10le"
    for key, value in [("probesize", 32), ("probesize", 4000), ("probesize", 8000),
                       ("analyzeduration", 100000), ("analyzeduration", 500000)]:
        yield orderings[0], ["-" + key, str(value)], "yuv420p10le"
    if range_extensions:
        for fmt in ("gray10le", "yuv422p10le", "yuv444p12le"):
            for order in ((0, 1, 2), (2, 1, 0)):
                yield tuple(f"{fmt}-{i}" for i in order), [], fmt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "receipt"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True,
                        help="Directories containing the nine-picture elementary streams")
    parser.add_argument("--range-extensions", action="store_true", help="Include the nine depth/chroma fixtures")
    args = parser.parse_args()
    inputs = {f.stem: f for folder in args.fixtures for f in folder.glob("*.hevc")}
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for sequence, probe, fmt in workflows(args.range_extensions):
            wire = b"".join(inputs[name].read_bytes() for name in sequence)
            source = folder / "input.hevc"
            source.write_bytes(wire)
            output = folder / "archive.mkv"
            opts = ["-map", "0:v", "-pix_fmt", fmt, "-fps_mode", "passthrough",
                    "-c:v", "ffv1", output]
            run([args.oracle, "-v", "error", "-threads", "1", "-y", *probe, "-i", source, *opts])
            expected = readback(args.oracle, output, fmt)
            assert len(expected["frames"]) == 9 * len(sequence)
            routes = []
            for pipe in (False, True):
                run([args.wedeo, "ffmpeg", "-y", *probe, "-i", "pipe:0" if pipe else source, *opts],
                    wire if pipe else None)
                decoded = readback(args.oracle, output, fmt)
                routes.append(dict(stdin=pipe, exact=decoded == expected, decoded=decoded))
            cases.append(dict(order=sequence, layout=fmt, probe=probe, source=sha(wire),
                              reference=expected, native=routes))
            print("/".join(sequence), probe, [r["exact"] for r in routes], flush=True)
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()),
                                             oracle=sha(args.oracle.read_bytes()), cases=cases), indent=2) + "\n")
    return 0 if all(route["exact"] for case in cases for route in case["native"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
