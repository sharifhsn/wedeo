#!/usr/bin/env python3
"""Qualify both real CLIs against every published MD5 in the exhaustive FATE VP8_SUITE group."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

def sha(b):
    return hashlib.sha256(b).hexdigest()


def compare(result, frames):
    at = 0
    mismatches = []
    for index, (size, expected) in enumerate(frames):
        got = result.stdout[at:at + size]
        if len(got) != size or hashlib.md5(got).hexdigest() != expected:
            mismatches.append(index)
        at += size
    ok = result.returncode == 0 and not mismatches and at == len(result.stdout)
    return dict(ok=ok, code=result.returncode, bytes=len(result.stdout), sha256=sha(result.stdout),
                wrong_pictures=mismatches, stderr=result.stderr.decode(errors="replace")[-240:] if not ok else "")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wedeo", "oracle", "refs", "samples", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    wd, ff, corpus = args.wedeo, args.oracle, args.samples
    rows = []
    for number in range(1, 18):
        f = corpus / f"vp80-00-comprehensive-{number:03d}.ivf"
        wire = f.read_bytes()
        text = (args.refs / f"vp8-test-vector-{number:03d}").read_bytes()
        frames = [line.split(",") for line in text.decode().splitlines() if line and not line.startswith("#")]
        frames = [(int(fields[-2]), fields[-1].strip()) for fields in frames]
        assert 0 < sum(x[0] for x in frames) < 128 * 1024 * 1024
        row = dict(source=f.name, input_sha256=sha(wire), reference_sha256=sha(text),
                   reference_pictures=len(frames), engines={})
        for name, command, source, data in (("ffmpeg", [ff, "-v", "error", "-threads", "1"], f, None),
                                            ("wedeo_file", [wd, "ffmpeg"], f, None),
                                            ("wedeo_stdin", [wd, "ffmpeg"], "pipe:0", wire)):
            result = subprocess.run([*command, "-i", source, "-map", "0:v", "-pix_fmt", "yuv420p",
                                     "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
                                    input=data, capture_output=True, timeout=90)
            row["engines"][name] = compare(result, frames)
        checks = row["engines"]
        verified = subprocess.run([wd, "inspect", "--verify", "--picture-hash", "--json", f],
                                  capture_output=True, timeout=90)
        row["inspection"] = json.loads(verified.stdout) if verified.returncode == 0 else {}
        track = next(iter(row["inspection"].get("decoded_tracks", [])), {})
        row["passed"] = (all(v["ok"] and v["sha256"] == checks["ffmpeg"]["sha256"] for v in checks.values())
                         and row["inspection"].get("verified") and track.get("video_pictures") == len(frames)
                         and track.get("picture_sha256") == checks["ffmpeg"]["sha256"])
        rows.append(row)
        print(f.name, len(frames), bool(row["passed"]), flush=True)
    args.receipt.write_text(json.dumps(dict(binary_sha256=sha(wd.read_bytes()), oracle_sha256=sha(ff.read_bytes()),
                                       cases=rows), indent=2) + "\n")
    print(sum(bool(r["passed"]) for r in rows), "/", len(rows), "cases")
    return int(not all(r["passed"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
