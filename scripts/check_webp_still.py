#!/usr/bin/env python3
"""Check still WebP decoding, original compressed copy, native VP8L export and RIFF sequences."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import zlib
from pathlib import Path


def run(cmd, data=None):
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"{cmd}: {p.stderr.decode(errors='replace')[-450:]}")
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packet_table(fp, source, data=None):
    doc = json.loads(run([*fp, "-show_packets", "-show_data_hash", "sha256", "-of", "json", source], data))
    return [(x["pts"], x["dts"], x["duration"], int(x["size"]), int(x["pos"]), x["flags"], x["data_hash"])
            for x in doc["packets"]]


def checksums(reference, data):
    lines = [l.split(",") for l in reference.decode().splitlines() if l and not l.startswith("#")]
    at = 0
    for line in lines:
        size = int(line[-2])
        samples = data[at:at + size]
        assert len(samples) == size and zlib.adler32(samples, 0) == int(line[-1], 16)
        at += size
    assert at == len(data)
    return len(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "refs", "samples", "receipt"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    wd = [args.wedeo, "ffmpeg"]
    ff = [args.oracle, "-v", "error", "-threads", "1", "-xerror"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        for file, name, fmt in [
            ("rgb_lossless.webp", "rgb-lossless", "argb"),
            ("rgb_lena_lossless.webp", "rgb-lena-lossless", "argb"),
            ("rgb_lena_lossless.webp", "rgb-lena-lossless-rgb24", "rgb24"),
            ("rgba_lossless.webp", "rgba-lossless", "argb"),
            ("dual_transform.webp", "rgb-lossless-palette-predictor", "argb"),
            ("rgb_q80.webp", "rgb-lossy-q80", "yuv420p"),
            ("rgba_q80.webp", "rgba-lossy-q80", "yuva420p"),
        ]:
            image = args.samples / file
            wire = image.read_bytes()
            reference = (args.refs / ("webp-" + name)).read_bytes()
            raw = ["-map", "0:v:0", "-pix_fmt", fmt, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
            samples = run([*ff, "-f", "webp_pipe", "-i", image, *raw])
            assert checksums(reference, samples) == 1
            index = packet_table([*fp, "-f", "webp_pipe"], image)
            rgba = ["-map", "0:v:0", "-pix_fmt", "rgba", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
            reference_rgba = run([*ff, "-f", "webp_pipe", "-i", image, *rgba])
            routes = []
            for pipe in (False, True):
                src, data = ("pipe:0", wire) if pipe else (image, None)
                assert packet_table([args.wedeo, "ffprobe"], src, data) == index, (file, "packet")
                assert run([*wd, "-i", src, *raw], data) == samples, (name, pipe, "published pixels")
                proof = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", src], data))
                track = proof["decoded_tracks"][0]
                assert proof["verified"] and track["codec"] == "webp" and track["video_pictures"] == 1
                if fmt != "rgb24":
                    assert track["picture_sha256"] == sha(samples)
                for codec in ("copy", "libwebp", "libwebp_anim"):
                    dest = Path(temp) / "image.webp"
                    opts = ["-c:v",codec] if codec == "copy" else ["-c:v",codec,"-lossless","1","-pix_fmt","rgba"]
                    output = run([*wd, "-y", "-i", src, "-map", "0:v:0", *opts, "-f", "webp",
                                  "pipe:1" if pipe else dest], data)
                    if pipe:
                        dest.write_bytes(output)
                    result = dest.read_bytes()
                    if codec == "copy":
                        assert result == wire, (name, pipe, "RIFF bytes")
                    assert run([*ff, "-f", "webp_pipe", "-i", dest, *rgba]) == reference_rgba, (name, codec, pipe)
                    routes.append(dict(stdin=pipe, codec=codec, bytes=len(result), sha256=sha(result)))
            cases.append(dict(file=file, test=name, source_sha256=sha(wire), reference_sha256=sha(reference),
                              decoded_sha256=sha(samples), format=fmt, routes=routes))
            print(name, "passed", flush=True)
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            cases=cases), indent=2) + "\n")


if __name__ == "__main__":
    main()
