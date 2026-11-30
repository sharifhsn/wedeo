#!/usr/bin/env python3
"""Compare HEIF coded items, presented images, and exports through Wedeo and FFmpeg."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(command, data=None, check=True):
    result = subprocess.run(command, input=data, capture_output=True, timeout=75)
    if check and result.returncode:
        raise RuntimeError(f"{command}: {result.stderr.decode(errors='replace')[-350:]}")
    return result


def pixels(engine, path, fmt, stream=None, data=None):
    mapping = ["-map", f"0:{stream}"] if stream is not None else []
    return run([*engine, "-i", path, *mapping, "-pix_fmt", fmt, "-fps_mode", "passthrough",
                "-f", "rawvideo", "pipe:1"], data).stdout


def inspect(engine, path, data=None):
    return json.loads(run([*engine, "-show_streams", "-show_packets", "-show_data_hash",
                           "sha256", "-of", "json", path], data).stdout)


def packets(info):
    keys = ("stream_index", "pts", "dts", "duration", "pos", "size", "flags", "data_hash")
    return [[p.get(k) for k in keys] for p in info["packets"]]


def check_file(args, file, folder):
    reference = [args.oracle, "-v", "error", "-threads", "1"]
    probe = [args.oracle.with_name("ffprobe"), "-v", "error"]
    native = [args.wedeo, "ffmpeg"]
    wire = file.read_bytes()
    info = inspect(probe, file)
    index = packets(info)
    assert index and info["streams"]
    record = dict(file=file.name, source=sha(wire), tracks=len(info["streams"]), packets=index, routes=[])
    stream_fields = ("width", "height", "pix_fmt", "time_base", "avg_frame_rate", "codec_name", "id", "codec_tag_string")
    for pipe in (False, True):
        path, data = ("pipe:0", wire) if pipe else (file, None)
        reported = inspect([args.wedeo, "ffprobe"], path, data)
        proof = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", path], data).stdout)
        assert len(reported["streams"]) == len(info["streams"])
        assert len(proof["decoded_tracks"]) == len(info["streams"])
        assert all(t["video_pictures"] == 1 for t in proof["decoded_tracks"])
        route = dict(stdin=pipe, packet_match=packets(reported) == index, verified=proof["verified"],
                     tracks=[], presentation=[])
        for i, st in enumerate(info["streams"]):
            fmt = st["pix_fmt"]
            original = pixels(reference, file, fmt, i)
            raw = pixels(native, path, fmt, i, data)
            item = dict(format=fmt, info_expected=[st.get(k) for k in stream_fields],
                        info_native=[reported["streams"][i].get(k) for k in stream_fields],
                        picture_bytes=len(original), expected_pixels=sha(original), raw_exact=raw == original,
                        rgb_exact=pixels(native, path, "rgb24", i, data) == pixels(reference, file, "rgb24", i))
            for codec, suffix in (("copy", "mp4"), ("ffv1", "mkv")):
                dest = folder / f"movie.{suffix}"
                run([*native, "-y", "-i", path, "-map", f"0:{i}", "-c:v", codec,
                     "-fps_mode", "passthrough", dest], data)
                movie = inspect(probe, dest)
                original_packets = [p["data_hash"] for p in info["packets"] if p["stream_index"] == i]
                item[codec] = dict(pixels=pixels(reference, dest, fmt, 0) == original,
                                   frames=len(movie["packets"]),
                                   packet_copy=[p["data_hash"] for p in movie["packets"]] == original_packets)
            route["tracks"].append(item)
        for fmt, target in (("rgba", "rgba8"), ("rgba64le", "rgba64le")):
            expected = pixels(reference, file, fmt)
            automatic = pixels(native, path, fmt, data=data)
            helper = run([args.wedeo, "frame-image", "--to", target, path], data).stdout
            route["presentation"].append(dict(format=fmt, expected=sha(expected), auto=sha(automatic),
                                              helper=sha(helper), exact=automatic == helper == expected))
        record["routes"].append(route)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("wedeo", "oracle", "receipt", "invalid"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        for file in args.files:
            cases.append(check_file(args, file, Path(temp)))
            print(file.name, cases[-1]["tracks"], "coded items", flush=True)
    invalid = []
    for file in sorted(args.invalid.iterdir()):
        wire = file.read_bytes()
        for pipe in (False, True):
            result = run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json",
                          "pipe:0" if pipe else file], wire if pipe else None, check=False)
            invalid.append(dict(file=file.name, stdin=pipe, source=sha(wire), refused=result.returncode != 0,
                                error=result.stderr.decode(errors="replace")[-200:]))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            cases=cases, invalid=invalid), indent=2) + "\n")
    assert invalid and all(n["refused"] for n in invalid)
    for case in cases:
        for r in case["routes"]:
            assert r["packet_match"] and r["verified"] and all(p["exact"] for p in r["presentation"]), case["file"]
            for t in r["tracks"]:
                assert t["info_expected"] == t["info_native"] and t["raw_exact"] and t["rgb_exact"], case["file"]
                assert t["copy"]["pixels"] and t["copy"]["packet_copy"] and t["ffv1"]["pixels"], case["file"]


if __name__ == "__main__":
    main()
