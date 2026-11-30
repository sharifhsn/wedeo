#!/usr/bin/env python3
"""Verify HEIF physical tracks, group metadata, visible pixels and packet copying."""
import argparse
import json
import tempfile
from pathlib import Path
from check_heif_stills import inspect, packets, pixels, run, sha

GROUP_FIELDS = ("stream_group=index,id,nb_streams,type:stream_group_components:stream_group_disposition:"
                "stream_group_tags:stream_group_side_data:stream_group_stream=index,id:"
                "stream_group_stream_disposition:stream_group_stream_side_data_list")


def report(engine, options, path, data=None):
    return json.loads(run([*engine, *options, "-of", "json", path], data).stdout)


def compare(args, file, folder):
    ff = [args.oracle, "-v", "error", "-threads", "1"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]
    wd = [args.wedeo, "ffmpeg"]
    wp = [args.wedeo, "ffprobe"]
    wire = file.read_bytes()
    index = inspect(fp, file)
    group_options = ["-show_entries", GROUP_FIELDS]
    reference = report(fp, group_options, file)
    track_hashes = [sha(pixels(ff, file, t["pix_fmt"], i)) for i, t in enumerate(index["streams"])]
    result = dict(file=file.name, source=sha(wire), tracks=len(track_hashes), groups=reference, routes=[])
    for pipe in (False, True):
        path, data = ("pipe:0", wire) if pipe else (file, None)
        probe = inspect(wp, path, data)
        metadata = report(wp, group_options, path, data)
        proof = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", path], data).stdout)
        route = dict(stdin=pipe, metadata=metadata == reference, packet_match=packets(probe) == packets(index),
                     checked_tracks=[t["video_pictures"] for t in proof["decoded_tracks"]], physical=[], formats=[], selectors=[])
        for i, st in enumerate(index["streams"]):
            actual = pixels(wd, path, st["pix_fmt"], i, data)
            route["physical"].append(dict(index=i, reference=track_hashes[i], actual=sha(actual), exact=sha(actual) == track_hashes[i]))
        for i, _ in enumerate(reference["stream_groups"]):
            opts = ["-select_streams", f"g:{i}", "-show_entries", "stream=index,id"]
            route["selectors"].append(report(wp, opts, path, data) == report(fp, opts, file))
        for fmt in ("yuva420p", "yuva422p", "yuva444p", "rgba", "bgra", "argb", "abgr", "gbrap",
                    "rgba64le", "rgb24", "yuv444p10le"):
            expected = pixels(ff, file, fmt)
            actual = pixels(wd, path, fmt, data=data)
            samples = dict(format=fmt, bytes=len(actual), expected=sha(expected), actual=sha(actual), exact=actual == expected)
            if fmt in ("rgba", "rgba64le", "rgb24"):
                opts = ["frame-rgb24"] if fmt == "rgb24" else ["frame-image", "--to", "rgba8" if fmt == "rgba" else fmt]
                samples["helper"] = run([args.wedeo, *opts, path], data).stdout == expected
            if fmt == "rgba":
                samples["partial_alpha"] = sum(0 < v < 255 for v in expected[3::4])
            route["formats"].append(samples)
        archive = folder / "presented.mkv"
        run([*wd, "-y", "-i", path, "-c:v", "ffv1", "-pix_fmt", "yuva444p",
             "-fps_mode", "passthrough", archive], data)
        reference_image = pixels(ff, file, "yuva444p")
        route["archive"] = pixels(ff, archive, "yuva444p", 0) == reference_image
        archive_index = inspect(fp, archive)
        route["archive_pictures"] = len(archive_index["packets"])
        dest = folder / "copied.mkv"
        run([*wd, "-y", "-i", path, "-map", "0:g:0", "-c", "copy", dest], data)
        options = ["-show_packets", "-show_data_hash", "sha256", "-show_entries", "packet=stream_index,data_hash"]
        copied = report(fp, options, dest)["packets"]
        original = report(fp, ["-select_streams", "g:0", *options], file)["packets"]
        route["copied_group"] = sorted(p["data_hash"] for p in copied) == sorted(p["data_hash"] for p in original)
        result["routes"].append(route)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("oracle", "wedeo", "receipt", "invalid"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    cases, negative = [], []
    with tempfile.TemporaryDirectory() as temp:
        for f in args.files:
            case = compare(args, f, Path(temp))
            cases.append(case)
            print(f.name, case["tracks"], "tracks", flush=True)
    for f in sorted(args.invalid.glob("*.avif")):
        for pipe in (False, True):
            q = run([args.wedeo, "ffmpeg", "-i", "pipe:0" if pipe else f, "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"],
                    f.read_bytes() if pipe else None, check=False)
            negative.append(dict(file=f.name, stdin=pipe, source=sha(f.read_bytes()),
                                 refused=q.returncode != 0 and not q.stdout, error=q.stderr.decode(errors="replace")[-180:]))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()),
                                            cases=cases, negative=negative), indent=2) + "\n")
    assert negative and all(r["refused"] for r in negative)
    for case in cases:
        for r in case["routes"]:
            assert r["metadata"] and r["packet_match"] and r["copied_group"] and all(r["selectors"]), case["file"]
            assert r["archive"] and r["archive_pictures"] == 1, case["file"]
            assert r["checked_tracks"] == [1] * case["tracks"] and all(t["exact"] for t in r["physical"])
            assert all(t["exact"] and t.get("helper", True) for t in r["formats"]), case["file"]


if __name__ == "__main__":
    main()
