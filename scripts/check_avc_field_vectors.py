#!/usr/bin/env python3
"""Compare installed AVC field vectors and timed MP4 presentations at real CLI boundaries."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


VECTORS = {
    "cabac_mot_fld0_full", "cabac_mot_mbaff0_full", "CAMA1_Sony_C",
    "CAMA1_TOSHIBA_B", "cama1_vtc_c", "cama2_vtc_b", "CAMA3_Sand_E",
    "cama3_vtc_b", "CAMACI3_Sony_C", "CAMANL1_TOSHIBA_B", "CAMANL2_TOSHIBA_B",
    "CAMANL3_Sand_E", "CAMASL3_Sony_B",
}


def run(cmd, data=None):
    result = subprocess.run(cmd, input=data, capture_output=True, timeout=150)
    if result.returncode:
        raise RuntimeError(f"{cmd}: {result.stderr.decode(errors='replace')[-600:]}")
    return result.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def clocks(probe, movie):
    output = json.loads(run([probe, "-v", "error", "-show_entries",
                             "stream=time_base:frame=pts,duration", "-of", "json", movie]))
    base = Fraction(output["streams"][0]["time_base"])
    return [(frame["pts"] * base, frame.get("duration", 0) * base) for frame in output["frames"]]


def verify_outputs(cli, path, options, expected, count, pipe):
    source, data = ("pipe:0", path.read_bytes()) if pipe else (path, None)
    proof = json.loads(run([cli, "inspect", "--verify", "--picture-hash", "--json", source], data))
    video = proof["decoded_tracks"][0]
    assert proof["verified"] and video["video_pictures"] == count, (path, pipe, video, count)
    assert video["picture_sha256"] == sha(expected), (path, pipe, "inspection pixels")
    assert run([cli, "ffmpeg", "-i", source, *options], data) == expected, (path, pipe, "raw pixels")
    return source, data


def lookup_expression(values, start=0):
    """Build a balanced FFmpeg setts expression indexed by packet number."""
    if len(values) == 1:
        return str(values[0])
    middle = len(values) // 2
    left = lookup_expression(values[:middle], start)
    right = lookup_expression(values[middle:], start + middle)
    return f"if(lt(N,{start + middle}),{left},{right})"


def make_timed_movie(probe, generator, stream, movie):
    # Elementary AVC has no container clock. Give each picture two 50 Hz ticks.
    # Separate complementary fields each get one. Reordered pictures retain PTS.
    records = json.loads(run([probe, "-v", "error", "-f", "h264", "-show_packets", "-show_frames",
                              "-show_entries", "frame=pkt_pos:packet=pos", "-of", "json", stream]))
    records = records["packets_and_frames"]
    picture_at = {v["pkt_pos"]: i for i, v in enumerate(v for v in records if v["type"] == "frame")}
    positions = [v["pos"] for v in records if v["type"] == "packet"]
    pts, dts, durations = [], [], []
    clock = 0
    for i, pos in enumerate(positions):
        if pos in picture_at:
            paired = i + 1 < len(positions) and positions[i + 1] not in picture_at
            pts.append(2 * picture_at[pos])
            durations.append(1 if paired else 2)
        else:
            assert i and positions[i - 1] in picture_at and durations[-1] == 1
            pts.append(pts[-1] + 1)
            durations.append(1)
        dts.append(clock)
        clock += durations[-1]
    delay = max(d - p for d, p in zip(dts, pts))
    offsets = [d - delay for d in dts]
    bitstream_filter = (f"setts=pts='{lookup_expression(pts)}':dts='{lookup_expression(offsets)}'"
                        f":duration='{lookup_expression(durations)}'")
    run([generator, "-v", "error", "-y", "-r", "50", "-f", "h264", "-i", stream,
         "-map", "0:v", "-c", "copy", "-video_track_timescale", "12800", "-bsf:v",
         bitstream_filter, "-movflags", "faststart", movie])


def check(args, vector, scratch):
    name = vector["name"]
    stream = args.vectors / Path(vector["input_file"]).name
    options = ["-map", "0:v", "-pix_fmt", vector["output_format"], "-fps_mode", "passthrough",
               "-f", "rawvideo", "pipe:1"]
    ffmpeg = [args.oracle, "-v", "error", "-threads", "1"]
    probe = args.oracle.with_name("ffprobe")
    raw = run([*ffmpeg, "-f", "h264", "-i", stream, *options])
    assert hashlib.md5(raw).hexdigest() == vector["result"], name
    info = json.loads(run([probe, "-v", "error", "-f", "h264", "-count_frames", "-show_entries",
                           "stream=nb_read_frames", "-of", "json", stream]))
    count = int(info["streams"][0]["nb_read_frames"])
    for pipe in (False, True):
        verify_outputs(args.wedeo, stream, options, raw, count, pipe)

    movie = scratch / f"{name}.mp4"
    make_timed_movie(probe, args.generator, stream, movie)
    presented = run([*ffmpeg, "-i", movie, *options])
    reference = clocks(probe, movie)
    assert presented and reference, name
    stock_archive = scratch / "stock.mkv"
    run([*ffmpeg, "-y", "-i", movie, "-map", "0:v", "-c:v", "ffv1",
         "-fps_mode", "passthrough", stock_archive])
    archive_clock = clocks(probe, stock_archive)
    assert len(archive_clock) == len(reference), name
    outputs = []
    for pipe in (False, True):
        source, data = verify_outputs(args.wedeo, movie, options, presented, len(reference), pipe)
        archive = scratch / "archive.mkv"
        run([args.wedeo, "ffmpeg", "-y", "-i", source, "-map", "0:v", "-c:v", "ffv1",
             "-fps_mode", "passthrough", archive], data)
        assert run([*ffmpeg, "-i", archive, *options]) == presented, (name, pipe, "archive pixels")
        actual = clocks(probe, archive)
        assert len(actual) == len(reference), (name, pipe, "archive count")
        errors = [max(abs(x[i] - y[i]) for x, y in zip(actual, archive_clock)) for i in (0, 1)]
        assert errors == [0, 0], (name, pipe, "archive clocks", errors)
        outputs.append(dict(pipe=pipe, presented_pictures=len(reference), archive_sha256=sha(presented),
                            max_pts_error=str(errors[0]), max_duration_error=str(errors[1])))
    return dict(name=name, source_sha256=sha(stream.read_bytes()), published_md5=vector["result"],
                pictures=count, raw_sha256=sha(raw), outputs=outputs)


def main():
    parser = argparse.ArgumentParser()
    for key in ("wedeo", "oracle", "generator", "manifest", "vectors", "receipt"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())["test_vectors"]
    vectors = [v for v in manifest if v["name"] in VECTORS]
    assert {v["name"] for v in vectors} == VECTORS and len(vectors) == len(VECTORS)
    with tempfile.TemporaryDirectory() as folder:
        cases = []
        for vector in vectors:
            cases.append(check(args, vector, Path(folder)))
            print(vector["name"], cases[-1]["outputs"][0], flush=True)
    receipt = dict(binary_sha256=sha(args.wedeo.read_bytes()), oracle_sha256=sha(args.oracle.read_bytes()),
                   generator_sha256=sha(args.generator.read_bytes()), cases=cases)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(len(cases), "published JVT vectors,", sum(r["pictures"] for r in cases), "elementary pictures")


if __name__ == "__main__":
    main()
