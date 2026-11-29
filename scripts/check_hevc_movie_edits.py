#!/usr/bin/env python3
"""Check actual decoded HEVC movie pictures and FFV1 export clocks across MP4 edits."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from check_program_stream import clocks, run

CASES = ("AMP_B_Samsung_6", "BUMPING_A_ericsson_1", "TILES_A_Cisco_2", "AMVP_A_MTK_4", "CAINIT_A_SHARP_4", "DBLK_A_MAIN10_VIXS_3",
         "INITQP_B_Sony_1", "MERGE_A_TI_3", "WPP_A_ericsson_MAIN10_2")


def plane_hash(decoder, movie):
    args = [decoder, "-v", "error", "-threads", "1", "-i", movie, "-map", "0:v:0",
            "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
        with process.stdout as planes:
            digest = hashlib.file_digest(planes, "sha256").hexdigest()
        assert process.wait(timeout=120) == 0
    return digest


def main():
    parser = argparse.ArgumentParser()
    for name in ("wedeo", "ffmpeg", "ffprobe", "ffv1-decoder", "generator", "fixtures", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in CASES:
            path = args.fixtures / (name + ".bit")
            movie = Path(tmp) / "source.mp4"
            export = Path(tmp) / "output.mkv"
            run(args.generator, "-loglevel", "error", "-y", "-r", "25", "-f", "hevc",
                "-i", path, "-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart", movie)
            expected_pts = clocks(args.ffprobe, movie)
            expected_sha = plane_hash(args.ffmpeg, movie)
            blob = movie.read_bytes()
            for source, wire in [(movie, None), ("pipe:0", blob)]:
                report = json.loads(run(args.wedeo, "inspect", "--verify", "--picture-hash",
                                        "--json", source, data=wire))
                track, = report["decoded_tracks"]
                assert report["verified"] and track["video_pictures"] == len(expected_pts), name
                assert track["picture_sha256"] == expected_sha, (name, source)
            run(args.wedeo, "ffmpeg", "-y", "-copyts", "-i", movie, "-map", "0:v:0",
                "-c:v", "ffv1", export)
            exported_pts = clocks(args.ffv1_decoder.with_name("ffprobe"), export)
            assert expected_pts == exported_pts, (name, expected_pts, exported_pts)
            assert plane_hash(args.ffv1_decoder, export) == expected_sha, name
            rows.append(dict(input=name, source_sha256=hashlib.sha256(blob).hexdigest(),
                             pts=expected_pts, pictures=len(expected_pts), sha256=expected_sha,
                             file_and_pipe=True, exported_ffv1_pixels_and_pts=True))
            print(name, len(expected_pts), flush=True)
    args.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(args.wedeo.read_bytes()).hexdigest(),
                                            cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
