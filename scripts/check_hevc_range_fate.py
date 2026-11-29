#!/usr/bin/env python3
"""Validate FATE range-extension picture checksums, then the native same-MP4 output."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import zlib

from check_hevc_movie_edits import plane_hash
from check_program_stream import clocks, run


def reference_picture_checks(ffmpeg, source, fmt, ref):
    lines = [line.split(",") for line in ref.read_text().splitlines() if line and not line.startswith("#")]
    command = [ffmpeg, "-v", "error", "-threads", "1", "-f", "hevc", "-i", source,
               "-fps_mode", "passthrough", "-threads", "1", "-pix_fmt", fmt, "-f", "rawvideo", "pipe:1"]
    digest = hashlib.sha256()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for index, row in enumerate(lines):
                n = int(row[-2])
                frame = process.stdout.read(n)
                assert len(frame) == n and zlib.adler32(frame, 0) == int(row[-1],16), (source, index)
                digest.update(frame)
            assert lines and not process.stdout.read(1) and process.wait(timeout=10) == 0
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
                process.wait()
    return len(lines),digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for key in ("wedeo","ffmpeg","ffprobe","generator","fixtures","refs","receipts"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--elementary", action="store_true", help="Also check original file and stdin against all FATE picture bytes")
    parser.add_argument("--timeout", type=int, default=180, help="maximum seconds per native verification process")
    parser.add_argument("--only", nargs="+", help="select fixture basenames for a partial replay")
    a = parser.parse_args()
    a.receipts.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((a.fixtures / "manifest.json").read_text())
    assert len(manifest)==9
    if a.only:
        manifest = [item for item in manifest if item["name"] in a.only]
        assert {item["name"] for item in manifest} == set(a.only)
    binary = hashlib.sha256(a.wedeo.read_bytes()).hexdigest()
    oracle = hashlib.sha256(a.ffmpeg.read_bytes()).hexdigest()
    passed = 0
    for entry in manifest:
        src = a.fixtures / entry["name"]
        assert hashlib.sha256(src.read_bytes()).hexdigest() == entry["sha256"]
        ref = a.refs / ("hevc-conformance-"+src.stem)
        receipt = a.receipts / (src.stem+".json")
        ids = dict(binary_sha256=binary,oracle_sha256=oracle,input_sha256=entry["sha256"],
                   published_ref_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            if all(prior.get(k)==v for k,v in ids.items()) and prior["passed"] and (not a.elementary or prior.get("elementary_file_and_pipe")):
                passed += 1
                continue
        row = dict(name=src.name,passed=False,**ids)
        try:
            fmt = ("yuv422p10le" if src.suffix == ".bin" or src.stem.startswith(("ADJUST_","IPCM_A"))
                   else "yuv444p" if src.stem.startswith("QMATRIX") else "yuv444p12le")
            row["published_pictures"],raw_sha = reference_picture_checks(a.ffmpeg,src,fmt,ref)
            if a.elementary:
                for location,wire in ((src,None),("pipe:0",src.read_bytes())):
                    proc=subprocess.run([a.wedeo,"inspect","--verify","--picture-hash","--json",location],
                                        capture_output=True,input=wire,timeout=a.timeout)
                    report=json.loads(proc.stdout or b"{}")
                    track=next(iter(report.get("decoded_tracks",[])),{})
                    assert proc.returncode==0 and report.get("verified") and track.get("video_pictures")==row["published_pictures"] and track.get("picture_sha256")==raw_sha,(src,location,track,proc.stderr.decode()[-200:])
                row["elementary_file_and_pipe"] = True
                row["elementary_sha256"] = raw_sha
            with tempfile.TemporaryDirectory() as tmp:
                movie=Path(tmp)/"video.mp4"
                run(a.generator,"-v","error","-y","-r","25","-f","hevc","-i",src,"-map","0:v:0",
                    "-c:v","copy","-use_editlist","0","-movflags","+faststart",movie)
                row["movie_sha256"]=hashlib.sha256(movie.read_bytes()).hexdigest()
                row["expected_pictures"]=len(clocks(a.ffprobe,movie))
                row["expected_sha256"]=plane_hash(a.ffmpeg,movie)
                start=time.monotonic()
                proc=subprocess.run([a.wedeo,"inspect","--verify","--picture-hash","--json",movie],
                                    capture_output=True,timeout=a.timeout)
                row["native_seconds"]=round(time.monotonic()-start,3)
                proof=json.loads(proc.stdout or b"{}")
                track=next(iter(proof.get("decoded_tracks",[])),{})
                row.update(actual=track,stderr=proc.stderr.decode(errors="replace")[-320:],
                           passed=bool(proc.returncode==0 and proof.get("verified") and
                                       track.get("video_pictures")==row["expected_pictures"] and
                                       track.get("picture_sha256")==row["expected_sha256"]))
        except (AssertionError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            row["error"]=str(e)
        receipt.write_text(json.dumps(row,indent=2)+"\n")
        print(src.name,row["passed"],row.get("native_seconds"),row.get("error",""),flush=True)
        passed+=row["passed"]
    print(passed, "of", len(manifest))
    return passed != len(manifest)


if __name__=="__main__":
    raise SystemExit(main())
