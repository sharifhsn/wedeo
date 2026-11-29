#!/usr/bin/env python3
"""Compare full-precision range extension movie inputs with the independent HEVC and FFV1 decoders."""
import argparse
import array
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from check_program_stream import clocks, run

FORMATS = ("yuv420p12le", "yuv422p", "yuv422p10le", "yuv422p12le",
           "yuv444p", "yuv444p10le", "yuv444p12le")


def source_planes(fmt, width, height):
    depth = 12 if "12le" in fmt else 10 if "10le" in fmt else 8
    chroma_width = width if "444" in fmt else (width + 1) // 2
    chroma_height = (height + 1) // 2 if "420" in fmt else height
    raw = bytearray()
    for frame in range(13):
        for plane, (w, h) in enumerate(((width, height), (chroma_width, chroma_height),
                                         (chroma_width, chroma_height))):
            samples = [((x + 3 * frame) * (y + 7) + x * 13 + y * 5 + plane * 163)
                       % (1 << depth) for y in range(h) for x in range(w)]
            if depth == 8:
                raw.extend(samples)
            else:
                for s in samples:
                    raw.extend(s.to_bytes(2, "little"))
    return raw


def decode(app, path, fmt):
    return run(app, "-v", "error", "-threads", "1", "-i", path, "-map", "0:v:0",
               "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", fmt, "pipe:1")


def main():
    p = argparse.ArgumentParser()
    for name in ("wedeo", "ffmpeg", "ffprobe", "ffv1-decoder", "generator", "fixtures", "receipt"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in FORMATS:
            w, h = 78, 54 if "420" in fmt else 53
            mp4 = args.fixtures / (fmt + ".mp4")
            mkv = args.fixtures / (fmt + ".mkv")
            run(args.generator, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt,
                "-s", f"{w}x{h}", "-framerate", "25", "-i", "pipe:0", "-c:v", "libx265",
                "-x265-params", "pools=none:frame-threads=1:keyint=8:bframes=3:log-level=error",
                "-output_ts_offset", "0.12", "-movflags", "+faststart", mp4, data=source_planes(fmt,w,h))
            run(args.generator, "-v", "error", "-y", "-copyts", "-i", mp4, "-map", "0:v:0", "-c", "copy", mkv)
            for movie in (mp4, mkv):
                opts = ["-select_streams", "v:0", "-show_entries", "stream=width,height,pix_fmt", "-of", "json", movie]
                ref = json.loads(run(args.ffprobe, "-v", "error", *opts))["streams"][0]
                got = json.loads(run(args.wedeo, "ffprobe", *opts))["streams"][0]
                assert ref == got == dict(width=w,height=h,pix_fmt=fmt), (movie,ref,got)
                pixels = decode(args.ffmpeg, movie, fmt)
                digest = hashlib.sha256(pixels).hexdigest()
                pts = clocks(args.ffprobe, movie)
                assert len(pts) == 13
                low_bits = sum(v & 3 != 0 for v in array.array("H",pixels)) if "le" in fmt else None
                assert low_bits is None or low_bits > 1000
                for path, wire in ((movie, None), ("pipe:0", movie.read_bytes())):
                    proof = json.loads(run(args.wedeo, "inspect", "--verify", "--picture-hash", "--json", path, data=wire))
                    track, = proof["decoded_tracks"]
                    assert proof["verified"] and track["video_pictures"] == len(pts) and track["picture_sha256"] == digest,(movie,path,track)
                dest = Path(tmp) / "archive.mkv"
                run(args.wedeo,"ffmpeg","-y","-copyts","-i",movie,"-map","0:v:0","-c:v","ffv1",dest)
                actual = clocks(args.ffv1_decoder.with_name("ffprobe"), dest)
                assert len(actual)==len(pts) and all(abs(Fraction(a)-Fraction(b))<=Fraction(1,2000) for a,b in zip(actual,pts))
                assert decode(args.ffv1_decoder,dest,fmt)==pixels,(movie,"FFV1")
                rows.append(dict(file=movie.name,source_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),
                                 format=fmt,width=w,height=h,frames=len(pts),pts=pts,sha256=digest,
                                 samples_with_low_bits=low_bits,file_and_pipe=True,archive_exact=True))
                print(movie.name, len(pts), flush=True)
        gray = args.fixtures / "monochrome.mp4"
        run(args.generator, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x64",
            "-i", "pipe:0", "-c:v", "libx265", "-x265-params", "pools=none:frame-threads=1:log-level=error",
            gray, data=bytes(range(256))*16)
        proof=json.loads(run(args.wedeo,"inspect","--verify","--picture-hash","--json",gray))
        ref=decode(args.ffmpeg,gray,"gray")
        assert proof["verified"] and proof["decoded_tracks"][0]["picture_sha256"]==hashlib.sha256(ref).hexdigest()
        # Add an unsupported nonzero layer ID to the hvcC SPS. Keep the
        # previous out-of-scope configuration rejection as an explicit control.
        data=bytearray(gray.read_bytes());at=data.index(b"hvcC")+4
        count=data[at+22];pos=at+23;modified=False
        for _ in range(count):
            kind=data[pos]&63;n=int.from_bytes(data[pos+1:pos+3],"big");pos+=3
            for _ in range(n):
                size=int.from_bytes(data[pos:pos+2],"big");pos+=2
                if kind==33:data[pos+1]|=8;modified=True
                pos+=size
        assert modified
        layered=Path(tmp)/"layered.mp4";layered.write_bytes(data)
        r=subprocess.run([args.wedeo,"inspect","--verify","--picture-hash","--json",layered],capture_output=True)
        assert r.returncode and not json.loads(r.stdout or b'{}').get("verified",False)
    args.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(args.wedeo.read_bytes()).hexdigest(),
                                           cases=rows,monochrome_exact=True,layered_configuration_rejected=True),indent=2)+"\n")


if __name__ == "__main__":
    main()
