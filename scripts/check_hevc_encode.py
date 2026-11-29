#!/usr/bin/env python3
"""Qualify native HEVC movie encoding through file, pipe and FFmpeg-compatible CLI paths."""
import argparse
import array
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from check_program_stream import clocks, run


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect_packets(ffprobe, path):
    fields = "stream=width,height,codec_name,codec_tag_string,pix_fmt,color_range,extradata,time_base:packet=data,flags,pts,dts,duration"
    return json.loads(run(ffprobe, "-v", "error", "-select_streams", "v:0", "-show_packets", "-show_streams",
                          "-show_entries", fields, "-show_data", "-of", "json", path))


def as_bytes(dump):
    return bytes.fromhex(" ".join(line.split(": ",1)[1].split("  ",1)[0]
                                  for line in dump.splitlines() if ": " in line))


def raw(app, movie, fmt):
    return run(app, "-v", "error", "-threads", "1", "-i", movie, "-map", "0:v:0",
               "-fps_mode", "passthrough", "-threads", "1", "-pix_fmt", fmt, "-f", "rawvideo", "pipe:1")


def check(a, src, dest, name, source_decoder=None):
    p = inspect_packets(a.ffprobe, dest)
    track, = p["streams"]
    assert track["codec_name"] == "hevc" and (dest.suffix != ".mp4" or track["codec_tag_string"] == "hvc1")
    hvcc = as_bytes(track["extradata"])
    assert hvcc[0] == 1 and hvcc[21] & 3 == 3 and hvcc[22] == 3
    pos = 23
    for kind in (32, 33, 34):
        assert hvcc[pos] == 128 + kind and hvcc[pos+1:pos+3] == b"\0\1"
        n = int.from_bytes(hvcc[pos+3:pos+5], "big")
        assert n and (hvcc[pos+5]>>1)&63 == kind
        pos += 5 + n
    assert pos == len(hvcc)
    keys = []
    payload_bytes = 0
    for i, pkt in enumerate(p["packets"]):
        assert pkt["pts"] == pkt["dts"]
        data = as_bytes(pkt["data"])
        payload_bytes += len(data)
        kinds = []
        while data:
            assert len(data) >= 6
            size = int.from_bytes(data[:4],"big")
            assert 2 <= size <= len(data)-4
            kinds.append((data[4] >> 1) & 63)
            data = data[4+size:]
        assert any(n < 32 for n in kinds) and not set(kinds).intersection((32,33,34))
        key = any(16 <= n <= 23 for n in kinds)
        assert ("K" in pkt["flags"]) == key
        if key: keys.append(i)
    assert keys[0] == 0
    source_probe = (source_decoder or a.ffmpeg).with_name("ffprobe")
    geometry = json.loads(run(source_probe,"-v","error","-select_streams","v:0","-show_entries","stream=width,height,pix_fmt,color_range","-of","json",src))["streams"][0]
    assert (track["width"],track["height"])==(geometry["width"],geometry["height"])
    # FFmpeg labels full-range eight-bit HEVC yuvj420p, while FFV1 can report
    # yuv420p plus color_range=pc for the same native plane layout and range.
    source_format=geometry["pix_fmt"]
    if track["pix_fmt"]!=source_format:
        assert track["pix_fmt"]=="yuvj420p" and source_format=="yuv420p"
        assert track.get("color_range")==geometry.get("color_range")=="pc"

    expected_pts = clocks(source_probe,src)
    actual_pts = clocks(a.ffprobe,dest)
    assert len(expected_pts)==len(actual_pts)==len(p["packets"])
    assert all(abs(Fraction(x)-Fraction(y))<=Fraction(1,2000) for x,y in zip(expected_pts,actual_pts)),(name,expected_pts[:3],actual_pts[:3])
    fmt=track["pix_fmt"]
    original = raw(source_decoder or a.ffmpeg, src, fmt)
    before = array.array("H" if fmt.endswith("le") else "B", original)
    decoded = raw(a.ffmpeg,dest,fmt)
    after = array.array(before.typecode,decoded)
    assert len(before) == len(after) > 0
    bits = 12 if "12le" in fmt else 10 if "10le" in fmt else 8
    mse = sum((x-y)**2 for x,y in zip(before,after)) / len(after)
    psnr = 10*math.log10(((1<<bits)-1)**2/mse) if mse else 100.
    proof = json.loads(run(a.wedeo, "inspect", "--verify", "--picture-hash", "--json",dest))
    vt,=proof["decoded_tracks"]
    assert proof["verified"] and vt["video_pictures"]==len(actual_pts) and vt["picture_sha256"]==sha(decoded),(name,vt,sha(decoded))
    print(name,len(actual_pts),fmt,round(psnr,2),payload_bytes,flush=True)
    return dict(name=name,source=src.name,source_sha=sha(src.read_bytes()),output_sha=sha(dest.read_bytes()),
                frames=len(actual_pts),format=fmt,width=track["width"],height=track["height"],
                key_pictures=keys,pts=actual_pts,picture_sha256=sha(decoded),payload_bytes=payload_bytes,
                source_psnr_db=round(psnr,3),codec_configuration_bytes=len(hvcc))


def main():
    p=argparse.ArgumentParser()
    for k in ("wedeo","ffmpeg","ffprobe","archive-decoder","generator","fixtures","range-fixtures","receipt"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        formats=["yuv420p","yuv420p10le","yuv420p12le","yuv422p","yuv422p10le","yuv422p12le",
                 "yuv444p","yuv444p10le","yuv444p12le"]
        for i,fmt in enumerate(formats):
            src=(a.fixtures/"hevc.mp4" if i==0 else a.fixtures/"hevc10.mkv" if i==1 else a.range_fixtures/(fmt+".mp4"))
            for ext in ("mp4","mkv"):
                dest=base/("out."+ext)
                if ext=="mkv":
                    run(a.wedeo,"transcode","-y","-i",src,"--no-audio","--video","hevc","-o",dest)
                else:
                    run(a.wedeo,"ffmpeg","-y","-copyts","-i",src,"-an","-c:v","hevc","-pix_fmt",fmt,dest)
                row=check(a,src,dest,fmt+"-"+ext)
                assert row["format"]==fmt and row["source_psnr_db"]>=26
                rows.append(row)

        src=a.range_fixtures/"yuv422p.mp4"
        dest=base/"chroma.mp4"
        run(a.wedeo,"ffmpeg","-y","-copyts","-i",src,"-an","-c:v","hevc","-qp:v","0",dest)
        row=check(a,src,dest,"422-derived-chroma")
        source_pixels=raw(a.ffmpeg,src,"yuv422p")
        encoded_pixels=raw(a.ffmpeg,dest,"yuv422p")
        row["max_sample_error"]=max(abs(x-y) for x,y in zip(source_pixels,encoded_pixels))
        assert row["max_sample_error"]<=4,row
        rows.append(row)

        src=base/"sequence.mkv"
        run(a.generator,"-loglevel","error","-y","-f","lavfi","-i","testsrc2=size=96x64:rate=24:duration=2.5",
            "-threads","1","-c:v","ffv1","-output_ts_offset","0.125",src)
        for label,options in (("short-gop",["-g:v","7","-qp:v","23"]),("low",["-b:v","24k"]),("high",["-b:v","384k"])):
            dest=base/(label+".mp4")
            blob=run(a.wedeo,"ffmpeg","-copyts","-i","pipe:0","-an","-c:v","hevc",*options,
                     "-movflags","empty_moov+frag_keyframe","-f","mp4","pipe:1",data=src.read_bytes())
            dest.write_bytes(blob)
            row=check(a,src,dest,label,a.archive_decoder)
            rows.append(row)
        short,low,high=rows[-3:]
        assert short["key_pictures"]==list(range(0,60,7)) and low["key_pictures"]==high["key_pictures"]==[0,48]
        assert high["payload_bytes"]>low["payload_bytes"] and high["source_psnr_db"]>low["source_psnr_db"]
        for row,target in ((low,24000),(high,384000)):
            row["target_bps"]=target
            row["payload_bps"]=row["payload_bytes"]*8*24/row["frames"]
            assert abs(row["payload_bps"]-target)<=target*.20, row
        vfr=base/"variable.mkv"
        run(a.generator,"-v","error","-y","-f","lavfi","-i","testsrc2=size=64x48:rate=24","-frames:v","10",
            "-vf","setpts=N+floor(N/3)","-fps_mode","passthrough","-threads","1","-c:v","ffv1",
            "-color_range","pc","-colorspace","bt2020nc","-output_ts_offset","0.125",vfr)
        dest=base/"variable.mp4"
        run(a.wedeo,"ffmpeg","-copyts","-i",vfr,"-an","-c:v","hevc",dest)
        row=check(a,vfr,dest,"variable-frame-rate",a.archive_decoder)
        ts=[Fraction(x) for x in row["pts"]]
        assert ts[0]>0 and max(y-x for x,y in zip(ts,ts[1:]))>Fraction(1,16)
        def signal(app,path):
            return json.loads(run(app,"-v","error","-show_entries","stream=color_range,color_space","-of","json",path))["streams"][0]
        row["color"]=signal(a.ffprobe,dest)
        assert row["color"]==signal(a.archive_decoder.with_name("ffprobe"),vfr)=={"color_range":"pc","color_space":"bt2020nc"}
        rows.append(row)
        negative=[]
        for file,opts in [(a.fixtures/"vp8-odd.ivf",[]),(src,["-bf","2"]),(src,["-crf","25"]),(src,["-qp","55"])]:
            dest=base/"bad.mp4"
            r=subprocess.run([a.wedeo,"ffmpeg","-i",file,"-c:v","hevc",*opts,dest],capture_output=True)
            assert r.returncode and not dest.exists(),(file,opts,r.stderr)
            negative.append(dict(input=file.name,options=opts,error=r.stderr.decode(errors="replace").strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows,rejections=negative),indent=2)+"\n")


if __name__=="__main__":
    main()
