#!/usr/bin/env python3
"""Require a complete independent VP9 decode, exact pixels and frame clocks."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

parser=argparse.ArgumentParser()
for opt in ('wedeo','ffmpeg','ffprobe','fixtures','receipt'):
    parser.add_argument('--'+opt,required=True,type=Path)
a=parser.parse_args()


def oracle(path):
    run=lambda cmd:subprocess.run(cmd,capture_output=True,check=True).stdout
    pixels=run([a.ffmpeg,'-v','error','-i',path,'-fps_mode','passthrough','-pix_fmt','yuv420p','-threads','1','-f','rawvideo','pipe:1'])
    info=json.loads(run([a.ffprobe,'-v','error','-show_entries','stream=codec_name,width,height,time_base:frame=pts,duration,key_frame','-show_frames','-of','json',path]))
    s=info['streams'][0]
    tb=Fraction(s['time_base'])
    return dict(codec=s['codec_name'],width=s['width'],height=s['height'],
        hash=hashlib.sha256(pixels).hexdigest(),bytes=len(pixels),
        times=[str(int(f['pts'])*tb) for f in info['frames']],
        durations=[str(int(f['duration'])*tb) if 'duration' in f else None for f in info['frames']],
        keys=[f['key_frame'] for f in info['frames']])


with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    rows=[]
    for name in ('vp8','vp8-odd'):
        for src_ext,dst_ext in [('ivf','ivf'),('webm','mkv')]:
            src=a.fixtures/(name+'.'+src_ext)
            dest=root/(name+'.'+dst_ext)
            command=[a.wedeo,'ffmpeg','-y','-i',src,'-an','-c:v','vp9',dest] if dst_ext=='mkv' else [a.wedeo,'transcode','-i',src,'--no-audio','--video','vp9','-y','-o',dest]
            subprocess.run(command,capture_output=True,check=True)
            src_result=oracle(src)
            dst_result=oracle(dest)
            for k in ('width','height','bytes','hash','times','durations'):
                assert src_result[k]==dst_result[k],(name,dst_ext,k,src_result[k],dst_result[k])
            assert dst_result['codec']=='vp9' and dst_result['keys'][0] and 0 in dst_result['keys']
            rows.append(dict(input=src.name,output=dest.name,source=src_result,reference=dst_result))
    neg=subprocess.run([a.wedeo,'ffmpeg','-i',a.fixtures/'vp8.ivf','-c:v','vp9','-b:v','200k',root/'rate.ivf'],capture_output=True)
    assert neg.returncode and b'bitrate' in neg.stderr
    a.receipt.write_text(json.dumps(dict(exports=rows,bitrate_rejected=True),indent=2)+'\n')
    print('4 native/ffmpeg-spelling VP9 exports match FFmpeg pixels, frame times and durations')
