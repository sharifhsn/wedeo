#!/usr/bin/env python3
"""Verify every native HEVC picture against pinned FFmpeg and exercise an ordinary transcode."""
import argparse, hashlib, json, subprocess, tempfile
from fractions import Fraction
from pathlib import Path

p=argparse.ArgumentParser()
for name in ['wedeo','ffmpeg','ffprobe','fixtures','reject','receipt']:
    p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args()
def output(argv):return subprocess.run(argv,check=True,capture_output=True).stdout
def probe(path):
    return json.loads(output([a.ffprobe,'-v','error','-select_streams','v:0','-of','json',
        '-show_frames','-show_entries','frame=pts,width,height,pix_fmt',path]))['frames']
def picture_sha(path,fmt):
    raw=output([a.ffmpeg,'-v','error','-i',path,'-fps_mode','passthrough','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1'])
    return hashlib.sha256(raw).hexdigest(),len(raw)

rows=[]
for f in sorted(a.fixtures.glob('hevc*')):
    frames=probe(f)
    assert frames
    fmt=frames[0]['pix_fmt']
    native_info=json.loads(output([a.wedeo,'ffprobe','-show_streams','-of','json',f]))['streams'][0]
    assert native_info['pix_fmt']==fmt and native_info['width']==frames[0]['width'] and native_info['height']==frames[0]['height']
    sha,n=picture_sha(f,fmt)
    result=json.loads(output([a.wedeo,'inspect','--verify','--picture-hash','--json',f]))
    track,=result['decoded_tracks']
    assert result['verified'] and track['video_pictures']==len(frames) and track['picture_sha256']==sha,(f,track)
    rows.append(dict(file=f.name,frames=len(frames),format=fmt,bytes=n,sha256=sha,actual=track))
for source_name in ('hevc.mkv','hevc.mp4'):
  with tempfile.TemporaryDirectory() as d:
    dest=Path(d)/'cut.mkv'
    src=a.fixtures/source_name
    output([a.wedeo,'ffmpeg','-i',src,'-c:v','vp9','-an',dest])
    assert picture_sha(dest,'yuv420p')==picture_sha(src,'yuv420p')
    def times(path):
        tb=Fraction(output([a.ffprobe,'-v','error','-select_streams','v:0','-show_entries','stream=time_base','-of','csv=p=0',path]).decode().strip())
        return [int(f['pts'])*tb for f in probe(path)]
    # Matroska uses milliseconds. Quantize separately for each presented frame.
    dst_times=times(dest)
    assert len(dst_times)==len(frames_src:=times(src)) and all(abs(x-y)<=Fraction(1,2000) for x,y in zip(frames_src,dst_times))
rejected=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',a.reject],capture_output=True)
assert rejected.returncode and (not rejected.stdout or not json.loads(rejected.stdout)['verified'])
print(len(rows),'HEVC movie decodes match, HEVC to VP9 pixels and clocks match, unsupported chroma rejected')
a.receipt.write_text(json.dumps(dict(files=rows,hevc_to_vp9_exact=True,unsupported_chroma_rejected=True),indent=2)+'\n')
