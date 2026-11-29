#!/usr/bin/env python3
"""Rejoin FFmpeg FATE's t.mpg transport: a partial leading MP3 frame accompanies MPEG-2 video."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path
def run(*args,**kw):
    proc=subprocess.run(args,capture_output=True,timeout=120,**kw)
    if proc.returncode:raise RuntimeError(f"{args}: {proc.stderr.decode(errors='replace')[-400:]}")
    return proc.stdout
p=argparse.ArgumentParser()
for opt in ('wedeo','ffmpeg','ffprobe','sample','receipt'):
    p.add_argument('--'+opt,type=Path,required=True)
a=p.parse_args()
opts=['-select_streams','a:0','-show_packets','-show_data_hash','sha256',
      '-show_entries','packet=pts,dts,duration,size,data_hash','-of','json']
def packet_contract(wire):
    packets=json.loads(wire)['packets']
    return [[q.get(k) for k in ('pts','dts','duration','size','data_hash')] for q in packets]
expected=packet_contract(run(a.ffprobe,'-v','quiet',*opts,a.sample))
assert len(expected)==523 and expected[0][3]=='532' and expected[-1][3]=='302'
for src,stdin in [(a.sample,None),('pipe:0',a.sample.read_bytes())]:
    actual=packet_contract(run(a.wedeo,'ffprobe',*opts,src,input=stdin))
    assert actual==expected,(src,len(actual),next(((i,x,y) for i,(x,y) in enumerate(zip(expected,actual)) if x!=y),None))
def pixels(f):
    return run(a.ffmpeg,'-v','quiet','-threads','1','-i',f,'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','yuv420p','-f','rawvideo','pipe:1')
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)/'video.mkv'
    run(a.wedeo,'ffmpeg','-copyts','-i',a.sample,'-an','-c:v','ffv1',out)
    reference=pixels(a.sample);actual=pixels(out)
    assert actual==reference and len(actual)==353*352*288*3//2
a.receipt.write_text(json.dumps(dict(file=a.sample.name,audio_packets=len(expected),audio_hashes_and_clocks_exact=True,
    first=expected[0],last=expected[-1],picture_count=353,sha256=hashlib.sha256(actual).hexdigest()),indent=2)+'\n')
print('523/523 MP3 packet hashes and clocks on file and stdin, 353/353 MPEG-2 pictures from the original transport.')
