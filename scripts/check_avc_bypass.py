#!/usr/bin/env python3
"""Validate modern AVC lossless at the source precision and reject the incompatible historical encoder case."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def call(args,data=None):
    return subprocess.run(args,input=data,capture_output=True,timeout=90)


def run(args,data=None):
    p=call(args,data)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-320:]}')
    return p.stdout


def sha(b):return hashlib.sha256(b).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    for k in ('wedeo','oracle','generator','legacy','receipt'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();ff=a.oracle;rows=[];negative=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for fmt in ('yuv420p','yuv420p10le','yuv422p','yuv422p10le'):
            src=tmp/(fmt+'.mp4');filters=['-f','lavfi','-i','testsrc=size=94x62:rate=25','-frames:v','12','-threads','1']
            source=run([a.generator,'-v','error',*filters,'-pix_fmt',fmt,'-f','rawvideo','pipe:1'])
            run([a.generator,'-v','error','-y','-f','rawvideo','-s','94x62','-pix_fmt',fmt,'-framerate','25','-i','pipe:0',
                 '-c:v','libx264','-qp','0','-threads','1','-g','7','-x264-params','slices=2:scenecut=0','-movflags','faststart',src],source)
            for ext in ('mp4','mkv','h264'):
                f=src.with_suffix('.'+ext)
                if ext!='mp4':
                    run([a.generator,'-v','error','-y','-i',src,'-map','0:v','-c','copy',*(['-bsf:v','h264_mp4toannexb'] if ext=='h264' else []),f])
                opts=['-map','0:v','-pix_fmt',fmt,'-fps_mode','passthrough','-f','rawvideo','pipe:1']
                assert run([ff,'-v','error','-threads','1','-i',f,*opts])==source
                for pipe in (False,True):
                    path,data=('pipe:0',f.read_bytes()) if pipe else (f,None)
                    actual=run([a.wedeo,'ffmpeg','-i',path,*opts],data);assert actual==source,(fmt,ext,pipe)
                    proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data))
                    assert proof['verified'] and proof['decoded_tracks'][0]['picture_sha256']==sha(source)
                    rows.append(dict(fmt=fmt,format=ext,pipe=pipe,frames=proof['decoded_tracks'][0]['video_pictures'],sha256=sha(actual)))
        for pipe in (False,True):
            path,data=('pipe:0',a.legacy.read_bytes()) if pipe else (a.legacy,None)
            r=call([a.wedeo,'ffmpeg','-i',path,'-map','0:v','-f','rawvideo','pipe:1'],data)
            assert r.returncode and not r.stdout and b'legacy x264 lossless 8x8' in r.stderr
            negative.append(dict(pipe=pipe,error=r.stderr.decode().strip(),legacy_sha256=sha(a.legacy.read_bytes())))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,legacy=negative),indent=2)+'\n')
    print(len(rows),'exact modern AVC transform-bypass outputs and',len(negative),'explicit legacy refusals')


if __name__=='__main__':main()
