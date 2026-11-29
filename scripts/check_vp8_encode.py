#!/usr/bin/env python3
"""Qualify Wedeo's constant-quality VP8 exports with independent clocks and decoded luma error."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=120)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr[-350:]}')
    return p.stdout

def sha(b):
    return hashlib.sha256(b).hexdigest()

def inspect(oracle,path):
    q=json.loads(run([oracle.with_name('ffprobe'),'-v','error','-show_frames','-show_entries',
                      'frame=pts,duration,key_frame:stream=time_base,pix_fmt,width,height,codec_name','-of','json',path]))
    f=q['frames'];s=q['streams'][0];w=s['width'];h=s['height']
    raw=run([oracle,'-v','error','-threads','1','-i',path,'-fps_mode','passthrough','-pix_fmt','yuv420p','-threads','1','-f','rawvideo','pipe:1'])
    assert len(raw)==len(f)*(w*h+2*((w+1)//2)*((h+1)//2))
    return s,[Fraction(x['pts'])*Fraction(s['time_base']) for x in f],[i for i,x in enumerate(f) if x.get('key_frame')],raw

def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','oracle','fixtures','vfr','receipt'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    rows=[];negative=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for name in ('hevc.mp4','vp8-odd.webm'):
            src=a.fixtures/name
            ins,pts,_,original=inspect(a.oracle,src)
            w,h=ins['width'],ins['height']
            frame_size=len(original)//len(pts)
            luma=b''.join(original[i:i+w*h] for i in range(0,len(original),frame_size))
            for ext in ('ivf','webm'):
                for crf in (4,24):
                    dest=root/f'export-{crf}.{ext}'
                    options=['-c:v','libvpx','-g','5','-crf',str(crf)]
                    from_pipe=crf==24
                    cmd=[a.wedeo,'ffmpeg','-y','-copyts','-i','pipe:0' if from_pipe else src,'-map','0:v:0',*options,dest]
                    t=time.monotonic();run(cmd,src.read_bytes() if from_pipe else None);elapsed=time.monotonic()-t
                    s,actual,key,raw=inspect(a.oracle,dest)
                    y=b''.join(raw[i:i+w*h] for i in range(0,len(raw),frame_size))
                    assert len(y)==len(luma)
                    mse=sum((u-v)**2 for u,v in zip(y,luma))/len(y)
                    quality=10*math.log10(255**2/mse) if mse else 100
                    native=run([a.wedeo,'ffmpeg','-i',dest,'-map','0:v:0','-pix_fmt','yuv420p','-f','rawvideo','pipe:1'])
                    tolerance=Fraction(s['time_base'])/2
                    times_ok=len(actual)==len(pts) and all(abs(x-y)<=tolerance for x,y in zip(actual,pts))
                    passed=(s['codec_name']=='vp8' and s['pix_fmt']=='yuv420p' and (w,h)==(s['width'],s['height'])
                            and quality>=26 and times_ok and native==raw and len(key)<len(actual)
                            and key[0]==0 and max(b-a for a,b in zip(key,key[1:]+[len(actual)]))<=5)
                    packets=json.loads(run([a.oracle.with_name('ffprobe'),'-v','error','-show_packets','-show_entries','packet=size','-of','json',dest]))
                    rows.append(dict(source=name,input_sha256=sha(src.read_bytes()),container=ext,crf=crf,stdin=from_pipe,frames=len(actual),
                                     stream=s,pts=[str(v) for v in actual],source_pts=[str(v) for v in pts],clocks_match=times_ok,
                                     keys=key,source_luma_sha256=sha(luma),source_luma_psnr_db=quality,full_output_sha256=sha(raw),
                                     native_decode_sha256=sha(native),payload_bytes=sum(int(x['size']) for x in packets['packets']),
                                     wall_seconds=round(elapsed,5),passed=passed))
                    print(name,ext,crf,len(actual),key,round(quality,2),times_ok,native==raw,flush=True)
        def timed(path):
            meta=json.loads(run([a.oracle.with_name('ffprobe'),'-v','error','-show_entries','frame=pts,duration:stream=time_base','-of','json',path]))
            tb=Fraction(meta['streams'][0]['time_base'])
            return [(str(f['pts']*tb),str(f['duration']*tb)) for f in meta['frames']]
        vfr=[]
        source_clock=timed(a.vfr)
        for spelling in ('native','ffmpeg'):
            out=root/(spelling+'.webm')
            args=(['transcode','-i',a.vfr,'--no-audio','--video','vp8','-o',out] if spelling=='native' else
                  ['ffmpeg','-copyts','-i',a.vfr,'-map','0:v:0','-c:v','libvpx',out])
            run([a.wedeo,*args])
            info,_,key,raw=inspect(a.oracle,out)
            result=timed(out)
            assert result==source_clock and len({duration for _,duration in result})>=3 and result[0][0]!='0',(source_clock,result)
            vfr.append(dict(interface=spelling,source_sha256=sha(a.vfr.read_bytes()),output_sha256=sha(raw),clock=result,keys=key,pixel_format=info['pix_fmt']))
        assert vfr[0]['output_sha256']==vfr[1]['output_sha256']
        for opt in (['-b:v','100k'],['-crf','64'],['-g','0'],['-bf','1'],['-pix_fmt','yuv422p']):
            dest=root/'invalid.webm'
            r=subprocess.run([a.wedeo,'ffmpeg','-y','-i',a.fixtures/'hevc.mp4','-map','0:v:0','-c:v','vp8',*opt,dest],capture_output=True)
            negative.append(dict(option=opt,refused=bool(r.returncode and (not dest.exists() or dest.stat().st_size==0)),error=r.stderr.decode(errors='replace')[-180:]))
            dest.unlink(missing_ok=True)
    trade=all(rows[i]['payload_bytes']>rows[i+1]['payload_bytes'] and rows[i]['source_luma_psnr_db']>rows[i+1]['source_luma_psnr_db']
              for i in range(0,len(rows),2))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows,vfr=vfr,quality_size_trade=trade,negative=negative),indent=2)+'\n')
    return not (trade and all(r['passed'] for r in rows) and all(n['refused'] for n in negative))
if __name__=='__main__':raise SystemExit(main())
