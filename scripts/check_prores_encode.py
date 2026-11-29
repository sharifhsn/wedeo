#!/usr/bin/env python3
"""Compare ProRes editing masters from the normal Wedeo CLI with pinned FFmpeg."""
import argparse
import array
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

def run(cmd, data=None):
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"{cmd}: {p.stderr.decode(errors='replace')[-350:]}")
    return p.stdout

def digest(value):
    return hashlib.sha256(value).hexdigest()

def probe(ff, path):
    info=json.loads(run([ff.with_name('ffprobe'),'-v','error','-show_entries',
        'stream=width,height,time_base,pix_fmt,profile,codec_tag_string,color_space,color_transfer,color_primaries:frame=pts,key_frame,interlaced_frame,top_field_first',
        '-of','json',path]))
    return info['streams'][0],info['frames']

def planes(ff,path,fmt):
    return run([ff,'-v','error','-threads','1','-i',path,'-fps_mode','passthrough','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1'])

def words(b):
    v=array.array('H');v.frombytes(b)
    if sys.byteorder!='little':v.byteswap()
    return v

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','ffmpeg','fixtures','receipt'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    names=['Proxy','LT','Standard','HQ','4444','XQ']
    tags=['apco','apcs','apcn','apch','ap4h','ap4x']
    cases=[];neg=[]
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for profile,name in enumerate(names):
            src=a.fixtures/f'prores-{profile}-p.mov'
            stream,frames=probe(a.ffmpeg,src)
            fmt=stream['pix_fmt'];ref=words(planes(a.ffmpeg,src,fmt));n=len(frames)
            w,h=stream['width'],stream['height'];span=len(ref)//n
            tb=Fraction(stream['time_base'])
            original_pts=[f['pts']*tb for f in frames]
            for ext in ('mov','mkv'):
                for field in ('p','tff','bff'):
                    dest=d/f'edit.{ext}'
                    wire=src.read_bytes() if ext=='mkv' else None
                    opts=['-field_order',{'p':'progressive','tff':'tt','bff':'bb'}[field]]
                    wd=[a.wedeo,'ffmpeg','-copyts','-y','-i','pipe:0' if wire else src,'-map','0:v:0','-c:v','prores_ks','-profile:v',str(profile),*opts,dest]
                    row=dict(profile=profile,container=ext,field=field,stdin=wire is not None,input_sha256=digest(src.read_bytes()),passed=False)
                    try:
                        run(wd,wire)
                        got,fs=probe(a.ffmpeg,dest);raw=planes(a.ffmpeg,dest,fmt);out=words(raw)
                        proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',dest]))
                        t=proof['decoded_tracks'][0];tick=Fraction(got['time_base']);pts=[f['pts']*tick for f in fs]
                        err=sum((u-v)**2 for i in range(0,len(out),span) for u,v in zip(ref[i:i+w*h],out[i:i+w*h]))
                        peak=4095 if '12le' in fmt else 1023
                        psnr=10*math.log10(peak**2*n*w*h/err) if err else 100
                        alpha=all(ref[i+3*w*h:i+4*w*h]==out[i+3*w*h:i+4*w*h] for i in range(0,len(out),span)) if 'yuva' in fmt else None
                        row.update(stream=got,frames=len(fs),pts=[str(x) for x in pts],sha256=digest(raw),native_sha256=t['picture_sha256'],
                                   alpha_exact=alpha,luma_psnr_db=psnr,bytes=dest.stat().st_size,decoded_fields=[(f['interlaced_frame'],f['top_field_first']) for f in fs])
                        row['passed']=(proof['verified'] and t['video_pictures']==len(fs)==n and len(out)==len(ref)
                            and row['sha256']==row['native_sha256'] and got['pix_fmt']==fmt and got['profile']==name
                            and (ext!='mov' or got['codec_tag_string']==tags[profile]) and (got['width'],got['height'])==(w,h)
                            and all(abs(x-y)<=tick/2 for x,y in zip(pts,original_pts)) and alpha is not False and psnr>=30
                            and all(f['key_frame'] and bool(f['interlaced_frame'])==(field!='p') and bool(f['top_field_first'])==(field=='tff') for f in fs))
                    except (RuntimeError,KeyError,IndexError) as e:row['error']=str(e)
                    cases.append(row)
            print(profile,sum(r['passed'] for r in cases if r['profile']==profile),'of 6',flush=True)
        for opt in (['-profile:v','6'],['-mbs_per_slice','3'],['-q:v','225'],['-field_order','tb']):
            out=d/'invalid.mov';src=a.fixtures/'prores-2-p.mov'
            r=subprocess.run([a.wedeo,'ffmpeg','-y','-i',src,'-c:v','prores',*opt,out],capture_output=True)
            neg.append(dict(options=opt,refused=bool(r.returncode and (not out.exists() or out.stat().st_size==0)),error=r.stderr.decode(errors='replace')[-180:]))
            out.unlink(missing_ok=True)
    a.receipt.write_text(json.dumps(dict(binary_sha256=digest(a.wedeo.read_bytes()),cases=cases,negative=neg),indent=2)+'\n')
    return not all(r['passed'] for r in cases) or not all(r['refused'] for r in neg)

if __name__=='__main__':raise SystemExit(main())
