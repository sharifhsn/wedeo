#!/usr/bin/env python3
"""Compare profile, precision, full picture output and clocks of explicit lossy VP9 exports."""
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

def sha(value):
    return hashlib.sha256(value).hexdigest()

def process(args, data=None):
    return subprocess.run(args,input=data,capture_output=True,timeout=120)

def words(data,depth):
    if depth==8:return data
    a=array.array('H')
    a.frombytes(data)
    if sys.byteorder!='little':a.byteswap()
    return a

def source(w,h,depth,sampling,n):
    maximum=(1<<depth)-1
    values=[]
    for t in range(n):
        for plane in range(3):
            pw=(w+1)//2 if plane and sampling in (420,422) else w
            ph=(h+1)//2 if plane and sampling==420 else h
            for y in range(ph):
                for x in range(pw):
                    v=((x+2*t)*53//5 + y*5 + plane*79 + (y//7)*23) % 220 + 16
                    values.append(((v<<(depth-8))+((x*3+y+plane+t) % (1<<(depth-8))))&maximum)
    if depth==8:return bytes(values)
    a=array.array('H',values)
    if sys.byteorder!='little':a.byteswap()
    return a.tobytes()

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();rows=[];neg=[]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);file=tmp/'input.yuv';n=7
        for depth in (8,10,12):
            for sampling in (420,422,444):
                fmt=f'yuv{sampling}p'+('' if depth==8 else f'{depth}le')
                w,h=(45,33)
                wire=source(w,h,depth,sampling,n);file.write_bytes(wire)
                profile=(2 if depth>8 else 0)+int(sampling!=420)
                inputs=['-f','rawvideo','-video_size',f'{w}x{h}','-pixel_format',fmt,'-framerate','30000/1001']
                for ext in ('ivf','webm'):
                    for crf in (4,36):
                        from_pipe=crf==36
                        output=tmp/('movie.'+ext)
                        args=[a.wedeo,'ffmpeg','-y',*inputs,'-i','pipe:0' if from_pipe else file,'-map','0:v:0',
                              '-c:v','libvpx-vp9','-b:v','0','-g','3','-crf',str(crf),'-profile:v',str(profile),output]
                        proc=process(args,wire if from_pipe else None)
                        row=dict(format=fmt,depth=depth,profile=profile,subsampling=sampling,crf=crf,container=ext,stdin=from_pipe,
                                 source_sha256=sha(wire),passed=False)
                        if proc.returncode:row['error']=proc.stderr.decode(errors='replace')[-350:];rows.append(row);continue
                        probe=process([a.oracle.with_name('ffprobe'),'-v','error','-show_frames','-show_entries','frame=pts,key_frame:stream=time_base,width,height,pix_fmt,profile','-of','json',output])
                        if probe.returncode:row['error']=probe.stderr.decode(errors='replace')[-350:];rows.append(row);continue
                        meta=json.loads(probe.stdout);s=meta['streams'][0];frames=meta['frames']
                        tb=Fraction(s['time_base'])
                        pts=[f['pts']*tb for f in frames]
                        keys=[i for i,f in enumerate(frames) if f['key_frame']]
                        opts=['-i',output,'-pix_fmt',fmt,'-f','rawvideo','pipe:1']
                        ref=process([a.oracle,'-v','error','-threads','1',*opts])
                        native=process([a.wedeo,'ffmpeg',*opts])
                        raw=ref.stdout; ref_words=words(raw,depth);src=words(wire,depth)
                        mse=None; psnr=None
                        if len(raw)==len(wire):
                            count=len(src)//n
                            mse=sum((x-y)**2 for i in range(0,len(src),count) for x,y in zip(src[i:i+w*h],ref_words[i:i+w*h]))/(n*w*h)
                            psnr=10*math.log10(((1<<depth)-1)**2/mse) if mse else 100
                        packets=json.loads(process([a.oracle.with_name('ffprobe'),'-v','error','-show_packets','-show_entries','packet=size','-of','json',output]).stdout)
                        row.update(stream=s,frames=len(pts),pts=[str(x) for x in pts],keys=keys,reference_sha256=sha(raw),
                                   wedeo_decode_sha256=sha(native.stdout),luma_psnr_db=psnr,payload_bytes=sum(int(pk['size']) for pk in packets['packets']),
                                   low_bits=sum(bool(x%int(1<<(depth-8))) for x in ref_words) if depth>8 else None,
                                   oracle_error=ref.stderr.decode(errors='replace')[-150:],native_error=native.stderr.decode(errors='replace')[-150:] if native.returncode else '')
                        row['passed']=(ref.returncode==0 and native.returncode==0 and raw==native.stdout and raw!=wire and len(raw)==len(wire) and
                                       len(pts)==n and keys==[0,3,6] and all(abs(t-i*Fraction(1001,30000))<=tb/2 for i,t in enumerate(pts)) and
                                       s['pix_fmt']==fmt and s['profile']==f'Profile {profile}' and (s['width'],s['height'])==(w,h) and
                                       psnr is not None and (crf!=4 or psnr>=26) and (depth==8 or row['low_bits']>100))
                        rows.append(row)
                print(fmt,sum(r['passed'] for r in rows if r['format']==fmt),'of 4',flush=True)
        for options in (['-crf','64'],['-crf','5','-profile:v','0'],['-lossless','1'],['-crf','3','-b:v','256k'],['-g','0']):
            out=tmp/'refuse.ivf'
            r=process([a.wedeo,'ffmpeg',*inputs,'-i',file,'-c:v','vp9',*options,out])
            neg.append(dict(options=options,refused=bool(r.returncode and (not out.exists() or out.stat().st_size==0)),error=r.stderr.decode(errors='replace')[-160:]))
            out.unlink(missing_ok=True)
    trade=all(r.get('passed') and s.get('passed') and r['luma_psnr_db']>s['luma_psnr_db'] and r['payload_bytes']>s['payload_bytes'] for r,s in zip(rows[::2],rows[1::2]))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows,quality_size_trade=trade,negative=neg),indent=2)+'\n')
    return not all(r['passed'] for r in rows) or not trade or not all(r['refused'] for r in neg)

if __name__=='__main__':raise SystemExit(main())
