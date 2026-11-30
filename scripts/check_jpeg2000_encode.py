#!/usr/bin/env python3
"""Exercise the ordinary JPEG 2000 movie encoder and independently read all coded pictures."""
import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-380:]}')
    return p.stdout


def sha(b):return hashlib.sha256(b).hexdigest()


def movie(ff,src,fmt):
    fp=ff.with_name('ffprobe')
    info=json.loads(run([fp,'-v','error','-select_streams','v:0','-show_entries','stream=codec_name,time_base,width,height,pix_fmt:packet=pts,dts,duration,size,pos,flags','-of','json',src]))
    st=info['streams'][0];tb=Fraction(st['time_base']);p=info['packets']
    raw=run([ff,'-v','error','-i',src,'-map','0:v','-pix_fmt',fmt,'-fps_mode','passthrough','-f','rawvideo','pipe:1'])
    pcm=run([ff,'-v','error','-i',src,'-map','0:a','-f','s16le','pipe:1'])
    return raw,pcm,[(r['pts']*tb,r['duration']*tb) for r in p],p,st


def headers(packet):
    b=packet
    if not b.startswith(b'\xffO'):
        at=0
        while b[at+4:at+8]!=b'jp2c':
            n,=struct.unpack_from('>I',b,at);assert n>=8
            at+=n
        b=b[at+8:]
    assert b[:4]==b'\xffO\xffQ'
    tw,th=struct.unpack_from('>II',b,24)
    at=2
    while b[at:at+2]!=b'\xffR':
        n,=struct.unpack_from('>H',b,at+2);assert n>=2
        at+=2+n
    return tw,th,b[at+5],b[at+13]


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','fixtures','receipt'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();ff=a.oracle;rows=[];neg=[]
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for fmt,bits in [('rgb24',8),('rgba64le',16),('ya8',8),('gray16le',16),('yuv420p',8),('yuv422p10le',10),('yuva444p16le',16),('yuv444p12le',12)]:
            src=a.fixtures/(fmt+'.mov')
            source,pcm,_,_,_=movie(ff,src,fmt)
            for out_fmt in ('mov','mp4','mkv','avi'):
                enc=['-map','0:v','-map','0:a','-c:a','copy','-c:v','jpeg2000','-prog','rpcl','-tile_width','17','-tile_height','15']
                for pred in (0,1):
                    opts=[*enc,'-pred',str(pred)]
                    # The native wrapper retains a colour box for 4:4:4 YCbCr.
                    wrapping='jp2' if '444' in fmt or pred==1 else 'j2k'
                    opts+=['-format',wrapping]
                    stock=tmp/('stock.'+out_fmt)
                    run([ff,'-v','error','-y','-i',src,*opts,'-threads','1',stock])
                    ref,refpcm,times,_,_=movie(ff,stock,fmt)
                    got=tmp/('wedeo.'+out_fmt)
                    pipe=pred==0
                    run([a.wedeo,'ffmpeg','-y','-i','pipe:0' if pipe else src,*opts,got],src.read_bytes() if pipe else None)
                    raw,sound,clock,packets,stream=movie(ff,got,fmt)
                    assert len(raw)==len(ref)==len(source) and pcm==refpcm==sound and len(packets)==len(clock)==len(times)==9
                    assert stream['codec_name']=='jpeg2000' and stream['pix_fmt']==fmt and all('K' in r['flags'] for r in packets)
                    assert all(abs(x-y)<=Fraction(1,1000) for u,v in zip(times,clock) for x,y in zip(u,v)),(fmt,out_fmt,times[:2],clock[:2])
                    wire=run([ff,'-v','error','-i',got,'-map','0:v','-c:v','copy','-f','image2pipe','pipe:1'])
                    at=0
                    for r in packets:
                        n=int(r['size']);packet=wire[at:at+n];at+=n
                        assert packet.startswith(b'\0\0\0\x0cjP  ') if wrapping=='jp2' else packet.startswith(b'\xffO')
                        assert headers(packet)==(17,15,2,pred),(fmt,out_fmt,headers(packet))
                    assert at==len(wire)
                    if pred: assert raw==ref==source
                    def quality(data):
                        unit='<H' if bits>8 else '<B'
                        err=sum((x[0]-y[0])**2 for x,y in zip(struct.iter_unpack(unit,data),struct.iter_unpack(unit,source)))
                        return round(10*math.log10(((1<<bits)-1)**2*(len(source)//struct.calcsize(unit))/max(err,1)),3)
                    psnr,ff_psnr=quality(raw),quality(ref)
                    if not pred:
                        assert min(psnr,ff_psnr)>30,(fmt,out_fmt,psnr,ff_psnr)
                        if fmt=='gray16le':assert psnr>85,(fmt,out_fmt,psnr)
                    proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',got]))
                    assert proof['verified'] and proof['decoded_tracks'][0]['video_pictures']==9
                    rows.append(dict(fmt=fmt,target=out_fmt,pred=pred,packaging=wrapping,pipe=pipe,pictures=9,source_sha256=sha(source),
                                     decoded_sha256=sha(raw),oracle_decoded_sha256=sha(ref),psnr_db=psnr,reference_psnr_db=ff_psnr,
                                     compressed_bytes=sum(int(p['size']) for p in packets),pcm_frames=len(pcm)//2,pcm_sha256=sha(pcm)))
        # Rate controls must change compressed size and decoded quality.
        gray=bytes((x*7+y*13+t*23)%256 for t in range(4) for y in range(80) for x in range(120))
        rates=[]
        for rate in ('1','4','12'):
            out=tmp/'rate.mov'
            run([a.wedeo,'ffmpeg','-y','-f','rawvideo','-s','120x80','-pix_fmt','gray','-framerate','24','-i','pipe:0',
                 '-c:v','jpeg2000','-pred','0','-layer_rates',rate,out],gray)
            pic=run([ff,'-v','error','-i',out,'-pix_fmt','gray','-f','rawvideo','pipe:1'])
            assert len(pic)==len(gray)
            mse=sum((x-y)**2 for x,y in zip(pic,gray))/len(gray)
            rates.append(dict(rate=rate,bytes=out.stat().st_size,psnr_db=10*math.log10(255**2/mse),sha256=sha(pic)))
        assert all(l['bytes']>r['bytes'] and l['psnr_db']>r['psnr_db'] for l,r in zip(rates,rates[1:]))
        src=a.fixtures/'rgb24.mov'
        for opts in (['-pred','3'],['-prog','x'],['-format','invalid'],['-tile_width','0'],['-layer_rates','nan'],['-b:v','3M']):
            p=subprocess.run([a.wedeo,'ffmpeg','-i',src,'-map','0:v','-c:v','jpeg2000',*opts,'-f','mp4','pipe:1'],capture_output=True,timeout=30)
            assert p.returncode and not p.stdout and b'jpeg2000' in p.stderr.lower()
            neg.append(dict(options=opts,error=p.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,rates=rates,negative=neg),indent=2)+'\n')
    print(len(rows),'paired native/reference movie encodes and',len(neg),'refusals')


if __name__=='__main__':main()
