#!/usr/bin/env python3
"""Compare complete High 4:4:4 Predictive movie samples, crops, clocks and random access."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def sha(b):return hashlib.sha256(b).hexdigest()


def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-350:]}')
    return p.stdout


def presentation(ff,f):
    r=json.loads(run([ff.with_name('ffprobe'),'-v','error','-show_entries','frame=pts,duration,pict_type:stream=width,height,time_base,pix_fmt,profile',
                      '-of','json',f]))
    st=r['streams'][0];tb=Fraction(st['time_base'])
    return st,[(None if 'pts' not in p else p['pts']*tb,p.get('duration',0)*tb,p['pict_type']) for p in r['frames']]


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','generator','oracle','fixtures','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();d=a.fixtures;d.mkdir(parents=True,exist_ok=True);ff=a.oracle;rows=[];seeks=[];neg=[]
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for name,fmt,coder,lossless in [('444-8','yuv444p','libx264',False),('444-10','yuv444p10le','libx264',False),
                     ('lossless8','yuv444p','libx264',True),('lossless10','yuv444p10le','libx264',True),
                     ('rgb','rgb24','libx264rgb',False),('rgb-lossless','rgb24','libx264rgb',True)]:
            w,h=93,61;src=d/(name+'.mp4')
            common=['-f','lavfi','-i',f'testsrc=size={w}x{h}:rate=24000/1001','-frames:v','18','-threads','1']
            # Preserve the exact input samples delivered to the foreign encoder.
            input_fmt=fmt if fmt!='rgb24' else 'gbrp'
            input_samples=run([a.generator,'-v','error',*common,'-pix_fmt',input_fmt,'-f','rawvideo','pipe:1'])
            run([a.generator,'-v','error','-y',*common,'-c:v',coder,'-pix_fmt',fmt,'-g','8','-bf','2','-x264-params','b-adapt=0:slices=3:scenecut=0',
                 *(['-qp','0'] if lossless else ['-crf','16']),'-movflags','faststart',src])
            for ext in ('mp4','mkv','h264','avi'):
                file=src.with_suffix('.'+ext)
                if ext!='mp4':run([a.generator,'-v','error','-y','-i',src,'-c','copy',*(['-bsf:v','h264_mp4toannexb'] if ext in ('h264','avi') else []),file])
                st,clock=presentation(ff,file);assert st['profile'].startswith('High 4:4:4') and st['pix_fmt']==input_fmt
                assert (st['width'],st['height'],len(clock))==(w,h,18)
                if not lossless:assert {'I','P','B'} <= {r[2] for r in clock}
                raw=['-map','0:v','-pix_fmt',input_fmt,'-fps_mode','passthrough','-f','rawvideo','pipe:1']
                ref=run([ff,'-v','error','-threads','1','-i',file,*raw])
                assert len(ref)==18*w*h*3*(2 if '10' in fmt else 1)
                if lossless:assert ref==input_samples,(name,'source lossless')
                for pipe in (False,True):
                    path,data=('pipe:0',file.read_bytes()) if pipe else (file,None)
                    got=run([a.wedeo,'ffmpeg','-i',path,*raw],data);assert got==ref,(name,ext,pipe,sha(got),sha(ref))
                    ver=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data))
                    tr=ver['decoded_tracks'][0];assert ver['verified'] and tr['video_pictures']==18 and tr['picture_sha256']==sha(got)
                    row=dict(source=name,fmt=input_fmt,ext=ext,pipe=pipe,lossless=lossless,pictures=18,input_sha256=sha(file.read_bytes()),
                             decoded_sha256=sha(got),uncompressed_input_sha256=sha(input_samples))
                    if ext in ('mp4','mkv'):
                        out=tmp/'archive.mkv'
                        run([a.wedeo,'ffmpeg','-y','-i',path,'-map','0:v','-c:v','ffv1','-fps_mode','passthrough',out],data)
                        assert run([ff,'-v','error','-i',out,*raw])==ref,(name,ext,'archive')
                        _,actual=presentation(ff,out)
                        assert len(clock)==len(actual) and all(abs(a[0]-b[0])<=Fraction(1,1000) and abs(a[1]-b[1])<=Fraction(1,1000) for a,b in zip(actual,clock))
                        row['archive_clock']=[[str(t),str(n)] for t,n,_ in actual]
                    rows.append(row)
                if ext in ('mp4','mkv'):
                    for t in ('0.04','0.13','0.32','0.39','0.49','0.64'):
                        args=['-ss',t,'-i',file,'-frames:v','2',*raw];window=run([ff,'-v','error',*args]);assert window and run([a.wedeo,'ffmpeg',*args])==window
                        seeks.append(dict(name=name,format=ext,seek=t,sha256=sha(window)))
        for name in ('lossless10','rgb'):
            src=d/(name+'.mp4');sizes=json.loads(run([ff.with_name('ffprobe'),'-v','error','-show_entries','packet=pos,size','-of','json',src]))['packets']
            b=bytearray(src.read_bytes());last=sizes[-1];at=int(last['pos']);b[at:at+4]=struct.pack('>I',int(last['size'])+32)
            f=tmp/'damaged.mp4';f.write_bytes(b)
            for pipe in (False,True):
                r=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json','pipe:0' if pipe else f],input=b if pipe else None,capture_output=True,timeout=45)
                assert r.returncode and (not r.stdout or not json.loads(r.stdout)['verified'])
                neg.append(dict(name=name,pipe=pipe,error=r.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,seeks=seeks,negative=neg),indent=2)+'\n')
    print(len(rows),'full-chroma file/pipe outputs,',len(seeks),'seek windows,',len(neg),'damaged records refused')


if __name__=='__main__':main()
