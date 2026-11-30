#!/usr/bin/env python3
"""Compare AVC precision, chroma, reordered pictures, crop, EOS and archive clocks through the CLI."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def sha(b):return hashlib.sha256(b).hexdigest()


def call(args,data=None):return subprocess.run(args,input=data,capture_output=True,timeout=100)


def run(args,data=None):
    p=call(args,data)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-340:]}')
    return p.stdout


def clocks(fp,f):
    d=json.loads(run([fp,'-v','error','-show_entries','stream=time_base,width,height,pix_fmt,color_range,color_space:frame=pts,duration,pict_type',
                      '-of','json',f]))
    st=d['streams'][0];tb=Fraction(st['time_base'])
    return st,[(f.get('pts',0)*tb,f.get('duration',0)*tb,f['pict_type']) for f in d['frames']]


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','generator','fixtures','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();d=a.fixtures;d.mkdir(exist_ok=True,parents=True);ff=a.oracle;fp=ff.with_name('ffprobe')
    rows=[];negative=[];seeks=[];copies=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for name,fmt,width,height,field in [('control','yuv420p',96,64,False),('main10','yuv420p10le',96,64,False),
                    ('422','yuv422p',96,64,False),('422-10','yuv422p10le',96,64,False),('crop10','yuv420p10le',94,62,False),
                    ('crop422','yuv422p10le',90,61,False),('field10','yuv420p10le',96,64,True),('field422','yuv422p10le',96,64,True)]:
            src=d/(name+'.mp4');count=18
            run([a.generator,'-v','error','-y','-f','lavfi','-i',f'testsrc=size={width}x{height}:rate=24000/1001','-frames:v',str(count),
                 '-c:v','libx264','-threads','1','-pix_fmt',fmt,'-g','8','-bf','2','-crf','16','-x264-params',
                 'slices=2:b-adapt=0:scenecut=0'+(':interlaced=1:tff=1' if field else ''),'-movflags','faststart',src])
            for ext in ('mp4','mkv','h264'):
                file=src.with_suffix('.'+ext)
                if ext!='mp4':
                    run([a.generator,'-v','error','-y','-i',src,'-map','0:v','-c','copy',*(['-bsf:v','h264_mp4toannexb'] if ext=='h264' else []),file])
                st,times=clocks(fp,file)
                assert (st['width'],st['height'],st['pix_fmt'],len(times))==(width,height,fmt,count)
                assert {'I','P','B'}<={r[2] for r in times}
                out=['-map','0:v','-fps_mode','passthrough','-pix_fmt',fmt,'-f','rawvideo','pipe:1']
                expected=run([ff,'-v','error','-threads','1','-i',file,*out]);assert expected
                low_bytes=sum(x!=0 for x in expected[::2]) if '10' in fmt else 0
                if '10' in fmt:assert low_bytes>len(expected)//12
                for pipe in (False,True):
                    path,data=('pipe:0',file.read_bytes()) if pipe else (file,None)
                    got=run([a.wedeo,'ffmpeg','-i',path,*out],data)
                    assert got==expected,(name,ext,pipe,len(got),len(expected),sha(got),sha(expected))
                    proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data))
                    track=proof['decoded_tracks'][0]
                    assert proof['verified'] and track['video_pictures']==count and track['picture_sha256']==sha(expected)
                    row=dict(name=name,format=ext,pipe=pipe,pix_fmt=fmt,size=[width,height],pictures=count,field_coded=field,
                             source_sha256=sha(file.read_bytes()),picture_sha256=sha(expected),nonzero_low_bytes=low_bytes)
                    if ext!='h264':
                        arch=tmp/'archive.mkv'
                        run([a.wedeo,'ffmpeg','-y','-i',path,'-map','0:v','-fps_mode','passthrough','-c:v','ffv1',arch],data)
                        assert run([ff,'-v','error','-i',arch,*out])==expected,(name,ext,pipe,'archived samples')
                        dst,actual=clocks(fp,arch);assert dst['pix_fmt']==fmt and len(actual)==count
                        assert all(abs(x[0]-y[0])<=Fraction(1,1000) and abs(x[1]-y[1])<=Fraction(1,1000) for x,y in zip(actual,times)),(name,ext,actual[:4],times[:4])
                        row['archive_pts']=[str(x[0]) for x in actual]
                    rows.append(row)
                if ext in ('mkv','mp4'):
                    for when in ('0.04','0.13','0.32','0.39','0.49','0.64'):
                        opts=['-ss',when,'-i',file,'-frames:v','2',*out]
                        ref=run([ff,'-v','error','-threads','1',*opts]);got=run([a.wedeo,'ffmpeg',*opts])
                        assert ref==got and len(got)>0,(name,ext,when,len(ref),len(got))
                        seeks.append(dict(name=name,format=ext,seek=when,sha256=sha(got)))
        for fmt in ('yuv444p','yuv444p10le'):
            f=d/(fmt+'.mp4')
            run([a.generator,'-v','error','-y','-f','lavfi','-i','testsrc=size=96x64:rate=24','-frames:v','4','-c:v','libx264','-threads','1',
                 '-pix_fmt',fmt,'-movflags','faststart',f])
            ref=run([ff,'-v','error','-i',f,'-pix_fmt',fmt,'-f','rawvideo','pipe:1']);assert len(ref)>0
            # These were once rejected. Preserve the fixed samples, and check
            # that a genuinely damaged final length prefix now fails closed.
            pos=int(json.loads(run([fp,'-v','error','-select_streams','v','-show_packets','-show_entries','packet=pos','-of','json',f]))['packets'][-1]['pos'])
            wire=bytearray(f.read_bytes());wire[pos:pos+4]=bytes([255])*4
            bad=tmp/'broken.mp4';bad.write_bytes(wire)
            for pipe in (False,True):
                name,data=('pipe:0',f.read_bytes()) if pipe else (f,None)
                assert run([a.wedeo,'ffmpeg','-i',name,'-pix_fmt',fmt,'-fps_mode','passthrough','-f','rawvideo','pipe:1'],data)==ref
                path,broken=('pipe:0',wire) if pipe else (bad,None)
                proof=call([a.wedeo,'inspect','--verify','--picture-hash','--json',path],broken)
                assert proof.returncode and (not proof.stdout or not json.loads(proof.stdout)['verified'])
                negative.append(dict(fmt=fmt,pipe=pipe,error=proof.stderr.decode().strip(),source_sha256=sha(wire),reference_sha256=sha(ref)))
            out=tmp/'unsupported-copy.mkv'
            run([a.wedeo,'ffmpeg','-y','-i',f,'-c','copy',out])
            assert run([ff,'-v','error','-i',out,'-pix_fmt',fmt,'-f','rawvideo','pipe:1'])==ref
            copies.append(dict(fmt=fmt,decoded_sha256=sha(ref)))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,negative=negative,seeks=seeks,chroma444_copies=copies),indent=2)+'\n')
    print(len(rows),'file/pipe AVC comparisons and',len(negative),'damaged last-sample refusals')


if __name__=='__main__':main()
