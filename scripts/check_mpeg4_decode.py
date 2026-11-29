#!/usr/bin/env python3
"""Compare full MPEG-4 Part 2 movies and verify the native FFV1 export through EOS."""
from fractions import Fraction
from pathlib import Path
import argparse, hashlib, json, subprocess, tempfile

def process(args,data=None):
    return subprocess.run(args,input=data,capture_output=True,timeout=90)

def run(args,data=None):
    r=process(args,data)
    if r.returncode:raise RuntimeError(f"{args}: {r.stderr.decode(errors='replace')[-220:]}")
    return r.stdout

def info(ref,path):
    q=json.loads(run([ref.with_name('ffprobe'),'-v','error','-show_frames','-show_entries','frame=pts,duration,pict_type,interlaced_frame,top_field_first:stream=width,height,time_base,pix_fmt,profile','-of','json',path]))
    s=q['streams'][0];tb=Fraction(s['time_base'])
    return s,q['frames'],[f['pts']*tb for f in q['frames']]

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','generator','fixtures','receipt'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.fixtures.mkdir(exist_ok=True,parents=True)
    sha=lambda b:hashlib.sha256(b).hexdigest()
    records=[];rejections=[]
    specs=[('simple',0,[]),('bframes',2,[]),('matrix',2,['-mpeg_quant','1']),('quarter',2,['-flags','+qpel+mv4']),
           ('interlace',2,['-flags','+ildct+ilme']),('resync',0,['-ps','512']),('partition',0,['-data_partitioning','1'])]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        for i,(name,b,options) in enumerate(specs):
            w,h=(128,96) if i%2 else (94,62)
            for ext in ('mp4','mkv'):
                f=a.fixtures/f'{name}.{ext}'
                run([a.generator,'-v','error','-y','-f','lavfi','-i',f'testsrc2=s={w}x{h}:r=24:d=0.75','-pix_fmt','yuv420p','-threads','1',
                     '-c:v','mpeg4','-bf',str(b),'-q:v','3','-g','6',*options,'-output_ts_offset','0.125',f])
                s,frames,pts=info(a.oracle,f);opts=['-map','0:v','-pix_fmt','yuv420p','-f','rawvideo','pipe:1']
                ref=run([a.oracle,'-v','error','-threads','1','-i',f,'-fps_mode','passthrough',*opts]);size=w*h*3//2
                assert len(ref)==size*len(frames) and len(frames)==18 and pts[0]>0
                row=dict(name=name,file=f.name,input_sha256=sha(f.read_bytes()),width=w,height=h,reference_sha256=sha(ref),profile=s['profile'],
                         pictures=len(pts),source_pts=[str(t) for t in pts],types=[f['pict_type'] for f in frames],passed=False)
                try:
                    raw=run([a.wedeo,'ffmpeg','-i',f,*opts]);wire=f.read_bytes()
                    assert raw==run([a.wedeo,'ffmpeg','-i','pipe:0',*opts],wire)
                    assert len(raw)==len(ref)
                    proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',f]))
                    assert proof['verified'] and proof['decoded_tracks'][0]['picture_sha256']==sha(raw)
                    err=[abs(x-y) for x,y in zip(raw,ref)]
                    peak=[max(err[p:p+size]) for p in range(0,len(err),size)]
                    unequal=[sum(v!=0 for v in err[p:p+size]) for p in range(0,len(err),size)]
                    out=tmp/'check.mkv';run([a.wedeo,'ffmpeg','-y','-copyts','-i',f,'-c:v','ffv1',out])
                    _,_,clock=info(a.oracle,out);clock_ok=len(clock)==len(pts) and all(abs(x-y)<=Fraction(1,2000) for x,y in zip(clock,pts))
                    arch=run([a.oracle,'-v','error','-i',out,'-fps_mode','passthrough',*opts])
                    row.update(exact=raw==ref,peak=peak,unequal=unequal,sha256=sha(raw),file_pipe=True,clock_ok=clock_ok,
                               actual_pts=[str(t) for t in clock],archive_self_exact=arch==raw,
                               passed=clock_ok and arch==raw and max(peak)<=3 and max(unequal)<size*.05)
                except (RuntimeError,AssertionError) as ex:row['error']=str(ex)
                records.append(row);print(f.name,row['passed'],max(row.get('peak',[-1])),max(row.get('unequal',[-1])),row.get('clock_ok'),row.get('error','')[-120:],flush=True)
        # The first packet needs its VOL to decode. Remove only the VOL start code
        # from the configuration while retaining each container sample and its clock.
        original=a.fixtures/'bframes.mp4'
        wire=original.read_bytes()
        damaged=bytearray(wire);where=damaged.index(b'esds');pos=damaged.index(b'\x00\x00\x01\x20',where)
        damaged[pos+3]=0xb2
        # Repeat only for duplicated in-band sequence headers, if any.
        bad=tmp/'missing-vol.mp4';bad.write_bytes(bytes(damaged).replace(b'\x00\x00\x01\x20',b'\x00\x00\x01\xb2'))
        for path,data in ((bad,None),('pipe:0',bad.read_bytes())):
            reject=process([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data)
            assert reject.returncode and not json.loads(reject.stdout or b'{}').get('verified')
            rejections.append(dict(stdin=data is not None,sha256=sha(bad.read_bytes()),error=reject.stderr.decode(errors='replace')[-180:]))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=records,missing_vol=rejections),indent=2)+'\n')
    return not all(r['passed'] for r in records)
if __name__=='__main__':raise SystemExit(main())
