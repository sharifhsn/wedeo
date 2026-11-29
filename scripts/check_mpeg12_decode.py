#!/usr/bin/env python3
"""Compare complete MPEG-1/2 decode through Wedeo's ordinary CLI with independent FFmpeg."""
import argparse, hashlib, json, struct, subprocess
from fractions import Fraction
from pathlib import Path

def run(*args,**kw):
    p=subprocess.run(args,capture_output=True,timeout=80,**kw)
    if p.returncode:raise RuntimeError(f"{args}: {p.stderr.decode(errors='replace')[-600:]}")
    return p.stdout
def sha(b):return hashlib.sha256(b).hexdigest()
def times(probe,f):
    d=json.loads(run(probe,'-v','error','-show_frames','-select_streams','v:0','-show_entries','stream=time_base,pix_fmt,width,height:frame=pts,pict_type','-of','json',f))
    s=d['streams'][0];t=Fraction(s['time_base'])
    return s,[str(int(x['pts'])*t) for x in d['frames']],''.join(x['pict_type'] for x in d['frames'])

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','ffmpeg','ffprobe','generator','fixtures','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.fixtures.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode in (1,2):
        for case,fmt,w,h,gop,bframes in [('b','yuv420p',96,64,8,2),('all-i','yuv420p',82,58,1,0),
                ('long-p','yuv420p',80,60,24,0)]+([('studio','yuv422p',96,64,8,2),('interlaced','yuv420p',80,64,8,2)] if mode==2 else []):
            path=a.fixtures/f'mpeg{mode}-{case}.mkv';n=24
            raw=bytearray()
            for j in range(n):
                for c in range(3):
                    pw=w//2 if c else w;ph=h//2 if c and fmt=='yuv420p' else h
                    for y in range(ph):
                        for x in range(pw):raw.append((19*x+7*y+j*23+c*53+(x*y)//8)%256)
            opts=['-vf','setfield=tff','-flags','+ildct+ilme'] if case=='interlaced' else []
            run(a.generator,'-v','error','-y','-f','rawvideo','-pix_fmt',fmt,'-s',f'{w}x{h}','-r','25','-i','pipe:0',*opts,
                '-c:v',f'mpeg{mode}video','-threads','1','-bf',str(bframes),'-g',str(gop),'-output_ts_offset','0.32',path,input=bytes(raw))
            stream,expected_time,types=times(a.ffprobe,path)
            assert len(expected_time)==n and Fraction(expected_time[0])!=0
            if bframes:assert 'B' in types
            elementary=path.with_suffix(f'.m{mode}v')
            run(a.generator,'-v','quiet','-y','-i',path,'-c:v','copy','-f',f'mpeg{mode}video',elementary)
            def decode(f):return run(a.ffmpeg,'-v','error','-threads','1','-i',f,'-fps_mode','passthrough','-pix_fmt',fmt,'-f','rawvideo','pipe:1')
            reference=decode(path); size=len(raw)//n
            dest=path.with_suffix('.lossless.mkv')
            run(a.wedeo,'ffmpeg','-y','-copyts','-i',path,'-c:v','ffv1','-an',dest)
            actual=decode(dest);after,actual_time,_=times(a.ffprobe,dest)
            assert len(actual)==len(reference)==len(raw)
            peaks=[];counts=[]
            for k in range(n):
                start=k*size;end=start+size
                errors=[abs(x-y) for x,y in zip(reference[start:end],actual[start:end])]
                peaks.append(max(errors));counts.append(sum(v!=0 for v in errors))
            picture_hash=sha(actual)
            shapes=True
            for f in (path,elementary):
                for arg,data in [(f,None),('pipe:0',f.read_bytes())]:
                    report=json.loads(run(a.wedeo,'inspect','--verify','--picture-hash','--json',arg,input=data))
                    track=report['decoded_tracks'][0]
                    shapes &= report['verified'] and track['video_pictures']==n and track['picture_sha256']==picture_hash
                meta=json.loads(run(a.wedeo,'ffprobe','-show_streams','-of','json',f))['streams'][0]
                shapes &= all(meta[k]==stream[k] for k in ('width','height','pix_fmt'))
            passed=bool(shapes and actual_time==expected_time and actual==reference)
            rows.append(dict(file=path.name,pass_gate=passed,frame_bytes=size,format=fmt,reference=sha(reference),actual=picture_hash,
                exact=actual==reference,types=types,max_error_by_picture=peaks,differing_by_picture=counts,source_time=expected_time,
                actual_time=actual_time,inputs_agree=shapes))
            print(path.name,passed,'peak',max(peaks),'largest differing fraction',round(max(counts)/size,4),'PTS',actual_time==expected_time,'inputs',shapes,flush=True)
            a.receipt.write_text(json.dumps(rows,indent=2)+'\n')
    invalid=a.fixtures/'no-picture.m2v'
    invalid.write_bytes(bytes.fromhex('000001b306004013ffffe018000001000008'))
    rejected=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',invalid],capture_output=True)
    assert rejected.returncode and (not rejected.stdout or not json.loads(rejected.stdout)['verified'])
    a.receipt.write_text(json.dumps(dict(cases=rows,unconfigured_rejected=True),indent=2)+'\n')
    assert len(rows)==8 and all(r['pass_gate'] for r in rows)
if __name__=='__main__':main()
