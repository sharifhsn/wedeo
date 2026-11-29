#!/usr/bin/env python3
"""Independent libvpx inputs. Require Wedeo's default CLI to reproduce every FFmpeg picture byte."""
import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

def run(*cmd, **kw):
    return subprocess.run(cmd, capture_output=True, check=True, **kw).stdout

def generate(path, ff, fmt, profile, w, h, depth, sub):
    raw=bytearray()
    sx,sy={'420':(1,1),'422':(1,0),'444':(0,0)}[sub]
    for k in range(15):
        for plane in range(3):
            width=(w+(1<<sx)-1)>>sx if plane else w
            height=(h+(1<<sy)-1)>>sy if plane else h
            for y in range(height):
                for x in range(width):
                    value=(x*19+y*11+k*53+plane*171+((x+k)^(y*3)))% (1<<depth)
                    raw.extend(struct.pack('<H',value))
    run(ff,'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt',fmt,'-s',f'{w}x{h}',
        '-r','24000/1001','-i','pipe:0','-c:v','libvpx-vp9','-threads','1','-g','6','-crf','28',
        '-b:v','0','-profile:v',str(profile),path,input=raw)

def check(a, root):
    results=[]
    for depth in (10,12):
        for sub in ('420','422','444'):
            fmt=f'yuv{sub}p{depth}le'
            w,h=83,57
            ivf=root/f'{fmt}.ivf'
            webm=ivf.with_suffix('.webm')
            generate(ivf,a.generator,fmt,2 if sub=='420' else 3,w,h,depth,sub)
            run(a.generator,'-v','error','-y','-i',ivf,'-c','copy',webm)
            for path in (ivf,webm):
                info=json.loads(run(a.ffprobe,'-v','error','-count_frames','-show_entries',
                    'stream=width,height,pix_fmt,nb_read_frames','-of','json',path))['streams'][0]
                assert (info['width'],info['height'],info['pix_fmt'],int(info['nb_read_frames']))==(w,h,fmt,15)
                raw=run(a.ffmpeg,'-v','error','-i',path,'-threads','1','-fps_mode','passthrough',
                    '-f','rawvideo','-pix_fmt',fmt,'pipe:1')
                low_bits=sum(bool(x&((1<<(depth-8))-1)) for (x,) in struct.iter_unpack('<H',raw))
                assert low_bits>1000
                report=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],capture_output=True)
                data=json.loads(report.stdout) if report.stdout else {}
                track=next(iter(data.get('decoded_tracks',[])),{})
                reference=hashlib.sha256(raw).hexdigest()
                meta=json.loads(run(a.wedeo,'ffprobe','-show_streams','-of','json',path))['streams'][0]
                pipe=json.loads(run(a.wedeo,'inspect','--verify','--picture-hash','--json','pipe:0',input=path.read_bytes()))
                pipe_track=pipe['decoded_tracks'][0]
                pipe_exact=pipe['verified'] and pipe_track.get('picture_sha256')==reference and pipe_track.get('video_pictures')==15
                success=pipe_exact and meta.get('pix_fmt')==fmt and report.returncode==0 and data.get('verified') and track.get('video_pictures')==15 and track.get('picture_sha256')==reference
                results.append(dict(file=path.name,fmt=fmt,reported=meta.get('pix_fmt'),pipe_exact=pipe_exact,reference=reference,track=track,low_bits_present=low_bits,
                    passed=bool(success),diagnostic=report.stderr.decode(errors='replace')[-400:]))
    # Damage the first keyframe's VP9 sync code while keeping the container and packet sizes valid.
    data=bytearray((root/'yuv420p12le.ivf').read_bytes()); data[45]^=255
    bad=root/'damaged.ivf';bad.write_bytes(data)
    reject=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',bad],capture_output=True)
    assert reject.returncode and (not reject.stdout or not json.loads(reject.stdout)['verified'])
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('wedeo','ffmpeg','ffprobe','generator','fixtures','receipt'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();a.fixtures.mkdir(parents=True,exist_ok=True)
    rows=check(a,a.fixtures)
    a.receipt.write_text(json.dumps(dict(cases=rows,invalid_rejected=True),indent=2)+'\n')
    for r in rows:
        print(r['file'],r['passed'],r['diagnostic'])
    raise SystemExit(not all(r['passed'] for r in rows))
