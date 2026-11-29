#!/usr/bin/env python3
"""Compare tight RGB rows on stdin/stdout with independent FFmpeg rawvideo output."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from check_raw_video import frame_bytes

def main():
    parser=argparse.ArgumentParser()
    for k in ('ffmpeg','wedeo','receipt'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--edges',action='store_true')
    parser.add_argument('--packed', action='store_true', help='exercise the other packed output byte orders')
    a=parser.parse_args()
    formats=('rgb24','bgr24','rgba','bgra','argb','abgr','gbrp','gbrap','gbrp10le','gbrap12le','gbrp16le','yuv420p','yuva420p','yuv422p10le','yuv444p16le','gray')
    records=[]
    for fmt in formats:
        for width,height in ((46,32),(43,31)):
            n=frame_bytes(fmt,width,height)*2
            data=bytes(((x*41+x//11*93+x//width*7) ^ (x//7))&255 for x in range(n))
            if fmt.endswith('le'):
                bits=10 if '10le' in fmt else 12 if '12le' in fmt else 16
                data=b''.join(((i*719+i//7*199) % (1<<bits)).to_bytes(2,'little') for i in range(n//2))
            inputs=['-f','rawvideo','-video_size',f'{width}x{height}','-pixel_format',fmt,'-framerate','24','-i','pipe:0']
            targets = ('bgr24','rgba','argb','abgr') if a.packed else ('rgb24','bgra','gbrp10le','gbrap16le','yuv420p','yuva422p12le')
            for target in targets:
                tests=[(31,21,'bicubic'),(60,44,'bicubic'),(24,18,'bicubic')]
                if a.edges:
                    tests.extend([(width,height,'bicubic'),(60,height,'bilinear'),(24,18,'neighbor'),(24,18,'lanczos+accurate_rnd'),(24,18,'bicubic+bitexact')])
                for dw,dh,alg in tests:
                    opts=[*inputs,'-map','0:v:0','-vf',f'scale={dw}:{dh}:flags={alg}','-pix_fmt',target,'-c:v','rawvideo','-f','rawvideo','pipe:1']
                    q=subprocess.run([a.ffmpeg,'-v','error','-threads','1',*opts],input=data,capture_output=True,timeout=30)
                    p=subprocess.run([a.wedeo,'ffmpeg',*opts],input=data,capture_output=True,timeout=30)
                    want=frame_bytes(target,dw,dh)*2
                    equal=p.returncode==q.returncode==0 and p.stdout==q.stdout and len(q.stdout)==want
                    row=dict(source=fmt,target=target,src=[width,height],dst=[dw,dh],flags=alg,exact=equal,
                             sha256=hashlib.sha256(p.stdout).hexdigest(),reference_sha256=hashlib.sha256(q.stdout).hexdigest(),bytes=len(p.stdout))
                    if fmt=='gbrp16le' and target=='gbrap16le' and (width,height)==(dw,dh):
                        frame_size=width*height*6
                        original=b''.join(data[i:i+frame_size] + b'\xff'*(width*height*2) for i in range(0,len(data),frame_size))
                        row['original_with_opaque_alpha_sha256']=hashlib.sha256(original).hexdigest()
                        row['source_preserved']=p.returncode==0 and p.stdout==original
                        prefix_matches = all(
                            q.stdout[start:start+width] == original[start:start+width]
                            for frame in range(2) for plane in range(3) for y in range(height)
                            for start in [(frame*4*height+plane*height+y)*2*width]
                        )
                        row['reference_short_copy'] = q.returncode==0 and len(q.stdout)==len(original) and prefix_matches and q.stdout!=original
                    if not equal:
                        row.update(actual_error=p.stderr.decode(errors='replace')[-150:] if p.returncode else '',
                                   oracle_error=q.stderr.decode(errors='replace')[-150:] if q.returncode else '',
                                   byte_differences=sum(x!=y for x,y in zip(p.stdout,q.stdout)))
                    records.append(row)
        print(fmt,sum(r['exact'] for r in records if r['source']==fmt),'of',sum(r['source']==fmt for r in records),flush=True)
    a.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(a.wedeo.read_bytes()).hexdigest(),cases=records),indent=2)+'\n')
    return not all(r['exact'] or (r.get('source_preserved') and r.get('reference_short_copy')) for r in records)

if __name__=='__main__':raise SystemExit(main())
