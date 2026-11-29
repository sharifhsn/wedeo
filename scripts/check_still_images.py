#!/usr/bin/env python3
"""Exercise frame-image as a process and independently decode the files it produces."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def run(args, **kwargs):
    p = subprocess.run([str(x) for x in args], capture_output=True, **kwargs)
    if p.returncode:
        raise RuntimeError(f"{args}: {p.stderr.decode(errors='replace')[-900:]}")
    return p.stdout


def check(wedeo, oracle, generator, root):
    receipts = []
    for w, h in ((19, 13), (32, 18)):
        for fmt, codec in (('bmp','bmp'), ('tiff','tiff'), ('gif','gif'), ('webp','libwebp'), ('jpeg','mjpeg')):
            # Limited palette for GIF. Other lossless formats exercise partial alpha as well.
            pixels = bytearray()
            for y in range(h):
                for x in range(w):
                    if fmt == 'gif':
                        pixels.extend(((x%3)*120,(y%3)*120,0,255))
                    elif fmt == 'jpeg':
                        pixels.extend(((x*5+y*2)%256,(x*5+y*2)%256,(x*5+y*2)%256,255))
                    else:
                        pixels.extend((x*7%256,y*13%256,(x*3+y*7)%256, (x+y)*9%255+1))
            base = root / f'{fmt}-{w}'
            src = base.with_suffix('.'+fmt)
            gen = generator if fmt == 'webp' else oracle
            run([gen,'-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{w}x{h}','-i','pipe:0','-frames:v','1','-threads','1','-c:v',codec,*(['-lossless','1'] if fmt=='webp' else []),'-f','image2',src],input=bytes(pixels))
            def rgba(path):
                return run([oracle,'-v','error','-threads','1','-i',path,'-frames:v','1','-threads','1','-f','rawvideo','-pix_fmt','rgba','pipe:1'])
            ref=rgba(src)
            input_pixels=run([wedeo,'frame-image','--to','rgba8',src])
            if len(ref)!=w*h*4 or len(input_pixels)!=len(ref):
                raise ValueError('wrong dimensions or truncated pixels')
            out=base.with_suffix('.out.'+fmt)
            out.write_bytes(run([wedeo,'frame-image','--to',fmt,src]))
            decoded=rgba(out)
            if len(decoded)!=len(ref):
                raise ValueError('wrong output dimensions')
            for direction,a,b in [('read',input_pixels,ref),('write',decoded,input_pixels)]:
                peak=max(abs(x-y) for x,y in zip(a,b))
                mse=sum((x-y)**2 for x,y in zip(a,b))/len(a)
                # Grayscale JPEG inputs isolate IDCT/quantization from chroma upsampling.
                passed = (peak <= 4 and mse <= 2.0) if fmt=='jpeg' else peak==0
                receipts.append(dict(format=fmt,direction=direction,width=w,height=h,peak=peak,
                    mse=mse,passed=passed,actual=hashlib.sha256(a).hexdigest(),expected=hashlib.sha256(b).hexdigest()))
    # FFmpeg treats all-zero BI_RGB reserved bytes as opaque; mixed alpha is retained.
    import struct
    w,h=7,5
    for bottom_up in (False,True):
        for mode in ('reserved','mixed'):
            logical=[bytes((x*11,y*19,31,0 if mode=='reserved' or x==0 else 97)) for y in range(h) for x in range(w)]
            rows=[b''.join(logical[y*w:(y+1)*w]) for y in range(h)]
            payload=b''.join(reversed(rows) if bottom_up else rows)
            header=b'BM'+struct.pack('<IHHI',54+len(payload),0,0,54)+struct.pack('<IiiHHIIiiII',40,w,h if bottom_up else -h,1,32,0,len(payload),0,0,0,0)
            path=root/f'bmp-{bottom_up}-{mode}.bmp'
            path.write_bytes(header+payload)
            expected=rgba(path)
            actual=run([wedeo,'frame-image','--to','rgba8',path])
            receipts.append(dict(case=path.name,passed=actual==expected and len(expected)==w*h*4))
    for name,buf in [('empty',b''),('truncated-bmp',b'BM'+bytes(12)),('truncated-tiff',b'II*\x00')]:
        path=root/name;path.write_bytes(buf)
        p=subprocess.run([wedeo,'frame-image','--to','rgba8',path],capture_output=True)
        receipts.append(dict(case=name,passed=p.returncode!=0 and not p.stdout))
    return receipts


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--wedeo',required=True);ap.add_argument('--ffmpeg',required=True)
    ap.add_argument('--webp-generator',required=True)
    ap.add_argument('--receipt',type=Path,required=True)
    args=ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        cases=check(args.wedeo,args.ffmpeg,args.webp_generator,Path(d))
    args.receipt.write_text(json.dumps(cases,indent=2)+'\n')
    failed=[x for x in cases if not x['passed']]
    print(f'{len(cases)-len(failed)}/{len(cases)} passed',[(x.get('format'),x.get('direction'),x.get('peak')) for x in failed])
    raise SystemExit(bool(failed))
