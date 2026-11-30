#!/usr/bin/env python3
"""Check QOI and Targa through actual CLI files and pipes, including storage order."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def run(args, data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=30)
    if p.returncode:
        raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-240:]}')
    return p.stdout


def sha(b):
    return hashlib.sha256(b).hexdigest()


def targa(w,h,pixels,orientation,interleave):
    top=bool(orientation&32)
    right=bool(orientation&16)
    out=bytearray(struct.pack('<BBBHHBHHHHBB',0,0,2,0,0,0,0,0,w,h,32,orientation+8+{1:0,2:64,4:128}[interleave]))
    for phase in range(interleave):
        for line in range(phase,h,interleave):
            y=line if top else h-1-line
            for col in range(w):
                x=w-1-col if right else col
                r,g,b,a=pixels[(y*w+x)*4:(y*w+x+1)*4]
                out.extend((b,g,r,a))
    return bytes(out)


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','receipt'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    rows,negative=[],[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for w,h in ((19,13),(24,16)):
            rgba=bytes(v for y in range(h) for x in range(w) for v in
                       (17*(x//3)%256,23*y%256,(x//3*37+y*29)%256,[0,7,128,255][(x//3+y)%4]))
            for fmt,codec in (('qoi','qoi'),('tga','targa')):
                for channels in (3,4):
                    pix='rgb24' if channels==3 else 'rgba'
                    rgb=b''.join(rgba[i:i+3] for i in range(0,len(rgba),4))
                    input_pixels=rgb if channels==3 else rgba
                    src=d/('in.'+fmt)
                    encode=[a.oracle,'-y','-v','error','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt',pix,'-i','pipe:0',
                            '-frames:v','1','-c:v',codec,'-f','image2',src]
                    run(encode,input_pixels)
                    data=src.read_bytes()
                    if fmt=='qoi':assert data[:4]==b'qoif' and data[12]==channels
                    else:assert data[2]==10 and data[16]==channels*8
                    ref=run([a.oracle,'-v','error','-i',src,'-frames:v','1','-pix_fmt','rgba','-f','rawvideo','pipe:1'])
                    expected=rgba if channels==4 else b''.join(rgb[i:i+3]+b'\xff' for i in range(0,len(rgb),3))
                    assert ref==expected
                    for pipe in (False,True):
                        path,stdin=('pipe:0',data) if pipe else (src,None)
                        args=[a.wedeo,'frame-image',*(['--from','tga'] if fmt=='tga' and pipe else [])]
                        got=run([*args,'--to','rgba8',path],stdin)
                        assert got==ref
                        output=run([*args,'--to',fmt,path],stdin)
                        dst=d/('out.'+fmt);dst.write_bytes(output)
                        if fmt=='tga':assert output[2]==10 and output.endswith(b'TRUEVISION-XFILE.\0')
                        assert run([a.oracle,'-v','error','-i',dst,'-frames:v','1','-pix_fmt','rgba','-f','rawvideo','pipe:1'])==ref
                        assert run([a.wedeo,'frame-image','--to','rgba8','pipe:0'],output)==ref
                        assert run([a.wedeo,'frame-rgb24',dst])==rgb
                        rows.append(dict(format=fmt,channels=channels,pipe=pipe,width=w,height=h,
                                         source_sha256=sha(data),pixels_sha256=sha(got),encoded_sha256=sha(output)))
                    dam=data[:len(data)//2]
                    pbad=subprocess.run([a.wedeo,'frame-image',*(['--from','tga'] if fmt=='tga' else []),'--to','rgba8','pipe:0'],
                                        input=dam,capture_output=True,timeout=30)
                    assert pbad.returncode and not pbad.stdout
                    negative.append(dict(format=fmt,channels=channels,width=w,error=pbad.stderr.decode().strip()))
            for orient in (0,16,32,48):
                for step in (1,2,4):
                    data=targa(w,h,rgba,orient,step)
                    src=d/'legacy.tga';src.write_bytes(data)
                    ref=run([a.oracle,'-v','error','-i',src,'-pix_fmt','rgba','-f','rawvideo','pipe:1'])
                    assert ref==rgba,(w,h,orient,step)
                    for pipe in (False,True):
                        args=[a.wedeo,'frame-image',*(['--from','tga'] if pipe else []),'--to','rgba8','pipe:0' if pipe else src]
                        got=run(args,data if pipe else None)
                        assert got==ref,(w,h,orient,step,pipe)
                        rows.append(dict(format='tga',storage='legacy',orientation=orient,step=step,pipe=pipe,
                                         width=w,height=h,source_sha256=sha(data),pixels_sha256=sha(got)))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(a.oracle.read_bytes()),
                                         cases=rows,rejected=negative),indent=2)+'\n')
    print(len(rows),'file/pipe paths and',len(negative),'truncation controls')


if __name__=='__main__':
    main()
