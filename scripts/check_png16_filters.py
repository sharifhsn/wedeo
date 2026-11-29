#!/usr/bin/env python3
"""Verify native 16-bit PNG unfiltering, pass order and transparent colors with FFmpeg."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

PASSES = [(0,0,8,8), (4,0,8,8), (0,4,4,8), (2,0,4,4), (0,2,2,4), (1,0,2,2), (0,1,1,2)]

def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

def predict(filter_type, left, above, corner):
    if filter_type == 0: return 0
    if filter_type == 1: return left
    if filter_type == 2: return above
    if filter_type == 3: return (left+above)//2
    p = left+above-corner
    return min((left, above, corner), key=lambda x: abs(x-p))

def create(width, height, channels, interlace, keyed):
    kind = {1:0, 2:4, 3:2, 4:6}[channels]
    colors=[]
    for i in range(width*height):
        color=tuple((i*1187 + c*9709 + (i//5)*149 + 3)&65535 for c in range(channels))
        colors.append(tuple(18437+c for c in range(channels)) if keyed and i%13==0 else color)
    stream=bytearray()
    for x0,y0,dx,dy in PASSES if interlace else [(0,0,1,1)]:
        xs=range(x0,width,dx)
        if not xs: continue
        prev=bytes(len(xs)*channels*2)
        for line,y in enumerate(range(y0,height,dy)):
            row=b''.join(struct.pack('>'+'H'*channels,*colors[y*width+x]) for x in xs)
            step=2*channels
            flt=(line+x0+y0)%5
            stream.append(flt)
            for i,value in enumerate(row):
                ref=predict(flt, row[i-step] if i>=step else 0, prev[i], prev[i-step] if i>=step else 0)
                stream.append((value-ref)&255)
            prev=row
    data=zlib.compress(stream)
    key=struct.pack('>'+'H'*channels, *colors[0]) if keyed else None
    png=(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,16,kind,0,0,int(interlace)))+
         (chunk(b'tRNS',key) if keyed else b'')+
         b''.join(chunk(b'IDAT',data[i:i+61]) for i in range(0,len(data),61))+chunk(b'IEND',b''))
    rgba=[]
    native=[]
    for v in colors:
        a=v[-1] if channels in (2,4) else 0 if keyed and v==colors[0] else 65535
        rgba.extend((v[0],)*3 if channels<=2 else v[:3]); rgba.append(a)
        native.extend(v)
        if keyed: native.append(a)
    return png, struct.pack('<'+'H'*len(rgba),*rgba), struct.pack('<'+'H'*len(native),*native)

def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','oracle','receipt'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    sha=lambda data:hashlib.sha256(data).hexdigest()
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/'reference.png'
        for channels in range(1,5):
            for interlace in (False,True):
                for keyed in ([False,True] if channels in (1,3) else [False]):
                    for w,h in ((7,5),(34,21)):
                        png,rgba,native=create(w,h,channels,interlace,keyed)
                        file.write_bytes(png)
                        fmt={1:'gray16le',2:'ya16le',3:'rgb48le',4:'rgba64le'}[channels+int(keyed)]
                        ref=subprocess.check_output([a.oracle,'-v','error','-i',file,'-frames:v','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1'])
                        assert ref==native,(channels,interlace,keyed,'reference source')
                        observed=[]
                        for path,data in ((file,None),('pipe:0',png)):
                            cmd=[a.wedeo,'frame-image','--to','rgba64le',path]
                            got=subprocess.run(cmd,input=data,capture_output=True,timeout=15)
                            observed.append(dict(code=got.returncode,sha256=sha(got.stdout),exact=got.returncode==0 and got.stdout==rgba))
                        rows.append(dict(width=w,height=h,channels=channels,adam7=interlace,trns=keyed,input_sha256=sha(png),
                                         ffmpeg_native_sha256=sha(ref),expected_rgba64le_sha256=sha(rgba),file_and_pipe=observed))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows),indent=2)+'\n')
    assert all(e['exact'] for r in rows for e in r['file_and_pipe'])
    print(len(rows),'independent PNGs passed file and stdin')

if __name__=='__main__':main()
