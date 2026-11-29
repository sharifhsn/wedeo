#!/usr/bin/env python3
"""Compare Annex B packet copy with the exact FFmpeg filter output, then decode the result."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from check_hevc_encode import as_bytes, inspect_packets, run


def ebml(tag, body):
    ident=tag.to_bytes((tag.bit_length()+7)//8,"big")
    size=len(body)
    width=next(n for n in range(1,9) if size < (1<<(7*n))-1)
    return ident + (size | 1<<(7*width)).to_bytes(width,"big") + body


def uint(tag, value):
    return ebml(tag,value.to_bytes(max(1,(value.bit_length()+7)//8),"big"))


def matroska(config, packets):
    head=ebml(0x1a45dfa3,uint(0x4286,1)+uint(0x42f7,1)+uint(0x42f2,4)+uint(0x42f3,8)
              +ebml(0x4282,b"matroska")+uint(0x4287,4)+uint(0x4285,2))
    info=ebml(0x1549a966,uint(0x2ad7b1,1000000)+ebml(0x4d80,b"Wedeo reference test")+ebml(0x5741,b"Wedeo reference test"))
    track=ebml(0xae,uint(0xd7,1)+uint(0x73c5,1)+uint(0x83,1)+ebml(0x86,b"V_MPEGH/ISO/HEVC")
               +ebml(0x63a2,config)+uint(0x23e383,40000000)+ebml(0xe0,uint(0xb0,32)+uint(0xba,32)))
    blocks=b"".join(ebml(0xa3,b"\x81"+(40*i).to_bytes(2,"big")+bytes([128 if key else 0])+coded)
                    for i,(key,coded) in enumerate(packets))
    return head+ebml(0x18538067,info+ebml(0x1654ae6b,track)+ebml(0x1f43b675,uint(0xe7,0)+blocks))


def nal_units(data):
    while data:
        n=int.from_bytes(data[:4],"big")
        assert 2<=n<=len(data)-4
        yield data[4:4+n]
        data=data[4+n:]


def sliced_fixture(template, mode, width):
    h=bytearray(as_bytes(template["streams"][0]["extradata"]))
    h[21]=h[21]&252 | (width-1)
    pos=23
    sets={}
    for _ in range(h[22]):
        t=h[pos]&63
        assert int.from_bytes(h[pos+1:pos+3],"big")==1
        n=int.from_bytes(h[pos+3:pos+5],"big")
        sets[t]=bytes(h[pos+5:pos+5+n]);pos+=5+n
    assert set(sets)=={32,33,34} and pos==len(h)
    for t in (39,40):
        unit=bytes([t<<1,1,5,17])+b"wedeo-test-frame"+b"!"+b"\x80"
        sets[t]=unit
        h.extend(bytes([128+t,0,1])+len(unit).to_bytes(2,"big")+unit)
        h[22]+=1
    packets=[]
    for pkt in template["packets"]:
        key="K" in pkt["flags"]
        prefix=([b"\x46\x01\x10"]+[sets[t] for t in mode]) if key else []
        units=prefix+list(nal_units(as_bytes(pkt["data"])))
        coded=b"".join(len(u).to_bytes(width,"big")+u for u in units)
        packets.append((key,coded))
    return bytes(h),packets


def compare(a,src,raw,group):
    opts=["-map","0:v:0","-c:v","copy","-f","hevc","pipe:1"]
    expected=run(a.ffmpeg,"-v","error","-i",src,*opts)
    for path,wire in ((src,None),("pipe:0",src.read_bytes())):
        got=run(a.wedeo,"ffmpeg","-i",path,*opts,data=wire)
        assert got==expected,(src,group,len(expected),len(got))
    raw.write_bytes(expected)
    planes=run(a.ffmpeg,"-v","error","-threads","1","-f","hevc","-i",raw,
               "-fps_mode","passthrough","-threads","1","-f","rawvideo","pipe:1")
    ref=hashlib.sha256(planes).hexdigest()
    proof=json.loads(run(a.wedeo,"inspect","--verify","--picture-hash","--json",raw))
    assert proof["verified"] and proof["decoded_tracks"][0]["picture_sha256"]==ref
    return dict(name=group,bytes=len(expected),sha256=hashlib.sha256(expected).hexdigest(),
                pictures=proof["decoded_tracks"][0]["video_pictures"],pixel_sha256=ref,file_and_pipe=True)


def main():
    p=argparse.ArgumentParser()
    for opt in ("wedeo","ffmpeg","ffprobe","generator","foreign","receipt"):
        p.add_argument("--"+opt,type=Path,required=True)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);source=base/"source.mkv"
        run(a.generator,"-v","error","-y","-f","lavfi","-i","color=c=navy:s=32x32:r=25","-frames:v","9","-threads","1","-c:v","ffv1",source)
        rows=[];raw=base/"output.h265"
        for ext in ("mp4","mkv"):
            src=base/("coded."+ext)
            run(a.wedeo,"ffmpeg","-i",source,"-c:v","hevc","-g","3",src)
            rows.append(compare(a,src,raw,"native-"+ext))
        template=inspect_packets(a.ffprobe,base/"coded.mp4")
        rows.append(compare(a,a.foreign,raw,"foreign-mp4"))
        for width in (1,2,4):
            for i,mode in enumerate(((),(32,33,34),(33,),(34,33),(39,33,34),(32,39,34,40))):
                cfg,packets=sliced_fixture(template,mode,width)
                src=base/"input.mkv";src.write_bytes(matroska(cfg,packets))
                rows.append(compare(a,src,raw,f"len-{width}-order-{i}"))
        wire=raw.read_bytes()
        copied=run(a.wedeo,"ffmpeg","-i","pipe:0","-c:v","copy","-f","hevc","pipe:1",data=wire)
        assert copied==wire
        native=run(a.wedeo,"ffmpeg","-i",source,"-c:v","hevc","-g","3","-f","hevc","pipe:1")
        assert native==run(a.ffmpeg,"-v","error","-i",base/"coded.mp4","-c","copy","-f","hevc","pipe:1")
        bad=base/"bad.mkv";bad.write_bytes(matroska(cfg,[(True,b"\x00\x00\x04\x00\x26\x01")]))
        r=subprocess.run([a.wedeo,"ffmpeg","-i",bad,"-c","copy","-f","hevc","pipe:1"],capture_output=True)
        assert r.returncode and not r.stdout
    a.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(a.wedeo.read_bytes()).hexdigest(),
                                         cases=rows,raw_passthrough=True,raw_encode=True,invalid_rejected=True),indent=2)+"\n")
    print(len(rows),"byte-identical packet-copy outputs plus elementary encode and passthrough")


if __name__=="__main__":
    main()
