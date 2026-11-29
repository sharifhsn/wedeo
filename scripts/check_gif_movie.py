#!/usr/bin/env python3
"""Compare finite GIF packet clocks, rendered canvases, seeks and lossless movie exports."""
import argparse
from fractions import Fraction
import hashlib
import json
import re
from pathlib import Path
import struct
import subprocess
import tempfile

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(cmd,data=None):
    p=subprocess.run(cmd,input=data,capture_output=True,timeout=30)
    if p.returncode:raise RuntimeError(f'{cmd}: {p.stderr[-300:]}')
    return p.stdout

def synthetic(w,h,global_table,transparent):
    table=bytes([200,30,91, 20,140,220, 44,92,9, 90,88,224])
    out=bytearray(b'GIF89a'+struct.pack('<HHBBB',w,h,0x81 if global_table else 0,2,0))
    if global_table:out.extend(table)
    out.extend(b'\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00')
    positions=[]
    for n,(dx,dy,width,height,disposal,delay) in enumerate([
        (1,1,w-2,h-2,1,0),(0,0,w//2,h,3,1),(2,3,w-4,h-4,2,33),(0,0,w,h,1,5),(3,0,w-3,h-1,0,17)
    ]):
        local=not global_table or n%2
        interlace=n in (0,2,4)
        out.extend(b'\x21\xf9\x04'+struct.pack('<BHB',disposal*4+int(transparent),delay,1)+b'\0')
        out.extend(b'\x2c'+struct.pack('<HHHHB',dx,dy,width,height,(0x81 if local else 0)|(0x40 if interlace else 0)))
        if local:out.extend(bytes((x+13*n)&255 for x in table))
        order=[y for start,step in [(0,8),(4,8),(2,4),(1,2)] for y in range(start,height,step)] if interlace else range(height)
        codes=[v for y in order for x in range(width) for v in (4,(x+3*y+n)%4)]+[5]
        packed=bytearray();acc=0;bits=0
        for code in codes:
            acc |= code << bits;bits+=3
            if bits>=8:packed.append(acc&255);acc>>=8;bits-=8
        if bits:packed.append(acc)
        out.append(2)
        for j in range(0,len(packed),89):
            part=packed[j:j+89];out.append(len(part));out.extend(part)
        out.append(0);positions.append(len(out))
    out.append(0x3b)
    return bytes(out),positions

def main():
    ap=argparse.ArgumentParser()
    for k in ('wedeo','oracle','archive-oracle','motion','receipt'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--durations',action='store_true',help='also require explicit Matroska hold durations')
    a=ap.parse_args()
    probe=a.oracle.with_name('ffprobe')
    pkt=['-show_packets','-show_entries','packet=pts,dts,duration,size,pos,flags,data_hash','-show_data_hash','sha256','-of','json']
    sources={'moving-testsrc':a.motion.read_bytes()}
    for gl in (False,True):
        for tr in (False,True):
            sources[f'global-{int(gl)}-trans-{int(tr)}']=synthetic(23,15,gl,tr)[0]
    b,bounds=synthetic(23,15,True,False)
    single=b[:bounds[0]]+b'\x3b'
    sources['single']=single
    # These authored LZW streams contain no extension marker in their payload.
    for name,data in [('static-87a',single),('implicit-delay',b)]:
        controls=list(re.finditer(b'\x21\xf9\x04....\x00',data,re.S))
        assert len(controls)==(1 if name=='static-87a' else 5)
        sources[name]=re.sub(b'\x21\xf9\x04....\x00',b'',data,flags=re.S).replace(b'GIF89a',b'GIF87a')
    rows=[]
    with tempfile.TemporaryDirectory() as temp:
        src=Path(temp)/'input.gif';archive=Path(temp)/'movie.mkv'
        for name,b in sources.items():
            src.write_bytes(b)
            p=json.loads(run([probe,'-v','error',*pkt,src]))['packets']
            pixels=['-map','0:v:0','-pix_fmt','bgra','-c:v','rawvideo','-f','rawvideo','pipe:1']
            ref=run([a.oracle,'-v','error','-i',src,'-fps_mode','passthrough',*pixels])
            checks=[]
            for path,data in [(src,None),('pipe:0',b)]:
                raw=run([a.wedeo,'ffmpeg','-i',path,*pixels],data)
                wp=json.loads(run([a.wedeo,'ffprobe','-f','gif',*pkt,path],data))['packets']
                assert raw==ref,(name,path,'pictures')
                assert len(p)==len(wp)
                for index,(ff,wd) in enumerate(zip(p,wp)):
                    assert all(ff[k]==wd[k] for k in ('pts','dts','duration','flags','pos')),(name,index,ff,wd)
                    pos=int(ff['pos']);length=int(ff['size']);packet=b[pos:pos+length]
                    assert ff['data_hash']=='SHA256:'+sha(packet)
                    # FFmpeg appends the container trailer to the last picture.
                    # Wedeo can return its complete image on an unclosed pipe.
                    if index==len(p)-1 and packet.endswith(b'\x3b'):packet=packet[:-1]
                    assert int(wd['size'])==len(packet) and wd['data_hash']=='SHA256:'+sha(packet)
                checks.append(sha(raw))
            run([a.wedeo,'ffmpeg','-y','-copyts','-i',src,'-c:v','ffv1',archive])
            copy=run([a.archive_oracle,'-v','error','-i',archive,'-fps_mode','passthrough',*pixels])
            assert copy==ref,(name,'archive')
            streams=json.loads(run([a.archive_oracle.with_name('ffprobe'),'-v','error','-show_frames','-show_entries','frame=pts,duration:stream=time_base','-of','json',archive]))
            actual=[Fraction(f['pts'])*Fraction(streams['streams'][0]['time_base']) for f in streams['frames']]
            expected=[Fraction(f['pts'],100) for f in p]
            durations=[str(f['duration']*Fraction(streams['streams'][0]['time_base'])) if 'duration' in f else None for f in streams['frames']]
            if a.durations:
                assert durations==[str(Fraction(f['duration'],100)) for f in p],(name,'FFV1 picture durations',durations)
            assert actual==expected,(name,'archive clocks',actual,expected)
            fields='stream=codec_name,width,height,pix_fmt,time_base,avg_frame_rate,duration_ts,nb_frames'
            meta=['-show_entries',fields,'-of','json']
            native_info=json.loads(run([a.wedeo,'ffprobe',*meta,src]))['streams']
            oracle_info=json.loads(run([probe,'-v','error',*meta,src]))['streams']
            assert native_info==oracle_info,(name,native_info,oracle_info)
            seeks=[]
            for clock in ('0.06','0.29','0.57','1.17'):
                opts=['-ss',clock,'-i',src,'-frames:v','2','-fps_mode','passthrough',*pixels]
                cut=run([a.wedeo,'ffmpeg',*opts])
                assert cut==run([a.oracle,'-v','error',*opts]),(name,clock)
                seeks.append(dict(seconds=clock,bytes=len(cut),sha256=sha(cut)))
            rows.append(dict(name=name,input_sha256=sha(b),oracle_sha256=sha(ref),file_and_pipe=checks,archive_sha256=sha(copy),
                             stream=native_info[0],seeks=seeks,archive_durations=durations,pictures=len(p),clock=[str(f) for f in actual],durations=[f['duration'] for f in p],packet_hashes=[f['data_hash'] for f in p]))
        b,end=synthetic(111,95,True,True)
        out=Path(temp)/'first.bgra'
        proc=subprocess.Popen([a.wedeo,'ffmpeg','-i','pipe:0','-frames:v','1','-pix_fmt','bgra','-f','rawvideo',out],
                              stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        try:
            proc.stdin.write(b[:end[0]]);proc.stdin.flush()
            assert proc.wait(timeout=8)==0 and out.stat().st_size==111*95*4
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdin.close()
        negatives=[]
        for wire in (b[:end[0]-3],b[:12],b'GIF89a\0\0\0\0\0\0\0\x3b'):
            failed=subprocess.run([a.wedeo,'inspect','--verify','--json','pipe:0'],input=wire,capture_output=True,timeout=15)
            negatives.append(dict(refused=bool(failed.returncode),error=failed.stderr.decode(errors='replace')[-120:]))
            assert failed.returncode,(wire[:13],failed.stdout)
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows,held_open=True,negative=negatives),indent=2)+'\n')
    print(len(rows),'movies,',sum(r['pictures'] for r in rows),'full canvases, packets and FFV1 clocks verified')

if __name__=='__main__':main()
