#!/usr/bin/env python3
"""Independently assemble DVD-Video LPCM and compare full-precision sample values and EOS."""
import argparse,hashlib,json,struct,subprocess,tempfile
from pathlib import Path

def run(*args,**kw):
    p=subprocess.run(args,capture_output=True,timeout=40,**kw)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-350:]}')
    return p.stdout
def pts(t):return bytes([0x21|((t>>29)&14),t>>22&255,(t>>14&254)|1,t>>7&255,((t<<1)&254)|1])
def samples(bits,ch):
    n=1024;top=(1<<bits)-1
    vals=[(i*2357+i*i*13+4011*c+3)% (1<<bits) for i in range(n) for c in range(ch)]
    vals[:4]=[0,1,top,1<<(bits-1)]
    src=bytearray()
    if bits==16:
        for v in vals:src+=v.to_bytes(2,'big')
    else:
        group=2 if ch==1 else 4
        for i in range(0,len(vals),group):
            part=vals[i:i+group]
            for v in part:src+=(v>>(bits-16)).to_bytes(2,'big')
            if bits==24:src.extend(v&255 for v in part)
            else:src.extend(((x&15)<<4)|(y&15) for x,y in zip(part[::2],part[1::2]))
    width=16 if bits==16 else 32
    pcm=b''.join((v<<(width-bits)).to_bytes(width//8,'little') for v in vals)
    return src,pcm
def program(bits,ch,rate):
    packed,pcm=samples(bits,ch)
    wire=bytearray(bytes.fromhex('000001ba440004000401433b7bf8000001bb0009a19dbd0421ffbdc020'))
    i=0;frame=0
    while i<len(packed):
        body=packed[i:i+769];t=45000+round(i*8*90000/(ch*bits*rate))
        h=bytes((frame&31,(((bits-16)//4)<<6)|([48000,96000,44100,32000].index(rate)<<4)|(ch-1),0x80))
        pes=b'\x80\x80\x05'+pts(t)+bytes.fromhex('a0010004')+h+body
        wire+=b'\x00\x00\x01\xbd'+len(pes).to_bytes(2,'big')+pes;i+=len(body);frame+=1
    return wire+b'\x00\x00\x01\xb9',pcm
def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','receipt'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for bits in (16,20,24):
            for ch,rate in [(1,48000),(2,96000),(3,44100),(6,48000),(8,32000)]:
                wire,pcm=program(bits,ch,rate)
                path=Path(tmp)/'sound.vob';path.write_bytes(wire)
                fmt='s16le' if bits==16 else 's32le'
                ref=run(a.ffmpeg,'-v','error','-i',path,'-map','0:a:0','-c:a','pcm_'+fmt,'-f',fmt,'pipe:1')
                assert ref==pcm,(bits,ch,rate,len(ref),len(pcm))
                sha=hashlib.sha256(ref).hexdigest()
                for source,stream in ((path,None),('pipe:0',wire)):
                    d=json.loads(run(a.wedeo,'inspect','--verify','--decoded-proof','--json',source,input=stream))
                    t=d['decoded_tracks'][0]
                    assert d['verified'] and t['codec']=='pcm_dvd' and t['channels']==ch and t['sample_rate']==rate and t['audio_sample_frames']==1024 and t['pcm_sha256']==sha,(bits,ch,rate,t)
                rows.append(dict(bits=bits,channels=ch,rate=rate,frames=1024,sha256=sha,file_and_pipe=True))
        prefix=bytes.fromhex('000001ba440004000401433b7bf8')
        for body in [prefix+bytes.fromhex('000001bd002080'), b'not media']:
            r=subprocess.run([a.wedeo,'inspect','--verify','--json','pipe:0'],input=body,capture_output=True)
            assert r.returncode and (not r.stdout or not json.loads(r.stdout)['verified'])
    a.receipt.write_text(json.dumps(dict(cases=rows,invalid_rejected=True),indent=2)+'\n')
    print(len(rows),'DVD LPCM configurations match every signed sample in FFmpeg and the authored source, both file and pipe.')
if __name__=='__main__':main()
