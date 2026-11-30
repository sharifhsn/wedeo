#!/usr/bin/env python3
"""Profile-specific PPS parsing on the legacy Vidyo conformance sample."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zlib
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def call(args, data=None):
    return subprocess.run(args, input=data, capture_output=True, timeout=90)


def run(args, data=None):
    p=call(args,data)
    if p.returncode: raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-300:]}')
    return p.stdout


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','ffmpeg','elementary','movie','reference','receipt'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    data=a.elementary.read_bytes()
    # Keep the published coding payloads intact while changing parameter arrival order.
    nals=[n for n in re.split(b'\x00\x00(?:\x00)?\x01',data) if n]
    s=next(i for i,n in enumerate(nals) if (n[0]>>1)&63==33)
    pps=next(i for i,n in enumerate(nals) if (n[0]>>1)&63==34)
    assert s<pps and all(((n[0]>>1)&63)>31 for n in nals[:pps+1])
    def pack(units):return b''.join(b'\0\0\0\1'+u for u in units)
    reordered=nals.copy()
    reordered[s],reordered[pps]=reordered[pps],reordered[s]
    # A later SPS replaces the same ID before the pictures use it.
    replaces=reordered[:pps]+[nals[s]]+reordered[pps:]
    raw=['-map','0:v:0','-fps_mode','passthrough','-pix_fmt','yuv420p','-f','rawvideo','pipe:1']
    rows=[line.split(',') for line in a.reference.read_text().splitlines() if line and not line.startswith('#')]
    assert len(rows)==25
    reference=run([a.ffmpeg,'-v','error','-i',a.elementary,*raw])
    checks,negative=[],[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for name,wire,extension in [('original',data,'bit'),('early-pps',pack(reordered),'bit'),
                                     ('replaced-sps',pack(replaces),'bit'),('movie',a.movie.read_bytes(),'mp4')]:
            file=tmp/('input.'+extension)
            file.write_bytes(wire)
            for pipe in (False,True):
                src,stdin=('pipe:0',wire) if pipe else (file,None)
                actual=run([a.wedeo,'ffmpeg','-i',src,*raw],stdin)
                assert actual==reference,(name,pipe,len(actual))
                at=0
                for line in rows:
                    size=int(line[-2]);block=actual[at:at+size];at+=size
                    assert len(block)==size and zlib.adler32(block,0)==int(line[-1],16)
                assert at==len(actual)
                proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',src],stdin))
                assert proof['verified'] and proof['decoded_units']==len(rows) and proof['decoded_tracks'][0]['picture_sha256']==sha(reference)
                checks.append(dict(case=name,pipe=pipe,source_sha256=sha(wire),matched_crcs=len(rows),decoded_sha256=sha(actual)))
        short=nals.copy()
        short[pps]=nals[pps][:3]
        rext=bytearray(nals[s])
        assert rext[3]&31==1
        rext[3]=(rext[3]&0xe0)|4
        for label,sequence in [('short-base-pps',short),('extensions-in-rext',nals[:s]+[rext]+nals[s+1:]),
                               ('replaced-with-rext',nals[:pps+1]+[rext]+nals[pps+1:])]:
            for pipe in (False,True):
                wire=pack(sequence); file=tmp/'bad.bit';file.write_bytes(wire)
                r=call([a.wedeo,'inspect','--verify','--picture-hash','--json','pipe:0' if pipe else file],wire if pipe else None)
                assert r.returncode and (not r.stdout or not json.loads(r.stdout)['verified'])
                if label!='short-base-pps':
                    assert b'screen content coding extension' in r.stderr
                negative.append(dict(case=label,pipe=pipe,error=r.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(a.ffmpeg.read_bytes()),
                                         reference_sha256=sha(a.reference.read_bytes()),cases=checks,refused=negative),indent=2)+'\n')
    print(f'{len(checks)} file/stdin checks, 25 published picture CRCs each, {len(negative)} negative controls')


if __name__=='__main__':
    main()
