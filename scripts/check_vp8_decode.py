#!/usr/bin/env python3
"""Compare default VP8 registry decode with FFmpeg, including a non-display reference."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def output(cmd):
    return subprocess.run(cmd,check=True,capture_output=True).stdout


def main():
    parser=argparse.ArgumentParser()
    for opt in ('ffmpeg','wedeo','ivf','webm','receipt'):
        parser.add_argument('--'+opt,required=True,type=Path)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        data=bytearray(a.ivf.read_bytes())
        assert data[:4]==b'DKIF' and data[8:12]==b'VP80'
        pos=32+12+struct.unpack_from('<I',data,32)[0]+12
        assert data[pos]&0x11==0x11
        data[pos]&=~0x10
        hidden=tmp/'hidden.ivf'
        hidden.write_bytes(data)
        cases=[]
        for path in (a.ivf,a.webm,hidden):
            raw=output([a.ffmpeg,'-v','error','-i',path,'-fps_mode','passthrough','-threads','1','-f','rawvideo','-pix_fmt','yuv420p','pipe:1'])
            report=json.loads(output([a.wedeo,'inspect','--verify','--picture-hash','--max-packets','1','--json',path]))
            proof,=report['decoded_tracks']
            w,h=struct.unpack_from('<HH',data,12)
            framebytes=w*h+2*((w+1)//2)*((h+1)//2)
            assert len(raw)%framebytes==0 and len(raw)>0
            sha=hashlib.sha256(raw).hexdigest()
            assert report['verified'] and proof['video_pictures']==len(raw)//framebytes and sha==proof['picture_sha256']
            cases.append(dict(input=path.name,reference=sha,wedeo=proof,verified=report['verified']))
        assert cases[-1]['wedeo']['video_pictures']==cases[0]['wedeo']['video_pictures']-1
        # A container with an invalid codec payload must fail closed.
        start=44
        data[start:start+3]=b'\xff\xff\xff'
        broken=tmp/'bad.ivf'
        broken.write_bytes(data)
        rejected=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',broken],capture_output=True)
        assert rejected.returncode and (not rejected.stdout or not json.loads(rejected.stdout)['verified'])
        a.receipt.write_text(json.dumps(dict(cases=cases,invalid_rejected=True),indent=2)+'\n')
        print([(row['input'],row['wedeo']['video_pictures']) for row in cases], 'invalid rejected')


if __name__=='__main__':
    main()
