#!/usr/bin/env python3
"""Compare packet framing and native picture clocks, including header metadata and a still-open pipe."""
import argparse
import hashlib
import json
import select
import struct
import subprocess
import tempfile
from pathlib import Path


def sha(b):return hashlib.sha256(b).hexdigest()


def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=60)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-340:]}')
    return p.stdout


def main():
    ap=argparse.ArgumentParser()
    for k in ('wedeo','oracle','receipt'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();ff=a.oracle;fp=ff.with_name('ffprobe')
    rows,negative=[],[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for kind in ('raw','comment','unbounded-tile','boxes','with-metadata'):
            boxed=kind in ('boxes','with-metadata')
            fmt='jp2' if boxed else 'j2k'
            frames=[];payloads=[]
            for i in range(7):
                pixels=bytes((j*113+i*31)%256 for j in range(33*25*3))
                f=tmp/('frame.'+fmt)
                run([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','33x25','-i','pipe:0',
                     '-c:v','jpeg2000','-pred','1','-format',fmt,'-tile_width','19','-tile_height','14','-f','image2',f],pixels)
                b=f.read_bytes()
                if kind=='comment':
                    start=b.index(b'\xff\x90')
                    note=b'opaque\xff\xd9payload\xff\x4f\xff\x51';seg=b'\xff\x64'+struct.pack('>HH',4+len(note),1)+note
                    b=b[:start]+seg+b[start:]
                if kind=='unbounded-tile':
                    last=b.rindex(b'\xff\x90')
                    assert struct.unpack_from('>I',b,last+6)[0]+last==len(b)-2
                    b=b[:last+6]+bytes(4)+b[last+10:]
                if kind=='with-metadata':
                    tag=b'uuid';body=bytes(range(16))+b'\xff\xd9private-tag'
                    b+=struct.pack('>I4s',8+len(body),tag)+body
                frames.append(pixels);payloads.append(b)
            wire=b''.join(payloads);expected=b''.join(frames)
            rate='24000/1001'
            ref_opts=['-f','image2pipe','-codec:v','jpeg2000','-framerate',rate]
            wd_opts=['-f','j2k_pipe','-framerate',rate]
            v=['-map','0:v','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
            fields=['-show_packets','-show_data_hash','sha256','-show_entries','packet=pts,dts,duration,data_hash,size:stream=codec_name,time_base','-of','json']
            f=tmp/('sequence.'+fmt);f.write_bytes(wire)
            ref=json.loads(run([fp,'-v','error',*ref_opts,*fields,f]))
            assert len(ref['packets'])==7 and run([ff,'-v','error','-f','image2pipe','-c:v','jpeg2000','-framerate',rate,'-i',f,*v])==expected
            for pipe in (False,True):
                name,data=('pipe:0',wire) if pipe else (f,None)
                got=json.loads(run([a.wedeo,'ffprobe',*wd_opts,*fields,name],data))
                assert got['streams']==ref['streams'] and got['packets']==ref['packets'],(kind,pipe,got['packets'][:1],ref['packets'][:1])
                assert run([a.wedeo,'ffmpeg',*wd_opts,'-i',name,*v],data)==expected
                assert run([a.wedeo,'ffmpeg',*wd_opts,'-i',name,'-map','0:v','-c:v','copy','-f','image2pipe','pipe:1'],data)==wire
                encoded=run([a.wedeo,'ffmpeg',*wd_opts,'-i',name,'-map','0:v','-c:v','jpeg2000','-pred','1','-format',fmt,'-f','image2pipe','pipe:1'],data)
                assert run([ff,'-v','error','-f','image2pipe','-c:v','jpeg2000','-i','pipe:0',*v],encoded)==expected
                out=tmp/'movie.mp4';run([a.wedeo,'ffmpeg','-y',*wd_opts,'-i',name,'-c','copy',out],data)
                assert run([ff,'-v','error','-i',out,*v])==expected
                exported=json.loads(run([fp,'-v','error',*fields,out]))
                assert [r['data_hash'] for r in exported['packets']]==[r['data_hash'] for r in ref['packets']]
                assert exported['streams'][0]['time_base']=='1/24000' and [r['pts'] for r in exported['packets']]==[i*1001 for i in range(7)]
                rows.append(dict(kind=kind,pipe=pipe,wire_sha256=sha(wire),decoded_sha256=sha(expected),packets=got['packets']))
            if kind=='raw':
                with subprocess.Popen([a.wedeo,'ffmpeg',*wd_opts,'-i','pipe:0','-frames:v','1',*v],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
                    try:
                        p.stdin.write(payloads[0]);p.stdin.flush()
                        assert select.select([p.stdout],[],[],3)[0] and p.stdout.read(len(frames[0]))==frames[0]
                        assert p.wait(timeout=3)==0
                    finally:
                        if p.poll() is None:p.kill()
                for label,source in [('cut-last-picture',wire[:-2]),('junk-after-picture',wire+b'junk')]:
                    q=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json','pipe:0'],input=source,capture_output=True,timeout=30)
                    assert q.returncode and (not q.stdout or not json.loads(q.stdout)['verified'])
                    negative.append(dict(case=label,error=q.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,
                                         complete_picture_before_eof=True,negative=negative),indent=2)+'\n')
    print(len(rows),'file/pipe framing comparisons, 1 open-pipe check and',len(negative),'refusals')


if __name__=='__main__':main()
