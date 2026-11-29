#!/usr/bin/env python3
"""Verify native monochrome HEVC from movies, elementary files and pipes against FFmpeg 9.1."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile

def sha(b):return hashlib.sha256(b).hexdigest()

def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=120)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr[-350:]}')
    return p.stdout

def meta(oracle,path):
    p=json.loads(run([oracle.with_name('ffprobe'),'-v','error','-show_entries','stream=pix_fmt,width,height,time_base:frame=pts,duration','-of','json',path]))
    return p['streams'][0],p['frames']

def main():
    ap=argparse.ArgumentParser()
    for name in ('wedeo','oracle','archive-oracle','generator','fixtures','fate','multiview','receipt'):
        ap.add_argument('--'+name,required=True,type=Path)
    a=ap.parse_args()
    rows=[];raws=[]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        files=[a.fixtures/(fmt+ext) for fmt in ('gray','gray10le','gray12le') for ext in ('.mp4','.mkv')]
        for src in files+[a.fate]:
            s,frames=meta(a.oracle,src);fmt=s['pix_fmt'];depth=8 if fmt=='gray' else int(fmt[4:-2])
            opts=['-map','0:v:0','-pix_fmt',fmt,'-f','rawvideo','pipe:1']
            ref=run([a.oracle,'-v','error','-threads','1','-i',src,'-fps_mode','passthrough',*opts])
            input_hash=sha(src.read_bytes());n=len(frames);tb=Fraction(s['time_base']);clock=[int(f['pts'])*tb for f in frames if 'pts' in f]
            assert n and len(ref)==s['width']*s['height']*n*(1 if depth==8 else 2)
            def verify(path,data):
                d=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data))
                track,=d['decoded_tracks']
                assert d['verified'] and track['video_pictures']==n and track['picture_sha256']==sha(ref),(src,path,track)
            for path,data in ((src,None),('pipe:0',src.read_bytes())):verify(path,data)
            if src==a.fate:
                assert input_hash=='6bc712d48be38cbc3a6b7ed18e995c4e1b30249e45c6fd438948465f416f9c84'
                assert (s['width'],s['height'],n)==(384,240,1)
                raws.append(dict(name='published-crop',input_sha256=input_hash,dimensions=[384,240],pictures=n,picture_sha256=sha(ref),file_and_pipe=True))
                continue
            assert n==9 and clock[0]>0
            probe=json.loads(run([a.wedeo,'ffprobe','-show_entries','stream=pix_fmt,width,height','-of','json',src]))['streams'][0]
            assert (probe['pix_fmt'],probe['width'],probe['height'])==(fmt,s['width'],s['height'])
            for path,data in ((src,None),('pipe:0',src.read_bytes())):
                assert run([a.wedeo,'ffmpeg','-i',path,*opts],data)==ref
            out=tmp/'archive.mkv'
            run([a.wedeo,'ffmpeg','-y','-copyts','-i',src,'-c:v','ffv1',out])
            arch,samples=meta(a.archive_oracle,out);tbout=Fraction(arch['time_base'])
            emitted=[f['pts']*tbout for f in samples]
            assert arch['pix_fmt']==fmt and len(emitted)==len(clock) and all(abs(x-y)<=tbout/2 for x,y in zip(emitted,clock)),(src,arch,emitted,clock)
            result=run([a.archive_oracle,'-v','error','-i',out,'-fps_mode','passthrough',*opts])
            assert result==ref
            low=sum(int.from_bytes(ref[i:i+2],'little')%int(1<<(depth-8))!=0 for i in range(0,len(ref),2)) if depth>8 else 0
            if depth>8:assert low>100
            rows.append(dict(file=src.name,input_sha256=input_hash,format=fmt,dimensions=[s['width'],s['height']],pictures=n,
                             pts=[str(f) for f in clock],archive_pts=[str(f) for f in emitted],picture_sha256=sha(ref),archive_sha256=sha(result),file_and_pipe=True,nonzero_low_bits=low))
            if src.suffix=='.mp4':
                raw_opts=['-f','rawvideo','-video_size',f"{s['width']}x{s['height']}",'-pixel_format',fmt,'-framerate','24']
                fields=['-show_entries','stream=pix_fmt,codec_tag,codec_tag_string:packet=pts,duration,size,data_hash','-show_packets','-show_data_hash','sha256','-of','json']
                stock=json.loads(run([a.archive_oracle.with_name('ffprobe'),'-v','error',*raw_opts,*fields,'pipe:0'],ref))
                actual=json.loads(run([a.wedeo,'ffprobe',*raw_opts,*fields,'pipe:0'],ref))
                assert stock['streams']==actual['streams'] and stock['packets']==actual['packets'],(fmt,'raw probe')
                bit=tmp/'movie.hevc'
                run([a.generator,'-v','error','-y','-i',src,'-c:v','copy','-bsf:v','hevc_mp4toannexb','-f','hevc',bit])
                assert run([a.oracle,'-v','error','-i',bit,'-fps_mode','passthrough',*opts])==ref
                verify(bit,None);verify('pipe:0',bit.read_bytes())
                raws.append(dict(name=fmt,input_sha256=sha(bit.read_bytes()),pictures=n,picture_sha256=sha(ref),file_and_pipe=True))
        assert sha(a.multiview.read_bytes())=='f9358ead8ba3f7433713f4429d20ba7c75878a2a19090730026bb0926a2e9fa2'
        failure=subprocess.run([a.wedeo,'inspect','--verify','--json',a.multiview],capture_output=True)
        assert failure.returncode and b'layer' in failure.stderr.lower()
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),movies=rows,elementary=raws,
        layered_rejection=failure.stderr.decode().strip(),multiview_sha256=sha(a.multiview.read_bytes())),indent=2)+'\n')
    print(len(rows),'movie and',len(raws),'elementary sources matched through EOS on file and stdin')

if __name__=='__main__':main()
