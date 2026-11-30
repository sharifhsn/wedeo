#!/usr/bin/env python3
"""Check the display aperture of extended-profile AVC from the AVI file and pipe readers."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path


def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-320:]}')
    return p.stdout


def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','oracle','generator','movies','receipt'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();ff=a.oracle;fp=ff.with_name('ffprobe');sha=lambda b:hashlib.sha256(b).hexdigest();rows=[]
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for n in ('control','main10','422','422-10','crop10','crop422','field10','field422'):
            src=a.movies/(n+'.mp4');f=tmp/(n+'.avi')
            run([a.generator,'-v','error','-y','-i',src,'-map','0:v','-c','copy','-bsf:v','h264_mp4toannexb',f])
            opts=['-v','error','-select_streams','v','-show_packets','-show_data_hash','sha256','-show_entries','stream=codec_name,pix_fmt,width,height,time_base:packet=dts,pts,duration,pos,size,flags,data_hash','-of','json']
            expected=json.loads(run([fp,*opts,f]));st=expected['streams'][0]
            decode=['-map','0:v','-fps_mode','passthrough','-pix_fmt',st['pix_fmt'],'-f','rawvideo','pipe:1']
            ref=run([ff,'-v','error','-threads','1','-i',f,*decode]);assert ref==run([ff,'-v','error','-i',src,*decode])
            for pipe in (False,True):
                path,data=('pipe:0',f.read_bytes()) if pipe else (f,None)
                q=json.loads(run([a.wedeo,'ffprobe',*opts,path],data));assert q['streams']==expected['streams'] and q['packets']==expected['packets'],(n,pipe,q['streams'],st)
                got=run([a.wedeo,'ffmpeg','-i',path,*decode],data);assert got==ref
                info=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data))
                assert info['verified'] and info['decoded_tracks'][0]['video_pictures']==18
                out=tmp/'archive.mkv'
                run([a.wedeo,'ffmpeg','-y','-i',path,'-map','0:v','-c:v','ffv1','-fps_mode','passthrough',out],data)
                assert run([ff,'-v','error','-i',out,*decode])==ref
                rows.append(dict(name=n,pipe=pipe,input_sha256=sha(f.read_bytes()),stream=st,packets=len(q['packets']),
                                 native_sha256=sha(got),pictures=18))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows),indent=2)+'\n')
    print(len(rows),'AVI file/stdin packet reports, full native decodes and FFV1 archives matched')


if __name__=='__main__':main()
