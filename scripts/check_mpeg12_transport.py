#!/usr/bin/env python3
"""Require FFmpeg-visible PES packet identity, transport clock fidelity and decoded output."""
import argparse,hashlib,json,subprocess,tempfile
from fractions import Fraction
from pathlib import Path

def run(*args,**kw):
    r=subprocess.run(args,capture_output=True,timeout=90,**kw)
    if r.returncode:raise RuntimeError(f"{args}: {r.stderr.decode(errors='replace')[-500:]}")
    return r.stdout

def packets(probe,path):
    s=json.loads(run(probe,'-v','quiet','-select_streams','v:0','-show_packets','-show_data_hash','sha256',
        '-show_entries','stream=codec_name,time_base:packet=data_hash,duration,pts,dts,flags','-of','json',path))
    return s['streams'][0],[(p.get('pts'),p.get('dts'),p.get('duration'),p['flags'],p['data_hash']) for p in s['packets']]

def display(probe,path):
    d=json.loads(run(probe,'-v','quiet','-select_streams','v:0','-show_frames','-show_entries','stream=time_base:frame=pts','-of','json',path))
    tb=Fraction(d['streams'][0]['time_base']);return [int(f['pts'])*tb for f in d['frames']]

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','ffmpeg','ffprobe','fixtures','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for mode in (1,2):
            src=a.fixtures/f'mpeg{mode}-b.mkv';ts=d/f'mpeg{mode}.ts';ref=d/'oracle.ts';out=d/'wedeo.ts';enc=d/'lossless.mkv'
            run(a.ffmpeg,'-v','error','-y','-i',src,'-c','copy',ts)
            common=['-copyts','-i',ts,'-map','0','-c','copy','-mpegts_copyts','1','-muxdelay','0']
            run(a.ffmpeg,'-v','error','-y',*common,ref)
            run(a.wedeo,'ffmpeg','-y',*common,out)
            sinfo,original=packets(a.ffprobe,ref);ainfo,copied=packets(a.ffprobe,out)
            assert original==copied and sinfo==ainfo,(mode,sinfo,ainfo,next(((i,x,y) for i,(x,y) in enumerate(zip(original,copied)) if x!=y),None))
            run(a.wedeo,'ffmpeg','-y','-copyts','-i',ts,'-an','-c:v','ffv1',enc)
            def pixels(path):
                return hashlib.sha256(run(a.ffmpeg,'-v','error','-threads','1','-i',path,'-map','0:v:0','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','yuv420p','pipe:1')).hexdigest()
            sha=pixels(ts);assert pixels(enc)==sha
            t1,t2=display(a.ffprobe,ts),display(a.ffprobe,enc);assert len(t1)==len(t2)==24 and all(abs(x-y)<=Fraction(1,2000) for x,y in zip(t1,t2))
            for input,bytes_in in ((ts,None),('pipe:0',ts.read_bytes())):
                result=json.loads(run(a.wedeo,'inspect','--verify','--picture-hash','--json',input,input=bytes_in))
                track=result['decoded_tracks'][0];assert result['verified'] and track['codec']==sinfo['codec_name'] and track['video_pictures']==24 and track['picture_sha256']==sha
            rows.append(dict(codec=sinfo['codec_name'],pictures=24,reference=sha,packets=[list(v) for v in copied],times=[str(x) for x in t2],pipe_verified=True))
    a.receipt.write_text(json.dumps(rows,indent=2)+'\n')
    print('Both video codecs match FFmpeg on PES payloads, flags, clocks, exported samples and EOS.')
if __name__=='__main__':main()
