#!/usr/bin/env python3
"""Verify lossless Wedeo FFV1 exports with an independent FFmpeg 9.1 decode."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

def run(*args):
    return subprocess.run(args, capture_output=True, check=True, timeout=60).stdout

def pictures(tool, probe, path):
    info = json.loads(run(probe, '-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','stream=codec_name,width,height,pix_fmt,time_base,extradata_size:frame=pts,duration,key_frame','-of','json',path))
    stream, = info['streams']
    tb=Fraction(stream['time_base'])
    raw=run(tool,'-v','error','-threads','1','-i',path,'-fps_mode','passthrough',
            '-threads','1','-f','rawvideo','-pix_fmt',stream['pix_fmt'],'pipe:1')
    return {'codec':stream['codec_name'],'format':stream['pix_fmt'],'width':stream['width'],'height':stream['height'],
            'configuration_bytes':stream.get('extradata_size',0),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
            'pts':[str(int(f['pts'])*tb) for f in info['frames']],
            'duration':[str(int(f['duration'])*tb) if 'duration' in f else None for f in info['frames']],
            'keys':[f['key_frame'] for f in info['frames']],'time_base':str(tb)}

def match_ticks(src,dst,tolerance):
    return len(src)==len(dst) and all(
        x==y if x is None or y is None else abs(Fraction(x)-Fraction(y))<=tolerance
        for x,y in zip(src,dst))

def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','ffprobe','video-ffmpeg','video-ffprobe','archives','video','vp9','receipt'):
        p.add_argument('--'+key, type=Path, required=True)
    a=p.parse_args()
    inputs=[(s,a.ffmpeg,a.ffprobe) for s in sorted(a.archives.glob('ffv1-*.mkv'))]
    inputs += [(a.video/'hevc10.mp4',a.video_ffmpeg,a.video_ffprobe),
               (a.vp9/'yuv444p12le.ivf',a.video_ffmpeg,a.video_ffprobe)]
    assert len(inputs)==16
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for idx,(src,ff,probe) in enumerate(inputs):
            dest=Path(tmp)/(src.stem+'.export.mkv')
            args=['ffmpeg','-y','-i',src,'-an','-c:v','ffv1',dest] if idx%2==0 else ['transcode','-i',src,'--video','ffv1','--no-audio','-y','-o',dest]
            run(a.wedeo,*args)
            before=pictures(ff,probe,src)
            after=pictures(a.ffmpeg,a.ffprobe,dest)
            assert after['codec']=='ffv1' and after['configuration_bytes']>0
            assert after['keys']==[int(i%12==0) for i in range(len(after['pts']))],(src,after['keys'])
            assert all(before[k]==after[k] for k in ['format','width','height','sha256','bytes']),src
            precision=Fraction(after['time_base'])
            assert match_ticks(before['pts'],after['pts'],precision/2),(src,before['pts'],after['pts'])
            # Per-packet durations round separately on a millisecond container clock.
            assert match_ticks(before['duration'],after['duration'],precision),(src,before['duration'],after['duration'])
            rows.append(dict(source=src.name,entry=args[0],decoded=after,input=before))
        packets=json.loads(run(a.ffprobe,'-v','error','-show_data','-show_packets','-of','json',dest))['packets']
        payload=bytes.fromhex(''.join(line.split(':',1)[1].split('  ',1)[0].replace(' ','') for line in packets[0]['data'].strip().splitlines()))
        wire=bytearray(dest.read_bytes())
        assert wire.count(payload)==1
        wire[wire.index(payload)+len(payload)-1]^=1
        bad=Path(tmp)/'crc.mkv';bad.write_bytes(wire)
        crc=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',bad],capture_output=True)
        assert crc.returncode and (not crc.stdout or not json.loads(crc.stdout)['verified'])
        negative=subprocess.run([a.wedeo,'ffmpeg','-i',src,'-c:v','ffv1','-b:v','200k',Path(tmp)/'rate.mkv'],capture_output=True)
        assert negative.returncode and b'bitrate' in negative.stderr
    a.receipt.write_text(json.dumps(dict(exports=rows,crc_rejected=True,bitrate_rejected=True),indent=2)+'\n')
    print(len(rows),'FFV1 exports independently decoded; complete sample hashes and clocks match')

if __name__=='__main__':
    main()
