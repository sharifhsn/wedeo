#!/usr/bin/env python3
"""Compare every emitted picture (visible native planes, decoder PTS and EOS) to FFmpeg."""
import argparse
from fractions import Fraction
import hashlib
import json
import subprocess
from pathlib import Path


def compare(ffi, probe, wedeo, media):
    def reference(tool, *args):
        return subprocess.run([str(tool), '-v', 'error', *args], check=True, capture_output=True).stdout

    report=json.loads(reference(probe,'-select_streams','v:0','-show_entries',
        'stream=time_base:frame=pts,width,height,pix_fmt','-show_frames','-of','json',str(media)))
    metadata=report['frames']
    reference_clock=Fraction(report['streams'][0]['time_base'])
    assert metadata
    fmt=metadata[0]['pix_fmt']
    pixels=reference(ffi,'-threads','1','-i',str(media),'-map','0:v:0','-fps_mode','passthrough',
        '-threads','1','-f','rawvideo','-pix_fmt',fmt,'pipe:1')
    pos=0
    expected=[]
    for frame in metadata:
        w,h=frame['width'],frame['height']
        assert frame['pix_fmt']==fmt and fmt in ('yuv420p','yuv420p10le')
        n=(w*h+2*((w+1)//2)*((h+1)//2))*(2 if fmt.endswith('10le') else 1)
        expected.append((hashlib.sha256(pixels[pos:pos+n]).hexdigest(),str(frame.get('pts','N/A'))))
        pos+=n
    assert pos==len(pixels)
    proc=subprocess.run([str(wedeo),'codec-trial',fmt,str(media)],capture_output=True,timeout=60)
    lines=proc.stdout.decode().splitlines()
    eos=bool(lines) and lines[-1]==f'EOS {len(expected)}'
    clock=Fraction(lines[0].split()[1]) if lines and lines[0].startswith('TIME_BASE ') else None
    actual=[tuple(line.split()) for line in lines if not line.startswith(('TIME_BASE ','EOS'))]
    clocks_match=clock==reference_clock
    return dict(file=media.name,media_sha256=hashlib.sha256(media.read_bytes()).hexdigest(),format=fmt,
        expected=expected,actual=actual,
        pixels_exact=[x[0] for x in actual]==[x[0] for x in expected],
        clock=str(clock),reference_clock=str(reference_clock),pts_exact=clocks_match and [x[1] for x in actual]==[x[1] for x in expected],
        eos=eos,exit_code=proc.returncode,detail=proc.stderr.decode(errors='replace')[-1000:],
        passed=clocks_match and actual==expected and eos and proc.returncode==0)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for option in ('ffmpeg','ffprobe','wedeo','fixtures','receipt'):
        ap.add_argument('--'+option,required=True,type=Path)
    a=ap.parse_args()
    results=[compare(a.ffmpeg,a.ffprobe,a.wedeo,f) for f in sorted(a.fixtures.iterdir())
             if f.suffix in {'.ivf','.mkv','.mp4','.webm'}]
    assert results
    a.receipt.write_text(json.dumps(results,indent=2)+'\n')
    for r in results:
        print(r['file'],len(r['actual']), 'pixels',r['pixels_exact'],'PTS',r['pts_exact'],'EOS',r['eos'],r['detail'][:160])
    raise SystemExit(not all(r['passed'] for r in results))
