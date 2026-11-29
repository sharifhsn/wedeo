#!/usr/bin/env python3
"""Scale decoded VP8, VP9 and HEVC movies and compare every native plane and movie clock."""
import argparse,hashlib,json,tempfile
from pathlib import Path
from fractions import Fraction
from check_program_stream import clocks,run

def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','archive-decoder','fixtures','range-fixtures','edited-movies','receipt'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();rows=[]
    files=[a.fixtures/n for n in ('hevc.mp4','hevc10.mkv','hevc-crop10.mp4','vp8.webm','vp9.webm','vp9p2.webm')]
    files += [a.range_fixtures/(fmt+'.mp4') for fmt in ('yuv420p12le','yuv422p10le','yuv444p12le')]
    files += [a.edited_movies/(name+'.mp4') for name in ('DBLK_A_MAIN10_VIXS_3','BUMPING_A_ericsson_1')]
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'out.mkv'
        for movie in files:
            for dims,flags in [('57:39','bicubic'),('113:81','lanczos+accurate_rnd')]:
                op=['-vf',f'scale={dims}:flags={flags}']
                expected=run(a.ffmpeg,'-v','error','-threads','1','-i',movie,*op,'-fps_mode','passthrough','-threads','1','-f','rawvideo','pipe:1')
                run(a.wedeo,'ffmpeg','-y','-copyts','-i',movie,'-an',*op,'-c:v','ffv1',out)
                got=run(a.archive_decoder,'-v','error','-threads','1','-i',out,'-fps_mode','passthrough','-threads','1','-f','rawvideo','pipe:1')
                pts=clocks(a.ffmpeg.with_name('ffprobe'),movie);actual=clocks(a.archive_decoder.with_name('ffprobe'),out)
                matched=len(pts)==len(actual) and all(abs(Fraction(x)-Fraction(y))<=Fraction(1,2000) for x,y in zip(pts,actual))
                row=dict(file=movie.name,input_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),flags=flags,dimensions=dims,
                         expected=hashlib.sha256(expected).hexdigest(),sha256=hashlib.sha256(got).hexdigest(),
                         pictures=len(actual),timestamps=actual,clocks_equal=matched,exact=bool(expected) and expected==got and matched)
                if expected!=got and len(expected)==len(got):
                    row['different_bytes']=sum(x!=y for x,y in zip(expected,got))
                rows.append(row)
                print(movie.name,flags,row['exact'],row.get('different_bytes',''),flush=True)
    a.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(a.wedeo.read_bytes()).hexdigest(),cases=rows),indent=2)+'\n')
    return not all(r['exact'] for r in rows)

if __name__=='__main__':raise SystemExit(main())
