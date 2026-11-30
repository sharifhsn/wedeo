#!/usr/bin/env python3
"""Check AVC display flags through ProRes following source field order and automatic field scaling."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path


def run(args,data=None):
    p=subprocess.run(args,input=data,capture_output=True,timeout=120)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-320:]}')
    return p.stdout


def sha(b):return hashlib.sha256(b).hexdigest()


def flags(probe,path):
    r=json.loads(run([probe,'-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=interlaced_frame,top_field_first:stream=pix_fmt','-of','json',path]))
    return r['streams'][0]['pix_fmt'],[(x['interlaced_frame'],x['top_field_first']) for x in r['frames']]


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','fate','movies','receipt'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();ff=a.oracle;fp=ff.with_name('ffprobe');rows=[]
    inputs=[a.fate/f'PPH{typ}I{i}_Panasonic_A.264' for typ in ('10','422') for i in (1,4,5,6,7)]
    inputs.extend(a.movies/(n+'.mp4') for n in ('field10','field422','crop422','crop10'))
    with tempfile.TemporaryDirectory() as td:
        dst=Path(td)/'edit.mov'
        for src in inputs:
            layout,original=flags(fp,src)
            # The editing encoder follows each incoming frame's field dominance.
            run([a.wedeo,'ffmpeg','-y','-i',src,'-map','0:v','-frames:v','2','-c:v','prores','-flags','+ildct','-profile:v','0',dst])
            _,written=flags(fp,dst);assert len(written)==2 and [t for _,t in written]==[t for _,t in original[:2]],(src.name,written,original[:2])
            # Ask both tools for field-aware point sampling. On large frames
            # the full checksum is affordable even after conversion.
            opts=['-i',src,'-map','0:v','-frames:v','2','-vf','scale=64:32:interl=-1:flags=neighbor',
                  '-pix_fmt',layout,'-fps_mode','passthrough','-f','rawvideo','pipe:1']
            expected=run([ff,'-v','error','-threads','1',*opts]);got=run([a.wedeo,'ffmpeg',*opts])
            assert got==expected,(src.name,'field scaling',len(got),len(expected))
            rows.append(dict(source=src.name,source_sha256=sha(src.read_bytes()),source_flags=original[:2],
                             prores_flags=written,scaled_sha256=sha(got),bytes=len(got)))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows),indent=2)+'\n')
    print(len(rows),'field-order exports and independent field-aware scaling comparisons')


if __name__=='__main__':main()
