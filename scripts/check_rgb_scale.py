#!/usr/bin/env python3
"""Compare the complete visible RGB/YUV movie planes with pinned FFmpeg's scale filter."""
import argparse, hashlib, json, subprocess, tempfile
from pathlib import Path
from check_planar_scale import fixture, signature, run

def main():
    parser=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','ffprobe','generator','fixtures','receipt'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--matrices',action='store_true')
    a=parser.parse_args()
    a.fixtures.mkdir(exist_ok=True,parents=True)
    rows=[]
    negative=[]
    cases = {
        'gbrp10le':('gbrp10le','gbrp12le','gbrp16le','yuv420p','yuv422p10le','yuv444p12le','gray16le'),
        'gbrp12le':('gbrp10le','yuv422p12le'),
        'gbrp16le':('gbrp16le','yuv444p16le','yuv420p'),
        'yuv420p':('gbrp10le','gbrp16le'),
        'yuv420p10le':('gbrp10le','gbrp12le'),
        'yuv422p12le':('gbrp10le','gbrp16le'),
        'yuv444p16le':('gbrp10le','gbrp16le'),
        'gray16le':('gbrp10le',),
        'gbrap10le':('yuva420p','yuva422p12le','gbrap12le','gbrp16le'),
        'yuva420p':('gbrap10le',),
        'yuva444p12le':('gbrap16le',),
        'gbrp':('yuv420p','gbrp10le'),
        'gbrap':('yuva420p','gbrap10le'),
    }
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        def check(src,fmt,target,expr,label,pipe=False,extra=()):
            outputs=[]
            for i,cmd in enumerate(([a.ffmpeg,'-v','error','-threads','1'],[a.wedeo,'ffmpeg'])):
                out=d/f'case-{i}.mkv'
                wire=src.read_bytes() if i and pipe else None
                proc=subprocess.run([*cmd,'-y','-copyts','-i','pipe:0' if wire is not None else src,'-map','0:v:0','-vf',expr,
                                     '-pix_fmt',target,*extra,'-c:v','ffv1',out],input=wire,capture_output=True,timeout=90)
                if proc.returncode:
                    outputs.append((dict(error=proc.stderr.decode(errors='replace')[-250:]),[],b''));continue
                stream,pts=signature(a.ffprobe,out)
                # Ask the oracle for the named plane layout even when a lossless codec
                # internally exposes 8-bit RGB through a packed decoder format.
                planes=run(a.ffmpeg,'-v','error','-i',out,'-fps_mode','passthrough','-threads','1','-pix_fmt',target,'-f','rawvideo','pipe:1')
                signals=json.loads(run(a.ffprobe,'-v','error','-show_entries','stream=color_space,color_transfer,color_primaries','-of','json',out))
                stream.update(signals['streams'][0]);outputs.append((stream,pts,planes))
            (ref,rt,x),(got,gt,y)=outputs
            r=dict(source=fmt,target=target,input_sha=hashlib.sha256(src.read_bytes()).hexdigest(),filter=expr,options=extra,
                   label=label,stdin=pipe,stream=got,reference_stream=ref,pts=gt,reference_pts=rt,
                   sha256=hashlib.sha256(y).hexdigest(),reference_sha256=hashlib.sha256(x).hexdigest(),bytes=len(y))
            r['exact']=bool(x) and x==y and got==ref and rt==gt and bool(gt)
            if x!=y and len(x)==len(y):
                r['unequal_bytes']=sum(i!=j for i,j in zip(x,y))
            if not r['exact']: print(fmt,target,expr,r.get('unequal_bytes'),got==ref,got.get('error',''),flush=True)
            rows.append(r)
        for fmt,targets in cases.items():
            src=fixture(a,fmt,a.fixtures,'unspecified',bars=True)
            for target in targets:
                for w,alg in [('47:35','bicubic'),('113:81','lanczos+accurate_rnd')]:
                    check(src,fmt,target,f'scale={w}:flags={alg}', 'resample',pipe=alg=='bicubic')
            print(fmt,'done',flush=True)
        if a.matrices:
            for fmt,target,matkey in [('gbrp10le','yuv420p','out_color_matrix'),('yuv420p10le','gbrp12le','in_color_matrix')]:
                src=a.fixtures/(fmt+'-unspecified-bars.mkv')
                for matrix in ('bt601','bt709','bt2020'):
                    for rng in ('tv','pc'):
                        extra=('-color_range',rng) if matkey=='out_color_matrix' else ()
                        opt='out_range' if matkey=='out_color_matrix' else 'in_range'
                        check(src,fmt,target,f'scale=47:35:{matkey}={matrix}:{opt}={rng}','matrix-range',extra=extra)
        for opt in ('in_color_matrix=misspelled', 'out_color_matrix=misspelled'):
            src=a.fixtures/'gbrp10le-unspecified-bars.mkv'
            for cmd in ([a.wedeo,'ffmpeg'],[a.ffmpeg,'-v','error']):
                out=d/'invalid.mkv'
                proc=subprocess.run([*cmd,'-y','-i',src,'-vf','scale=47:35:'+opt,'-c:v','ffv1',out],capture_output=True)
                assert proc.returncode and (not out.exists() or out.stat().st_size==0), (cmd,opt)
                out.unlink(missing_ok=True)
            negative.append(opt)
    a.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(a.wedeo.read_bytes()).hexdigest(),cases=rows,negative=negative),indent=2)+'\n')
    print(sum(x['exact'] for x in rows),'of',len(rows),'exact')
    return not all(x['exact'] for x in rows)

if __name__=='__main__':raise SystemExit(main())
