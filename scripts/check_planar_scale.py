#!/usr/bin/env python3
"""Compare the normal scaler entry points with FFmpeg on complete independent decoded planes."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path
from check_program_stream import clocks,run

def signature(probe,movie):
    stream,=json.loads(run(probe,"-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,pix_fmt,sample_aspect_ratio,color_range,chroma_location","-of","json",movie))["streams"]
    return stream,clocks(probe,movie)

def pixels(ff,movie):
    return run(ff,"-v","error","-i",movie,"-fps_mode","passthrough","-threads","1","-f","rawvideo","pipe:1")

def fixture(a,fmt,root,loc):
    src=root/(fmt+"-"+loc+".mkv")
    w,h=82,58
    depth=16 if "16le" in fmt else 12 if "12le" in fmt else 10 if "10le" in fmt else 8
    channel_count=1 if "gray" in fmt else 4 if "yuva" in fmt else 3
    data=bytearray()
    for t in range(3):
        for plane in range(channel_count):
            cw=w//2 if plane in (1,2) and ("420" in fmt or "422" in fmt) else w
            ch=h//2 if plane in (1,2) and "420" in fmt else h
            mask=(1<<depth)-1
            for y in range(ch):
                for x in range(cw):
                    v=((x*59+y*31+t*299+plane*543)*(y%7+1))&mask
                    data.extend(v.to_bytes(2 if depth>8 else 1,'little'))
    run(a.generator,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt',fmt,'-r','25','-i','pipe:0',
        '-vf','setsar=4/3','-c:v','ffv1','-threads','1','-level','3','-chroma_sample_location',loc,'-output_ts_offset','0.16',src,data=data)
    return src

def main():
    parser=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','ffprobe','generator','fixtures','receipt'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args();a.fixtures.mkdir(exist_ok=True,parents=True)
    cases=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        def compare(src,opts,label,cli=None,pipe=False):
            ref=d/'ref.mkv';out=d/'out.mkv'
            run(a.ffmpeg,'-y','-v','error','-threads','1','-copyts','-i',src,'-map','0:v:0',*opts,'-c:v','ffv1',ref)
            if cli=='native':
                run(a.wedeo,'transcode','-y','-i',src,'--size',opts[1],'--video','ffv1','-o',out)
            else:
                run(a.wedeo,'ffmpeg','-y','-copyts','-i','pipe:0' if pipe else src,'-map','0:v:0',*(cli or opts),'-c:v','ffv1',out,data=src.read_bytes() if pipe else None)
            rs,rt=signature(a.ffprobe,ref);ws,wt=signature(a.ffprobe,out)
            x,y=pixels(a.ffmpeg,ref),pixels(a.ffmpeg,out)
            facts=dict(source=src.name,options=opts,label=label,stream=ws,oracle_stream=rs,timestamps=wt,
                       timing_equal=wt==rt,bytes=len(y),sha256=hashlib.sha256(y).hexdigest(),oracle_sha256=hashlib.sha256(x).hexdigest())
            facts['exact']=x==y and rs==ws and wt==rt and bool(wt)
            if not facts['exact'] and len(x)==len(y):
                facts['byte_differences']=sum(c!=e for c,e in zip(x,y))
                facts['peak_byte']=max(abs(c-e) for c,e in zip(x,y))
            cases.append(facts)
            if not facts['exact']: print(src.name,opts,label,'mismatch',facts.get('byte_differences'),rs==ws,wt==rt,flush=True)
        for fmt in ('yuv420p','yuv422p','yuv444p','gray','yuv420p10le','yuv422p12le','yuv444p16le','gray16le','yuva420p'):
            src=fixture(a,fmt,a.fixtures,'unspecified')
            for i,dim in enumerate(('47:35','120:76','82:32','50:58')):
                for alg in ('neighbor','bilinear','bicubic','lanczos'):
                    compare(src,['-vf',f'scale={dim}:flags={alg}'],alg,pipe=i==2)
            compare(src,['-s','47x35'],'size')
            compare(src,['-s','47x35'],'native',cli='native')
            for alg in ('bilinear+accurate_rnd','bicubic+bitexact','lanczos+accurate_rnd+bitexact'):
                compare(src,['-vf',f'scale=47:35:flags={alg}'],alg)
            print(fmt,'finished',flush=True)
        for loc in ('left','center','topleft','bottom'):
            src=fixture(a,'yuv420p',a.fixtures,loc)
            compare(src,['-filter:v:0','scale=w=iw/2:h=-2:flags=lanczos'],'siting')
        src=a.fixtures/'yuv420p-unspecified.mkv'
        compare(src,['-vf','scale=iw/2:ih/2:flags=bilinear,scale=56:48:flags=bicubic'],'chain')
        compare(src,['-vf','scale=64:40','-s','32x20'],'filter-then-size')
        compare(src,['-sws_flags','neighbor','-s','47x35'],'global')
        for expression in (
            "scale=w='min(61,iw)':h=trunc(ow/a/2)*2",
            "scale=w=oh*2:h=32",
            "scale=64:40:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "scale=64:40:force_original_aspect_ratio=increase:force_divisible_by=4",
            "scale=-2:40:reset_sar=1",
            "scale=64:40:force_original_aspect_ratio=decrease:reset_sar=1",
        ):
            compare(src,['-vf',expression],'dimension-expression')
        for src_fmt in ('yuv420p','yuv422p','yuv420p10le','yuv422p12le','yuv444p16le'):
            src=a.fixtures/(src_fmt+'-unspecified.mkv')
            for target in ('yuv420p','yuv422p','yuv444p','yuv420p10le','yuv422p12le','yuv444p16le'):
                if target==src_fmt:continue
                for flags in ('bicubic','bicubic+accurate_rnd'):
                    compare(src,['-vf',f'scale=47:35:flags={flags}','-pix_fmt',target],'sample-conversion')
        negatives=[]
        for opts in (['-vf','scale=48:32','-c:v','copy'],['-vf','scale=48:32:flags=nonsense','-c:v','ffv1'],
                     ['-vf','unsupported_filter=7','-c:v','ffv1'],['-vf','scale=iw/0:ih','-c:v','ffv1']):
            out=d/'invalid.mkv'
            r=subprocess.run([a.wedeo,'ffmpeg','-i',src,*opts,out],capture_output=True)
            negatives.append(dict(options=opts,refused=bool(r.returncode) and not out.exists()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(a.wedeo.read_bytes()).hexdigest(),cases=cases,negative=negatives),indent=2)+'\n')
    print(sum(r['exact'] for r in cases),'of',len(cases),'exact',flush=True)
    return not(all(r['exact'] for r in cases) and all(r['refused'] for r in negatives))

if __name__=='__main__':raise SystemExit(main())
