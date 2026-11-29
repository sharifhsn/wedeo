#!/usr/bin/env python3
"""Compare the normal scaler entry points with FFmpeg on complete independent decoded planes."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path
from fractions import Fraction
from check_program_stream import run

def signature(probe,movie):
    fields = "stream=width,height,pix_fmt,sample_aspect_ratio,color_range,chroma_location,time_base:frame=pts"
    result = json.loads(run(probe, "-v", "error", "-select_streams", "v:0", "-show_frames",
                            "-show_entries", fields, "-of", "json", movie))
    stream, = result["streams"]
    time_base = Fraction(stream.pop("time_base"))
    return stream, [str(frame["pts"] * time_base) for frame in result["frames"]]


def pixels(ff,movie):
    return run(ff,"-v","error","-i",movie,"-fps_mode","passthrough","-threads","1","-f","rawvideo","pipe:1")

def fixture(a,fmt,root,loc,bars=False):
    src=root/(fmt+"-"+loc+("-bars" if bars else "")+".mkv")
    w,h=82,58
    depth=16 if "16le" in fmt else 12 if "12le" in fmt else 10 if "10le" in fmt else 8
    channel_count=1 if "gray" in fmt else 4 if ("yuva" in fmt or "gbra" in fmt) else 3
    data=bytearray()
    for t in range(3):
        for plane in range(channel_count):
            cw=w//2 if plane in (1,2) and ("420" in fmt or "422" in fmt) else w
            ch=h//2 if plane in (1,2) and "420" in fmt else h
            mask=(1<<depth)-1
            for y in range(ch):
                for x in range(cw):
                    v=((x*59+y*31+t*299+plane*543)*(y%7+1))&mask
                    if bars and y<7:
                        level=(0,mask,16<<(depth-8),235<<(depth-8),240<<(depth-8),1,mask-1)
                        v=level[(x//7)%len(level)]
                    data.extend(v.to_bytes(2 if depth>8 else 1,'little'))
    run(a.generator,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt',fmt,'-r','25','-i','pipe:0',
        '-vf','setsar=4/3','-c:v','ffv1','-threads','1','-level','3','-chroma_sample_location',loc,'-output_ts_offset','0.16',src,data=data)
    return src

def main():
    parser=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','ffprobe','generator','fixtures','receipt'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument("--extended",action="store_true")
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
            facts=dict(source=src.name,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),options=opts,label=label,
                       entry_point="transcode" if cli=="native" else "ffmpeg",stdin=pipe,stream=ws,oracle_stream=rs,timestamps=wt,oracle_timestamps=rt,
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
        if a.extended:
            for fmt in ('yuv420p','yuv422p12le','gray16le'):
                source=a.fixtures/(fmt+'-unspecified.mkv')
                for geo in ('47:35','120:76','82:32'):
                    for flags in ('area','bicublin','gauss','sinc','spline','experimental','bicubic:param0=0.25:param1=0.33',
                                  'lanczos:param0=4','gauss:param0=2','experimental:param0=2'):
                        compare(source,['-vf',f'scale={geo}:flags={flags}'],'extra-kernel')
            src=a.fixtures/'yuv420p-unspecified.mkv'
            for loc1,loc2 in (('left','center'),('center','center'),('bottom','topleft'),('topleft','bottom')):
                compare(src,['-vf',f'scale=47:35:in_chroma_loc={loc1}:out_chroma_loc={loc2}'],'explicit-chroma')
            compare(src,['-vf','scale=w=trunc(iw/3/hsub)*hsub:h=trunc(ih/3/ovsub)*ovsub','-pix_fmt','yuv444p'],'chroma-variables')
            compare(src,['-vf','scale=size=42x32'],'size-syntax')
            compare(src,['-vf','scale=42x32'],'size-syntax')

            for fmt in ('yuv420p','yuv420p10le','yuv422p12le','yuv444p16le','gray16le'):
                src=a.fixtures/(fmt+'-unspecified.mkv')
                choices=({'yuv420p':['yuv420p10le','yuv420p16le'],'yuv420p10le':['yuv420p','yuv420p12le'],
                          'yuv422p12le':['yuv422p','yuv422p10le'],'yuv444p16le':['yuv444p','yuv444p10le','yuv444p12le'],
                          'gray16le':['gray']}[fmt])
                for target in choices:
                    compare(src,['-vf',f'format=pix_fmts={target}'],'format')
                    compare(src,['-pix_fmt',target],'implicit-format')
            src=a.fixtures/'yuv422p12le-unspecified.mkv'
            for filt in ('scale=47:35:flags=lanczos,format=yuv420p','format=yuv420p,scale=47:35:flags=lanczos',
                         'scale=iw/2:ih/2,format=yuv444p16le,scale=40:30,format=yuv420p'):
                compare(src,['-vf',filt],'format-chain')

            for fmt in ('yuv420p','yuv420p10le','yuv422p12le','yuv444p16le'):
                source=fixture(a,fmt,a.fixtures,'unspecified',bars=True)
                for geo in ('47:35','iw:ih'):
                    for in_range,out_range in (('pc','tv'),('tv','pc'),('tv','tv'),('pc','pc')):
                        compare(source,['-vf',f'scale={geo}:in_range={in_range}:out_range={out_range}'],'color-range')
                        compare(source,['-vf',f'scale={geo}:in_range={in_range}:out_range={out_range}','-color_range',out_range],'explicit-output-range')
            for source_fmt,target in (
                ('gray16le','yuv420p'),('gray','yuv444p16le'),('yuv422p12le','gray16le'),
                ('yuv420p','yuva420p'),('yuva420p','yuv422p10le'),('gray','yuva420p'),
            ):
                source=a.fixtures/(source_fmt+'-unspecified.mkv')
                compare(source,['-vf',f'scale=47:35,format={target}'],'component-conversion')
            for fmt in ('yuv420p','gray16le','yuv422p12le'):
                big=a.fixtures/(fmt+'-cascade.mkv')
                run(a.generator,'-v','error','-y','-f','lavfi','-i','testsrc2=s=640x256:r=25','-frames:v','2',
                    '-threads','1','-pix_fmt',fmt,'-c:v','ffv1',big)
                for f in ('scale=4:4:flags=bicubic','scale=7:5:flags=lanczos+accurate_rnd','scale=12:8:flags=sinc'):
                    compare(big,['-vf',f],'cascade')
            # Matroska's pixel units have independent default dimensions. Its
            # physical units and display-ratio units also carry the display aspect.
            from check_hevc_annexb_output import ebml,uint
            from check_hevc_encode import inspect_packets,as_bytes
            ffv=a.fixtures/'yuv420p-unspecified.mkv'
            pkts=inspect_packets(a.ffprobe,ffv)
            codec=as_bytes(pkts['streams'][0]['extradata'])
            head=ebml(0x1a45dfa3,uint(0x4286,1)+uint(0x42f7,1)+uint(0x42f2,4)+uint(0x42f3,8)+ebml(0x4282,b'matroska')+uint(0x4287,4)+uint(0x4285,2))
            info=ebml(0x1549a966,uint(0x2ad7b1,1000000)+ebml(0x4d80,b'Wedeo scale QA')+ebml(0x5741,b'Wedeo scale QA'))
            blocks=b''.join(ebml(0xa3,b'\x81'+(i*40).to_bytes(2,'big')+bytes([128 if 'K' in pkt['flags'] else 0])+as_bytes(pkt['data'])) for i,pkt in enumerate(pkts['packets']))
            for unit,dw,dh in ((0,143,None),(0,None,71),(1,263,129),(2,77,113),(3,16,9)):
                src=d/f'display-{unit}-{dw}-{dh}.mkv'
                video=uint(0xb0,82)+uint(0xba,58)+uint(0x54b2,unit)
                if dw is not None:video+=uint(0x54b0,dw)
                if dh is not None:video+=uint(0x54ba,dh)
                track=ebml(0xae,uint(0xd7,1)+uint(0x73c5,1)+uint(0x83,1)+ebml(0x86,b'V_FFV1')+ebml(0x63a2,codec)+uint(0x23e383,40000000)+ebml(0xe0,video))
                src.write_bytes(head+ebml(0x18538067,info+ebml(0x1654ae6b,track)+ebml(0x1f43b675,uint(0xe7,0)+blocks)))
                compare(src,['-vf','scale=47:35'],'display-units')
        # One decoded output is untouched while the indexed filter changes the other.
        dual=a.fixtures/'two-videos.mkv'
        run(a.generator,'-v','error','-y','-i',a.fixtures/'yuv420p-unspecified.mkv','-i',a.fixtures/'gray16le-unspecified.mkv',
            '-map','0:v:0','-map','1:v:0','-c','copy',dual)
        groups=[]
        for i,cmd in enumerate(([a.ffmpeg,'-v','error'],[a.wedeo,'ffmpeg'])):
            movie=d/f'mapped-{i}.mkv'
            run(*cmd,'-y','-copyts','-i',dual,'-map','0:v','-filter:v:1','scale=39:31:flags=bilinear','-c:v','ffv1',movie)
            tracks=json.loads(run(a.ffprobe,'-v','error','-show_entries','stream=width,height,pix_fmt,sample_aspect_ratio','-of','json',movie))['streams']
            for j,t in enumerate(tracks):
                raw=run(a.ffmpeg,'-v','error','-i',movie,'-map',f'0:v:{j}','-fps_mode','passthrough','-threads','1','-f','rawvideo','pipe:1')
                t['decoded_sha256']=hashlib.sha256(raw).hexdigest()
            groups.append(tracks)
        assert groups[0]==groups[1] and [(t['width'],t['height']) for t in groups[0]]==[(82,58),(39,31)]
        negatives=[]
        for opts in (['-vf','scale=48:32','-c:v','copy'],['-vf','scale=48:32:flags=nonsense','-c:v','ffv1'],
                     ['-vf','unsupported_filter=7','-c:v','ffv1'],['-vf','scale=iw/0:ih','-c:v','ffv1']):
            out=d/'invalid.mkv'
            r=subprocess.run([a.wedeo,'ffmpeg','-i',src,*opts,out],capture_output=True)
            negatives.append(dict(options=opts,refused=bool(r.returncode) and not out.exists()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=hashlib.sha256(a.wedeo.read_bytes()).hexdigest(),ffmpeg_sha256=hashlib.sha256(a.ffmpeg.read_bytes()).hexdigest(),
        ffprobe_sha256=hashlib.sha256(a.ffprobe.read_bytes()).hexdigest(),cases=cases,mapped_tracks=groups[1],negative=negatives),indent=2)+'\n')
    print(sum(r['exact'] for r in cases),'of',len(cases),'exact',flush=True)
    return not(all(r['exact'] for r in cases) and all(r['refused'] for r in negatives))

if __name__=='__main__':raise SystemExit(main())
