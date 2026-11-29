#!/usr/bin/env python3
"""Qualify tight raw file/pipe video framing, clocks, seeking, EOS and sample identity."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path
from check_program_stream import run

def frame_bytes(fmt,w,h):
    bps=2 if ('le' in fmt or 'be' in fmt) else 1
    if fmt in ('rgb24','bgr24'):return w*h*3
    if fmt in ('rgba','bgra','argb','abgr'):return w*h*4
    if fmt in ('yuyv422','uyvy422'):return ((w+1)//2)*4*h
    if fmt in ('nv12','nv21','p010le'):return (w*h+2*((w+1)//2)*((h+1)//2))*bps
    if fmt.startswith('gray'):return w*h*bps
    cw=(w+1)//2 if '420' in fmt or '422' in fmt else w
    ch=(h+1)//2 if '420' in fmt else h
    return (w*h*(2 if 'yuva' in fmt or 'gbra' in fmt else 1)+2*cw*ch)*bps

def main():
    parser=argparse.ArgumentParser()
    for k in ('ffmpeg','ffprobe','wedeo','receipt'):
        parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    sha=lambda b:hashlib.sha256(b).hexdigest()
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);file=tmp/'input.raw'
        for fmt in ('rgb24','bgr24','rgba','bgra','argb','abgr','gbrp','gbrp10le','gbrap12le','gray','gray16le',
                    'yuv420p','yuva420p','yuv422p10le','yuv444p12le','yuva444p16le','nv12','nv21','p010le','yuyv422','uyvy422'):
            w,h=35,19
            size=frame_bytes(fmt,w,h)
            data=bytes((k*29+(k//17)*41+5*(k//size))&255 for k in range(size*7))
            if '10le' in fmt or '12le' in fmt:
                mask=(1<<(10 if '10le' in fmt else 12))-1
                data=b''.join(((i*83+i//13)&mask).to_bytes(2,'little') for i in range(len(data)//2))
            file.write_bytes(data)
            opts=['-f','rawvideo','-video_size',f'{w}x{h}','-pixel_format',fmt,'-framerate','30000/1001']
            probe=['-show_packets','-show_data_hash','sha256','-show_entries','packet=pts,dts,duration,pos,size,flags,data_hash:stream=width,height,pix_fmt,time_base,avg_frame_rate,r_frame_rate,bit_rate,codec_tag_string,codec_tag','-of','json']
            expected=json.loads(run(a.ffprobe,'-v','error',*opts,*probe,file))
            for src,wire in ((file,None),('pipe:0',data)):
                got=json.loads(run(a.wedeo,'ffprobe',*opts,*probe,src,data=wire))
                for k in ('streams','packets'):
                    assert [{k:v for k,v in p.items() if k!='side_data_list'} for p in got[k]]==expected[k],(fmt,src,k,got[k][:1],expected[k][:1])
                for codec in ('copy','rawvideo'):
                    args=[*opts,'-i',src,'-map','0:v:0','-c:v',codec,'-f','rawvideo','pipe:1']
                    assert run(a.wedeo,'ffmpeg',*args,data=wire)==data,(fmt,src,codec)
            cut=[*opts,'-ss','0.1','-i',file,'-frames:v','2','-c:v','rawvideo','-f','rawvideo','pipe:1']
            expected_cut=run(a.ffmpeg,'-v','error',*cut)
            assert expected_cut and run(a.wedeo,'ffmpeg',*cut)==expected_cut,(fmt,'seek')
            archive=False
            if fmt in ('bgra','rgba','argb','abgr','gray16le','yuv420p','yuva420p','yuv422p10le','yuv444p12le','gbrp10le','yuva444p16le'):
                out=tmp/'archive.mkv'
                run(a.wedeo,'ffmpeg','-y',*opts,'-i','pipe:0','-map','0:v:0','-c:v','ffv1',out,data=data)
                assert run(a.ffmpeg,'-v','error','-i',out,'-fps_mode','passthrough','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1')==data
                archive=True
            container_copy=False
            if fmt!='p010le':
                copy=tmp/'raw.mkv'
                run(a.wedeo,'ffmpeg','-y',*opts,'-i',file,'-map','0:v:0','-c:v','copy',copy)
                for command in ([a.wedeo,'ffmpeg'],[a.ffmpeg,'-v','error','-threads','1']):
                    restored=run(*command,'-i',copy,'-map','0:v:0','-pix_fmt',fmt,'-c:v','rawvideo','-f','rawvideo','pipe:1')
                    assert restored==data,(fmt,'uncompressed Matroska',command)
                container_copy=True
            rows.append(dict(format=fmt,frame_bytes=size,pictures=7,input_sha256=sha(data),rate='30000/1001',
                             packets=expected['packets'],pipe_and_file=True,archive=archive,matroska_copy=container_copy,seek_sha256=sha(expected_cut)))
            print(fmt,flush=True)
        opts=['-f','rawvideo','-video_size','35x19','-pixel_format','rgb24']
        one=bytes((i*7)&255 for i in range(35*19*3))
        out=tmp/'held.rgb'
        proc=subprocess.Popen([a.wedeo,'ffmpeg','-y',*opts,'-i','pipe:0','-frames:v','1','-c:v','rawvideo',out],
                              stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        try:
            proc.stdin.write(one);proc.stdin.flush()
            assert proc.wait(timeout=8)==0 and out.read_bytes()==one
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdin.close()
        inferred=tmp/'frames.rgb'
        inferred.write_bytes(one*3)
        for spelling in ('-r','-framerate'):
            args=['-video_size','35x19','-pixel_format','rgb24',spelling,'24','-i',inferred,'-frames:v','2','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
            assert run(a.wedeo,'ffmpeg',*args)==run(a.ffmpeg,'-v','error',*args)==one*2
        neg=[]
        for args,wire in [(opts,one[:-1]),(['-f','rawvideo','-pixel_format','rgb24'],one),
                          (opts+['-framerate','0/1'],one),(opts+['-framerate','-0.5'],one),(opts+['-video_size','0x0'],one)]:
            r=subprocess.run([a.wedeo,'ffmpeg',*args,'-i','pipe:0','-f','rawvideo','pipe:1'],input=wire,capture_output=True)
            assert r.returncode and not r.stdout
            neg.append(r.stderr.decode(errors='replace').strip())
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows,held_open=True,inferred_extension=True,input_rate_alias=True,negative=neg),indent=2)+'\n')

if __name__=='__main__':main()
