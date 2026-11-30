#!/usr/bin/env python3
"""Compare finished Wedeo and FFmpeg Motion JPEG exports, including chroma, clock and quality."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def run(args, data=None):
    p = subprocess.run(args, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-450:]}')
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(ff, name):
    r = json.loads(run([ff.with_name('ffprobe'),'-v','error','-show_entries',
                        'stream=codec_name,width,height,time_base,pix_fmt,color_range:frame=pts,duration,key_frame,pict_type',
                        '-of','json',name]))
    return r['streams'][0], r['frames']


def decode(ff, name, pix=None):
    return run([ff,'-v','error','-i',name,'-map','0:v','-fps_mode','passthrough',
                *(['-pix_fmt',pix] if pix else []),'-f','rawvideo','pipe:1'])


def compare(source, result, w, h, count):
    assert len(result)==len(source) and len(result)%count==0
    step=len(result)//count
    errors=sum((x-y)**2 for i in range(0,len(result),step)
               for x,y in zip(result[i:i+w*h],source[i:i+w*h]))
    return 10*math.log10(255**2*w*h*count/max(1,errors))


def main():
    parser=argparse.ArgumentParser()
    for k in ('wedeo','oracle','fixtures','receipt'):
        parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    ff=a.oracle
    rows, controls=[],[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for wh in ('65x47','96x64'):
            w,h=map(int,wh.split('x'))
            for sampling in ('420','422','444'):
                src=a.fixtures/f'{sampling}-{wh}.avi'
                source=decode(ff,src)
                for fmt in ('avi','mkv','mov','mp4'):
                    ref=tmp/f'reference.{fmt}'
                    run([ff,'-y','-v','error','-i',src,'-map','0:v','-threads','1',
                         '-c:v','mjpeg','-q:v','2','-fps_mode','passthrough',ref])
                    rs,rf=inspect(ff,ref)
                    ref_psnr=compare(source,decode(ff,ref),w,h,9)
                    assert ref_psnr >= 30
                    record=dict(source=src.name,format=fmt,input_sha256=sha(src.read_bytes()),
                                reference_psnr_db=ref_psnr,reference_bytes=ref.stat().st_size,exports=[])
                    for q in (35,92):
                        out=tmp/f'native.{fmt}'
                        pipe=(q==35)
                        data=run([a.wedeo,'ffmpeg','-y','-i','pipe:0' if pipe else src,'-map','0:v',
                                  '-c:v','mjpeg','-jpeg_quality',str(q),'-fps_mode','passthrough',
                                  '-f', 'matroska' if fmt=='mkv' else fmt,'pipe:1' if pipe else out],
                                 src.read_bytes() if pipe else None)
                        if pipe: out.write_bytes(data)
                        st,frames=inspect(ff,out)
                        assert len(frames)==len(rf)==9 and all(f['key_frame']==1 and f['pict_type']=='I' for f in frames)
                        assert (st['codec_name'],st['width'],st['height'],st['pix_fmt'],st['color_range'])==('mjpeg',w,h,'yuvj'+sampling+'p','pc')
                        tb,rb=Fraction(st['time_base']),Fraction(rs['time_base'])
                        assert all(abs(f['pts']*tb-r['pts']*rb)<=Fraction(1,1000) and
                                   abs(f['duration']*tb-r['duration']*rb)<=Fraction(1,1000)
                                   for f,r in zip(frames,rf)),(src,fmt,frames,rf)
                        pixels=decode(ff,out)
                        psnr=compare(source,pixels,w,h,9)
                        proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',out]))
                        assert proof['verified'] and proof['decoded_units']==9
                        packets=json.loads(run([ff.with_name('ffprobe'),'-v','error','-show_entries','packet=size',
                                                '-of','json',out]))['packets']
                        record['exports'].append(dict(quality=q,pipe=pipe,luma_psnr_db=psnr,pictures=len(frames),
                                                      coded_bytes=sum(int(p['size']) for p in packets),
                                                      decoded_sha256=sha(pixels),pts=[str(f['pts']*tb) for f in frames]))
                    low,high=record['exports']
                    assert high['luma_psnr_db']>=30 and high['luma_psnr_db']>low['luma_psnr_db'] and high['coded_bytes']>low['coded_bytes'],record
                    rows.append(record)
        # Check raw gray and a limited-range source separately from the JPEG-to-JPEG matrix.
        gray=bytes((i*13+i//15)%256 for i in range(15*13*6))
        gray_out=tmp/'gray.avi'
        run([a.wedeo,'ffmpeg','-y','-f','rawvideo','-pix_fmt','gray','-s','15x13','-framerate','12',
             '-i','pipe:0','-c:v','mjpeg','-q:v','2',gray_out],gray)
        assert inspect(ff,gray_out)[0]['pix_fmt']=='gray'
        g=compare(gray,decode(ff,gray_out),15,13,6)
        assert g>30
        limited=bytes(16+(i*5)%220 for i in range(32*24))*4
        # The pinned reference expands legal-range luma to JPEG full range.
        image=b''.join(limited[i*32*24:(i+1)*32*24]+bytes([128])*(16*12*2) for i in range(4))
        feed=['-f','rawvideo','-pix_fmt','yuv420p','-s','32x24','-framerate','12','-i','pipe:0']
        ref=run([ff,'-v','error',*feed,'-pix_fmt','yuvj420p','-f','rawvideo','pipe:1'],image)
        out=tmp/'expanded.avi'
        run([a.wedeo,'ffmpeg','-y',*feed,'-c:v','mjpeg','-jpeg_quality','95',out],image)
        assert inspect(ff,out)[0]['color_range']=='pc'
        expanded=compare(ref,decode(ff,out),32,24,4)
        assert expanded>34
        source=a.fixtures/'420-65x47.avi'
        for options in (['-jpeg_quality','0'],['-q:v','32'],['-q:v','3','-jpeg_quality','80'],
                        ['-color_range','tv'],['-b:v','1M'],['-pix_fmt','yuv420p10le']):
            p=subprocess.run([a.wedeo,'ffmpeg','-i',source,'-c:v','mjpeg',*options,'-f','mp4','pipe:1'],capture_output=True,timeout=30)
            assert p.returncode and not p.stdout and (b'MJPEG' in p.stderr or b'video encoder' in p.stderr)
            controls.append(dict(options=options,error=p.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),
                                         cases=rows,gray_psnr_db=g,limited_to_full_psnr_db=expanded,rejected=controls),indent=2)+'\n')
    print(f'{len(rows)*2} native exports, {len(rows)} reference exports, gray control, {len(controls)} refusals')


if __name__=='__main__':
    main()
