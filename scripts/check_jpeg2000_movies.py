#!/usr/bin/env python3
"""Compare JPEG 2000 movie discovery, decoded planes, A/V copies and lossless archives."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
import wave
from fractions import Fraction
from pathlib import Path


def call(command, data=None):
    return subprocess.run(command, input=data, capture_output=True, timeout=90)


def run(command, data=None):
    result=call(command,data)
    if result.returncode:
        raise RuntimeError(f'{command}: {result.stderr.decode(errors="replace")[-360:]}')
    return result.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload_info(probe, path, track):
    r=json.loads(run([probe,'-v','error','-select_streams',track,'-show_packets','-show_data_hash','sha256',
                      '-show_entries','packet=pts,dts,duration,flags,data_hash:stream=time_base,codec_name,pix_fmt','-of','json',path]))
    packets=r['packets'];tb=Fraction(r['streams'][0]['time_base'])
    return [p['data_hash'] for p in packets],[(p['pts']*tb,p['dts']*tb,p['duration']*tb) for p in packets],r['streams'][0]


def main():
    args=argparse.ArgumentParser()
    for key in ('wedeo','oracle','fixtures','receipt'):args.add_argument('--'+key,required=True,type=Path)
    a=args.parse_args();a.fixtures.mkdir(parents=True,exist_ok=True)
    ff,fp=a.oracle,a.oracle.with_name('ffprobe')
    duration='24000/1001'; pictures=9
    pcm=b''.join(struct.pack('<h',(i*1877)%65536-32768) for i in range(6006))
    wav=a.fixtures/'timeline.wav'
    with wave.open(str(wav),'wb') as out:out.setparams((1,2,16000,0,'NONE',''));out.writeframes(pcm)
    rows=[]; archives=[]; negatives=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for fmt,w,h,elems,bits in [('rgb24',33,25,33*25*3,8),('rgba64le',32,24,32*24*4,16),
                                   ('yuv420p',33,25,33*25+2*17*13,8),('yuv422p10le',34,25,34*25*2,10),
                                   ('gray16le',21,19,21*19,16),('ya8',33,25,33*25*2,8),
                                   ('yuva444p16le',32,24,32*24*4,16),('yuv444p12le',32,24,32*24*3,12)]:
            raw=b''.join(((i*179+53*i*i+3) % (1<<bits)).to_bytes(1 if bits==8 else 2,'little') for i in range(elems*pictures))
            for ext in ('avi','mov','mp4','mkv'):
                src=a.fixtures/(fmt+'.'+ext)
                # A raw codestream is ambiguous for 4:4:4 YCbCr without a JP2 colour box.
                packaging='jp2' if '444' in fmt else 'j2k'
                maps=['-map','0:v','-map','0:a']
                run([ff,'-v','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt',fmt,'-framerate',duration,'-i','pipe:0',
                     '-i',wav,'-map','0:v','-map','1:a','-c:v','jpeg2000','-threads','1','-pred','1','-format',packaging,
                     '-c:a','pcm_s16le',*(['-movflags','faststart'] if ext in ('mov','mp4') else []),src],raw)
                video=['-map','0:v','-fps_mode','passthrough','-pix_fmt',fmt,'-f','rawvideo','pipe:1']
                audio=['-map','0:a','-f','s16le','pipe:1']
                ref=run([ff,'-v','error','-i',src,*video])
                assert raw==ref and pcm==run([ff,'-v','error','-i',src,*audio]),(fmt,ext,'source/oracle')
                wire=src.read_bytes(); hashes,_,info=payload_info(fp,src,'v')
                assert info['pix_fmt']==fmt and len(hashes)==pictures,(fmt,info)
                target={'avi':'mov','mkv':'mp4','mp4':'mkv','mov':'avi'}[ext]
                out=tmp/('native.'+target);stock=tmp/('ref.'+target)
                run([ff,'-v','error','-y','-i',src,*maps,'-c','copy',stock])
                stock_hashes,stock_time,_=payload_info(fp,stock,'v');assert stock_hashes==hashes
                for pipe in (False,True):
                    path,data=('pipe:0',wire) if pipe else (src,None)
                    proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',path],data))
                    assert proof['verified'] and proof['decoded_tracks'][0]['video_pictures']==pictures
                    decoded=run([a.wedeo,'ffmpeg','-i',path,*video],data)
                    assert decoded==ref,(fmt,ext,pipe,'decoded',len(decoded))
                    run([a.wedeo,'ffmpeg','-y','-i',path,*maps,'-c','copy',out],data)
                    actual,clocks,stream=payload_info(fp,out,'v')
                    assert actual==hashes and len(clocks)==len(stock_time)
                    tolerance=Fraction(1,1000) if ext=='mkv' or target=='mkv' else Fraction(1,90000)
                    assert all(abs(x-y)<=tolerance for u,v in zip(clocks,stock_time) for x,y in zip(u,v)),(fmt,ext,clocks[:3],stock_time[:3])
                    assert run([ff,'-v','error','-i',out,*video])==ref and run([ff,'-v','error','-i',out,*audio])==pcm
                    rows.append(dict(fmt=fmt,input=ext,target=target,pipe=pipe,input_sha256=sha(wire),pixels_sha256=sha(decoded),
                                     pcm_sha256=sha(pcm),samples=len(pcm)//2,pictures=pictures,hashes=actual,
                                     clock=[[str(x) for x in row] for row in clocks],max_clock_error=str(max(abs(x-y) for u,v in zip(clocks,stock_time) for x,y in zip(u,v)))))
                if ext=='mov' and fmt in ('gray16le','yuv420p','yuv422p10le','yuva444p16le','yuv444p12le'):
                    arch=tmp/'archive.mkv'
                    run([a.wedeo,'ffmpeg','-y','-i',src,*maps,'-c:v','ffv1','-c:a','copy',arch])
                    assert run([ff,'-v','error','-i',arch,*video])==ref and run([ff,'-v','error','-i',arch,*audio])==pcm
                    archives.append(dict(fmt=fmt,pixels_sha256=sha(ref),samples=len(pcm)//2))
        good=a.fixtures/'rgb24.mov'
        last=json.loads(run([fp,'-v','error','-select_streams','v','-show_entries','packet=pos,size','-of','json',good]))['packets'][-1]
        bad=bytearray(good.read_bytes());pos=int(last['pos']);assert bad[pos:pos+2]==b'\xff\x4f';bad[pos]=0
        f=tmp/'damaged.mov';f.write_bytes(bad)
        for pipe in (False,True):
            p=call([a.wedeo,'inspect','--verify','--picture-hash','--json','pipe:0' if pipe else f],bad if pipe else None)
            assert p.returncode and (not p.stdout or not json.loads(p.stdout)['verified'])
            negatives.append(dict(pipe=pipe,reason=p.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),
                                         cases=rows,archives=archives,negative=negatives),indent=2)+'\n')
    print(len(rows),'file/pipe native decodes and A/V copies,', len(archives),'lossless transcodes,',len(negatives),'damaged-picture refusals')


if __name__=='__main__':main()
