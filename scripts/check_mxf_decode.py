#!/usr/bin/env python3
"""Compare MXF material tracks, physical packets, presentation, seek windows and remux output."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
import wave
from fractions import Fraction
from pathlib import Path


def sha(data):return hashlib.sha256(data).hexdigest()


def call(args,data=None):
    return subprocess.run(args,input=data,capture_output=True,timeout=90)


def run(args,data=None):
    p=call(args,data)
    if p.returncode:raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-460:]}')
    return p.stdout


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','fixtures','partial','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();ff=a.oracle;fp=ff.with_name('ffprobe')
    a.fixtures.mkdir(parents=True,exist_ok=True)
    rng=[('pal',25,1,'yuv422p10le','jpeg2000',2,16,'01:02:03:04'),
         ('ntsc',30000,1001,'yuv422p10le','jpeg2000',2,24,'01:02:03;04'),
         ('prores',24,1,'yuv422p10le','prores_ks',1,24,'04:03:02:01')]
    cases=[]; archive=[]; seeks=[]; negative=[]
    fields=['-show_packets','-show_data_hash','sha256','-show_entries',
            'packet=stream_index,pts,dts,duration,size,pos,flags,data_hash:stream=index,codec_name,width,height,pix_fmt,time_base,sample_rate,channels,start_pts,duration_ts:format_tags=timecode',
            '-of','json']
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        inputs=[]
        for label,num,den,pixel,codec,channels,bits,tc in rng:
            frames=15;w,h=96,64;fps=f'{num}/{den}'; ns=round(Fraction(frames*den*48000,num))
            pcm=b''.join((((i*977+31*i*i)%(1<<bits))-(1<<(bits-1))).to_bytes(bits//8,'little',signed=True) for i in range(ns*channels))
            audio=tmp/'sound.wav'
            with wave.open(str(audio),'wb') as wf:wf.setparams((channels,bits//8,48000,0,'NONE',''));wf.writeframes(pcm)
            # Legal-range YUV with nonzero low 10-bit values.
            raw=b''.join(struct.pack('<H',64+(n*131+n//7)%850) for n in range(w*h*2*frames))
            for mode in ('mxf','mxf_opatom'):
                f=a.fixtures/f'{label}-{mode}.mxf'
                snd=['-i',audio,'-map','0:v','-map','1:a','-c:a',f'pcm_s{bits}le'] if mode=='mxf' else ['-map','0:v']
                encoder_opts=['-pred','1','-format','j2k'] if codec=='jpeg2000' else ['-profile:v','2']
                run([ff,'-v','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt',pixel,'-framerate',fps,'-i','pipe:0',*snd,
                     '-c:v',codec,'-threads','1',*encoder_opts,'-timecode',tc,'-f',mode,f],raw)
                inputs.append((label+'-'+mode,f,pixel,bits,tc))
        # SMPTE ST 377 allows a run-in up to 64 KiB before the partition key.
        late=a.fixtures/'late-header.mxf'
        late.write_bytes(b'R'*65500+inputs[0][1].read_bytes())
        inputs.append(('late-header',late,inputs[0][2],inputs[0][3],inputs[0][4]))
        inputs.append(('partial-pcm',a.partial,None,24,None))
        for name,src,pix,bits,tc in inputs:
            wire=src.read_bytes()
            reference=json.loads(run([fp,'-v','error',*fields,src]))
            streams=reference['streams']; has_audio=any(s['codec_name'].startswith('pcm_') for s in streams)
            if tc:assert reference['format']['tags']['timecode']==tc
            v=['-map','0:v','-fps_mode','passthrough','-pix_fmt',pix,'-f','rawvideo','pipe:1'] if pix else []
            au=['-map','0:a','-f',f's{bits}le','pipe:1']
            pixels=run([ff,'-v','error','-i',src,*v]) if pix else b''
            sound=run([ff,'-v','error','-i',src,*au]) if has_audio else b''
            if name=='partial-pcm':assert len(sound)==19737*3 and reference['packets'][-1]['duration']==537
            for pipe in (False,True):
                target,data=('pipe:0',wire) if pipe else (src,None)
                got=json.loads(run([a.wedeo,'ffprobe','-v','error',*fields,target],data))
                assert got['packets']==reference['packets'],(name,pipe,'packets',next(((x,y) for x,y in zip(got['packets'],reference['packets']) if x!=y),None))
                assert got['streams']==streams,(name,'streams',got['streams'],streams)
                if tc:assert got['format']['tags']['timecode']==tc
                proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',target],data))
                assert proof['verified']
                if pix:
                    assert proof['decoded_tracks'][0]['video_pictures']==15
                    assert run([a.wedeo,'ffmpeg','-i',target,*v],data)==pixels
                if has_audio:
                    assert run([a.wedeo,'ffmpeg','-i',target,*au],data)==sound
                cases.append(dict(name=name,pipe=pipe,input_sha256=sha(wire),packets=len(reference['packets']),
                                  clock_payload_position_digest=sha(json.dumps(got['packets'],sort_keys=True).encode()),
                                  streams=streams,video_sha256=sha(pixels) if pix else None,audio_sha256=sha(sound) if sound else None,
                                  timecode=got.get('format',{}).get('tags',{}).get('timecode')))
                out=tmp/'copy.mov';maps=(['-map','0:v'] if pix else [])+(['-map','0:a'] if has_audio else [])
                run([a.wedeo,'ffmpeg','-y','-i',target,*maps,'-c','copy',out],data)
                if has_audio:assert run([ff,'-v','error','-i',out,*au])==sound
                if pix:
                    assert run([ff,'-v','error','-i',out,*v])==pixels
                    packets=json.loads(run([fp,'-v','error','-select_streams','v','-show_packets','-show_data_hash','sha256',
                                            '-show_entries','packet=pts,dts,duration,data_hash:stream=time_base','-of','json',out]))
                    tb=Fraction(streams[0]['time_base']);dest_tb=Fraction(packets['streams'][0]['time_base'])
                    source_packets=[r for r in reference['packets'] if r['stream_index']==0]
                    assert len(source_packets)==len(packets['packets'])
                    for r,q in zip(source_packets,packets['packets']):
                        assert r['data_hash']==q['data_hash'] and all(r[k]*tb==q[k]*dest_tb for k in ('pts','dts','duration')),(name,r,q)
                archive.append(dict(name=name,pipe=pipe,pictures=15 if pix else 0,pcm_bytes=len(sound)))
            for when in ('0.04','0.13','0.207','0.32'):
                for stream,opts in ([('video',v)] if pix else [])+([('audio',au)] if has_audio else []):
                    args=['-ss',when,'-i',src,*opts]
                    expect=run([ff,'-v','error',*args]);actual=run([a.wedeo,'ffmpeg',*args])
                    assert expect==actual,(name,stream,when,len(expect),len(actual))
                    seeks.append(dict(name=name,stream=stream,seek=when,bytes=len(actual),sha256=sha(actual)))
        # Remove actual coded essence, leaving valid header metadata before it.
        good=inputs[0][1]
        report=json.loads(run([fp,'-v','error',*fields,good]));cut=report['packets'][-2]
        data=good.read_bytes()[:int(cut['pos'])+int(cut['size'])//2];bad=tmp/'cut.mxf';bad.write_bytes(data)
        for pipe in (False,True):
            r=call([a.wedeo,'inspect','--verify','--picture-hash','--json','pipe:0' if pipe else bad],data if pipe else None)
            assert r.returncode and (not r.stdout or not json.loads(r.stdout)['verified'])
            negative.append(dict(pipe=pipe,error=r.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),
                                         cases=cases,archives=archive,seeks=seeks,negative=negative),indent=2)+'\n')
    print(len(cases),'complete file/pipe reports,',len(archive),'MOV copies,',len(seeks),'seek windows and',len(negative),'refusals')


if __name__=='__main__':main()
