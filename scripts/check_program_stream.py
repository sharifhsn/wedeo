#!/usr/bin/env python3
"""Check complete file and forward-only PES input against a pinned FFmpeg CLI."""
import argparse, array, hashlib, json, subprocess, tempfile, threading
from pathlib import Path

def run(*args,data=None):
    proc=subprocess.run(args,input=data,capture_output=True,timeout=90)
    if proc.returncode:raise RuntimeError(f"{args}: {proc.stderr.decode(errors='replace')[-450:]}")
    return proc.stdout

def sha(b):return hashlib.sha256(b).hexdigest()
def peak(a,b):
    assert len(a)==len(b) and a
    return max(abs(x-y) for x,y in zip(array.array('h',a),array.array('h',b)))
def extract(app,cli,path,crop=False):
    sub=['ffmpeg'] if cli else ['-v','error']
    return run(app,*sub,'-i',path,*(['-ss','0.4','-t','0.15'] if crop else []),'-map','0:a:0','-c:a','pcm_s16le','-f','s16le','pipe:1')
def decoded(app,path,fmt='yuv420p'):
    return run(app,'-v','error','-threads','1','-i',path,'-map','0:v:0','-fps_mode','passthrough','-threads','1','-f','rawvideo','-pix_fmt',fmt,'pipe:1')
def view(app,cli,f,data=None):
    opts=['-show_format','-show_streams','-show_packets','-show_data_hash','sha256','-of','json',f]
    return json.loads(run(app,*(['ffprobe'] if cli else ['-v','quiet']),*opts,data=data))
def packet(p):
    return tuple(p.get(k) for k in ('stream_index','pts','dts','duration','size','pos','flags','data_hash'))
def clocks(probe,path):
    from fractions import Fraction
    d=json.loads(run(probe,'-v','quiet','-select_streams','v:0','-show_frames','-show_entries','stream=time_base:frame=pts','-of','json',path))
    tb=Fraction(d['streams'][0]['time_base'])
    return [str(int(p['pts'])*tb) if 'pts' in p else None for p in d['frames']]

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','ffmpeg','ffprobe','mpeg-inputs','matrixbench','fixtures','receipt'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.fixtures.mkdir(parents=True,exist_ok=True)
    frames=46080;audio=bytearray()
    for i in range(frames):
        for c in (1,2):audio+=(int(14000*((i%(29*c))/(29*c)-0.5))).to_bytes(2,'little',signed=True)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        files=[]
        for mode,codec,mux in [(1,'mp2','mpeg'),(2,'mp2','vob'),(2,'ac3','dvd'),(2,'pcm_dvd','dvd')]:
            dest=a.fixtures/f'{mux}-{codec}-{mode}.mpg'
            run(a.ffmpeg,'-v','error','-y','-i',a.mpeg_inputs/f'mpeg{mode}-b.mkv','-f','s16le','-ar','48000','-ac','2','-i','pipe:0','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a',codec,*(['-b:a','192k'] if codec!='pcm_dvd' else []),'-f',mux,dest,data=bytes(audio))
            files.append(dest)
        for f in [*files,a.matrixbench]:
            wire=f.read_bytes();ref=view(a.ffprobe,False,f)
            vid=next(t for t in ref['streams'] if t['codec_type']=='video')
            vsha=sha(decoded(a.ffmpeg,f));info={}
            for source,data in [(f,None),('pipe:0',wire)]:
                got=view(a.wedeo,True,source,data)
                assert [(s.get('codec_name'),s.get('id')) for s in ref['streams']]==[(s.get('codec_name'),s.get('id')) for s in got['streams']],f
                expected=[packet(p) for p in ref['packets']]
                actual=[packet(p) for p in got['packets']]
                assert len(actual)==len(expected) and expected==actual,(f,source,next(((i,x,y) for i,(x,y) in enumerate(zip(expected,actual)) if x!=y),None))
                if data is None:
                    for k in ('start_time','duration'):assert abs(float(ref['format'][k])-float(got['format'][k]))<=.000001,(f,k,ref['format'][k],got['format'].get(k))
                    for t,u in zip(ref['streams'],got['streams']):
                        for k in ('start_pts','duration_ts','width','height','pix_fmt','channels','sample_rate'):assert t.get(k)==u.get(k),(f,k,t.get(k),u.get(k))
                proof=json.loads(run(a.wedeo,'inspect','--verify','--picture-hash','--json',source,data=data))
                vt=next(t for t in proof['decoded_tracks'] if t['media_type']=='video')
                assert proof['verified'] and vt['picture_sha256']==vsha and vt['video_pictures']==len(clocks(a.ffprobe,f))
                info=dict(input=f.name,input_sha=sha(wire),tracks=[s['codec_name'] for s in ref['streams']],packets=len(expected),picture_sha=vsha,pictures=vt['video_pictures'],file_and_pipe=True,packet_clock_order_exact=True)
            dest=Path(tmp)/'recoded.mkv'
            run(a.wedeo,'ffmpeg','-y','-copyts','-i',f,'-map','0:v:0','-c:v','ffv1',dest)
            assert sha(decoded(a.ffmpeg,dest))==vsha
            copied = Path(tmp) / 'copied.mkv'
            run(a.wedeo, 'ffmpeg', '-y', '-i', f, '-map', '0:v:0', '-c:v', 'copy', copied)
            copy_packets = view(a.ffprobe, False, copied)['packets']
            assert [p['data_hash'] for p in copy_packets] == [
                p['data_hash'] for p in ref['packets'] if p['stream_index'] == vid['index']
            ]
            assert sha(decoded(a.ffmpeg, copied)) == vsha
            info['copied_payloads_and_pictures'] = True
            if any(t['codec_type']=='audio' for t in ref['streams']):
                diffs=[]
                for cut in (False,True):
                    expected=extract(a.ffmpeg,False,f,cut)
                    actual=extract(a.wedeo,True,f,cut)
                    err=peak(expected,actual)
                    assert err<=(0 if 'pcm_dvd' in info['tracks'] else 1),(f,cut,err)
                    diffs.append(dict(samples=len(expected)//2,peak_s16=err))
                info['full_and_cut_audio']=diffs
            src_times=clocks(a.ffprobe,f);out_times=clocks(a.ffprobe,dest)
            from fractions import Fraction
            assert len(out_times)==len(src_times) and all(abs(Fraction(x)-Fraction(y))<=Fraction(1,2000) for x,y in zip(src_times,out_times) if x is not None)
            rows.append(info);print(f.name,info['tracks'],info['packets'],info['pictures'],flush=True)
        # A short live export must finish while its source pipe is still open.
        src=files[1];dest=Path(tmp)/'held.mkv'
        proc=subprocess.Popen([a.wedeo,'ffmpeg','-i','pipe:0','-an','-c:v','ffv1','-frames:v','1',dest],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        def write():
            try:proc.stdin.write(src.read_bytes()[:90000]);proc.stdin.flush()
            except (BrokenPipeError,ValueError):pass
        writer=threading.Thread(target=write,daemon=True);writer.start()
        try:assert proc.wait(timeout=8)==0
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            writer.join(2);proc.stdin.close()
        assert len(clocks(a.ffprobe,dest))==1
        bad=Path(tmp)/'bad.mpg';bad.write_bytes(files[0].read_bytes()[:38])
        r=subprocess.run([a.wedeo,'inspect','--verify','--json',bad],capture_output=True)
        assert r.returncode
        truncated_padding = files[1].read_bytes().removesuffix(bytes.fromhex('000001b9')) + bytes.fromhex('000001be0020ff')
        bad.write_bytes(truncated_padding)
        for source, data in [(bad, None), ('pipe:0', truncated_padding)]:
            r = subprocess.run([a.wedeo, 'inspect', '--verify', '--json', source],
                               input=data, capture_output=True, timeout=30)
            assert r.returncode, 'truncated final padding was accepted'
    a.receipt.write_text(json.dumps(dict(cases=rows,open_pipe_frame_limit=True,truncated_rejected=True),indent=2)+'\n')

if __name__=='__main__':main()
