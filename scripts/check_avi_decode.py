#!/usr/bin/env python3
"""Compare AVI packet framing, decode, seek, first-frame pipe latency and OpenDML continuations."""
import argparse,hashlib,json,struct,subprocess,tempfile
from pathlib import Path
from fractions import Fraction

def run(cmd,data=None):
    p=subprocess.run(cmd,input=data,capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError(f"{cmd}: {p.stderr.decode(errors='replace')[-240:]}")
    return p.stdout

def sha(b):return hashlib.sha256(b).hexdigest()

def avix(b):
    """Make two proper RIFF segments from an AVI's original media chunk sequence."""
    import struct
    def box(tag,payload):
        return tag+struct.pack('<I',len(payload))+payload+(b'\0' if len(payload)&1 else b'')
    pos=12
    while pos+12<=len(b):
        size=int.from_bytes(b[pos+4:pos+8],'little')
        if b[pos:pos+4]==b'LIST' and b[pos+8:pos+12]==b'movi':break
        pos+=8+size+(size&1)
    else:raise ValueError('no media list')
    frames=[];at=pos+12;end=pos+8+size
    while at<end:
        n=int.from_bytes(b[at+4:at+8],'little');tail=at+8+n+(n&1);frames.append(b[at:tail]);at=tail
    assert len(frames)>4 and at==end
    middle=len(frames)//2
    return box(b'RIFF',b'AVI '+b[12:pos]+box(b'LIST',b'movi'+b''.join(frames[:middle])))+box(b'RIFF',b'AVIX'+box(b'LIST',b'movi'+b''.join(frames[middle:])))

def main():
    ap=argparse.ArgumentParser()
    for k in ('wedeo','oracle','generator','fixtures','packed','odml','receipt'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.fixtures.mkdir(exist_ok=True,parents=True);data_dir=a.fixtures;rows=[]
    generated=[]
    for name,codec,extra,fmt in [('part2-b','mpeg4',['-bf','2','-g','6'],'yuv420p'),('part2-p','mpeg4',['-bf','0','-g','6'],'yuv420p'),
                                 ('ffv1-pcm','ffv1',['-level','3','-g','1'],'yuv420p'),('dib-pcm','rawvideo',[],'bgr24')]:
        file=data_dir/(name+'.avi')
        run([a.generator,'-v','error','-y','-f','lavfi','-i','testsrc=size=65x47:rate=12:duration=1',
             '-f','lavfi','-i','sine=frequency=741:sample_rate=16000:duration=1','-map','0:v','-map','1:a','-threads','1',
             '-pix_fmt',fmt,'-c:v',codec,*extra,'-c:a','pcm_s16le',file])
        generated.append((name,file,fmt))
    # Reverse the DIB storage direction while keeping every displayed pixel fixed.
    dib=data_dir/'dib-pcm.avi';wire=bytearray(dib.read_bytes());bmi=wire.index(b'strf')+8
    signed_h=struct.unpack_from('<i',wire,bmi+8)[0];w=struct.unpack_from('<i',wire,bmi+4)[0];h=abs(signed_h)
    struct.pack_into('<i',wire,bmi+8,-signed_h);stride=(3*w+3)&~3
    tags=json.loads(run([a.oracle.with_name('ffprobe'),'-v','error','-show_entries','packet=pos,size','-select_streams','v:0','-of','json',dib]))
    for pkt in tags['packets']:
        pos=int(pkt['pos']);length=int(pkt['size']);assert length==stride*h
        stored=wire[pos:pos+length];wire[pos:pos+length]=b''.join(stored[j:j+stride] for j in range(length-stride,-1,-stride))
    flipped=data_dir/'dib-flipped.avi';flipped.write_bytes(wire);generated.append(('dib-flipped',flipped,'bgr24'))
    odml=a.odml.read_bytes();assert odml.count(b'AVIX')>=1 and b'ix00' in odml and b'indx' in odml
    generated.append(('indexed-avix',a.odml,'yuv420p'))
    base=data_dir/'ffv1-pcm.avi';continued=data_dir/'continued.avi';continued.write_bytes(avix(base.read_bytes()))
    generated+= [('continued',continued,'yuv420p'),('original-packed',a.packed,'yuv420p')]
    args=['-show_packets','-show_data_hash','sha256','-show_entries','packet=stream_index,pts,dts,duration,pos,flags,size,data_hash:stream=codec_name,codec_tag_string,codec_tag,width,height,pix_fmt,time_base,channels,sample_rate,r_frame_rate,avg_frame_rate,nb_frames,start_pts,duration_ts,sample_aspect_ratio,channel_layout','-of','json']
    opts=['-map','0:v:0','-fps_mode','passthrough']
    for name,file,fmt in generated:
        wire=file.read_bytes()
        record=dict(name=name,input_sha256=sha(wire),checks=[])
        for path,data in [(file,None),('pipe:0',wire)]:
            result=dict(stdin=data is not None)
            try:
                ref=json.loads(run([a.oracle.with_name('ffprobe'),'-v','error',*args,path],data));capt=json.loads(run([a.wedeo,'ffprobe',*args,path],data))
                wp=capt['packets'];fp=ref['packets']
                result['packet_count']=len(fp);result['streams']=ref['streams'];result['packet_count_equal']=len(wp)==len(fp)
                req=('stream_index','pts','dts','duration','pos','flags','size','data_hash')
                diff=[(i,k,p.get(k),q.get(k)) for i,(p,q) in enumerate(zip(wp,fp)) for k in req if p.get(k)!=q.get(k)]
                result.update(packet_exact=not diff and len(wp)==len(fp),first_packet_differences=diff[:6],stream_metadata_equal=capt['streams']==ref['streams'])
                if not result['stream_metadata_equal']:result['native_streams']=capt['streams']
                vid=[*opts,'-pix_fmt',fmt,'-f','rawvideo','pipe:1']
                raw=run([a.oracle,'-v','error','-threads','1','-i',path,*vid],data)
                native=run([a.wedeo,'ffmpeg','-i',path,*vid],data)
                result.update(native_sha256=sha(native),reference_sha256=sha(raw),pictures_exact=bool(raw) and native==raw,picture_bytes=len(raw))
                if len(ref['streams'])==2:
                    audio=['-map','0:a:0','-c:a','pcm_s16le','-f','s16le','pipe:1']
                    pcm=run([a.oracle,'-v','error','-i',path,*audio],data);nativepcm=run([a.wedeo,'ffmpeg','-i',path,*audio],data)
                    result.update(pcm_exact=nativepcm==pcm and len(pcm)==32000,pcm_sha256=sha(nativepcm))
                result['passed']=result['packet_exact'] and result['stream_metadata_equal'] and result['pictures_exact'] and result.get('pcm_exact',True)
            except (AssertionError,RuntimeError,ValueError) as e:result.update(passed=False,error=str(e)[-300:])
            record['checks'].append(result)
            print(name,'stdin' if data else 'file',result['passed'],result.get('first_packet_differences'),result.get('pictures_exact'),result.get('error',''),flush=True)
        rows.append(record)
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)/'one.raw'
        wire=base.read_bytes();start=wire.index(b'movi')+4;sz=int.from_bytes(wire[start+4:start+8],'little')
        assert wire[start:start+2]==b'00'
        proc=subprocess.Popen([a.wedeo,'ffmpeg','-i','pipe:0','-map','0:v:0','-frames:v','1','-pix_fmt','yuv420p','-f','rawvideo',out],
                              stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        try:
            proc.stdin.write(wire[:start+8+sz+(sz&1)]);proc.stdin.flush()
            held=proc.wait(timeout=8)==0 and out.read_bytes()==run([a.oracle,'-v','error','-i',base,'-frames:v','1','-pix_fmt','yuv420p','-f','rawvideo','pipe:1'])
        except (subprocess.TimeoutExpired,BrokenPipeError):held=False
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdin.close()
        bad=Path(temp)/'truncated.avi';bad.write_bytes(wire[:start+8+sz//2]);rejections=[]
        for path,b in ((bad,None),('pipe:0',bad.read_bytes())):
            p=subprocess.run([a.wedeo,'inspect','--verify','--json',path],input=b,capture_output=True)
            rejections.append(dict(stdin=b is not None,refused=p.returncode!=0,error=p.stderr.decode(errors='replace')[-160:]))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),cases=rows,held_open=held,truncated=rejections),indent=2)+'\n')
    print('held open',held,'truncation',rejections)
    return not all(x['passed'] for r in rows for x in r['checks']) or not held or not all(r['refused'] for r in rejections)
if __name__=='__main__':raise SystemExit(main())
