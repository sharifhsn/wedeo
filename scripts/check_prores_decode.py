#!/usr/bin/env python3
"""Actual Wedeo decode compared with FFmpeg's complete native ProRes planes."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path
from fractions import Fraction

def run(*args,**kwargs):
    proc=subprocess.run(args,capture_output=True,timeout=90,**kwargs)
    if proc.returncode:raise RuntimeError(f"{args}: {proc.stderr.decode(errors='replace')[-550:]}")
    return proc.stdout

def src_planes(w,h,chroma,alpha):
    wire=bytearray()
    for picture in range(4):
        for plane in range(4 if alpha else 3):
            width=w//2 if chroma=='422' and plane in (1,2) else w
            for y in range(h):
                for x in range(width):
                    sample=(x*31+y*19+picture*67+plane*139+x*y)%1024
                    wire.extend(sample.to_bytes(2,'little'))
    return bytes(wire)

def main():
    p=argparse.ArgumentParser()
    for key in ('wedeo','ffmpeg','ffprobe','generator','fixtures','receipt'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.fixtures.mkdir(parents=True,exist_ok=True)
    rows=[]
    for profile in range(6):
        chroma='422' if profile<4 else '444'
        for interlace in ('p','tff','bff'):
            alpha=0 if profile<4 else (8 if interlace=='tff' else 16)
            fmt=('yuva' if alpha else 'yuv')+chroma+'p10le'
            # Partial macroblocks on the right and bottom and multiple slices per row.
            w,h=92,50 if interlace=='p' else 52
            path=a.fixtures/f'prores-{profile}-{interlace}.mov'
            base=[a.generator,'-v','error','-y','-f','rawvideo','-pix_fmt',fmt,'-s',f'{w}x{h}','-r','25','-i','pipe:0']
            filters=[] if interlace=='p' else ['-vf','setfield='+interlace,'-flags','+ildct']
            run(*base,*filters,'-threads','1','-c:v','prores_ks','-profile:v',str(profile),'-alpha_bits',str(alpha),
                '-mbs_per_slice','2','-movflags','+faststart',path,input=src_planes(w,h,chroma,alpha))
            info=json.loads(run(a.ffprobe,'-v','error','-show_entries','stream=codec_tag_string,pix_fmt,width,height:frame=pts,interlaced_frame,top_field_first','-show_frames','-of','json',path))
            packets=json.loads(run(a.ffprobe,'-v','error','-select_streams','v:0','-show_packets','-show_data','-show_entries','packet=data','-of','json',path))['packets']
            for pkt in packets:
                hdr=bytes.fromhex(''.join(line.split(':',1)[1].split('  ',1)[0].replace(' ','') for line in pkt['data'].strip().splitlines()[:2]))
                assert hdr[4:8]==b'icpf' and (hdr[20]>>2)&3=={'p':0,'tff':1,'bff':2}[interlace],(path,hdr[20])
            fmt=info['streams'][0]['pix_fmt']
            wire=run(a.ffmpeg,'-v','error','-threads','1','-i',path,'-fps_mode','passthrough','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1')
            expected=hashlib.sha256(wire).hexdigest()
            probe=json.loads(run(a.wedeo,'ffprobe','-show_streams','-of','json',path))['streams'][0]
            passed=probe['pix_fmt']==fmt and probe['width']==w and probe['height']==h
            tracks=[]
            for source,data in ((path,None),('pipe:0',path.read_bytes())):
                proc=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',source],input=data,capture_output=True,timeout=60)
                d=json.loads(proc.stdout) if proc.stdout else {}
                track=next(iter(d.get('decoded_tracks',[])),{})
                tracks.append(dict(track=track,error=proc.stderr.decode()[:150]))
                passed=bool(passed and d.get('verified') and proc.returncode==0 and track.get('picture_sha256')==expected and track.get('video_pictures')==len(info['frames'])==4)
            def timeline(media):
                streams=json.loads(run(a.ffprobe,'-v','error','-select_streams','v:0','-show_packets','-show_data_hash','sha256',
                    '-show_entries','packet=pts,dts,duration,data_hash:stream=time_base','-of','json',media))
                base=Fraction(streams['streams'][0]['time_base'])
                return [(str(int(f['pts'])*base),str(int(f['dts'])*base),str(int(f['duration'])*base),f['data_hash']) for f in streams['packets']]
            clock=timeline(path)
            with tempfile.TemporaryDirectory() as tmp:
                tmp=Path(tmp);mkv=tmp/'copy.mkv';mov=tmp/'again.mov';ffv1=tmp/'lossless.mkv'
                run(a.wedeo,'ffmpeg','-i',path,'-an','-c:v','copy',mkv)
                run(a.wedeo,'ffmpeg','-i',mkv,'-an','-c:v','copy',mov)
                run(a.wedeo,'ffmpeg','-i',mkv,'-an','-c:v','ffv1',ffv1)
                copy_exact=all(timeline(f)==clock and hashlib.sha256(run(a.ffmpeg,'-v','error','-i',f,'-map','0:v:0','-fps_mode','passthrough','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1')).hexdigest()==expected for f in [mkv,mov])
                archive_clock=[c[:3] for c in timeline(ffv1)]==[c[:3] for c in clock]
                archive_pixels=hashlib.sha256(run(a.ffmpeg,'-v','error','-i',ffv1,'-fps_mode','passthrough','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1')).hexdigest()==expected
                native_mkv=json.loads(run(a.wedeo,'inspect','--verify','--picture-hash','--json',mkv))['decoded_tracks'][0]['picture_sha256']==expected
                passed=passed and copy_exact and archive_clock and archive_pixels and native_mkv
            rows.append(dict(file=path.name,tag=info['streams'][0]['codec_tag_string'],format=fmt,reported=probe['pix_fmt'],
                fields=interlace,reference=expected,outputs=tracks,passed=passed,copy_exact=copy_exact,archive_clock=archive_clock,archive_pixels=archive_pixels,mkv_pixels=native_mkv))
            print(path.name,fmt,passed,tracks[0]['error'][:100],flush=True)
    blob=bytearray(path.read_bytes()); at=blob.index(b'icpf');blob[at:at+4]=b'bad!'
    with tempfile.TemporaryDirectory() as d:
        bad=Path(d)/'bad.mov';bad.write_bytes(blob)
        rejected=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',bad],capture_output=True)
        assert rejected.returncode and (not rejected.stdout or not json.loads(rejected.stdout)['verified'])
    a.receipt.write_text(json.dumps(dict(cases=rows,bad_header_rejected=True),indent=2)+'\n')
    assert all(r['passed'] for r in rows)

if __name__=='__main__':main()
