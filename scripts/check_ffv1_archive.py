#!/usr/bin/env python3
"""Compare authored plane bytes with FFmpeg and Wedeo across lossless archive workflows."""
import argparse, hashlib,json,struct,subprocess,tempfile
from pathlib import Path

def run(*cmd,**kw):return subprocess.run(cmd,check=True,capture_output=True,timeout=40,**kw).stdout
def sha(b):return hashlib.sha256(b).hexdigest()
p=argparse.ArgumentParser()
for k in ('wedeo','ffmpeg','ffprobe','fixtures','receipt'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.fixtures.mkdir(parents=True,exist_ok=True)
res=[]
for level,fmt,sub,depth,channels in [
    (1,'yuv420p','420',8,3),(1,'yuv422p10le','422',10,3),
    (3,'yuv420p','420',8,3),(3,'yuv420p12le','420',12,3),(3,'yuv444p16le','444',16,3),
    (3,'yuva444p10le','444',10,4),(3,'gray16le','444',16,1)]:
 for coder in (0,2):
    w,h,n=64,48,7
    src=bytearray()
    for j in range(n):
        for c in range(channels):
            pw=w//2 if sub in ('420','422') and c in (1,2) else w
            ph=h//2 if sub=='420' and c in (1,2) else h
            for y in range(ph):
                for x in range(pw):
                    sample=(x*239+y*367+c*1091+j*1891+(x*y*(j+1)))% (1<<depth)
                    src.extend(sample.to_bytes(2 if depth>8 else 1,'little'))
    path=a.fixtures/f'ffv1-v{level}-{fmt}-c{coder}.mkv'
    run(a.ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt',fmt,'-s',f'{w}x{h}','-r','12','-i','pipe:0','-c:v','ffv1','-level',str(level),
        '-threads','1','-g','4','-coder',str(coder),*(['-slices','4','-slicecrc','1'] if level==3 else []),path,input=src)
    def decode(f):return run(a.ffmpeg,'-v','error','-i',f,'-fps_mode','passthrough','-f','rawvideo','-pix_fmt',fmt,'pipe:1')
    expected=sha(decode(path));assert expected==sha(src)
    results={}
    for label,file,data in [('file',path,None),('stdin','pipe:0',path.read_bytes())]:
        r=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',file],input=data,capture_output=True)
        report=json.loads(r.stdout) if r.stdout else {}
        track=next(iter(report.get('decoded_tracks',[])),{})
        results[label]=r.returncode==0 and report.get('verified') and track.get('video_pictures')==n and track.get('picture_sha256')==expected
    info=json.loads(run(a.wedeo,'ffprobe','-show_streams','-of','json',path))['streams'][0]
    results['probe']=info['codec_name']=='ffv1' and info['pix_fmt']==fmt
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)/'copy.mkv'
        copy=subprocess.run([a.wedeo,'ffmpeg','-i',path,'-c','copy',dest],capture_output=True)
        results['remux']=not copy.returncode and sha(decode(dest))==expected
        def packets(path):
            return json.loads(run(a.ffprobe,'-v','error','-select_streams','v:0','-show_packets','-show_data_hash','sha256',
                '-show_entries','packet=pts,dts,duration,flags,data_hash:stream=time_base','-of','json',path))
        original=packets(path)
        results['packet_copy']=len(original['packets'])==n and original==packets(dest) and all(x.get('data_hash','').startswith('SHA256:') for x in original['packets'])
    res.append(dict(file=path.name,reference=expected,frames=n,format=fmt,reported=info.get('pix_fmt'),checks=results))
    print(path.name,results,flush=True)
# Change only the first coded frame's CRC footer, with the Matroska structure intact.
path=a.fixtures/'ffv1-v3-yuv420p-c2.mkv'
wire=bytearray(path.read_bytes())
packets=json.loads(run(a.ffprobe,'-show_packets','-show_data','-of','json','-v','error',path))['packets']
def bytes_of(packet):
    return bytes.fromhex(''.join(row.split(':',1)[1].split('  ',1)[0].replace(' ','') for row in packet['data'].strip().splitlines()))
payload=bytes_of(packets[0]);where=wire.find(payload);assert where>=0 and wire.count(payload)==1
wire[where+len(payload)-1]^=1
with tempfile.TemporaryDirectory() as d:
    corrupt=Path(d)/'bad.mkv';corrupt.write_bytes(wire)
    status=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',corrupt],capture_output=True)
    negative=status.returncode!=0 and (not status.stdout or not json.loads(status.stdout)['verified'])
a.receipt.write_text(json.dumps(dict(cases=res,crc_rejected=bool(negative)),indent=2)+'\n')
assert negative and all(all(r['checks'].values()) for r in res)
