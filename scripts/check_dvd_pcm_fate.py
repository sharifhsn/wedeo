#!/usr/bin/env python3
"""Full precision and per-frame FATE checks on coolitnow-partial.vob."""
import argparse,hashlib,json,subprocess,zlib
from pathlib import Path

def run(*cmd,data=None):return subprocess.run(cmd,input=data,capture_output=True,check=True,timeout=60).stdout
def main():
    p=argparse.ArgumentParser()
    for k in ['wedeo','ffmpeg','ffprobe','input','reference','receipt']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();wire=a.input.read_bytes();results={}
    for fmt,width in [('s16le',2),('s32le',4)]:
        opts=['-map','0:a:0','-c:a','pcm_'+fmt,'-f',fmt,'pipe:1']
        ref=run(a.ffmpeg,'-v','quiet','-i',a.input,*opts)
        for src,blob in [(a.input,None),('pipe:0',wire)]:
            got=run(a.wedeo,'ffmpeg','-i',src,*opts,data=blob);assert got==ref
        results[fmt]=dict(sha256=hashlib.sha256(ref).hexdigest(),frames_per_channel=len(ref)//(2*width),file_and_pipe=True)
        if width==2:
            rows=[s.split(',') for s in a.reference.read_text().splitlines() if s.startswith('0,')]
            pos=0
            for row in rows:
                n=int(row[-2]);assert zlib.adler32(ref[pos:pos+n],0)==int(row[-1],16);pos+=n
            assert pos==len(ref)
            results['published_audio_checksums']=len(rows)
    opts=['-select_streams','a:0','-show_packets','-show_data_hash','sha256','-show_entries','packet=pts,dts,duration,size,pos,data_hash','-of','json']
    def packet_view(blob):
        return [tuple(p.get(k) for k in ('pts','dts','duration','size','pos','data_hash')) for p in json.loads(blob)['packets']]
    golden=packet_view(run(a.ffprobe,'-v','quiet',*opts,a.input))
    assert len(golden)==123
    for src,blob in [(a.input,None),('pipe:0',wire)]:
        assert packet_view(run(a.wedeo,'ffprobe',*opts,src,data=blob))==golden
    results['packets']=len(golden);results['input_sha256']=hashlib.sha256(wire).hexdigest()
    a.receipt.write_text(json.dumps(results,indent=2)+'\n')
    print(len(golden),'DVD LPCM packets, all published checksums and both sample precisions matched.')
if __name__=='__main__':main()
