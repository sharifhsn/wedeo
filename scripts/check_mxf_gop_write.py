#!/usr/bin/env python3
"""Verify reordered MXF output with independent packet, display and indexed seek checks."""
import argparse
import json
import tempfile
from pathlib import Path
from check_mxf_encode import probe, raw, run, sha


def signature(packets):
    return [[p.get(k) for k in ('pts','dts','duration','flags','size','data_hash')] for p in packets]


def main():
    parser=argparse.ArgumentParser()
    for name in ('wedeo','oracle','fixtures','receipt'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();ff=a.oracle;rows=[]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp=Path(tmpdir)
        for key in ('intra','predictive','reordered','closed','interlaced'):
            for mode in ('mxf','mxf_opatom'):
                src=a.fixtures/(key+'-'+mode+'.mxf');original=probe(ff,src);wire=src.read_bytes()
                expected=raw(ff,src,original['streams'][0],0)
                stock=tmp/'oracle.mxf';run([ff,'-v','error','-y','-i',src,'-map','0:v','-c:v','copy','-f',mode,stock])
                reference=probe(ff,stock)
                assert len(reference['packets'])==24 and signature(reference['packets'])==signature(original['packets'])
                for pipe in (False,True):
                    out=tmp/'native.mxf'
                    data=run([a.wedeo,'ffmpeg','-y','-i','pipe:0' if pipe else src,'-map','0:v','-c:v','copy','-f',mode,'pipe:1' if pipe else out],wire if pipe else None)
                    if pipe:out.write_bytes(data)
                    written=probe(ff,out);st=written['streams'][0];actual=signature(written['packets'])
                    assert actual==signature(reference['packets']),(key,mode,pipe,actual[:4],signature(reference['packets'])[:4])
                    assert st['codec_name']=='mpeg2video' and len(actual)==24
                    assert raw(ff,out,st,0)==expected
                    playback=run([a.wedeo,'ffmpeg','-i',out,'-map','0:v','-pix_fmt',st['pix_fmt'],'-fps_mode','passthrough','-f','rawvideo','pipe:1'])
                    assert playback==expected
                    windows={}
                    for t in ('0.04','0.13','0.32','0.39','0.49','0.64','0.83'):
                        got=raw(ff,out,st,0,t);ref=raw(ff,stock,reference['streams'][0],0,t)
                        assert got==ref and len(got)>0,(key,mode,pipe,t,len(got),len(ref))
                        windows[t]=sha(got)
                    rows.append(dict(gop=key,mode=mode,pipe=pipe,picture_sha256=sha(expected),packets=actual,stream=st,windows=windows,
                                     reordered=sum(x[0]!=i for i,x in enumerate(actual))))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows),indent=2)+'\n')
    print(len(rows),'complete MPEG-2 copies with',sum(len(r['windows']) for r in rows),'reference seek comparisons')


if __name__=='__main__':main()
