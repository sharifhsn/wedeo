#!/usr/bin/env python3
"""Check MXF long-GOP MPEG-2 index inversion, intra flags, remuxing and seek preroll."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path


def run(argv,data=None):
    p=subprocess.run(argv,input=data,capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError(f'{argv}: {p.stderr.decode(errors="replace")[-340:]}')
    return p.stdout


def sha(b):return hashlib.sha256(b).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    for k in ('wedeo','oracle','fixtures','receipt'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();a.fixtures.mkdir(exist_ok=True,parents=True);ff=a.oracle;fp=ff.with_name('ffprobe')
    frames=24;w,h=192,128
    source=b''.join(bytes((j*13+i*73)%256 for j in range(w*h*2)) for i in range(frames))
    fields=['-show_packets','-show_data_hash','sha256','-show_entries','packet=pts,dts,duration,flags,pos,size,data_hash:stream=time_base,pix_fmt,width,height,codec_name','-of','json']
    pixels=['-map','0:v','-fps_mode','passthrough','-pix_fmt','yuv422p','-f','rawvideo','pipe:1']
    rows,seeks=[],[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for label,g,b in [('intra',1,0),('predictive',8,0),('reordered',8,2),('closed',8,2),('interlaced',8,2)]:
            flags={'closed':['-flags','+cgop','-sc_threshold','1000000000'],'interlaced':['-flags','+ildct+ilme','-field_order','tt']}.get(label,[])
            for op in ('mxf','mxf_opatom'):
                f=a.fixtures/(label+'-'+op+'.mxf')
                run([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','yuv422p','-s',f'{w}x{h}','-framerate','25','-i','pipe:0',
                     '-c:v','mpeg2video','-g',str(g),'-bf',str(b),'-q:v','4',*flags,'-threads','1','-f',op,f],source)
                wire=f.read_bytes()
                field_order=run([fp,'-v','error','-select_streams','v','-show_entries','stream=field_order','-of','csv=p=0',f]).decode().strip().split(',')[0]
                if label=='interlaced':assert field_order in ('bb','tt','tb','bt')
                reference=json.loads(run([fp,'-v','error',*fields,f]))
                # FFprobe includes empty side-data dictionaries even when only
                # named stream fields are requested.
                assert all(not s for s in reference['streams'][0].pop('side_data_list',[]))
                raw=run([ff,'-v','error','-i',f,*pixels])
                assert len(raw)==frames*w*h*2 and len(reference['packets'])==frames
                out=tmp/'archive.mkv';stock=tmp/'reference.mkv'
                run([ff,'-v','error','-y','-i',f,'-map','0:v','-c:v','copy',stock])
                for pipe in (False,True):
                    path,data=('pipe:0',wire) if pipe else (f,None)
                    got=json.loads(run([a.wedeo,'ffprobe',*fields,path],data))
                    assert got['packets']==reference['packets'] and got['streams']==reference['streams'],(label,op,got['packets'][:3],reference['packets'][:3])
                    decoded=run([a.wedeo,'ffmpeg','-i',path,*pixels],data)
                    assert decoded==raw
                    run([a.wedeo,'ffmpeg','-y','-i',path,'-map','0:v','-c:v','copy',out],data)
                    assert run([ff,'-v','error','-i',out,*pixels])==raw
                    out_report=json.loads(run([fp,'-v','error',*fields,out]))
                    stock_report=json.loads(run([fp,'-v','error',*fields,stock]))
                    assert len(out_report['packets'])==len(stock_report['packets'])==frames
                    for xx,yy in zip(out_report['packets'],stock_report['packets']):
                        assert all(xx.get(k)==yy.get(k) for k in ('pts','dts','duration','flags','data_hash')),(label,op,xx,yy)
                    rows.append(dict(source=label,mode=op,pipe=pipe,input_sha256=sha(wire),pictures=frames,
                                     picture_sha256=sha(decoded),field_order=field_order,header=got['streams'][0],packets=got['packets']))
                for t in ('0.04','0.13','0.32','0.39','0.49','0.64','0.83'):
                    opts=['-ss',t,'-i',f,'-frames:v','2',*pixels]
                    x=run([a.wedeo,'ffmpeg',*opts]);ref=run([ff,'-v','error',*opts])
                    assert x==ref and len(x)==w*h*4,(op,label,t,len(x),len(ref))
                    seeks.append(dict(mode=op,source=label,seek=t,sha256=sha(x)))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,seeks=seeks),indent=2)+'\n')
    print(len(rows),'indexed MPEG-2 file/pipe remux and decode comparisons,',len(seeks),'interior seek windows')


if __name__=='__main__':main()
