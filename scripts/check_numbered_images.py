#!/usr/bin/env python3
"""Compare numbered local image inputs through the Wedeo and FFmpeg CLIs."""
import argparse
import hashlib
import json
import struct
import zlib
import subprocess
import tempfile
from pathlib import Path

def run(cmd):
    return subprocess.run(cmd, capture_output=True, timeout=45)

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def payload(result):
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-500:])
    return result.stdout

def pixels(a, b):
    return dict(expected=sha(a), actual=sha(b), bytes=len(a), actual_bytes=len(b),
                max_error=max((abs(x-y) for x,y in zip(a,b)),default=0), exact=a==b)

def make_fixtures(folder, ffmpeg):
    folder.mkdir(parents=True, exist_ok=True)
    def chunk(name, data):
        return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data))
    for w,h,stem,start in [(32,24,'tile',2),(17,13,'shot',57)]:
        for i in range(9):
            data=bytes((j*73+j//7+31*i)%256 for j in range(w*h*4))
            scan=b''.join(b'\0'+data[y*w*4:(y+1)*w*4] for y in range(h))
            image=folder/f'{stem}%{start+i:04d}.png'
            image.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,6,0,0,0))+chunk(b'IDAT',zlib.compress(scan))+chunk(b'IEND',b''))
            payload(run([ffmpeg,'-v','error','-y','-i',image,'-frames:v','1','-threads','1','-pix_fmt','yuvj420p','-update','1',image.with_suffix('.jpg')]))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('wedeo','oracle','fixtures','receipt'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument("--generate",action="store_true",help="Generate synthetic PNG and JPEG inputs into the fixture directory")
    args=parser.parse_args()
    if args.generate: make_fixtures(args.fixtures,args.oracle)
    ff=[args.oracle,'-v','error','-threads','1']
    native=[args.wedeo,'ffmpeg','-v','error']
    probe=[args.oracle.with_name('ffprobe'),'-v','error']
    wp=[args.wedeo,'ffprobe','-v','error']
    rows=[]; movies=[]; invalid=[]; singles=[]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        for ext,pix in [('png','rgba'),('jpg','yuv420p')]:
            for start,stem in [(2,'tile'),(57,'shot'),(-3,'negative')]:
                if start<0:
                    for i in range(9):
                        member=tmp/f'negative{i-3}.{ext}'
                        member.symlink_to((args.fixtures/f'tile%{2+i:04d}.{ext}').resolve())
                    pattern=tmp/f'negative%d.{ext}'
                else:
                    pattern=args.fixtures/(stem+'%%%04d.'+ext)
                for mode in ['all','forced','window','limited','seek','seek_out']:
                    rate={'all':'25','forced':'24000/1001','window':'30000/1001','limited':'24','seek':'25','seek_out':'25'}[mode]
                    before=[] if mode=='all' else ['-framerate',rate]
                    if mode=='forced': before+=['-f','image2']
                    if mode=='window': before+=['-start_number',str(start-1),'-start_number_range','2']
                    elif start!=2: before+=['-start_number',str(start)]
                    output_pix = 'yuvj420p' if ext=='jpg' and mode=='forced' else pix
                    options=['-fps_mode','passthrough','-pix_fmt',output_pix,'-f','rawvideo','pipe:1']
                    if mode=='limited': options=['-frames:v','3',*options]
                    if mode=='seek': before+=['-ss','0.08']; options=['-t','0.12',*options]
                    if mode=='seek_out': options=['-ss','0.08','-t','0.12',*options]
                    inp=[*before,'-i',pattern]
                    actual=run([*native,*inp,*options])
                    ref=payload(run([*ff,*inp,*options]))
                    row=dict(source=ext,start=start,mode=mode,rate=rate,**pixels(ref,actual.stdout),exit=actual.returncode,
                             error=actual.stderr.decode(errors='replace')[-180:] if actual.returncode else '')
                    if mode not in ('seek','seek_out'):
                        info=['-show_entries','stream=codec_name,width,height,pix_fmt,time_base,r_frame_rate,avg_frame_rate,duration_ts,start_pts:packet=pts,dts,duration,size,flags','-of','json',pattern]
                        stock=json.loads(payload(run([*probe,*before,*info])))
                        got=json.loads(payload(run([*wp,*before,*info])))
                        row['probe']=got==stock
                        row['expected_probe']=stock;row['native_probe']=got
                    row['pass']=actual.returncode==0 and len(ref)==len(actual.stdout) and row['max_error']<=(ext=='jpg') and row.get('probe',True)
                    rows.append(row)
                if start<0: continue
                for codec in ('copy','ffv1'):
                    rate='24000/1001';opts=['-y','-framerate',rate,*(['-start_number',str(start)] if start!=2 else []),'-i',pattern,'-fps_mode','passthrough','-c:v',codec]
                    reports=[]; readbacks=[]
                    for label,engine in [('ffmpeg',ff),('wedeo',native)]:
                        movie=tmp/f'{label}.mkv'
                        arg=[*engine,*opts,movie];res=run(arg)
                        if res.returncode:
                            reports.append(({},b'',res.stderr.decode(errors='replace')[-160:]));continue
                        sel='stream=codec_name,width,height,time_base:packet=pts,dts,duration,flags'+(',size,data_hash' if codec=='copy' else '')
                        metadata=json.loads(payload(run([*probe,'-show_entries',sel,'-show_data_hash','sha256','-of','json',movie])))
                        data=payload(run([*ff,'-i',movie,'-fps_mode','passthrough','-pix_fmt',pix,'-f','rawvideo','pipe:1']))
                        decoded=run([*native,'-i',movie,'-fps_mode','passthrough','-pix_fmt',pix,'-f','rawvideo','pipe:1'])
                        readbacks.append(dict(writer=label,exit=decoded.returncode,**pixels(data,decoded.stdout)))
                        reports.append((metadata,data,''))
                    (stock,a,_),(got,b,error)=reports
                    comp=pixels(a,b);row=dict(source=ext,start=start,codec=codec,reference_probe=stock,native_probe=got,error=error,**comp)
                    row['readbacks']=readbacks
                    row['pass']=len(readbacks)==2 and all(t['exit']==0 and t['actual_bytes']==t['bytes'] and t['max_error']<=(ext=='jpg' and codec=='copy') for t in readbacks) and bool(stock) and stock==got and len(a)==len(b) and comp['max_error']<=(ext=='jpg' and codec=='ffv1')
                    movies.append(row)
        for ext,pix in [('png','rgba'),('jpg','yuvj420p')]:
            literal=args.fixtures/f'tile%0002.{ext}'
            numbered=args.fixtures/f'tile%%%04d.{ext}'
            for name,mode,src in [
                    ('literal',['-f','image2'],literal),('none',['-pattern_type','none'],literal),
                    ('numeric_none',['-pattern_type','3'],literal),('sequence',['-pattern_type','sequence'],numbered),
                    ('numeric_sequence',['-pattern_type','2'],numbered),
                    *([('automatic',[],literal)] if ext=='jpg' else [])]:
                frames=9 if name.endswith('sequence') else 1
                opts=[*mode,'-i',src,'-frames:v',str(frames),'-pix_fmt',pix,'-f','rawvideo','pipe:1']
                ref=payload(run([*ff,*opts])); actual=run([*native,*opts])
                comp=pixels(ref,actual.stdout)
                singles.append(dict(source=ext,selection=name,frames=frames,**comp,
                                    passed=actual.returncode==0 and comp['bytes']==comp['actual_bytes'] and comp['max_error']<=(ext=='jpg')))
        for i in (1,2,3,5):
            (tmp/f'gap{i}.png').symlink_to((args.fixtures/f'tile%{i+2:04d}.png').resolve())
        # Bounded initial search, grammar errors and an unreadable member inside a run.
        for label,opts in [('start', ['-start_number','55','-start_number_range','2','-i',args.fixtures/'shot%%%04d.png']),
                           ('malformed',['-i',tmp/'bad%02x.png']),('two-fields',['-i',tmp/'%d%d.png']),
                           ('empty-range',['-start_number_range','0','-i',args.fixtures/'tile%%%04d.png'])]:
            for name,cmd in [('wedeo',native),('ffmpeg',ff)]:
                r=run([*cmd,*opts,'-f','rawvideo','pipe:1'])
                invalid.append(dict(case=label,engine=name,exit=r.returncode,bytes=len(r.stdout)))
        # A missing interior file must be reported, even after prior pictures were read.
        for name,cmd in [('wedeo',native),('ffmpeg',ff)]:
            r=run([*cmd,*(['-xerror'] if name=='ffmpeg' else []),'-i',tmp/'gap%d.png','-f','rawvideo','pipe:1'])
            invalid.append(dict(case='hole',engine=name,exit=r.returncode,bytes=len(r.stdout),error=r.stderr.decode(errors='replace')[-200:]))
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()),oracle=sha(args.oracle.read_bytes()),cases=rows,movies=movies,invalid=invalid,single_or_sequence=singles),indent=2)+'\n')
    assert all(r['passed'] for r in singles), [r for r in singles if not r['passed']]
    assert all(r['exit']!=0 and (r['case']=='hole' or r['bytes']==0) for r in invalid)
    assert all(r['pass'] for r in rows+movies), [(r['source'],r.get('mode',r.get('codec')),r['start']) for r in rows+movies if not r['pass']]
    print(sum(c['pass'] for c in rows),'/',len(rows),'samples and probes;',sum(c['pass'] for c in movies),'/',len(movies),'movies')
if __name__=='__main__':
    main()
