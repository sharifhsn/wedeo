#!/usr/bin/env python3
"""Verify ProRes frame headers, quantizers, coded alpha, VFR holds and paired encoder output."""
import argparse, array, json, math, statistics, subprocess, tempfile, time
from fractions import Fraction
from pathlib import Path
from check_prores_encode import run, digest, planes, words, probe

def packet(ff,path):
    data=json.loads(run([ff.with_name('ffprobe'),'-v','error','-show_packets','-show_data','-show_entries','packet=data','-read_intervals','%+#1','-of','json',path]))
    return bytes.fromhex(''.join(line.split(': ',1)[1].split('  ',1)[0].replace(' ','') for line in data['packets'][0]['data'].strip().splitlines()))

def header(data):
    assert data[4:8]==b'icpf' and int.from_bytes(data[:4],'big')==len(data)
    frame_end=8+int.from_bytes(data[8:10],'big')
    first_picture=frame_end
    slice_width=1<<(data[first_picture+7]>>4)
    first_slice=first_picture+(data[first_picture]>>3)+2*int.from_bytes(data[first_picture+5:first_picture+7],'big')
    return dict(field=(data[20]>>2)&3,chroma=data[20]>>6,alpha=data[25]&15,matrix_flags=data[27]&3,
                matrices=digest(data[28:frame_end]),slice_width=slice_width,quant=data[first_slice+1],color=list(data[22:25]))

def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','ffmpeg','fixtures','receipt','vfr','movie-oracle'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();rows=[];timed=[]
    w,h,n=134,50,6
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        def raster(alpha):
            vals=array.array('H',(((x*27+y*11+t*31+c*153+(x*y%43))%900+60) for t in range(n) for c in range(4 if alpha else 3)
                      for y in range(h) for x in range(w if alpha or c==0 else w//2)))
            import sys
            if sys.byteorder!='little':vals.byteswap()
            return vals.tobytes()
        for profile in (0,1,2,3,4,5):
            alpha=profile>=4
            source=raster(alpha);f=d/'source.raw';f.write_bytes(source)
            fmt='yuva444p10le' if alpha else 'yuv422p10le'
            inp=['-f','rawvideo','-video_size',f'{w}x{h}','-pixel_format',fmt,'-framerate','24000/1001','-i',f]
            for q,matrix,sw,ab in [(4,'auto',8,16),(16,'default',1,8),(6,'proxy',2,0),(8,'lt',4,16)]:
                params=['-c:v','prores_ks','-profile:v',str(profile),'-qscale:v',str(q),'-quant_mat',matrix,'-mbs_per_slice',str(sw),'-alpha_bits',str(ab)]
                outputs=[]
                for label,cmd in [('reference',[a.ffmpeg,'-v','error','-threads','1']),('wedeo',[a.wedeo,'ffmpeg'])]:
                    out=d/(label+'.mov');run([*cmd,'-y',*inp,*params,'-threads','1',out]);pkt=packet(a.ffmpeg,out);hdr=header(pkt)
                    s,frames=probe(a.ffmpeg,out);pix=planes(a.ffmpeg,out,s['pix_fmt'])
                    vals=words(pix);original=words(source);inspan=len(original)//n;span=len(vals)//n
                    source10=[original[t*inspan+i] for t in range(n) for i in range(w*h)]
                    dst10=[vals[t*span+i]>>(2 if '12le' in s['pix_fmt'] else 0) for t in range(n) for i in range(w*h)]
                    err=sum((x-y)**2 for x,y in zip(dst10,source10))
                    psnr=10*math.log10(1023**2*len(dst10)/err) if err else 100
                    aa=bytes().join(pix[(j*span+3*w*h)*2:(j+1)*span*2] for j in range(n)) if alpha and ab else b''
                    outputs.append(dict(engine=label,header=hdr,pix_fmt=s['pix_fmt'],frames=len(frames),alpha_sha256=digest(aa),
                        alpha_bytes=len(aa),decoded_sha256=digest(pix),psnr_db=psnr,file_bytes=out.stat().st_size))
                x,y=outputs
                assert x['header']==y['header'],(profile,params,x['header'],y['header'])
                assert x['pix_fmt']==y['pix_fmt'] and x['frames']==y['frames']==n
                assert x['alpha_sha256']==y['alpha_sha256'] and (not alpha or ab==0 or x['alpha_bytes']==n*w*h*2)
                assert y['psnr_db']>30,(profile,q,y['psnr_db'])
                rows.append(dict(profile=profile,q=q,matrix=matrix,mbs_per_slice=sw,alpha_bits=ab,input_sha256=digest(source),engines=outputs))
        for preset in ('proxy','hq','4444'):
            src=a.fixtures/('prores-4-p.mov' if preset=='4444' else 'prores-2-p.mov')
            results={}
            for block in range(3):
                engines=[('wedeo',[a.wedeo,'ffmpeg']),('ffmpeg',[a.ffmpeg,'-v','error','-threads','1'])]
                for name,cmd in engines[::1 if block%2==0 else -1]:
                    out=d/(name+'.mov');start=time.perf_counter()
                    run([*cmd,'-y','-i',src,'-c:v','prores_ks','-profile:v',preset,'-q:v','5','-threads','1',out])
                    wall=(time.perf_counter()-start)*1000
                    s,_=probe(a.ffmpeg,out);data=planes(a.ffmpeg,out,s['pix_fmt'])
                    o=results.setdefault(name,dict(ms=[],sha256=digest(data),bytes=out.stat().st_size))
                    assert digest(data)==o['sha256']
                    o['ms'].append(round(wall,3))
            for o in results.values():o['median_ms']=statistics.median(o['ms'])
            timed.append(dict(profile=preset,engines=results))
        vfr=[]
        def clock(ref,src):
            r=json.loads(run([ref.with_name('ffprobe'),'-v','error','-show_entries','frame=pts,duration:stream=time_base','-of','json',src]))
            tb=Fraction(r['streams'][0]['time_base']);return [(tb*f['pts'],tb*f['duration']) for f in r['frames']]
        initial=clock(a.movie_oracle,a.vfr)
        for ext in ('mov','mkv'):
            out=d/('variable.'+ext)
            run([a.wedeo,'transcode','-y','-i',a.vfr,'--no-audio','--video','prores','-o',out])
            assert clock(a.ffmpeg,out)==initial,(ext,clock(a.ffmpeg,out),initial)
            s,frames=probe(a.ffmpeg,out);assert s['profile']=='HQ' and len(frames)==len(initial)
            vfr.append(dict(container=ext,stream=s,clock=[[str(t),str(d)] for t,d in initial]))
    a.receipt.write_text(json.dumps(dict(binary_sha256=digest(a.wedeo.read_bytes()),cases=rows,timing=timed,vfr=vfr),indent=2)+'\n')
    print(len(rows),'paired profile/control cases and',len(vfr),'VFR exports passed')
if __name__=='__main__':main()
