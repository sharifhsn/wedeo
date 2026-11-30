"""Pair ordinary Wedeo and FFmpeg field scaling on deterministic independent YUV planes."""
from pathlib import Path
import subprocess as sp,json,sys,hashlib,struct
import argparse
parser=argparse.ArgumentParser()
for k in ('wedeo','receipt','oracle'):parser.add_argument('--'+k,required=True,type=Path)
a=parser.parse_args();wd=a.wedeo;dest=a.receipt;ff=a.oracle;sha=lambda b:hashlib.sha256(b).hexdigest()
rows=[]
for fmt in ('yuv420p','yuv422p','yuv444p','yuv420p10le','yuv422p10le','yuv444p12le'):
    wide=fmt.endswith('le')
    depth=12 if '12' in fmt else 10 if wide else 8
    for size,target in [((96,64),(64,32)),((64,48),(92,60)),((90,61),(56,38))]:
        w,h=size;dw,dh=target
        n=w*h+2*(w if '444' in fmt else (w+1)//2)*(h if '420' not in fmt else (h+1)//2)
        src=b''.join(((i*47+7*i*i+i//3)%(1<<depth)).to_bytes(2 if wide else 1,'little') for i in range(n))
        for kernel in ('neighbor','bilinear','bicubic'):
            for mode in (0,1,-1):
                args=['-f','rawvideo','-pix_fmt',fmt,'-s',f'{w}x{h}','-framerate','25','-i','pipe:0',
                      '-frames:v','1','-vf',f'scale={dw}:{dh}:interl={mode}:flags={kernel}','-pix_fmt',fmt,'-f','rawvideo','pipe:1']
                read=lambda c:sp.run([*c,*args],input=src,capture_output=True,timeout=30)
                a,b=read([wd,'ffmpeg']),read([ff,'-v','error','-threads','1'])
                row=dict(fmt=fmt,source=list(size),target=list(target),kernel=kernel,mode=mode,exact=not a.returncode and not b.returncode and a.stdout==b.stdout,
                         native_code=a.returncode,stock_code=b.returncode,native_sha256=sha(a.stdout),stock_sha256=sha(b.stdout))
                row['refused']=a.returncode!=0 and b.returncode!=0 and not a.stdout and not b.stdout
                if not row['exact'] and not row['refused']:
                    import numpy as np
                    if a.returncode:row['error']=a.stderr.decode().strip()[-150:]
                    if len(a.stdout)==len(b.stdout) and a.stdout:
                        dtype='<u2' if wide else 'u1'
                        e=np.abs(np.frombuffer(a.stdout,dtype).astype('i4')-np.frombuffer(b.stdout,dtype));row['peak']=int(e.max());row['differs']=int(np.count_nonzero(e));row['first']=int(np.flatnonzero(e)[0]) if row['differs'] else None
                rows.append(row)
dest.write_text(json.dumps(dict(binary_sha256=sha(wd.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows),indent=2)+'\n')
print(sum(r["exact"] for r in rows),"exact decoded buffers and",sum(r["refused"] for r in rows),"matched invalid field layouts")

assert all(r['exact'] or r['refused'] for r in rows)
assert {(r['fmt'],r['source'][1],r['mode'],r['kernel']) for r in rows if r['refused']}=={(f,61,1,k) for f in ('yuv420p','yuv420p10le') for k in ('neighbor','bilinear','bicubic')}
