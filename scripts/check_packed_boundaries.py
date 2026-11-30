"""Exercise packed/planar boundaries with independent alpha and significant low bits."""
import hashlib, json, struct, subprocess, sys, tempfile
from pathlib import Path

pin, ff, out = map(Path, sys.argv[1:])

def sha(data):
    return hashlib.sha256(data).hexdigest()

def convert(command, fmt, width, height, source, transform, target, wire=None):
    result = subprocess.run([*command, '-f','rawvideo','-s',f'{width}x{height}',
                             '-pix_fmt',fmt,'-i',source,'-vf',transform,'-pix_fmt',target,
                             '-fps_mode','passthrough','-f','rawvideo','pipe:1'],
                            input=wire, capture_output=True, timeout=30, check=True)
    return result.stdout

rows = []
with tempfile.TemporaryDirectory() as td:
    f = Path(td) / 'frames.raw'
    for w,h in ((8,6),(17,11),(32,24),(65,49)):
        for fmt, targets in (('ya16le', ('ya8','gray16le')),('ya8',('ya8','yuv420p')),
                             ('nv12',('rgba','rgb24','nv21')),('nv21',('bgra','rgba','nv12'))):
            if fmt.startswith('ya'):
                maximum=65535 if fmt=='ya16le' else 255
                # Three unrelated color/alpha ramps include zero, maximum and sub-byte signal.
                samples=[v for y in range(h*3) for x in range(w) for v in
                         ((0 if x==0 else maximum if x==1 else x*9327+y*731+1)&maximum,
                          (maximum if y==0 else 0 if y==1 else x*1151+y*1669+3)&maximum)]
                wire=struct.pack('<'+('H' if maximum==65535 else 'B')*len(samples),*samples)
            else:
                size=w*h+2*((w+1)//2)*((h+1)//2)
                wire=bytes((97*i+i//13*13)%256 for i in range(3*size))
            f.write_bytes(wire)
            for target in targets:
                for vf in ('hflip','scale=14:12:flags=neighbor','scale=23:17:flags=bicubic+bitexact','transpose=clock,scale=16:12:flags=bilinear'):
                    expected=convert([ff,'-v','error','-threads','1'],fmt,w,h,f,vf,target)
                    for pipe in (False,True):
                        data=convert([pin,'ffmpeg'],fmt,w,h,'pipe:0' if pipe else f,vf,target,wire if pipe else None)
                        rows.append(dict(size=[w,h],source=fmt,target=target,filter=vf,stdin=pipe,input_sha=sha(wire),
                                         actual=sha(data),expected=sha(expected),exact=data==expected))
    # The FFmpeg 9.1 unscaled YUV420P -> P010 writer iterates floor(width/2)
    # UV pairs. Compare each high-bit-aligned output sample to its input.
    widths=[]
    for w,h in ((28,20),(29,21),(31,24),(32,23)):
        uv=(w+1)//2*((h+1)//2)
        wire=bytes(1+i*17%254 for i in range(w*h+2*uv))
        y,u,v=wire[:w*h],wire[w*h:w*h+uv],wire[w*h+uv:]
        wanted=[x<<8 for x in y]+[x<<8 for pair in zip(u,v) for x in pair]
        f.write_bytes(wire)
        for label,cmd in [('ffmpeg',[ff,'-v','error','-threads','1']),('wedeo',[pin,'ffmpeg'])]:
            data=convert(cmd,'yuv420p',w,h,f,'null','p010le')
            actual=struct.unpack('<'+'H'*(len(data)//2),data)
            bad=[i for i,(a,b) in enumerate(zip(actual,wanted)) if a!=b]
            edge=[w*h+row*2*((w+1)//2)+w-1+plane for row in range((h+1)//2) for plane in (0,1)]
            widths.append(dict(engine=label,size=[w,h],bytes=len(data),actual=sha(data),source=sha(wire),
                               missing=len(bad),only_last_pair=bool(bad) and bad==edge))
            assert len(actual)==len(wanted) and (not bad if label=='wedeo' or w%2==0 else bad==edge)
out.write_text(json.dumps(dict(binary=sha(pin.read_bytes()),oracle=sha(ff.read_bytes()),cases=rows,odd_width=widths),indent=2)+'\n')
print(sum(r['exact'] for r in rows),'/',len(rows),'plus',len(widths),'source-preservation checks')
# The small semiplanar RGB enlargement remains independently recorded.
assert all(r['exact'] for r in rows if not (
    r['source'] in ('nv12', 'nv21') and r['target'] in ('rgba','bgra','rgb24') and
    r['size'] == [8,6] and r['filter'].startswith('transpose=')))
