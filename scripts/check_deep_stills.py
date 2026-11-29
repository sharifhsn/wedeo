#!/usr/bin/env python3
"""Exercise full-width PNG/TIFF/PAM interchange through the actual CLI and independent raw decodes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

def digest(data):
    return hashlib.sha256(data).hexdigest()

def run(cmd, data=None):
    return subprocess.run(cmd, input=data, capture_output=True, timeout=30)

def main():
    parser = argparse.ArgumentParser()
    for name in ('wedeo','oracle','receipt'):
        parser.add_argument('--'+name, required=True, type=Path)
    a = parser.parse_args()
    rows = []
    negative = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for width,height in [(17,11),(32,18)]:
            for channels,fmt in [(1,'gray16'),(2,'ya16'),(3,'rgb48'),(4,'rgba64')]:
                words = [(i*2029+i//7*271)&65535 for i in range(width*height*channels)]
                if channels in (2,4):
                    words[channels-1::channels*11] = [0]*len(words[channels-1::channels*11])
                wire = struct.pack('<'+'H'*len(words),*words)
                rgba=[]
                for i in range(0,len(words),channels):
                    px=words[i:i+channels]
                    rgba.extend((px[0],)*3 if channels<=2 else px[:3])
                    rgba.append(px[-1] if channels in (2,4) else 65535)
                expected=struct.pack('<'+'H'*len(rgba),*rgba)
                for source in ('png','tiff','pam'):
                    # The reference TIFF encoder does not support gray plus alpha.
                    if channels==2 and source=='tiff':continue
                    file=root/('input.'+source)
                    in_args=['-f','rawvideo','-video_size',f'{width}x{height}','-pix_fmt',fmt+'le','-i','pipe:0']
                    args=[a.oracle,'-v','error','-y',*in_args,'-frames:v','1','-threads','1','-c:v',source,file]
                    q=run(args,wire)
                    assert q.returncode==0,(args,q.stderr)
                    original=file.read_bytes()
                    def decode(file,fmt):
                        return run([a.oracle,'-v','error','-i',file,'-frames:v','1','-threads','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1'])
                    assert decode(file,fmt+'le').stdout==wire,(source,fmt)
                    for target in ('rgba64le','png','pam','tiff'):
                        file_results=[]
                        for path,data in [(file,None),('pipe:0',original)]:
                            p=run([a.wedeo,'frame-image','--to',target,path],data)
                            if not p.returncode and target!='rgba64le':
                                out=root/('export.'+target)
                                out.write_bytes(p.stdout)
                                rgba_output = channels==4 or (channels==2 and target=='tiff')
                                out_fmt = 'rgba64' if rgba_output else fmt
                                decoded=decode(out,out_fmt+'le')
                                actual=decoded.stdout
                                wanted=expected if rgba_output else wire
                                probed=run([a.oracle.with_name('ffprobe'),'-v','error','-show_entries','stream=pix_fmt,width,height','-of','json',out])
                                info=json.loads(probed.stdout).get('streams',[{}])[0]
                                valid=decoded.returncode==0 and info.get('pix_fmt') in (out_fmt+'le',out_fmt+'be') and (info['width'],info['height'])==(width,height)
                            elif not p.returncode:
                                actual=p.stdout
                                wanted=expected
                                info=json.loads(p.stderr)
                                valid=info==dict(width=width,height=height,stride=8*width,pixel_format='rgba64le')
                            else:
                                actual=b''
                                wanted=expected
                                info={'error':p.stderr.decode(errors='replace')[-240:]}
                                valid=False
                            file_results.append(dict(exact=valid and actual==wanted,sha256=digest(actual),reference_sha256=digest(wanted),metadata=info))
                        rows.append(dict(source=source,channels=channels,target=target,width=width,height=height,
                                         input_sha256=digest(original),reference_rgba64le_sha256=digest(expected),
                                         file_and_pipe=file_results,exact=all(r['exact'] for r in file_results)))
                    if width==17 and channels==4:
                        # Strict narrow PNG export must keep refusing deep PNG.
                        if source=='png':
                            p=run([a.wedeo,'frame-rgba8',file]); assert p.returncode!=0 and not p.stdout
                        p=run([a.wedeo,'frame-image','--to','rgba64le','pipe:0'],original[:max(14,len(original)//3)])
                        negative.append(dict(source=source,refused=bool(p.returncode and not p.stdout)))
    receipt=dict(binary_sha256=digest(a.wedeo.read_bytes()),oracle_sha256=digest(a.oracle.read_bytes()),cases=rows,negative=negative)
    a.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
    print(sum(r['exact'] for r in rows),'of',len(rows),'exact')
    return not all(r['exact'] for r in rows) or not all(r['refused'] for r in negative)

if __name__=='__main__':
    raise SystemExit(main())
