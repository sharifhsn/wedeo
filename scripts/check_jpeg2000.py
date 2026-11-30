#!/usr/bin/env python3
"""Verify lossless JPEG 2000 interchange against native FFmpeg, down to the last sample."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def call(args, data=None):
    return subprocess.run(args, input=data, capture_output=True, timeout=90)


def run(args, data=None):
    p = call(args, data)
    if p.returncode:
        raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-400:]}')
    return p.stdout


def pixels(width, height, channels, depth):
    samples = []
    for i in range(width * height):
        values = [(i * (179 + 31*c) + 29*i*i + 37*c + 3) % (1 << depth) for c in range(channels)]
        if channels in (2, 4):
            values[-1] = [0, (1 << depth)-1, 1, 37, values[-1]][i % 5]
        samples.extend(values)
    return bytes(samples) if depth == 8 else struct.pack(f'<{len(samples)}H', *samples)


def rgba(raw, channels, depth):
    values = raw if depth==8 else [x[0] for x in struct.iter_unpack('<H', raw)]
    output = []
    for i in range(0,len(values),channels):
        v=values[i:i+channels]
        output.extend([v[0]]*3 if channels<=2 else v[:3])
        output.append(v[-1] if channels in (2,4) else (1<<depth)-1)
    return bytes(output) if depth==8 else struct.pack(f'<{len(output)}H', *output)


def main():
    p = argparse.ArgumentParser()
    for name in ('wedeo','oracle','receipt'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    rows, negatives=[], []
    ff=[a.oracle,'-v','error','-threads','1']
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for fmt,channels,depth in [('gray',1,8),('gray16le',1,16),('ya8',2,8),('ya16le',2,16),
                                    ('rgb24',3,8),('rgb48le',3,16),('rgba',4,8),('rgba64le',4,16)]:
            for width,height,prog,tile in [(1,1,'lrcp',256),(33,25,'rlcp',256),(66,50,'rpcl',32)]:
                raw=pixels(width,height,channels,depth)
                expected=rgba(raw,channels,depth)
                for ext in ('jp2','j2k'):
                    src=tmp/('foreign.'+ext)
                    rawin=['-f','rawvideo','-pix_fmt',fmt,'-s',f'{width}x{height}','-i','pipe:0']
                    run([*ff,'-y',*rawin,'-frames:v','1','-threads','1','-c:v','jpeg2000',
                         '-format',ext,'-pred','1','-prog',prog,'-tile_width',str(tile),'-tile_height',str(tile),
                         '-sop','1','-eph','1','-f','image2',src],raw)
                    output_opts=['-frames:v','1','-pix_fmt',fmt,'-f','rawvideo','pipe:1']
                    ref=run([*ff,'-i',src,*output_opts])
                    assert ref==raw,(fmt,width,ext,'foreign reference')
                    wire=src.read_bytes()
                    for pipe in (False,True):
                        source,data=('pipe:0',wire) if pipe else (src,None)
                        got=run([a.wedeo,'frame-image','--to','rgba8' if depth==8 else 'rgba64le',source],data)
                        assert got==expected,(fmt,width,ext,'native read',pipe)
                        target='j2k' if ext=='jp2' else 'jp2'
                        out=tmp/('native.'+target)
                        out.write_bytes(run([a.wedeo,'frame-image','--to',target,source],data))
                        decoded=run([*ff,'-i',out,*output_opts])
                        assert decoded==ref,(fmt,width,ext,'native write',pipe)
                        rows.append(dict(format=fmt,width=width,height=height,source=ext,output=target,
                                         pipe=pipe,progression=prog,tile=tile,input_sha256=sha(wire),
                                         output_sha256=sha(out.read_bytes()),samples=len(raw)*8//depth,
                                         sample_sha256=sha(decoded),rgba_sha256=sha(got)))
        # Verify the ordinary still-to-JP2 path and the specialized RGB accessor.
        w,h=31,21
        raw=pixels(w,h,3,16)
        pam=b'P7\nWIDTH 31\nHEIGHT 21\nDEPTH 3\nMAXVAL 65535\nTUPLTYPE RGB\nENDHDR\n'+b''.join(struct.pack('>H',x[0]) for x in struct.iter_unpack('<H',raw))
        src=tmp/'texture.jp2'
        src.write_bytes(run([a.wedeo,'frame-image','--to','jp2','pipe:0'],pam))
        assert run([*ff,'-i',src,'-pix_fmt','rgb48le','-f','rawvideo','pipe:1'])==raw
        rgb=run([a.wedeo,'frame-rgb24',src])
        assert len(rgb)==3*w*h and rgb==bytes((x[0]*255+32767)//65535 for x in struct.iter_unpack('<H',raw))
        bare=run([a.wedeo,'frame-image','--to','j2k',src])
        # SIZ width field follows SOC, SIZ, Lsiz and Rsiz.
        big=bytearray(bare);big[8:12]=(1<<27).to_bytes(4,'big')
        # The 12-bit samples occupy the high bits of the 16-bit display plane.
        gray12=struct.pack('<256H',*range(256));deep=tmp/'gray12.jp2'
        run([*ff,'-y','-f','rawvideo','-pix_fmt','gray12le','-s','16x16','-i','pipe:0',
             '-c:v','jpeg2000','-pred','1','-f','image2',deep],gray12)
        assert run([*ff,'-i',deep,'-pix_fmt','gray12le','-f','rawvideo','pipe:1'])==gray12
        widened=run([a.wedeo,'frame-image','--to','rgba64le',deep])
        expected16=b''.join(struct.pack('<4H',v<<4,v<<4,v<<4,65535) for v in range(256))
        assert widened==expected16
        for reason,data in [('excessive-reduction',deep.read_bytes()),('truncated',bare[:len(bare)//2]),('missing-eoc',bare[:-2]),('oversized',big)]:
            for use_pipe in (False,True):
                f=tmp/'bad.j2k';f.write_bytes(data)
                r=call([a.wedeo,'frame-image',*(['--reduce','31'] if reason=='excessive-reduction' else []),'--to','rgba64le','pipe:0' if use_pipe else f],data if use_pipe else None)
                assert r.returncode and not r.stdout,(reason,use_pipe)
                negatives.append(dict(reason=reason,pipe=use_pipe,error=r.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(a.oracle.read_bytes()),
                                         cases=rows,from_pam_sha256=sha(raw),negative=negatives),indent=2)+'\n')
    print(len(rows),'exact file/pipe conversions and',len(negatives),'input refusals')


if __name__=='__main__':
    main()
