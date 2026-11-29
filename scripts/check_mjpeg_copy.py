#!/usr/bin/env python3
"""Check ISO BMFF JPEG signalling, full compressed payloads, clocks and pictures."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def run(argv, data=None):
    p = subprocess.run(argv, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f'{argv}: {p.stderr.decode(errors="replace")[-350:]}')
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for key in ('wedeo','oracle','fixtures','receipt'):
        parser.add_argument('--' + key, required=True, type=Path)
    a = parser.parse_args()
    ff, fp = a.oracle, a.oracle.with_name('ffprobe')
    args = ['-map', '0:v', '-c:v', 'copy']
    raw = ['-map', '0:v', '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1']
    report = ['-v','error','-show_packets','-show_data_hash','sha256','-show_entries',
              'packet=pts,dts,duration,data_hash,flags:stream=codec_name,codec_tag_string,time_base',
              '-of','json']
    rows = []
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        for sampling in ('420','422','444'):
            base = a.fixtures / (sampling+'-65x47.avi')
            ISO = temp / 'source.mp4'
            run([ff,'-v','error','-y','-i',base,*args,'-movflags','faststart',ISO])
            for src in (base,base.with_suffix('.mkv'),base.with_suffix('.mov'),ISO):
                src_hash = sha(src.read_bytes())
                ref_pixels = run([ff,'-v','error','-i',src,*raw])
                input_proof = json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',src]))
                assert input_proof['verified'] and input_proof['decoded_units']==9
                for fmt in ('mov','mp4'):
                    ref = temp / ('stock.'+fmt)
                    got = temp / ('native.'+fmt)
                    run([ff,'-v','error','-y','-i',src,*args,ref])
                    reference=json.loads(run([fp,*report,ref]))
                    for pipe in (False,True):
                        wire=run([a.wedeo,'ffmpeg','-y','-i','pipe:0' if pipe else src,*args,
                                  '-f',fmt,'pipe:1' if pipe else got],src.read_bytes() if pipe else None)
                        if pipe: got.write_bytes(wire)
                        parsed=json.loads(run([fp,*report,got]))
                        assert parsed==reference,(src,fmt,pipe,parsed['streams'],parsed['packets'][:3],reference['packets'][:3])
                        assert parsed['streams'][0]['codec_name']=='mjpeg'
                        assert parsed['streams'][0]['codec_tag_string']==('jpeg' if fmt=='mov' else 'mp4v')
                        assert run([ff,'-v','error','-i',got,*raw])==ref_pixels
                        proof=json.loads(run([a.wedeo,'inspect','--verify','--picture-hash','--json',got]))
                        assert proof['verified'] and proof['decoded_units']==9
                        rows.append(dict(sampling=sampling,source=src.suffix,format=fmt,pipe=pipe,
                                         source_sha256=src_hash,packet_report=parsed,decoded_sha256=sha(ref_pixels)))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows),indent=2)+'\n')
    print(f'{len(rows)} MOV and MP4 stream-copy paths matched the pinned FFmpeg writer and reader')


if __name__=='__main__':
    main()
