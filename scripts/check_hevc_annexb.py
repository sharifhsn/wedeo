#!/usr/bin/env python3
"""Cross-check raw HEVC on files and forward-only input without synthesizing a source clock."""
import argparse, hashlib, json, subprocess, tempfile
from pathlib import Path

def run(*args,**kwargs):
    return subprocess.run(args,capture_output=True,check=True,timeout=90,**kwargs).stdout

p=argparse.ArgumentParser()
for opt in ('wedeo','ffmpeg','ffprobe','fixture_dir','extractor','receipt'):
    p.add_argument('--'+opt.replace('_','-'),required=True,type=Path)
a=p.parse_args()
rows=[]
with tempfile.TemporaryDirectory() as tmp:
    for name in ('hevc.mp4','hevc10.mp4','hevc-crop10.mp4'):
        src=a.fixture_dir/name
        path=Path(tmp)/(name+'.hevc')
        run(a.extractor,'-v','error','-i',src,'-c:v','copy','-bsf:v','hevc_mp4toannexb','-f','hevc',path)
        raw=path.read_bytes()
        info=json.loads(run(a.ffprobe,'-v','error','-f','hevc','-count_frames','-show_entries','stream=width,height,pix_fmt,nb_read_frames','-of','json',path))['streams'][0]
        ref=run(a.ffmpeg,'-v','error','-f','hevc','-i',path,'-fps_mode','passthrough','-threads','1','-pix_fmt',info['pix_fmt'],'-f','rawvideo','pipe:1')
        digest=hashlib.sha256(ref).hexdigest()
        for source,data in ((str(path),None),('pipe:0',raw)):
            report=json.loads(run(a.wedeo,'inspect','--verify','--picture-hash','--json',source,input=data))
            track=report['decoded_tracks'][0]
            probe=json.loads(run(a.wedeo,'ffprobe','-show_streams','-of','json',source,input=data))['streams'][0]
            assert all(probe[k]==info[k] for k in ('width','height','pix_fmt'))
            assert report['verified'] and track['video_pictures']==int(info['nb_read_frames']) and track['picture_sha256']==digest
            rows.append(dict(file=name,pipe=data is not None,stream=info,sha256=digest,track=track))
    broken=Path(tmp)/'invalid.hevc';broken.write_bytes(b'\x00\x00\x01\x26\x01\x80')
    bad=subprocess.run([a.wedeo,'inspect','--verify','--picture-hash','--json',broken],capture_output=True)
    assert bad.returncode and (not bad.stdout or not json.loads(bad.stdout)['verified'])
a.receipt.write_text(json.dumps(dict(inputs=rows,invalid_rejected=True),indent=2)+'\n')
print('Six file/pipe raw HEVC decodes matched stream geometry, native pixels and EOS.')
