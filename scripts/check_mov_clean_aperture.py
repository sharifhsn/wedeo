import argparse, hashlib, json, subprocess, tempfile
from pathlib import Path
parser=argparse.ArgumentParser()
for opt in ('wedeo','ffmpeg','ffprobe','audio-ffmpeg','sample','receipt'):
    parser.add_argument('--'+opt,type=Path,required=True)
a=parser.parse_args()
wd,ff,probe,file=a.wedeo,a.ffmpeg,a.ffprobe,a.sample
def run(*cmd):return subprocess.run(cmd,capture_output=True,check=True,timeout=100).stdout
def decode(src,crop):
    data=run(ff,'-v','error','-apply_cropping',crop,'-i',src,'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','yuva444p12le','-f','rawvideo','pipe:1')
    return dict(hash=hashlib.sha256(data).hexdigest(),bytes=len(data))
def info(f):return json.loads(run(probe,'-v','error','-select_streams','v:0','-show_entries','stream=width,height:stream_side_data','-of','json',f))['streams'][0]
reference=decode(file,'all');physical=decode(file,'codec')
assert reference['hash']!=physical['hash']
frame=json.loads(run(wd,'inspect','--verify','--picture-hash','--json',file))
video,audio=frame['decoded_tracks']
assert video['picture_sha256']==physical['hash'] and audio['audio_sample_frames']==1920
audio_oracle=a.audio_ffmpeg
pcm=run(audio_oracle,'-v','error','-i',file,'-map','0:a:0','-f','s16le','-c:a','pcm_s16le','pipe:1')
assert len(pcm)==1920*2*2 and hashlib.sha256(pcm).hexdigest()==audio['pcm_sha256']
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp);out=d/'pixels.mkv';mkv=d/'copy.mkv';mov=d/'again.mov'
    run(wd,'ffmpeg','-i',file,'-an','-c:v','ffv1',out)
    assert decode(out,'all')==reference
    shape=info(out)
    assert shape['width']==1888 and shape['height']==1062
    run(wd,'ffmpeg','-i',file,'-an','-c:v','copy',mkv)
    run(wd,'ffmpeg','-i',mkv,'-an','-c:v','copy',mov)
    copied={f.suffix:dict(physical=decode(f,'codec'),presented=decode(f,'all'),stream=info(f)) for f in (mkv,mov)}
    for r in copied.values():assert r['physical']==physical and r['presented']==reference,r
r=dict(source=file.name,source_stream=info(file),presented=reference,coded=physical,transcoded=shape,
       copy=copied,pcm_reference_sha256=hashlib.sha256(pcm).hexdigest(),audio=audio)
a.receipt.write_text(json.dumps(r,indent=2)+'\n')
print('Coded and clean-aperture hashes, both container copies and 1920 stereo PCM sample frames match')
