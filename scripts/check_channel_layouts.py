"""Compare explicit FFmpeg channel layouts, ordered stream selection and complete decoded PCM."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from check_aac_encode import signal, snr
from check_ac3 import run, sample_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    a = parser.parse_args()
    wd = [a.wedeo, "ffmpeg", "-y"]
    ff = [a.oracle, "-v", "error", "-xerror", "-y"]
    fp = a.oracle.with_name("ffprobe")
    catalog = run(a.oracle,"-hide_banner","-layouts")
    assert run(a.wedeo,"ffmpeg","-layouts")==run(a.wedeo,"ffprobe","-layouts")==catalog
    n = 8192
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav = root / "speakers.wav"
        def source(layout, ch):
            pcm = signal(n,48000,ch,{3:61,11:89} if layout=="7.2.3" else 3 if ch>4 else None)
            run(*ff,"-f","s16le","-ch_layout",layout,"-ar","48000","-i","pipe:0",wav,data=pcm.tobytes())
            return pcm

        def inspect(path):
            return json.loads(run(fp,"-v","error","-show_entries",
                                  "stream=codec_name,channel_layout,channels,sample_rate,start_pts,time_base",
                                  "-of","json",path))["streams"]

        def decode(path,i):
            return run(*ff,"-i",path,"-map",f"0:a:{i}","-f","s16le","pipe:1")

        def compare(opts, data=None):
            ref, got = root/"ref.mp4", root/"actual.mp4"
            run(*ff,*opts,ref,data=data)
            run(*wd,*opts,got,data=data)
            expected,actual = inspect(ref),inspect(got)
            assert actual == expected,(opts,actual,expected)
            for i in range(sum("channels" in t for t in actual)):
                assert decode(got,i)==decode(ref,i),(opts,i)
            return got

        for layout,ch in [("7.2.3",12),("9.1.6",16)]:
            pcm=source(layout,ch)
            for inp in [wav,"pipe:0"]:
                data=wav.read_bytes() if inp=="pipe:0" else None
                # -guess_layout_max 0 isolates the input declaration.
                opts=["-guess_layout_max","0","-ch_layout",layout,"-i",inp]
                got=compare([*opts,"-c:a","pcm_s16le"],data)
                assert decode(got,0)==pcm.tobytes()
                for exe in [wd,ff]:
                    movie=root/"audio.mp4"
                    run(*exe,*opts,"-c:a","aac",movie,data=data)
                    assert inspect(movie)[0]["channel_layout"]==layout
                    samples=sample_array("h",decode(movie,0))
                    assert len(samples)==len(pcm)
                    assert min(snr(pcm[k::ch],samples[k::ch]) for k in range(ch))>12
            # The WAVE file has no mask for these extended positions. A zero
            # guessing limit must not silently attach a different speaker layout.
            for exe in [wd,ff]:
                res=subprocess.run([*exe,"-guess_layout_max","0","-i",wav,"-c:a","pcm_s16le",root/"unknown.mp4"],
                                   capture_output=True,timeout=20)
                assert res.returncode,(layout,exe)
            # Reference-authored PCM's chnl must survive a Wedeo copy.
            ref=root/"ref.mp4";got=root/"copy.mp4"
            run(*ff,"-ch_layout",layout,"-i",wav,"-c:a","pcm_s16le",ref)
            run(*wd,"-guess_layout_max","0","-i",ref,"-c:a","copy",got)
            assert inspect(got)==inspect(ref) and decode(got,0)==pcm.tobytes()

        # ISO configuration 3 orders FC, FL, FR. Omitting FC yields stereo.
        # Keep the box size fixed so the sample offsets in the movie remain valid.
        pcm=source("stereo",2)
        standard=root/"standard.mp4"
        run(*ff,"-i",wav,"-c:a","pcm_s16le",standard)
        movie=standard.read_bytes()
        at=movie.index(b"chnl")+4
        assert movie[at:at+6]==bytes.fromhex("000000000102")
        for payload in (bytes.fromhex("0000000001030000000000000001"),
                        bytes.fromhex("01000000100200020001")):
            variant=root/"positions.mp4"
            variant.write_bytes(movie[:at]+payload+bytes(14-len(payload))+movie[at+14:])
            copied=root/"positions-copy.mp4"
            run(*wd,"-guess_layout_max","0","-i",variant,"-c:a","copy",copied)
            assert inspect(copied)==inspect(variant) and decode(copied,0)==pcm.tobytes()

        source("quad",4)
        for selector in ("quad(side)", "FL+FR+SL+SR", "0x603"):
            compare(["-channel_layout",selector,"-i",wav,"-ch_layout","stereo","-c:a","pcm_s16le"])
        source("stereo",2)
        compare(["-ch_layout","FR+FL","-i",wav,"-ch_layout","stereo","-c:a","pcm_s16le"])
        two=root/"two.mkv"
        run(*ff,"-i",wav,"-i",wav,"-map","0:a","-map","1:a","-c:a","pcm_s16le",two)
        film=Path(__file__).resolve().parents[1]/"web/samples/h264_aac_320x240.mp4"
        opts=["-i",film,"-ch_layout:a:1","FR+FL","-i","pipe:0",
              "-filter_complex","[1:a:0]volume=0.5[x]","-map","0:v","-map","1:a:1","-map","[x]",
              "-c:v","copy","-c:a","pcm_s16le","-ch_layout:a","mono","-ch_layout:1","stereo"]
        got=compare(opts,two.read_bytes())
        assert [s["channels"] for s in inspect(got) if "channels" in s]==[2,1]
        for fmt, layout, count in [("mov","7.2.3",12),("mov","FR+FL",2),
                                   ("aiff","quad(side)",4),("caf","5.1(side)",6)]:
            source("stereo" if count==2 else layout,count)
            src=root/"apple"
            for exe in (ff, wd):
                flags=["-movflags","+faststart"] if fmt=="mov" and exe==ff else []
                run(*exe,"-ch_layout",layout,"-i",wav,"-c:a","pcm_s16le",*flags,"-f",fmt,src)
                expected=inspect(src)[0]["channel_layout"]
                for inp in (src,"pipe:0"):
                    data=src.read_bytes() if inp=="pipe:0" else None
                    got=root/"positions.mp4"
                    run(*wd,"-guess_layout_max","0","-i",inp,"-c:a","pcm_s16le",got,data=data)
                    assert inspect(got)[0]["channel_layout"]==expected and decode(got,0)==decode(src,0)
        # AAC carries speaker roles in its access units and configuration. A
        # same-count demuxer hint cannot reverse a decoded stereo soundtrack.
        source("stereo",2)
        coded=root/"coded.mp4"
        run(*ff,"-i",wav,"-c:a","aac",coded)
        for exe in (wd,ff):
            control=root/"control.mp4"
            override=root/"override.mp4"
            run(*exe,"-i",coded,"-c:a","pcm_s16le",control)
            run(*exe,"-ch_layout","FR+FL","-i",coded,"-c:a","pcm_s16le",override)
            assert inspect(override)==inspect(control) and decode(override,0)==decode(control,0)
        for opts in [["-ch_layout","5.1","-i",wav],["-ch_layout","unknown","-i",wav],
                     ["-i",wav,"-ch_layout:a:0","unknown"]]:
            for exe in [wd,ff]:
                res=subprocess.run([*exe,*opts,"-c:a","aac",root/"bad.mp4"],capture_output=True,timeout=15)
                assert res.returncode,(opts,exe)
        print("High-channel WAV and pipe declarations, PCM labels, per-speaker AAC, rematrixing and ordered stream overrides passed.")


if __name__=="__main__":
    main()
