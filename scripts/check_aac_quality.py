"""Verify AAC quality control through actual encoder, muxer and decoder processes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from check_aac_encode import signal, snr, swapped
from check_aac_high_rate import adts_frames
from check_ac3 import run, sample_array


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wedeo", required=True, type=Path)
    ap.add_argument("--oracle", required=True, type=Path)
    args = ap.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def records(path, track=0):
        doc = json.loads(run(probe, "-v", "error", "-select_streams", f"a:{track}",
                             "-show_data_hash", "sha256", "-show_entries",
                             "stream=time_base,start_pts,duration_ts,sample_rate,channels,channel_layout:"
                             "packet=pts,dts,duration,size,data_hash", "-of", "json", path))
        payloads = [p.pop("data_hash") for p in doc["packets"]]
        sizes = [int(p.pop("size")) for p in doc["packets"]]
        return doc, payloads, sizes

    def decode(path, track=0):
        return sample_array("h", run(*ff, "-xerror", "-i", path, "-map", f"0:a:{track}", "-f", "s16le", "-"))

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        src = d / "input.wav"
        pcm = signal(48037, 48000, 2)
        with wave.open(str(src), "wb") as f:
            f.setparams((2, 2, 48000, len(pcm)//2, "NONE", ""))
            f.writeframes(pcm.tobytes() if sys.byteorder == "little" else swapped(pcm))
        measured = {}
        for quality in ("0.5", "1", "2", "4"):
            outputs = []
            for name, exe in [("ff", ff), ("wd", wd)]:
                out = d / f"{name}-{quality}.mp4"
                run(*exe, "-i", src, "-c:a", "aac", "-q:a", quality, out)
                geometry, payloads, sizes = records(out)
                audio = decode(out)
                assert len(audio) == len(pcm)
                outputs.append(geometry)
                measured[name,quality] = (payloads, sum(sizes), min(snr(pcm[c::2], audio[c::2]) for c in range(2)))
                assert all(0 < size <= 1536 for size in sizes)
            assert outputs[0] == outputs[1]
        for name in ("ff", "wd"):
            ladder = [measured[name,q] for q in ("0.5", "1", "2", "4")]
            assert len({tuple(x[0]) for x in ladder}) == 4
            assert all(a[1] < b[1] for a,b in zip(ladder, ladder[1:])), name
            assert ladder[-1][2] > ladder[0][2] + 2.0, name
        for opts, expected in [(["-aq", "2"], "2"), (["-qscale:a", "4", "-q:a:0", "1"], "1"),
                               (["-q:a", "4", "-qscale:0", "0.5"], "0.5")]:
            out = d / "alias.mp4"
            run(*wd, "-i", "pipe:0", "-c:a", "aac", *opts, out, data=src.read_bytes())
            assert records(out)[1] == measured["wd",expected][0], opts
        out = d / "multi.mp4"
        run(*wd, "-i", src, "-map", "0:a", "-map", "0:a", "-c:a", "aac", "-q:a", "1", "-q:a:1", "4", out)
        assert records(out,0)[1] == measured["wd","1"][0] and records(out,1)[1] == measured["wd","4"][0]
        for bad in [["-i", src, "-q:a", "bad"], ["-q:a", "1", "-i", src]]:
            for exe in (ff, wd):
                result = subprocess.run([*exe, *bad, "-c:a", "aac", d/"invalid.mp4"], capture_output=True, timeout=10)
                assert result.returncode, (exe, bad)

        # VBR must also honor the narrower ADTS limit for a 16-channel program.
        n, rate, ch = 8193, 16000, 16
        wide = signal(n, rate, ch, {3:31})
        run(*ff, "-f", "s16le", "-ar", str(rate), "-ch_layout", "9.1.6", "-i", "pipe:0",
            "-c:a", "pcm_s16le", src, data=wide.tobytes() if sys.byteorder == "little" else swapped(wide))
        hashes = []
        for q in ("1", "8"):
            opts = ["-ch_layout", "9.1.6", "-i", "pipe:0", "-c:a", "aac", "-q:a", q, "-f", "adts", "pipe:1"]
            data = run(*wd, *opts, data=src.read_bytes())
            frames = list(adts_frames(data))
            assert len(frames) == math.ceil(n/1024)+1 and frames[0][7] >> 5 == 5
            raw = run(*ff, "-xerror", "-f", "aac", "-i", "pipe:0", "-f", "s16le", "-", data=data)
            assert len(raw) == len(frames)*1024*ch*2
            hashes.append(hashlib.sha256(data).digest())
        assert hashes[0] != hashes[1]
    print("AAC quality ladder, decoded error, aliases, stream selection, timestamps, EOS and wide ADTS passed.")


if __name__ == "__main__":
    main()
