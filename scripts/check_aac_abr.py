"""Compare actual AAC average-rate allocation, rate settling, stream selection and drain."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import wave

from check_ac3 import run, sample_array
from check_aac_encode import signal, snr, swapped
import sys
from check_aac_high_rate import adts_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wedeo", required=True, type=Path)
    ap.add_argument("--oracle", required=True, type=Path)
    args = ap.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def measure(path, track=0):
        j = json.loads(run(probe, "-v", "error", "-select_streams", f"a:{track}",
                           "-show_entries", "stream=time_base,start_pts,duration_ts,sample_rate,channels:"
                           "packet=pts,dts,duration,size,data_hash", "-show_data_hash", "sha256", "-of", "json", path))
        sizes = [int(p.pop("size")) for p in j["packets"]]
        hashes = [p.pop("data_hash") for p in j["packets"]]
        raw = run(*ff, "-xerror", "-i", path, "-map", f"0:a:{track}", "-f", "s16le", "-")
        return j, sizes, hashes, hashlib.sha256(raw).hexdigest(), len(raw) // 4

    def rate(sizes):
        return sum(sizes)*8*48000/(1024*len(sizes)*1000)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        src = d / "varied.wav"
        rng = random.Random(917)
        quiet, dense = bytearray(), bytearray()
        for i in range(48000):
            for hz in (331, 353):
                quiet.extend(round(7100 * math.sin(i*math.tau*hz/48000)).to_bytes(2, "little", signed=True))
                dense.extend(rng.randrange(-10000, 10001).to_bytes(2, "little", signed=True))
        with wave.open(str(src), "wb") as wav:
            wav.setparams((2,2,48000,0,"NONE",""))
            for block in (quiet, dense, quiet, dense):
                for _ in range(5):
                    wav.writeframesraw(block)
            wav.writeframesraw(quiet[:4*137])
        total = 20*48000 + 137
        opts = ["-i", src, "-c:a", "aac", "-b:a", "160k"]
        samples = {}
        for name, cmd in [("wd", wd), ("ff", ff)]:
            for rc in ("cbr", "abr"):
                path = d / (name+rc+".mp4")
                run(*cmd, *opts, "-aac_rc", rc, path)
                result = measure(path)
                assert result[-1] == total
                assert 130 < rate(result[1]) < 190
                samples[name,rc] = result
            ref, abr = samples[name,"cbr"], samples[name,"abr"]
            assert ref[0] == abr[0] and ref[2] != abr[2], name
            n = len(abr[1])//4
            def density_response(sizes):
                quiet = sizes[:n] + sizes[2*n:3*n]
                dense = sizes[n:2*n] + sizes[3*n:4*n]
                return rate(dense) - rate(quiet)
            assert density_response(abr[1]) > max(4.0, 2*density_response(ref[1])), name
        assert samples["ff","abr"][0] == samples["wd","abr"][0]

        # The same source mapped twice carries independent rate-control state.
        p = d / "multi.mp4"
        run(*wd, "-i", "pipe:0", "-map", "0:a", "-map", "0:a", "-c:a", "aac", "-b:a", "160k",
            "-aac_rc:a", "abr", "-aac_rc:1", "0", p, data=src.read_bytes())
        for i, rc in enumerate(("abr","cbr")):
            assert measure(p,i)[2:] == samples["wd",rc][2:]
        qdata = run(*wd, *opts, "-q:a", "2", "-f", "adts", "pipe:1")
        assert qdata == run(*wd, *opts, "-aac_rc", "1", "-q:a", "2", "-f", "adts", "pipe:1")
        assert qdata == run(*wd, *opts, "-q:a", "2", "-aac_rc", "abr", "-f", "adts", "pipe:1")
        wire = run(*wd, *opts, "-aac_rc", "1", "-f", "adts", "pipe:1")
        units = list(adts_frames(wire))
        assert len(units) == math.ceil(total/1024)+1
        assert len(run(*ff, "-xerror", "-f", "aac", "-i", "pipe:0", "-f", "s16le", "-", data=wire)) == len(units)*4096
        # One low-frequency band should not have to estimate a program-wide
        # masking target. Independently decode all seven speakers and the LFE.
        master = signal(96037, 48000, 8, 3)
        run(*ff, "-f", "s16le", "-ar", "48000", "-ch_layout", "7.1", "-i", "pipe:0", "-c:a", "pcm_s16le", src,
            data=master.tobytes() if sys.byteorder == "little" else swapped(master))
        run(*wd, "-i", src, "-c:a", "aac", "-b:a", "384k", "-aac_rc", "abr", p)
        decoded = sample_array("h", run(*ff, "-xerror", "-i", p, "-f", "s16le", "-"))
        assert len(decoded) == len(master) and snr(master[3::8], decoded[3::8]) > 30
        assert min(snr(master[i::8], decoded[i::8]) for i in range(8)) > 19
        for cmd in (ff,wd):
            for bad in [["-i",src,"-aac_rc","2"], ["-i",src,"-aac_rc","no-such-mode"], ["-aac_rc","abr","-i",src]]:
                assert subprocess.run([*cmd,*bad,"-c:a","aac",p],capture_output=True,timeout=20).returncode
    print("AAC average-rate response, quality precedence, independent soundtracks, ADTS drain and invalid modes passed.")


if __name__ == "__main__":
    main()
