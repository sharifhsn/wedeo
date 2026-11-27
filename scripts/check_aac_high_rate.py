"""Exercise high-rate AAC quantization, transient windows, bandwidth controls and EOS."""
import argparse
import array
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import wave

from check_aac_encode import signal, snr, swapped
from check_ac3 import run, sample_array


def adts_frames(wire):
    offset = 0
    while offset < len(wire):
        h = wire[offset:offset+7]
        assert len(h) == 7 and h[:2] == b"\xff\xf1"
        size = ((h[3] & 3) << 11) | h[4] << 3 | h[5] >> 5
        assert 7 < size <= 8191 and offset + size <= len(wire)
        yield wire[offset:offset+size]
        offset += size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wedeo", required=True, type=Path)
    ap.add_argument("--oracle", required=True, type=Path)
    args = ap.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def decode(path, track=0):
        return sample_array("h", run(*ff, "-xerror", "-i", path, "-map", f"0:a:{track}", "-f", "s16le", "-"))

    def packets(path):
        return json.loads(run(probe, "-v", "error", "-show_entries",
                              "packet=pts,dts,duration,size:stream=time_base,duration_ts,sample_rate,channels,channel_layout",
                              "-of", "json", path))

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        wav = d / "source.wav"
        n = 48037
        pcm = signal(n, 48000, 8, 3)
        run(*ff, "-f", "s16le", "-ar", "48000", "-ch_layout", "7.1", "-i", "pipe:0",
            "-c:a", "pcm_s16le", wav, data=pcm.tobytes() if sys.byteorder == "little" else swapped(pcm))
        scores = {}
        for kb in (640, 664, 704, 896):
            info = []
            for label, cmd in [("wd", wd), ("ff", ff)]:
                movie = d / (label + ".mp4")
                run(*cmd, "-i", wav, "-c:a", "aac", "-b:a", str(kb * 1000), movie)
                audio = decode(movie)
                assert len(audio) == n * 8
                scores[kb, label] = min(snr(pcm[c::8], audio[c::8]) for c in range(8))
                report = packets(movie)
                sizes = [int(p.pop("size")) for p in report["packets"]]
                actual = sum(sizes) * 8 * 48000 / (len(sizes)*1024)
                assert kb * 900 < actual < kb * 1100 and max(sizes) <= 8 * 768
                info.append(report)
                if label == "wd":
                    readback = d / "decoded.wav"
                    run(args.wedeo, "transcode", "-y", "-i", movie, "--no-video", "--audio", "pcm_s16le", "-o", readback)
                    native = decode(readback)
                    assert len(native) == len(audio) and snr(audio, native) >= 80.0
            assert info[0] == info[1]
        assert scores[704, "wd"] >= scores[640, "wd"] + 1.0, scores
        assert scores[896, "wd"] > scores[704, "wd"], scores
        assert scores[704, "wd"] >= scores[704, "ff"] - 1.0, scores

        # Isolated onsets catch long-window-only encoders that move noise
        # into the preceding silence even while aggregate SNR improves.
        rng = random.Random(71)
        starts = (3000, 10063, 17421, 25612, 37031)
        data = array.array("h", [0]) * (n * 2)
        for start in starts:
            for i in range(start * 2, (start + 1200) * 2):
                data[i] = rng.randrange(-14000, 14001)
        with wave.open(str(wav), "wb") as out:
            out.setparams((2, 2, 48000, n, "NONE", ""))
            out.writeframes(data.tobytes() if sys.byteorder == "little" else swapped(data))
        energy = sum(v*v for v in data)
        for label, cmd in [("wd", wd), ("ff", ff)]:
            movie = d / (label + ".mp4")
            run(*cmd, "-i", wav, "-c:a", "aac", "-b:a", "224k", movie)
            audio = decode(movie)
            assert len(audio) == len(data)
            preceding = sum(v*v for s in starts for v in audio[(s-480)*2:(s-96)*2])
            assert 10 * math.log10(max(preceding, 1) / energy) < -38, label
        opts = ["-c:a", "aac", "-b:a", "224k", "-f", "adts", "pipe:1"]
        wire = run(*wd, "-i", wav, *opts)
        assert wire == run(*wd, "-i", "pipe:0", *opts, data=wav.read_bytes())
        sequences = []
        for packet in adts_frames(wire):
            assert len(packet) <= 2*768+7 and packet[7] == 0x21
            sequences.append((packet[8] >> 5) & 3)
        legal = {0: (0, 1), 1: (2,), 2: (2, 3), 3: (0, 1)}
        assert len(sequences) == math.ceil(n/1024)+1 and set(sequences) == set(legal)
        assert all(b in legal[a] for a,b in zip(sequences, sequences[1:]))

        # Reuse the same physical input twice. The last matching stream
        # option lowers just the second track's spectral cutoff.
        tone = array.array("h", (round(10000*math.sin(i*math.tau*11000/48000)) for i in range(n)))
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, 48000, n, "NONE", ""))
            out.writeframes(tone.tobytes() if sys.byteorder == "little" else swapped(tone))
        for kb in ("64k", "128k"):
            for cmd in (wd, ff):
                out = d / "bandwidth.mp4"
                run(*cmd, "-i", wav, "-map", "0:a", "-map", "0:a", "-c:a", "aac", "-b:a", kb,
                    "-cutoff:a", "16000", "-cutoff:1", "4k", out)
                full, low = decode(out, 0), decode(out, 1)
                assert len(full) == len(low) == n
                high_energy = sum(v*v for v in full[2048:-2048])
                low_energy = sum(v*v for v in low[2048:-2048])
                assert high_energy > 10000*max(1, low_energy), kb
        # A legal MP4 AAC access unit can exceed the ADTS 13-bit frame size.
        # Re-encoding may budget differently. Stream copy must retain the payload.
        rate, ch, n = 16000, 16, 16397
        pcm = signal(n, rate, ch, {3: 31})
        run(*ff, "-f", "s16le", "-ar", str(rate), "-ch_layout", "9.1.6", "-i", "pipe:0",
            "-c:a", "pcm_s16le", wav, data=pcm.tobytes() if sys.byteorder == "little" else swapped(pcm))
        opts = ["-ch_layout", "9.1.6", "-i", wav, "-c:a", "aac", "-aac_pce", "1", "-b:a", "1536000"]
        wide = d / "wide.aac"
        run(*wd, *opts, wide)
        frames = list(adts_frames(wide.read_bytes()))
        assert len(frames) == math.ceil(n/1024) + 1 and frames[0][7] >> 5 == 5
        ref = sample_array("h", run(*ff, "-xerror", "-f", "aac", "-i", wide, "-f", "s16le", "-"))
        run(*wd, "-i", wide, "-c:a", "pcm_s16le", readback)
        native = decode(readback)
        assert len(native) == len(ref) == len(frames)*1024*ch and snr(ref, native) > 80
        aligned = ref[1024*ch:(1024+n)*ch]
        assert all(snr(pcm[c::ch], aligned[c::ch]) > 16 for c in range(ch))
        master = d / "large-packets.mp4"
        run(*ff, *opts, master)
        assert max(int(p["size"]) for p in packets(master)["packets"]) > 8191
        refused = subprocess.run([*wd, "-i", master, "-c", "copy", "-f", "adts", "pipe:1"],
                                 capture_output=True, timeout=30)
        assert refused.returncode and b"13-bit" in refused.stderr
    print("7.1 rate ladder, decoder agreement, attack leakage, window transitions, pipe EOS, stream-scoped cutoff and 16-channel ADTS budgets passed.")


if __name__ == "__main__":
    main()
