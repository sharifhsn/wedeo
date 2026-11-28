"""Exercise AC-3 signal, packet, timing and integrity boundaries using actual files and pipes."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def run(*args, data=None):
    r = subprocess.run(args, input=data, capture_output=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f"{args}: {r.stderr.decode(errors='replace')}")
    return r.stdout


def failed_verification(binary, path, status):
    result = subprocess.run([binary, "inspect", "--verify", "--json", path], capture_output=True, timeout=60)
    assert result.returncode, path
    report = json.loads(result.stdout)
    assert report["verified"] is False and report["verification_status"] == status, report
    return report


def sample_array(kind, data):
    values = array.array(kind)
    values.frombytes(data)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wedeo", required=True, type=Path)
    ap.add_argument("--oracle", default=Path("target/ffmpeg-oracle/ffmpeg"), type=Path)
    opts = ap.parse_args()
    ff, wd = opts.oracle, opts.wedeo

    def reference(path):
        return run(ff, "-v", "error", "-xerror", "-err_detect", "crccheck+explode",
                   "-i", path, "-f", "f32le", "-")

    def packets(path, fields="pts,dts,duration,data_hash"):
        result = run(ff.with_name("ffprobe"), "-v", "error", "-show_entries", "packet=" + fields,
                     "-show_data_hash", "sha256", "-of", "json", path)
        return json.loads(result)["packets"]

    def decoded(source, dest, stdin=False):
        run(wd, "ffmpeg", "-y", "-i", "pipe:0" if stdin else source, "-c:a", "pcm_f32le", dest,
            data=source.read_bytes() if stdin else None)
        return reference(dest)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        raw, wav = folder / "source.ac3", folder / "decoded.wav"
        # A millisecond Matroska clock rounds both encoder delay and syncframe
        # duration. A complete MP4 copy must retain the input's decoded samples.
        from check_alac import source as pcm_source
        for rate, samples in ((44100, 1281), (48000, 255), (48000, 96093)):
            pcm_source(wav, 16, 4, samples, rate)
            mkv, movie = folder / "trimmed.mkv", folder / "trimmed.mp4"
            run(ff, "-v", "error", "-y", "-i", wav, "-c:a", "ac3", mkv)
            expected = reference(mkv)
            run(wd, "ffmpeg", "-y", "-i", "pipe:0", "-c", "copy", movie, data=mkv.read_bytes())
            assert packets(mkv, "data_hash") == packets(movie, "data_hash") and reference(movie) == expected
            if samples == 255:
                # Libavformat replaces this packet's discard padding when it injects
                # CodecDelay. The typed native reader applies both container trims.
                assert len(expected) == (1536 - 256) * 4
                run(wd, "transcode", "-y", "-i", mkv, "--audio", "pcm_f32le", "-o", wav)
                assert len(reference(wav)) == samples * 4
        worst_snr, worst_peak = float("inf"), 0
        cases = [("mono", 1, 32000, 96), ("stereo", 2, 44100, 192), ("3.0", 3, 48000, 256),
                 ("4.0", 4, 44100, 384), ("quad(side)", 4, 48000, 384),
                 ("5.0(side)", 5, 48000, 448), ("5.1(side)", 6, 48000, 448)]
        for layout, channels, rate, kbps in cases:
            rng = random.Random(127)
            samples = array.array("h")
            for n in range(15913):
                for ch in range(channels):
                    hz = 73 if ch == 3 and channels == 6 else 341 + 193 * ch
                    samples.append(round(6200 * math.sin(n * hz * 2 * math.pi / rate) + rng.randrange(-280, 281)))
            if sys.byteorder != "little":
                samples.byteswap()
            run("ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ch_layout", layout,
                "-i", "pipe:0", "-c:a", "ac3", "-b:a", str(kbps*1000), raw, data=samples.tobytes())
            master = raw.read_bytes()
            expected = reference(raw)
            output = decoded(raw, wav)
            assert len(expected) == len(output) and any(expected), layout
            x, y = sample_array("f", expected), sample_array("f", output)
            noise = sum((a-b)**2 for a,b in zip(x,y))
            snr = 10 * math.log10(sum(a*a for a in x) / noise) if noise else float("inf")
            s16 = lambda v: min(32767, max(-32768, round(v*32768)))
            peak = max(abs(s16(a)-s16(b)) for a,b in zip(x,y))
            assert snr > 115 and peak <= 1, (layout, snr, peak)
            worst_snr, worst_peak = min(snr,worst_snr), max(peak,worst_peak)
            assert decoded(raw, wav, stdin=True) == output
            audit = json.loads(run(wd, "inspect", raw, "--json", "--level", "packet", "--max-packets", "1000"))
            ref = packets(raw, "pts,dts,duration,pos,size,data_hash")
            assert len(ref) == len(audit["packets"]) == len(x)//(1536*channels)
            for p, q in zip(audit["packets"],ref):
                assert all(p[k] == int(q[k]) for k in ("pts","dts","duration","pos","size"))
                assert "SHA256:" + hashlib.sha256(master[p["pos"]:p["pos"]+p["size"]]).hexdigest() == q["data_hash"]
            track = audit["tracks"][0]
            assert (track["sample_rate"], track["channels"], track["channel_layout"]) == (rate, channels, layout)
            for ext in ("mkv", "mp4"):
                own, refbox = folder/("own."+ext), folder/("ref."+ext)
                run(wd, "ffmpeg", "-y", "-i", raw, "-c", "copy", own)
                run(ff, "-v", "error", "-y", "-i", raw, "-c", "copy", refbox)
                assert packets(own) == packets(refbox) and reference(own) == reference(refbox)
                assert decoded(refbox, wav) == output
                cross = "mp4" if ext == "mkv" else "mkv"
                converted, ref_cross = folder/("converted."+cross), folder/("ref-cross."+cross)
                run(wd, "ffmpeg", "-y", "-i", refbox, "-c", "copy", converted)
                run(ff, "-v", "error", "-y", "-i", refbox, "-c", "copy", ref_cross)
                assert packets(converted) == packets(ref_cross) and reference(converted) == reference(ref_cross)
                assert run(wd, "ffmpeg", "-i", own, "-c", "copy", "-f", "ac3", "pipe:1") == master
            swapped = folder/"swapped.ac3"
            words = bytearray(master)
            words[::2], words[1::2] = master[1::2], master[::2]
            swapped.write_bytes(words)
            assert decoded(swapped, wav) == output
            own = folder/"normalized.mp4"
            run(wd, "ffmpeg", "-y", "-i", swapped, "-c", "copy", own)
            assert reference(own) == reference(folder/"ref.mp4")
        # Compare an actual lossy encode carrying start/end trims, rather
        # than assuming raw coded duration is the audible duration in MOV.
        for ext in ("mp4", "mov", "mkv"):
            edited = folder / ("edited." + ext)
            run("ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "48000", "-ac", "1",
                "-i", "pipe:0", "-c:a", "ac3", edited, data=samples.tobytes()[:3073*2])
            ref_pcm = sample_array("f", reference(edited))
            actual = sample_array("f", decoded(edited, wav))
            assert 0 < len(ref_pcm) == len(actual) < 4608, (ext, len(ref_pcm), len(actual))
            assert max(abs(a-b) for a,b in zip(ref_pcm,actual)) < 3e-6
        # A prefixed ID3v2 tag changes file offsets without advancing sample time.
        tagged = folder / "id3.ac3"
        tagged.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x10" + bytes(16) + master)
        assert decoded(tagged, wav, stdin=True) == output
        damaged = folder/"bad.ac3"
        changed = bytearray(master)
        changed[int(ref[0]["size"])-1] ^= 1
        damaged.write_bytes(changed)
        bad = failed_verification(wd, damaged, "unclean")
        assert not bad["health"]["is_clean"] and bad["health"]["corrupt_packets"] > 0
        damaged.write_bytes(master[:-1])
        assert subprocess.run([wd, "inspect", damaged, "--verify", "--json"], capture_output=True, timeout=60).returncode != 0
        print(f"{len(cases)} layouts, all PCM through EOS, worst {worst_snr:.2f} dB and {worst_peak} S16 unit; raw/MKV/MP4 packet and integrity controls passed")


if __name__ == "__main__":
    main()
