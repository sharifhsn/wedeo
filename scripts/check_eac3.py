"""Check Enhanced AC-3 across frame sizes, speaker layouts, elementary streams and Matroska."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from check_ac3 import run, sample_array
from check_aac_encode import signal, snr, swapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-y", "-v", "error", "-xerror", "-err_detect", "crccheck+explode"]
    wd = [args.wedeo, "ffmpeg", "-y"]

    def pcm(path, raw=False):
        return run(*ff, *(["-f", "eac3"] if raw else []), "-i", path, "-f", "f32le", "pipe:1")

    def packets(path, raw=False):
        result = run(args.oracle.with_name("ffprobe"), "-v", "error", *(["-f", "eac3"] if raw else []),
                     "-show_entries", "packet=pts,dts,duration,size:packet_side_data=skip_samples,discard_padding",
                     "-of", "json", path)
        return json.loads(result)["packets"]

    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        wav, out, ref, decoded = [d / f for f in ("in.wav", "out", "ref", "decoded.wav")]
        for sr, layout, ch, bps, blocks in [
            (32000, "mono", 1, 96000, 6), (44100, "stereo", 2, 192000, 6),
            (48000, "3.0", 3, 320000, 6), (48000, "5.1(side)", 6, 448000, 6),
            (48000, "stereo", 2, 1152000, 3), (48000, "stereo", 2, 2500000, 2),
            (48000, "stereo", 2, 4000000, 1),
        ]:
            count = 6477
            samples = signal(count, sr, ch, 3 if ch == 6 else None)
            run(*ff, "-f", "s16le", "-ar", str(sr), "-ch_layout", layout, "-i", "pipe:0",
                "-c:a", "pcm_s16le", wav, data=samples.tobytes() if sys.byteorder == "little" else swapped(samples))
            for fmt in ("eac3", "matroska", "mp4", "mov"):
                raw = fmt == "eac3"
                options = ["-c:a", "eac3", "-b:a", str(bps), "-f", fmt]
                run(*ff, "-i", wav, *options, ref)
                if raw:
                    out.write_bytes(run(*wd, "-i", "pipe:0", *options, "pipe:1", data=wav.read_bytes()))
                    assert [1, 2, 3, 6][(out.read_bytes()[4] >> 4) & 3] == blocks
                else:
                    run(*wd, "-i", wav, *options, out)
                packet_list = packets(out, raw)
                assert packet_list == packets(ref, raw), (fmt, layout, bps)
                if fmt in ("mp4", "mov"):
                    def atom(path, tag):
                        data = path.read_bytes()
                        at = data.index(tag)
                        return data[at + 4:at + int.from_bytes(data[at-4:at], "big") - 4]
                    assert atom(out, b"dec3") == atom(ref, b"dec3")
                    # stsz records physical six-block conversion groups, whereas
                    # ffprobe exposes the syncframes within them as packets.
                    assert atom(out, b"stsz") == atom(ref, b"stsz")
                for path in [out, ref]:
                    expected = sample_array("f", pcm(path, raw))
                    run(*wd, "-i", path, "-c:a", "pcm_f32le", decoded)
                    actual = sample_array("f", pcm(decoded))
                    length = len(packet_list) * blocks * 256 if raw else count
                    assert len(expected) == len(actual) == length * ch
                    for i in range(ch):
                        assert snr(expected[i::ch], actual[i::ch]) > 110, (layout, i)
                        master = [v / 32768 for v in samples[i::ch]]
                        start = 256 if raw else 0
                        assert snr(master, expected[i::ch][start:start + count]) > 17, (layout, i)
                if raw:
                    coded = out.read_bytes()
                    assert run(*wd, "-i", "pipe:0", "-c", "copy", "-f", "eac3", "pipe:1", data=coded) == coded
                    boxed = d / "copy.mka"
                    run(*wd, "-i", out, "-c", "copy", boxed)
                    assert run(*wd, "-i", boxed, "-c", "copy", "-f", "eac3", "pipe:1") == coded
                    if sr==44100:
                        movie=d/"untrimmed.mp4"
                        run(*wd, "-i", out, "-c", "copy", movie)
                        run(*wd, "-i", movie, "-c:a", "pcm_f32le", decoded)
                        from_movie=pcm(decoded)
                        run(*wd, "-i", out, "-c:a", "pcm_f32le", decoded)
                        assert pcm(decoded)==from_movie and pcm(movie)==pcm(out,True)
        # MOV finalizes a group on the presentation clock before parsing its
        # syncframes. One EOF-only syncframe can have no known packet duration.
        for rate, bps, count, delay in [
            (32000, 192000, 192, "0"), (48000, 192000, 288, "0.015"),
            (48000, 2500000, 16700, "0.015"), (44100, 192000, 15343, "0.117"),
        ]:
            samples = signal(count, rate, 1)
            data = samples.tobytes() if sys.byteorder == "little" else swapped(samples)
            run(*ff, "-itsoffset", delay, "-f", "s16le", "-ar", str(rate), "-ac", "1",
                "-i", "pipe:0", "-c:a", "eac3", "-b:a", str(bps), "-movie_timescale", str(rate),
                "-f", "mp4", ref, data=data)
            fields = ["-v", "error", "-show_entries",
                      "packet=pts,dts,duration,size:packet_side_data=skip_samples,discard_padding",
                      "-of", "json", ref]
            assert json.loads(run(args.wedeo, "ffprobe", *fields))["packets"] == packets(ref)
            opts = ["-i", ref, "-f", "s16le", "-"]
            x, y = (sample_array("h", run(*prog, *opts)) for prog in (ff, wd))
            assert len(x) == len(y) and x and max(abs(a-b) for a,b in zip(x,y)) <= 1, (rate,bps,count,delay)

        # These one-frame elementary files also resemble AV1 when only a
        # few bytes are considered. Probe stdin with no extension hint.
        for count, bps, frames in [(1, 192000, 1536), (255, 2500000, 512), (256, 2500000, 512)]:
            samples = signal(count, 48000, 1)
            run(*ff, "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "pipe:0", "-c:a", "pcm_s16le",
                wav, data=samples.tobytes() if sys.byteorder == "little" else swapped(samples))
            one = run(*wd, "-i", wav, "-c:a", "eac3", "-b:a", str(bps), "-f", "eac3", "pipe:1")
            run(*wd, "-i", "pipe:0", "-c:a", "pcm_f32le", decoded, data=one)
            assert len(pcm(decoded)) == frames*4
        fixture = Path(__file__).resolve().parents[1] / "tests/wedeo-oracle/data/eac3_71_tones.eac3"
        original = fixture.read_bytes()
        expected = pcm(fixture, True)
        run(*wd, "-i", fixture, "-c:a", "pcm_f32le", decoded)
        full = pcm(decoded)
        frames = len(full) // (4 * 8)
        assert frames == 13824 and len(expected) == len(full)
        audio = sample_array("f", full)
        # Measure the authored frequency in each WAVE speaker slot. Removing,
        # exchanging or duplicating either side loses the corresponding tone.
        for speaker, hz in enumerate([281, 418, 555, 61, 829, 966, 1103, 1240]):
            band = audio[2048*8+speaker:10048*8:8]
            def power(freq):
                scale = math.tau * freq / 48000
                return (sum(v*math.cos(scale*i) for i,v in enumerate(band))**2
                        + sum(v*math.sin(scale*i) for i,v in enumerate(band))**2) / len(band)**2
            assert power(hz) > .004 and power(hz) > 50 * power(hz+47), (speaker, hz)
        for fmt in ("matroska", "mp4", "mov"):
            run(*wd, "-i", "pipe:0", "-c", "copy", "-f", fmt, out, data=original)
            report = json.loads(run(args.wedeo, "inspect", "--verify", "--json", out))
            assert report["health"]["is_clean"] and report["tracks"][0]["channels"] == 8
            assert pcm(out) == expected
            run(*wd, "-i", out, "-c:a", "pcm_f32le", decoded)
            assert pcm(decoded) == full
            assert run(*wd, "-i", out, "-c", "copy", "-f", "eac3", "pipe:1") == original
        out.write_bytes(coded)
        clean = json.loads(run(args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", out))
        assert clean["health"]["is_clean"]
        for data, message in [(coded[:-1], b"failed to fill"), (coded[:-1] + bytes([coded[-1] ^ 1]), b"crc mismatch")]:
            out.write_bytes(data)
            proc = subprocess.run([args.wedeo, "inspect", "--verify", "--json", out], capture_output=True)
            assert proc.returncode or not json.loads(proc.stdout)["health"]["is_clean"], len(data)
            strict = subprocess.run([args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", out], capture_output=True)
            assert strict.returncode and message in strict.stderr.lower(), (len(data), strict.stderr)
    print("E-AC-3 encode and decode, all four block counts, complete clocks and PCM, 7.1 speaker IDs, raw/MKV/MOV/MP4 copies and CRC controls passed.")


if __name__ == "__main__":
    main()
