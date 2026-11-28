"""Compare real FFprobe packet records, payload hashes, clocks and stream selection."""
import argparse
import json
import random
from pathlib import Path
import subprocess
import tempfile
import wave


def run(command, *opts, data=None):
    result = subprocess.run([*command, *opts], input=data, capture_output=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f"{opts}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle.resolve(), "-v", "error"]
    probes = ([ff[0].with_name("ffprobe"), "-v", "error"], [args.wedeo.resolve(), "ffprobe"])
    checked = 0
    packets = 0

    def compare(*opts, data=None, writer="json"):
        nonlocal checked, packets
        outputs = [run(cmd, *opts, "-of", writer, data=data) for cmd in probes]
        if writer == "json":
            ref, actual = map(json.loads, outputs)
            for key in ref.keys() | actual.keys():
                left, right = ref.get(key), actual.get(key)
                if left != right and isinstance(left, list) and isinstance(right, list):
                    difference = next(((i, a, b) for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
                    raise AssertionError((opts, key, len(left), len(right), difference))
                assert left == right, (opts, key, left, right)
            packets += len(actual.get("packets", []))
        else:
            assert outputs[0] == outputs[1], (opts, writer, [s[:256] for s in outputs])
        checked += 1

    fields = "stream=index,codec_name,sample_rate,channels,time_base,start_pts,duration_ts,nb_read_packets"
    full = ["-show_packets", "-count_packets", "-show_data_hash", "sha256", "-show_entries", fields]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # Contiguous 2.5 ms Opus packets in EBML laces of 2, 3 and 5 on a
        # 4 ms block clock. Some laces have no independently known timestamp.
        lace = Path(__file__).resolve().parents[1] / "tests/wedeo-oracle/data/opus_laces_4ms.mka"
        record = ["-show_data_hash", "sha256", "-show_entries", "packet=pts,dts,duration,size,data_hash"]
        compare(*record, lace)
        copies = []
        failures = []
        for tool, name in ((ff, "oracle"), ([args.wedeo.resolve(), "ffmpeg"], "native")):
            dest = d / (name + ".mp4")
            run(tool, "-itsoffset", "-0.217", "-i", lace, "-c", "copy", "-avoid_negative_ts", "make_zero", dest)
            copies.append(json.loads(run(probes[0], *record, "-of", "json", dest))["packets"])
            bad = subprocess.run([*tool, "-y", "-xerror", "-i", lace, "-c", "copy", dest],
                                 capture_output=True, timeout=20)
            assert bad.returncode and b"monoton" in bad.stderr.lower(), (name, bad.stderr)
            failures.append(bad.returncode)
        assert failures[0] == failures[1]
        assert len(copies[0]) == 20 and copies[0] == copies[1]

        raw = d / "signal.bin"
        samples = random.Random(728).randbytes(10037 * 4)
        for size in (0, 1, 4, len(samples)-1, len(samples)):
            raw.write_bytes(samples[:size])
            for clock in ("-ar", "-sample_rate"):
                inp = ["-f", "s16le", "-ch_layout", "stereo", clock, "22050"]
                compare(*inp, *full, raw)
                compare(*inp, *full, "pipe:0", data=samples[:size])
        wav = d / "signal.wav"
        with wave.open(str(wav), "wb") as s:
            s.setparams((2, 2, 44100, 0, "NONE", ""))
            s.writeframes(samples * 5)
        cases = [wav]
        for codec, ext in (("aac","aac"), ("aac","m4a"), ("flac","flac"), ("alac","m4a"), ("libmp3lame","mp3")):
            src = d / (codec+"."+ext)
            run(ff, "-y", "-i", wav, "-c:a", codec, *(["-f", "mp4"] if ext == "m4a" else []), src)
            cases.append(src)
        for src in cases:
            compare(*full, src)
            compare("-show_entries", "packet=dts,duration,size,data_hash", "-show_data_hash", "sha256", src)
            compare("-show_entries", "packet=pts,size:packet_side_data=skip_samples", src,
                    writer="default=noprint_wrappers=1:nokey=1")
        multiple = d / "two.m4a"
        run(ff, "-i", cases[2], "-i", cases[4], "-map", "0:a", "-map", "1:a", "-c", "copy", "-f", "mp4", multiple)
        for selector in ("a", "a:0", "a:1", "1", "v", "a:17"):
            compare("-select_streams", selector, *full, multiple)
        for limit in (0, 1, 7):
            compare("-read_intervals", f"%+#{limit}", "-select_streams", "a:1", *full, multiple)
        for writer in ("csv=p=0", "compact", "compact=nk=1:s=;"):
            compare("-show_entries", "packet=pts,size:packet_side_data=skip_samples", cases[2], writer=writer)
        for alg in ("SHA224", "SHA384", "SHA512"):
            compare("-show_entries", "packet=data_hash", "-show_data_hash", alg, wav)
        compare("-show_packets", "-show_data", "-f", "s16le", "pipe:0", data=bytes(range(35)))
    print(f"{checked} command comparisons passed; {packets} JSON packet records matched")


if __name__ == "__main__":
    main()
