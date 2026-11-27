"""Check Ogg audio through encoders, stream-copy pipes and independent full decoders."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source
from check_aac_encode import snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]

    def pcm(path, index=0):
        return run(*ff, "-i", path, "-map", f"0:a:{index}", "-f", "f32le", "-")

    def packets(path, index=0):
        report = run(args.oracle.with_name("ffprobe"), "-v", "error", "-select_streams",
                     f"a:{index}", "-show_entries", "packet=pts,duration,data_hash",
                     "-show_data_hash", "sha256", "-of", "json", path)
        return json.loads(report)["packets"]

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        wav, out, ref, read = (root / name for name in ("in.wav", "out", "ref", "read.wav"))
        for codec, fmt, rate, mask, frames, options in [
            ("opus", "ogg", 8000, 4, 2703, []),
            ("opus", "mp4", 8000, 4, 2703, []),
            ("opus", "ogg", 48000, 3, 299, ["-frame_duration", "5", "-application", "lowdelay"]),
            ("opus", "matroska", 48000, 3, 7331, ["-mapping_family", "255"]),
            ("opus", "matroska", 48000, 0x3f, 24097, ["-mapping_family", "1"]),
            ("vorbis", "ogg", 16000, 4, 8001, ["-q:a", "3"]),
            ("vorbis", "ogg", 48000, 3, 24097, ["-b:a", "96000"]),
            ("vorbis", "matroska", 48000, 0x63f, 24097, []),
        ]:
            source(wav, 16, mask, frames, rate)
            encode = ["-c:a", "lib" + codec, *options, "-f", fmt]
            if fmt == "ogg":
                out.write_bytes(run(*wd, "-i", "pipe:0", *encode, "pipe:1", data=wav.read_bytes()))
            else:
                run(*wd, "-i", wav, *encode, out)
            expected = sample_array("f", pcm(out))
            run(*wd, "-i", out, "-c:a", "pcm_f32le", read)
            actual = sample_array("f", pcm(read))
            channels = mask.bit_count()
            output_rate = 48000 if codec == "opus" else rate
            assert len(expected) == len(actual) == frames * output_rate // rate * channels, (codec, fmt)
            # Check each speaker independently so a silent or swapped channel is visible.
            for ch in range(channels):
                x, y = expected[ch::channels], actual[ch::channels]
                assert any(x) and snr(x, y) > 60, (codec, ch)
            if codec == "opus" and not (fmt == "mp4" and rate < 48000):
                run(*ff, "-i", wav, *encode, ref)
                clocks = lambda path: [(p["pts"], p["duration"]) for p in packets(path)]
                assert clocks(out) == clocks(ref), (codec, fmt, options)
        # Independent source, two tracks with different lengths and languages.
        second, container, copied = root / "second.wav", root / "source.mka", root / "copy.mka"
        source(wav, 16, 3, 18037, 48000)
        source(second, 16, 4, 64831, 48000)
        run(*ff, "-i", wav, "-i", second, "-map", "0:a", "-map", "1:a", "-c:a:0", "libopus",
            "-c:a:1", "libvorbis", "-metadata:s:a:0", "language=eng",
            "-metadata:s:a:1", "language=fra", "-f", "matroska", container)
        run(*wd, "-i", container, "-c", "copy", "-f", "ogg", out)
        run(*wd, "-i", "pipe:0", "-c", "copy", copied, data=out.read_bytes())
        proof = json.loads(run(args.wedeo, "inspect", "--verify", "--json", out))
        assert proof["health"]["is_clean"]
        assert [(t["codec"], t["language"]) for t in proof["tracks"]] == [("opus", "eng"), ("vorbis", "fra")]
        for index in (0, 1):
            hashes = lambda path: [p["data_hash"] for p in packets(path, index)]
            assert hashes(container) == hashes(out) == hashes(copied)
            assert pcm(container, index) == pcm(out, index) == pcm(copied, index)
        # Even a sub-second Vorbis source with only one EOS audio page must
        # retain its original presented samples on an Ogg-to-Ogg stream copy.
        run(*ff, "-i", wav, "-c:a", "libvorbis", "-f", "ogg", ref)
        run(*wd, "-i", ref, "-c", "copy", "-f", "ogg", out)
        assert pcm(out) == pcm(ref) and packets(out) == packets(ref)
        bad = subprocess.run([*wd, "-i", wav, "-c:a", "opus", "-frame_duration", "13",
                              "-f", "ogg", out], capture_output=True)
        assert bad.returncode and b"frame_duration" in bad.stderr

    print("Opus and Vorbis encode, EOS, per-speaker decode, packet clocks, two-track remux and pipes passed.")


if __name__ == "__main__":
    main()
