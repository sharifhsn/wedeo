"""Qualify AAC prediction, SBR, parametric stereo, and low delay at the CLI boundary."""
import argparse
import json
import math
from pathlib import Path
import tempfile

from check_ac3 import run, sample_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    fixtures = Path(__file__).resolve().parents[1] / "tests/wedeo-oracle/data"

    def read(path):
        return sample_array("h", run(*ff, "-i", path, "-map", "0:a:0", "-f", "s16le", "-"))

    def packets(path):
        return json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error",
                              "-show_entries", "packet=data_hash,pts,dts,duration:stream=time_base",
                              "-show_data_hash", "sha256", "-of", "json", path))

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        wav = root / "decoded.wav"

        def compare(path, profile, channels, *, pipe=False):
            expected = read(path)
            if pipe:
                run(*wd, "-i", "-", "-c:a", "pcm_s16le", wav, data=path.read_bytes())
            else:
                run(*wd, "-i", path, "-c:a", "pcm_s16le", wav)
            actual = read(wav)
            info = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                  "stream=sample_rate,channels", "-of", "json", wav))["streams"][0]
            assert (int(info["sample_rate"]), info["channels"]) == (48000, channels)
            assert len(actual) == len(expected) and max(expected) > 1000, (path, len(actual), len(expected))
            peak = max(abs(a-b) for a, b in zip(actual, expected))
            for ch in range(channels):
                reference, result = expected[ch::channels], actual[ch::channels]
                power = sum(v*v for v in reference)
                noise = sum((a-b)**2 for a,b in zip(reference, result))
                score = 10*math.log10(power/noise) if noise else math.inf
                if profile == "he":
                    assert score > 64 and peak <= 27, (path, ch, score, peak)
                elif profile == "hev2":
                    assert score > 77 and peak <= 2, (path, ch, score, peak)
                else:
                    assert peak <= 1, (path, ch, score, peak)
            return len(actual)//channels

        for profile in ("main", "ltp"):
            elementary = fixtures / f"aac_{profile}_prediction.aac"
            assert compare(elementary, profile, 1, pipe=True) == 16384
            for container in ("mp4", "matroska"):
                dest = root / container
                run(*ff, "-i", elementary, "-c:a", "copy", "-f", container, dest)
                assert compare(dest, profile, 1) == 16384

        for profile in ("he", "hev2", "ld", "eld"):
            src = fixtures / f"aac_{profile}.m4a"
            count = 12346 if profile in ("he", "hev2") else 12345
            assert compare(src, profile, 2) == count
            master = read(src)
            for container in ("mp4", "matroska"):
                copied = root / f"copied-{container}"
                ref = root / f"reference-{container}"
                run(*wd, "-i", src, "-c:a", "copy", "-f", container, copied)
                run(*ff, "-i", src, "-c:a", "copy", "-f", container, ref)
                assert read(copied) == master, (profile, container, "presentation changed")
                assert compare(copied, profile, 2) == count
                info, oracle = packets(copied), packets(ref)
                assert [p["data_hash"] for p in info["packets"]] == [p["data_hash"] for p in oracle["packets"]]
                if container == "mp4" or profile in ("ld", "eld"):
                    assert info == oracle, (profile, container)
            if profile in ("he", "hev2"):
                # ADTS and its reference remuxes identify extensions in-band.
                raw = root / "implicit.aac"
                run(*ff, "-i", src, "-c:a", "copy", "-f", "adts", raw)
                raw_frames = compare(raw, profile, 2, pipe=True)
                for container in ("mp4", "matroska"):
                    dest = root / f"implicit-{container}"
                    opts = ["-movflags", "+faststart"] if container == "mp4" else []
                    run(*ff, "-i", raw, "-c:a", "copy", *opts, "-f", container, dest)
                    assert compare(dest, profile, 2, pipe=True) == raw_frames
            print(profile, "presentation sample frames", count)

        # In-band or implicit PS can expose stereo from a one-channel core.
        assert compare(fixtures / "aac_he_mono.m4a", "he", 2) == 16060

        assert compare(fixtures / "aac_he_no_ps.m4a", "he", 1) == 16060

        protected = fixtures / "aac_he_crc.aac"
        framed = protected.read_bytes()
        assert framed[1] & 1 == 0
        assert run(*wd, "-i", "-", "-c:a", "copy", "-f", "adts", "-", data=framed) == framed
        compare(protected, "he", 2, pipe=True)
        print("Six AAC profiles, presentation edits, implicit extensions, file/pipe decode and ADTS copy passed")


if __name__ == "__main__":
    main()
