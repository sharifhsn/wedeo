"""Compare actual samples from file-fed concat and amix graphs with the independent FFmpeg oracle."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from check_ac3 import run
from check_aac_encode import signal, swapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd, ff = [args.wedeo, "ffmpeg", "-y"], [args.oracle, "-v", "error", "-xerror", "-y"]

    def pcm(path):
        return run(*ff, "-i", path, "-f", "s16le", "pipe:1")

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        a, b, c, multi, ref, out = [root / n for n in ("a.wav", "b.wav", "c.flac", "tracks.mkv", "ref.wav", "out.wav")]
        for path, rate, channels, n, offset, codec in [
            (a, 48000, 1, 8631, 0, "pcm_s16le"), (b, 48000, 1, 7211, 127, "pcm_s16le"),
            (c, 22050, 2, 9797, 31, "flac"),
        ]:
            data = signal(n + offset, rate, channels)[offset * channels:]
            run(*ff, "-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0",
                "-c:a", codec, path, data=data.tobytes() if sys.byteorder == "little" else swapped(data))

        original_a, original_b = pcm(a), pcm(b)
        run(*ff, "-i", a, "-i", b, "-map", "0:a", "-map", "1:a", "-c:a", "flac", multi)
        for inputs, graph, extra, length in [
            (["-i", a, "-i", b], "[0:a][1:a]concat=n=2:v=0:a=1[out]", [], 15842),
            (["-i", a, "-i", b], "[0:a][1:a]amix=normalize=0[out]", [], 8631),
            (["-i", a, "-i", b], "[1:a]adelay=237S[b];[0:a][b]amix=normalize=0[out]", [], 8631),
            (["-i", a, "-i", b], "amix=duration=shortest:weights='0.5 1'[out]", [], 7211),
            (["-i", a, "-i", b], "amix=dropout_transition=0[out]", [], 8631),
            (["-i", multi], "[0:a:1][0:a:0]concat=n=2:v=0:a=1[out]", [], 15842),
            (["-i", a, "-i", c], "[0:a][1:a]amix=normalize=0[out]", ["-ar", "32000", "-ac", "2"], None),
            (["-ss", "0.01", "-i", a, "-t", "0.02", "-i", b], "concat=n=2:a=1:v=0[out]", [], 9111),
            (["-i", a, "-i", b], "[x][0:a]amix=normalize=0[out];[1:a]atrim=start_sample=97:end_sample=7000,asetpts=PTS-STARTPTS[x]", [], 8631),
        ]:
            opts = [*inputs, "-filter_complex", graph, "-map", "[out]", *extra, "-c:a", "pcm_s16le"]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            reference, result = pcm(ref), pcm(out)
            assert result == reference, (graph, len(result), len(reference))
            if length is not None:
                assert len(result) == length * 2
            if graph == "[0:a][1:a]concat=n=2:v=0:a=1[out]":
                assert result == original_a + original_b
            if "237S" in graph:
                assert result[:474] == original_a[:474]
        # A single stdin branch can be composed without staging the media.
        run(*wd, "-i", a, "-i", "pipe:0", "-filter_complex", "[1:a][0:a]concat=n=2:a=1:v=0",
            "-c:a", "pcm_s16le", out, data=b.read_bytes())
        assert pcm(out) == original_b + original_a
        for graph, error in [
            ("[0:a][1:a]amix=inputs=3[out]", b"unused audio stream"),
            ("[0:a][1:a]amix=duration=bogus[out]", b"duration"),
            ("[2:a][0:a]amix[out]", b"no input"),
            ("[x][1:a]amix[out];[out]volume=1[x]", b"label"),
        ]:
            proc = subprocess.run([*wd, "-i", a, "-i", b, "-filter_complex", graph, "-map", "[out]",
                                   "-c:a", "pcm_s16le", out], capture_output=True, timeout=20)
            assert proc.returncode and error in proc.stderr.lower(), (graph, proc.stderr)
        alias = root / "alias.wav"
        alias.hardlink_to(b)
        proc = subprocess.run([*wd, "-i", a, "-i", b, "-filter_complex", "amix", alias], capture_output=True)
        assert proc.returncode and b"also an input" in proc.stderr and pcm(b) == original_b
    print("Concatenation, weighted mixing, 237-sample placement, stream selection, rate conversion and EOF checks passed.")


if __name__ == "__main__":
    main()
