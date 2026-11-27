"""Compare actual samples from file-fed concat and amix graphs with the independent FFmpeg oracle."""
import argparse
import json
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

    def pcm(path, stream="0:a:0"):
        return run(*ff, "-i", path, "-map", stream, "-f", "s16le", "pipe:1")

    def tracks(path):
        probe = run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                    "stream=codec_name,sample_rate,channels,start_pts,time_base", "-of", "json", path)
        return json.loads(probe)["streams"]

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
        for op in ["amerge=inputs=2", "acrossfade=ns=217:c1=qsin:c2=hsin", "acrossfade=ns=20000:o=0"]:
            opts = ["-i", a, "-i", b, "-filter_complex", f"[0:a][1:a]{op}[out]", "-map", "[out]", "-c:a", "pcm_s16le"]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            assert pcm(out) == pcm(ref), op
        for curve in ["qsin2", "esin", "exp", "losi", "desi", "nofade"]:
            opts = ["-i", b, "-af", f"afade=t=out:ss=93:ns=2711:c={curve}:silence=0.1:unity=0.83",
                    "-c:a", "pcm_s16le"]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            assert pcm(out) == pcm(ref), curve
        # Emit one mixed soundtrack alongside the original AVC and AAC. Check
        # all original packet identities and clocks in each destination.
        film = Path(__file__).resolve().parents[1]/"web/samples/h264_aac_320x240.mp4"
        def packet_info(path, stream):
            return json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-select_streams", stream,
                                  "-show_data_hash", "sha256", "-show_entries", "packet=pts,dts,duration,data_hash",
                                  "-of", "json", path))["packets"]
        for fmt in ("mp4", "matroska"):
            opts = ["-i", film, "-i", a, "-i", b, "-filter_complex",
                    "[2:a]adelay=237S[b];[1:a][b]amix=normalize=0[out]",
                    "-map", "0:v", "-map", "0:a", "-map", "[out]", "-c", "copy", "-c:a:1", "flac", "-f", fmt]
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            for selector in ("v:0","a:0"):
                packets = packet_info(out,selector)
                assert packets == packet_info(ref,selector), (fmt,selector)
                assert [p["data_hash"] for p in packets] == [p["data_hash"] for p in packet_info(film,selector)]
            assert pcm(out,"0:a:1") == pcm(ref,"0:a:1")
            assert json.loads(run(args.wedeo, "inspect","--verify","--json",out))["health"]["is_clean"]
        # Reversed maps from two physical inputs must also really transcode.
        dest = root/"lossless.mkv"
        opts = ["-i", a, "-i", b, "-map", "1:a", "-map", "0:a", "-c:a", "flac"]
        run(*wd, *opts, dest)
        codecs=json.loads(run(args.oracle.with_name("ffprobe"),"-v","error","-show_entries","stream=codec_name","-of","json",dest))["streams"]
        assert [s["codec_name"] for s in codecs] == ["flac","flac"]
        assert pcm(dest,"0:a:0")==original_b and pcm(dest,"0:a:1")==original_a
        # Map independent graph outputs before, between, and after physical audio.
        # Verify stream options follow the output ordinal and each decoder drains to EOS.
        graph = "[0:a]volume=0.5[clean];[0:a][1:a]amix=normalize=0[combined]"
        for desc, maps, encoders, expected in [
            (graph, ["[clean]", "[combined]"], [], [8631, 8631]),
            (graph, ["[combined]", "1:a", "[clean]"],
             ["-c:a:1", "pcm_s16le", "-filter:a:1", "volume=0.25", "-ar:a:2", "16000"], [8631, 7211, 2877]),
            ("[0:a]volume=0.5;[1:a]volume=0.25", [], [], [8631, 7211]),
            ("[0:a]volume=0.5;[1:a]volume=0.25[quiet]", ["[quiet]", "0:a"], [], [8631, 7211, 8631]),
        ]:
            opts = ["-i", a, "-i", b, "-filter_complex", desc]
            for selector in maps:
                opts.extend(["-map", selector])
            opts.extend(["-c:a", "flac", *encoders, "-f", "matroska"])
            run(*ff, *opts, ref)
            run(*wd, *opts, out)
            reference_tracks = tracks(ref)
            assert tracks(out) == reference_tracks and len(reference_tracks) == len(expected), (desc, maps)
            for ordinal, count in enumerate(expected):
                decoded = pcm(out, f"0:a:{ordinal}")
                assert len(decoded) == count * 2 and decoded == pcm(ref, f"0:a:{ordinal}"), (desc, maps, ordinal)
        for maps in (["[clean]"], ["[combined]", "[combined]"], ["[missing]"]):
            result = subprocess.run([*wd, "-i", a, "-i", b, "-filter_complex", graph,
                                     *(part for label in maps for part in ("-map", label)),
                                     "-c:a", "flac", dest], capture_output=True, timeout=20)
            assert result.returncode and b"output" in result.stderr, (maps, result.stderr)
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
    print("Audio joins, fades, sample placement, ordered filtered and physical tracks, AVC/AAC packet clocks, and EOF checks passed.")


if __name__ == "__main__":
    main()
