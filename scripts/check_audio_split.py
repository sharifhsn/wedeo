"""Compare every decoded soundtrack after a shared audio filter, including non-seekable input."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
import wave
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    args = parser.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]

    def run(*cmd, data=None):
        p = subprocess.run(cmd, input=data, capture_output=True, timeout=20)
        if p.returncode:
            raise RuntimeError(f"{cmd}: {p.stderr.decode()}")
        return p.stdout

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a, b = root / "a.wav", root / "b.wav"
        for path, count, seed in [(a, 8631, 919), (b, 7211, 4321)]:
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 48000, 0, "NONE", ""))
                wav.writeframes(b"".join(struct.pack("<h", (i * seed) % 25003 - 12500) for i in range(count)))
        cases = [
            ("processed", "[0:a]volume=-6dB,asplit=2[dry][base];[base][1:a]amix=normalize=0[mix]", ["dry", "mix"], []),
            ("reversed", "[0:a]volume=-6dB,asplit[dry][base];[base][1:a]amix=normalize=0[mix]", ["mix", "dry"], []),
            ("different outputs", "[0:a]asplit=outputs=3[x][y][z];[x]atrim=end_sample=73[a];[y]adelay=111S[b]", ["a","b","z"], ["-ar:a:0","16000","-ac:a:2","2"]),
            ("rejoin", "[0:a]asplit[a][b];[a][b]concat=n=2:v=0:a=1[out]", ["out"], []),
            ("nested", "[0:a]asplit[a][b];[b]asplit[c][d];[d][a]amerge[e]", ["c","e"], []),
            ("adjacent", "[0:a]asplit[q],volume=0.25[r]", ["r","q"], []),
            ("unnamed", "[0:a]asplit=3,volume=0.5", [], []),
            ("connected", "[0:a]asplit,amix=normalize=0[out]", ["out"], []),
            ("float first", "[0:a][1:a]amix=normalize=0,asplit[a][b]", ["a","b"], ["-c:a:0","pcm_f64le","-ar:a:0","24000"]),
            ("float second", "[0:a][1:a]amix=normalize=0,asplit[a][b]", ["a","b"], ["-c:a:1","pcm_f64le","-ar:a:1","24000"]),
            ("two float sinks", "[0:a][1:a]amix=normalize=0,asplit[a][b]", ["a","b"], ["-c:a","pcm_f32le","-ar:a:1","24000"]),
            ("float pad order", "[0:a][1:a]amix=normalize=0,asplit[a][b]", ["b","a"], ["-c:a:0","pcm_f64le","-ar:a:0","32000","-c:a:1","pcm_f32le","-ar:a:1","24000"]),
            ("shared gain rate", "[0:a]volume=0.173,asplit[a][b]", ["a","b"], ["-c:a","pcm_f32le","-ar:a:1","24000"]),
            ("gain layout", "[0:a]volume=0.173,asplit[a][b]", ["b","a"], ["-c:a","pcm_f32le","-ac:a:1","2","-ar:a:1","32000"]),
            ("trimmed gain", "[0:a]atrim=start_sample=125:end_sample=5703,volume=0.173,asplit[a][b]", ["a","b"], ["-c:a","pcm_f32le","-ar:a:1","24000"]),
            ("forward", "[left][right]acrossfade=ns=41[out];[0:a]asplit[left][right]", ["out"], []),
            ("same stdin twice", "[0:a]volume=0.5[dry];[0:a][1:a]amix=normalize=0[mix]", ["dry","mix"], []),
            ("repeat stdin in join", "[0:a][0:a]amerge[out]", ["out"], []),
            ("one", "[0:a]asplit=1[out]", ["out"], []),
        ]

        def tracks(path):
            streams = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                     "stream=codec_name,sample_rate,channels,start_time", "-of", "json", path))["streams"]
            for i, stream in enumerate(streams):
                pcm = run(*ff, "-i", path, "-map", f"0:a:{i}", "-f", "f64le", "pipe:1")
                stream.update(samples=len(pcm) // (8 * stream["channels"]), sha256=hashlib.sha256(pcm).hexdigest())
            return streams

        for name, graph, labels, opts in cases:
            dest = root / "audio.mkv"
            argv = ["-i", "pipe:0", "-i", b, "-filter_complex", graph,
                    *(token for label in labels for token in ("-map", f"[{label}]")),
                    "-c:a", "pcm_s32le", *opts, dest]
            run(*ff, *argv, data=a.read_bytes())
            reference = tracks(dest)
            run(*wd, *argv, data=a.read_bytes())
            actual = tracks(dest)
            assert actual == reference, (name, actual, reference)
            print(json.dumps({"case":name, "tracks":actual}))
        for graph, labels in [
            ("[0:a]asplit=0[x]", ["x"]),
            ("[0:a]asplit[a][b][c]", ["a","b","c"]),
            ("[0:a]asplit[a][b]", ["a","a"]),
            ("[0:a]asplit[a][b]", ["a"]),
            ("[y]asplit[x][z];[x]volume=1[y]", ["z"]),
        ]:
            dest = root / "never.mkv"
            cmd = ["-i", a, "-filter_complex", graph,
                   *(token for label in labels for token in ("-map", f"[{label}]")), "-c:a","flac", dest]
            for exe in (wd, ff):
                result = subprocess.run([*exe, *cmd], capture_output=True, timeout=20)
                assert result.returncode, (exe, graph, result.stderr)
                if exe == wd:
                    assert not dest.exists()
                dest.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
