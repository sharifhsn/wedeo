"""Compare exact PCM cut boundaries through the CLI on coarse and precise file clocks."""
import argparse
import subprocess
from pathlib import Path
import sys
import tempfile

from check_ac3 import run
from check_aac_encode import signal, swapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]

    def read(path):
        return run(*ff, "-i", path, "-f", "s16le", "pipe:1")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, flac, mov, result = (root / name for name in ("src.wav", "src.flac", "src.mkv", "cut.wav"))
        for sr in (22050, 48000):
            n = sr + 79
            master = signal(n, sr, 2)
            data = master.tobytes() if sys.byteorder == "little" else swapped(master)
            run(*ff, "-f", "s16le", "-ac", "2", "-ar", str(sr), "-i", "pipe:0", "-c:a", "pcm_s16le", wav, data=data)
            run(*ff, "-i", wav, "-c:a", "flac", flac)
            run(*ff, "-i", flac, "-c", "copy", mov)
            for src in (wav, flac, mov):
                for start, count in ((1, 1), (4095, 3), (4608, 1023), (sr-1, 17), (n, 11)):
                    seek = ["-ss", f"{start/sr:.9f}"]
                    length = ["-t", f"{count/sr:.9f}", "-c:a", "pcm_s16le", result]
                    expected = data[start*4:(start+count)*4]
                    for before in (True, False):
                        options = [*(seek if before else []), "-i", src, *([] if before else seek), *length]
                        # The native range is sample-exact even when a MOV/MKV
                        # input-side FFmpeg seek starts on a coarse packet clock.
                        run(args.wedeo, "transcode", "-y", "-i", src, "-o", result, "--audio", "pcm_s16le",
                            "--from", seek[1], "--duration", length[1])
                        assert read(result) == expected, (src.name, sr, start, count, "native")
                        run(*ff, *options)
                        reference = read(result)
                        if src != mov or not before:
                            assert reference == expected
                        run(*wd, *options)
                        assert read(result) == reference, (src.name, sr, start, count, before)
        # Exercise complete chains through both CLIs and compare the actual
        # PCM payload, including generated silence and the final partial block.
        for src in (wav, flac):
            for graph, before, after in [
                ("volume=0", [], []),
                ("volume=-6dB", [], []),
                ("volume=0.52:precision=fixed", [], []),
                ("volume=1.25:precision=double", [], []),
                ("atrim=start_sample=127:end_sample=3001", [], []),
                ("atrim=start_sample=600:start=0.001:end_sample=1200:end=0.05", [], []),
                ("atrim=start=0.031:duration=0.073,asetpts=PTS-STARTPTS", [], ["-t", "0.029"]),
                ("afade=t=in:st=0.013:d=0.14", ["-ss", "0.017"], []),
                ("afade=t=out:ss=137:ns=1973", [], []),
                ("volume=0.3,afade=t=in:d=0.19", [], []),
                ("adelay=25|50", [], []),
                ("adelay=31S:all=1,atrim=start_sample=23:end_sample=3000", [], []),
                ("apad=pad_len=77:packet_size=7", [], []),
                ("apad=whole_len=50000", ["-t", "0.06"], []),
                ("apad", [], ["-t", "1.1"]),
                ("anull", [], ["-ar", "16000", "-t", "0.107"]),
            ]:
                options = [*before, "-i", src, "-af", graph, *after, "-c:a", "pcm_s16le", result]
                run(*ff, *options)
                reference = read(result)
                run(*wd, *options)
                assert read(result) == reference, (src.name, graph)
        # The fixed-volume S32 x86 kernel and floating-point format
        # negotiation are visible at half-integer boundaries.
        for input_fmt in ("pcm_s32le", "pcm_f32le"):
            wide = root / "wide.wav"
            run(*ff, "-i", wav, "-c:a", input_fmt, wide)
            for gain in ("1.77", "-0.62"):
                for encoding in ("pcm_s16le", "pcm_s32le"):
                    options = ["-i", wide, "-af", f"volume={gain}:precision=fixed", "-c:a", encoding, result]
                    samples = lambda: run(*ff, "-i", result, "-f", "s32le", "pipe:1")
                    run(*ff, *options)
                    reference = samples()
                    run(*wd, *options)
                    assert samples() == reference, (input_fmt, gain, encoding)
        # A short output interval must also bound the generator's EOS drain.
        run(*wd, "-i", wav, "-af", "apad=pad_len=100000000000", "-t", "0.001", "-c:a", "pcm_s16le", result)
        assert read(result) == data[:48*4]
        for options, reason in [(["-af", "unimplemented_audio_filter", "-c:a", "pcm_s16le"], b"unsupported filter"),
                                (["-af", "volume=0", "-c:a", "copy"], b"requires decoding")]:
            rejected = subprocess.run([*wd, "-i", wav, *options, result], capture_output=True, timeout=15)
            assert rejected.returncode and reason in rejected.stderr, rejected.stderr
    print("Sample-exact PCM cuts, gain, fades, trim, delay, padding, timestamp reset, EOS and error controls passed.")


if __name__ == "__main__":
    main()
