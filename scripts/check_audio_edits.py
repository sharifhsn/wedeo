"""Compare exact PCM cut boundaries through the CLI on coarse and precise file clocks."""
import argparse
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
                        run(*wd, *options)
                        assert read(result) == expected, (src.name, sr, start, count, before)
                        if src != mov or not before:
                            run(*ff, *options)
                            assert read(result) == expected
    print("Sample-exact PCM edits passed within decoder blocks, across boundaries and through EOF.")


if __name__ == "__main__":
    main()
