"""Compare MPEG Layer II packets, presentation trims and decoded speakers with FFmpeg."""
import argparse
import json
import sys
import subprocess
from pathlib import Path
import tempfile

from check_ac3 import run, sample_array
from check_aac_encode import signal, snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd, ff = [args.wedeo, "ffmpeg", "-y"], [args.oracle, "-v", "error", "-xerror", "-y"]

    def samples(path):
        return sample_array("f", run(*ff, "-i", path, "-f", "f32le", "pipe:1"))

    def packets(path):
        result = run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                     "packet=pts,dts,size,duration:packet_side_data=skip_samples,discard_padding",
                     "-of", "json", path)
        return json.loads(result)["packets"]

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        src, ref, out, pcm = (root / n for n in ("src.wav", "ref", "own", "decoded.wav"))
        for rate, ch, kbps in [(16000, 2, 32), (22050, 1, 64), (24000, 2, 80),
                               (32000, 1, 384), (44100, 2, 192), (48000, 1, 0)]:
            # The final coded frame has room to drain the analysis filter.
            count = 1152 * 8 + 337
            x = signal(count, rate, ch)
            data = x[:]
            if sys.byteorder != "little":
                data.byteswap()
            run(*ff, "-f", "s16le", "-ar", str(rate), "-ac", str(ch), "-i", "pipe:0",
                "-c:a", "pcm_s16le", src, data=data.tobytes())
            for fmt in ("mp2", "matroska"):
                options = ["-c:a", "mp2", *(["-b:a", f"{kbps}k"] if kbps else []), "-f", fmt]
                run(*ff, "-i", src, *options, ref)
                if fmt == "mp2":
                    out.write_bytes(run(*wd, "-i", "pipe:0", *options, "pipe:1", data=src.read_bytes()))
                else:
                    run(*wd, "-i", src, *options, out)
                assert packets(ref) == packets(out), (fmt, rate, ch, kbps)
                decoded, reference = samples(out), samples(ref)
                run(*wd, "-i", "pipe:0", "-c:a", "pcm_f32le", pcm, data=out.read_bytes())
                native = samples(pcm)
                expected = ((count + 1151) // 1152 * 1152) if fmt == "mp2" else count
                assert len(decoded) == len(reference) == len(native) == expected * ch
                start = 481 if fmt == "mp2" else 0
                for i in range(ch):
                    master = [v / 32768 for v in x[i::ch]]
                    a = decoded[start*ch+i::ch][:count]
                    b = reference[start*ch+i::ch][:count]
                    quality = snr(master, a)
                    assert quality > 12 and abs(quality - snr(master, b)) < 0.5, (fmt, rate, quality)
                    assert snr(decoded[i::ch], native[i::ch]) > 95, (fmt, rate, i)
                if fmt == "mp2":
                    restored = run(*wd, "-i", "pipe:0", "-c", "copy", "-f", "mp2", "pipe:1",
                                   data=ref.read_bytes())
                    assert restored == ref.read_bytes()
        # A tagged reference stream keeps its metadata and all following audio.
        tag_value = b"\x03Layer II test"
        title = b"TIT2" + len(tag_value).to_bytes(4, "big") + bytes(2) + tag_value
        encoded = run(*wd, "-i", src, "-c:a", "mp2", "-f", "mp2", "pipe:1")
        out.write_bytes(b"ID3\x03\x00\x00" + bytes([0, 0, 0, len(title)]) + title + encoded)
        report = json.loads(run(args.wedeo, "inspect", "--verify", "--json", out))
        assert {"key": "title", "value": "Layer II test"} in report["metadata"] and report["health"]["is_clean"]
        out.write_bytes(encoded[:-1])
        truncated = subprocess.run([args.wedeo, "inspect", "--verify", "--json", out], capture_output=True)
        assert truncated.returncode and b"mp2" in truncated.stderr
    print("Layer II packet geometry, presentation trims, full PCM, six rates, stream copy and pipes passed.")


if __name__ == "__main__":
    main()
