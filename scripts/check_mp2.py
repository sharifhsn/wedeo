"""Compare MPEG Layer II packets, presentation trims and decoded speakers with FFmpeg."""
import argparse
import array
import random
import json
import sys
import subprocess
from pathlib import Path
import tempfile

from check_ac3 import failed_verification, run, sample_array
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
        # Full-scale Layer II synthesis can exceed unity before a gain filter.
        rng = random.Random(348)
        noise = array.array("h", (rng.randrange(-31000, 31001) for _ in range(64017)))
        raw = noise.tobytes() if sys.byteorder == "little" else swapped(noise)
        run(*ff, "-f", "s16le", "-ar", "32000", "-ac", "1", "-i", "pipe:0", "-c:a", "mp2",
            "-b:a", "64k", "-f", "matroska", ref, data=raw)
        reference_pcm = samples(ref)
        native_pcm = sample_array("f", run(*wd, "-i", ref, "-f", "f32le", "-"))
        assert len(native_pcm) == len(reference_pcm) == len(noise) and max(map(abs, reference_pcm)) > 1.1
        assert max(abs(a-b) for a,b in zip(native_pcm, reference_pcm)) < 1e-5
        gained = [sample_array("h", run(*tool, "-i", ref, "-af", "volume=0.25", "-f", "s16le", "-"))
                  for tool in (ff, wd)]
        assert all(len(x) == len(noise) for x in gained) and max(abs(a-b) for a,b in zip(*gained)) <= 1
        # MP4 object type 0x6b covers both Layer II and III. FFmpeg can
        # retain the Layer III tag when it remuxes the actual Layer II frames.
        run(*ff, "-i", src, "-c:a", "mp2", "-f", "mp4", ref)
        run(*ff, "-i", ref, "-c:a", "copy", "-write_crc32", "0", "-f", "matroska", out)
        wire = out.read_bytes().replace(b"A_MPEG/L2", b"A_MPEG/L3", 1)
        assert b"A_MPEG/L3" in wire
        out.write_bytes(wire)
        expected = sample_array("h", run(*ff, "-i", out, "-f", "s16le", "-"))
        actual = sample_array("h", run(*wd, "-i", "pipe:0", "-f", "s16le", "-", data=wire))
        assert any(expected) and len(actual) == len(expected)
        assert max(abs(a-b) for a,b in zip(expected, actual)) <= 1
        report = json.loads(run(args.wedeo, "inspect", "--verify", "--json", out))
        assert report["verified"] and report["decoded_units"] > 0

        # 128 kb/s, 44.1 kHz mono: the 94 allocation bits in B.2b are zero.
        protected = bytes.fromhex("ff fc 80 c4 e2 f3") + bytes(411)
        out.write_bytes(protected * 5)
        assert len(run(*ff, "-err_detect", "crccheck+explode", "-i", out, "-f", "f32le", "-")) == 5*1152*4
        clean = json.loads(run(args.wedeo, "inspect", "--verify", "--json", out))
        assert clean["verified"] and clean["decoded_units"] == 5
        damaged = bytearray(out.read_bytes())
        damaged[2*len(protected)+5] ^= 1
        out.write_bytes(damaged)
        assert failed_verification(args.wedeo, out, "unclean")["health"]["corrupt_packets"] == 1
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
