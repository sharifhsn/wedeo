"""Qualify native Layer III through gapless files, pipes and complete container transfers."""
import argparse
import array
import json
import random
from pathlib import Path
import subprocess
import sys
import tempfile

from check_ac3 import failed_verification, run, sample_array
from check_aac_encode import signal, snr, swapped
from check_alac import source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]

    def read(path):
        return run(*ff, "-i", path, "-f", "f32le", "pipe:1")

    def hashes(path, fmt=None, stream=0):
        flags = ["-ignore_editlist", "1"] if fmt in ("mov", "mp4") else []
        data = run(args.oracle.with_name("ffprobe"), "-v", "error", *flags, "-select_streams", f"a:{stream}",
                   "-show_entries", "packet=data_hash", "-show_data_hash", "sha256", "-of", "json", path)
        return [p["data_hash"] for p in json.loads(data)["packets"]]

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        wav, encoded, decoded, ref, copied = (root / n for n in ("input.wav", "encoded", "decoded.wav", "ref", "copy"))
        for rate, mask, n, options, fmt in [
            (8000, 4, 2713, [], "mp3"), (22050, 3, 7397, ["-b:a", "64k"], "matroska"),
            (44100, 3, 56037, ["-b:a", "128k"], "mp3"), (48000, 3, 24097, ["-q:a", "3"], "mp4"),
            (16000, 4, 9535, ["-reservoir", "0"], "mov"), (48000, 4, 1, [], "mp3"),
            (8000, 4, 577, ["-strict", "-1"], "mp4"), (44100, 3, 9233, [], "mov"),
            (11025, 4, 3737, ["-strict", "-1"], "mp4"),
        ]:
            ch = mask.bit_count()
            source(wav, 16, mask, n, rate)
            run(*wd, "-i", "pipe:0", "-c:a", "libmp3lame", *options, "-f", fmt, encoded,
                data=wav.read_bytes())
            y = sample_array("f", read(encoded))
            run(*wd, "-i", encoded, "-c:a", "pcm_f32le", decoded)
            native = sample_array("f", read(decoded))
            assert len(y) == len(native) == n * ch, (rate, fmt, n, len(y), len(native))
            if n > 1:
                x = sample_array("f", read(wav))
                for k in range(ch):
                    assert snr(x[k::ch], y[k::ch]) > 16, (fmt, rate, k)
                    assert snr(y[k::ch], native[k::ch]) > 88, (fmt, rate, k)
        # A default input seek uses the coded MP3 index, including the
        # Xing/LAME origin. Check real frame selection and both packet clocks.
        source(wav, 16, 4, 144073, 48000)
        for xing in ("0", "1"):
            run(*ff, "-i", wav, "-c:a", "libmp3lame", "-q:a", "3",
                "-write_xing", xing, "-f", "mp3", encoded)
            for ss, length in (("0.025", "0.15"), ("2.91", "0.2")):
                for path, data in ((encoded, None), ("pipe:0", encoded.read_bytes())):
                    outputs = []
                    for tool in (ff, wd):
                        run(*tool, "-ss", ss, "-i", path, "-t", length, "-c:a", "copy",
                            "-f", "mp4", copied, data=data)
                        packets = run(args.oracle.with_name("ffprobe"), "-v", "error",
                                      "-show_entries", "packet=pts,dts,duration,data_hash",
                                      "-show_data_hash", "sha256", "-of", "json", copied)
                        outputs.append((json.loads(packets)["packets"], read(copied)))
                    assert outputs[0] == outputs[1] and outputs[0][1], (xing, ss, path)
        for rate, mask, kbps in ((8000, 4, 16), (22050, 3, 53), (44100, 3, 96), (48000, 3, 157)):
            n, ch = rate * 2 + 37, mask.bit_count()
            source(wav, 16, mask, n, rate)
            opts = ["-i", wav, "-c:a", "libmp3lame", "-abr", "1", "-b:a", f"{kbps}k", "-f", "matroska"]
            fields = ["-show_entries", "packet=pts,dts,duration,size", "-of", "json"]
            clocks = []
            for tool, path in ((wd, encoded), (ff, ref)):
                run(*tool, *opts, path)
                pkts = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", *fields, path))["packets"]
                clocks.append([(p["pts"], p["dts"], p["duration"]) for p in pkts])
                sizes = [int(p["size"]) for p in pkts]
                spf = 576 if rate < 32000 else 1152
                mean = sum(sizes) * 8 * rate / (len(pkts) * spf * 1000)
                assert .85 * kbps <= mean <= 1.15 * kbps, (rate, kbps, mean)
                if kbps in (53, 157):
                    assert len(set(sizes)) > 1
                assert len(read(path)) == n * ch * 4
            assert clocks[0] == clocks[1]
            original, actual = sample_array("f", read(wav)), sample_array("f", read(encoded))
            assert all(snr(original[c::ch], actual[c::ch]) > 18 for c in range(ch))

        # Check the last matching selector against two independent single-track encodes.
        opts = ["-i", wav, "-c:a", "libmp3lame", "-b:a", "101k"]
        run(*wd, *opts, "-abr", "0", "-f", "matroska", encoded)
        run(*wd, *opts, "-abr", "1", "-f", "matroska", ref)
        run(*wd, *opts, "-map", "0:a", "-map", "0:a", "-abr", "on", "-abr:a:0", "off",
            "-f", "matroska", copied)
        assert hashes(copied) == hashes(encoded)
        assert hashes(copied, stream=1) == hashes(ref) != hashes(encoded)
        # Inspect every physical audio header. ffprobe's file position excludes
        # the optional ID3 and Xing headers.
        run(*wd, "-i", wav, "-c:a", "mp3", "-abr", "1", "-b:a", "157k", "-copyright", "1",
            "-original", "0", "-f", "mp3", encoded)
        positions = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                   "packet=pos", "-of", "json", encoded))["packets"]
        data = encoded.read_bytes()
        assert positions and all(data[int(p["pos"]) + 3] & 12 == 8 for p in positions)
        # One audible sample can be followed by a whole padding-only packet.
        # Copy the physical index and the exact edit, including from stdin.
        source(wav, 16, 4, 1, 8000)
        run(*wd, "-i", wav, "-c:a", "mp3", "-strict", "-1", "-f", "mp4", encoded)
        original = hashes(encoded, "mp4")
        assert len(original) == 3
        audible = read(encoded)
        assert len(audible) == 4
        for fmt in ("mp3", "matroska", "mov", "mp4"):
            run(*wd, "-i", "pipe:0", "-c", "copy", "-f", fmt, copied, data=encoded.read_bytes())
            assert hashes(copied, fmt) == original, fmt
            assert read(copied) == audible, fmt
        # A full-scale source can synthesize above unity. Attenuation before
        # integer conversion makes this difference audible inside the S16 range.
        rng = random.Random(418)
        noise = array.array("h", (rng.randrange(-32000, 32001) for _ in range(96037)))
        raw = noise.tobytes() if sys.byteorder == "little" else swapped(noise)
        run(*ff, "-f", "s16le", "-ar", "32000", "-ac", "1", "-i", "pipe:0", "-c:a", "libmp3lame",
            "-b:a", "32k", "-abr", "1", "-f", "matroska", encoded, data=raw)
        reference_pcm = sample_array("f", read(encoded))
        native_pcm = sample_array("f", run(*wd, "-i", encoded, "-f", "f32le", "-"))
        assert len(reference_pcm) == len(native_pcm) == len(noise)
        assert max(map(abs, reference_pcm)) > 1.1
        assert max(abs(a-b) for a,b in zip(reference_pcm, native_pcm)) < 1e-5
        attenuated = [sample_array("h", run(*tool, "-i", encoded, "-af", "volume=0.25", "-f", "s16le", "-"))
                      for tool in (ff, wd)]
        assert all(len(pcm) == len(noise) for pcm in attenuated)
        assert max(abs(a-b) for a,b in zip(*attenuated)) <= 1
        # MPEG-1 mono, 128 kb/s, 44.1 kHz, protected header and 17 zero side-info bytes.
        protected = bytes.fromhex("ff fa 90 c4 00 ec") + bytes(411)
        encoded.write_bytes(protected * 5)
        assert len(run(*ff, "-err_detect", "crccheck+explode", "-i", encoded, "-f", "f32le", "-")) == 5*1152*4
        valid = json.loads(run(args.wedeo, "inspect", "--verify", "--json", encoded))
        assert valid["verified"] and valid["decoded_units"] == 5
        damaged = bytearray(encoded.read_bytes())
        damaged[2*len(protected)+5] ^= 1
        encoded.write_bytes(damaged)
        assert failed_verification(args.wedeo, encoded, "unclean")["health"]["corrupt_packets"] == 1
        strict = ["-err_detect", "crccheck+explode", "-i", encoded, "-f", "f32le", "-"]
        assert subprocess.run([*ff, *strict], capture_output=True, timeout=30).returncode != 0
        # Indexed MP3 data can contain a high-scoring HEVC start-code pattern.
        # A complete MPEG header and its following frame establish the format.
        audio = signal(44137, 44100, 2)
        run(*ff, "-f", "s16le", "-ar", "44100", "-ac", "2", "-i", "pipe:0", "-c:a", "pcm_s16le", wav,
            data=audio.tobytes() if sys.byteorder == "little" else swapped(audio))
        run(*wd, "-i", wav, "-c:a", "libmp3lame", "-b:a", "64k", "-reservoir", "0", "-f", "mp3", encoded)
        proof = json.loads(run(args.wedeo, "inspect", "--verify", "--json", encoded))
        assert proof["tracks"][0]["codec"] == "mp3" and proof["health"]["is_clean"]
        run(*wd, "-i", encoded, "-c:a", "pcm_f32le", decoded)
        assert len(read(decoded)) == 44137 * 2 * 4
        # Test a fractional-byte CBR rate across multiple padding cycles.
        source(wav, 16, 3, 112037, 44100)
        for exe, path in [(wd, encoded), (ff, ref)]:
            run(*exe, "-i", wav, "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", path)
        def clock(path):
            return json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                  "packet=pts,dts,duration,size:packet_side_data=skip_samples,discard_padding",
                                  "-of", "json", path))["packets"]
        assert clock(encoded) == clock(ref)
        # QuickTime's .mp2 and the shared MP4 MPEG-audio descriptor require
        # packet header inspection to negotiate the correct layer and speakers.
        for fmt in ("mov", "mp4"):
            source(wav, 16, 4, 9553, 22050)
            run(*ff, "-i", wav, "-c:a", "mp2", "-f", fmt, ref)
            run(*wd, "-i", ref, "-c:a", "pcm_f32le", decoded)
            x, y = sample_array("f", read(ref)), sample_array("f", read(decoded))
            assert len(x) == len(y) == 9553 and snr(x, y) > 90
        # The source is independently encoded. Its packet and signal hashes
        # must survive the entire round trip, including the second demuxer.
        source(wav, 16, 3, 56037, 44100)
        run(*ff, "-i", wav, "-c:a", "libmp3lame", "-metadata", "title=Window", "-f", "mp3", ref)
        original = read(ref)
        original_packets = hashes(ref)
        for fmt in ("matroska", "mp4", "mov", "mp3"):
            run(*wd, "-i", ref, "-c", "copy", "-f", fmt, encoded)
            run(*wd, "-i", encoded, "-c", "copy", "-metadata", "title=Window", "-f", "mp3", copied)
            assert hashes(encoded) == hashes(copied) == original_packets, fmt
            assert read(encoded) == read(copied) == original, fmt
            report = json.loads(run(args.wedeo, "inspect", "--verify", "--json", copied))
            assert report["health"]["is_clean"]
            assert {"key": "title", "value": "Window"} in report["metadata"]
        # stdout cannot rewrite an Info/Xing frame after EOS. FFmpeg reads
        # the same full coded windows from either unindexed stream.
        for exe, path in [(wd, encoded), (ff, ref)]:
            path.write_bytes(run(*exe, "-i", wav, "-c:a", "libmp3lame", "-f", "mp3", "pipe:1"))
        assert len(read(encoded)) == len(read(ref)) > len(original)
        encoded_pcm = read(encoded)
        run(*wd, "-i", encoded, "-c", "copy", "-f", "mp3", copied)
        assert hashes(encoded) == hashes(copied) and read(copied) == encoded_pcm
        for version in (0, 3, 4):
            run(*wd, "-i", wav, "-c:a", "mp3", "-metadata", "title=Étude", "-id3v2_version", str(version),
                "-write_xing", "0", "-f", "mp3", copied)
            first = copied.read_bytes()[:4]
            if version:
                assert first == b"ID3" + bytes([version])
            else:
                assert first[:3] != b"ID3"
            assert len(read(copied)) == len(encoded_pcm)
            if version:
                meta = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error",
                                      "-show_entries", "format_tags=title", "-of", "json", copied))
                assert meta["format"]["tags"]["title"] == "Étude"
        bad = subprocess.run([*wd, "-i", wav, "-c:a", "mp3", "-q:a", "99", "-f", "mp3", copied],
                             capture_output=True, timeout=30)
        assert bad.returncode and b"quality" in bad.stderr
    print("Layer III CBR/VBR/ABR encoding, stream selection, MPEG header flags, gapless trims, file/pipe copies and decoded PCM passed.")


if __name__ == "__main__":
    main()
