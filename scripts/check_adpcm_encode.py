"""Compare WAV ADPCM block coding, trellis choices and presentation boundaries with FFmpeg."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from check_ac3 import run
from check_alac import source


def wav_chunks(data):
    chunks = {}
    pos = 12
    while pos + 8 <= len(data):
        tag, size = struct.unpack_from("<4sI", data, pos)
        chunks[tag] = data[pos+8:pos+8+size]
        pos += 8 + size + size % 2
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]

    def pcm(path):
        return run(*ff, "-i", path, "-f", "s32le", "-")

    def packets(path):
        return json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_data_hash", "sha256",
                              "-show_entries", "packet=pts,dts,duration,data_hash:packet_side_data=skip_samples,discard_padding",
                              "-of", "json", path))["packets"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, ref, own, decoded = [root / name for name in ("source.wav", "ref", "own", "read.wav")]
        for codec in ("adpcm_ms", "adpcm_ima_wav"):
            for channels in (1, 2):
                for block_size, n, depth in [(32, 1, 0), (32, 177, 16), (128, 1975, 1),
                                             (1024, 8193, 3), (8192, 16869, 0)]:
                    source(wav, 16, [4, 3][channels-1], n)
                    opts = ["-i", wav, "-c:a", codec, "-block_size", str(block_size), "-trellis", str(depth)]
                    for fmt in ("wav", "caf", "matroska"):
                        run(*wd, *opts, "-f", fmt, own)
                        run(*ff, *opts, "-f", fmt, ref)
                        if fmt == "wav":
                            a, b = (wav_chunks(p.read_bytes()) for p in (ref, own))
                            assert all(a[t] == b[t] for t in (b"fmt ", b"fact", b"data"))
                            assert int.from_bytes(b[b"fact"], "little") == n
                        assert packets(own) == packets(ref), (codec, channels, block_size, depth, fmt)
                        expected = pcm(ref)
                        assert pcm(own) == expected
                        run(*wd, "-i", "-", "-c:a", "pcm_s32le", decoded, data=own.read_bytes())
                        assert pcm(decoded) == expected, (codec, fmt, "stdin")
                        if depth == 3:
                            proof = json.loads(run(args.wedeo, "inspect", ref, "--decoded-proof",
                                                   "--max-packets", "1", "--json"))
                            track, = proof["decoded_tracks"]
                            assert proof["health"]["is_clean"]
                            assert track["pcm_sha256"] == hashlib.sha256(expected).hexdigest()
                            assert track["audio_sample_frames"] == len(expected)//(4*channels)

                source(wav, 16, [4, 3][channels-1], 7713)
                # The ordinary MOV index is in PCM ticks even though its data
                # is compressed. Exercise the reference writer's own file too.
                opts = ["-i", wav, "-c:a", codec, "-f", "mov"]
                run(*ff, *opts, ref)
                run(*wd, *opts, own)
                assert packets(ref) == packets(own)
                expected = pcm(ref)
                for path in (own, ref):
                    run(*wd, "-i", path, "-c:a", "pcm_s32le", decoded)
                    assert pcm(decoded) == expected
                # Above the 16.16 rate limit use the complete WAV decode as
                # independent ground truth for the physical MOV blocks.
                source(wav, 16, [4, 3][channels-1], 18037, 96000)
                ref_wav = root / "reference.wav"
                run(*ff, "-i", wav, "-c:a", codec, "-f", "wav", ref_wav)
                expected = pcm(ref_wav)
                run(*wd, *opts, own)
                assert pcm(own) == expected
                run(*ff, *opts, ref)
                for path in (ref, own):
                    run(*wd, "-i", path, "-c:a", "pcm_s32le", decoded)
                    assert pcm(decoded) == expected, (codec, channels, "96 kHz MOV")

        # Match normal input negotiation, including conversion from a wide
        # signal. An explicitly unsupported output channel count must fail.
        source(wav, 24, 0x3f, 8097, 48000)
        for codec in ("adpcm_ms", "adpcm_ima_wav"):
            opts = ["-i", wav, "-ar", "22050", "-c:a", codec, "-f", "wav"]
            run(*ff, *opts, ref)
            run(*wd, *opts, own)
            assert pcm(own) == pcm(ref) and packets(own) == packets(ref)
            p = subprocess.run([*wd, "-i", wav, "-ac", "6", "-c:a", codec, "-f", "wav", own],
                               capture_output=True, timeout=30)
            assert p.returncode and b"mono or stereo" in p.stderr
        for flag, bad in [("-block_size", "1000"), ("-block_size", "16"), ("-trellis", "17")]:
            p = subprocess.run([*wd, "-i", wav, "-c:a", "adpcm_ms", flag, bad, "-f", "wav", own],
                               capture_output=True, timeout=30)
            assert p.returncode and flag[1:].encode() in p.stderr
    print("WAV fmt/fact/payload, CAF and Matroska trim, QuickTime index, trellis, "
          "full decoded samples, stdin and option rejection passed.")


if __name__ == "__main__":
    main()
