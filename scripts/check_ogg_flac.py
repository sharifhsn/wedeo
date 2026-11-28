"""Verify Ogg FLAC files, pipes, mixed soundtracks, and independent page/frame integrity."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import struct
import subprocess
import tempfile

from check_ac3 import run
from check_alac import source
from check_mov_sequences import edit_movie


def checksum(page):
    crc = 0
    for byte in page:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (0x04c11db7 if crc & 0x80000000 else 0)) & 0xffffffff
    return crc


def page_offsets(data):
    offset = 0
    while offset < len(data):
        assert data[offset:offset+5] == b"OggS\0"
        count = data[offset+26]
        body = offset + 27 + count
        end = body + sum(data[offset+27:body])
        assert end <= len(data)
        yield offset, body, end
        offset = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    probe = [args.oracle.with_name("ffprobe"), "-v", "error"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, movie, copy = (root/name for name in ("source.wav", "stream.oga", "copy.oga"))
        for bits, mask, rate, count in [(16, 4, 16000, 1), (24, 3, 44100, 16037),
                                        (32, 0x3f, 48000, 48037)]:
            source(wav, bits, mask, count, rate)
            pcm = run(*ff, "-i", wav, "-f", "s32le", "-")
            raw = run(*ff, "-i", wav, "-f", f"s{bits}le", "-")
            enc = ["-strict", "experimental", "-bits_per_raw_sample", str(bits)]
            # The .oga default is FLAC. Exercise explicit Ogg on stdout separately.
            run(*wd, "-i", wav, *enc, "-metadata", "title=take one", movie)
            original = movie.read_bytes()
            packet_opts = ["-show_packets", "-show_data_hash", "sha256", "-of", "json"]
            expected_packets = json.loads(run(*probe, *packet_opts, movie))["packets"]
            assert expected_packets
            for pipe in (False, True):
                if pipe:
                    copy.write_bytes(run(*wd, "-i", "pipe:0", "-c:a", "copy", "-f", "ogg",
                                         "pipe:1", data=original))
                else:
                    run(*wd, "-i", movie, "-c:a", "copy", "-f", "oga", copy)
                data = copy.read_bytes()
                pages = list(page_offsets(data))
                assert pages[0] == (0, 28, 79) and data[28:45] == b"\x7fFLAC\1\0\0\1fLaC\0\0\0\x22"
                info = data[45:79]
                samples = int.from_bytes(info[10:18], "big") & ((1 << 36) - 1)
                assert samples == (0 if pipe else count)
                assert info[18:] == (bytes(16) if pipe else hashlib.md5(raw).digest())
                offset, _, _ = pages[-1]
                assert data[offset+5] & 4 and struct.unpack_from("<q", data, offset+6)[0] == count
                actual = json.loads(run(args.wedeo, "ffprobe", *packet_opts, "pipe:0", data=data))["packets"]
                reference = json.loads(run(*probe, *packet_opts, copy))["packets"]
                assert actual == reference
                assert [p["data_hash"] for p in actual] == [p["data_hash"] for p in expected_packets]
                assert run(*ff, "-i", copy, "-f", "s32le", "-") == pcm
                assert run(*wd, "-i", "pipe:0", "-f", "s32le", "-", data=data) == pcm
                report = json.loads(run(args.wedeo, "inspect", "--decoded-proof", "--json", copy))
                track = report["decoded_tracks"][0]
                assert track["audio_sample_frames"] == count and track["pcm_sha256"] == hashlib.sha256(pcm).hexdigest()
                assert track["verified_flac_frame_crcs"] == len(actual) == report["verified_flac_frame_crcs"]
            # Change a footer bit and rebuild only the Ogg CRC. Both CRC layers
            # must be valid for the input to pass native verification.
            data = bytearray(original)
            offset, _, end = list(page_offsets(data))[-1]
            data[end-1] ^= 1
            data[offset+22:offset+26] = bytes(4)
            struct.pack_into("<I", data, offset+22, checksum(data[offset:end]))
            result = subprocess.run([args.wedeo, "inspect", "--verify", "--json", "pipe:0"],
                                    input=data, capture_output=True, timeout=15)
            assert result.returncode and b"crc" in result.stderr.lower(), result.stderr

        # A presentation offset changes granules but leaves complete frames
        # eligible for bit-exact copy. A physical in-frame edit has different semantics.
        master = root / "edited.mp4"
        edit_source = root / "edit-source.wav"
        source(edit_source, 32, 3, 24576, 48000)
        edit_pcm = run(*ff, "-i", edit_source, "-f", "s32le", "-")
        frame_bytes = 2 * 4
        run(*ff, "-i", edit_source, "-c:a", "flac", "-strict", "experimental",
            "-bits_per_raw_sample", "32", "-frame_size", "1024", "-movie_timescale", "48000",
            "-use_editlist", "1", master)
        original = master.read_bytes()
        run(*wd, "-itsoffset", "-31ms", "-i", master, "-c:a", "copy", "-f", "ogg", copy)
        assert run(*ff, "-i", copy, "-f", "s32le", "-") == edit_pcm
        master.write_bytes(edit_movie(original, [(4096, 4096), (4096, 4096)]))
        run(*wd, "-i", master, "-c:a", "copy", "-f", "ogg", copy)
        assert run(*ff, "-i", copy, "-f", "s32le", "-") == edit_pcm[4096*frame_bytes:8192*frame_bytes]*2
        master.write_bytes(edit_movie(original, [(257, 4096)]))
        partial = subprocess.run([*wd, "-i", master, "-c:a", "copy", "-f", "ogg", copy],
                                 capture_output=True, timeout=20)
        assert partial.returncode and b"partial FLAC frame" in partial.stderr
        run(*wd, "-i", master, "-c:a", "flac", "-strict", "experimental",
            "-bits_per_raw_sample", "32", "-f", "ogg", copy)
        assert run(*ff, "-i", copy, "-f", "s32le", "-") == edit_pcm[257*frame_bytes:(257+4096)*frame_bytes]
        # A 32768-sample stereo noise packet spans multiple Ogg pages.
        # A seek into its continuation must recover the preceding complete frame.
        continued = root / "continued.oga"
        raw = random.Random(73).randbytes(4 * (48000 * 6 + 327))
        run(*ff, "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "pipe:0", "-c:a", "flac",
            "-compression_level", "0", "-frame_size", "32768", "-strict", "experimental",
            "-f", "ogg", continued, data=raw)
        wire = continued.read_bytes()
        assert any(wire[pos + 5] & 1 for pos, _, _ in page_offsets(wire))
        cut = ["-ss", "0.73", "-i", continued, "-t", "0.15", "-c", "copy"]
        actual, expected = root / "actual.mp4", root / "expected.mp4"
        run(*wd, *cut, actual)
        run(*ff, *cut, expected)
        fields = ["-show_packets", "-show_entries", "packet=pts,dts,duration,data_hash",
                  "-show_data_hash", "sha256", "-of", "json"]
        assert run(*probe, *fields, actual) == run(*probe, *fields, expected)
        pcm = run(*ff, "-threads", "1", "-i", expected, "-f", "s16le", "-")
        assert pcm and run(*wd, "-i", actual, "-f", "s16le", "-") == pcm
        # Mark an output stream after mapping, including an override and deletion.
        run(*wd, "-i", movie, "-c", "copy", "-metadata:s:a", "language=deu",
            "-metadata:s:0", "language=fra", "-metadata:s:a:0", "title=", copy)
        labelled = json.loads(run(*probe, "-show_streams", "-of", "json", copy))["streams"][0]["tags"]
        assert labelled.get("language") == "fra" and "title" not in labelled, labelled
        # Distinct serials have their own clocks, languages and terminal pages.
        short = root / "short.wav"
        source(short, 16, 4, 8041, 16000)
        mix = root / "two.mka"
        run(*ff, "-i", wav, "-i", short, "-map", "0:a", "-map", "1:a", "-c:a:0", "flac",
            "-c:a:1", "libopus", "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=fra", "-f", "matroska", mix)
        run(*wd, "-i", mix, "-map", "0:a:1", "-map", "0:a:0", "-c", "copy", "-f", "ogg", copy)
        tracks = json.loads(run(*probe, "-show_streams", "-of", "json", copy))["streams"]
        assert [(t["codec_name"], t["tags"]["language"]) for t in tracks] == [("opus", "fra"), ("flac", "eng")]
        for i in (0, 1):
            assert run(*ff, "-i", copy, "-map", f"0:a:{i}", "-f", "s32le", "-") == run(
                *ff, "-i", mix, "-map", f"0:a:{1-i}", "-f", "s32le", "-")
    print("Ogg FLAC sample precision, packet hashes, CRCs, metadata, EOS, pipes and mixed tracks passed.")


if __name__ == "__main__":
    main()
