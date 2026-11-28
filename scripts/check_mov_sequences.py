"""Compare ordered MOV audio edits, physical packet copy and full FLAC verification."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave


def run(command, *options, data=None):
    result = subprocess.run([*command, *options], input=data, capture_output=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f"{options}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def edit_movie(data, edits, *, faststart=False):
    """Replace the generated single-track version-zero elst and relocate its chunk offsets."""
    duration = sum(length for _, length in edits)
    delta = 12 * (len(edits) - 1) if faststart else 0

    def boxes(data):
        out = bytearray()
        offset = 0
        while offset < len(data):
            size, kind = struct.unpack_from(">I4s", data, offset)
            assert 8 <= size <= len(data) - offset
            body = bytearray(data[offset + 8:offset + size])
            if kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"):
                body = boxes(body)
            elif kind == b"elst":
                assert struct.unpack_from(">II", body) == (0, 1)
                body = struct.pack(">II", 0, len(edits)) + b"".join(
                    struct.pack(">IiI", length, start, 65536) for start, length in edits)
            elif kind in (b"tkhd", b"mvhd"):
                assert body[0] == 0
                struct.pack_into(">I", body, 20 if kind == b"tkhd" else 16, duration)
            elif kind in (b"stco", b"co64") and delta:
                fmt = ">I" if kind == b"stco" else ">Q"
                for i in range(8, len(body), struct.calcsize(fmt)):
                    struct.pack_into(fmt, body, i, struct.unpack_from(fmt, body, i)[0] + delta)
            out += struct.pack(">I4s", len(body) + 8, kind) + body
            offset += size
        return out

    return boxes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd = [args.wedeo.resolve()]
    ff = [args.oracle.resolve(), "-v", "error"]
    probe = [args.oracle.resolve().with_name("ffprobe"), "-v", "error"]
    pcm = random.Random(632).randbytes(24576 * 2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, movie, copy = (root / n for n in ("source.wav", "edits.mp4", "copy.mp4"))
        with wave.open(str(wav), "wb") as output:
            output.setparams((1, 2, 48000, 0, "NONE", ""))
            output.writeframes(pcm)
        for codec in ("pcm_s16le", "alac", "flac", "aac"):
            for fast in (False, True):
                run(ff, "-y", "-i", wav, "-c:a", codec, "-strict", "experimental",
                    "-movie_timescale", "48000", "-use_editlist", "1",
                    *(["-movflags", "+faststart"] if fast else []), movie)
                master = movie.read_bytes()
                opts = ["-show_packets", "-show_data_hash", "sha256", "-of", "json"]
                stored = json.loads(run(probe, "-ignore_editlist", "1", *opts, movie))["packets"]
                if fast and codec in ("flac", "alac"):
                    # The repeated edit begins inside a coded frame. A seek
                    # must use the corrected index and present the first kept
                    # sample at its trimmed PTS on both file and pipe inputs.
                    repeated = edit_movie(master, [(1024, 8192)] * 2, faststart=True)
                    movie.write_bytes(repeated)
                    for start in ("0.025", "0.12", "0.207"):
                        options = ["-ss", start, "-i"]
                        end = ["-t", "0.15", "-f", "s16le", "-"]
                        gold = run([*ff, "-threads:a", "1"], *options, movie, *end)
                        assert gold
                        for path in (movie, "pipe:0"):
                            assert run([*wd, "ffmpeg"], *options, path, *end,
                                       data=repeated if path == "pipe:0" else None) == gold
                for edits in ([(4096, 4096), (16384, 4096)], [(4096, 4096)] * 2,
                              [(16384, 4096), (-1, 511), (4096, 4096)],
                              [(4013, 3001), (16385, 4800)], [(4096, 4096), (-1, 512)]):
                    file = edit_movie(master, edits, faststart=fast)
                    movie.write_bytes(file)
                    reference = json.loads(run(probe, *opts, movie))["packets"]
                    actual = json.loads(run([*wd, "ffprobe"], *opts, movie))["packets"]
                    assert actual == reference, (codec, fast, edits, "packets")
                    def decode(command, source, data=None):
                        return run(command, "-i", source, "-f", "s16le", "pipe:1", data=data)
                    expected = decode([*ff, "-threads:a", "1"], movie)
                    output = decode([*wd, "ffmpeg"], movie)
                    assert decode([*wd, "ffmpeg"], "pipe:0", file) == output
                    if codec == "aac":
                        assert len(output) == len(expected)
                        samples = zip(struct.iter_unpack("<h", output), struct.iter_unpack("<h", expected))
                        assert max(abs(x[0] - y[0]) for x, y in samples) <= 2
                    else:
                        assert output == expected, (codec, fast, edits, "decoded")
                        if all(start % 4096 == 0 for start, _ in edits if start >= 0):
                            assert output == b"".join(pcm[start*2:(start+length)*2]
                                                      for start, length in edits if start >= 0)
                    run([*wd, "ffmpeg"], "-y", "-i", movie, "-c:a", "copy", copy)
                    assert decode([*ff, "-threads:a", "1"], copy) == expected, (codec, "remux")
                    physical = json.loads(run(probe, "-ignore_editlist", "1", *opts, copy))["packets"]
                    assert [p["data_hash"] for p in physical] == [p["data_hash"] for p in stored]
                    if codec == "alac" and edits[0] == edits[1] and fast:
                        # A requested origin shift copies the projected edit sequence.
                        # Compare packet order and decoded samples after reopening.
                        shifted = []
                        for tool in (ff, [*wd, "ffmpeg"]):
                            run(tool, "-y", "-itsoffset", "-0.217", "-i", "pipe:0",
                                "-c:a", "copy", "-avoid_negative_ts", "make_zero", copy, data=file)
                            fields = "packet=pts,dts,duration,flags,data_hash:packet_side_data"
                            shifted.append((json.loads(run(probe, *opts, "-show_entries", fields, copy))["packets"],
                                            decode([*ff, "-threads:a", "1"], copy)))
                        assert shifted[0] == shifted[1] and shifted[0][1]
                        # Both branches consume the same pipe. One needs stored
                        # packets and edits, the other needs presented samples.
                        for mapping in (["-map", "0:a", "-map", "0:a"],
                                        ["-filter_complex", "[0:a]anull[out]", "-map", "0:a", "-map", "[out]"]):
                            run([*wd, "ffmpeg"], "-y", "-i", "pipe:0", *mapping,
                                "-c:a:0", "copy", "-c:a:1", "alac", copy, data=file)
                            for ordinal in (0, 1):
                                reopened = run([*ff, "-threads:a", "1"], "-i", copy,
                                               "-map", f"0:a:{ordinal}", "-f", "s16le", "pipe:1")
                                assert reopened == expected, ("mixed copy/decode", mapping, ordinal)
                    if codec == "flac":
                        proof = json.loads(run(wd, "inspect", "--decoded-proof", "--json", "pipe:0", data=file))
                        track = proof["decoded_tracks"][0]
                        wide = run([*ff, "-threads:a", "1"], "-i", movie, "-f", "s32le", "pipe:1")
                        assert track["pcm_sha256"] == hashlib.sha256(wide).hexdigest()
                        assert track["audio_sample_frames"] == len(expected) // 2
                        assert track["verified_flac_frame_crcs"] == len(stored)
                        if edits[0] == edits[1]:
                            last = stored[-1]
                            file[int(last["pos"]) + int(last["size"]) - 1] ^= 1
                            rejected = subprocess.run([*wd, "inspect", "--decoded-proof", "pipe:0"],
                                                      input=file, capture_output=True, timeout=20)
                            assert rejected.returncode and b"crc" in rejected.stderr.lower()
    print("Ordered, repeated, reversed, partial and gapped edits passed through file/pipe decode, packet reporting and MP4 copy.")


if __name__ == "__main__":
    main()
