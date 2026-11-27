"""Compare QuickTime IMA4 packet clocks, compressed data and complete PCM to FFmpeg."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave


def run(*args, data=None):
    command = subprocess.run(args, input=data, capture_output=True, timeout=60)
    if command.returncode:
        raise RuntimeError(f"{args}: {command.stderr.decode(errors='replace')}")
    return command.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd, ff = args.wedeo, args.oracle
    probe = ff.with_name("ffprobe")

    def pcm(path):
        return run(ff, "-v", "error", "-xerror", "-i", path, "-f", "s16le", "-")

    def packets(path):
        return json.loads(run(probe, "-v", "error", "-show_data_hash", "sha256",
                              "-show_entries", "packet=pts,dts,duration,size,pos,data_hash",
                              "-of", "json", path))["packets"]

    def inspect(path):
        return json.loads(run(wd, "inspect", path, "--level", "packet", "--max-packets", "4096", "--json"))

    def compare_packets(path, reference):
        file = path.read_bytes()
        report = inspect(path)
        assert len(report["packets"]) == len(reference)
        for p, r in zip(report["packets"], reference):
            for field in ("pts", "dts", "duration", "size", "pos"):
                assert p[field] == int(r[field]), (path, field, p, r)
            data = file[p["pos"]:p["pos"] + p["size"]]
            assert "SHA256:" + hashlib.sha256(data).hexdigest() == r["data_hash"]

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        n = 0
        for channels in (1, 2):
            for frames, rate in [(1, 8000), (63, 22050), (64, 44100), (65, 48000),
                                 (1025, 48001), (70001, 96000)]:
                wav = d / "input.wav"
                with wave.open(str(wav), "wb") as writer:
                    writer.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
                    writer.writeframes(random.Random(frames + channels).randbytes(frames * channels * 2))
                src, candidate = d / "reference.aifc", d / "candidate.aifc"
                run(ff, "-v", "error", "-y", "-i", wav, "-c:a", "adpcm_ima_qt", src)
                run(wd, "ffmpeg", "-y", "-i", wav, "-c:a", "adpcm_ima_qt", candidate)
                original = packets(src)
                compressed = lambda rows: [(r["pts"], r["dts"], r["duration"], r["data_hash"]) for r in rows]
                assert len(original) == (frames + 63) // 64
                assert candidate.read_bytes() == src.read_bytes(), (channels, frames, "encoded FORM")
                assert pcm(candidate) == pcm(src)
                expected = pcm(src)
                assert len(expected) == len(original) * channels * 64 * 2
                # AIFF stores complete coded groups. MOV can use an edit
                # list to expose exactly the original number of samples.
                ref_mov, own_mov = d / "encode-ref.mov", d / "encode-wd.mov"
                run(ff, "-v", "error", "-y", "-i", wav, "-c:a", "adpcm_ima_qt", ref_mov)
                run(wd, "ffmpeg", "-y", "-i", wav, "-c:a", "adpcm_ima_qt", own_mov)
                movie_pcm = pcm(ref_mov)
                assert len(movie_pcm) == frames * channels * 2
                assert pcm(own_mov) == movie_pcm and compressed(packets(own_mov)) == compressed(packets(ref_mov))
                decoded_mov = d / "native-mov.wav"
                run(wd, "ffmpeg", "-y", "-i", own_mov, "-c:a", "pcm_s16le", decoded_mov)
                assert pcm(decoded_mov) == movie_pcm
                for ext in ("aifc", "caf", "mov"):
                    path = src if ext == "aifc" else d / ("copy." + ext)
                    if path != src:
                        options = ["-movflags", "+faststart"] if ext == "mov" else []
                        run(ff, "-v", "error", "-y", "-i", src, "-c", "copy", *options, path)
                    refs = packets(path)
                    compare_packets(path, refs)
                    report = inspect(path)["tracks"][0]
                    assert (report["codec"], report["sample_rate"], report["channels"]) == ("adpcm_ima_qt", rate, channels)
                    for pipe in (False, True):
                        out = d / "decoded.wav"
                        run(wd, "ffmpeg", "-y", "-i", "pipe:0" if pipe else path,
                            "-c:a", "pcm_s16le", out, data=path.read_bytes() if pipe else None)
                        assert pcm(out) == expected, (ext, pipe, channels, frames)
                    run(wd, "ffmpeg", "-y", "-i", path, "-c", "copy", candidate)
                    assert compressed(packets(candidate)) == compressed(refs)
                    movie = d / "quicktime.mov"
                    run(wd, "ffmpeg", "-y", "-i", path, "-c", "copy", "-f", "mov", movie)
                    assert compressed(packets(movie)) == compressed(refs)
                    assert pcm(movie) == expected and movie.read_bytes()[8:12] == b"qt  ", (path, frames, channels, rate, len(pcm(movie)), len(expected), movie.read_bytes()[8:12])
                    n += 1
        # On a CAF with a packet table the first packet may carry more
        # priming samples than a complete 64-sample block. Decode through EOS.
        caf = d / "copy.caf"
        caf_bytes = caf.read_bytes()
        # Desc is the fixed 32-byte first chunk. Locate DATA by chunk length
        # so text or compressed payload cannot be mistaken for a chunk name.
        i = 52
        while caf_bytes[i:i+4] != b"data":
            i += 12 + struct.unpack_from(">Q", caf_bytes, i + 4)[0]
        count = len(original)
        for first, last, trailing in [(13, 0, False), (77, 7, False), (13, 7, True)]:
            table = b"pakt" + struct.pack(">QqqII", 24, count, count*64-first-last, first, last)
            edited = d / "edited.caf"
            edited.write_bytes(caf_bytes + table if trailing else caf_bytes[:i] + table + caf_bytes[i:])
            compare_packets(edited, packets(edited))
            out = d / "edited.wav"
            run(wd, "ffmpeg", "-y", "-i", edited, "-c:a", "pcm_s16le", out)
            got = pcm(out)
            assert got == pcm(edited) and len(got) == (count*64-first-last)*channels*2
            movie = d / "edited.mov"
            run(wd, "ffmpeg", "-y", "-i", edited, "-c", "copy", movie)
            assert pcm(movie) == got
            run(wd, "ffmpeg", "-y", "-i", movie, "-c:a", "pcm_s16le", out)
            assert pcm(out) == got
        # SSND offsets, odd chunk padding, and text appearing after the
        # sound must not change any decoded sample. A seekable reader also
        # accepts COMM after SSND.
        content = src.read_bytes()
        chunks = []
        offset = 12
        while offset < len(content):
            size = struct.unpack_from(">I", content, offset + 4)[0]
            chunks.append((content[offset:offset+4], content[offset+8:offset+8+size]))
            offset += 8 + size + (size & 1)
        common = dict(chunks)[b"COMM"]
        sound = struct.pack(">II", 5, 0) + b"abcde" + dict(chunks)[b"SSND"][8:]
        def chunk(tag, body):
            return tag + struct.pack(">I", len(body)) + body + bytes(len(body) & 1)
        for reversed_order in (False, True):
            parts = [(b"COMM", common), (b"SSND", sound)]
            if reversed_order:
                parts.reverse()
            body = b"AIFC" + chunk(b"FVER", dict(chunks)[b"FVER"]) + chunk(b"APPL", bytes(8193))
            body += b"".join(chunk(tag, data) for tag, data in parts) + chunk(b"NAME", b"title")
            path = d / "offset.aifc"
            path.write_bytes(chunk(b"FORM", body))
            compare_packets(path, packets(path))
            run(wd, "ffmpeg", "-y", "-i", path, "-c:a", "pcm_s16le", out)
            assert pcm(out) == pcm(src)
            assert any(m["key"] == "title" and m["value"] == "title" for m in inspect(path)["metadata"])
        # AIFF-C can carry narrowed audio or a packetized lossless copy.
        # Exercise every advertised AIFF writer codec against the reference.
        for codec in ["pcm_s8", "pcm_u8", "pcm_s16be", "pcm_s16le", "pcm_s24be",
                      "pcm_s32be", "pcm_f32be", "pcm_f64be", "pcm_alaw", "pcm_mulaw"]:
            ref, output = d / "reference.aiff", d / "wedeo.aiff"
            run(ff, "-v", "error", "-y", "-i", wav, "-c:a", codec, ref)
            run(wd, "ffmpeg", "-y", "-i", wav, "-c:a", codec, output)
            assert pcm(output) == pcm(ref), codec
            assert [p["data_hash"] for p in packets(ref)] == [p["data_hash"] for p in packets(output)], codec
        # The QuickTime audio tag is permitted in MOV. FFmpeg and Wedeo both
        # refuse to label the same stream as an ordinary MP4 presentation.
        for command in ([ff, "-v", "error"], [wd, "ffmpeg"]):
            failed = subprocess.run([*command, "-y", "-i", src, "-c", "copy", d / "invalid.mp4"],
                                    capture_output=True, timeout=60)
            assert failed.returncode != 0, command
        # Index 89 is out of range. Rounding it down to 88 would mask corruption.
        damaged = bytearray(src.read_bytes())
        start = int(original[0]["pos"])
        damaged[start + 1] = (damaged[start + 1] & 128) | 89
        bad = d / "bad.aifc"
        bad.write_bytes(damaged)
        audit = json.loads(run(wd, "inspect", bad, "--verify", "--json"))
        assert not audit["health"]["is_clean"] and audit["health"]["corrupt_packets"] > 0
        print(f"{n} container/rate/channel cases matched packet bytes, sample clocks and decoded PCM; invalid step index refused")


if __name__ == "__main__":
    main()
