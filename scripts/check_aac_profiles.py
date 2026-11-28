"""Qualify AAC prediction, SBR, parametric stereo, and low delay at the CLI boundary."""
import argparse
import json
import math
import subprocess
from pathlib import Path
import tempfile

from check_ac3 import run, sample_array
from check_alac import source


def reject_crc(binary, wire, offsets):
    for index in offsets:
        damaged = bytearray(wire)
        damaged[index] ^= 1
        result = subprocess.run([binary, "inspect", "--verify", "--decoded-proof", "--json", "pipe:0"],
                                input=damaged, capture_output=True, timeout=10)
        assert result.returncode and b"CRC mismatch" in result.stderr, (index, result.stderr)


def check_protected_groups(binary, ff, root, fixtures):
    packed = (fixtures / "aac_lc_crc_four.aac").read_bytes()
    plain = bytearray()
    checksum_offsets = []
    offset = 0
    while offset < len(packed):
        header = bytearray(packed[offset:offset+7])
        size = ((header[3] & 3) << 11) | (header[4] << 3) | (header[5] >> 5)
        assert header[1] & 1 == 0 and header[6] & 3 == 3
        body = offset + 15
        ends = [body + int.from_bytes(packed[i:i+2], "big") for i in range(offset+7, body-2, 2)]
        ends.append(offset + size)
        checksum_offsets.append(body-1)
        start = body
        for end in ends:
            unit = packed[start:end-2]
            length = 7 + len(unit)
            header[1] |= 1
            header[3] = (header[3] & 252) | (length >> 11)
            header[4] = (length >> 3) & 255
            header[5] = ((length & 7) << 5) | (header[5] & 31)
            header[6] &= 252
            plain.extend(header + unit)
            checksum_offsets.append(end-1)
            start = end
        offset += size
    wd = [binary, "ffmpeg", "-y"]
    args = ["-i", "pipe:0", "-f", "s16le", "-"]
    expected = run(*wd, *args, data=plain)
    assert len(expected) == 8192 * 2 and run(*wd, *args, data=packed) == expected
    assert run(*wd, "-i", "-", "-c:a", "copy", "-f", "adts", "-", data=packed) == packed
    movie = root / "protected.mp4"
    run(*wd, "-i", "-", "-c:a", "copy", movie, data=packed)
    assert run(*ff, "-i", movie, "-f", "s16le", "-") == run(*ff, *args, data=plain)
    reject_crc(binary, packed, checksum_offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    fixtures = Path(__file__).resolve().parents[1] / "tests/wedeo-oracle/data"

    # HE prediction amplifies CPU-specific rounding. Qualify the exact x86
    # transform dispatch that the native compatibility mode implements.
    trace = subprocess.run([args.oracle, "-loglevel", "debug", "-threads", "1", "-i",
                            fixtures / "aac_he.m4a", "-f", "f32le", "-"],
                           capture_output=True, check=True, timeout=10).stderr
    strict_he = (b"mdct_inv_float_avx2 - type: mdct_float, len: 1024," in trace
                 and b"fft_sr_asm_float_fma3 - type: fft_float, len: 512," in trace)

    def read(path):
        return sample_array("h", run(*ff, "-i", path, "-map", "0:a:0", "-f", "s16le", "-"))

    def packets(path):
        return json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error",
                              "-show_entries", "packet=data_hash,pts,dts,duration:stream=time_base",
                              "-show_data_hash", "sha256", "-of", "json", path))

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        wav = root / "decoded.wav"

        def compare(path, profile, channels, *, pipe=False):
            expected = read(path)
            if pipe:
                run(*wd, "-i", "-", "-c:a", "pcm_s16le", wav, data=path.read_bytes())
            else:
                run(*wd, "-i", path, "-c:a", "pcm_s16le", wav)
            actual = read(wav)
            info = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                                  "stream=sample_rate,channels", "-of", "json", wav))["streams"][0]
            assert (int(info["sample_rate"]), info["channels"]) == (48000, channels)
            assert len(actual) == len(expected) and max(expected) > 1000, (path, len(actual), len(expected))
            peak = max(abs(a-b) for a, b in zip(actual, expected))
            if strict_he or profile not in ("he", "hev2"):
                assert peak <= 1, (path, profile, peak)
                return len(actual)//channels
            for ch in range(channels):
                reference, result = expected[ch::channels], actual[ch::channels]
                power = sum(v*v for v in reference)
                noise = sum((a-b)**2 for a,b in zip(reference, result))
                score = 10*math.log10(power/noise) if noise else math.inf
                if profile == "he":
                    assert score > 64 and peak <= 27, (path, ch, score, peak)
                else:
                    assert score > 77 and peak <= 2, (path, ch, score, peak)
            return len(actual)//channels

        for profile in ("main", "ltp"):
            elementary = fixtures / f"aac_{profile}_prediction.aac"
            assert compare(elementary, profile, 1, pipe=True) == 16384
            for container in ("mp4", "matroska"):
                dest = root / container
                run(*ff, "-i", elementary, "-c:a", "copy", "-f", container, dest)
                assert compare(dest, profile, 1) == 16384

        for profile in ("he", "hev2", "ld", "eld"):
            src = fixtures / f"aac_{profile}.m4a"
            count = 12346 if profile in ("he", "hev2") else 12345
            assert compare(src, profile, 2) == count
            master = read(src)
            for container in ("mp4", "matroska"):
                copied = root / f"copied-{container}"
                ref = root / f"reference-{container}"
                run(*wd, "-i", src, "-c:a", "copy", "-f", container, copied)
                run(*ff, "-i", src, "-c:a", "copy", "-f", container, ref)
                assert read(copied) == master, (profile, container, "presentation changed")
                assert compare(copied, profile, 2) == count
                info, oracle = packets(copied), packets(ref)
                assert [p["data_hash"] for p in info["packets"]] == [p["data_hash"] for p in oracle["packets"]]
                if container == "mp4" or profile in ("ld", "eld"):
                    assert info == oracle, (profile, container)
            if profile in ("he", "hev2"):
                # ADTS and its reference remuxes identify extensions in-band.
                raw = root / "implicit.aac"
                run(*ff, "-i", src, "-c:a", "copy", "-f", "adts", raw)
                raw_frames = compare(raw, profile, 2, pipe=True)
                for container in ("mp4", "matroska"):
                    dest = root / f"implicit-{container}"
                    opts = ["-movflags", "+faststart"] if container == "mp4" else []
                    run(*ff, "-i", raw, "-c:a", "copy", *opts, "-f", container, dest)
                    assert compare(dest, profile, 2, pipe=True) == raw_frames
            print(profile, "presentation sample frames", count)

        # Matroska's initial CodecDelay is consumed during discovery. An
        # explicit seek to zero clears it before the decoder is started.
        delayed = root / "eld.mka"
        run(*ff, "-i", fixtures / "aac_eld.m4a", "-c", "copy", "-f", "matroska", delayed)
        after = ["-t", "0.15", "-f", "s16le", "-"]
        gold = sample_array("h", run(*ff, "-threads", "1", "-ss", "0", "-i", delayed, *after))
        for path in (delayed, "pipe:0"):
            got = sample_array("h", run(*wd, "-ss", "0", "-i", path, *after,
                                       data=delayed.read_bytes() if path == "pipe:0" else None))
            assert gold and len(gold) == len(got) and max(abs(a-b) for a,b in zip(gold, got)) <= 1

        # In-band or implicit PS can expose stereo from a one-channel core.
        assert compare(fixtures / "aac_he_mono.m4a", "he", 2) == 16060

        assert compare(fixtures / "aac_he_no_ps.m4a", "he", 1) == 16060

        check_protected_groups(args.wedeo, ff, root, fixtures)
        protected = fixtures / "aac_he_crc.aac"
        framed = protected.read_bytes()
        assert framed[1] & 1 == 0
        reject_crc(args.wedeo, framed, [8])
        assert run(*wd, "-i", "-", "-c:a", "copy", "-f", "adts", "-", data=framed) == framed
        compare(protected, "he", 2, pipe=True)
        # Pack real LC blocks using FFprobe's independent byte boundaries.
        # The reference MP4 muxer can index each group as only 1024 samples.
        source(wav, 16, 4, 8193, 48000)
        single, grouped, movie = (root / name for name in ("single.aac", "grouped.aac", "groups.mp4"))
        run(*ff, "-i", wav, "-c:a", "aac", "-f", "adts", single)
        wire = single.read_bytes()
        index = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                               "packet=pos,size", "-of", "json", single))["packets"]
        units = [wire[int(p["pos"]):int(p["pos"])+int(p["size"])] for p in index]
        # Join independently valid access units across different overlap windows.
        # The FFmpeg entry point reconstructs the entire join using its short slope.
        joined = root / "joined.aac"
        joined.write_bytes(wire * 2)
        expected = read(joined)
        for route in ([], ["-filter_complex", "[0:a]anull[a]", "-map", "[a]"]):
            raw = run(*wd, "-i", "pipe:0", *route, "-f", "s16le", "-", data=joined.read_bytes())
            actual = sample_array("h", raw)
            assert len(actual) == len(expected) == 2048 * len(units)
            assert max(abs(a-b) for a,b in zip(actual, expected)) <= 1, route
        # The native API continues to window the two slopes independently.
        run(args.wedeo, "transcode", "-y", "-i", joined, "-o", wav, "--audio", "pcm_s16le")
        iso = read(wav)
        assert len(iso) == len(expected)
        mismatches = {i // 1024 for i,(a,b) in enumerate(zip(iso, expected)) if abs(a-b)>1}
        assert mismatches == {len(units)}, mismatches

        packed = bytearray()
        for start in range(0, len(units), 3):
            group = units[start:start+3]
            header = bytearray(group[0][:7])
            data = b"".join(frame[7:] for frame in group)
            size = len(data) + 7
            header[3] = (header[3] & 252) | (size >> 11)
            header[4] = (size >> 3) & 255
            header[5] = ((size & 7) << 5) | (header[5] & 31)
            header[6] = (header[6] & 252) | (len(group) - 1)
            packed.extend(header + data)
        grouped.write_bytes(packed)
        packet_args = ["-v", "error", "-show_packets", "-show_data_hash", "sha256", "-of", "json", grouped]
        ref_packets = json.loads(run(args.oracle.with_name("ffprobe"), *packet_args))["packets"]
        wd_packets = json.loads(run(args.wedeo, "ffprobe", *packet_args))["packets"]
        for key in ("pts", "dts", "duration", "data_hash"):
            assert [v[key] for v in wd_packets] == [v[key] for v in ref_packets], key
        native = run(*wd, "-i", single, "-f", "s16le", "-")
        assert len(native) == 2 * 1024 * len(units)
        assert run(*wd, "-i", "pipe:0", "-f", "s16le", "-", data=packed) == native
        for writer in (ff, wd):
            run(*writer, "-i", grouped, "-c:a", "copy", "-f", "mp4", movie)
            assert run(*wd, "-i", movie, "-f", "s16le", "-") == native
            proof = json.loads(run(args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", movie))
            assert proof["verified"] and proof["decoded_tracks"][0]["audio_sample_frames"] * 2 == len(native)
            assert run(*wd, "-i", movie, "-c:a", "copy", "-f", "adts", "-") == packed
        # FFmpeg's raw index uses one core frame per transport packet. Check
        # both sides of the first 48 kHz boundary, including grouped input.
        for elementary in (single, grouped):
            for seek in ("0.021333", "0.021334"):
                results = []
                for tool, path, data in ((ff, elementary, None), (wd, elementary, None),
                                         (wd, "pipe:0", elementary.read_bytes())):
                    run(*tool, "-ss", seek, "-i", path, "-t", "0.04", "-c:a", "copy", movie, data=data)
                    results.append((packets(movie), read(movie)))
                assert results[0] == results[1] == results[2] and results[0][1], (elementary, seek)
                args_out = ["-t", "0.04", "-f", "s16le", "-"]
                gold = sample_array("h", run(*ff, "-threads", "1", "-ss", seek, "-i", elementary, *args_out))
                actual = sample_array("h", run(*wd, "-ss", seek, "-i", "pipe:0", *args_out,
                                               data=elementary.read_bytes()))
                assert gold and len(gold) == len(actual) and max(abs(a-b) for a,b in zip(gold, actual)) <= 1
        # At 44.1 kHz this seek falls halfway between samples. The second
        # decoded PTS advances by one tick after rounding on the shifted clock.
        source(wav, 16, 3, 22050, 44100)
        run(*ff, "-i", wav, "-c:a", "aac", "-f", "adts", single)
        args_out = ["-ss", "0.125", "-i", single, "-t", "0.15", "-f", "s16le", "-"]
        gold = sample_array("h", run(*ff, "-threads", "1", *args_out))
        result = sample_array("h", run(*wd, *args_out))
        assert len(result) == len(gold) and max(abs(a-b) for a,b in zip(gold, result)) <= 1
        packed[6] &= 252  # Three actual blocks declared as one.
        bad = subprocess.run([args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", "pipe:0"],
                             input=packed, capture_output=True, timeout=10)
        assert bad.returncode and b"block count" in bad.stderr, (bad.returncode, bad.stderr)
        print("Six AAC profiles, presentation edits, implicit extensions, file/pipe decode and ADTS copy passed")


if __name__ == "__main__":
    main()
