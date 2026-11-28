"""Compare audio origins, track offsets and complete remux/decode output through the CLI."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import wave

from check_ac3 import run, sample_array


def media_edit_offset(data, start, end):
    """Locate the final version-zero edit in the single-track test movie."""
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, start)
        assert 8 <= size <= end - start
        if kind == b"elst":
            version, entries = struct.unpack_from(">II", data, start + 8)
            assert version == 0 and entries > 0
            return start + 16 + (entries - 1) * 12
        if kind in (b"moov", b"trak", b"edts"):
            found = media_edit_offset(data, start + 8, start + size)
            if found is not None:
                return found
        start += size
    return None


def check_edit_packets(root, ff, wd, probe):
    wav = root / "edit-source.wav"
    rate = 48000
    samples = b"".join(struct.pack("<h", (i * 73) % 32117 - 16000) for i in range(144053))
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(samples)

    # Position the PCM reader before applying itsoffset and the input trim.
    for options, output in [
        (["-itsoffset", "0.025", "-ss", "0.05", "-t", "0.1"], []),
        (["-itsoffset", "-0.025"], ["-t", "0.1"]),
    ]:
        args = [*output, "-f", "s16le", "-"]
        expected = run(*ff, *options, "-i", wav, *args)
        for path in (wav, "pipe:0"):
            assert run(*wd, *options, "-i", path, *args,
                       data=wav.read_bytes() if path == "pipe:0" else None) == expected

    # Seeking resets the decoder on the MOV index entry. Matching packet
    # counts alone misses AAC overlap and Layer III reservoir differences.
    for encoder in ("aac", "libmp3lame"):
        movie = root / "seeks.mp4"
        run(*ff, "-i", wav, "-c:a", encoder, "-movflags", "+faststart", movie)
        for flags, start, span in [
            ([], "0.4", "0.15"), (["-itsoffset", "25ms"], "0.255989583", "0.15"),
            (["-copyts"], "0.125", "0.2"),
        ]:
            before, after = [*flags, "-ss", start, "-i"], ["-t", span, "-f", "s16le", "-"]
            reference = sample_array("h", run(*ff, "-threads", "1", *before, movie, *after))
            for path in (movie, "pipe:0"):
                got = sample_array("h", run(*wd, *before, path, *after,
                                           data=movie.read_bytes() if path == "pipe:0" else None))
                assert reference and len(got) == len(reference), (encoder, flags, start)
                assert max(abs(a-b) for a,b in zip(got, reference)) <= 1, (encoder, flags, start)

    # The same input is copied and decoded on distinct graph branches. A
    # negative file offset may move every packet before zero without trimming PCM.
    for encoder, mapping in [
        ("aac", ["-map", "0:a", "-map", "0:a"]),
        ("libmp3lame", ["-filter_complex", "[0:a]anull[voice]", "-map", "0:a", "-map", "[voice]"]),
        ("libopus", ["-map", "0:a", "-map", "0:a"]),
        ("alac", ["-map", "0:a", "-map", "0:a"]),
    ]:
        source = root / "offset-source.mp4"
        run(*ff, "-i", wav, "-c:a", encoder, "-movflags", "+faststart", source)
        tracks = []
        for tool, name in ((ff, "reference"), (wd, "native")):
            dest = root / (name + "-offset.mkv")
            run(*tool, "-itsoffset", "-4", "-i", "pipe:0", *mapping,
                "-c:a:0", "copy", "-c:a:1", "flac", dest, data=source.read_bytes())
            packets = json.loads(run(probe, "-v", "error", "-show_data_hash", "sha256",
                "-show_entries", "packet=stream_index,pts,dts,duration,data_hash:packet_side_data",
                "-of", "json", dest))["packets"]
            for packet in packets:
                if packet["stream_index"] == 1:
                    del packet["data_hash"]  # Compare this encoder's decoded samples below.
            pcm = sample_array("h", run(*ff, "-xerror", "-i", dest, "-map", "0:1", "-f", "s16le", "-"))
            tracks.append((packets, pcm))
        (expected, x), (actual, y) = tracks
        assert actual == expected and len(y) == len(x) > 0, encoder
        assert max(abs(a-b) for a,b in zip(x,y)) <= 1, encoder

    # An Opus seek can yield a short first decoded frame. The FLAC encoder
    # checks the recording deadline on its chosen block size after filtering.
    source = root / "input-opus.mp4"
    run(*ff, "-i", wav, "-c:a", "libopus", source)
    tracks = []
    for cmd, name in ((ff, "ff"), (wd, "wd")):
        dest = root / (name + "-split.mp4")
        run(*cmd, "-itsoffset", "0.025", "-ss", "0.4", "-i", source, "-t", "0.15",
            "-map", "0:a", "-map", "0:a", "-c:a:0", "copy", "-c:a:1", "flac", dest)
        clock = json.loads(run(probe, "-v", "error", "-show_entries", "packet=stream_index,pts,dts,duration",
                               "-of", "json", dest))["packets"]
        pcm = sample_array("h", run(*ff, "-threads", "1", "-i", dest, "-map", "0:a:1", "-f", "s16le", "-"))
        tracks.append(([[p for p in clock if p["stream_index"] == i] for i in (0, 1)], pcm))
    (a,x),(b,y) = tracks
    assert a == b and len(x) == len(y) and max(abs(i-j) for i,j in zip(x,y)) <= 1
    # No packet reaches this output window. Classic MOV omits the track.
    empty = root / "empty.mp4"
    run(*wd, "-itsoffset", "0.125", "-i", wav, "-t", "0.1", "-c:a", "flac", empty)
    assert not json.loads(run(probe, "-v", "error", "-show_streams", "-of", "json", empty))["streams"]

    for codec, fmt in (("pcm_s16le", "mp4"), ("flac", "mp4"), ("alac", "mp4"), ("adpcm_ima_qt", "mov")):
        movie = root / ("edit." + fmt)
        run(*ff, "-itsoffset", "0.075", "-i", wav, "-c:a", codec, "-strict", "experimental",
            "-movie_timescale", str(rate), "-use_editlist", "1", "-movflags", "+faststart", movie)
        master = movie.read_bytes()
        edit = media_edit_offset(master, 0, len(master))
        assert edit is not None
        if codec == "flac":
            physical = json.loads(run(probe, "-v", "error", "-show_packets", "-of", "json", movie))["packets"]
        for start, end in ((0, 7168), (0, 7169), (257, 4097), (96359, 104552)):
            data = bytearray(master)
            struct.pack_into(">Ii", data, edit, end - start, start)
            movie.write_bytes(data)
            args = ["-show_packets", "-show_data_hash", "sha256", "-of", "json", movie]
            ref = json.loads(run(probe, "-v", "error", *args))["packets"]
            got = json.loads(run(wd[0], "ffprobe", *args))["packets"]
            case = codec, start, end
            assert got == ref, (case, "packets")
            # Use a single reference decoder to make long-preroll FLAC/ALAC
            # comparisons deterministic. Also check the known source below.
            opts = ["-i", movie, "-f", "s16le", "pipe:1"]
            expected = run(*ff, "-threads:a", "1", *opts)
            assert run(*wd, *opts) == expected and expected, (case, "decoded")
            if codec in ("alac", "flac"):
                assert expected == samples[2*start:2*end], (case, "source samples")
            if end == 7169:
                assert run(*wd, "-i", "pipe:0", "-f", "s16le", "pipe:1", data=data) == expected
            if codec == "flac" and start == 96359:
                verified = json.loads(run(wd[0], "inspect", "--decoded-proof", "--json", movie))["decoded_tracks"][0]
                assert verified["audio_sample_frames"] == end - start
                assert verified["verified_flac_frame_crcs"] == len(physical) > len(got)
                # This coded frame is beyond the edit and still covered by verification.
                packet = physical[-1]
                data[int(packet["pos"]) + int(packet["size"]) - 1] ^= 1
                movie.write_bytes(data)
                fail = subprocess.run([wd[0], "inspect", "--verify", "--json", movie],
                                      capture_output=True, timeout=20)
                assert fail.returncode and b"crc" in fail.stderr.lower(), fail.stderr
            if codec == "pcm_s16le":
                opts = ["-i", movie, "-c:a", "copy", "-f", "s16le", "pipe:1"]
                assert run(*wd, *opts) == run(*ff, *opts), (case, "copy")


def check_matroska_origin(root, ff, wd, probe):
    wav = root / "edit-source.wav"
    aac, opus = root / "primed.mp4", root / "primed.ogg"
    run(*ff, "-i", wav, "-c:a", "aac", aac)
    run(*ff, "-i", wav, "-c:a", "libopus", opus)
    video = Path(__file__).resolve().parents[1] / "web/samples/h264_aac_320x240.mp4"
    # With unequal codec delays the first DTS and lowest stored PTS can
    # belong to different tracks. A reordered picture distinguishes PTS from DTS.
    for inputs, mapping in [
        (["-i", aac, "-itsoffset", "-0.004", "-i", opus], ["0:a", "1:a"]),
        (["-itsoffset", "0.1", "-i", aac, "-itsoffset", "0.09", "-i", opus], ["1:a", "0:a"]),
        (["-itsoffset", "-0.1015", "-i", video, "-itsoffset", "-0.104", "-i", aac], ["0:v", "1:a"]),
        (["-ss", "0.035", "-i", aac], ["0:a"]),
    ]:
        for mode in ("auto", "disabled", "make_non_negative", "make_zero"):
            reports = []
            for tool, name in ((ff, "reference"), (wd, "native")):
                movie = root / (name + ".mkv")
                run(*tool, *inputs, *(arg for track in mapping for arg in ("-map", track)),
                    "-t", "0.25", "-c", "copy", "-avoid_negative_ts", mode, movie)
                data = run(probe, "-v", "error", "-show_packets", "-show_data_hash", "sha256",
                           "-show_entries", "packet=stream_index,pts,dts,duration,data_hash:packet_side_data",
                           "-of", "json", movie)
                reports.append(json.loads(data)["packets"])
            assert reports[0] and reports[0] == reports[1], (mapping, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def geometry(exe, path):
        args = ["-show_format", "-show_streams", "-of", "json", path]
        doc = json.loads(run(*exe, "-v", "error", *args))
        return doc["format"]["start_time"], [(s["time_base"], s["start_pts"]) for s in doc["streams"]]

    def presentation(path):
        doc = json.loads(run(probe, "-v", "error", "-show_data_hash", "sha256", "-show_entries",
                             "stream=index,start_pts,time_base,duration_ts:packet=stream_index,pts,dts,duration,data_hash",
                             "-of", "json", path))
        return [(stream, [p for p in doc["packets"] if p["stream_index"] == i],
                 run(*ff, "-xerror", "-i", path, "-map", f"0:{i}", "-f", "s16le", "-"))
                for i, stream in enumerate(doc["streams"])]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        check_edit_packets(root, ff, wd, probe)
        check_matroska_origin(root, ff, wd, probe)
        # MOV writes its edits on the mux packet clock, even when an entire
        # track is earlier than zero. Check both readers on each writer's file.
        for codec, offset, mode in [
            ("libopus", "-0.217", "auto"), ("libopus", "-2", "make_zero"),
            ("aac", "-2", "disabled"), ("ac3", "-0.506", "auto"), ("eac3", "-2", "auto"),
            ("pcm_s16le", "-2", "auto"),
        ]:
            src = root / "signed-input.mp4"
            run(*ff, "-i", root / "edit-source.wav", "-t", "0.505270833", "-c:a", codec,
                "-movie_timescale", "48000", src)
            results = []
            for exe, label in ((wd, "wedeo"), (ff, "ffmpeg")):
                dst = root / (label + "-signed.mp4")
                run(*exe, "-itsoffset", offset, "-i", src, "-c", "copy", "-avoid_negative_ts", mode, dst)
                fields = ["-v", "error", "-show_data_hash", "sha256", "-show_entries",
                          "packet=pts,dts,duration,data_hash:packet_side_data=skip_samples,discard_padding",
                          "-of", "json", dst]
                reference = json.loads(run(probe, *fields))["packets"]
                assert reference and json.loads(run(wd[0], "ffprobe", *fields))["packets"] == reference
                audio = sample_array("h", run(*ff, "-i", dst, "-f", "s16le", "-"))
                actual = sample_array("h", run(*wd, "-i", dst, "-f", "s16le", "-"))
                assert len(audio) == len(actual) and all(abs(x-y) <= 1 for x,y in zip(audio,actual))
                results.append((reference, audio))
            assert results[0] == results[1], (codec, offset, mode)

        inputs = []
        for i, frames in enumerate((8631, 7211)):
            wav = root / f"{i}.wav"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 48000, frames, "NONE", "not compressed"))
                out.writeframes(b"".join(struct.pack("<h", (n * (13+i)) % 21113 - 10000) for n in range(frames)))
            inputs += ["-i", wav]
        # Output stream-copy cuts select the first packet on the movie clock.
        # On the A/V fixture there is no new video keyframe in this interval.
        mp3 = root / "seek.mp4"
        run(*wd, "-i", inputs[1], "-c:a", "mp3", mp3)
        video = Path(__file__).resolve().parents[1] / "web/samples/h264_aac_320x240.mp4"
        for src in (mp3, video):
            for flags in ([], ["-use_editlist", "0"]):
                results = []
                for tool in (ff, wd):
                    dest = root / "cut.mp4"
                    run(*tool, "-i", src, "-ss", "0.025", "-t", "0.1", "-map", "0",
                        "-c", "copy", *flags, dest)
                    results.append(presentation(dest))
                assert len(results[0]) == 1 and results[0] == results[1], (src, flags)
        # An input seek retains packets from the demuxer's indexed anchor.
        # Even an audio-only map from an A/V input uses the default video anchor.
        for src in (mp3, video):
            for dest_seek in ([], ["-ss", "0.030"]):
                copies = []
                for tool in (ff, wd):
                    dest = root / "indexed-cut.mp4"
                    run(*tool, "-ss", "0.025", "-i", src, *dest_seek, "-t", "0.1",
                        "-map", "0:a", "-c:a", "copy", dest)
                    copies.append(presentation(dest))
                assert copies[0] == copies[1], (src, dest_seek)
        # WAV copy starts at the actual sample on both a file and a forward pipe.
        for path, data in ((inputs[1], None), ("pipe:0", inputs[1].read_bytes())):
            actual = run(*wd, "-ss", "0.025", "-i", path, "-t", "0.05", "-c:a", "copy",
                         "-f", "s16le", "-", data=data)
            expected = run(*ff, "-ss", "0.025", "-i", inputs[1], "-t", "0.05",
                           "-c:a", "copy", "-f", "s16le", "-")
            assert actual == expected and expected
        # A Matroska seek uses cluster/keyframe timecodes. Video B pictures
        # carry presentation order, while the output MP4 needs a decode clock.
        mkv = root / "seek.mkv"
        run(*ff, "-i", video, "-map", "0", "-c", "copy", mkv)
        copies = []
        for tool, src, data in ((ff, mkv, None), (wd, mkv, None), (wd, "pipe:0", mkv.read_bytes())):
            dest = root / "cluster-cut.mp4"
            run(*tool, "-ss", "0.37", "-i", src, "-t", "0.15", "-map", "0",
                "-c", "copy", dest, data=data)
            clocks = json.loads(run(probe, "-v", "error", "-show_packets", "-show_data_hash", "sha256",
                                    "-show_entries", "packet=stream_index,pts,dts,duration,data_hash",
                                    "-of", "json", dest))["packets"]
            copies.append((sorted((p["stream_index"], p["pts"], p["dts"], p["duration"], p["data_hash"])
                                  for p in clocks), run(*ff, "-i", dest, "-map", "0:a", "-f", "s16le", "-")))
        assert copies[0] == copies[1] == copies[2] and copies[0][1]
        # AIFF seeks to a sample and FLAC seeks to a whole coded block.
        for codec, fmt in (("pcm_s16be", "aiff"), ("flac", "flac")):
            src = root / ("standalone." + fmt)
            run(*ff, "-i", root / "edit-source.wav", "-c:a", codec, src)
            outputs = []
            for tool in (ff, wd):
                dest = root / "standalone-cut.mp4"
                run(*tool, "-ss", "0.4", "-i", src, "-t", "0.1", "-c:a", "copy", dest)
                outputs.append(presentation(dest))
            assert outputs[0] == outputs[1] and outputs[0][0][2], fmt
        # Explicitly include initial non-keyframes on the copied video stream.
        receipts = []
        for tool in (ff, wd):
            dest = root / "nonkey.mp4"
            run(*tool, "-i", video, "-ss", "0.025", "-t", "0.2", "-map", "0",
                "-c", "copy", "-copyinkf", "-use_editlist", "0", dest)
            report = json.loads(run(probe, "-v", "error", "-show_packets", "-show_data_hash", "sha256",
                                    "-show_entries", "packet=stream_index,pts,dts,duration,data_hash", "-of", "json", dest))
            receipts.append(sorted((p["stream_index"], p["pts"], p["dts"], p["duration"], p["data_hash"])
                                   for p in report["packets"]))
        assert receipts[0] == receipts[1] and {p[0] for p in receipts[0]} == {0, 1}
        left, right = "[0:a]asetpts=PTS+0.112/TB[l]", "[1:a]asetpts=PTS+0.037/TB[r]"
        generated = {}
        for fmt, codec in [("matroska", "pcm_s16le"), ("matroska", "aac"), ("mp4", "flac"),
                           ("matroska", "libopus"), ("mp4", "libopus")]:
            src = root / f"{codec}.{fmt}"
            run(*ff, *inputs, "-filter_complex", left + ";" + right, "-map", "[l]", "-map", "[r]",
                "-c:a", codec, *(["-movflags", "+faststart"] if fmt == "mp4" else []), "-f", fmt, src)
            generated[codec] = src
            assert geometry([args.wedeo, "ffprobe"], src) == geometry([probe], src), src
            cases = [
                ([], "copy", False), (["-copyts"], "copy", True),
                (["-copyts", "-start_at_zero"], "copy", False), (["-itsoffset", "23ms"], "copy", False),
                (["-itsoffset", "-13ms"], "copy", True), ([], "pcm_s16le", True),
            ]
            if codec == "libopus":
                cases = [(flags, "pcm_s16le", pipe) for flags in ([], ["-copyts"]) for pipe in (False, True)]
            for flags, output, stdin in cases:
                opts = [*flags, "-i", "pipe:0" if stdin else src, "-map", "0:a", "-c:a", output]
                results = []
                for exe, name in [(ff, "ref"), (wd, "wedeo")]:
                    dest = root / (name + ".mp4")
                    run(*exe, *opts, dest, data=src.read_bytes() if stdin else None)
                    results.append(presentation(dest))
                ref, actual = results
                assert len(ref) == len(actual) == 2
                for i, ((rs, rp, rb), (ws, wp, wb)) in enumerate(zip(ref, actual)):
                    case = fmt, codec, flags, output, i
                    assert rs == ws and len(rb) == len(wb) and any(rb), case
                    if codec not in ("aac", "libopus") or output == "copy":
                        assert rb == wb and rp == wp, case
                    else:
                        assert [(p["pts"], p["dts"], p["duration"]) for p in rp] == [
                            (p["pts"], p["dts"], p["duration"]) for p in wp], case
                        assert max(abs(a-b) for (a,), (b,) in zip(struct.iter_unpack("<h", rb),
                                                                   struct.iter_unpack("<h", wb))) <= 1, case
        # Each source has its own offset. Exercise file and stdin in the same stream-copy graph.
        options = ["-itsoffset", "13ms", "-i", "pipe:0", "-itsoffset", "27ms", "-i", generated["aac"],
                   "-map", "1:a:0", "-map", "0:a:1", "-c:a", "copy"]
        outputs = []
        for exe, name in [(ff, "ref"), (wd, "wedeo")]:
            dest = root / (name + ".mp4")
            run(*exe, *options, dest, data=generated["pcm_s16le"].read_bytes())
            outputs.append(presentation(dest))
        assert outputs[0] == outputs[1], "multi-input offsets and mapping"
    print("Audio origin, copyts, start_at_zero, signed per-file offsets, reverse track order and stdin passed.")


if __name__ == "__main__":
    main()
