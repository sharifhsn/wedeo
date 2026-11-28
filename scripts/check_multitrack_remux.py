"""Compare default stream selection on a file with two distinct audio tracks."""
import argparse
import array
import json
import subprocess
import tempfile
from pathlib import Path


def run(*args):
    return subprocess.check_output(args, text=True)


def streams(path):
    data = json.loads(run("ffprobe", "-v", "error", "-show_packets", "-show_streams",
                          "-show_data_hash", "sha256", "-show_entries",
                          "stream=index,codec_name:packet=stream_index,data_hash",
                          "-of", "json", path))
    return [(s["codec_name"], [p["data_hash"] for p in data["packets"]
                               if p["stream_index"] == s["index"]]) for s in data["streams"]]


def audio_clocks(path, index):
    return run("ffprobe", "-v", "error", "-select_streams", f"a:{index}", "-show_entries",
               "stream=time_base:packet=pts,dts,duration", "-of", "compact", path)


def pcm(path, index):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", path,
                                    "-map", f"0:a:{index}", "-f", "s16le", "-"])


def check_adts(cli, source, directory):
    adts = directory / "raw.aac"
    converted = directory / "decoded.wav"
    run("ffmpeg", "-v", "error", "-i", source, "-map", "0:a:0", "-c:a", "copy", "-f", "adts", adts)
    run(*cli, "transcode", "-i", adts, "--no-video", "--audio", "pcm_s16le", "-o", converted)
    for alias, args in [("native", ["transcode", "-i", "-", "--no-video", "--audio", "pcm_s16le", "-o"]),
                        ("shim", ["ffmpeg", "-i", "pipe:0", "-vn", "-c:a", "pcm_s16le"])]:
        streamed = directory / f"{alias}-stdin.wav"
        subprocess.run([*cli, *args, streamed], input=adts.read_bytes(), check=True)
        assert streamed.read_bytes() == converted.read_bytes(), f"{alias} stdin WAV differs"
    expected = array.array("h", pcm(adts, 0))
    actual = array.array("h", pcm(converted, 0))
    assert len(actual) == len(expected) and any(expected)
    assert max(abs(a - b) for a, b in zip(actual, expected)) <= 1

    copied = directory / "access-units.m4a"
    reference = directory / "reference.m4a"
    run(*cli, "ffmpeg", "-i", adts, "-c", "copy", copied)
    run("ffmpeg", "-v", "error", "-i", adts, "-c", "copy", reference)
    assert streams(copied) == streams(reference)
    assert audio_clocks(copied, 0) == audio_clocks(reference, 0)
    assert pcm(copied, 0) == pcm(reference, 0)
    print(f"ADTS: {len(actual)} decoded S16 values, peak error <= 1; MP4 access units and clocks match")


def check_alac_copy(cli, source, directory, oracle):
    caf = directory / "source.caf"
    reference = directory / "copied-alac-reference.mp4"
    run("ffmpeg", "-v", "error", "-i", source, "-map", "0:a:0", "-c:a", "alac", caf)
    run(oracle, "-v", "error", "-i", caf, "-c", "copy", reference)
    expected = subprocess.check_output([oracle, "-v", "error", "-xerror", "-i", reference, "-f", "s32le", "-"])
    assert any(expected)
    input_file = caf
    for name in ["from-caf.m4a", "from-mp4.m4a"]:
        copied = directory / name
        run(*cli, "ffmpeg", "-i", input_file, "-c", "copy", copied)
        assert streams(copied) == streams(reference) == streams(caf)
        assert audio_clocks(copied, 0) == audio_clocks(reference, 0)
        actual = subprocess.check_output([oracle, "-v", "error", "-xerror", "-i", copied, "-f", "s32le", "-"])
        assert actual == expected
        input_file = copied
    print(f"ALAC: CAF to MP4 and a second MP4 copy preserved all packets, clocks and {len(expected)} decoded bytes")


def check_movie_timescales(cli, directory, ff):
    # FFmpeg 9.1 chooses a common input tick, falling back to 1000 if
    # its denominator would overflow. Exercise both branches and real PCM.
    import wave
    for codec, rates in [("pcm_s16le", (22050,)), ("aac", (44100,)),
                         ("alac", (44100, 48000)), ("alac", (47999, 48001))]:
        inputs, mappings = [], []
        for index, rate in enumerate(rates):
            path = directory / f"clock-{index}.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, rate, 0, "NONE", ""))
                output.writeframes(b"".join(((53*n + index) % 25997).to_bytes(2, "little") for n in range(1087)))
            inputs.extend(["-i", path])
            mappings.extend(["-map", f"{index}:a"])
        ext = ".mov" if codec == "pcm_s16le" else ".mp4"
        source, reference, copied = [directory / (stem + ext) for stem in ("source-clock", "ref-clock", "wd-clock")]
        run("ffmpeg", "-v", "error", "-y", *inputs, *mappings, "-c:a", codec, "-movie_timescale", str(rates[0]), source)
        run(ff, "-v", "error", "-y", "-i", source, "-map", "0", "-c", "copy", reference)
        run(*cli, "ffmpeg", "-y", "-i", source, "-c", "copy", copied)
        def movie_tick(path):
            data = path.read_bytes()
            offset = data.index(b"mvhd")
            pos = offset + (24 if data[offset + 4] else 16)
            return int.from_bytes(data[pos:pos + 4], "big")
        assert movie_tick(copied) == movie_tick(reference), (codec, rates)
        for index in range(len(rates)):
            def decode(path):
                return subprocess.check_output([ff, "-v", "error", "-xerror", "-i", path,
                                                "-map", f"0:a:{index}", "-f", "s32le", "-"])
            expected = decode(reference)
            assert len(expected) == 1087 * 4 and decode(copied) == expected, (codec, rates, index)
    print("Single-track, common and overflow movie timescales matched FFmpeg with complete decoded audio")


def check_soundtrack_selection(cli, root, oracle):
    import wave
    first, second = root / "left.wav", root / "right.wav"
    for path, count, sign in [(first, 8631, -1), (second, 7211, 1)]:
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 48000, 0, "NONE", ""))
            output.writeframes(b"".join((sign * (1 + i % 20000)).to_bytes(2, "little", signed=True) for i in range(count)))
    source = root / "tracks.mkv"
    run(oracle, "-v", "error", "-i", first, "-i", second, "-map", "0:a", "-map", "1:a",
        "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=fra", "-c", "copy", source)
    ref, got = root / "reference", root / "native"
    for fmt, args in [
        ("wav", ["-map", "0:a:0"]), ("wav", ["-map", "0:1"]), ("wav", ["-map", "0:a:m:language:fra"]),
        ("wav", ["-map", "0:a", "-map", "-0:a:0"]), ("wav", ["-map", "0:a:9?"]),
        ("matroska", ["-map", "0:a:1", "-map", "0:a:0", "-map", "0:a:1"]),
    ]:
        options = ["-y", "-i", source, *args, "-c:a", "pcm_s16le", "-f", fmt]
        run(oracle, "-v", "error", *options, ref)
        run(*cli, "ffmpeg", *options, got)
        expected = streams(ref)
        assert streams(got) == expected and expected
        assert all(pcm(got, index) == pcm(ref, index) for index in range(len(expected)))
    options = ["-y", "-i", source, "-i", first, "-map", "1:a", "-map", "0:a:1", "-c", "copy", "-f", "matroska"]
    run(oracle, "-v", "error", *options, ref)
    run(*cli, "ffmpeg", *options, got)
    assert streams(got) == streams(ref) and pcm(got, 0) == pcm(ref, 0) and pcm(got, 1) == pcm(ref, 1)
    for spec, message in [("0:a:8", b"matches no streams"), ("0:a", b"one audio track")]:
        err = subprocess.run([*cli, "ffmpeg", "-y", "-i", source, "-map", spec, "-c", "copy", "-f", "wav", got], capture_output=True)
        assert err.returncode and message in err.stderr, err.stderr
    # Reopen a two-soundtrack edit through an independent reader. A commentary
    # label and an original-language label occupy different Matroska elements.
    changed = ["-map", "0", "-c", "copy", "-disposition:a:0", "original",
               "-disposition:a:1", "default+comment+hearing_impaired"]
    probe = Path(oracle).with_name("ffprobe")
    def roles(path):
        report = json.loads(run(probe, "-v", "error", "-show_streams", "-of", "json", path))
        return [{k for k,v in t["disposition"].items() if v} for t in report["streams"]]
    for fmt in ("matroska", "mp4", "mov"):
        opts = ["-y", "-i", source, *changed, "-f", fmt]
        run(oracle, "-v", "error", *opts, ref)
        run(*cli, "ffmpeg", *opts, got)
        assert roles(got) == roles(ref) and streams(got) == streams(ref), fmt
        expected = pcm(ref, 1)
        # With two mono streams the indicated default determines the export.
        for tool in ([oracle, "-v", "error"], [*cli, "ffmpeg"]):
            result = subprocess.check_output([*tool, "-i", got, "-f", "s16le", "-"])
            assert result == expected, (tool, fmt)

    # A default in an earlier file only settles ties within that file.
    # The stereo candidate wins across files. Declared tracks without data
    # receive lower priority than tracks with actual media.
    stereo = root / "stereo.wav"
    empty = root / "empty.wav"
    with wave.open(str(stereo), "wb") as out:
        out.setparams((2,2,48000,0,"NONE",""))
        out.writeframes(bytes((12, 0, 35, 0)) * 8019)
    with wave.open(str(empty), "wb") as out:
        out.setparams((2,2,48000,0,"NONE",""))
    partial = root / "partial.mkv"
    run(oracle, "-v", "error", "-i", first, "-i", empty, "-map", "0", "-map", "1", "-c", "copy",
        "-disposition:a:0", "0", "-disposition:a:1", "default", partial)
    for inputs, expected in [(["-i", source, "-i", stereo], pcm(stereo,0)),
                             (["-i", partial], pcm(first,0))]:
        for tool in ([oracle, "-v", "error"], [*cli, "ffmpeg"]):
            run(*tool, "-y", *inputs, "-f", "flac", got)
            assert pcm(got, 0) == expected, (tool, inputs)
    # A disable switch belongs to the next input or output. Preserve source
    # indices so that an explicit map of a disabled input fails precisely.
    muted = ["-an", "-i", first, "-i", second]
    for inputs, mapping, expected in [
        (muted, [], pcm(second, 0)),
        (["-i", first, "-an", "-i", second], [], pcm(first, 0)),
        (muted, ["-map", "0:a?"], pcm(second, 0)),
        (muted, ["-filter_complex", "anull"], pcm(second, 0)),
        (muted, ["-filter_complex", "[1:a]anull[voice]", "-map", "[voice]", "-an"], pcm(second, 0)),
    ]:
        for tool in ([oracle, "-v", "error"], [*cli, "ffmpeg"]):
            raw = subprocess.check_output([*tool, *inputs, *mapping, "-f", "s16le", "-"])
            assert raw == expected, (tool, inputs, mapping)
    for mapping in (["-map", "0:a"], ["-filter_complex", "[0:a]anull[voice]", "-map", "[voice]"]):
        for tool in ([oracle, "-v", "error"], [*cli, "ffmpeg"]):
            result = subprocess.run([*tool, *muted, *mapping, "-f", "s16le", "-"], capture_output=True)
            assert result.returncode and not result.stdout and b"disabled" in result.stderr, (tool, mapping)
    # Discovery uses bytes and media time. The preferred stereo track starts
    # late. Check full PCM on a seekable file and a pipe with the identical bytes.
    long_wave = root / "long.wav"
    with wave.open(str(first), "rb") as short, wave.open(str(long_wave), "wb") as out:
        out.setparams(short.getparams())
        out.writeframes(short.readframes(short.getnframes()) * 40)
    delayed = root / "late-audio.mkv"
    run(oracle, "-v", "error", "-i", long_wave, "-itsoffset", "3", "-i", stereo,
        "-map", "0:a", "-map", "1:a", "-c", "copy", "-disposition:a:0", "0",
        "-disposition:a:1", "default", delayed)
    for flags, intended in (([], stereo), (["-probesize", "64Ki"], long_wave),
                            (["-analyzeduration", "1M"], long_wave)):
        expected = pcm(intended, 0)
        for tool in ([oracle, "-v", "error"], [*cli, "ffmpeg"]):
            for path, wire in ((delayed, None), ("pipe:0", delayed.read_bytes())):
                raw = subprocess.check_output([*tool, *flags, "-i", path, "-f", "s16le", "-"], input=wire)
                assert raw == expected, (flags, path)
    # Probing this file reads audio key blocks between the sparse cluster cues.
    # Compare the seeked packet range and the waveform at both clip boundaries.
    for codec in ("copy", "pcm_s16le"):
        opts = ["-probesize", "5M", "-ss", "0.125", "-i", delayed, "-map", "0:a:0",
                "-t", "0.1", "-c:a", codec, "-f", "s16le", "-"]
        expected = subprocess.check_output([oracle, "-v", "error", *opts])
        assert expected and subprocess.check_output([*cli, "ffmpeg", *opts]) == expected, codec
    # Frame limits count copied packets or blocks entering the encoder sync
    # queue. The last admitted PCM block may contain several AAC frames.
    for limit in ("0", "1", "2"):
        opts = ["-i", first, "-frames:a", limit, "-f", "s16le", "-"]
        gold = subprocess.check_output([oracle, "-v", "error", *opts])
        assert subprocess.check_output([*cli, "ffmpeg", *opts]) == gold
        assert len(gold) == min(8631, int(limit) * 4096) * 2
    packet_fields = ["-show_packets", "-show_entries", "packet=stream_index,pts,dts,duration", "-of", "json"]
    for codecs in (["-c", "copy"], ["-c:a", "pcm_s16le"], ["-c:a", "aac", "-c:a:1", "copy"]):
        opts = ["-y", "-i", first, "-i", stereo, "-map", "0:a", "-map", "1:a",
                *codecs, "-frames:a:0", "1", "-f", "mp4"]
        run(oracle, "-v", "error", *opts, ref)
        run(*cli, "ffmpeg", *opts, got)
        assert json.loads(run(probe, "-v", "error", *packet_fields, ref)) == json.loads(
            run(probe, "-v", "error", *packet_fields, got)), codecs
        if codecs == ["-c", "copy"]:
            assert streams(ref) == streams(got)
    # The shortest output stream sets the deadline even if it is the
    # second input. Compare packet clocks and full independently decoded PCM.
    for inputs in ((first, long_wave), (long_wave, first)):
        opts = ["-y", "-i", inputs[0], "-i", inputs[1], "-map", "0:a", "-map", "1:a",
                "-shortest", "-c:a", "pcm_s16le", "-f", "mp4"]
        run(oracle, "-v", "error", *opts, ref)
        run(*cli, "ffmpeg", *opts, got)
        assert streams(got) == streams(ref)
        assert all(pcm(got, i) == pcm(ref, i) for i in range(2))
    # A Matroska PCM block can have no stored duration. Its complete sample
    # frames still determine whether the packet fits before the last picture.
    video = Path(__file__).resolve().parents[1] / "web/samples/h264_aac_320x240.mp4"
    run(oracle, "-y", "-v", "error", "-i", video, "-i", long_wave, "-map", "0:v", "-map", "1:a",
        "-c", "copy", partial)
    opts = ["-y", "-i", partial, "-map", "0", "-shortest", "-c", "copy", "-f", "mp4"]
    run(oracle, "-v", "error", *opts, ref)
    run(*cli, "ffmpeg", *opts, got)
    assert streams(got) == streams(ref) and pcm(got, 0) == pcm(ref, 0)
    print("Soundtrack selection, dispositions and independent PCM readback passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", help="local CLI executable (default: uvx wedeo)")
    parser.add_argument("--oracle", type=Path, default=Path(__file__).resolve().parents[1] / "target/ffmpeg-oracle/ffmpeg",
                        help="pinned FFmpeg executable for the CAF packet-duration comparison")
    args = parser.parse_args()
    binary = args.wedeo
    cli = [binary] if binary else ["uvx", "wedeo"]
    sample = Path(__file__).resolve().parents[1] / "web/samples/h264_aac_320x240.mp4"
    print(run("ffmpeg", "-version").splitlines()[0], run(*cli, "--version").strip(), sep="\n")
    with tempfile.TemporaryDirectory() as tmp:
        check_soundtrack_selection(cli, Path(tmp), args.oracle)
        src = Path(tmp) / "input.mp4"
        run("ffmpeg", "-v", "error", "-i", sample, "-itsoffset", "0.25", "-f", "lavfi", "-i",
            "sine=frequency=880:duration=2:sample_rate=48000", "-map", "0:v:0",
            "-map", "0:a:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", src)
        original = streams(src)
        assert [s[0] for s in original] == ["h264", "aac", "aac"]
        assert all(packets for _, packets in original) and original[1] != original[2]
        for name, command, expected in [
            ("ffmpeg-default", ["ffmpeg", "-v", "error", "-i", src, "-c", "copy"], original[:2]),
            ("ffmpeg-map-all", ["ffmpeg", "-v", "error", "-i", src, "-map", "0", "-c", "copy"], original),
            ("wedeo-default", [*cli, "ffmpeg", "-i", src, "-c", "copy"], original),
        ]:
            output = Path(tmp) / (name + ".mkv")
            run(*command, output)
            actual = streams(output)
            assert actual == expected, f"{name}: unexpected streams or packet payloads"
            print(name, [(codec, len(packets)) for codec, packets in actual])


        if not binary:
            # With uvx this reproduces the published stream-selection example.
            return

        # Re-encoding two AAC tracks exercises both a priming edit and a
        # delayed track with an empty edit. Keep the video packets untouched.
        movie, reference_movie = Path(tmp) / "encoded.mp4", Path(tmp) / "encoded-reference.mp4"
        options = ["-c:v", "copy", "-c:a", "ac3", "-b:a", "96000"]
        run(args.oracle, "-v", "error", "-i", src, "-map", "0", *options, reference_movie)
        run(*cli, "ffmpeg", "-i", src, *options, movie)
        assert streams(movie)[0] == original[0]
        assert [codec for codec, packets in streams(movie)] == ["h264", "ac3", "ac3"]
        probe = Path(args.oracle).with_name("ffprobe")
        def timing(path):
            report = json.loads(run(probe, "-v", "error", "-select_streams", "a", "-show_entries",
                                    "stream=index,start_pts,duration_ts,time_base:packet=stream_index,pts,dts,duration,size",
                                    "-of", "json", path))
            return [(stream, [p for p in report["packets"] if p["stream_index"] == stream["index"]])
                    for stream in report["streams"]]

        assert timing(movie) == timing(reference_movie)
        # Decode the newly written AC-3 with both readers and re-encode it.
        # This exercises the positive start in the native AC-3 decoder too.
        again, again_ref = Path(tmp) / "reopened.mp4", Path(tmp) / "reopened-reference.mp4"
        run(args.oracle, "-v", "error", "-i", movie, "-map", "0", *options, again_ref)
        run(*cli, "ffmpeg", "-i", movie, *options, again)
        assert timing(again) == timing(again_ref)
        def samples(path, index):
            return array.array("h", subprocess.check_output([args.oracle, "-v", "error", "-xerror",
                "-i", path, "-map", f"0:a:{index}", "-f", "s16le", "-"]))
        for index in range(2):
            actual, expected = samples(movie,index), samples(reference_movie,index)
            assert len(actual) == len(expected) and any(expected)
            power = sum(v*v for v in expected)
            error = sum((a-b)**2 for a,b in zip(actual, expected))
            assert error < power / 1000, (index, "encoded waveform alignment")
        print("Two AAC-to-AC-3 presentations matched packet clocks and decoded frame counts, with original AVC packets")

        def clocks_only(path):
            return [(stream, [(p.get("pts"), p.get("dts"), p.get("duration")) for p in packets])
                    for stream, packets in timing(path)]

        for codec in ("flac", "aac", "alac"):
            for ext in ("mp4", "mkv"):
                output = Path(tmp) / f"encoded-{codec}.{ext}"
                ref = Path(tmp) / f"reference-{codec}.{ext}"
                options = ["-c:v", "copy", "-c:a", codec]
                run(args.oracle, "-v", "error", "-i", src, "-map", "0", *options, ref)
                run(*cli, "ffmpeg", "-i", src, *options, output)
                assert streams(output)[0] == original[0]
                assert clocks_only(output) == clocks_only(ref), (codec, ext)
                for index in range(2):
                    expected, actual = samples(ref, index), samples(output, index)
                    assert len(expected) == len(actual) and any(expected)
                    if codec in ("flac", "alac"):
                        assert max(abs(a-b) for a,b in zip(expected, actual)) <= 1, (ext,index)
                    else:
                        # Independent lossy encoders, aligned at presentation sample zero.
                        assert sum((a-b)**2 for a,b in zip(expected, actual)) < sum(v*v for v in expected)/100
            print(f"{codec} MP4 and Matroska kept both presentations and all AVC packet payloads")

        check_adts(cli, src, Path(tmp))
        check_alac_copy(cli, src, Path(tmp), args.oracle)
        check_movie_timescales(cli, Path(tmp), args.oracle)

        # Reverse direction exposes MP4 timing tables that look populated
        # but make an independent reader return empty AAC packets.
        mkv = Path(tmp) / "ffmpeg-map-all.mkv"
        reference = Path(tmp) / "reference.mp4"
        copied = Path(tmp) / "copied.mp4"
        run("ffmpeg", "-v", "error", "-i", mkv, "-map", "0", "-c", "copy", reference)
        run(*cli, "ffmpeg", "-i", mkv, "-c", "copy", copied)
        assert streams(copied) == streams(reference) == original
        for index in range(2):
            expected = pcm(reference, index)
            assert any(expected) and pcm(copied, index) == expected
            assert pcm(mkv, index).startswith(expected)
            assert audio_clocks(copied, index) == audio_clocks(reference, index)
            print(f"AAC track {index + 1}: {len(expected)} decoded bytes and all packet clocks match")


if __name__ == "__main__":
    main()
